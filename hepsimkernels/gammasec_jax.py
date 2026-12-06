"""JAX twin of gammasec: photon conversion and Compton rates and final states in fixed-shape lanes, float32 or float64.

Same distributions as the NumPy reference (which follows the Geant4 algorithms draw for draw); the draws differ:
  * rates: per-material tables of the reference's cross sections on a photon-energy grid (NODES_PER_DECADE per decade,
    exact nodes at the 30 GeV and 100 GeV switches of G4PairProductionRelModel), linear in ln E;
  * conversion: the element from the interpolated shares; the model's Butcher-Messel rejection (and the LPM functions
    above 100 GeV, from the same 0.01-step table) in CONV_ROUNDS fixed rounds;
  * Tsai angles and Compton energy: the model's rejection loops in TSAI_ROUNDS and COMPTON_ROUNDS fixed rounds;
  * option 4 (G4BetheHeitler5DModel): the model's 5D rejection loop until every lane accepts, at most BH5D_ROUNDS
    rounds, with the kinematics and the DCS rewritten without cancellations (see the option-4 section).
A lane still open after its rounds keeps its last proposal; the rounds are set so that this is below 1e-9 of lanes
(the test checks the open fraction). Every function computes in the dtype of its energy argument.
"""
from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from .eloss import ME
from . import gammasec as G
from . import musecondaries as S
from . import musecondaries_jax as SJ

jax.config.update("jax_enable_x64", True)

NODES_PER_DECADE = 32
E_LO, E_HI = 1.1, 1.0e8          # photon-energy grid [MeV]; conversion opens at 2 m_e
CONV_ROUNDS = 40
TSAI_ROUNDS = 12
COMPTON_ROUNDS = 40
PROCESSES = ("conv", "compt")
_ELPAR = ("delta_factor", "logz13", "fc", "delta_max_low", "delta_max_high", "lpm_s1", "lpm_ils1")


class GamTable(NamedTuple):
    lnE: object        # [nE]
    rate: object       # [nmat, 2, nE] conversions and Compton scatters per mm
    cv_cum: object     # [nmat, nel, nE] cumulative element shares of the conversion rate
    el_z: object       # [nmat, nel]
    el_par: object     # [nmat, nel, 7] element constants (_ELPAR)
    e_lpm: object      # [nmat] LPM energy [MeV]
    lpm_g: object      # [201] LPM G(s) table
    lpm_p: object      # [201] LPM phi(s) table
    el_mass: object    # [nmat, nel] nuclear mass of the element [MeV] (option 4 recoil)


def _grid():
    n = int(round(NODES_PER_DECADE * np.log10(E_HI / E_LO)))
    e = np.geomspace(E_LO, E_HI, n + 1)
    extra = [2 * ME * (1 + 1e-9), G.CONV_PARAM_EMAX * (1 - 1e-9), G.CONV_PARAM_EMAX, G.CONV_LPM_EMIN,
             G.CONV_LPM_EMIN * (1 + 1e-9)]
    return np.unique(np.concatenate([e, extra]))


def table(mats):
    """GamTable of the materials (stacked in this order; lanes index them by `mat`)."""
    e = _grid()
    atoms = [S._atoms(m) for m in mats]
    nel = max(len(a) for a in atoms)
    nm = len(mats)
    rate = np.zeros((nm, 2, e.size))
    cum = np.ones((nm, nel, e.size))
    el_z = np.zeros((nm, nel))
    el_par = np.ones((nm, nel, len(_ELPAR)))
    el_mass = np.full((nm, nel), G.AMU_C2)
    elpm = np.array([G.e_lpm(m) for m in mats])
    for i, (m, at) in enumerate(zip(mats, atoms)):
        pc = np.stack([n * G.conv_xs_atom(e, Z, elpm[i]) for Z, A, n in at])
        rate[i, 0] = pc.sum(0)
        rate[i, 1] = G.compton_rate_per_mm(m, e)
        tot = pc.sum(0)
        cum[i, :len(at)] = np.where(tot > 0, np.cumsum(pc, 0) / np.where(tot > 0, tot, 1.0), 1.0)
        for j, (Z, A, n) in enumerate(at):
            el_z[i, j] = Z
            d = G.element_data(Z)
            el_par[i, j] = [d[k] for k in _ELPAR]
            el_mass[i, j] = G.target_mass(Z, A)
    g, p = G._lpm_table()
    return GamTable(jnp.asarray(np.log(e)), jnp.asarray(rate), jnp.asarray(cum), jnp.asarray(el_z),
                    jnp.asarray(el_par), jnp.asarray(elpm), jnp.asarray(g), jnp.asarray(p), jnp.asarray(el_mass))


def _node(tab, eg):
    ln = tab.lnE.astype(eg.dtype)
    x = jnp.log(jnp.clip(eg, jnp.exp(ln[0]), jnp.exp(ln[-1])))
    j = jnp.clip(jnp.searchsorted(ln, x) - 1, 0, ln.shape[0] - 2)
    return j, (x - ln[j]) / (ln[j + 1] - ln[j])


def rates(tab, eg, mat):
    """[n, 2] conversions and Compton scatters per mm for photon energies eg [n] in materials mat [n]."""
    j, w = _node(tab, eg)
    r = tab.rate.astype(eg.dtype)
    p = jnp.arange(2)[None, :]
    out = (1 - w)[:, None] * r[mat[:, None], p, j[:, None]] + w[:, None] * r[mat[:, None], p, (j + 1)[:, None]]
    on = jnp.stack([eg > 2 * ME, eg > 0], -1)
    return jnp.where(on, jnp.maximum(out, 0.0), 0.0)


# --- conversion ---------------------------------------------------------------------------------------------------

def _screen12(delta):
    big = delta > 1.4
    f = 42.038 - 8.29 * jnp.log(jnp.where(big, delta, 1.0) + 0.958)
    return (jnp.where(big, f, 42.184 - delta * (7.444 - 1.623 * delta)),
            jnp.where(big, f, 41.326 - delta * (5.848 - 0.902 * delta)))


def _phi12(delta):
    big = delta > 1.4
    p1 = jnp.where(big, 21.0190 - 4.145 * jnp.log(jnp.where(big, delta, 1.0) + 0.958),
                   20.806 - delta * (3.190 - 0.5710 * delta))
    return p1, jnp.where(big, p1, 20.234 - delta * (2.126 - 0.0903 * delta))


def _lpm(tab, eps, eg, s1, ils1, elpm):
    dt = eg.dtype
    sp = jnp.sqrt(0.125 * elpm / (eps * eg * (1.0 - eps)))
    h = jnp.log(jnp.maximum(sp, jnp.finfo(dt).tiny)) * ils1
    xi = jnp.where(sp > 1.0, 1.0, jnp.where(sp > s1, 1.0 + h - 0.08 * (1.0 - h) * h * (2.0 - h) * ils1, 2.0))
    shat = sp / jnp.sqrt(xi)
    g, p = tab.lpm_g.astype(dt), tab.lpm_p.astype(dt)
    v = jnp.clip(shat, 0.0, G._LPM_S_LIMIT * (1 - 1e-6)) * G._LPM_S_DELTA
    i = jnp.clip(v.astype(jnp.int32), 0, g.shape[0] - 2)
    f = v - i
    s4 = jnp.maximum(shat, 1e-3) ** 4
    inside = shat < G._LPM_S_LIMIT
    gs = jnp.where(inside, g[i] + (g[i + 1] - g[i]) * f, 1.0 - 0.0230655 / s4)
    ps = jnp.where(inside, p[i] + (p[i + 1] - p[i]) * f, 1.0 - 0.01190476 / s4)
    xi = jnp.where((xi * ps > 1.0) | (shat > 0.57), 1.0 / ps, xi)
    return xi, gs, ps


def _conv_eps(key, tab, eg, par, elpm):
    """(eps, open) per lane: Butcher-Messel energy fraction; par [n, 7] the lane's element constants."""
    dt = eg.dtype
    dfac0, logz13, fc, dmax_lo, dmax_hi, s1, ils1 = [par[:, k].astype(dt) for k in range(7)]
    eps0 = ME / eg
    small = eg < G.CONV_EG_SMALL
    coul = eg > G.CONV_COULOMB_EMIN
    lpm = eg > G.CONV_LPM_EMIN
    dfac = dfac0 * eps0
    dmin = 4.0 * dfac
    fz = 8.0 * logz13 + jnp.where(coul, 8.0 * fc, 0.0)
    epsp = 0.5 - 0.5 * jnp.sqrt(jnp.clip(1.0 - dmin / jnp.where(coul, dmax_hi, dmax_lo), 0.0, None))
    emin = jnp.maximum(eps0, epsp)
    rng_ = 0.5 - emin
    f10, f20 = _screen12(dmin)
    f10, f20 = f10 - fz, f20 - fz
    n1 = jnp.maximum(f10 * rng_ * rng_, 0.0)
    n2 = jnp.maximum(1.5 * f20, 0.0)
    cond = n1 / jnp.where(n1 + n2 > 0, n1 + n2, 1.0)
    n = eg.shape[0]

    def body(i, carry):
        eps, done = carry
        u = jax.random.uniform(jax.random.fold_in(key, i), (3, n), dtype=dt)
        first = cond > u[0]
        e = jnp.where(first, 0.5 - rng_ * jnp.cbrt(u[1]), emin + rng_ * u[1])
        e = jnp.clip(e, emin, 0.5)
        delta = dfac / (e * (1.0 - e))
        sf1, sf2 = _screen12(delta)
        g = jnp.where(first, (sf1 - fz) / f10, (sf2 - fz) / f20)
        xi, gs, ps = _lpm(tab, e, eg, s1, ils1, elpm)
        p1, p2 = _phi12(delta)
        gl = jnp.where(first, xi * ((2.0 * ps + gs) * p1 - gs * p2 - ps * fz) / f10,
                       xi * ((ps + 0.5 * gs) * p1 + 0.5 * gs * p2 - 0.5 * (gs + ps) * fz) / f20)
        g = jnp.where(lpm, gl, g)
        ok = g >= u[2]
        return jnp.where(done, eps, e), done | ok

    eps, done = lax.fori_loop(0, CONV_ROUNDS, body, (jnp.full(n, 0.5, dt), small))
    us = jax.random.uniform(jax.random.fold_in(key, CONV_ROUNDS + 1), (n,), dtype=dt)
    return jnp.where(small, eps0 + (0.5 - eps0) * us, eps), ~done


def tsai_cost(key, tkin):
    """G4ModifiedTsai::SampleCosTheta; returns (cost, open)."""
    cost, _, op = tsai_angle(key, tkin)
    return cost, op


def tsai_angle(key, tkin):
    """G4ModifiedTsai::SampleCosTheta; returns (cost, 1 - cost, open), 1 - cost = 2 u^2 / umax^2 exact at small
    angles in float32."""
    dt = tkin.dtype
    umax = 2.0 * (1.0 + tkin / ME)
    n = tkin.shape[0]

    def body(i, carry):
        uu, done = carry
        r = jax.random.uniform(jax.random.fold_in(key, i), (3, n), dtype=dt)
        v = -jnp.log(jnp.maximum(r[0] * r[1], jnp.finfo(dt).tiny))
        v = jnp.where(G.TSAI_BORDER > r[2], v * G.TSAI_A1, v * (G.TSAI_A1 / 3.0))
        return jnp.where(done, uu, v), done | (v <= umax)

    u, done = lax.fori_loop(0, TSAI_ROUNDS, body, (jnp.zeros(n, dt), jnp.zeros(n, bool)))
    u = jnp.minimum(u, umax)
    omc = 2.0 * u * u / (umax * umax)
    return 1.0 - omc, omc, ~done


def sample_conv(key, tab, eg, mat, u=None, model="option0", conversion_type=0, explowlim_cut=True):
    """Conversion final state: dict of ke_minus, ke_plus, dir_minus, dir_plus, omc_minus, omc_plus (1 - cos of each
    lepton's angle, which also sets the directions: exact at small angles in float32), Z and open (lanes whose
    rejection loops ran out of rounds). model "option4" (G4BetheHeitler5DModel) adds ke_recoil, dir_recoil and
    triplet; see gammasec.sample_conv. model, conversion_type and explowlim_cut are static."""
    if model == "option4":
        return _sample_conv_option4(key, tab, eg, mat, u, conversion_type, explowlim_cut)
    if model != "option0":
        raise ValueError(f"model must be 'option0' or 'option4', not {model!r}")
    dt = eg.dtype
    n = eg.shape[0]
    k = jax.random.split(key, 6)
    j, w = _node(tab, eg)
    ie = SJ._pick_element(jax.random.uniform(k[0], (n,), dtype=dt), tab.cv_cum.astype(dt), j, w, mat)
    par = tab.el_par[mat, ie]
    z = tab.el_z[mat, ie].astype(dt)
    eps, op = _conv_eps(k[1], tab, eg, par, tab.e_lpm[mat].astype(dt))
    swap = jax.random.uniform(k[2], (n,), dtype=dt) > 0.5
    em = jnp.where(swap, 1.0 - eps, eps) * eg
    ke_m = jnp.maximum(em - ME, 0.0)
    ke_p = jnp.maximum(eg - em - ME, 0.0)
    u = jnp.tile(jnp.array([0.0, 0.0, 1.0], dt), (n, 1)) if u is None else u
    phi = (2.0 * np.pi) * jax.random.uniform(k[3], (n,), dtype=dt)
    cm, wm, om = tsai_angle(k[4], ke_m)
    cp, wp, opp = tsai_angle(k[5], ke_p)
    return dict(ke_minus=ke_m, ke_plus=ke_p, dir_minus=SJ.direction(cm, phi, u, wm),
                dir_plus=SJ.direction(cp, phi + np.pi, u, wp), omc_minus=wm, omc_plus=wp, Z=z, open=op | om | opp)


# --- option 4: G4BetheHeitler5DModel --------------------------------------------------------------------------------
#
# The same proposal and the same pdf as gammasec.bh5d_trial, written so that float32 keeps them: Geant4 builds the lab
# kinematics by boosting from the centre-of-mass and pair frames and evaluates the DCS from the lab vectors, which
# cancels away up to 12 digits at 1 GeV (the recoil momentum is the small difference of two boosted ones, the leptons'
# angles are 1 - cos theta of order (m/E)^2, and the bracket of the DCS vanishes as q^2 by gauge invariance). Here
#   * the recoil's lab momentum comes from x1 = (1 + cos Theta_cms)/2 directly:
#       q_z = (W^2 / 2 sqrt(s)) (M gamma + E_r*) / (gamma (beta E_r* + p_r*)) + 2 x1 gamma p_r*,  q_perp = p_r* sin Theta;
#   * the leptons are boosted from the pair frame to the lab in one step (pair-frame axes parallel to the lab's: a
#     rotation of Geant4's pair-frame axes, which leaves the uniform proposal and hence the distribution unchanged),
#     with the backward-going pieces in their difference-of-squares form;
#   * the DCS bracket is rewritten, identically, as 4 |V|^2 - q^2 |u+ - u-|^2 - 2 k^2 q_perp^2 / (D+ D-), with
#     u = p_perp / D, D = E - p_z = (m^2 + p_perp^2) / (E + p_z) and the gauge cancellation of
#     V = E- u+ + E+ u- = p+_perp (E- D- - E+ D+) / (D+ D-) - E+ q_perp / D- done analytically through
#     E- D- - E+ D+ = (p-_perp^2 - p+_perp^2) / 2 + (m^2 + p-_perp^2) d- - (m^2 + p+_perp^2) d+,  d = D / 2(E + p_z),
#     p-_perp^2 - p+_perp^2 = -(p-_perp - p+_perp) . q_perp.
# The test checks this DCS against Geant4's expression on the reference's own events.

BH5D_REPS = 4          # proposals per lane and round
BH5D_ROUNDS = 5000     # rounds at most; the loop stops when every lane has accepted (acceptance: 1 % to 1 GeV,
                       # 1e-3 at 10 GeV, 1e-4 at 100 GeV nuclear, where lanes start to stay open)


def _cross(a, b):
    return jnp.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
                      a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], -1)


def _dot(a, b):
    return jnp.sum(a * b, -1)


def bh5d_dcs(eg, Z, triplet, pp, pm, qperp, q):
    """betheheitler * FormFactor of gammasec.bh5d_dcs from the lab momenta pp, pm [n, 3] of e+ and e- (photon along
    +z), the recoil's transverse momentum qperp [n, 2] and its momentum q [n]; cancellation-free."""
    dt = eg.dtype
    m2 = ME * ME
    tiny = jnp.finfo(dt).tiny

    def lepton(p):
        pt2 = p[:, 0] ** 2 + p[:, 1] ** 2
        e = jnp.sqrt(m2 + pt2 + p[:, 2] ** 2)
        fwd = p[:, 2] >= 0
        epz = e + p[:, 2]
        d = jnp.where(fwd, (m2 + pt2) / jnp.where(fwd, epz, 1.0), e - p[:, 2])
        ed = jnp.where(fwd, e * d, e * (e - p[:, 2]))
        return e, pt2, d, ed, fwd, (m2 + pt2) * d / (2.0 * jnp.where(fwd, epz, 1.0))

    ep, ptp2, dp, edp, fp, cp = lepton(pp)
    em, ptm2, dm, edm, fm, cm = lepton(pm)
    ptp, ptm = pp[:, :2], pm[:, :2]
    q = jnp.maximum(q, tiny)
    dpt2 = -_dot(ptm - ptp, qperp)                              # p-perp^2 - p+perp^2
    ded = jnp.where(fp & fm, 0.5 * dpt2 + cm - cp, edm - edp)  # E- D- - E+ D+
    dd = dp * dm
    vq = (ptp * (ded / dd)[:, None] - (ep / dm)[:, None] * qperp) / q[:, None]
    du = ptp / dp[:, None] - ptm / dm[:, None]
    qt2q2 = _dot(qperp, qperp) / (q * q)
    br = 4.0 * _dot(vq, vq) - _dot(du, du) - 2.0 * eg * eg * qt2q2 / dd     # bracket / q^2
    dunpol = -m2 / (eg * eg * eg * q * q) * br
    iz13 = Z ** (-1.0 / 3.0)
    nun = G.BH5D_FACTOR1 * iz13 * iz13 * q
    ff_t = jnp.where(nun < 1.0, jnp.where(nun < 0.01, (13.8 - 55.4 * jnp.sqrt(nun)) * nun,
                                          jnp.sqrt(jnp.clip(1.0 - (nun - 1.0) ** 2, 0.0, None))), 1.0)
    aff = 1.0 / (1.0 + (217.0 * q * iz13) ** 2)
    ff = jnp.where(triplet, ff_t, (1.0 - aff) * (1.0 - aff))
    return dunpol * G.BH5D_FACTOR * ff


def _boost_lepton(sign, n_star, pstar, estar, ph, pmag, epair, w):
    """Lab momentum [n, 3] of the lepton with pair-frame direction sign * n_star, boosted by the pair (unit
    direction ph, momentum pmag, energy epair, mass w)."""
    m2 = ME * ME
    c = sign * _dot(n_star, ph)
    s2 = _dot(_cross(n_star, ph), _cross(n_star, ph))
    ppar = pstar * c
    back = ppar < 0
    den = pmag * estar + epair * jnp.abs(ppar)
    num = pmag * pmag * (m2 + pstar * pstar * s2) - w * w * ppar * ppar
    lpar = jnp.where(back, num / jnp.where(den > 0, den, 1.0), epair * ppar + pmag * estar) / w
    perp = (sign * pstar)[:, None] * (n_star - (sign * c)[:, None] * ph)
    return perp + lpar[:, None] * ph


def bh5d_trial(r, eg, Z, M, triplet, explowlim_cut=True):
    """One proposal from the uniforms r [6, n] (the same variables as gammasec.bh5d_trial): (pp, pm, rec [n, 3],
    pdf, ymax), lab frame with the photon along +z. explowlim_cut as gammasec.bh5d_trial (static)."""
    dt = eg.dtype
    tiny = jnp.finfo(dt).tiny
    m = ME
    rm = jnp.where(triplet, ME, M)
    s_cms = rm * (2.0 * eg + rm)
    sqrts = jnp.sqrt(s_cms)
    wmin = 2.0 * m
    wmax = 2.0 * rm * eg / (sqrts + rm)
    lnr = jnp.log(wmax / wmin)
    thr = jnp.where(triplet, G.BH5D_TR_THRESHOLD, 2.0 * (m * m / M + m))
    avail = eg - thr
    le = jnp.log(avail)
    par = [jnp.where(triplet, t, v) for t, v in zip(G.BH5D_TR, G.BH5D_NU)]
    qq = avail / par[9]
    ymax = 1.5 * (par[0] * jnp.exp((par[2] + le * par[4]) * le) / (par[1] + jnp.exp(par[3] * le)
                                                                    + jnp.exp(par[5] * le))
                  * (1.0 + par[7] * jnp.exp(par[8] * jnp.log(Z)) * qq / (1.0 + qq)))
    xu, xl = G.BH5D_XU1, G.BH5D_XL1
    xu1 = jnp.where(le > xu[2], xu[0] + xu[1] * le, xu[0] + xu[2] * xu[1])
    xl1 = jnp.where(le > xl[2], xl[0] + xl[1] * le, xl[0] + xl[2] * xl[1])
    corr = 1.0 / (G.BH5D_CORR_INDEX + 1.0)
    X1 = jnp.exp(jnp.log(jnp.maximum(r[0], tiny)) * corr)
    z1 = xl1 + (xu1 - xl1) * r[1]
    x1 = jax.nn.sigmoid(z1)                                   # (1 + cos Theta) / 2
    x1c = jax.nn.sigmoid(-z1)                                 # (1 - cos Theta) / 2
    z2 = X1 * X1 * lnr
    w = wmin * jnp.exp(z2)
    th_l = np.pi * r[2]
    ctl, stl = jnp.cos(th_l), jnp.sin(th_l)
    ph_l = 2.0 * np.pi * r[3] - np.pi
    ph_r = 2.0 * np.pi * r[4] - np.pi
    # centre-of-mass recoil and its lab momentum
    erec = (s_cms + rm * rm - w * w) / (2.0 * sqrts)
    abp = jnp.maximum((2.0 * eg * rm - w * w + 2.0 * w * rm) * (2.0 * eg * rm - w * w - 2.0 * w * rm), 0.0)
    prs = jnp.sqrt(abp) / (2.0 * sqrts)
    gam = (eg + rm) / sqrts
    bgam = eg / sqrts
    qt = prs * 2.0 * jnp.sqrt(x1 * x1c)
    qz = (w * w / (2.0 * sqrts)) * (rm * gam + erec) / (gam * (bgam / gam * erec + prs)) + 2.0 * x1 * gam * prs
    qperp = jnp.stack([qt * jnp.cos(ph_r), qt * jnp.sin(ph_r)], -1)
    q2 = qt * qt + qz * qz
    q = jnp.sqrt(q2)
    trec = q2 / (jnp.sqrt(q2 + rm * rm) + rm)
    rec = jnp.concatenate([qperp, qz[:, None]], -1)
    # the pair and its leptons
    epair = eg - trec
    pvec = jnp.concatenate([-qperp, (eg - qz)[:, None]], -1)
    pmag = jnp.sqrt(_dot(pvec, pvec))
    ph = pvec / pmag[:, None]
    estar = 0.5 * w
    pstar = jnp.sqrt(jnp.maximum((estar - m) * (estar + m), 0.0))
    n_star = jnp.stack([stl * jnp.cos(ph_l), stl * jnp.sin(ph_l), ctl], -1)
    pp = _boost_lepton(1.0, n_star, pstar, estar, ph, pmag, epair, w)
    pm = _boost_lepton(-1.0, n_star, pstar, estar, ph, pmag, epair, w)
    # pdf: Norme, the Jacobians, the DCS, RecoilMass / sqrt(s), and the proposal density
    jac0 = x1 * x1c
    jac1 = 2.0 * X1 * lnr * w
    cross = prs * pstar * jac0 * jac1 * stl * bh5d_dcs(eg, Z, triplet, pp, pm, qperp, q) * rm / sqrts
    pdf = cross * (xu1 - xl1) / jnp.exp(G.BH5D_CORR_INDEX * jnp.log(X1))
    if explowlim_cut:
        pdf = jnp.where(z1 > G.BH5D_EXPLOWLIM, pdf, 0.0)
    return pp, pm, rec, pdf, ymax


def _unit(p):
    n = jnp.sqrt(_dot(p, p))
    return p / jnp.where(n > 0, n, 1.0)[:, None]


def sample_bh5d(key, eg, Z, M, triplet, u=None, explowlim_cut=True):
    """G4BetheHeitler5DModel final state for lanes eg [n] on elements Z, M [n] with the triplet flags [n]: dict of
    ke_minus, ke_plus, dir_minus, dir_plus, omc_minus, omc_plus (1 - cos to the photon, from the transverse momentum:
    exact at small angles in float32; the directions keep the angle in their transverse components too), ke_recoil,
    dir_recoil, open. Each round makes BH5D_REPS proposals per
    lane; the loop runs until every lane accepts or BH5D_ROUNDS rounds; an open lane keeps zero momenta."""
    dt = eg.dtype
    n = eg.shape[0]
    Z = Z.astype(dt)
    M = M.astype(dt)
    z3 = jnp.zeros((n, 3), dt)

    reps = BH5D_REPS
    egr, Zr, Mr, tr_ = (jnp.tile(a, reps) for a in (eg, Z, M, triplet))

    def cond(c):
        i, done = c[0], c[1]
        return (i < BH5D_ROUNDS) & ~jnp.all(done)

    def body(c):
        i, done, pp, pm, rec = c
        r = jax.random.uniform(jax.random.fold_in(key, i), (6, reps * n), dtype=dt)
        tp, tm, tr, pdf, ymax = bh5d_trial(r, egr, Zr, Mr, tr_, explowlim_cut)
        ok = (~(pdf < ymax * r[5])).reshape(reps, n)
        first = jnp.argmax(ok, 0)                              # each lane's first accepted proposal of the round
        hit = jnp.any(ok, 0)
        pick = lambda a: a.reshape(reps, n, 3)[first, jnp.arange(n)]   # noqa: E731
        take = (~done & hit)[:, None]
        return (i + 1, done | hit, jnp.where(take, pick(tp), pp), jnp.where(take, pick(tm), pm),
                jnp.where(take, pick(tr), rec))

    _, done, pp, pm, rec = lax.while_loop(cond, body, (jnp.int32(0), jnp.zeros(n, bool), z3, z3, z3))
    u = jnp.tile(jnp.array([0.0, 0.0, 1.0], dt), (n, 1)) if u is None else u
    rm = jnp.where(triplet, ME, M)

    def ke(p, mass):
        p2 = _dot(p, p)
        return p2 / (jnp.sqrt(p2 + mass * mass) + mass)

    return dict(ke_minus=ke(pm, ME), ke_plus=ke(pp, ME), dir_minus=SJ.rotate_uz(u, _unit(pm)),
                dir_plus=SJ.rotate_uz(u, _unit(pp)), omc_minus=omc_of(pm), omc_plus=omc_of(pp), ke_recoil=ke(rec, rm),
                dir_recoil=SJ.rotate_uz(u, _unit(rec)), open=~done)


def omc_of(p):
    """1 - cos of the angle of the momenta p [n, 3] to +z without the cancellation (gammasec.omc_of)."""
    pt2 = p[:, 0] ** 2 + p[:, 1] ** 2
    pm = jnp.sqrt(pt2 + p[:, 2] ** 2)
    fwd = p[:, 2] >= 0
    den = jnp.where(fwd, pm * (pm + p[:, 2]), pm)
    return jnp.where(fwd, pt2, pm - p[:, 2]) / jnp.where(den > 0, den, 1.0)


def _sample_conv_option4(key, tab, eg, mat, u, conversion_type, explowlim_cut):
    dt = eg.dtype
    n = eg.shape[0]
    k = jax.random.split(key, 3)
    j, w = _node(tab, eg)
    ie = SJ._pick_element(jax.random.uniform(k[0], (n,), dtype=dt), tab.cv_cum.astype(dt), j, w, mat)
    z = tab.el_z[mat, ie].astype(dt)
    mass = tab.el_mass[mat, ie].astype(dt)
    if conversion_type == 1:
        trip = jnp.zeros(n, bool)
    elif conversion_type == 0:
        trip = (eg > G.BH5D_TR_THRESHOLD) & (jax.random.uniform(k[1], (n,), dtype=dt) * (z + 1.0) < 1.0)
    elif conversion_type == 2:
        trip = jnp.ones(n, bool)
    else:
        raise ValueError("conversion_type must be 0, 1 or 2")
    below = eg <= jnp.where(trip, G.BH5D_TR_THRESHOLD, 2.0 * (ME * ME / mass + ME))
    egs = jnp.where(below, 4.0 * ME, eg)                       # lanes below threshold: open, no physics
    d = sample_bh5d(k[2], egs, z, mass, trip, u, explowlim_cut)
    d["open"] = d["open"] | below
    d["triplet"] = trip
    d["Z"] = z
    return d


# --- Compton ------------------------------------------------------------------------------------------------------

def sample_compton(key, eg, u=None):
    """Compton final state: dict of e_gamma, dir_gamma, ke_e, dir_e, open."""
    dt = eg.dtype
    n = eg.shape[0]
    e0m = eg / ME
    eps0 = 1.0 / (1.0 + 2.0 * e0m)
    eps0sq = eps0 * eps0
    al1 = -jnp.log(eps0)
    al2 = al1 + 0.5 * (1.0 - eps0sq)

    def body(i, carry):
        eps, done = carry
        r = jax.random.uniform(jax.random.fold_in(key, i), (3, n), dtype=dt)
        first = al1 > al2 * r[0]
        e = jnp.where(first, jnp.exp(-al1 * r[1]), jnp.sqrt(eps0sq + (1.0 - eps0sq) * r[1]))
        oc = (1.0 - e) / (e * e0m)
        ok = 1.0 - e * oc * (2.0 - oc) / (1.0 + e * e) >= r[2]
        return jnp.where(done, eps, e), done | ok

    eps, done = lax.fori_loop(0, COMPTON_ROUNDS, body, (jnp.ones(n, dt), jnp.zeros(n, bool)))
    omc = (1.0 - eps) / (eps * e0m)
    cost = 1.0 - omc
    u = jnp.tile(jnp.array([0.0, 0.0, 1.0], dt), (n, 1)) if u is None else u
    phi = (2.0 * np.pi) * jax.random.uniform(jax.random.fold_in(key, COMPTON_ROUNDS + 1), (n,), dtype=dt)
    dg = SJ.direction(cost, phi, u, omc)
    e1 = eps * eg
    pe = eg[:, None] * u - e1[:, None] * dg
    pn = jnp.linalg.norm(pe, axis=1)[:, None]
    de = jnp.where(pn > 0, pe / jnp.where(pn > 0, pn, 1.0), u)     # eps = 1 (no transfer): along the photon
    return dict(e_gamma=e1, dir_gamma=dg, ke_e=eg - e1, dir_e=de, open=~done)
