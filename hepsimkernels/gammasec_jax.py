"""JAX twin of gammasec: photon conversion and Compton rates and final states in fixed-shape lanes, float32 or float64.

Same distributions as the NumPy reference (which follows the Geant4 algorithms draw for draw); the draws differ:
  * rates: per-material tables of the reference's cross sections on a photon-energy grid (NODES_PER_DECADE per decade,
    exact nodes at the 30 GeV and 100 GeV switches of G4PairProductionRelModel), linear in ln E;
  * conversion: the element from the interpolated shares; the model's Butcher-Messel rejection (and the LPM functions
    above 100 GeV, from the same 0.01-step table) in CONV_ROUNDS fixed rounds;
  * Tsai angles and Compton energy: the model's rejection loops in TSAI_ROUNDS and COMPTON_ROUNDS fixed rounds.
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
    g, p = G._lpm_table()
    return GamTable(jnp.asarray(np.log(e)), jnp.asarray(rate), jnp.asarray(cum), jnp.asarray(el_z),
                    jnp.asarray(el_par), jnp.asarray(elpm), jnp.asarray(g), jnp.asarray(p))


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


def sample_conv(key, tab, eg, mat, u=None):
    """Conversion final state: dict of ke_minus, ke_plus, dir_minus, dir_plus, omc_minus, omc_plus (1 - cos of each
    lepton's angle, which also sets the directions: exact at small angles in float32), Z and open (lanes whose
    rejection loops ran out of rounds)."""
    dt = eg.dtype
    n = eg.shape[0]
    k = jax.random.split(key, 6)
    j, w = _node(tab, eg)
    ie = SJ._pick_element(jax.random.uniform(k[0], (n,), dtype=dt), tab.cv_cum.astype(dt), j, w, mat)
    par = tab.el_par[mat, ie]
    z = tab.el_z[mat, ie].astype(dt)
    eps, op = _conv_eps(k[1], tab, eg, par, tab.e_lpm.astype(dt)[mat])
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
