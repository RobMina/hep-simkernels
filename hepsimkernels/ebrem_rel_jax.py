"""JAX twin of ebrem_rel (Geant4 11.3.2 G4eBremsstrahlungRelModel with LPM) in fixed-shape lanes, float32 or float64.

Same model as the NumPy reference, evaluated on the device:
  * the DCS f(y) (screening functions, or the LPM form above the material's LPM threshold) in closed form, the LPM
    G(s), phi(s) from the same 0.01-step table (passed as operands);
  * the restricted loss and the cross sections by the model's Gauss-Legendre rule, with fixed loops of DEDX_SUBS and
    XSEC_SUBS sub-intervals masked to the model's own count (int(20 k_max / E) + 3 <= 23; int(0.45 ln(T / k_cut)) + 4,
    enough up to T / k_cut = e^44, which `table` checks for its cuts up to T = 100 TeV, Geant4's default maximum; a
    smaller explicit k_cut is the caller's to keep in range);
  * the element by its share of the cross section; the photon energy by the model's rejection in a device loop until
    every lane accepts (at most K_ROUNDS rounds; the acceptance is lowest where LPM suppresses most of the proposals);
  * the photon angle: G4Generator2BS by its rejection loop until every lane accepts (at most ANGLE_ROUNDS), or
    G4ModifiedTsai (gammasec_jax.tsai_angle); 1 - cos is returned with the cosine, so angles of order 1 / gamma
    survive in float32.
Every kernel returns an `open` flag for lanes still unaccepted after the cap (they keep their last proposal); the
tests check it stays zero. A material table (RelTable, from `table`) holds each material's elements, its production
cut k_cut and the process-table factors at the 1 GeV switch. Every function computes in the dtype of its energy
argument; nothing leaves the device.
"""
from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from .eloss import ME
from . import ebrem_rel as R
from . import gammasec_jax as GJ
from . import musecondaries_jax as SJ
from . import precision as dprec

jax.config.update("jax_enable_x64", True)

DEDX_SUBS = 23
XSEC_SUBS = 24
K_ROUNDS = 20_000
ANGLE_ROUNDS = 1_000
_KCUT_MIN = 1e8 * float(np.exp(-44.0))   # T / k_cut <= e^44 at 100 TeV (XSEC_SUBS)
_SQRT2 = float(np.sqrt(2.0))      # a Python float: weak-typed in float32 kernels
_GL_X = tuple(float(x) for x in R._XGL)
_GL_W = tuple(float(w) for w in R._WGL)


class RelTable(NamedTuple):
    el_n: object       # [nmat, nel] atoms per mm3 (0 for padding)
    el_z: object       # [nmat, nel] Z (1 for padding)
    el_par: object     # [nmat, nel, 10] ebrem_rel.ELPAR
    el_complete: object  # [nmat, nel] bool: Z < 5 (complete screening)
    dens: object       # [nmat] k_p^2 / E^2
    e_lpm: object      # [nmat] LPM energy [MeV]
    lpm_thr: object    # [nmat] LPM threshold on the total energy [MeV] (inf without LPM)
    kcut: object       # [nmat] photon production cut [MeV]
    del_dedx: object   # [nmat] process-table delta of the loss [MeV] (smooth=True)
    del_xs: object     # [nmat] process-table delta of the cross section [MeV]
    lpm_g: object      # [201]
    lpm_p: object      # [201]


def table(mats, kcut, positron=False, lpm=True):
    """RelTable of materials mats with photon cuts kcut [MeV] (a number or one per material). The process-table deltas
    use the Seltzer-Berger loss and cross section at 1 GeV (positron: with the positron factor)."""
    kcuts = np.broadcast_to(np.asarray(kcut, float), (len(mats),))
    if np.any(kcuts < _KCUT_MIN):
        raise ValueError(f"kcut must be at least {_KCUT_MIN:.3g} MeV (XSEC_SUBS sub-intervals up to T = 100 TeV)")
    nel = max(len(m.fractions) for m in mats)
    el_n, el_z = np.zeros((len(mats), nel)), np.ones((len(mats), nel))
    el_par = np.tile(np.array([R.element_data(1)[k] for k in R.ELPAR]), (len(mats), nel, 1))
    el_c = np.ones((len(mats), nel), bool)
    dens, elpm, thr, ddx, dxs = (np.zeros(len(mats)) for _ in range(5))
    for i, (m, kc) in enumerate(zip(mats, kcuts)):
        for j, (Z, n) in enumerate(R.atoms(m)):
            d = R.element_data(Z)
            el_n[i, j], el_z[i, j], el_c[i, j] = n, Z, d["complete"]
            el_par[i, j] = [d[k] for k in R.ELPAR]
        dens[i], elpm[i], thr[i] = R.material_consts(m, lpm)
        ddx[i] = (R._smooth_factor(m, R.T_SWITCH, kc, "dedx", lpm, positron)[0] - 1.0) * R.T_SWITCH
        dxs[i] = (R._smooth_factor(m, R.T_SWITCH, kc, "xsec", lpm, positron)[0] - 1.0) * R.T_SWITCH
    g, p = R.lpm_table()
    return RelTable(el_n, el_z, el_par, el_c, dens, elpm, thr, kcuts.copy(), ddx, dxs, g, p)


def _cast(tab, dt):
    # the dtype attribute, not np.asarray: a table cast once inside a trace holds tracers
    return RelTable(*(jnp.asarray(v) if jnp.result_type(v) == jnp.bool_ else jnp.asarray(v, dt) for v in tab))


# --- DCS -----------------------------------------------------------------------------------------------------------

def _lpm_gs_phis(tab, s):
    v = jnp.clip(s, 0.0, R.LPM_S_LIMIT) * R.LPM_S_DELTA
    i = jnp.minimum(v.astype(jnp.int32), tab.lpm_g.shape[0] - 2)
    f = v - i
    s4 = jnp.maximum(s, 1.0) ** 4           # the asymptotic branch is used for s >= 2 only
    inside = s < R.LPM_S_LIMIT
    gs = jnp.where(inside, (tab.lpm_g[i + 1] - tab.lpm_g[i]) * f + tab.lpm_g[i], 1.0 - 0.0230655 / s4)
    ps = jnp.where(inside, (tab.lpm_p[i + 1] - tab.lpm_p[i]) * f + tab.lpm_p[i], 1.0 - 0.01190476 / s4)
    return gs, ps


def _fy(tab, par, complete, k, etot, dcorr, on, e_lpm):
    """f(y) of the model (ComputeDXSectionPerAtom, or ComputeRelDXSectionPerAtom where `on`), elementwise; par [..., 10]
    the element constants of each lane."""
    zf1, zf2, fz, logz, invz, gf, ef, s1, ils1, ils1c = (par[..., i] for i in range(10))
    tiny = dprec.tiny_of(k.dtype)
    emk = jnp.maximum(etot - k, tiny)
    y = k / etot
    onemy = emk / etot
    # without LPM: complete screening (Z < 5) or Tsai's screening functions
    dum0 = onemy + 0.75 * y * y
    dum1 = k / (etot * emk)
    gam, eps = dum1 * gf, dum1 * ef
    g2, e2 = gam * gam, eps * eps
    phi1 = 16.863 - 2.0 * jnp.log1p(0.311877 * g2) + 2.4 * jnp.exp(-0.9 * gam) + 1.6 * jnp.exp(-1.5 * gam)
    phi1m2 = 2.0 / (3.0 + 19.5 * gam + 18.0 * g2)
    psi1 = 24.34 - 2.0 * jnp.log1p(13.111641 * e2) + 2.8 * jnp.exp(-8.0 * eps) + 1.2 * jnp.exp(-29.2 * eps)
    psi1m2 = 2.0 / (3.0 + 120.0 * eps + 1200.0 * e2)
    scr = (dum0 * ((0.25 * phi1 - fz) + (0.25 * psi1 - 2.0 * logz / 3.0) * invz)
           + 0.125 * onemy * (phi1m2 + psi1m2 * invz))
    nolpm = jnp.where(complete, dum0 * zf1 + onemy * zf2, scr)
    # with LPM (ComputeLPMfunctions); y / ((1 - y) E) = k / ((E - k) E)
    sp = jnp.sqrt(0.125 * e_lpm * dum1)
    h = jnp.log(jnp.maximum(sp, tiny)) * ils1c
    xisp = jnp.where(sp > 1.0, 1.0, jnp.where(sp > _SQRT2 * s1,
                                              1.0 + h - 0.08 * (1.0 - h) * h * (2.0 - h) * ils1c, 2.0))
    shat = sp / jnp.sqrt(xisp) * (1.0 + dcorr / (k * k))
    xis = jnp.where(shat > 1.0, 1.0, jnp.where(shat > s1, 1.0 + jnp.log(jnp.maximum(shat, tiny)) * ils1, 2.0))
    gs, ps = _lpm_gs_phis(tab, shat)
    xis = jnp.where((xis * ps > 1.0) | (shat > 0.57), 1.0 / jnp.where(ps > 0, ps, 1.0), xis)
    d0 = 0.25 * y * y
    withlpm = xis * (d0 * gs + (onemy + 2.0 * d0) * ps) * zf1 + onemy * zf2
    return jnp.maximum(jnp.where(on, withlpm, nolpm), 0.0)


def _lanes(tab, imat, T):
    """Per-lane material quantities: (etot, dcorr, LPM on, e_lpm, el_n [nel, n], el_z, el_par [nel, n, 10],
    complete)."""
    etot = T + ME
    dens = tab.dens[imat]
    on = etot > tab.lpm_thr[imat]
    return (etot, dens * etot * etot, on, tab.e_lpm[imat], tab.el_n[imat].T, tab.el_z[imat].T,
            jnp.moveaxis(tab.el_par[imat], 1, 0), tab.el_complete[imat].T)


def _prep(tab, imat, T):
    dt = dprec.float_of(T)
    T = jnp.asarray(T, dt)
    imat = jnp.broadcast_to(jnp.asarray(imat, jnp.int32), T.shape)
    return _cast(tab, dt), imat, T, dt


def kdsdk(tab, imat, k, T, per_element=False):
    """k dsigma/dk of the material [mm-1] with the Ter-Mikaelian factor (ebrem_rel.kdsdk) at photon energies k for
    kinetic energies T (lanes); per_element: [nel, n] rows."""
    tab, imat, T, dt = _prep(tab, imat, T)
    k = jnp.asarray(k, dt)
    etot, dcorr, on, elpm, n, z, par, comp = _lanes(tab, imat, T)
    rows = n * R.BREM_FACTOR * z * z * _fy(tab, par, comp, k[None], etot[None], dcorr[None], on[None], elpm[None])
    rows = rows * (k * k / (k * k + dcorr))[None]
    return rows if per_element else rows.sum(axis=0)


def _check_smooth(kcut, smooth):
    if smooth and kcut is not None:
        raise ValueError("smooth=True uses the table's cut: pass kcut=None or build a table with this cut")


def dedx_restricted(tab, imat, T, kcut=None, smooth=False):
    """ComputeDEDXPerVolume [MeV/mm] below kcut (default: the material's cut in the table); zero below T_LOW. smooth:
    the process-table factor, which is computed at the table's cut, so it refuses another kcut."""
    _check_smooth(kcut, smooth)
    tab, imat, T, dt = _prep(tab, imat, T)
    kc = tab.kcut[imat] if kcut is None else jnp.asarray(kcut, dt)
    etot, dcorr, on, elpm, n, z, par, comp = _lanes(tab, imat, T)
    tmax = jnp.minimum(kc, T)
    amax = tmax / etot
    nsub = (20 * amax).astype(jnp.int32) + 3
    delta = amax / nsub

    def body(sub, acc):
        for x, w in zip(_GL_X, _GL_W):
            k = (sub.astype(dt) + x) * delta * etot
            f = _fy(tab, par, comp, k[None], etot[None], dcorr[None], on[None], elpm[None]) / (1.0 + dcorr / (k * k))
            acc = acc + jnp.where((sub < nsub)[None], w * f, 0.0)
        return acc

    acc = lax.fori_loop(0, DEDX_SUBS, body, jnp.zeros(n.shape, dt))
    out = jnp.sum(z * z * n * jnp.maximum(acc * (delta * etot)[None], 0.0), axis=0) * R.BREM_FACTOR
    out = jnp.where((T >= R.T_LOW) & (tmax > 0), jnp.maximum(out, 0.0), 0.0)
    return out * (1.0 + tab.del_dedx[imat] / T) if smooth else out


def _xsec_from(tab, par, comp, T, tmin, etot, dcorr, on, elpm, dt):
    """Integral of f / (1 + k_p^2 / k^2) d ln k from tmin to T, per element row [nel, n]."""
    amin = jnp.log(tmin / etot)
    amax = jnp.log(T / tmin)
    nsub = jnp.maximum(0.45 * amax, 0.0).astype(jnp.int32) + 4
    delta = amax / nsub

    def body(sub, acc):
        for x, w in zip(_GL_X, _GL_W):
            k = jnp.exp(amin + (sub.astype(dt) + x) * delta) * etot
            f = _fy(tab, par, comp, k[None], etot[None], dcorr[None], on[None], elpm[None]) / (1.0 + dcorr / (k * k))
            acc = acc + jnp.where((sub < nsub)[None], w * f, 0.0)
        return acc

    acc = lax.fori_loop(0, XSEC_SUBS, body, jnp.zeros(par.shape[:-1], dt))
    return jnp.maximum(acc * delta[None], 0.0)


def partial_xsec(tab, imat, T, kcut=None, kmax=None):
    """N_i sigma_i [mm-1] per element row [nel, n] for photons in [kcut, min(kmax, T)] (kcut default: the table's)."""
    tab, imat, T, dt = _prep(tab, imat, T)
    kc = tab.kcut[imat] if kcut is None else jnp.asarray(kcut, dt)
    etot, dcorr, on, elpm, n, z, par, comp = _lanes(tab, imat, T)
    tmin = jnp.minimum(kc, T)
    v = _xsec_from(tab, par, comp, T, tmin, etot, dcorr, on, elpm, dt)
    if kmax is not None:
        tmax = jnp.minimum(jnp.asarray(kmax, dt), T)
        part = tmax < T
        v = v - jnp.where(part[None], _xsec_from(tab, par, comp, T, jnp.where(part, tmax, tmin), etot, dcorr, on,
                                                 elpm, dt), 0.0)
        live_k = tmin < tmax
    else:
        live_k = tmin < T
    live = (T >= R.T_LOW) & live_k
    return jnp.where(live[None], n * z * z * R.BREM_FACTOR * jnp.maximum(v, 0.0), 0.0)


def xsec_per_mm(tab, imat, T, kcut=None, kmax=None, smooth=False):
    """CrossSectionPerVolume [mm-1]; smooth: the process-table factor, computed at the table's cut (refuses another
    kcut)."""
    _check_smooth(kcut, smooth)
    out = partial_xsec(tab, imat, T, kcut, kmax).sum(axis=0)
    if smooth:
        tab, imat, T, _ = _prep(tab, imat, T)
        out = out * (1.0 + tab.del_xs[imat] / T)
    return out


# --- final state ---------------------------------------------------------------------------------------------------

def sample_k(key, tab, imat, T):
    """Photon energies above the table's cut for tracks of kinetic energy T > cut: (k, Z, element index, open)."""
    tab, imat, T, dt = _prep(tab, imat, T)
    ksel, kloop = jax.random.split(key)
    part = partial_xsec(tab, imat, T)
    cum = jnp.cumsum(part, axis=0)
    u = jax.random.uniform(ksel, T.shape, dt) * cum[-1]
    el = jnp.minimum(jnp.sum(u[None] > cum, axis=0), cum.shape[0] - 1).astype(jnp.int32)
    par = tab.el_par[imat, el]
    comp = tab.el_complete[imat, el]
    z = tab.el_z[imat, el]
    etot, dcorr, on, elpm = T + ME, tab.dens[imat] * (T + ME) ** 2, T + ME > tab.lpm_thr[imat], tab.e_lpm[imat]
    kc = tab.kcut[imat]
    a = kc * kc + dcorr
    xr = jnp.log((T * T + dcorr) / a)
    fmax = par[:, 0] + par[:, 1]

    def cond(c):
        return (c[0] < K_ROUNDS) & ~jnp.all(c[2])

    def body(c):
        i, k, done = c
        r = jax.random.uniform(jax.random.fold_in(kloop, i), (2,) + T.shape, dt)
        g = jnp.minimum(jnp.sqrt(kc * kc + a * jnp.expm1(r[0] * xr)), T)
        acc = _fy(tab, par, comp, g, etot, dcorr, on, elpm) >= fmax * r[1]
        return i + 1, jnp.where(done, k, g), done | acc

    _, k, done = lax.while_loop(cond, body, (jnp.int32(0), kc + jnp.zeros_like(T), jnp.zeros(T.shape, bool)))
    return k, z, el, ~done


def angle_2bs(key, T, k, z):
    """G4Generator2BS: (cos, 1 - cos, open) of the photon relative to the parent."""
    dt = dprec.float_of(T)
    T, k, z = (jnp.asarray(a, dt) for a in (T, k, z))
    energy = T + ME
    ratio = (energy - k) / energy
    ratio1 = (1 + ratio) ** 2
    ratio2 = 1 + ratio * ratio
    gam = energy / ME
    beta = jnp.sqrt((gam - 1) * (gam + 1)) / gam
    fz = 0.00008116224 * jnp.cbrt(z) * jnp.cbrt(z + 1)
    ymax = 2 * beta * (1 + beta) * gam * gam

    def rej(y):
        y2 = (1 + y) ** 2
        x = 4 * y * ratio / y2
        return 4 * x - ratio1 - (ratio2 - x) * (jnp.log(fz) - 2 * jnp.log1p(y))   # fz / y2 underflows in float32

    gmax = jnp.maximum(rej(jnp.zeros_like(T)), rej(ymax))

    def cond(c):
        return (c[0] < ANGLE_ROUNDS) & ~jnp.all(c[2])

    def body(c):
        i, y, done = c
        u = jax.random.uniform(jax.random.fold_in(key, i), (2,) + T.shape, dt, minval=dprec.tiny_of(dt))
        yy = u[0] * ymax / (1 + ymax * (1 - u[0]))
        acc = (u[1] * gmax <= rej(yy)) & (yy <= ymax)
        return i + 1, jnp.where(done, y, yy), done | acc

    _, y, done = lax.while_loop(cond, body, (jnp.int32(0), jnp.zeros_like(T), jnp.zeros(T.shape, bool)))
    omc = 2 * y / ymax
    return 1 - omc, omc, ~done


def photon_angle(key, T, k, z, angle="2bs"):
    """(cos, 1 - cos, open): "2bs" (EM option 4) or "tsai" (G4ModifiedTsai on the kinetic energy, option 0)."""
    if angle == "2bs":
        return angle_2bs(key, T, k, z)
    if angle == "tsai":
        return GJ.tsai_angle(key, jnp.asarray(T, dprec.float_of(T)))
    raise ValueError(f"angle must be '2bs' or 'tsai', not {angle!r}")


def emit(key, T, d, k, z, angle="2bs"):
    """One emission per lane: (photon direction [n, 3], the parent's new direction (p d - k d_gamma, normalised),
    1 - cos of the photon angle, open)."""
    dt = dprec.float_of(T)
    T, k = jnp.asarray(T, dt), jnp.asarray(k, dt)
    d = jnp.asarray(d, dt)
    ka, kp = jax.random.split(key)
    cost, omc, op = photon_angle(ka, T, k, z, angle)
    phi = 2 * jnp.pi * jax.random.uniform(kp, T.shape, dt)
    dg = SJ.direction(cost, phi, d, omc)
    p = jnp.sqrt(T * (T + 2 * ME))
    de = p[:, None] * d - k[:, None] * dg
    return dg, de / jnp.linalg.norm(de, axis=1, keepdims=True), omc, op


def interact(key, tab, imat, T, d, angle="2bs"):
    """One bremsstrahlung interaction per lane (T above the material's cut): dict with k, Z, the photon and parent
    directions, the photon's 1 - cos and the open flag (energy or angle loop not converged)."""
    kk, ke = jax.random.split(key)
    k, z, _, open_k = sample_k(kk, tab, imat, T)
    dg, dn, omc, open_a = emit(ke, T, d, k, z, angle)
    return dict(k=k, z=z, dir_gamma=dg, dir_parent=dn, omc_gamma=omc, open=open_k | open_a)
