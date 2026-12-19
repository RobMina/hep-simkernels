"""JAX twin of emsc: the mixed (class II) e+- multiple scattering on the Goudsmit-Saunderson cross section of Geant4
11.3.2's EM option 4 (with its Mott correction, see emsc), for fixed-shape lanes inside a caller's jitted step.

``table(mats, tcuts, pcuts=None)`` takes from emsc, on the host, per material and charge: the soft/hard boundary
table and the first transport cross section (emsc's own tables), the log of the soft share of Sigma_1 on
(ln T, ln u_c), ln A and ln(Sigma_0 / N) on ln T, and the material's Mott rejection function on its 31 energies.
The device functions interpolate those tables, compute the Geant4 energy node of the rejection function
(G4GSMottCorrection) and evaluate it as emsc does:
    u_cut(tab, m, pos, T, max_hard_path=inf)    soft/hard boundary u_c (hard collisions every C1 lambda_1)
    soft_transport_xsec(tab, m, pos, T, uc)    Sigma_1 of the soft collisions (u < uc) [mm-1]
    hard_xsec(tab, m, pos, T, uc)              trial rate of hard collisions [mm-1] (accepted with R)
    rejection(tab, m, pos, T, u)               Mott rejection function R(T, u) of the material (maximum 1)
    sample_soft(key, tab, m, pos, T, length, uc)   u of the summed soft collisions over a length
    sample_hard(key, tab, m, pos, T, uc)       one hard trial per lane: (u, accepted)
    deflect(key, d, u)                         new directions, polar angle from u = 1 - cos (no cosine rounding)
Lanes: m (material index into ``mats``), pos (True for e+), T, length and uc are 1-D arrays of one length. Draws use
jax.random keys, so they differ from the NumPy samplers; the distributions do not. Computes in the dtype of T.
The interpolation in (ln T, ln u_c) of the log soft share agrees with emsc's closed form to ~1e-4 (float64).
"""
from typing import NamedTuple

import numpy as np
import jax
import jax.numpy as jnp

from . import emsc as E
from . import precision as dprec
from .eloss import ME
from .musecondaries_jax import direction

dprec.register(__name__)

__all__ = ["Table", "table", "gs_node", "rejection_rows", "u_cut", "soft_transport_xsec", "hard_xsec", "rejection",
           "sample_soft", "sample_hard", "deflect"]


class Table(NamedTuple):
    """Device tables of materials m and charges p (0 e-, 1 e+)."""
    lnuc: jax.Array         # [M, 2, NR, NT] ln u_c on (ln rate, ln T)
    lsig1: jax.Array        # [M, 2, NT] ln Sigma_1 (full first transport cross section) on ln T
    soft: jax.Array         # [M, 2, NT, NU] ln(Sigma_1(u < u_c) / Sigma_1) on (ln T, ln u_c)
    lna: jax.Array          # [M, 2, NT] ln A (GS screening parameter)
    lsn: jax.Array          # [M, 2, NT] ln(Sigma_0 / N)
    rej: jax.Array          # [M, 2, 31, 32] Mott rejection function on (energy node, sin(theta/2) node)
    spl: jax.Array          # [M, 2, 31, 4] its last-bin cubic


def table(mats, tcuts, pcuts=None, dtype=np.float64):
    """Device tables for materials ``mats`` with e- production thresholds ``tcuts`` [MeV] and e+ thresholds ``pcuts``
    (default tcuts), one per material, as emsc's tcut and pcut."""
    tcuts = np.broadcast_to(np.asarray(tcuts, float), (len(mats),))
    pcuts = tcuts if pcuts is None else np.broadcast_to(np.asarray(pcuts, float), (len(mats),))
    nm, nt, nr, nu = len(mats), E._TGRID.size, E._LNRATE.size, E._LNU.size
    lnuc = np.zeros((nm, 2, nr, nt))
    lsig1 = np.zeros((nm, 2, nt))
    soft = np.zeros((nm, 2, nt, nu))
    lna = np.zeros((nm, 2, nt))
    lsn = np.zeros((nm, 2, nt))
    rej = np.zeros((nm, 2, E.GS_NUM_EKIN, E.GS_NUM_ANGLE))
    spl = np.zeros((nm, 2, E.GS_NUM_EKIN, 4))
    uu = np.exp(E._LNU)
    for i, mat in enumerate(mats):
        for p, positron in enumerate((False, True)):
            ecut = float(pcuts[i] if positron else tcuts[i])
            lnuc[i, p], lsig1[i, p] = E._uc_table(mat, ecut, positron)
            A, s0, _, _ = E.gs_params(mat, E._TGRID, ecut, positron)
            *_, norm = E._gs_integrals(mat, E._TGRID, E.U_MAX, positron)
            lna[i, p], lsn[i, p] = np.log(A), np.log(s0 / norm)
            for j, t in enumerate(E._TGRID):
                tt = np.full(nu, t)
                frac = E.transport_xsec(mat, tt, uu, ecut, positron) / np.exp(lsig1[i, p, j])
                soft[i, p, j] = np.log(np.maximum(frac, 1e-300))
            _, rej[i, p], spl[i, p] = E.gs_material(mat, positron)
    f = lambda a: jnp.asarray(a, dtype)                                        # noqa: E731
    return Table(f(lnuc), f(lsig1), f(soft), f(lna), f(lsn), f(rej), f(spl))


def _cell(x, x0, dx, n):
    """emsc's bilinear index: (i, frac) with i = clip(int((x - x0) / dx), 0, n - 2)."""
    f = (x - x0) / dx
    i = jnp.clip(jnp.floor(f).astype(jnp.int32), 0, n - 2)
    return i, f - i


_LG = np.log(E._TGRID)
# grid constants as Python floats: NumPy scalars are strongly typed and would promote float32 lanes to float64
_T0, _T1 = float(E._TGRID[0]), float(E._TGRID[-1])
_LG0, _DLG, _NT = float(_LG[0]), float(_LG[1] - _LG[0]), int(_LG.size)
_LR0, _LR1, _DLR, _NR = float(E._LNRATE[0]), float(E._LNRATE[-1]), float(E._LNRATE[1] - E._LNRATE[0]), int(E._LNRATE.size)
_LU0, _DLU, _NU = float(E._LNU[0]), float(E._LNU[1] - E._LNU[0]), int(E._LNU.size)
_UMIN = float(np.exp(E._LNU[0]))
_LNC1 = float(np.log(E.C1))
_GS_LOG_MIN, _GS_INV_LOG_DEL = float(E._GS_LOG_MIN), float(E._GS_INV_LOG_DEL)
_GS_MIN_BETA2, _GS_INV_DEL_BETA2 = float(E._GS_MIN_BETA2), float(E._GS_INV_DEL_BETA2)


def _lin_t(tab_mp, T):
    """Linear interpolation in ln T on emsc's T grid of per-lane rows tab_mp [n, NT]."""
    lt = jnp.log(jnp.clip(T, _T0, _T1))
    i, x = _cell(lt, _LG0, _DLG, _NT)
    r = jnp.arange(T.shape[0])
    return tab_mp[r, i] * (1 - x) + tab_mp[r, i + 1] * x


def gs_node(T):
    """(index, weight) of T on the 31 energies of G4GSMottCorrection (emsc.gs_node)."""
    pt2 = T * (T + 2 * ME)
    b2 = pt2 / (pt2 + ME * ME)
    lt = jnp.log(jnp.maximum(T, dprec.tiny_of(T.dtype)))
    rb = jnp.maximum((b2 - _GS_MIN_BETA2) * _GS_INV_DEL_BETA2, 0.0)
    rl = jnp.maximum((lt - _GS_LOG_MIN) * _GS_INV_LOG_DEL, 0.0)
    hi = b2 >= E.GS_MAX_BETA2
    mid = ~hi & (b2 >= _GS_MIN_BETA2)
    r = jnp.where(mid, rb, rl)
    i = jnp.floor(r).astype(jnp.int32)
    w = r - i
    i = jnp.where(mid, i + (E.GS_NUM_EKIN - E.GS_NUM_BETA2), i)
    i = jnp.where(hi, E.GS_NUM_EKIN - 1, jnp.minimum(i, E.GS_NUM_EKIN - 2))
    w = jnp.where(hi, 0.0, jnp.where(i == E.GS_NUM_EKIN - 2, jnp.minimum(w, 1.0), w))
    return i, w


def rejection_rows(r_lo, r_hi, s_lo, s_hi, w, u):
    """Rejection function at u from the two energy nodes' rows (r [n, 32], s [n, 4]) blended with weight w
    (emsc._rej_eval of emsc._rej_coeffs)."""
    a = jnp.clip(jnp.sqrt(0.5 * u), 0.0, 1.0)
    na = E.GS_NUM_ANGLE
    x = a * (na - 1)
    k = jnp.minimum(jnp.floor(x).astype(jnp.int32), na - 1)
    kk = jnp.minimum(k, na - 2)
    take = lambda rr, j: jnp.take_along_axis(rr, j[:, None], 1)[:, 0]          # noqa: E731
    w2 = w[:, None]
    lo = take(r_lo, kk) * (1 - w) + take(r_hi, kk) * w
    hi = take(r_lo, kk + 1) * (1 - w) + take(r_hi, kk + 1) * w
    lin = lo + (x - kk) * (hi - lo)
    s = s_lo * (1 - w2) + s_hi * w2
    d = a - 1.0 + 1.0 / (na - 1)
    last = s[:, 0] + d * (s[:, 1] + d * (s[:, 2] + d * s[:, 3]))
    return jnp.where(k < na - 2, lin, last)


def rejection(tab, m, pos, T, u):
    """Mott rejection function R(T, u) of material m (emsc.gs_rejection)."""
    p = pos.astype(jnp.int32)
    i, w = gs_node(T)
    j = jnp.minimum(i + 1, E.GS_NUM_EKIN - 1)
    return rejection_rows(tab.rej[m, p, i], tab.rej[m, p, j], tab.spl[m, p, i], tab.spl[m, p, j], w, u)


def u_cut(tab, m, pos, T, max_hard_path=np.inf):
    """Soft/hard boundary u_c at T: hard collisions every C1 lambda_1, or every max_hard_path [mm] (a host scalar)
    if that is shorter."""
    p = pos.astype(jnp.int32)
    lt = jnp.log(jnp.clip(T, _T0, _T1))
    lsig = _lin_t(tab.lsig1[m, p], T)
    lr = jnp.maximum(lsig - _LNC1, -float(np.log(max_hard_path)))
    lr = jnp.clip(lr, _LR0, _LR1)
    i, x = _cell(lt, _LG0, _DLG, _NT)
    j, y = _cell(lr, _LR0, _DLR, _NR)
    g = lambda jj, ii: tab.lnuc[m, p, jj, ii]                                 # noqa: E731 -- one gather per corner
    v = (1 - y) * ((1 - x) * g(j, i) + x * g(j, i + 1)) + y * ((1 - x) * g(j + 1, i) + x * g(j + 1, i + 1))
    return jnp.exp(v)


def soft_transport_xsec(tab, m, pos, T, uc):
    """Sigma_1 [mm-1] of the soft collisions (u < uc) (emsc.transport_xsec)."""
    p = pos.astype(jnp.int32)
    lt = jnp.log(jnp.clip(T, _T0, _T1))
    lu = jnp.log(jnp.clip(uc, _UMIN, E.U_MAX))
    i, x = _cell(lt, _LG0, _DLG, _NT)
    j, y = _cell(lu, _LU0, _DLU, _NU)
    g = lambda ii, jj: tab.soft[m, p, ii, jj]                                 # noqa: E731
    lnf = (1 - x) * ((1 - y) * g(i, j) + y * g(i, j + 1)) + x * ((1 - y) * g(i + 1, j) + y * g(i + 1, j + 1))
    return jnp.exp(_lin_t(tab.lsig1[m, p], T) + lnf)


def _a_sn(tab, m, p, T):
    return jnp.exp(_lin_t(tab.lna[m, p], T)), jnp.exp(_lin_t(tab.lsn[m, p], T))


def hard_xsec(tab, m, pos, T, uc):
    """Trial rate [mm-1] of hard collisions above uc: Sigma_0 / N times the screened Rutherford share above uc
    (emsc.hard_xsec)."""
    A, sn = _a_sn(tab, m, pos.astype(jnp.int32), T)
    uc = jnp.minimum(uc, E.U_MAX)
    return sn * A * (E.U_MAX - uc) / (uc + 2.0 * A)


def sample_soft(key, tab, m, pos, T, length, uc):
    """u = 1 - cos(theta) of the summed soft collisions over ``length`` [mm]: exponential with mean
    1 - exp(-L Sigma_1s), capped at 2 (emsc.sample_soft)."""
    m1 = -jnp.expm1(-length * soft_transport_xsec(tab, m, pos, T, uc))
    return jnp.minimum(jax.random.exponential(key, T.shape, T.dtype) * m1, E.U_MAX)


def sample_hard(key, tab, m, pos, T, uc):
    """One hard-collision trial per lane at energy T with boundary uc: (u, accepted) (emsc.sample_hard: u from the
    screened Rutherford density above uc, accepted with R(T, u))."""
    A, _ = _a_sn(tab, m, pos.astype(jnp.int32), T)
    k1, k2 = jax.random.split(key)
    uc = jnp.minimum(uc, E.U_MAX)
    s = 2.0 * A
    w1, w2 = 1 / (uc + s), 1 / (E.U_MAX + s)
    u = jnp.clip(1 / (w1 - jax.random.uniform(k1, T.shape, T.dtype) * (w1 - w2)) - s, uc, E.U_MAX)
    acc = jax.random.uniform(k2, T.shape, T.dtype) <= rejection(tab, m, pos, T, u)
    return u, acc


def deflect(key, d, u):
    """New unit directions [n, 3] after polar deflection u = 1 - cos(theta) with a uniform azimuth; the sine comes
    from u, so small angles survive in float32 (musecondaries_jax.direction with omc)."""
    phi = 2 * jnp.pi * jax.random.uniform(key, u.shape, u.dtype)
    out = direction(1.0 - u, phi, d, omc=u)
    return out / jnp.linalg.norm(out, axis=1, keepdims=True)
