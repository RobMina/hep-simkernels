"""JAX twin of emsc: the mixed (class II) e+- multiple scattering of Geant4 11.3.2's EM option 4 elastic cross section
(screened Rutherford with the Mott factor, see emsc), for fixed-shape lanes inside a caller's jitted step.

``table(mats, tcuts)`` takes from emsc, on the host, everything that emsc itself tabulates (per material and charge:
the soft/hard boundary table and the first transport cross section; per element: the soft Mott ratio, the Mott
envelope, the Mott fit coefficients, the nuclear form-factor constant) and pads the materials' elements to one count.
The device functions recompute emsc's closed forms (kinematics, screening, the largest angle of scattering on atomic
electrons) and interpolate the tables exactly as emsc does, so in float64 they equal the reference to rounding:

    u_cut(tab, m, pos, T, max_hard_path=inf)    soft/hard boundary u_c (hard collisions every C1 lambda_1)
    soft_transport_xsec(tab, m, pos, T, uc)    Sigma_1 of the soft collisions with the Mott factor [mm-1]
    hard_xsec(tab, m, pos, T, uc)              sampling (envelope) rate of hard collisions [mm-1]
    sample_soft(key, tab, m, pos, T, length, uc)   u of the summed soft collisions over a length
    sample_hard(key, tab, m, pos, T, uc)       one hard trial per lane: (u, accepted)
    deflect(key, d, u)                         new directions, polar angle from u = 1 - cos (no cosine rounding)

Lanes: m (material index into ``mats``), pos (True for e+), T, length and uc are 1-D arrays of one length. Only the
default Mott treatment (emsc.MOTT == "table": the G4ScreeningMottCrossSection fit for e-, McKinley-Feshbach for e+)
is twinned. Draws use jax.random keys, so they differ from the NumPy samplers; the distributions do not. Computes in
the dtype of T.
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

__all__ = ["Table", "table", "kinematics", "screening", "u_electron", "u_cut", "soft_transport_xsec", "hard_xsec",
           "sample_soft", "sample_hard", "deflect"]


class Table(NamedTuple):
    """Device tables of materials m and charges p (0 e-, 1 e+), elements padded to E (``valid``)."""
    z: jax.Array            # [M, E] atomic numbers (1 where padded)
    n: jax.Array            # [M, E] atoms per mm3 (0 where padded)
    ffa: jax.Array          # [M, E] FORM_FACTOR A^0.54 [MeV-2]
    valid: jax.Array        # [M, E]
    tcut: jax.Array         # [M] delta production cut [MeV]
    lnuc: jax.Array         # [M, 2, NR, NT] ln u_c on (ln rate, ln T)
    lsig1: jax.Array        # [M, 2, NT] ln Sigma_1 (full first transport cross section) on ln T
    softmott: jax.Array     # [M, E, 2, NT, NU] soft Mott ratio on (ln T, ln u)
    env: jax.Array          # [M, E, NB] e- Mott envelope (with emsc's 1.02 margin) on the beta grid
    mcoef: jax.Array        # [M, E, 5, 6] G4ScreeningMottCrossSection fit coefficients


def table(mats, tcuts, dtype=np.float64):
    """Device tables for materials ``mats`` with delta cuts ``tcuts`` [MeV] (one per material, as emsc's tcut)."""
    tcuts = np.broadcast_to(np.asarray(tcuts, float), (len(mats),))
    els = [E.elements(m) for m in mats]
    ne = max(len(z) for z, _, _ in els)
    nm = len(mats)
    z = np.ones((nm, ne))
    n = np.zeros((nm, ne))
    ffa = np.zeros((nm, ne))
    valid = np.zeros((nm, ne), bool)
    nt, nr, nu, nb = E._TGRID.size, E._LNRATE.size, E._LNU.size, E._BETA_GRID.size
    lnuc = np.zeros((nm, 2, nr, nt))
    lsig1 = np.zeros((nm, 2, nt))
    softmott = np.ones((nm, ne, 2, nt, nu))
    env = np.ones((nm, ne, nb))
    mcoef = np.zeros((nm, ne, 5, 6))
    coef = E.mott_coefficients()
    for i, (mat, (zz, nn, aa)) in enumerate(zip(mats, els)):
        k = len(zz)
        z[i, :k], n[i, :k], valid[i, :k] = zz, nn, True
        ffa[i, :k] = E.FORM_FACTOR * aa ** 0.54
        for p, positron in enumerate((False, True)):
            lnuc[i, p], lsig1[i, p] = E._uc_table(mat, float(tcuts[i]), positron)
            for j, zj in enumerate(zz):
                softmott[i, j, p] = E._soft_mott_table(int(zj), positron)
        for j, zj in enumerate(zz):
            env[i, j] = 1.02 * E._mott_env_table(int(zj))
            mcoef[i, j] = coef[int(zj)]
    f = lambda a: jnp.asarray(a, dtype)                                        # noqa: E731
    return Table(f(z), f(n), f(ffa), jnp.asarray(valid), f(tcuts), f(lnuc), f(lsig1), f(softmott), f(env), f(mcoef))


# --- closed forms (emsc.kinematics, screening, u_electron, _g) -------------------------------------------------------

def kinematics(T):
    """(p^2 [MeV2], 1/beta^2, tau) of e+- with kinetic energy T."""
    mom2 = T * (T + 2 * ME)
    return mom2, (T + ME) ** 2 / mom2, T / ME


def screening(z, T):
    """Screening s per element and lane: z [..., E] or [E], T [n] -> [n, E] (G4WentzelOKandVIxSection, light
    particles)."""
    mom2, invb2, tau = (x[:, None] for x in kinematics(T))
    z23 = z ** (2.0 / 3.0)
    f = jnp.minimum(1.13 * z, 1.13 + 3.76 * z * z * invb2 * E.ALPHA ** 2 * jnp.sqrt(tau / (tau + z23)))
    return f * E.SCREEN_A0 * z23 / mom2


def u_electron(T, tcut, positron):
    """Largest u of scattering on atomic electrons (ComputeMaxElectronScattering, light particles), per lane.

    Float64 keeps emsc.u_electron's form, 1 - cos with cos from the law of cosines. In float32 that cosine is within
    ~1e-6 of 1 above ~100 MeV, so 1 - cos lost up to 12 % (and the soft transport cross section ~1e-3). There u is
    computed directly: u = (q^2 - (p - p1)^2) / (2 p p1) with q^2 = t (t + 2m) and p - p1 = t (E + E1) / (p + p1),
    i.e. u = t (2m - t (r^2 - 1)) / (2 p p1), r = (E + E1) / (p + p1), where
    r^2 - 1 = 2 m^2 (1 + (E^2 + E1^2 - m^2) / (E E1 + p p1)) / (p + p1)^2 is a sum of positive terms."""
    mom2 = T * (T + 2 * ME)
    t = jnp.minimum(tcut, jnp.where(positron, T, 0.5 * T))
    mom21 = t * (t + 2 * ME)
    t1 = T - t
    mom22 = t1 * (t1 + 2 * ME)
    tiny = dprec.tiny_of(T.dtype)
    if T.dtype == jnp.float64:
        ctm = (mom2 + mom22 - mom21) * 0.5 / jnp.sqrt(jnp.maximum(mom2 * mom22, tiny))
        ctm = jnp.where(ctm < 1.0, ctm, 1.0)
        ctm = jnp.where(positron, ctm, jnp.maximum(ctm, 0.0))
        return jnp.clip(1.0 - ctm, 0.0, E.U_MAX)
    p, p1 = jnp.sqrt(mom2), jnp.sqrt(mom22)
    e, e1 = T + ME, t1 + ME
    pp = jnp.maximum(p + p1, tiny)
    r2m1 = 2 * ME * ME * (1 + (e * e + e1 * e1 - ME * ME) / (e * e1 + p * p1)) / (pp * pp)
    u = t * (2 * ME - t * r2m1) * 0.5 / jnp.maximum(p * p1, tiny)
    u = jnp.where(p1 > 0, u, 1.0)                                  # t = T (e+ giving all its energy): cos = 0
    u = jnp.maximum(u, 0.0)                                         # cos <= 1
    u = jnp.where(positron, u, jnp.minimum(u, 1.0))                 # e-: cos >= 0
    return jnp.clip(u, 0.0, E.U_MAX)


def _g(x):
    """ln(1 + x) - x / (1 + x) (emsc._g). In float32 the difference cancels: near x = 1e-3 its terms are ~2000 times
    the result, so a few ulp of log1p become 1e-4 to 1e-3 relative (CPU-dependent). There it is the series
    sum_{n>=2} y^n / n in y = x / (1 + x), all terms positive, for y < 1/4 (13 terms, truncation < 2e-9 relative);
    above, the difference loses at most ~8 ulp. Float64 keeps emsc._g's form."""
    if x.dtype == jnp.float64:
        small = x < 1e-3
        xs = jnp.where(small, x, 0.0)
        xl = jnp.where(small, 1.0, x)
        return jnp.where(small, xs * xs * (0.5 - xs * (2.0 / 3.0 - 0.75 * xs)), jnp.log1p(xl) - xl / (1 + xl))
    y = x / (1 + x)
    small = y < 0.25
    ys = jnp.where(small, y, 0.0)
    acc = jnp.full_like(ys, 1.0 / 14)
    for n in range(13, 1, -1):
        acc = 1.0 / n + ys * acc
    xl = jnp.where(small, 1.0, x)
    return jnp.where(small, ys * ys * acc, jnp.log1p(xl) - xl / (1 + xl))


def _parts(tab, m, pos, T):
    """Per lane and element: (z, s, k, ffa, valid) [n, E] and ue [n] (emsc._parts on the device)."""
    z = tab.z[m]
    mom2, invb2, _ = kinematics(T)
    s = screening(z, T)
    k = tab.n[m] * E.COEFF * z * (invb2 / mom2)[:, None]
    return z, s, k, tab.ffa[m], tab.valid[m], u_electron(T, tab.tcut[m], pos)


def _cell(x, x0, dx, n):
    """emsc's bilinear index: (i, frac) with i = clip(int((x - x0) / dx), 0, n - 2)."""
    f = (x - x0) / dx
    i = jnp.clip(jnp.floor(f).astype(jnp.int32), 0, n - 2)
    return i, f - i


# --- emsc's tables on the device --------------------------------------------------------------------------------------

_LG = np.log(E._TGRID)
# grid constants as Python floats: NumPy scalars are strongly typed and would promote float32 lanes to float64
_T0, _T1 = float(E._TGRID[0]), float(E._TGRID[-1])
_LG0, _DLG, _NT = float(_LG[0]), float(_LG[1] - _LG[0]), int(_LG.size)
_LR0, _LR1, _DLR, _NR = float(E._LNRATE[0]), float(E._LNRATE[-1]), float(E._LNRATE[1] - E._LNRATE[0]), int(E._LNRATE.size)
_LU0, _DLU, _NU = float(E._LNU[0]), float(E._LNU[1] - E._LNU[0]), int(E._LNU.size)
_UMIN = float(np.exp(E._LNU[0]))
_LNC1 = float(np.log(E.C1))


def u_cut(tab, m, pos, T, max_hard_path=np.inf):
    """Soft/hard boundary u_c at T: hard collisions every C1 lambda_1, or every max_hard_path [mm] (a host scalar)
    if that is shorter."""
    p = pos.astype(jnp.int32)
    lt = jnp.log(jnp.clip(T, _T0, _T1))
    lsig = jax.vmap(jnp.interp, in_axes=(0, None, 0))(lt, jnp.asarray(_LG, T.dtype), tab.lsig1[m, p])
    lr = jnp.maximum(lsig - _LNC1, -float(np.log(max_hard_path)))
    lr = jnp.clip(lr, _LR0, _LR1)
    i, x = _cell(lt, _LG0, _DLG, _NT)
    j, y = _cell(lr, _LR0, _DLR, _NR)
    g = lambda jj, ii: tab.lnuc[m, p, jj, ii]                                 # noqa: E731 -- one gather per corner
    v = (1 - y) * ((1 - x) * g(j, i) + x * g(j, i + 1)) + y * ((1 - x) * g(j + 1, i) + x * g(j + 1, i + 1))
    return jnp.exp(v)


def _soft_mott(tab, m, p, T, uc):
    """Soft Mott ratio per lane and element at (T, uc) [n, E] (emsc.soft_mott_factor)."""
    lt = jnp.log(jnp.clip(T, _T0, _T1))
    lu = jnp.log(jnp.clip(uc, _UMIN, E.U_MAX))
    i, x = _cell(lt, _LG0, _DLG, _NT)
    j, y = _cell(lu, _LU0, _DLU, _NU)
    mm, pp = m[:, None], p[:, None]
    el = jnp.arange(tab.softmott.shape[1])[None, :]
    g = lambda ii, jj: tab.softmott[mm, el, pp, ii[:, None], jj[:, None]]     # noqa: E731 -- [n, E], one gather
    return ((1 - x[:, None]) * ((1 - y[:, None]) * g(i, j) + y[:, None] * g(i, j + 1))
            + x[:, None] * ((1 - y[:, None]) * g(i + 1, j) + y[:, None] * g(i + 1, j + 1)))


def soft_transport_xsec(tab, m, pos, T, uc):
    """Sigma_1 [mm-1] of the soft collisions (u < uc) with the Mott factor (emsc.soft_transport_xsec)."""
    p = pos.astype(jnp.int32)
    z, s, k, _, valid, ue = _parts(tab, m, pos, T)
    uc = jnp.minimum(uc, E.U_MAX)
    ucel = jnp.minimum(uc, ue)
    nuc = z * _g(uc[:, None] / s) * _soft_mott(tab, m, p, T, uc)
    ele = _g(ucel[:, None] / s) * _soft_mott(tab, m, p, T, ucel)
    return jnp.sum(jnp.where(valid, k * (nuc + ele), 0.0), axis=1)


def _envelope(tab, m, pos, T):
    """Mott envelope per lane and element [n, E]: 1 for e+, the e- table interpolated in beta otherwise."""
    _, invb2, _ = kinematics(T)
    beta = jnp.sqrt(1 / invb2)
    grid = jnp.asarray(E._BETA_GRID, T.dtype)
    e = jax.vmap(jax.vmap(jnp.interp, in_axes=(None, None, 0)), in_axes=(0, None, 0))(beta, grid, tab.env[m])
    return jnp.where(pos[:, None], 1.0, e)


def _hard_rates(tab, m, pos, T, uc):
    """Envelope rates [n, E] of hard collisions on nuclei and on electrons, and (z, s, ffa, ue)."""
    z, s, k, ffa, valid, ue = _parts(tab, m, pos, T)
    env = _envelope(tab, m, pos, T)
    u = uc[:, None]
    nuc = k * z * (1 / (u + s) - 1 / (E.U_MAX + s))
    ele = jnp.where(ue[:, None] > u, k * (1 / (u + s) - 1 / (ue[:, None] + s)), 0.0)
    return jnp.where(valid, nuc * env, 0.0), jnp.where(valid, ele * env, 0.0), z, s, ffa, ue


def hard_xsec(tab, m, pos, T, uc):
    """Sampling rate [mm-1] of hard collisions above uc (screened Rutherford times the Mott envelope)."""
    nuc, ele, *_ = _hard_rates(tab, m, pos, T, uc)
    return (nuc + ele).sum(axis=1)


def _mott_factor(tab, m, iel, z, u, invb2, pos):
    """Ratio to Rutherford of a hard collision: the e- fit (max 0), or McKinley-Feshbach for e+."""
    b2 = 1 / invb2
    a = tab.mcoef[m, iel]                                                     # [n, 5, 6]
    b0 = jnp.sqrt(b2) - E.MOTT_BETA_SHIFT
    bk = jnp.stack([b0 ** kk for kk in range(6)], axis=-1)                    # [n, 6]
    aj = jnp.sum(a * bk[:, None, :], axis=-1)                                 # [n, 5]
    su = jnp.sqrt(u)
    fit = sum(aj[:, j] * su ** j for j in range(5))
    mf = 1 - 0.5 * b2 * u - 0.5 * jnp.pi * E.ALPHA * z * jnp.sqrt(0.5 * b2 * u) * (2 - u)
    return jnp.where(pos, mf, jnp.maximum(fit, 0.0))


# --- samplers -----------------------------------------------------------------------------------------------------------

def sample_soft(key, tab, m, pos, T, length, uc):
    """u = 1 - cos(theta) of the summed soft collisions over ``length`` [mm]: exponential with mean
    1 - exp(-L Sigma_1s), capped at 2 (emsc.sample_soft)."""
    m1 = -jnp.expm1(-length * soft_transport_xsec(tab, m, pos, T, uc))
    return jnp.minimum(jax.random.exponential(key, T.shape, T.dtype) * m1, E.U_MAX)


def sample_hard(key, tab, m, pos, T, uc):
    """One hard-collision trial per lane at energy T with boundary uc: (u, accepted) (emsc.sample_hard: element and
    target by envelope rate, u from 1 / (u + s)^2 above uc, accepted with R(u) F_N(u) / envelope)."""
    nuc, ele, z, s, ffa, ue = _hard_rates(tab, m, pos, T, uc)
    ne = nuc.shape[1]
    rates = jnp.concatenate([nuc, ele], axis=1)                               # nuclei then electrons per element
    cum = jnp.cumsum(rates, axis=1)
    k1, k2, k3 = jax.random.split(key, 3)
    r = jax.random.uniform(k1, T.shape, T.dtype) * cum[:, -1]
    pick = jnp.minimum(jnp.sum(r[:, None] > cum, axis=1), 2 * ne - 1)
    iel = pick % ne
    on_nuc = pick < ne
    take = lambda a: jnp.take_along_axis(a, iel[:, None], 1)[:, 0]            # noqa: E731
    si, zi, fi = take(s), take(z), take(ffa)
    umax = jnp.where(on_nuc, E.U_MAX, ue)
    w1, w2 = 1 / (uc + si), 1 / (umax + si)
    u = 1 / (w1 - jax.random.uniform(k2, T.shape, T.dtype) * (w1 - w2)) - si
    u = jnp.clip(u, uc, umax)
    mom2, invb2, _ = kinematics(T)
    ff = jnp.where(on_nuc & (T > E.FF_TMIN), 1 / (1 + fi * mom2 * u) ** 2, 1.0)
    env = take(_envelope(tab, m, pos, T))
    acc = jax.random.uniform(k3, T.shape, T.dtype) * env <= _mott_factor(tab, m, iel, zi, u, invb2, pos) * ff
    return u, acc


def deflect(key, d, u):
    """New unit directions [n, 3] after polar deflection u = 1 - cos(theta) with a uniform azimuth; the sine comes
    from u, so small angles survive in float32 (musecondaries_jax.direction with omc)."""
    phi = 2 * jnp.pi * jax.random.uniform(key, u.shape, u.dtype)
    out = direction(1.0 - u, phi, d, omc=u)
    return out / jnp.linalg.norm(out, axis=1, keepdims=True)
