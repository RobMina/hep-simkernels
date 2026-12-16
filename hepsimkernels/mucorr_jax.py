"""Device twin of mucorr: the G4MuBetheBlochModel corrections to the muon dE/dx in units of the Bethe bracket, and the
radiative factor of the delta rays.

table(mat) returns the material's shell and Barkas tables (mucorr.table) as a CorrTable of arrays; bracket(tab, p,
cut, charge) interpolates them linearly in ln(beta gamma) (the end values outside the range, the shell term falling as
1 / (beta gamma)^2 above it) and adds the analytic Bloch, Mott and Kokoulin terms, as mucorr.bracket. Everything
computes in the dtype of p (the tables are cast to it), so the functions serve float32 and float64 chains.
"""
from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp

from . import mucorr as M
from .eloss import ME, MMU

jax.config.update("jax_enable_x64", True)   # float64 available; floats follow the inputs


class CorrTable(NamedTuple):
    """Shell and Barkas tables of one material on a uniform ln(beta gamma) grid (lbg0, dlbg)."""
    lbg0: object
    dlbg: object
    shell: object     # -2 x G4EmCorrections::ShellCorrection
    barkas: object    # 2 x G4EmCorrections::BarkasCorrection, unit positive charge


def table(mat):
    """CorrTable of mat (NumPy float64 arrays; cast to the compute dtype where used)."""
    grid, sh, bk = M.table(mat)
    return CorrTable(float(grid[0]), float(grid[1] - grid[0]), np.asarray(sh), np.asarray(bk))


def _interp(tab, values, lbg, dt):
    v = jnp.asarray(values, dt)
    n = v.shape[-1]
    x = (lbg - jnp.asarray(tab.lbg0, dt)) / jnp.asarray(tab.dlbg, dt)
    i = jnp.clip(jnp.floor(x), 0, n - 2).astype(jnp.int32)
    w = jnp.clip(x - i, 0.0, 1.0)
    return v[i] * (1 - w) + v[i + 1] * w, x > n - 1


def _kin(p, mass):
    e = jnp.sqrt(p * p + mass * mass)
    ratio = ME / mass
    tmax = 2 * ME * (p / mass) ** 2 / (1 + 2 * (e / mass) * ratio + ratio * ratio)
    return e, p * p / (e * e), tmax


def bloch(p, mass=MMU):
    """mucorr.bloch for unit charge (summed until a term drops below 1 % of the sum, as Geant4; that needs j < 40 at
    every beta)."""
    y2 = M.ALPHA2 * (p * p + mass * mass) / (p * p)
    term = 1.0 / (1.0 + y2)
    go = jnp.ones_like(y2, bool)
    for j in range(2, 40):
        d = 1.0 / (j * (j * j + y2))
        term = jnp.where(go, term + d, term)
        go = go & (d > 0.01 * term)
    return -y2 * term


def kokoulin(p, cut, mass=MMU):
    """mucorr.kokoulin on the device (cut already min(cut, Tmax))."""
    e, b2, tmax = _kin(p, mass)
    on = (cut > M.RAD_LIMIT_CUT) & (e - mass > M.RAD_LIMIT_T)
    l0 = float(np.log(M.RAD_LIMIT_CUT))   # Python floats stay weak-typed in float32 kernels
    lstep = jnp.log(jnp.where(on, cut, 2 * M.RAD_LIMIT_CUT)) - l0
    dl = jnp.zeros_like(p)
    for x, w in zip(M.XGI.tolist(), M.WGI.tolist()):
        ep = jnp.exp(l0 + x * lstep)
        a1 = jnp.log(1.0 + 2.0 * ep / ME)
        a3 = jnp.log(4.0 * e * (e - ep) / (mass * mass))
        dl = dl + w * (1.0 - b2 * ep / tmax + ep * ep * 0.5 / (e * e)) * a1 * (a3 - a1)
    return jnp.where(on, dl * lstep * M.ALPHA_PRIME, 0.0)


def bracket(tab, p, cut, charge=None, mass=MMU):
    """mucorr.bracket on the device: tab a CorrTable, p [MeV/c], cut [MeV] (min(cut, Tmax) taken here), charge None
    (charge-odd terms left out) or scalar / array in units of e."""
    dt = jnp.result_type(p)
    p = jnp.maximum(p, 1e-3)
    lbg = jnp.log(p / mass)
    e, b2, tmax = _kin(p, mass)
    sh, above = _interp(tab, tab.shell, lbg, dt)
    last = jnp.asarray(tab.lbg0 + tab.dlbg * (np.shape(tab.shell)[-1] - 1), dt)
    sh = jnp.where(above, jnp.asarray(tab.shell[-1], dt) * jnp.exp(2 * (last - lbg)), sh)
    out = sh + 2.0 * bloch(p, mass) + kokoulin(p, jnp.minimum(cut, tmax), mass)
    if charge is not None:
        bk, _ = _interp(tab, tab.barkas, lbg, dt)
        out = out + jnp.asarray(charge, dt) * (bk + np.pi * M.ALPHA * jnp.sqrt(b2))
    return out


def delta_rate_correction(p, tcut, mass=MMU):
    """mucorr.delta_rate_correction on the device."""
    e, b2, tmax = _kin(p, mass)
    on = (tmax > M.RAD_LIMIT_CUT) & (e - mass > M.RAD_LIMIT_T) & (tcut < tmax)
    lmin = jnp.log(jnp.maximum(tcut, M.RAD_LIMIT_CUT))
    lstep = jnp.where(on, jnp.log(jnp.where(on, tmax, 1.0)) - lmin, 0.0)
    dc = jnp.zeros_like(p)
    for x, w in zip(M.XGI.tolist(), M.WGI.tolist()):
        ep = jnp.exp(lmin + x * lstep)
        a1 = jnp.log(1.0 + 2.0 * ep / ME)
        a3 = jnp.log(jnp.maximum(4.0 * e * (e - ep) / (mass * mass), 1e-30))
        dc = dc + w * (1.0 / ep - b2 / tmax + 0.5 * ep / (e * e)) * a1 * (a3 - a1)
    return jnp.where(on, dc * lstep * M.ALPHA_PRIME, 0.0)


def delta_weight(T, e, tmax, mass=MMU):
    """mucorr.delta_weight on the device: (radiative factor at T, majorant)."""
    on = (tmax > M.RAD_LIMIT_CUT) & (e - mass > M.RAD_LIMIT_T)
    a1 = jnp.log(1.0 + 2.0 * T / ME)
    a3 = jnp.log(jnp.maximum(4.0 * e * (e - T) / (mass * mass), 1e-30))
    f = jnp.where(on & (T > M.RAD_LIMIT_CUT), 1.0 + M.ALPHA_PRIME * a1 * (a3 - a1), 1.0)
    g = jnp.where(on, 1.0 + M.ALPHA_PRIME * jnp.log(2.0 * e / mass) ** 2, 1.0)
    return f, g
