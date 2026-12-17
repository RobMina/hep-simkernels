"""Device twin of mucorr: the G4MuBetheBlochModel corrections to the muon dE/dx in units of the Bethe bracket, and the
radiative factor of the delta rays.

plan(mat) is mucorr.plan (the material's shell and Barkas terms reduced to arrays, a pytree); bracket(plan, p, cut,
charge) evaluates them as mucorr.shell / mucorr.barkas do (linear interpolation in eta of each shell call's row, the
asymptotic form above the last eta node, the per-element Barkas constants) and adds the analytic Bloch, Mott and
Kokoulin terms, as mucorr.bracket. Everything computes in the dtype of p (cast the plan with cast(plan, dtype) or let
eloss_jax do it), so the functions serve float32 and float64 chains.
Mixed-material steps (eloss_jax MatConsts gathered per lane, stack_consts): Lanes(stack(plans), index) takes the place
of a plan wherever one is accepted (bracket, eloss_jax corrections=); each lane gets its own material's corrections.
"""
from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp

from . import mucorr as M
from .eloss import ME, MMU

jax.config.update("jax_enable_x64", True)   # float64 available; floats follow the inputs


Plan = M.Plan
ETA_K = M.ETA[:M.N_ETA_K]
ETA_L = M.ETA[:M.N_ETA_L]


def plan(mat):
    """mucorr.plan(mat): NumPy float64 arrays (cast to the compute dtype where used)."""
    return M.plan(mat)


class Lanes(NamedTuple):
    """Corrections of a mixed-material batch: plans, the plans of several materials stacked (stack), and idx, each
    lane's material index into them (an integer array of p's shape, or one that broadcasts to it)."""
    plans: Plan
    idx: object


# pad values of the zero-weight terms that stack appends: weight 0, the eta scale and Barkas Z 1 (every term finite)
_PAD = Plan(k_w=0.0, k_s=1.0, k_a=0.0, k_r=0.0, l_w=0.0, l_s=1.0, l_a=0.0, l_r=0.0, b_w=0.0, b_z=1.0, b_b=0.0, q_w=0.0,
            q_e=0.0)


def stack(plans):
    """Plans of several materials (plan(mat) each, in the order of the material index) as one Plan whose arrays have a
    leading material axis. Each material's shell and Barkas terms are padded to the largest count with terms of zero
    weight, which add exactly zero, so a lane's bracket is its own material's. NumPy float64, as plan."""
    plans = list(plans)
    out = []
    for f, pad in zip(Plan._fields, _PAD):
        arrs = [np.asarray(getattr(pl, f), float) for pl in plans]
        n = max(a.shape[0] for a in arrs)
        out.append(np.stack([np.concatenate([a, np.full((n - a.shape[0],) + a.shape[1:], pad)]) for a in arrs]))
    return Plan(*out)


def cast(pl, dt):
    """The plan (or Lanes) with every array in dtype dt (the material index of Lanes is kept)."""
    if isinstance(pl, Lanes):
        return Lanes(cast(pl.plans, dt), pl.idx)
    return Plan(*(jnp.asarray(v, dt) for v in pl))


def _interp_rows(x, nodes, r, idx, t):
    """jnp.interp(x, nodes, r[idx, t]) per lane without gathering whole rows: the two bracketing nodes' values of row t
    of each lane's material (r: [materials, terms, nodes]), the same arithmetic as jnp.interp."""
    j = jnp.clip(jnp.searchsorted(nodes, x, side="right"), 1, nodes.shape[0] - 1)
    f0, f1 = r[idx, t, j - 1], r[idx, t, j]
    f = f0 + ((x - nodes[j - 1]) / (nodes[j] - nodes[j - 1])) * (f1 - f0)
    f = jnp.where(x < nodes[0], r[idx, t, 0], f)
    return jnp.where(x > nodes[-1], r[idx, t, -1], f)


def _shell_sum_lanes(w, s, a, r, idx, ba2, nodes):
    """_shell_sum with each lane's own material: w, s, a, r stacked ([materials, terms, ...]), idx per lane."""
    nodes = jnp.asarray(nodes, ba2.dtype)
    out = jnp.zeros_like(ba2)
    for i in range(np.shape(w)[1]):
        e = s[idx, i] * ba2
        hi = (a[idx, i, 0] + a[idx, i, 1] / e + a[idx, i, 2] / (e * e)) / e
        lo = _interp_rows(jnp.maximum(e, nodes[0]), nodes, r, idx, i)
        out = out + w[idx, i] * jnp.where(e >= nodes[-1], hi, lo)
    return out


def _barkas_lanes(pl, idx, p, mass):
    """barkas with each lane's own material (pl stacked)."""
    b2 = p * p / (p * p + mass * mass)
    ba2 = b2 / M.ALPHA2
    bw = jnp.asarray(M.BARKAS_W, b2.dtype)
    bv = jnp.asarray(M.BARKAS_V, b2.dtype)
    term = jnp.zeros_like(b2)
    for i in range(np.shape(pl.b_w)[1]):
        z = pl.b_z[idx, i]
        X = ba2 / z
        W = pl.b_b[idx, i] / jnp.sqrt(X)
        val = jnp.interp(W, bw, bv)
        val = jnp.where(W > M.BARKAS_WMAX, val * M.BARKAS_WMAX / W, val)
        term = term + pl.b_w[idx, i] * val / (jnp.sqrt(z * X) * X)
    for i in range(np.shape(pl.q_w)[1]):
        term = term + pl.q_w[idx, i] * b2 ** (0.5 * pl.q_e[idx, i])
    return 1.29 * term


def _bracket_lanes(ln, p, cut, charge, mass):
    """bracket per lane, each lane with the plan of its material (ln: Lanes). Each term gathers only the lane's own
    scalars (and the two bracketing nodes of its eta row), never a copy of the plan per lane."""
    dt = jnp.result_type(p)
    pl = cast(ln.plans, dt)
    p = jnp.maximum(jnp.asarray(p, dt), 1e-3)
    idx = jnp.broadcast_to(jnp.asarray(ln.idx), jnp.shape(p))
    e, b2, tmax = _kin(p, mass)
    ba2 = p * p / (p * p + mass * mass) / M.ALPHA2
    sh = _shell_sum_lanes(pl.k_w, pl.k_s, pl.k_a, pl.k_r, idx, ba2, ETA_K) + \
        _shell_sum_lanes(pl.l_w, pl.l_s, pl.l_a, pl.l_r, idx, ba2, ETA_L)
    out = -2.0 * sh + 2.0 * bloch(p, mass) + kokoulin(p, jnp.minimum(cut, tmax), mass)
    if charge is not None:
        out = out + jnp.asarray(charge, dt) * (2.0 * _barkas_lanes(pl, idx, p, mass) + np.pi * M.ALPHA * jnp.sqrt(b2))
    return out


def _shell_sum(w, s, a, r, ba2, nodes):
    nodes = jnp.asarray(nodes, ba2.dtype)
    out = jnp.zeros_like(ba2)
    for i in range(np.shape(w)[0]):
        e = s[i] * ba2
        hi = (a[i, 0] + a[i, 1] / e + a[i, 2] / (e * e)) / e
        lo = jnp.interp(jnp.maximum(e, nodes[0]), nodes, r[i])
        out = out + w[i] * jnp.where(e >= nodes[-1], hi, lo)
    return out


def shell(pl, p, mass=MMU):
    """mucorr.shell on the device (pl cast to the dtype of p)."""
    ba2 = p * p / (p * p + mass * mass) / M.ALPHA2
    return _shell_sum(pl.k_w, pl.k_s, pl.k_a, pl.k_r, ba2, ETA_K) + \
        _shell_sum(pl.l_w, pl.l_s, pl.l_a, pl.l_r, ba2, ETA_L)


def barkas(pl, p, mass=MMU):
    """mucorr.barkas on the device (unit positive charge)."""
    b2 = p * p / (p * p + mass * mass)
    ba2 = b2 / M.ALPHA2
    bw = jnp.asarray(M.BARKAS_W, b2.dtype)
    bv = jnp.asarray(M.BARKAS_V, b2.dtype)
    term = jnp.zeros_like(b2)
    for i in range(np.shape(pl.b_w)[0]):
        X = ba2 / pl.b_z[i]
        W = pl.b_b[i] / jnp.sqrt(X)
        val = jnp.interp(W, bw, bv)
        val = jnp.where(W > M.BARKAS_WMAX, val * M.BARKAS_WMAX / W, val)
        term = term + pl.b_w[i] * val / (jnp.sqrt(pl.b_z[i] * X) * X)
    for i in range(np.shape(pl.q_w)[0]):
        term = term + pl.q_w[i] * b2 ** (0.5 * pl.q_e[i])
    return 1.29 * term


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


def bracket(pl, p, cut, charge=None, mass=MMU):
    """mucorr.bracket on the device: pl a plan (cast to the dtype of p here), p [MeV/c], cut [MeV] (min(cut, Tmax)
    taken here), charge None (charge-odd terms left out) or scalar / array in units of e. pl may be a Lanes."""
    if isinstance(pl, Lanes):
        return _bracket_lanes(pl, p, cut, charge, mass)
    dt = jnp.result_type(p)
    pl = cast(pl, dt)
    p = jnp.maximum(p, 1e-3)
    e, b2, tmax = _kin(p, mass)
    out = -2.0 * shell(pl, p, mass) + 2.0 * bloch(p, mass) + kokoulin(p, jnp.minimum(cut, tmax), mass)
    if charge is not None:
        out = out + jnp.asarray(charge, dt) * (2.0 * barkas(pl, p, mass) + np.pi * M.ALPHA * jnp.sqrt(b2))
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
