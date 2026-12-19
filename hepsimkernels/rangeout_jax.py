"""Mean CSDA range-out of tracks through ordered material elements, on the device.

Each track crosses its elements in path order; element e has a material code, a length L [mm], the density rho
[g/cm3] its material path is counted in, and the kinetic energy ke [MeV] the track would have there with no loss so
far (its segment's). Per element, in order (the NumPy loop this replaces runs over the element rank):
    T_in = max(ke - lost, 0),  R = R_c(T_in),  T_out = T_c(R - L) (0 when R <= L),  lost += T_in - T_out,
and the material path m (g/cm2) advances by L rho / 10. A track stops at the first element where R <= L (L > 0),
at m_stop = m_in + R rho / 10; a track that never stops gets m_stop = m + R_c(T_last) rho_c / 10 (its residual
range in the material of its last element). Optionally the material path before a gate path parameter t_gate.

The range tables share their T grid: R_c(T) is linear in T between grid points, T_c(R) its inverse, searched in one
flattened array with code c offset by c x code_offset (RangeTables.flat). The default offset is the smallest power of
two above twice the largest range, so R + offset keeps R to ~1e-16 of the table span and the search finds R's own
bin. A caller that must reproduce tables built with a larger offset passes it (a 1e15 offset rounds R + offset to
0.125-0.25 and may pick a neighbouring bin within that distance of a grid point).
"""
from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)



class RangeTables(NamedTuple):
    tg: object         # [G] kinetic-energy grid (MeV), shared
    rg: object         # [M, G] CSDA range (mm), made non-decreasing
    flat: object       # [M G] rg + code_offset x code, flattened (sorted: one search for every code)
    off: object        # [M] code_offset x code


def tables(tabs, code_offset=None):
    """RangeTables of [(T grid, range)] per material code (the grids must agree). code_offset: the per-code offset of
    the inverse search (None: the smallest power of two above twice the largest range)."""
    tg = np.asarray(tabs[0][0], np.float64)
    for t, _ in tabs:
        if len(t) != len(tg) or not np.allclose(t, tg):
            raise ValueError("range tables on different T grids")
    rg = np.maximum.accumulate(np.stack([np.asarray(r, np.float64) for _, r in tabs]), axis=1)
    if code_offset is None:
        code_offset = 2.0 ** np.ceil(np.log2(max(2.0 * float(rg.max(initial=0.0)), 1.0)))
    off = float(code_offset) * np.arange(len(tabs))
    return RangeTables(tg, rg, (rg + off[:, None]).ravel(), off)


def range_of(tb, T, c):
    """R_c(T): linear in T between grid points (T clipped to the grid)."""
    tg, rg = jnp.asarray(tb.tg), jnp.asarray(tb.rg)
    G = tg.shape[0]
    T = jnp.clip(T, 0.0, tg[-1])
    j = jnp.clip(jnp.searchsorted(tg, T) - 1, 0, G - 2)
    f = (T - tg[j]) / (tg[j + 1] - tg[j])
    return rg[c, j] + f * (rg[c, j + 1] - rg[c, j])


def energy_of(tb, R, c):
    """T_c(R): the inverse of range_of (R clipped to the table)."""
    tg, rg, flat, off = (jnp.asarray(x) for x in tb)
    G = tg.shape[0]
    R = jnp.clip(R, 0.0, rg[c, -1])
    k = jnp.searchsorted(flat, R + off[c]) - 1
    j = jnp.clip(k - c * G, 0, G - 2)
    r0, r1 = rg[c, j], rg[c, j + 1]
    f = jnp.where(r1 > r0, (R - r0) / jnp.where(r1 > r0, r1 - r0, 1.0), 0.0)
    return tg[j] + f * (tg[j + 1] - tg[j])


class Chain(NamedTuple):
    m_in: object       # [E] material path (g/cm2) before each element
    r_in: object       # [E] CSDA range (mm) at each element's entry
    m_stop: object     # [n] material path at the mean stop (inf: a track with no element)
    m_total: object    # [n] material path through all its elements
    m_gate: object     # [n] material path of the elements entered before t_gate (0 without a gate)


@jax.jit
def chain(tb, start, count, ke, length, code, rho, rho_code, t=None, t_gate=None):
    """The range-out of n tracks: track r's elements are start[r] .. start[r] + count[r] - 1 of the element arrays
    (ke, length, code, rho [E]), in path order. rho_code [M]: each code's density, for the residual range of a track
    that does not stop. t [E] and t_gate [n]: m_gate sums the elements with t < t_gate (a prefix of the track's)."""
    n = start.shape[0]
    E = ke.shape[0]
    f0 = jnp.zeros(n, jnp.float64)
    gate = t is not None

    def cond(st):
        return st[0] < jnp.max(count, initial=0)

    def body(st):
        k, lost, m, m_stop, T_last, c_last, m_gate, m_in, r_in = st
        on = count > k
        e = jnp.where(on, start + k, 0)
        cs, L, rh = code[e], length[e], rho[e]
        T_in = jnp.maximum(ke[e] - lost, 0.0)
        R = range_of(tb, T_in, cs)
        ro = R - L
        T_out = jnp.where(ro > 0, energy_of(tb, jnp.maximum(ro, 0.0), cs), 0.0)
        slot = jnp.where(on, e, E)                                      # off lanes write nowhere
        m_in = m_in.at[slot].set(m, mode="drop")
        r_in = r_in.at[slot].set(R, mode="drop")
        stop = on & jnp.isinf(m_stop) & (R <= L) & (L > 0)
        m_stop = jnp.where(stop, m + R * rh / 10.0, m_stop)
        lost = jnp.where(on, lost + (T_in - T_out), lost)
        m_next = m + L * rh / 10.0
        if gate:
            m_gate = jnp.where(on & (t[e] < t_gate), m_next, m_gate)
        m = jnp.where(on, m_next, m)
        T_last = jnp.where(on, T_out, T_last)
        c_last = jnp.where(on, cs, c_last)
        return k + 1, lost, m, m_stop, T_last, c_last, m_gate, m_in, r_in

    st = (jnp.int32(0), f0, f0, jnp.full(n, jnp.inf), jnp.full(n, jnp.nan), jnp.zeros(n, code.dtype), f0,
          jnp.zeros(E, jnp.float64), jnp.zeros(E, jnp.float64))
    _, _, m, m_stop, T_last, c_last, m_gate, m_in, r_in = jax.lax.while_loop(cond, body, st)
    through = jnp.isinf(m_stop) & jnp.isfinite(T_last)                 # residual range in the last material
    m_stop = jnp.where(through, m + range_of(tb, jnp.where(through, T_last, 0.0), c_last) * rho_code[c_last] / 10.0,
                       m_stop)
    return Chain(m_in, r_in, m_stop, m, m_gate)
