"""Device twin of reach: required margins and entry parameters of segments against many boxes and axis-aligned solid
cylinders at once ([N segments, E envelopes]), the reference-equivalent length of a per-material column and the
kinetic energy left after it. Same arithmetic as the NumPy reference, in the dtype of the inputs (the device float
inside these kernels: hepsimkernels.precision).

Envelopes are packed once (pack_boxes, pack_cylinders); the material column per segment comes from world_jax.column
(or column_grid) and is converted with equivalent_length; ke_after reads a reach.RangeTable's arrays.

Margins m given to the entry kernels broadcast against [N, E]: a scalar, [N] (one per segment), [N, E], or [1, E] for
one margin per envelope. Intermediate arrays are [N, E, 3] (box_required_margin: [N, E, 4, 4]); batch N to bound
device memory.
"""
from functools import partial

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from . import precision as dprec
from . import reach

dprec.register(__name__)   # JAX creators here follow the device float

jax.config.update("jax_enable_x64", True)


def pack_boxes(lo, hi):
    """(lo [E, 3], hi [E, 3]) as float64 NumPy arrays (the kernels cast them)."""
    return np.asarray(lo, float).reshape(-1, 3), np.asarray(hi, float).reshape(-1, 3)


def pack_cylinders(center, axis, radius, half):
    """(center [E, 3], transverse axes [E, 2], axis [E], radius [E], half [E], lo [E, 3], hi [E, 3]): solid cylinders
    along global axes, with their bounding boxes (for the bounded margin)."""
    center = np.asarray(center, float).reshape(-1, 3)
    axis = np.asarray(axis, np.int64).reshape(-1)
    if np.any((axis < 0) | (axis > 2)):
        raise ValueError("cylinder axes must be 0, 1 or 2")
    tr = np.array([[k for k in range(3) if k != a] for a in axis], np.int64).reshape(-1, 2)
    radius = np.asarray(radius, float).reshape(-1)
    half = np.asarray(half, float).reshape(-1)
    b = [reach.cylinder_bounds(c, a, r, h) for c, a, r, h in zip(center, axis, radius, half)]
    lo = np.array([x[0] for x in b]).reshape(-1, 3)
    hi = np.array([x[1] for x in b]).reshape(-1, 3)
    return center, tr, axis, radius, half, lo, hi


def _dt(o, d):
    return jnp.result_type(o, d)


def box_bounds(o, d, lo, hi):
    """A, B, U [N, E, 3] and G [N, E] of reach.box_bounds for every (segment, box)."""
    dt = _dt(o, d)
    o, d = o[:, None, :], d[:, None, :]
    lo, hi = lo.astype(dt)[None], hi.astype(dt)[None]
    flat = jnp.abs(d) <= reach.EPS_DIR
    inv = jnp.where(flat, 0.0, 1.0 / jnp.where(flat, 1.0, d))
    t1 = (lo - o) * inv
    t2 = (hi - o) * inv
    A = jnp.where(flat, -jnp.inf, jnp.minimum(t1, t2))
    B = jnp.where(flat, jnp.inf, jnp.maximum(t1, t2))
    U = jnp.broadcast_to(jnp.where(flat, 0.0, jnp.abs(inv)), A.shape)
    G = jnp.where(flat, jnp.maximum(lo - o, o - hi), -jnp.inf).max(-1)
    return A, B, U, G


@dprec.jit
def box_required_margin(o, d, lo, hi, t_max=reach.T_MAX):
    """[N, E] reach.box_required_margin of every segment against every box."""
    dt = _dt(o, d)
    A, B, U, G = box_bounds(o, d, lo, hi)
    shp = A.shape[:2] + (1,)
    A = jnp.concatenate([A, jnp.zeros(shp, dt)], -1)
    B = jnp.concatenate([B, jnp.full(shp, t_max, dt)], -1)
    U = jnp.concatenate([U, jnp.zeros(shp, dt)], -1)
    pair = (A[..., :, None] - B[..., None, :]) / (U[..., :, None] + U[..., None, :])
    pair = jnp.where(jnp.isnan(pair), -jnp.inf, pair)
    return jnp.maximum(pair.max((-2, -1)), G).astype(dt)


@dprec.jit
def box_entry(o, d, lo, hi, m, t_max=reach.T_MAX):
    """[N, E] reach.box_entry; m: scalar, [N], [N, E] or [1, E]."""
    dt = _dt(o, d)
    A, B, U, G = box_bounds(o, d, lo, hi)
    m = jnp.asarray(m, dt)
    m = m[:, None] if m.ndim == 1 else m
    mm = m[..., None]
    low = jnp.maximum((A - mm * U).max(-1), 0)
    high = jnp.minimum((B + mm * U).min(-1), t_max)
    return jnp.where((low <= high) & (G <= m), low, jnp.inf).astype(dt)


def cylinder_frame(o, d, center, tr, axis):
    """w_T, d_T [N, E, 2] and w_a, d_a [N, E] of reach.cylinder_frame for every (segment, cylinder)."""
    dt = _dt(o, d)
    w = o[:, None, :] - center.astype(dt)[None]                      # [N, E, 3]
    dd = jnp.broadcast_to(d[:, None, :], w.shape)
    take = lambda x, i: jnp.take_along_axis(x, jnp.broadcast_to(i[None], x.shape[:2] + i.shape[1:]), -1)  # noqa
    return take(w, tr), take(dd, tr), take(w, axis[:, None])[..., 0], take(dd, axis[:, None])[..., 0]


@dprec.jit
def cylinder_required_margin(o, d, center, tr, axis, radius, half, t_max=reach.T_MAX):
    """[N, E] reach.cylinder_required_margin (the same ternary search) of every segment against every cylinder."""
    dt = _dt(o, d)
    wT, dT, wa, da = cylinder_frame(o, d, center, tr, axis)
    R, H = radius.astype(dt)[None], half.astype(dt)[None]

    def f(t):
        q = wT + t[..., None] * dT
        return jnp.maximum(jnp.sqrt((q * q).sum(-1)) - R, jnp.abs(wa + t * da) - H)

    def step(_, ab):
        a, b = ab
        m1 = a + (b - a) / 3
        m2 = b - (b - a) / 3
        left = f(m1) <= f(m2)
        return jnp.where(left, a, m1), jnp.where(left, m2, b)

    a, b = lax.fori_loop(0, reach.CYL_ITERATIONS, step, (jnp.zeros(wa.shape, dt), jnp.full(wa.shape, t_max, dt)))
    return jnp.minimum(f(0.5 * (a + b)), jnp.minimum(f(jnp.zeros_like(a)), f(jnp.full_like(a, t_max)))).astype(dt)


@dprec.jit
def cylinder_required_margin_bounded(o, d, center, tr, axis, radius, half, lo, hi, exact_up_to,
                                     t_max=reach.T_MAX):
    """[N, E] reach.cylinder_required_margin_bounded: the cylinder margin where the bounding-box margin is at most
    exact_up_to, the box margin elsewhere (both are computed on the device; the selection is the same)."""
    m = box_required_margin(o, d, lo, hi, t_max)
    return jnp.where(m <= exact_up_to, cylinder_required_margin(o, d, center, tr, axis, radius, half, t_max), m)


@dprec.jit
def cylinder_entry(o, d, center, tr, axis, radius, half, m, t_max=reach.T_MAX):
    """[N, E] reach.cylinder_entry; m: scalar, [N], [N, E] or [1, E]."""
    dt = _dt(o, d)
    wT, dT, wa, da = cylinder_frame(o, d, center, tr, axis)
    m = jnp.asarray(m, dt)
    m = m[:, None] if m.ndim == 1 else m
    R, H = radius.astype(dt)[None] + m, half.astype(dt)[None] + m
    aa = (dT * dT).sum(-1)
    flat = aa <= reach.EPS_DIR ** 2
    t0 = jnp.where(flat, 0, -(wT * dT).sum(-1) / jnp.where(flat, 1, aa))
    q = wT + t0[..., None] * dT
    D2 = (q * q).sum(-1)
    half_w = jnp.sqrt(jnp.maximum(R * R - D2, 0) / jnp.where(flat, 1, aa))
    r_lo = jnp.where(flat, -jnp.inf, t0 - half_w)
    r_hi = jnp.where(flat, jnp.inf, t0 + half_w)
    r_ok = (R >= 0) & (D2 <= R * R)
    zflat = jnp.abs(da) <= reach.EPS_DIR
    z1 = (-H - wa) / jnp.where(zflat, 1, da)
    z2 = (H - wa) / jnp.where(zflat, 1, da)
    z_lo = jnp.where(zflat, -jnp.inf, jnp.minimum(z1, z2))
    z_hi = jnp.where(zflat, jnp.inf, jnp.maximum(z1, z2))
    z_ok = (H >= 0) & (~zflat | (jnp.abs(wa) <= H))
    low = jnp.maximum(jnp.maximum(r_lo, z_lo), 0)
    high = jnp.minimum(jnp.minimum(r_hi, z_hi), t_max)
    return jnp.where(r_ok & z_ok & (low <= high), low, jnp.inf).astype(dt)


def group_min(x, group, ngroups):
    """[N, ngroups] minimum over the envelopes (columns of x [N, E]) of each group (e.g. detector term); +inf for a
    group without envelopes. group [E]: indices in [0, ngroups), checked when given as a host array (inside a trace,
    out-of-range indices would be dropped silently)."""
    if isinstance(group, (np.ndarray, list, tuple)):
        g = np.asarray(group)
        if g.size and (g.min() < 0 or g.max() >= ngroups):
            raise ValueError(f"group indices must lie in [0, {ngroups})")
    return _group_min(x, group, ngroups)


@partial(dprec.jit, static_argnames=("ngroups",))
def _group_min(x, group, ngroups):
    out = jnp.full((x.shape[0], ngroups), jnp.inf, x.dtype)
    return out.at[:, group].min(x)


@dprec.jit
def equivalent_length(lengths, scales, t, air_scale):
    """reach.equivalent_length: reference-equivalent length [N] of paths of total length t [N] with per-material
    lengths [N, M] (scales [M], reach.RangeTable.scales) and the rest of the path at air_scale, summed in material
    order."""
    dt = lengths.dtype
    solid = jnp.zeros(lengths.shape[0], dt)
    eq = jnp.zeros(lengths.shape[0], dt)
    for j in range(lengths.shape[1]):
        solid = solid + lengths[:, j]
        eq = eq + scales[j] * lengths[:, j]
    air = jnp.clip(t - solid, 0, None)
    return eq + air_scale * air


@dprec.jit
def ke_after(tk, length_eq, table_tk, table_r):
    """Kinetic energy after a reference-equivalent length (reach.RangeTable.ke_after; -1 when it ranges out)."""
    left = jnp.interp(tk, table_tk, table_r) - length_eq
    return jnp.where(left > 0, jnp.interp(jnp.maximum(left, 0), table_r, table_tk), -1.0)
