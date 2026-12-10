"""JAX twin of annulus_exit.foil_exit: first outward exit of straight rays born inside a finite annular slab.

Same arguments, validity rules, face codes, corner-tie order and NaN outputs as the NumPy reference. Computes in the
dtype of position and direction (precision.float_of: the device float inside a dprec.jit kernel). Float64 agrees with
the reference to a few ulp (sqrt/hypot and fused operations may round differently on a device); float32 to float32
rounding. Shape errors raise ValueError at trace time. Lengths in mm.
"""
import jax
import jax.numpy as jnp

from .. import precision as dprec
from .annulus_exit import INVALID, Z_MINUS, Z_PLUS, OUTER_RIM, INNER_HOLE  # noqa: F401  (face codes)

jax.config.update("jax_enable_x64", True)     # 64-bit integers and keys in both modes (precision)


def foil_exit(position, direction, foil_z, foil_ht, foil_rin, foil_rout, axis_x=0.0):
    """dict(distance (...), position (..., 3), direction (..., 3), valid (...), face (...) int32); see
    annulus_exit.foil_exit."""
    f = dprec.float_of(position, direction)
    p, d = jnp.asarray(position, f), jnp.asarray(direction, f)
    if p.ndim < 1 or p.shape[-1] != 3 or d.shape != p.shape:
        raise ValueError("position and direction must have identical (..., 3) shapes")
    lead = p.shape[:-1]
    z, ht, rin, rout, ax = [jnp.broadcast_to(jnp.asarray(a, f), lead)
                            for a in (foil_z, foil_ht, foil_rin, foil_rout, axis_x)]
    zero, one, inf = jnp.asarray(0., f), jnp.asarray(1., f), jnp.asarray(jnp.inf, f)
    scale = jnp.max(jnp.abs(d), axis=-1)
    valid = (jnp.all(jnp.isfinite(p), axis=-1) & jnp.all(jnp.isfinite(d), axis=-1)
             & (scale > 0) & jnp.isfinite(z) & jnp.isfinite(ht) & (ht > 0)
             & jnp.isfinite(rin) & jnp.isfinite(rout) & jnp.isfinite(ax)
             & (rin >= 0) & (rout > rin))
    x, y, zz = p[..., 0] - ax, p[..., 1], p[..., 2] - z
    radius = jnp.hypot(x, y)
    valid &= (jnp.isfinite(radius) & jnp.isfinite(zz) & (radius >= rin)
              & (radius <= rout) & (jnp.abs(zz) <= ht))
    u = jnp.where(valid[..., None], d, zero) / jnp.where(valid, scale, one)[..., None]
    norm = jnp.sqrt(jnp.sum(u * u, axis=-1))
    u = u / jnp.where(valid, norm, one)[..., None]
    x, y, zz, radius = [jnp.where(valid, a, zero) for a in (x, y, zz, radius)]
    ht, rin, rout = [jnp.where(valid, a, one) for a in (ht, rin, rout)]
    ux, uy, uz = u[..., 0], u[..., 1], u[..., 2]
    lower = jnp.where(uz < 0, (ht + zz) / jnp.where(uz < 0, -uz, one), inf)
    upper = jnp.where(uz > 0, (ht - zz) / jnp.where(uz > 0, uz, one), inf)

    transverse = jnp.hypot(ux, uy)
    moving = transverse > 0
    safe_t = jnp.where(moving, transverse, one)
    vx = jnp.where(moving, ux / safe_t, zero)
    vy = jnp.where(moving, uy / safe_t, zero)
    # outer-radius units, rationalised roots: as the reference
    xr, yr, rr, ri = x / rout, y / rout, radius / rout, rin / rout
    b = xr * vx + yr * vy
    cross = jnp.abs(xr * vy - yr * vx)
    root = jnp.sqrt(jnp.maximum((1. - cross) * (1. + cross), zero))
    den = root + b
    outer_path = jnp.where(b >= 0, (rout - radius) * (1. + rr) / jnp.where(den != 0, den, one), rout * (root - b))
    outer_path = jnp.where((radius == rout) & (b >= 0), zero, outer_path)
    outer = jnp.where(moving, outer_path / safe_t, inf)
    disc = (ri - cross) * (ri + cross)
    hden = -b + jnp.sqrt(jnp.maximum(disc, zero))
    take_hole = (rin > 0) & (b < 0) & (disc > 0) & moving
    hole_path = (radius - rin) * (rr + ri) / jnp.where(take_hole, hden, one)
    hole = jnp.where(take_hole, hole_path / safe_t, inf)
    candidates = jnp.stack((lower, upper, outer, hole), axis=-1)
    candidates = jnp.where(candidates >= 0, candidates, inf)
    index = jnp.argmin(candidates, axis=-1)
    distance = jnp.take_along_axis(candidates, index[..., None], axis=-1)[..., 0]
    endpoint = p + distance[..., None] * u
    valid &= jnp.isfinite(distance) & jnp.all(jnp.isfinite(endpoint), axis=-1)
    nan = jnp.asarray(jnp.nan, f)
    return {"distance": jnp.where(valid, distance, nan),
            "position": jnp.where(valid[..., None], endpoint, nan),
            "direction": jnp.where(valid[..., None], u, nan),
            "valid": valid, "face": jnp.where(valid, index + 1, INVALID).astype(jnp.int32)}
