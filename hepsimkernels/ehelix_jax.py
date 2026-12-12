"""JAX twins of ehelix: charged-particle stepping in a magnetic field on the device.

  * helix, to_plane: the exact helix of a per-row uniform field and its first crossing of a z plane (ehelix.helix,
    ehelix.to_plane);
  * rk4: one classical RK4 step of du/ds = K q / p (u x B) in a position-dependent field (ehelix.rk4), with the field's
    coverage and an increment ("relative") mode for float32 transport;
  * propagate: vacuum transport to a z plane in helix steps with the field at the step midpoint (ehelix.propagate);
  * propagate_to_planes: all lanes to the first forward crossing of any of N annular z planes.
  * axis_circle, to_z_uniform_bz: the transverse circle about an axis point and the closed-form uniform-Bz helix to a
    z plane (ehelix.axis_circle, ehelix.to_z_uniform_bz).

A field is a constant 3-vector [T], a callable B(x) -> (n, 3), or an object with evaluate(x) -> (B (n, 3), covered
(n,)) such as field_jax.FieldBank; positions in mm, momenta in MeV/c, q in units of e. The kernels compute in the
dtype of their inputs (as eslab_jax, which uses helix and to_plane for its field steps); helix and to_plane are,
bit for bit, the eslab_jax kernels they replace.
"""
import jax
import jax.numpy as jnp
from jax import lax

from . import ehelix

jax.config.update("jax_enable_x64", True)   # 64-bit indices and the float64 mode; floats follow the inputs

K = 0.299792458               # MeV/c per (T mm), as ehelix.K
K_FIELD = K                   # eslab_jax's name
SCAN_UNROLL = 4               # with unroll: sub-arcs of to_plane taken before its scan loop
UNROLL = 8                    # with unroll=True: loop iterations per trip of the fixed-trip loops


def axis_circle(x, p, axis_xy, bz, q=-1.0):
    """ehelix.axis_circle on the device: (R, rc) of the transverse circle about the axis point axis_xy."""
    pt = jnp.hypot(p[:, 0], p[:, 1])
    R = pt / (K * jnp.abs(bz))
    s = jnp.sign(q * bz)
    ptn = jnp.maximum(pt, 1e-12)
    cx = x[:, 0] - axis_xy[0] + s * R * p[:, 1] / ptn
    cy = x[:, 1] - axis_xy[1] - s * R * p[:, 0] / ptn
    return R, jnp.hypot(cx, cy)


def to_z_uniform_bz(x, u, p, bz, z_plane, q=-1.0):
    """ehelix.to_z_uniform_bz on the device."""
    return ehelix.to_z_uniform_bz(x, u, p, bz, z_plane, q, xp=jnp)


def _unroll(on):
    """fori_loop keyword for unroll: off (False / 0), True (UNROLL per trip) or an integer factor."""
    return {"unroll": UNROLL if on is True else int(on)} if on else {}


# ------------------------------------------------------------------------------------------- field evaluation

def evaluate(field, x):
    """(B (n, 3) in the dtype of x, covered (n,) or None) for a constant, a callable or an evaluate() field."""
    if hasattr(field, "evaluate"):
        b, ok = field.evaluate(x)
        return b.astype(x.dtype), ok
    if callable(field):
        return field(x).astype(x.dtype), None
    return jnp.broadcast_to(jnp.asarray(field, x.dtype), x.shape), None


def _and(a, b):
    return b if a is None else (a if b is None else a & b)


# ------------------------------------------------------------------------------------------- exact helix

def _hframe(u, B):
    """(b_hat, |B|, u_par, u_perp, w = u_perp x b_hat) per row, b_hat = z where B = 0 (ehelix._frame)."""
    bm = jnp.linalg.norm(B, axis=1)
    pos = bm > 0
    bh = jnp.where(pos[:, None], B / jnp.where(pos, bm, 1.0)[:, None], jnp.array([0.0, 0.0, 1.0], B.dtype))
    upar = (u * bh).sum(axis=1)
    uperp = u - upar[:, None] * bh
    return bh, bm, upar, uperp, jnp.cross(uperp, bh)


def _sc(ks):
    """(sin(ks)/ks, (1 - cos(ks))/ks) with series near 0."""
    small = jnp.abs(ks) < 1e-6
    k2 = ks * ks
    ksn = jnp.where(small, 1.0, ks)
    return (jnp.where(small, 1 - k2 / 6, jnp.sin(ksn) / ksn),
            jnp.where(small, ks / 2 - ks * k2 / 24, (1 - jnp.cos(ksn)) / ksn))


def helix(x, u, p, q, B, s):
    """ehelix.helix: exact helix over path s in the per-row uniform field B (n, 3); new positions and unit
    directions."""
    bh, bm, upar, uperp, w = _hframe(u, B)
    ks = K * q * bm / p * s
    s1, c1 = _sc(ks)
    xn = x + (upar * s)[:, None] * bh + (s * s1)[:, None] * uperp + (s * c1)[:, None] * w
    un = upar[:, None] * bh + jnp.cos(ks)[:, None] * uperp + jnp.sin(ks)[:, None] * w
    return xn, un / jnp.linalg.norm(un, axis=1, keepdims=True)


def to_plane(x, u, p, q, B, zp, smax, unroll=False):
    """ehelix.to_plane: the first s in (0, smax] at which the helix reaches z = zp, inf where none does. Scans
    sub-arcs of at most 0.5 rad, then 40 bisections and 2 Newton steps. unroll (opt-in): the first SCAN_UNROLL
    sub-arcs and the bisection are unrolled (same arithmetic, fewer device loops)."""
    bh, bm, upar, uperp, w = _hframe(u, B)
    k = K * q * bm / p
    smax = jnp.where(jnp.isfinite(smax), smax, 0.0)

    def z_of(s):
        s1, c1 = _sc(k * s)
        return x[:, 2] + upar * s * bh[:, 2] + s * s1 * uperp[:, 2] + s * c1 * w[:, 2] - zp

    def dz_of(s):
        return upar * bh[:, 2] + jnp.cos(k * s) * uperp[:, 2] + jnp.sin(k * s) * w[:, 2]

    nseg = jnp.maximum(jnp.ceil(jnp.abs(k) * smax / 0.5), 1)
    lo = jnp.full_like(smax, 1e-12)
    f0 = z_of(lo)

    def scanning(c):
        j, _, _, _, found = c
        return jnp.any((~found) & (j <= nseg))

    def scan(c):
        j, lo, f0, hi, found = c
        on = (~found) & (j <= nseg)
        sj = smax * j / nseg
        fj = z_of(sj)
        cross = on & ((jnp.sign(fj) != jnp.sign(f0)) | (fj == 0)) & (f0 != 0)
        return (j + 1, jnp.where(on & ~cross, sj, lo), jnp.where(on & ~cross, fj, f0), jnp.where(cross, sj, hi),
                found | cross)
    c = (jnp.int32(1), lo, f0, lo, jnp.zeros(smax.shape, bool))
    for _ in range(SCAN_UNROLL if unroll else 0):
        c = scan(c)
    _, lo, f0, hi, found = lax.while_loop(scanning, scan, c)
    hi = jnp.where(found, hi, lo)

    def bis(_, c):
        lo, flo, hi = c
        mid = 0.5 * (lo + hi)
        fm = z_of(mid)
        same = jnp.sign(fm) == jnp.sign(flo)
        return jnp.where(same, mid, lo), jnp.where(same, fm, flo), jnp.where(same, hi, mid)
    lo, _, hi = lax.fori_loop(0, 40, bis, (lo, z_of(lo), hi), **_unroll(unroll))
    s = 0.5 * (lo + hi)
    for _ in range(2):
        d = dz_of(s)
        big = jnp.abs(d) > 1e-12
        s = jnp.where(big, s - z_of(s) / jnp.where(big, d, 1.0), s)
    return jnp.where(found, jnp.clip(s, 0.0, smax), jnp.inf)


# ------------------------------------------------------------------------------------------- RK4

def rk4(field, x, u, kq, h, b0=None, relative=False):
    """One classical RK4 step of length h (n,) along (x, u) (n, 3) for curvature factors kq = K q / p (n,) [1/(T mm)].

    b0: the field at x when the caller has it already (it is then not evaluated again, and its coverage is the
    caller's); otherwise evaluated here. relative: return the position increment instead of the end point (float32
    transport adds it to a position kept relative to a nearby origin). Returns (end point or increment, unit
    direction, covered): covered is the AND of the field's coverage at the evaluated points, None for a field without
    coverage (a constant or a plain callable)."""
    h = h[:, None]

    def du(xx, uu):
        b, ok = evaluate(field, xx)
        return kq[:, None] * jnp.cross(uu, b), ok

    if b0 is None:
        k1u, ok1 = du(x, u)
    else:
        k1u, ok1 = kq[:, None] * jnp.cross(u, b0), None
    k2x = u + 0.5 * h * k1u
    k2u, ok2 = du(x + 0.5 * h * u, u + 0.5 * h * k1u)
    k3x = u + 0.5 * h * k2u
    k3u, ok3 = du(x + 0.5 * h * k2x, u + 0.5 * h * k2u)
    k4x = u + h * k3u
    k4u, ok4 = du(x + h * k3x, u + h * k3u)
    inc = h / 6 * (u + 2 * k2x + 2 * k3x + k4x)
    un = u + h / 6 * (k1u + 2 * k2u + 2 * k3u + k4u)
    return (inc if relative else x + inc), un / jnp.linalg.norm(un, axis=1, keepdims=True), \
        _and(_and(_and(ok1, ok2), ok3), ok4)


# ------------------------------------------------------------------------------------------- propagation

def propagate(field, x, u, p, q, h, z_stop, s_max, max_steps=None):
    """ehelix.propagate (method "helix") on the device: helix steps of at most h [mm], each in the field at the step's
    helix midpoint (a callable field; a constant field is used as is), until z reaches z_stop (the last step ends on
    the plane) or the path reaches s_max. max_steps caps the loop (default ceil(s_max / h) + 1 for scalar s_max).
    Returns (positions, directions, path lengths, reached)."""
    n, dt = x.shape[0], x.dtype
    p = jnp.broadcast_to(jnp.asarray(p, dt), (n,))
    q = jnp.asarray(q, dt)                 # inputs in x's dtype: a float64 p or q must not widen a float32 loop
    smax = jnp.broadcast_to(jnp.asarray(s_max, dt), (n,))
    zs = jnp.broadcast_to(jnp.asarray(z_stop, dt), (n,))
    if max_steps is None:
        max_steps = int(-(-float(s_max) // float(h))) + 1
    varying = callable(field) or hasattr(field, "evaluate")

    def cond(c):
        return jnp.any(c[4]) & (c[5] < max_steps)

    def body(c):
        x, u, s, reached, live, it = c
        hl = jnp.where(live, jnp.minimum(h, smax - s), 0.0)
        B, _ = evaluate(field, x)
        if varying:
            B, _ = evaluate(field, helix(x, u, p, q, B, 0.5 * hl)[0])
        sp = to_plane(x, u, p, q, B, zs, hl)
        hit = live & jnp.isfinite(sp)
        step = jnp.where(hit, sp, hl)
        xn, un = helix(x, u, p, q, B, step)
        x = jnp.where(live[:, None], xn, x)
        u = jnp.where(live[:, None], un, u)
        s = s + jnp.where(live, step, 0.0)
        return x, u, s, reached | hit, live & ~hit & (s < smax - 1e-12), it + 1

    c = (x, u, jnp.zeros(n, dt), jnp.zeros(n, bool), smax > 0, jnp.int32(0))
    x, u, s, reached, _, _ = lax.while_loop(cond, body, c)
    return x, u, s, reached


def propagate_to_planes(field, x, u, p, q, z, origin, inner, outer, active, *, step_mm, path_limit_mm,
                        radius_limit_mm, max_steps, speed=None, t0=None):
    """All lanes in helix steps (field at the step's helix midpoint) to the first forward crossing (u_z > 0) of any of
    N annular planes z[i] (origin[i] (N, 3): the annulus centre in x, y; inner[i] <= r <= outer[i]), vacuum, first
    passage only. A lane stops when it finds a plane, when its path reaches path_limit_mm, when it is past the last
    plane, or when it is farther than radius_limit_mm from origin[0] in x, y. field: a callable or a constant; q a
    scalar or per lane; speed [mm/ns] per lane and t0: optional time, accumulated per step.

    Returns a dict: found, plane (index, -1 where none), position, direction, path, time (when speed is given) and
    the loop's iterations."""
    dt = x.dtype
    n = x.shape[0]
    z = jnp.asarray(z, dt)
    origin = jnp.asarray(origin, dt)
    inner, outer = jnp.asarray(inner, dt), jnp.asarray(outer, dt)
    p = jnp.broadcast_to(jnp.asarray(p, dt), (n,))
    q = jnp.asarray(q, dt)                 # inputs in x's dtype: a float64 p, q or speed must not widen a float32 loop
    timed = speed is not None
    if timed:
        speed = jnp.asarray(speed, dt)

    def fld(pos):
        return evaluate(field, pos)[0]

    def cond(s):
        return jnp.any(s["live"]) & (s["it"] < max_steps)

    def body(s):
        x, u, live = s["x"], s["u"], s["live"]
        h = jnp.minimum(step_mm, path_limit_mm - s["dist"]).astype(dt)
        b0 = fld(x)
        mid = helix(x, u, p, q, b0, h / 2)[0]
        bm = fld(mid)
        xn, un = helix(x, u, p, q, bm, h)
        chosen = jnp.full(n, -1, jnp.int32)
        used, hx, hu = h, xn, un
        # the plane scan runs until its slowest lane is done: lanes that are not live (results discarded below) get
        # an empty interval, so a slow lane that stopped elsewhere does not set every step's cost
        h_live = jnp.where(live, h, 0.0)
        for d in range(z.shape[0]):
            zd = z[d]
            crossing = (x[:, 2] <= zd) & (xn[:, 2] >= zd) & (un[:, 2] > 0)
            length = to_plane(x, u, p, q, bm, jnp.full(n, zd, dt), h_live)
            ok = crossing & jnp.isfinite(length)
            length = jnp.where(ok, length, h)
            at, di = helix(x, u, p, q, bm, length)
            r = jnp.linalg.norm(at[:, :2] - origin[d, :2], axis=1)
            take = ok & (r >= inner[d]) & (r <= outer[d]) & (length <= used)
            chosen = jnp.where(take, d, chosen)
            used = jnp.where(take, length, used)
            hx = jnp.where(take[:, None], at, hx)
            hu = jnp.where(take[:, None], di, hu)
        x = jnp.where(live[:, None], hx, x)
        u = jnp.where(live[:, None], hu, u)
        out = dict(s)
        if timed:
            out["t"] = jnp.where(live, s["t"] + used / speed, s["t"])
        dist = jnp.where(live, s["dist"] + used, s["dist"])
        hit = live & (chosen >= 0)
        plane = jnp.where(hit, chosen, s["plane"])
        r0 = jnp.linalg.norm(x[:, :2] - origin[0, :2], axis=1)
        live = live & ~hit & (dist < path_limit_mm) & (x[:, 2] <= jnp.max(z)) & (r0 <= radius_limit_mm)
        out.update(x=x, u=u, dist=dist, plane=plane, live=live, it=s["it"] + 1)
        return out

    s = dict(x=x, u=u / jnp.linalg.norm(u, axis=1, keepdims=True), dist=jnp.zeros(n, dt),
             plane=jnp.full(n, -1, jnp.int32), live=active, it=jnp.int32(0))
    if timed:
        s["t"] = jnp.zeros(n, dt) if t0 is None else t0.astype(dt)
    s = lax.while_loop(cond, body, s)
    out = dict(found=s["plane"] >= 0, plane=s["plane"], position=s["x"], direction=s["u"], path=s["dist"],
               iterations=s["it"])
    if timed:
        out["time"] = s["t"]
    return out


__all__ = ["K", "evaluate", "helix", "to_plane", "rk4", "propagate", "propagate_to_planes"]
