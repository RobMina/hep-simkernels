"""Straight lines through finite cylinders: entry/exit parameters, exact chords per coaxial layer, containment and the
distance to a finite axis. One implementation for NumPy and JAX: every function takes `xp` (numpy, the default, or
jax.numpy) and broadcasts over leading dimensions, so the same code is the host reference and the device twin; it
computes in the dtype of its inputs (inside a hepsimkernels.precision kernel, the device float).

A cylinder is its axis segment: centre c [..., 3], unit axis a [..., 3], half length h [...], and a radius r (or the
radii of nested coaxial layers). For a line o + s d with w = o - c, the transverse parts u = d - (d.a) a and
v = w - (w.a) a give |v + s u|^2 = r^2; the interval is then clipped to |w.a + s d.a| <= h. A line parallel to the
axis is inside the radius for every s or for none.

Units: whatever the caller uses (mm in the examples).

Precision: with xp = jax.numpy the cylinder parameters are cast to the dtype of the line points, so a float32 kernel
stays float32. In float32, chord_layers loses accuracy for chords that start far from the axis compared with the
radii (C0 - r^2 cancels): about 1e-7 of |w|^2 / r per layer.
"""
import numpy as np

PARALLEL = 1e-15        # line_cylinder: |u|^2 at or below this counts as parallel to the axis (unit directions)
AXIAL = 1e-12           # line_cylinder: |d.a| at or below this counts as perpendicular to the axis


def _dot(x, y, xp):
    return xp.sum(x * y, -1)


def _cast(xp, ref, *xs):
    """On JAX, the arguments in the dtype of ref (Python floats and float64 parameters would promote a float32
    kernel); NumPy keeps its own promotion."""
    if xp is np:
        return xs
    dt = xp.asarray(ref).dtype
    return tuple(xp.asarray(x, dt) for x in xs)


def _edot(x, y, xp):
    """Dot product over the last axis; NumPy through einsum. line_cylinder and contains keep the einsum summation of
    the straw-tracker code they come from, so its host results stay bit-identical (einsum and sum(x * y) may round
    differently); chord_layers keeps sum(x * y), as its source did."""
    if xp is np:
        x, y = np.broadcast_arrays(np.asarray(x), np.asarray(y))
        return np.einsum("ij,ij->i", x, y) if x.ndim == 2 else np.einsum("...i,...i->...", x, y)
    return xp.sum(x * y, -1)


def line_cylinder(o, d, c, a, h, r, xp=np):
    """(s_in, s_out, hit) of lines o + s d [..., 3] through finite cylinders (centre c, unit axis a, half length h,
    radius r; all broadcast): the interval where the line is inside, s_in clipped at 0 (the line starts at o), and
    hit = s_out > s_in. d need not be unit; PARALLEL and AXIAL are absolute thresholds, meant for unit d.

    The radial roots are the textbook (-B -+ sqrt(B^2 - 4AC)) / 2A, kept as the tracker straw crossing wrote them
    (the radius and the distance to the axis are of the same scale there, so the cancellation is harmless)."""
    c, a, h, r = _cast(xp, o, c, a, h, r)
    w = o - c
    da = _edot(d, a, xp)
    wa = _edot(w, a, xp)
    u = d - da[..., None] * a
    v = w - wa[..., None] * a
    A = _edot(u, u, xp)
    B = 2 * _edot(u, v, xp)
    C = _edot(v, v, xp) - r ** 2
    disc = B * B - 4 * A * C
    par = A <= PARALLEL
    ok = xp.where(par, C <= 0, disc > 0)
    sq = xp.sqrt(xp.where(ok & ~par, disc, 0.0))
    A_ = xp.where(par, 1.0, A)
    s0 = xp.where(par, -xp.inf, (-B - sq) / (2 * A_))
    s1 = xp.where(par, xp.inf, (-B + sq) / (2 * A_))
    tilted = xp.abs(da) > AXIAL
    da_ = xp.where(tilted, da, 1.0)
    z0, z1 = (-h - wa) / da_, (h - wa) / da_
    zl = xp.where(tilted, xp.minimum(z0, z1), -xp.inf)
    zh = xp.where(tilted, xp.maximum(z0, z1), xp.inf)
    inside_len = tilted | (xp.abs(wa) <= h)
    s_in = xp.maximum(xp.maximum(s0, zl), 0.0)
    s_out = xp.minimum(s1, zh)
    return s_in, s_out, ok & inside_len & (s_out > s_in)


def chord_layers(x0, x1, c, a, h, radii, xp=np):
    """[..., Ly] path length per layer along the chords x0 -> x1 [..., 3] through finite coaxial cylinders of centre
    c [..., 3], unit axis a [..., 3], half length h [...] and layer radii [Ly + 1] (radii[0] = 0, increasing; layer j
    fills radii[j] < rho < radii[j + 1]); everything broadcasts. Exact: each radius is intersected analytically, the
    interval clipped to the chord and the length, and layer j gets the difference of the chord inside radii[j + 1] and
    inside radii[j]. A chord along the axis is inside a radius for all of its length or for none of it. radii[0] is
    taken as 0 (layer 0 is everything inside radii[1])."""
    c, a, h, radii = _cast(xp, x0, c, a, h, radii)
    d = x1 - x0
    L = xp.sqrt(_dot(d, d, xp))
    w = x0 - c
    ad, aw = _dot(d, a, xp), _dot(w, a, xp)
    dp, wp = d - ad[..., None] * a, w - aw[..., None] * a
    A, B, C0 = _dot(dp, dp, xp), _dot(wp, dp, xp), _dot(wp, wp, xp)
    # along the axis: aw + t ad in [-h, h]
    par_ax = xp.abs(ad) <= 1e-12 * xp.maximum(L, 1e-30)
    ads = xp.where(par_ax, 1.0, ad)
    ta, tb = (-h - aw) / ads, (h - aw) / ads
    lo = xp.where(par_ax, xp.where(xp.abs(aw) <= h, 0.0, 1.0), xp.maximum(xp.minimum(ta, tb), 0.0))
    hi = xp.where(par_ax, xp.where(xp.abs(aw) <= h, 1.0, 0.0), xp.minimum(xp.maximum(ta, tb), 1.0))
    par = A <= 1e-24 * xp.maximum(L * L, 1e-30)                 # chord along the axis: inside one radius or not
    As = xp.where(par, 1.0, A)
    tc = -B / As
    R2 = radii[1:] ** 2
    D = B[..., None] ** 2 - A[..., None] * (C0[..., None] - R2)
    hw = xp.sqrt(xp.maximum(D, 0.0)) / As[..., None]
    s0 = xp.maximum(lo[..., None], tc[..., None] - hw)
    s1 = xp.minimum(hi[..., None], tc[..., None] + hw)
    inside = xp.where(par[..., None], C0[..., None] < R2, D > 0)
    s0 = xp.where(par[..., None], lo[..., None], s0)
    s1 = xp.where(par[..., None], hi[..., None], s1)
    cum = xp.where(inside, xp.maximum(s1 - s0, 0.0), 0.0) * L[..., None]          # [..., Ly] within radius j + 1
    prev = xp.concatenate([xp.zeros_like(cum[..., :1]), cum[..., :-1]], -1)
    return xp.maximum(cum - prev, 0.0)


def contains(x, c, a, h, r, xp=np):
    """Points x [..., 3] inside (or on) finite cylinders: distance to the axis at most r and |axial| at most h."""
    c, a, h, r = _cast(xp, x, c, a, h, r)
    w = x - c
    wa = _edot(w, a, xp)
    return (_edot(w, w, xp) - wa * wa <= r ** 2) & (xp.abs(wa) <= h)


def axis_distance(x, c, a, h, xp=np):
    """Distance of points x [..., 3] to the finite axis segments (the axial coordinate clipped to [-h, h])."""
    c, a, h = _cast(xp, x, c, a, h)
    w = x - c
    wa = xp.clip(_dot(w, a, xp), -h, h)
    q = w - wa[..., None] * a
    return xp.sqrt(_dot(q, q, xp))
