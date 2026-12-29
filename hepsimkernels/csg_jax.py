"""Device (JAX) twin of hepsimkernels.csg: envelope membership and exact straight-chord material columns.

DeviceNestedNavigator(csg.NestedNavigator) is the twin of the nested navigator (innermost volume, own-region columns
and moments, next boundary; StepTransport's ``navigator``; box dimensions as traced parameters, for gradients), and
NestedExactDevice the twin of csg.NestedExact for navigator_jax's exact model; they are described at their classes.

DeviceNavigator(csg.Navigator) gives ``inside(x)`` and ``columns(x0, x1)`` / ``columns_d(x0, delta)`` -> (N, M) mm per
material (M = the navigator's materials, in order), traceable inside jax.jit or dprec.jit. Plain full-phi tubes are
computed together analytically (outer minus inner disk interval on the z slab, no sort); every other solid splits its
chord at every surface root and classifies each interval by its midpoint, with the next root found as a fused min
over the roots (no sort). ``columns_d`` takes the chord as the increment from x0, which stays exact in float32 where
x1 - x0 of a short step near |x| ~ m is mostly rounding.

Cost and use: a non-tube solid with k surface roots works on (N, k, k) per lane, so solids with many pieces (a
detailed xtru) want the gathered bucket (``solid_fraction``). solid_fraction and floor set shapes: pass them as
Python numbers (static under jit). The plain tubes map chords to their frame as x0 @ R - t @ R (as the code it was
extracted from), which in float32 loses ~ulp(|x0|) for rotated tubes far from the origin; the other solids use
(x0 - t) @ R.

Precision: the kernels compute in the floating dtype of their position inputs (float64 or float32) and give every
array creator that dtype. Host constants (placements, planes, radii) are rounded to it once, as NumPy rounds them, so
a float32 run with JAX x64 on (the hepsimkernels precision contract) gives the same bits as one with x64 off.
"""
import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from . import precision as dprec
from .csg import BOOLEANS, CLASSIFY_MM, FULL_PHI, _box_corners

jax.config.update("jax_enable_x64", True)
dprec.register(__name__)

_INF = jnp.inf


def _float(*xs):
    """The floating dtype the kernels compute in: the promoted dtype of the inputs (the device float for integer
    inputs)."""
    dt = jnp.result_type(*xs)
    return dt if jnp.issubdtype(dt, jnp.floating) else jnp.dtype(dprec.FLOAT)


def _c(a, dt):
    """A host constant in the compute dtype (NumPy rounding, as JAX converts a float64 operand with x64 off)."""
    return np.asarray(a, dt)


def _ratio(num, den):
    ok = jnp.abs(den) > 1e-15
    return jnp.where(ok, num / jnp.where(ok, den, 1.0), _INF)


def _norm(v):
    """[N] |v| of [N, 3] rows (jnp.linalg.norm's value), with a zero (not NaN) tangent at v = 0."""
    sq = jnp.sum(v * v, axis=1)
    pos = sq > 0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, sq, 1.0)), 0.0)


def _mm(a, b):
    """a @ b with a contracted 3-vector axis, written elementwise so that XLA fuses it with its neighbours (a
    (N,3)@(3,3) matmul is a separate library call per use, which dominates the per-step latency)."""
    if np.ndim(b) == 1:
        return a[..., 0] * b[0] + a[..., 1] * b[1] + a[..., 2] * b[2]
    return a[..., 0, None] * b[0] + a[..., 1, None] * b[1] + a[..., 2, None] * b[2]


def _plain(s):
    """A full-phi tube (computed with the other plain tubes, analytically)."""
    return s.tag == "tube" and s.width >= FULL_PHI


def contains(s, p):
    """csg.Solid.contains on (K,3) jnp points of the solid's local frame."""
    dt = p.dtype
    if s.tag in BOOLEANS:
        pa = p if s.first is None else _mm(p - _c(s.first[1], dt), _c(s.first[0], dt))
        a, b = contains(s.a, pa), contains(s.b, _mm(p - _c(s.t, dt), _c(s.R, dt)))
        return a & ~b if s.tag == "subtraction" else (a & b if s.tag == "intersection" else a | b)
    if s.tag in ("box", "xtru"):
        hit = jnp.zeros(p.shape[0], bool)
        for q in s.planes:
            hit = hit | jnp.all(_mm(p, _c(q[:, :3].T, dt)) <= _c(q[:, 3] + 1e-10, dt), axis=1)
        return hit
    radial = jnp.hypot(p[:, 0], p[:, 1])
    r = jnp.hypot(radial - s.extent, p[:, 2]) if s.tag == "torus" else radial
    ok = ((r >= s.rmin - 1e-10) & (r <= s.rmax + 1e-10) if s.vacuum else (r >= s.rmin) & (r < s.rmax))
    if s.tag == "tube":
        ok = ok & (jnp.abs(p[:, 2]) <= s.extent + 1e-10)
    if s.width < FULL_PHI:
        phi = jnp.mod(jnp.arctan2(p[:, 1], p[:, 0]) - s.phi, 2 * np.pi)
        ok = ok & ((phi <= s.width + 1e-12) | (phi >= 2 * np.pi - 1e-12))
    return ok


def cuts(s, o, d):
    """csg.Solid.cuts: chord parameters of every surface root, (N, k)."""
    dt = o.dtype
    if s.tag in BOOLEANS:
        R = _c(s.R, dt)
        if s.first is None:
            ca = cuts(s.a, o, d)
        else:
            Ra = _c(s.first[0], dt)
            ca = cuts(s.a, _mm(o - _c(s.first[1], dt), Ra), _mm(d, Ra))
        return jnp.concatenate([ca, cuts(s.b, _mm(o - _c(s.t, dt), R), _mm(d, R))], axis=1)
    if s.tag in ("box", "xtru"):
        q = np.concatenate(s.planes)
        n = _c(q[:, :3].T, dt)
        return _ratio(_c(q[:, 3], dt) - _mm(o, n), _mm(d, n))
    out = [_ratio(-s.extent - o[:, 2], d[:, 2]), _ratio(s.extent - o[:, 2], d[:, 2])]
    a = jnp.sum(d[:, :2] ** 2, axis=1)
    b = jnp.sum(o[:, :2] * d[:, :2], axis=1)
    for r in (s.rmin, s.rmax):
        disc = b * b - a * (jnp.sum(o[:, :2] ** 2, axis=1) - r * r)
        pos = disc > 0                       # sqrt(0) has no finite derivative: a zero one (no NaN in reverse mode)
        root = jnp.where(pos, jnp.sqrt(jnp.where(pos, disc, 1.0)), 0.0)
        out += [jnp.where(disc >= 0, _ratio(-b + sg * root, a), _INF) for sg in (-1, 1)]
    if s.width < FULL_PHI:
        for phi in (s.phi, s.phi + s.width):
            n = _c(np.array([-np.sin(phi), np.cos(phi), 0.0]), dt)
            out.append(_ratio(-_mm(o, n), _mm(d, n)))
    return jnp.stack(out, axis=1)


def gaps(s, o):
    """csg.Solid.gaps: per root of cuts, the signed distance from o to its plane (the root's numerator), inf for curved
    surfaces, (N, k)."""
    dt = o.dtype
    if s.tag in BOOLEANS:
        R = _c(s.R, dt)
        ga = gaps(s.a, o) if s.first is None else gaps(s.a, _mm(o - _c(s.first[1], dt), _c(s.first[0], dt)))
        return jnp.concatenate([ga, gaps(s.b, _mm(o - _c(s.t, dt), R))], axis=1)
    if s.tag in ("box", "xtru"):
        q = np.concatenate(s.planes)
        return _c(q[:, 3], dt) - _mm(o, _c(q[:, :3].T, dt))
    inf = jnp.full((o.shape[0],), _INF, dt)
    if s.tag == "torus":
        return jnp.stack([inf] * cuts(s, o, o).shape[1], axis=1)
    out = [-s.extent - o[:, 2], s.extent - o[:, 2]] + [inf] * 4
    if s.width < FULL_PHI:
        for phi in (s.phi, s.phi + s.width):
            out.append(-_mm(o, _c(np.array([-np.sin(phi), np.cos(phi), 0.0]), dt)))
    return jnp.stack(out, axis=1)


def generic_length(s, o, d, length):
    """Straight-chord length inside one solid (local frame o + s d, s in [0, 1]; length = |d| in the global frame).
    Every surface root splits the chord; each distinct root opens an interval that ends at the next larger root, and
    the interval's midpoint decides whether it is inside. No sort: the next root is a fused min over all roots."""
    n = o.shape[0]
    dt = o.dtype
    c = jnp.clip(jnp.concatenate([jnp.zeros((n, 1), dt), cuts(s, o, d), jnp.ones((n, 1), dt)], axis=1), 0, 1)
    k = c.shape[1]
    ci, cj = c[:, :, None], c[:, None, :]
    nxt = jnp.min(jnp.where(cj > ci, cj, 2.0), axis=2)
    earlier = np.arange(k)[None, :] < np.arange(k)[:, None]          # [i, j]: j < i
    first = ~jnp.any((cj == ci) & earlier[None], axis=2)
    valid = first & (nxt <= 1.0)
    mid = jnp.where(valid, 0.5 * (c + nxt), 0.0)
    p = o[:, None, :] + mid[:, :, None] * d[:, None, :]
    mask = contains(s, p.reshape(-1, 3)).reshape(mid.shape)
    return length * jnp.sum(jnp.where(valid & mask, nxt - c, 0.0), axis=1)


class DeviceNavigator:
    """Device twin of a csg.Navigator: inside(x) -> (N,) bool and columns(x0, x1) -> (N, M) mm per material.

    names: the material keys of the columns; envelopes: the navigator's (Solid, R, t); solids: the material solids
    other than plain full-phi tubes, as (Solid, R, t, column, lo, hi) with the local bounding box; tubes: the plain
    tubes' stacked placements and radii (None without any)."""

    def __init__(self, navigator):
        self.names = list(navigator.materials)
        self.envelopes = list(navigator.envelopes)
        matter = [(s, R, t, self.names.index(key), *s.bounds()) for s, R, t, key in navigator.matter]
        plain = [m for m in matter if _plain(m[0])]
        self.solids = [m for m in matter if not _plain(m[0])]
        # plain full-phi tubes: one vectorised analytic interval computation (no sort)
        self.tubes = None
        if plain:
            R = np.stack([m[1] for m in plain])
            t = np.stack([m[2] for m in plain])
            self.tubes = dict(R=R, tR=np.einsum("sj,sjk->sk", t, R), material=np.array([m[3] for m in plain]),
                              rmin=np.array([m[0].rmin for m in plain], float),
                              rmax=np.array([m[0].rmax for m in plain], float),
                              ez=np.array([m[0].extent for m in plain], float))

    def inside(self, x):
        """(N,) membership of global points x (N, 3) in the union of the envelopes."""
        x = jnp.asarray(x, _float(x))
        dt = x.dtype
        hit = jnp.zeros(x.shape[0], bool)
        for s, R, t in self.envelopes:
            hit = hit | contains(s, _mm(x - _c(t, dt), _c(R, dt)))
        return hit

    def _tube_columns(self, x0, delta, length):
        """Straight-chord lengths in every plain tube at once: |[0,1] & z-slab & r<=rmax| - |... & r<rmin|."""
        T = self.tubes
        dt = x0.dtype
        R = _c(T["R"], dt)                              # (S, 3, 3)
        ez, rmin, rmax = (jnp.asarray(T[k], dt) for k in ("ez", "rmin", "rmax"))
        o = sum(x0[:, None, j, None] * R[None, :, j, :] for j in range(3)) - _c(T["tR"], dt)[None]
        d = sum(delta[:, None, j, None] * R[None, :, j, :] for j in range(3))
        big = 1e300
        dz = d[..., 2]
        zs = jnp.abs(dz) > 1e-15
        za = jnp.where(zs, (-ez - o[..., 2]) / jnp.where(zs, dz, 1.0), -big)
        zb = jnp.where(zs, (ez - o[..., 2]) / jnp.where(zs, dz, 1.0), big)
        inz = jnp.abs(o[..., 2]) <= ez
        lo = jnp.where(zs, jnp.minimum(za, zb), jnp.where(inz, -big, big))
        hi = jnp.where(zs, jnp.maximum(za, zb), jnp.where(inz, big, -big))
        lo, hi = jnp.maximum(lo, 0.0), jnp.minimum(hi, 1.0)
        a = d[..., 0] ** 2 + d[..., 1] ** 2
        b = o[..., 0] * d[..., 0] + o[..., 1] * d[..., 1]
        c0 = o[..., 0] ** 2 + o[..., 1] ** 2

        def disk(r):
            disc = b * b - a * (c0 - r * r)
            moving = a > 1e-30
            pos = disc > 0                   # zero-safe derivative, as in cuts
            root = jnp.where(pos, jnp.sqrt(jnp.where(pos, disc, 1.0)), 0.0)
            # an axial chord is inside the disk for c0 < r^2 (half-open shells [rmin, rmax), as csg.Solid.contains)
            s0 = jnp.where(moving, (-b - root) / jnp.where(moving, a, 1.0), jnp.where(c0 < r * r, -big, big))
            s1 = jnp.where(moving, (-b + root) / jnp.where(moving, a, 1.0), jnp.where(c0 < r * r, big, -big))
            empty = moving & (disc < 0)
            return jnp.where(empty, big, s0), jnp.where(empty, -big, s1)

        o0, o1 = disk(rmax)
        i0, i1 = disk(rmin)
        outer = jnp.clip(jnp.minimum(hi, o1) - jnp.maximum(lo, o0), 0.0, None)
        inner = jnp.clip(jnp.minimum(jnp.minimum(hi, o1), i1) - jnp.maximum(jnp.maximum(lo, o0), i0), 0.0, None)
        inner = jnp.where(rmin > 0, inner, 0.0)
        per = length[:, None] * (outer - inner)          # (N, S): one material per tube
        return jnp.stack([jnp.sum(jnp.where(T["material"][None] == m, per, 0.0), axis=1)
                          for m in range(len(self.names))], axis=1)

    def columns(self, x0, x1, solid_fraction=0.0, floor=16):
        """(N, M) straight-chord material lengths from x0 to x1 (columns_d of the increment x1 - x0)."""
        return self.columns_d(x0, x1 - x0, solid_fraction, floor)

    def columns_d(self, x0, delta, solid_fraction=0.0, floor=16):
        """(N, M) straight-chord material lengths of the chord from x0 along the increment delta.

        solid_fraction > 0: the lanes whose chord box meets the box of any non-tube solid compute those lengths in a
        gathered bucket of max(floor, ceil(N * solid_fraction)) lanes (every lane, through one device-side branch,
        when more lanes are candidates); 0 computes every lane. Per-lane arithmetic is the same either way; only the
        summation of a lane's solids into one material column may round differently."""
        dt = _float(x0, delta)
        x0, delta = jnp.asarray(x0, dt), jnp.asarray(delta, dt)
        length = _norm(delta)
        out = jnp.zeros((x0.shape[0], len(self.names)), dt)
        if self.tubes is not None:
            out = out + self._tube_columns(x0, delta, length)
        n = x0.shape[0]
        kb = n if solid_fraction <= 0 or not self.solids else \
            min(n, max(floor, int(np.ceil(n * solid_fraction))))
        local, cands = [], []
        for s, R, t, m, lo, hi in self.solids:
            R = _c(R, dt)
            o, d = _mm(x0 - _c(t, dt), R), _mm(delta, R)
            local.append((s, m, o, d))
            cands.append(jnp.all((jnp.maximum(o, o + d) >= _c(lo - 1e-9, dt))
                                 & (jnp.minimum(o, o + d) <= _c(hi + 1e-9, dt)), axis=1))

        def solids(o_d, length, cands):
            return [jnp.where(c, generic_length(s, o, d, length), 0.0) for (s, m, _, _), (o, d), c
                    in zip(local, o_d, cands)]

        every = lambda _: jnp.stack(solids([(o, d) for _, _, o, d in local], length, cands), axis=1)
        if kb >= n or not self.solids:
            per = every(None) if self.solids else None
        else:
            # the interval searches on the lanes that are a candidate of any solid, gathered into a bucket of kb
            # lanes; when more lanes are candidates, on every lane (one device-side branch)
            anyc = jnp.any(jnp.stack(cands), axis=0)

            def bucket(_):
                idx = jnp.nonzero(anyc, size=kb, fill_value=n)[0]
                j = jnp.minimum(idx, n - 1)
                v = jnp.stack(solids([(o[j], d[j]) for _, _, o, d in local], length[j], [c[j] for c in cands]),
                              axis=1)
                return jnp.zeros((n, len(local)), length.dtype).at[idx].set(v, mode="drop")

            per = lax.cond(jnp.sum(anyc) <= kb, bucket, every, None)
        for k, (_, m, _, _) in enumerate(local):
            out = out.at[:, m].add(per[:, k])
        return out


# ---------------------------------------------------------------- nested material volumes (csg.NestedNavigator)

def _box_contains(normals, offsets, p):
    """contains of a box given as face normals [6, 3] (host) and offsets [6] (traced): n . p <= offset (+ the 1e-10 mm
    of csg.Solid.contains)."""
    return jnp.all(_mm(p, _c(normals.T, p.dtype)) <= offsets + 1e-10, axis=1)


def _box_cuts(normals, offsets, o, d):
    """cuts of a box given as face normals [6, 3] and offsets [6]: (N, 6) chord parameters of its faces."""
    n = _c(normals.T, o.dtype)
    return _ratio(offsets - _mm(o, n), _mm(d, n))


def chord_intervals(s, o, d, snap=None, box=None, near=None):
    """The intervals of generic_length for the chords o + u d, u in [0, 1], through one solid (local frame): (start
    c [N, k], end nxt [N, k], valid [N, k], inside [N, k]); each distinct root opens an interval that ends at the next
    larger root, classified by its midpoint. snap [N]: surface roots below it are moved to 0, the chord's ends are kept
    (as csg.NestedNavigator.next_boundary); near [N] mm: so are the roots of planes within near of o (gaps), however
    grazing the chord. box: (normals [6, 3], offsets [6]) in place of the box solid s's own planes
    (DeviceNestedNavigator's box parameters)."""
    n = o.shape[0]
    dt = o.dtype
    roots = cuts(s, o, d) if box is None else _box_cuts(*box, o, d)
    if snap is not None:                     # surface roots only: the chord's end stays, however short the chord
        on = roots < snap[:, None]
        if near is not None:                 # a plane within near of o (normal distance): crossed at o
            g = gaps(s, o) if box is None else box[1] - _mm(o, _c(box[0].T, dt))   # _box_cuts' numerator
            on = on | (jnp.abs(g) <= near[:, None])
        roots = jnp.where(on, 0.0, roots)
    c = jnp.clip(jnp.concatenate([jnp.zeros((n, 1), dt), roots, jnp.ones((n, 1), dt)], axis=1), 0, 1)
    k = c.shape[1]
    ci, cj = c[:, :, None], c[:, None, :]
    nxt = jnp.min(jnp.where(cj > ci, cj, 2.0), axis=2)
    earlier = np.arange(k)[None, :] < np.arange(k)[:, None]          # [i, j]: j < i
    first = ~jnp.any((cj == ci) & earlier[None], axis=2)
    valid = first & (nxt <= 1.0)
    mid = jnp.where(valid, 0.5 * (c + nxt), 0.0)
    p = (o[:, None, :] + mid[:, :, None] * d[:, None, :]).reshape(-1, 3)
    return c, nxt, valid, (contains(s, p) if box is None else _box_contains(*box, p)).reshape(mid.shape)


def _sort_net(v):
    """v (list of [N] arrays) sorted per lane by odd-even transposition (len(v) rounds of compare-exchanges: a sorting
    network, so lane-parallel and branch-free). The outputs are the inputs' values, reordered."""
    v = list(v)
    for r in range(len(v)):
        for i in range(r % 2, len(v) - 1, 2):
            v[i], v[i + 1] = jnp.minimum(v[i], v[i + 1]), jnp.maximum(v[i], v[i + 1])
    return v


def _box_first(faces, o, d, snap, near=None):
    """(first_in [N], first_out [N]) of an axis-aligned box: the smallest start of a valid interval of chord_intervals
    (box=None) whose midpoint is inside / outside, as DeviceNestedNavigator.next_boundary reduces them, bit for bit for
    finite positions and directions (a NaN or inf lane is masked by the chord box test in either path).

    faces: per face (axis, sign, offset, offset + 1e-10 mm) with the solid's normal sign * e_axis, rounded to the
    dtype as chord_intervals rounds them. The face roots are chord_intervals' (n . o and n . d of a unit-axis normal
    are exact), snapped (near: a face within near of o) and clipped as there; the distinct values are ordered by a
    sorting network over the six roots in place of the (N, k, k) next-root search, so each interval [start, next
    larger value] is the same pair of numbers, its midpoint the same number, and the containment test the same
    comparisons."""
    dt = o.dtype
    r = []
    for k, sg, off, _ in faces:
        on, dn = (o[:, k], d[:, k]) if sg > 0 else (-o[:, k], -d[:, k])
        gap = _c(off, dt) - on
        root = _ratio(gap, dn)
        if snap is not None:
            hit = root < snap
            if near is not None:
                hit = hit | (jnp.abs(gap) <= near)
            root = jnp.where(hit, 0.0, root)
        root = jnp.clip(root, 0, 1)
        r.append(jnp.where(root == 0, 0.0, root))   # +0 (a -0.0 root, push 0): the general path's zero is c[0] = +0
    zero, one = jnp.zeros(o.shape[0], dt), jnp.ones(o.shape[0], dt)
    v = [zero] + _sort_net(r) + [one]
    first_in = first_out = jnp.full(o.shape[0], _INF, dt)
    for a, b in zip(v[:-1], v[1:]):
        mid = 0.5 * (a + b)
        inside = jnp.ones(o.shape[0], bool)
        for k, sg, _, tol in faces:
            p = o[:, k] + mid * d[:, k]
            inside = inside & ((p if sg > 0 else -p) <= _c(tol, dt))
        valid = b > a
        first_in = jnp.minimum(first_in, jnp.where(valid & inside, a, _INF))
        first_out = jnp.minimum(first_out, jnp.where(valid & ~inside, a, _INF))
    return first_in, first_out


def _axis_box(s):
    """Faces (axis, sign, offset, offset + 1e-10) of a box solid whose six planes have unit-axis normals (every box
    read from GDML), else None."""
    if s.tag != "box" or len(s.planes) != 1 or len(s.planes[0]) != 6:
        return None
    q = np.asarray(s.planes[0], float)
    axis = np.argmax(np.abs(q[:, :3]), axis=1)
    unit = np.zeros((6, 3))
    unit[np.arange(6), axis] = np.sign(q[np.arange(6), axis])
    if not np.array_equal(np.abs(q[:, :3]), np.abs(unit)) or sorted(axis.tolist()) != [0, 0, 1, 1, 2, 2]:
        return None
    return tuple((int(k), float(unit[f, k]), q[f, 3], q[f, 3] + 1e-10) for f, k in enumerate(axis))


class DeviceNestedNavigator:
    """Device twin of csg.NestedNavigator: inside(x) (as DeviceNavigator), locate(x) -> [N] labels, columns(x0, x1) /
    columns_d(x0, delta) -> [N, M] mm per material (M = the navigator's materials, in order), volume_columns_d(x0,
    delta, moments) -> [N, V] own regions, column_moments(o, d, length) -> (length, int s ds, int s^2 ds) [N, M] of the
    segments o + s d, s in [0, length] (transport_jax.StepTransport's column), next_boundary(x, u, smax, push) ->
    (label, distance). Plain JAX functions of their arrays (jax.jit / dprec.jit them), no host callbacks; they compute
    in the floating dtype of the positions, as DeviceNavigator.

    Box parameters: the volumes whose solid is a box (``box_volumes``, volume indices) can take their dimensions as
    arrays, so that jax.grad of a column length or a boundary distance with respect to a wall thickness or position
    works. ``box_params()`` gives the pytree {"half": [B, 3] half-widths, "t": [B, 3] global centres} (mm, rows in
    box_volumes order) as read; every method takes ``params=`` such a pytree (traced or not; None: the geometry as
    read, by the same code). A box keeps its rotation and its daughters keep their own placements, so moving or
    resizing a box moves no other volume: the caller keeps the nest free of overlaps (Geant4's rule, which the
    mother-minus-daughter labelling assumes). Lengths and distances are piecewise linear in the parameters: the
    gradient is exact between the kinks (a chord end, an edge or corner of a solid crossing a chord end); on a kink
    it is one side's value or, at an exact tie, the mean of the two. Zero-length chords and chords along a tube's
    axis get zero, not NaN, derivatives where the length or a root has none.

    Every volume, plain tubes included, goes through the interval search of generic_length (boxes in next_boundary
    excepted, below): k surface roots cost (N, k, k) per lane and volume, on every lane (lanes whose chord box misses a
    volume's box get zero there). Right for nests of tens of volumes; the own-region lengths are differences of
    whole-solid lengths, so in float32 a thin wall crossed on a long chord carries ~1e-7 of the chord as rounding.

    Boxes in next_boundary (box_fast=True, the default; without params): a box's six face roots are put in order by a
    sorting network instead of the (N, k, k) next-root search, and its intervals are classified by the same midpoints
    and comparisons, so labels and distances are the general path's bit for bit (finite inputs; tested on CPU in
    float32 and float64, where both graphs compile to the same arithmetic). Derivatives with respect to positions,
    directions and smax are the general path's too, except at an exact tie of two face roots, where the network's
    min/max split the derivative between them (the general path takes the first root in face order). With params,
    and for locate and the columns, every box takes the general path (its derivatives at exact ties, as documented
    above)."""

    inside = DeviceNavigator.inside

    def __init__(self, nested, box_fast=True):
        self.names = list(nested.materials)
        self.labels = list(nested.labels)
        self.envelopes = list(nested.envelopes)
        self.volumes = [(s, R, t, *s.bounds()) for s, R, t, *_ in nested.volumes]
        self.parent = np.asarray(nested.parent, np.int64)
        self.material_index = np.asarray(nested.material_index, np.int64)
        n = len(self.volumes)
        self.score = np.asarray(nested.depth, np.int64) * n + np.arange(1, n + 1)
        self.box_volumes = [i for i, (s, *_) in enumerate(self.volumes) if s.tag == "box"]
        self._box_row = {i: j for j, i in enumerate(self.box_volumes)}
        self._box_faces = {}                       # volume -> (face normals [6, 3], axis of each face's offset [6])
        for i in self.box_volumes:
            q = np.concatenate(self.volumes[i][0].planes)
            self._box_faces[i] = (q[:, :3], np.argmax(np.abs(q[:, :3]), axis=1))
        self.box_fast = bool(box_fast)
        self._fast = {i: f for i, (s, *_) in enumerate(self.volumes) if (f := _axis_box(s)) is not None}

    def box_params(self):
        """{"half": [B, 3], "t": [B, 3]} (mm, float64) of the box volumes (box_volumes order), as read."""
        half = [self.volumes[i][4] for i in self.box_volumes]
        t = [self.volumes[i][2] for i in self.box_volumes]
        return {"half": np.asarray(half, float).reshape(-1, 3), "t": np.asarray(t, float).reshape(-1, 3)}

    def _geometry(self, dt, params):
        """Per volume (solid, R, t, lo, hi, box) in the dtype dt: the placement, the local box widened by 1e-9 mm
        (the chord box test) and box = (normals, offsets) for a box given by params (None: the solid's own planes)."""
        if params is not None:
            half, cen = jnp.asarray(params["half"], dt), jnp.asarray(params["t"], dt)
            if half.shape != (len(self.box_volumes), 3) or cen.shape != half.shape:
                raise ValueError(f"box params: half and t must be [{len(self.box_volumes)}, 3]")
        out = []
        for i, (s, R, t, lo, hi) in enumerate(self.volumes):
            j = None if params is None else self._box_row.get(i)
            if j is None:
                out.append((s, _c(R, dt), _c(t, dt), _c(lo - 1e-9, dt), _c(hi + 1e-9, dt), None))
            else:
                normals, axis = self._box_faces[i]
                h = half[j]
                out.append((s, _c(R, dt), cen[j], -h - 1e-9, h + 1e-9, (normals, h[axis])))
        return out

    def _local(self, x0, delta, params=None):
        """Per volume: (solid, chord origin and increment in its frame, whether its box meets the chord's box, box)."""
        out = []
        for s, R, t, lo, hi, box in self._geometry(x0.dtype, params):
            o, d = _mm(x0 - t, R), _mm(delta, R)
            out.append((s, o, d, jnp.all((jnp.maximum(o, o + d) >= lo) & (jnp.minimum(o, o + d) <= hi), axis=1),
                        box))
        return out

    def _pick(self, inside, n):
        """[N] label of the deepest volume holding each point (inside: [N] per volume, ancestors applied)."""
        if not inside:
            return jnp.zeros(n, jnp.int64)
        score = jnp.where(jnp.stack(inside, axis=1), self.score[None], 0)
        return jnp.where(jnp.max(score, axis=1) > 0, jnp.argmax(score, axis=1) + 1, 0)

    def locate(self, x, params=None):
        """[N] label of the innermost volume holding each point (0: none)."""
        x = jnp.asarray(x, _float(x))
        inside = []
        for (s, R, t, _, _, box), p in zip(self._geometry(x.dtype, params), self.parent):
            q = _mm(x - t, R)
            c = contains(s, q) if box is None else _box_contains(*box, q)
            inside.append(c & inside[p] if p >= 0 else c)
        return self._pick(inside, x.shape[0])

    def volume_columns_d(self, x0, delta, moments=False, params=None):
        """[N, V] straight-chord length [mm] in each volume's own region, of the chord from x0 along the increment
        delta; moments=True: (length, int s ds, int s^2 ds), s [mm] from x0, each [N, V] (csg.NestedNavigator.
        volume_columns)."""
        dt = _float(x0, delta)
        x0, delta = jnp.asarray(x0, dt), jnp.asarray(delta, dt)
        n = x0.shape[0]
        length = _norm(delta)
        per = [[] for _ in range(3 if moments else 1)]
        for s, o, d, cand, box in self._local(x0, delta, params):
            c, nxt, valid, mask = chord_intervals(s, o, d, box=box)
            w = valid & mask & cand[:, None]
            vals = [length * jnp.sum(jnp.where(w, nxt - c, 0.0), axis=1)]
            if moments:
                vals += [length ** 2 * jnp.sum(jnp.where(w, nxt * nxt - c * c, 0.0), axis=1) / 2,
                         length ** 3 * jnp.sum(jnp.where(w, nxt ** 3 - c ** 3, 0.0), axis=1) / 3]
            for acc, v in zip(per, vals):
                acc.append(v)
        if not self.volumes:
            z = jnp.zeros((n, 0), dt)
            return (z, z, z) if moments else z
        out = []
        for acc in per:
            full = jnp.stack(acc, axis=1)
            own = full
            for i, p in enumerate(self.parent):
                if p >= 0:
                    own = own.at[:, p].add(-full[:, i])
            out.append(own)
        out[0] = jnp.maximum(out[0], 0.0)
        out[1:] = [jnp.where(out[0] > 0, m, 0.0) for m in out[1:]]
        return tuple(out) if moments else out[0]

    def _per_material(self, own):
        out = jnp.zeros((own.shape[0], len(self.names)), own.dtype)
        for i, m in enumerate(self.material_index[1:]):
            if m >= 0:
                out = out.at[:, m].add(own[:, i])
        return out

    def columns(self, x0, x1, params=None):
        """(N, M) straight-chord material lengths from x0 to x1 (columns_d of the increment x1 - x0)."""
        return self.columns_d(x0, x1 - x0, params)

    def columns_d(self, x0, delta, params=None):
        """(N, M) straight-chord material lengths of the chord from x0 along the increment delta."""
        return self._per_material(self.volume_columns_d(x0, delta, params=params))

    def column_moments(self, o, d, length, params=None):
        """(length, int s ds, int s^2 ds) [N, M] per material of the segments o + s d, s in [0, length] (d unit), as
        world_jax.column(..., moments=True)."""
        dt = _float(o, d, length)
        o, d, length = jnp.asarray(o, dt), jnp.asarray(d, dt), jnp.asarray(length, dt)
        return tuple(self._per_material(m)
                     for m in self.volume_columns_d(o, d * length[:, None], moments=True, params=params))

    def next_boundary(self, x, u, smax, push=None, params=None):
        """(label [N], distance [N]) as csg.NestedNavigator.next_boundary: the volume a step from x along the unit
        directions u enters and the distance to its own region's first boundary, at most smax (mm, scalar or [N]);
        roots nearer than push (default 16 ulps of max(1, |x|_inf) in the positions' dtype) count as at x, and so does
        the root of a plane within push of x along its normal (csg.NestedNavigator.next_boundary), and a step shorter
        than max(4 push, csg.CLASSIFY_MM) takes the label of a chord that long."""
        dt = _float(x, u)
        x, u = jnp.asarray(x, dt), jnp.asarray(u, dt)
        n = x.shape[0]
        smax = jnp.broadcast_to(jnp.asarray(smax, dt), (n,))
        if push is None:
            push = 16 * jnp.finfo(dt).eps * jnp.maximum(1.0, jnp.max(jnp.abs(x), axis=1))
        push = jnp.broadcast_to(jnp.asarray(push, dt), (n,))
        delta = u * jnp.maximum(smax, jnp.maximum(4 * push, _c(CLASSIFY_MM, dt)))[:, None]  # short steps: longer chord
        length = _norm(delta)
        snap = push / jnp.where(length > 0, length, 1.0)
        inside, enter, leave = [], [], []
        fast = self._fast if (self.box_fast and params is None) else {}
        for i, ((s, o, d, cand, box), p) in enumerate(zip(self._local(x, delta, params), self.parent)):
            if i in fast:
                first_in, first_out = _box_first(fast[i], o, d, snap, push)
            else:
                c, _, valid, mask = chord_intervals(s, o, d, snap, box, push)
                first_in = jnp.min(jnp.where(valid & mask, c, _INF), axis=1)
                first_out = jnp.min(jnp.where(valid & ~mask, c, _INF), axis=1)
            a = cand & (first_in <= 0)
            inside.append(a & inside[p] if p >= 0 else a)
            enter.append(jnp.where(cand, first_in, _INF))
            leave.append(jnp.where(cand, first_out, 0.0))
        label = self._pick(inside, n)
        if not self.volumes:
            return label, smax
        cur = label - 1
        leave, enter = jnp.stack(leave, axis=1), jnp.stack(enter, axis=1)
        out = jnp.where(label > 0, jnp.take_along_axis(leave, jnp.maximum(cur, 0)[:, None], axis=1)[:, 0], _INF)
        out = jnp.minimum(out, jnp.min(jnp.where(self.parent[None] == cur[:, None], enter, _INF), axis=1))
        return label, jnp.minimum(jnp.minimum(out, 1.0) * length, smax)



class GridNestedNavigator:
    """DeviceNestedNavigator.next_boundary and locate for a nest of boxes, through a uniform grid of candidate lists:
    each lane tests the K boxes listed for its grid cell instead of every box of the nest, and a step longer than
    margin - 2 push ends at the grid cell's faces too.

    ``GridNestedNavigator(nav, cell, lo=None, hi=None, margin=0.1)``: nav a DeviceNestedNavigator whose volumes are all
    single boxes with unit-axis face normals (every box read from GDML; rotated placements are fine), else ValueError.
    The grid covers lo..hi (mm, nav's frame; default the union of the volumes' bounding boxes) with cells of size cell
    (mm, scalar or per axis; the last cell along an axis may reach past hi); the cells on the grid's boundary extend
    to infinity outward. A cell lists every volume whose placed bounding box, widened by margin, overlaps it, and their
    ancestors, ordered as the nest (a parent before its daughters); K is the longest list (``self.k``), padded with a
    volume that never meets a chord.

    next_boundary(x, u, smax, push=None) returns (label, distance) of nav.next_boundary(x, u, s, push) with s =
    max(min(smax, r), push), r = max(e, margin - 2 push) the step's reach (``reach``), e the distance from x along u to
    the exit of x's grid cell, and the distance then capped at min(r, smax): the same labels and distances bit for bit
    (finite inputs, push <= margin / 8; tested on CPU, as the box fast path's equality) as the full search with that
    step limit, since a chord no longer than max(s, 4 push, csg.CLASSIFY_MM) from a point within push of its cell
    stays within margin of the cell and meets only volumes listed there; each listed box is tested with the box fast
    path's arithmetic on gathered placements (DeviceNestedNavigator, box_fast). So a step no longer than
    margin - 2 push never ends on a grid face: give a margin above the longest step that must not be cut (a stepping
    loop's largest charged step, say), at the price of longer lists. The margin must also cover the rounding of the
    grid faces in the computing dtype (a few ulps of |lo| and |hi|: about 1e-4 mm in float32 at 1e3 mm). The cell of a
    point is chosen per axis by the floor of its position; a point on a grid face, or within push of it (or 1.5 ulps
    of the coordinate) and moving towards it, goes to the cell u leads into (a point is never moved against u; an
    axis along which u is 0 never moves a point across a face). Every step from a point therefore runs at least
    min(smax, margin - 2 push, distance to a volume boundary), however a grazing lane sits against a grid face, and a caller
    stepping in another frame (coarser float ulps) still crosses the face. The grid's outer faces end no step (e is
    the distance to an inner face, inf where there is none). locate(x) is nav.locate(x) on the cell holding x.
    Derivatives follow the full search's with that step limit (the reach enters through s); the cell choice carries
    none.

    Cost per lane and call: K boxes, independent of the nest's size; the extra steps at grid faces are the price."""

    def __init__(self, nav, cell, lo=None, hi=None, margin=0.1):
        faces = []
        for i, (s, R, t, blo, bhi) in enumerate(nav.volumes):
            f = _axis_box(s)
            if f is None:
                raise ValueError(f"GridNestedNavigator: volume {i} ({s.tag}) is not a single axis-face box")
            faces.append(sorted(f, key=lambda q: (q[0], q[1])))
        self.nav, self.margin = nav, float(margin)
        self.labels, self.names = nav.labels, nav.names
        self.material_index, self.parent = nav.material_index, nav.parent
        v = len(nav.volumes)
        if v == 0:
            raise ValueError("GridNestedNavigator: the nest has no volumes")
        boxes = [_box_corners(np.asarray(blo, float), np.asarray(bhi, float), np.asarray(R, float),
                              np.asarray(t, float)) for s, R, t, blo, bhi in nav.volumes]
        glo = np.array([b[0] for b in boxes]).reshape(v, 3)
        ghi = np.array([b[1] for b in boxes]).reshape(v, 3)
        lo = glo.min(axis=0) if lo is None else np.asarray(lo, float)
        hi = ghi.max(axis=0) if hi is None else np.asarray(hi, float)
        cell = np.broadcast_to(np.asarray(cell, float), (3,)).copy()
        if np.any(cell <= 0) or np.any(hi <= lo):
            raise ValueError("GridNestedNavigator: cell sizes must be positive and lo < hi")
        n = np.maximum(np.ceil((hi - lo) / cell - 1e-12).astype(np.int64), 1)
        self.lo, self.cell, self.shape = lo, cell, n
        i0 = np.clip(np.floor((glo - self.margin - lo) / cell).astype(np.int64), 0, n - 1)
        i1 = np.clip(np.floor((ghi + self.margin - lo) / cell).astype(np.int64), 0, n - 1)
        lists = [set() for _ in range(int(np.prod(n)))]
        flat = np.arange(int(np.prod(n))).reshape(tuple(n))
        for j in range(v):
            for c in flat[i0[j, 0]:i1[j, 0] + 1, i0[j, 1]:i1[j, 1] + 1, i0[j, 2]:i1[j, 2] + 1].ravel():
                p = j
                while p >= 0 and p not in lists[c]:
                    lists[c].add(p)
                    p = int(nav.parent[p])
        self.k = k = max(1, max(len(c) for c in lists))
        table = np.full((len(lists), k), v, np.int32)                  # v: the padding volume
        pslot = np.full((len(lists), k), -1, np.int32)
        for c, members in enumerate(lists):
            order = sorted(members)
            slot = {vol: m for m, vol in enumerate(order)}
            table[c, :len(order)] = order
            pslot[c, :len(order)] = [slot.get(int(nav.parent[vol]), -1) for vol in order]
        self.table, self.pslot = table, pslot
        # per volume (and the padding volume, last): placement, local box, faces ordered by (axis, sign), score
        self._R = np.concatenate([np.array([np.asarray(R, float) for _, R, *_ in nav.volumes]).reshape(v, 3, 3),
                                  np.eye(3)[None]])
        self._t = np.concatenate([np.array([np.asarray(t, float) for _, _, t, *_ in nav.volumes]).reshape(v, 3),
                                  np.zeros((1, 3))])
        self._blo = np.concatenate([np.array([np.asarray(b, float) for *_, b, _ in nav.volumes]).reshape(v, 3) - 1e-9,
                                    np.full((1, 3), np.inf)])
        self._bhi = np.concatenate([np.array([np.asarray(b, float) for *_, b in nav.volumes]).reshape(v, 3) + 1e-9,
                                    np.full((1, 3), -np.inf)])
        self._axis = np.array([q[0] for q in faces[0]]) if faces else np.array([0, 0, 1, 1, 2, 2])
        if any([q[0] for q in f] != self._axis.tolist() for f in faces):
            raise ValueError("GridNestedNavigator: face axes differ between boxes")
        self._sgn = np.concatenate([np.array([[q[1] for q in f] for f in faces]).reshape(v, 6), np.ones((1, 6))])
        self._off = np.concatenate([np.array([[q[2] for q in f] for f in faces]).reshape(v, 6), np.zeros((1, 6))])
        self._tol = np.concatenate([np.array([[q[3] for q in f] for f in faces]).reshape(v, 6), np.zeros((1, 6))])
        self._score = np.concatenate([np.asarray(nav.score, np.int64), [0]])
        self._vparent = np.concatenate([np.asarray(nav.parent, np.int64), [-2]])

    def _cell(self, x, u=None, push=None):
        """(flat cell index [N], ijk [N, 3]) of the points: per axis by floor, then (with u) a point on a face, or
        within push of it (or 1.5 ulps of the coordinate) and moving towards it, goes to the cell u leads into; clipped
        to the grid."""
        dt = x.dtype
        lo, cell = _c(self.lo, dt), _c(self.cell, dt)
        n = np.asarray(self.shape, np.int64)
        ijk = jnp.clip(jnp.floor((x - lo) / cell), 0, n - 1)
        if u is not None:
            q = x - (lo + ijk * cell)
            ulp = jnp.finfo(dt).eps * jnp.exp2(jnp.floor(jnp.log2(jnp.maximum(jnp.abs(x), 1.0))))
            reach = jnp.maximum(push[:, None], 1.5 * ulp)
            up = (u > 0) & (q >= cell - reach)
            down = (u < 0) & (q <= reach)
            ijk = jnp.clip(ijk + up.astype(dt) - down.astype(dt), 0, n - 1)
        ijk = lax.stop_gradient(ijk).astype(jnp.int64)
        return (ijk[:, 0] * n[1] + ijk[:, 1]) * n[2] + ijk[:, 2], ijk

    def cell_exit(self, x, u, push=None):
        """(flat [N], e [N]): the grid cell of each step from x along u (as next_boundary chooses it) and the distance
        to its exit through an inner face (inf: none ahead)."""
        dt = _float(x, u)
        x, u = jnp.asarray(x, dt), jnp.asarray(u, dt)
        push = self._push(x, push)
        flat, ijk = self._cell(x, u, push)
        lo, cell = _c(self.lo, dt), _c(self.cell, dt)
        n = np.asarray(self.shape, np.int64)
        base = lo + ijk.astype(dt) * cell
        safe = jnp.where(u == 0, 1.0, u)
        up = jnp.where((u > 0) & (ijk < n - 1), (base + cell - x) / safe, _INF)
        down = jnp.where((u < 0) & (ijk > 0), (base - x) / safe, _INF)
        return flat, jnp.maximum(jnp.min(jnp.minimum(up, down), axis=1), 0.0)

    def reach(self, x, u, push=None):
        """(flat [N], r [N]): the grid cell of each step from x along u and how far the step may run before the grid
        ends it, max(cell exit, margin - 2 push) (next_boundary's limit before smax)."""
        dt = _float(x, u)
        x, u = jnp.asarray(x, dt), jnp.asarray(u, dt)
        push = self._push(x, push)
        flat, e = self.cell_exit(x, u, push)
        return flat, jnp.maximum(e, jnp.maximum(_c(self.margin, dt) - 2 * push, 0.0))

    def _push(self, x, push):
        n = x.shape[0]
        if push is None:
            push = 16 * jnp.finfo(x.dtype).eps * jnp.maximum(1.0, jnp.max(jnp.abs(x), axis=1))
        return jnp.broadcast_to(jnp.asarray(push, x.dtype), (n,))

    def _gather(self, flat, dt):
        vid = jnp.take(jnp.asarray(self.table), flat, axis=0)                 # [N, K]
        pslot = jnp.take(jnp.asarray(self.pslot), flat, axis=0)
        g = {name: jnp.take(jnp.asarray(_c(getattr(self, name), dt)), vid, axis=0)
             for name in ("_R", "_t", "_blo", "_bhi", "_sgn", "_off", "_tol")}
        return vid, pslot, g

    @staticmethod
    def _frame(x, t, R):
        """(x - t) @ R per candidate, written as _mm writes it ([N, 3] and [N, K, 3], [N, K, 3, 3] -> [N, K, 3])."""
        a = x[:, None, :] - t if t is not None else x
        return a[..., 0, None] * R[..., 0, :] + a[..., 1, None] * R[..., 1, :] + a[..., 2, None] * R[..., 2, :]

    def _chain(self, a, pslot):
        """inside [N, K]: a with every listed ancestor's a (slots in nest order, a parent before its daughters)."""
        cols = []
        for m in range(a.shape[1]):
            c = a[:, m]
            if m:
                prev = jnp.stack(cols, axis=1)
                pm = pslot[:, m]
                c = c & jnp.where(pm >= 0, jnp.take_along_axis(prev, jnp.clip(pm, 0, m - 1)[:, None], axis=1)[:, 0],
                                  True)
            cols.append(c)
        return jnp.stack(cols, axis=1)

    def _pick(self, inside, vid):
        score = jnp.where(inside, jnp.take(jnp.asarray(self._score), vid), 0)
        best = jnp.argmax(score, axis=1)
        vbest = jnp.take_along_axis(vid, best[:, None], axis=1)[:, 0]
        return jnp.where(jnp.max(score, axis=1) > 0, (vbest + 1).astype(best.dtype), 0), best

    def locate(self, x):
        """[N] label of the innermost volume holding each point (0: none), as nav.locate."""
        x = jnp.asarray(x, _float(x))
        dt = x.dtype
        flat, _ = self._cell(x)
        vid, pslot, g = self._gather(flat, dt)
        q = self._frame(x, g["_t"], g["_R"])                                  # [N, K, 3]
        c = jnp.ones(vid.shape, bool)
        for f, k in enumerate(self._axis):
            c = c & (g["_sgn"][..., f] * q[..., k] <= g["_tol"][..., f])
        c = c & (vid < len(self.nav.volumes))
        return self._pick(self._chain(c, pslot), vid)[0]

    def next_boundary(self, x, u, smax, push=None):
        """(label [N], distance [N]) of steps from x along u, at most smax and at most the grid cell's exit; see the
        class."""
        dt = _float(x, u)
        x, u = jnp.asarray(x, dt), jnp.asarray(u, dt)
        n = x.shape[0]
        smax = jnp.broadcast_to(jnp.asarray(smax, dt), (n,))
        push = self._push(x, push)
        flat, e = self.reach(x, u, push)
        lim = jnp.maximum(jnp.minimum(smax, e), push)
        delta = u * jnp.maximum(lim, jnp.maximum(4 * push, _c(CLASSIFY_MM, dt)))[:, None]
        length = _norm(delta)
        snap = (push / jnp.where(length > 0, length, 1.0))[:, None]
        vid, pslot, g = self._gather(flat, dt)
        o = self._frame(x, g["_t"], g["_R"])
        d = self._frame(delta[:, None, :], None, g["_R"])
        cand = jnp.all((jnp.maximum(o, o + d) >= g["_blo"]) & (jnp.minimum(o, o + d) <= g["_bhi"]), axis=-1)
        r = []
        for f, k in enumerate(self._axis):
            sg = g["_sgn"][..., f]
            gap = g["_off"][..., f] - sg * o[..., k]          # the face's normal distance: _box_first's gap
            root = _ratio(gap, sg * d[..., k])
            root = jnp.where((root < snap) | (jnp.abs(gap) <= push[:, None]), 0.0, root)
            root = jnp.clip(root, 0, 1)
            r.append(jnp.where(root == 0, 0.0, root))
        zero, one = jnp.zeros(vid.shape, dt), jnp.ones(vid.shape, dt)
        v = [zero] + _sort_net(r) + [one]
        first_in = first_out = jnp.full(vid.shape, _INF, dt)
        for a, b in zip(v[:-1], v[1:]):
            mid = 0.5 * (a + b)
            inside = jnp.ones(vid.shape, bool)
            for f, k in enumerate(self._axis):
                p = o[..., k] + mid * d[..., k]
                inside = inside & (g["_sgn"][..., f] * p <= g["_tol"][..., f])
            valid = b > a
            first_in = jnp.minimum(first_in, jnp.where(valid & inside, a, _INF))
            first_out = jnp.minimum(first_out, jnp.where(valid & ~inside, a, _INF))
        label, best = self._pick(self._chain(cand & (first_in <= 0), pslot), vid)
        cur = label - 1
        enter = jnp.where(cand, first_in, _INF)
        leave = jnp.where(cand, first_out, 0.0)
        out = jnp.where(label > 0, jnp.take_along_axis(leave, best[:, None], axis=1)[:, 0], _INF)
        kids = jnp.take(jnp.asarray(self._vparent), vid) == cur[:, None]
        out = jnp.minimum(out, jnp.min(jnp.where(kids, enter, _INF), axis=1))
        dist = jnp.minimum(jnp.minimum(out, 1.0) * length, lim)
        return label, jnp.minimum(jnp.minimum(dist, e), smax)


class NestedExactDevice:
    """Device twin of csg.NestedExact for navigator_jax.DeviceNavigator(..., exact_device=NestedExactDevice): the
    factory signature (exact, origin, cell, shape, reach, dtype) of navigator_jax; the grid arguments are not needed
    (every chord is resolved whole) and the computation follows the dtype of the positions."""

    def __init__(self, exact, origin=None, cell=None, shape=None, reach=None, dtype=None):
        self.nav = DeviceNestedNavigator(exact.nested)
        self.label_layer = np.asarray(exact.label_layer, np.int64)
        self.volume_key = np.asarray(exact.volume_key, np.int64)
        self.n_keys = len(exact.keys)

    def locate_layer(self, x):
        """[N] 1 + the key index of the volume at x (0: none, or a void volume)."""
        return jnp.asarray(self.label_layer)[self.nav.locate(x)]

    def layer_columns(self, x0, x1):
        """[N, len(keys)] own-region lengths [mm] per key along the chords x0 -> x1."""
        own = self.nav.volume_columns_d(x0, x1 - x0)
        out = jnp.zeros((own.shape[0], self.n_keys), own.dtype)
        for i, k in enumerate(self.volume_key):
            if k >= 0:
                out = out.at[:, k].add(own[:, i])
        return out
