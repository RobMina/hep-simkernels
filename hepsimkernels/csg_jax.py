"""Device (JAX) twin of hepsimkernels.csg: envelope membership and exact straight-chord material columns.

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
from .csg import BOOLEANS, FULL_PHI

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
        root = jnp.sqrt(jnp.maximum(disc, 0))
        out += [jnp.where(disc >= 0, _ratio(-b + sg * root, a), _INF) for sg in (-1, 1)]
    if s.width < FULL_PHI:
        for phi in (s.phi, s.phi + s.width):
            n = _c(np.array([-np.sin(phi), np.cos(phi), 0.0]), dt)
            out.append(_ratio(-_mm(o, n), _mm(d, n)))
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
            root = jnp.sqrt(jnp.maximum(disc, 0.0))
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
        length = jnp.linalg.norm(delta, axis=1)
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
