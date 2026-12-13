"""Convex pieces and boxes for ray and placement geometry (NumPy, float64 unless the inputs say otherwise).

- Piece / box_piece / prism_pieces / triangulate: convex obstacle pieces (vertices and unit face normals); an extruded
  simple polygon is ear-clipped into triangular prisms.
- PieceSet: pieces packed for vectorised tests (AABB, zero-padded face normals [n, K, 3] and their projections);
  cut_faces / cut_back move one face of named volumes back along an axis.
- separation / sweep: separating-axis tests of axis-aligned boxes against the pieces (signed gap; translation
  intervals that overlap).
- clip_prisms: chords of a bounding box clipped to triangular prisms; box_hits: slab test of lines against one box;
  framed_box_paths: lines through boxes given in per-group local frames (crossings.crossings per group).
- ray_chord / classify_faces: remaining entry-ray distance to a box exit, and which faces a chord's endpoints lie on.
- halfspace_cut / grown / meets: half-space cuts of world.load pieces, and grown or line-tested world.PieceSets.

Two packed-piece classes: convex.PieceSet (face normals and their projections, for box-piece tests) and
world.PieceSet (planes, for material columns); grown and meets take a world.PieceSet. framed_box_paths imports
crossings on first use (crossings enables JAX float64 at import when JAX is installed).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import world as world_mod

K = 6                                             # max face normals per piece (box 3, triangular prism 4)
TOL_MM = .01                                      # ray_chord / classify_faces boundary tolerance [mm]


@dataclass
class Piece:
    """One convex piece of an obstacle volume."""
    volume: str               # G4 volume name
    verts: np.ndarray         # [m, 3] mm
    normals: np.ndarray       # [k, 3] unit face normals


def box_piece(volume, center, half, R=None):
    R = np.eye(3) if R is None else R
    s = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    return Piece(volume, (s * np.asarray(half, float)) @ R.T + np.asarray(center, float), R.T.copy())


def _area2(p):
    x, y = p[:, 0], p[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def triangulate(poly):
    """Ear-clipping triangulation of a simple polygon [n, 2] -> list of index triples."""
    idx = list(range(len(poly)))
    if _area2(poly) < 0:
        idx.reverse()
    tris = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, cc = poly[i0], poly[i1], poly[i2]
            if cross(a, b, cc) <= 1e-9:                    # reflex or degenerate
                continue
            inside = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                p = poly[j]
                if cross(a, b, p) > -1e-9 and cross(b, cc, p) > -1e-9 and cross(cc, a, p) > -1e-9:
                    inside = True
                    break
            if inside:
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            break
        else:                                              # no ear (degenerate polygon): drop a collinear vertex
            idx.pop(0)
    if len(idx) == 3:
        tris.append(tuple(idx))
    return tris


def prism_pieces(volume, uv, hlen, center, R):
    """Convex prisms of an extruded polygon (vertices uv [n, 2] in the local u-v plane, half length hlen along w)."""
    out = []
    for tri in triangulate(np.asarray(uv, float)):
        t = np.asarray(uv, float)[list(tri)]
        if abs(_area2(t)) < 1e-6:
            continue
        loc = np.array([[x, y, z] for z in (-hlen, hlen) for x, y in t])
        nrm = [np.array([0.0, 0.0, 1.0])]
        for i in range(3):
            e = t[(i + 1) % 3] - t[i]
            n = np.array([e[1], -e[0], 0.0])
            nrm.append(n / np.linalg.norm(n))
        out.append(Piece(volume, loc @ R.T + np.asarray(center, float), np.array(nrm) @ R.T))
    return out


@dataclass
class PieceSet:
    """Pieces packed for vectorised tests: AABB, face normals [n, K, 3] (zero-padded) and projections."""
    volume: list
    lo: np.ndarray
    hi: np.ndarray
    normals: np.ndarray
    plo: np.ndarray
    phi: np.ndarray
    kind: list = field(default_factory=list)

    @classmethod
    def of(cls, pieces, kind=None):
        n = len(pieces)
        lo, hi = np.zeros((n, 3)), np.zeros((n, 3))
        nr, plo, phi = np.zeros((n, K, 3)), np.zeros((n, K)), np.zeros((n, K))
        for i, p in enumerate(pieces):
            lo[i], hi[i] = p.verts.min(0), p.verts.max(0)
            k = len(p.normals)
            nr[i, :k] = p.normals
            pr = p.verts @ p.normals.T
            plo[i, :k], phi[i, :k] = pr.min(0), pr.max(0)
        return cls([p.volume for p in pieces], lo, hi, nr, plo, phi, list(kind or [""] * n))

    @classmethod
    def boxes(cls, names, lo, hi, kind=None):
        lo, hi = np.asarray(lo, float).reshape(-1, 3), np.asarray(hi, float).reshape(-1, 3)
        n = len(lo)
        return cls(list(names), lo, hi, np.zeros((n, K, 3)), np.zeros((n, K)), np.zeros((n, K)),
                   list(kind or [""] * n))

    def __len__(self):
        return len(self.volume)

    def take(self, idx):
        idx = np.asarray(idx, int)
        return PieceSet([self.volume[i] for i in idx], self.lo[idx], self.hi[idx], self.normals[idx], self.plo[idx],
                        self.phi[idx], [self.kind[i] for i in idx])

    @staticmethod
    def cat(sets):
        sets = [s for s in sets if len(s)]
        if not sets:
            return PieceSet.boxes([], np.zeros((0, 3)), np.zeros((0, 3)))
        return PieceSet(sum((s.volume for s in sets), []), np.concatenate([s.lo for s in sets]),
                        np.concatenate([s.hi for s in sets]), np.concatenate([s.normals for s in sets]),
                        np.concatenate([s.plo for s in sets]), np.concatenate([s.phi for s in sets]),
                        sum((s.kind for s in sets), []))


def cut_faces(ps, cuts):
    """The half-spaces of cut_back: [(volume, depth mm, axis, sign, face)] for cuts [(volume, depth, axis, sign)],
    face the signed coordinate of the volume's new face (what remains of it has sign * x[axis] <= face): its face on
    the +sign side of the axis in ps, moved back by depth."""
    out = []
    for vol, depth, axis, sign in cuts:
        idx = [i for i, v in enumerate(ps.volume) if v == vol]
        if not idx:
            raise ValueError(f"cut_back: no volume {vol}")
        face = max(sign * (ps.hi[i, axis] if sign > 0 else ps.lo[i, axis]) for i in idx) - depth
        out.append((vol, float(depth), int(axis), int(sign), float(face)))
    return out


def cut_back(ps, cuts):
    """A copy of ps with volumes cut back: cuts [(volume, depth mm, axis, sign)], the volume's face on the +sign side
    of the axis moved back by depth: every piece of the volume is intersected with that half-space (the other face
    projections are kept, so separation tests stay conservative)."""
    lo, hi, plo, phi = ps.lo.copy(), ps.hi.copy(), ps.plo.copy(), ps.phi.copy()
    for vol, depth, axis, sign in cuts:
        idx = [i for i, v in enumerate(ps.volume) if v == vol]
        if not idx:
            raise ValueError(f"cut_back: no volume {vol}")
        face = max(sign * (hi[i, axis] if sign > 0 else lo[i, axis]) for i in idx) - depth   # new face, signed
        for i in idx:
            cut = sign * (hi[i, axis] if sign > 0 else lo[i, axis]) - face
            if cut <= 0:
                continue
            if sign > 0:
                hi[i, axis] -= cut
            else:
                lo[i, axis] += cut
            for k, n in enumerate(ps.normals[i]):
                if n[axis] * sign > 0.999:
                    phi[i, k] -= cut
                elif n[axis] * sign < -0.999:
                    plo[i, k] += cut
            if hi[i, axis] < lo[i, axis]:
                raise ValueError(f"cut_back: {vol} cut through ({depth} mm)")
    return PieceSet(list(ps.volume), lo, hi, ps.normals.copy(), plo, phi, list(ps.kind))


def _axes(blo, bhi, ps, pad):
    """Box (inflated by pad) and piece projections on every axis: (box centre, box radius, piece lo, piece hi) each
    [nb, np, 3 + K]; padded normals get an always-overlapping interval."""
    c, h = 0.5 * (blo + bhi), np.maximum(0.5 * (bhi - blo) + pad, 0.0)
    cw = np.broadcast_to(c[:, None, :], (len(c), len(ps), 3))
    rw = np.broadcast_to(h[:, None, :], (len(c), len(ps), 3))
    plw = np.broadcast_to(ps.lo[None], (len(c), len(ps), 3))
    phw = np.broadcast_to(ps.hi[None], (len(c), len(ps), 3))
    cn = np.einsum("bi,pki->bpk", c, ps.normals)
    rn = np.einsum("bi,pki->bpk", h, np.abs(ps.normals))
    live = np.any(ps.normals != 0, axis=2)[None]
    big = 1e15
    pln = np.where(live, ps.plo[None], -big)
    phn = np.where(live, ps.phi[None], big)
    return (np.concatenate([cw, np.broadcast_to(cn, rn.shape)], 2), np.concatenate([rw, rn], 2),
            np.concatenate([plw, np.broadcast_to(pln, rn.shape)], 2), np.concatenate([phw, np.broadcast_to(phn, rn.shape)], 2))


def separation(blo, bhi, ps):
    """Signed separation [nb, np] of boxes and pieces: > 0 the largest gap along a separating axis, < 0 minus the
    smallest penetration (overlap depth along the best axis)."""
    blo, bhi = np.asarray(blo, float).reshape(-1, 3), np.asarray(bhi, float).reshape(-1, 3)
    if not len(blo) or not len(ps):
        return np.zeros((len(blo), len(ps)))
    c, r, pl, ph = _axes(blo, bhi, ps, 0.0)
    gap = np.maximum(pl - (c + r), (c - r) - ph)
    return gap.max(2)


def sweep(blo, bhi, ps, d, pad):
    """Open intervals (t0, t1) [nb, np] of translations t d of each box (inflated by pad) that overlap each piece;
    t0 = t1 = nan where the box never overlaps it."""
    blo, bhi = np.asarray(blo, float).reshape(-1, 3), np.asarray(bhi, float).reshape(-1, 3)
    if not len(blo) or not len(ps):
        z = np.full((len(blo), len(ps)), np.nan)
        return z, z.copy()
    c, r, pl, ph = _axes(blo, bhi, ps, pad)
    d = np.asarray(d, float)
    dn = np.concatenate([np.broadcast_to(d, (len(ps), 3)), np.einsum("i,pki->pk", d, ps.normals)], 1)[None]
    a, b = pl - r - c, ph + r - c                       # need t dn in (a, b)
    with np.errstate(divide="ignore", invalid="ignore"):
        lo = np.where(np.abs(dn) > 1e-12, np.minimum(a / dn, b / dn), np.where((a < 0) & (b > 0), -np.inf, np.inf))
        hi = np.where(np.abs(dn) > 1e-12, np.maximum(a / dn, b / dn), np.where((a < 0) & (b > 0), np.inf, -np.inf))
    t0, t1 = lo.max(2), hi.min(2)
    bad = ~(t1 > t0 + 1e-9)
    return np.where(bad, np.nan, t0), np.where(bad, np.nan, t1)


def clip_prisms(a, b, half, orient):
    """Chords a -> b [m, 3] (box-local, bounding-box centre) clipped to triangular prisms: apex at +n (orient +1) or
    -n (-1), base 2 half[1] at -n / +n, height 2 half[0]; orient 0 rows (rectangles) are kept as they are.
    Returns (a', b', keep): inside the prism |v| <= (w / 2) (t / 2 - orient u) / t."""
    a, b = np.asarray(a), np.asarray(b)
    t, w = 2 * half[:, 0], 2 * half[:, 1]
    o = np.asarray(orient).astype(a.dtype)
    tri = o != 0
    lo, hi = np.zeros(len(a), a.dtype), np.ones(len(a), a.dtype)
    for s in (1.0, -1.0):
        nu, nv, h = o * w / 2, s * t, w * t / 4
        f0 = nu * a[:, 0] + nv * a[:, 1] - h
        f1 = nu * b[:, 0] + nv * b[:, 1] - h
        den = f0 - f1
        tau = f0 / np.where(den != 0, den, 1)
        lo = np.where(tri & (f0 > 0), np.where(f1 > 0, 2.0, np.maximum(lo, tau)), lo)
        hi = np.where(tri & (f0 <= 0) & (f1 > 0), np.minimum(hi, tau), hi)
    keep = hi > lo
    ab = b - a
    return a + lo[:, None] * ab, a + hi[:, None] * ab, keep


def box_hits(o, d, lo, hi):
    """Slab test of lines o + t d (t >= 0) against one box [lo, hi]: (entry t clamped at 0 [n], hit [n])."""
    inv = 1.0 / np.where(d == 0, 1e-30, d)
    t1, t2 = (lo - o) * inv, (hi - o) * inv
    t_in = np.maximum(np.minimum(t1, t2).max(1), 0)
    t_out = np.maximum(t1, t2).min(1)
    return t_in, t_out > t_in


def framed_box_paths(axes, box_sector, center, halflen, origin, direction, chunk=4096):
    """Rows (track, box, t_in, t_out) of straight lines through boxes given in their group-local frames: box i is an
    axis-aligned box (center[i] @ A.T +- halflen[i]) in the frame A = axes[box_sector[i]] (rows: the local axes)."""
    from . import crossings as XC
    out = []
    for s in np.unique(box_sector):
        boxes = np.flatnonzero(box_sector == s)
        A = axes[s]
        o, d = origin @ A.T, direction @ A.T
        c, h = center[boxes] @ A.T, halflen[boxes]
        lo, hi = c - h, c + h
        _, keep = box_hits(o, d, lo.min(0), hi.max(0))
        tk = np.flatnonzero(keep)
        if not len(tk):
            continue
        x = XC.crossings(o[tk], d[tk], lo, hi, chunk=chunk)
        if len(x):
            out.append(np.stack([tk[x[:, 0].astype(np.int64)], boxes[x[:, 1].astype(np.int64)], x[:, 2], x[:, 3]], 1))
    return np.concatenate(out) if out else np.zeros((0, 4))


def ray_chord(entry, direction, center, half, tolerance=TOL_MM):
    """Remaining entry-ray distance to box exit; NaN for invalid/outside/zero rays.

    Only coordinates outside by <= tolerance are snapped to the boundary. Parallel
    axes impose no exit distance. Directions need not be normalized.
    """
    q, d = np.asarray(entry, float) - center, np.asarray(direction, float)
    norm = np.linalg.norm(d, axis=1)
    u = np.divide(d, norm[:, None], out=np.zeros_like(d), where=norm[:, None] > 0)
    valid = np.isfinite(q).all(1) & np.isfinite(d).all(1) & (norm > 0)
    valid &= (np.abs(q) <= half + tolerance).all(1)
    q = np.clip(q, -half, half)
    distance = np.divide(np.where(u >= 0, half, -half) - q, u,
                         out=np.full_like(q, np.inf), where=np.abs(u) > 1e-14).min(1)
    return np.where(valid & (distance > tolerance), distance, np.nan)


def classify_faces(entry, exit, center, half, thickness_axis, tolerance=TOL_MM):
    """Unique opposite thickness faces -> through; other unique faces -> edge/clipped.

    Interior, outside and corner/edge-tied endpoints are ambiguous, including stops
    ending inside.
    """
    q0, q1 = np.asarray(entry) - center, np.asarray(exit) - center
    f0, f1 = np.abs(np.abs(q0) - half) <= tolerance, np.abs(np.abs(q1) - half) <= tolerance
    unique = (f0.sum(1) == 1) & (f1.sum(1) == 1)
    unique &= (np.abs(q0) <= half + tolerance).all(1) & (np.abs(q1) <= half + tolerance).all(1)
    axis = np.asarray(thickness_axis, int)[:, None]
    through = unique & (f0.argmax(1) == axis[:, 0]) & (f1.argmax(1) == axis[:, 0])
    through &= (np.take_along_axis(q0, axis, 1) * np.take_along_axis(q1, axis, 1))[:, 0] < 0
    return np.where(through, "thickness_through", np.where(unique, "edge_clipped", "ambiguous"))


def halfspace_cut(pieces, names, byname, eps=1e-9):
    """(kept, removed) of world.load pieces (material, planes [k, 4] n.x <= d, lo, hi) under axis cuts, each a list
    of (index of the piece it comes from, piece). byname: {piece name: [cut_faces rows (volume, depth, axis, sign, face), ...]} (only axis, sign and face are used); every
    piece of a named volume is intersected with sign * x[axis] <= face (kept; left out when nothing is left, within
    eps) and with its complement (removed). Pieces whose name is not in byname are kept as they are."""
    kept, removed = [], []
    for i, (q, nm) in enumerate(zip(pieces, names)):
        if nm not in byname:
            kept.append((i, q))
            continue
        mat, P, lo, hi = q[0], np.asarray(q[1], float), np.array(q[2], float), np.array(q[3], float)
        alive = True
        for _, _, axis, sign, face in byname[nm]:
            e = np.zeros(3)
            e[axis] = sign
            # removed part: the piece as it is so far, on the far side of the face
            rlo, rhi = lo.copy(), hi.copy()
            if sign > 0:
                rlo[axis] = max(rlo[axis], face)
            else:
                rhi[axis] = min(rhi[axis], -face)
            if alive and rhi[axis] > rlo[axis] + eps:
                removed.append((i, (mat, np.vstack([P, [*(-e), -face]]), rlo, rhi)))
            # kept part
            P = np.vstack([P, [*e, face]])
            if sign > 0:
                hi[axis] = min(hi[axis], face)
            else:
                lo[axis] = max(lo[axis], -face)
            alive = alive and hi[axis] > lo[axis] + eps
        if alive:
            kept.append((i, (mat, P, lo, hi)))
    return kept, removed


def grown(ps, pad):
    """A copy of a world.PieceSet with every piece grown by pad (planes moved out, boxes grown)."""
    out = world_mod.PieceSet.__new__(world_mod.PieceSet)
    out.mats, out.mat = ps.mats, ps.mat
    out.lo, out.hi = ps.lo - pad, ps.hi + pad
    P = ps.P.copy()
    real = P[:, :, 3] < 1e29                                   # padding planes stay as they are
    P[:, :, 3] = np.where(real, P[:, :, 3] + pad, P[:, :, 3])
    out.P = P
    return out.build_grid(getattr(ps, "cell", 250.0))


def meets(ps, o, d, t, chunk=100_000):
    """Lines o + s d, s in [0, t], that cross the pieces of ps."""
    out = np.zeros(len(o), bool)
    for a in range(0, len(o), chunk):
        sl = slice(a, a + chunk)
        col = ps.column(o[sl], d[sl], np.asarray(t, float)[sl])
        for v in col.values():
            out[sl] |= v > 0
    return out

