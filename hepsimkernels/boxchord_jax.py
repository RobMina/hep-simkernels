"""Exact chords of straight lines through oriented boxes, differentiable in the lines and in the boxes, and the
candidate boxes of a line for a geometry that moves within a margin.

For a forward model that moves detector elements (an alignment or a geometry-calibration fit) the quantities that
change with the geometry are which boxes a line crosses, where it enters and leaves each, and the chord length. With
the candidate set fixed, these are continuous, piecewise linear functions of the line and of the box placements, and
this module computes them with exact derivatives between the kinks.

* :func:`box_chords`: per (line, box) pair, the slab interval of the line ``o + lam u`` through a box given by its
  centre, the unit vectors of its local axes and its half-widths (all traced): entry and exit parameters, chord
  length, entry and exit points in the box's local frame (the coordinate along the entry or exit face's normal set
  exactly to that face), the entry and exit faces and whether the line crosses the box at all. The algebra is the
  slab form of the box roots of ``csg_jax`` (``_box_cuts`` / ``chord_intervals`` with traced box parameters, PR
  #50): per axis the two face roots, the entry the largest of the near roots and the exit the smallest of the far
  roots.
* :func:`candidates`: per line, the boxes whose axis-aligned bounding box, widened by a margin, the line crosses, as
  a padded index list with a capacity and an overflow flag (as ``crossings_jax.topk``, for whole lines rather than
  rays). For fixed lines and a margin at least the largest displacement of any point of any box over the geometries a
  fit visits, every box a line can cross in any of those geometries is a candidate, so the candidate set (an integer
  structure, not differentiable) is chosen once and the chords are then traced over it. If the lines move too (fitted
  line parameters), the margin must also cover the largest displacement of the line over the region the boxes occupy
  (offset plus direction change times the distance from ``o``); the candidates are those of the whole line, so boxes
  outside a segment that is later clipped still count towards the capacity. :func:`aabb` gives the bounding boxes of
  oriented boxes.

Kinks and their derivatives. ``lam_in`` (``lam_out``) is a maximum (minimum) over the three axes: where two face roots
tie (the line through an edge or corner of the box), the derivative is that of one of them (the first in axis order
on an exact tie). The length is ``max(lam_out - lam_in, 0) |u|``: it goes to zero continuously at grazing incidence,
with a kink there; a line that misses gets zero length and zero derivatives. A line parallel to a pair of faces (a
local direction component of magnitude at most ``PARALLEL`` x |u|, e.g. exactly zero for an axis-aligned line) has no
roots on that axis: the slab is the whole line where the line lies between the two faces, else empty, and its
derivatives in that axis are zero (no 0 x inf in reverse mode). Gradient checks therefore sample points away from
edges, corners and grazing incidence.

Precision. Everything computes in the floating dtype of the inputs (float32 or float64, the promoted dtype of ``o``,
``u``, ``centre``, ``axes``, ``half``). In float32 pass positions relative to a nearby origin (e.g. ``o - c_nominal``
and ``centre - c_nominal`` formed in float64 on the host, then cast): the local coordinates are differences of the
inputs, so their absolute rounding is about eps x |input|.

Shapes: ``o``, ``u`` [..., 3], ``centre`` [..., 3], ``axes`` [..., 3, 3] (row k the unit vector of local axis k in the
frame of ``o``; orthonormal rows, which the caller keeps: a non-orthonormal frame gives a parallelepiped, not a box),
``half`` [..., 3]; the leading dimensions broadcast against each other.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

PARALLEL = 1e-12        # |local direction component| <= PARALLEL x |u|: the line is parallel to that pair of faces


class BoxChords(NamedTuple):
    lam_in: object      # [...] entry parameter of the line o + lam u (0 where the line misses the box)
    lam_out: object     # [...] exit parameter (0 where it misses)
    length: object      # [...] chord length (lam_out - lam_in) |u|, 0 where it misses
    hit: object         # [...] bool: the line crosses the box (lam_out > lam_in, both finite)
    local_in: object    # [..., 3] entry point in the box's local frame (0 where it misses)
    local_out: object   # [..., 3] exit point in the box's local frame (0 where it misses)
    face_in: object     # [...] int: entry face 2 k + (0: -h_k face, 1: +h_k face); -1 where it misses
    face_out: object    # [...] int: exit face, as face_in


def _dtype(*xs):
    dt = jnp.result_type(*xs)
    if not jnp.issubdtype(dt, jnp.floating):
        raise TypeError(f"box_chords needs floating inputs, got {dt}")
    return dt


def _norm(v):
    """|v| over the last axis, with a zero (not NaN) tangent at v = 0."""
    sq = jnp.sum(v * v, axis=-1)
    pos = sq > 0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, sq, 1.0)), 0.0)


def box_chords(o, u, centre, axes, half, lam_lo=None, lam_hi=None):
    """The chords of the lines ``o + lam u`` through the boxes (``centre``, ``axes``, ``half``): a :class:`BoxChords`
    (module docstring). ``lam_lo`` / ``lam_hi`` (optional, broadcastable to the pair shape): clip the line to the
    segment ``lam_lo <= lam <= lam_hi``; an end inside the box is then the entry or exit, with face -1."""
    dt = _dtype(o, u, centre, axes, half)
    o, u, centre, axes, half = (jnp.asarray(x, dt) for x in (o, u, centre, axes, half))
    r = o - centre
    a = jnp.sum(axes * r[..., None, :], axis=-1)            # [..., 3] local coordinates of o
    b = jnp.sum(axes * u[..., None, :], axis=-1)            # [..., 3] local direction
    shape = jnp.broadcast_shapes(a.shape, b.shape, half.shape)
    a, b, h = (jnp.broadcast_to(x, shape) for x in (a, b, half))
    un = _norm(u)
    par = jnp.abs(b) <= PARALLEL * un[..., None]
    bs = jnp.where(par, 1.0, b)
    t_minus = (-h - a) / bs                                 # root of the -h_k face
    t_plus = (h - a) / bs                                   # root of the +h_k face
    near_plus = b < 0                                       # moving towards -k: the +h_k face is entered
    t_near = jnp.where(near_plus, t_plus, t_minus)
    t_far = jnp.where(near_plus, t_minus, t_plus)
    between = jnp.abs(a) <= h
    inf = jnp.asarray(jnp.inf, dt)
    t_near = jnp.where(par, jnp.where(between, -inf, inf), t_near)
    t_far = jnp.where(par, jnp.where(between, inf, -inf), t_far)
    k_in = jnp.argmax(t_near, axis=-1)
    k_out = jnp.argmin(t_far, axis=-1)
    lam_in = jnp.take_along_axis(t_near, k_in[..., None], axis=-1)[..., 0]
    lam_out = jnp.take_along_axis(t_far, k_out[..., None], axis=-1)[..., 0]
    side_in = jnp.take_along_axis(near_plus, k_in[..., None], axis=-1)[..., 0]
    side_out = ~jnp.take_along_axis(near_plus, k_out[..., None], axis=-1)[..., 0]
    clip_in = clip_out = jnp.zeros(lam_in.shape, bool)
    if lam_lo is not None:
        lo = jnp.broadcast_to(jnp.asarray(lam_lo, dt), lam_in.shape)
        clip_in = lo > lam_in
        lam_in = jnp.where(clip_in, lo, lam_in)
    if lam_hi is not None:
        hi = jnp.broadcast_to(jnp.asarray(lam_hi, dt), lam_out.shape)
        clip_out = hi < lam_out
        lam_out = jnp.where(clip_out, hi, lam_out)
    hit = (lam_out > lam_in) & jnp.isfinite(lam_in) & jnp.isfinite(lam_out) & (un > 0)    # u = 0 crosses nothing
    lam_in = jnp.where(hit, lam_in, 0.0)
    lam_out = jnp.where(hit, lam_out, 0.0)
    length = (lam_out - lam_in) * un

    def point(lam, k, plus, clipped):
        p = a + lam[..., None] * b
        on_face = (jnp.arange(3) == k[..., None]) & ~clipped[..., None]
        p = jnp.where(on_face, jnp.where(plus, 1.0, -1.0)[..., None] * h, p)   # exactly on its face
        return jnp.where(hit[..., None], p, 0.0)

    local_in = point(lam_in, k_in, side_in, clip_in)
    local_out = point(lam_out, k_out, side_out, clip_out)
    face_in = jnp.where(hit & ~clip_in, 2 * k_in + side_in.astype(k_in.dtype), -1)
    face_out = jnp.where(hit & ~clip_out, 2 * k_out + side_out.astype(k_out.dtype), -1)
    return BoxChords(lam_in, lam_out, length, hit, local_in, local_out, face_in, face_out)


def aabb(centre, axes, half, margin=0.0):
    """(lo, hi) [..., 3] of the axis-aligned bounding boxes of oriented boxes, widened by ``margin`` on every side."""
    ext = jnp.sum(jnp.abs(axes) * half[..., :, None], axis=-2) + margin
    return centre - ext, centre + ext


class Candidates(NamedTuple):
    box: object         # [n, k] box index, ascending entry parameter (padding: box 0 where not valid)
    valid: object       # [n, k] a real candidate
    count: object       # [n] number of boxes the line crosses (may exceed k)
    overflow: object    # [n] bool: count > k, the line has candidates past the capacity


def candidates(o, u, lo, hi, capacity):
    """Per line ``o + lam u`` (lam over the whole real line), the boxes ``[lo, hi]`` [B, 3] it crosses, at most
    ``capacity`` (static), nearest entry first: a :class:`Candidates`. Dense [n, B] on the device: batch n for many
    boxes. The capacity is a resource limit, not a physics cut: check ``overflow``."""
    dt = _dtype(o, u, lo, hi)
    o, u, lo, hi = (jnp.asarray(x, dt) for x in (o, u, lo, hi))
    un = _norm(u)
    par = jnp.abs(u) <= PARALLEL * un[:, None]
    inv = 1.0 / jnp.where(par, 1.0, u)
    ta = (lo[None] - o[:, None]) * inv[:, None]
    tb = (hi[None] - o[:, None]) * inv[:, None]
    inside = (o[:, None] >= lo[None]) & (o[:, None] <= hi[None])
    inf = jnp.asarray(jnp.inf, dt)
    pn = jnp.where(par[:, None], jnp.where(inside, -inf, inf), jnp.minimum(ta, tb))
    pf = jnp.where(par[:, None], jnp.where(inside, inf, -inf), jnp.maximum(ta, tb))
    t_in, t_out = pn.max(-1), pf.min(-1)
    hit = (t_out >= t_in) & jnp.isfinite(t_in) & jnp.isfinite(t_out)
    k = min(int(capacity), lo.shape[0])
    _, box = jax.lax.top_k(-jnp.where(hit, t_in, inf), k)
    valid = jnp.take_along_axis(hit, box, axis=1)
    count = hit.sum(1)
    return Candidates(jnp.where(valid, box, 0), valid, count, count > k)
