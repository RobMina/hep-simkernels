"""Crossings of windowed lines with boxes grouped in frames, found on the device in one call (no host round trip):
the device counterpart of convex.framed_box_paths for lines o + t d that count only inside a window [t0, t1).

A frame is a rotation A [3, 3] (rows: its local axes) holding axis-aligned boxes [lo, hi] in its own coordinates;
a line enters a frame as (A o, A d). windowed_crossings finds every (frame, line, box) crossing whose entry lies within
`pad` of the line's window:
  1. reach [F, n]: the line, in the frame (`search` dtype), meets the frame's bounding box grown by `grow` inside its
     padded window; one frame at a time (no [F, n, 3] array);
  2. the (frame, line) pairs that reach, compacted (at most pair_cap), and per pair the `capacity` boxes (grown by
     `grow`) it enters first inside its padded window, `chunk` pairs at a time (no [pairs, boxes] array whole);
  3. each candidate's slab in float64 from the line's frame coordinates (computed in `coords` dtype: what a host
     computing o @ A.T in that dtype holds, to float rounding) and the exact box: t_in clamped at 0, kept where t_out > t_in, as
     crossings.crossings computes it;
  4. the kept rows compacted (at most row_cap) in (frame, line, box) order.
The grown boxes and padded window only nominate candidates (a superset); step 3 decides, and the caller applies the
window to whatever entry it defines (t_in, or a clipped entry point). Capacities are resource limits, never cuts:
`overflow` is set when one was exceeded, and the caller reruns with the sizes next_caps gives.
"""
from functools import partial
from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp

from .device import keysort
from .device.shapes import bucket

jax.config.update("jax_enable_x64", True)

_TINY_SEARCH = 1e-30   # parallel-ray guard of the candidate search (float32 and float64)
_TINY_EXACT = 1e-300   # and of the float64 slab (crossings.slab_crossings)


class Frames(NamedTuple):
    axes: object       # [F, 3, 3] float64: rows are the frame's local axes
    lo: object         # [F, K, 3] float64: box bounds in the frame (padding slots: zeros)
    hi: object         # [F, K, 3]
    ok: object         # [F, K] bool: a real box
    flo: object        # [F, 3] float64: bounding box of the frame's boxes
    fhi: object        # [F, 3]


class Rows(NamedTuple):
    frame: object      # [row_cap] int32: frame slot (frames' `frame_id` maps it back)
    line: object       # [row_cap] int32
    box: object        # [row_cap] int32: box slot within the frame (frames' `box_id` maps it back)
    t_in: object       # [row_cap] float64: entry (clamped at 0)
    t_out: object      # [row_cap] float64
    o: object          # [row_cap, 3] the line's origin in the frame (coords dtype)
    d: object          # [row_cap, 3] its direction in the frame
    valid: object      # [row_cap] bool: a real row (the first `count`)
    count: object      # rows kept
    n_pairs: object    # (frame, line) pairs that reach
    most: object       # most candidate boxes of one pair
    overflow: object   # some capacity was exceeded: rerun with next_caps


def frames(axes, box_frame, lo, hi):
    """Pack boxes by frame: axes [nf, 3, 3] (rows: local axes), box_frame [B] (each box's frame), lo, hi [B, 3] (its
    bounds in that frame's coordinates; a caller that rounds its boxes to a dtype passes the rounded values). Only
    frames that hold a box get a slot, in frame order; within a slot the boxes keep their order.
    Returns (Frames, frame_id [F] (the frame of each slot), box_id [F, K] (the box of each slot entry, -1: padding))."""
    axes = np.asarray(axes, np.float64)
    box_frame = np.asarray(box_frame, np.int64)
    lo, hi = np.asarray(lo, np.float64).reshape(-1, 3), np.asarray(hi, np.float64).reshape(-1, 3)
    fid = np.unique(box_frame)
    members = [np.flatnonzero(box_frame == f) for f in fid]
    K = max((len(m) for m in members), default=1)
    F = max(len(fid), 1)
    L, H = np.zeros((F, K, 3)), np.zeros((F, K, 3))
    ok = np.zeros((F, K), bool)
    bid = np.full((F, K), -1, np.int64)
    flo, fhi = np.zeros((F, 3)), np.zeros((F, 3))
    for j, m in enumerate(members):
        L[j, :len(m)], H[j, :len(m)], ok[j, :len(m)], bid[j, :len(m)] = lo[m], hi[m], True, m
        flo[j], fhi[j] = lo[m].min(0), hi[m].max(0)
    A = axes[fid] if len(fid) else np.tile(np.eye(3), (1, 1, 1))
    return Frames(A, L, H, ok, flo, fhi), fid, bid


def next_caps(rows, capacity, pair_cap, row_cap, chunk):
    """Capacities that hold what an overflowing call counted (powers of two; pair_cap a multiple of chunk). A call
    that overflowed its pairs undercounts the rows, so the caller may need one more round."""
    pairs = int(rows.n_pairs)
    pair_cap = max(pair_cap, -(-bucket(pairs) // chunk) * chunk)
    return max(capacity, bucket(int(rows.most))), pair_cap, max(row_cap, bucket(int(rows.count)))


def _rows_times(A, x):
    """Frame rotation of 3-vectors as three multiply-adds per component (a GPU may fuse them; einsum's tiny batched
    matrix-vector products are slow on CPU): A [3, 3] with x [n, 3] gives out[n, i] = sum_j A[i, j] x[n, j]; A [c, 3,
    3] with x [c, 3] gives out[c, i] = sum_j A[c, i, j] x[c, j]."""
    if A.ndim == 2:
        return jnp.stack([x[:, 0] * A[i, 0] + x[:, 1] * A[i, 1] + x[:, 2] * A[i, 2] for i in range(3)], -1)
    return jnp.stack([A[:, i, 0] * x[:, 0] + A[:, i, 1] * x[:, 1] + A[:, i, 2] * x[:, 2] for i in range(3)], -1)


def _slab(o, d, lo, hi, tiny):
    inv = 1.0 / jnp.where(d == 0, tiny, d)
    a = (lo - o) * inv
    b = (hi - o) * inv
    return jnp.minimum(a, b).max(-1), jnp.maximum(a, b).min(-1)


@partial(jax.jit, static_argnames=("coords", "search", "capacity", "pair_cap", "row_cap", "chunk", "grow", "pad"))
def windowed_crossings(fr, o, d, t0, t1, valid, coords="float64", search="float64", capacity=16, pair_cap=8192,
                       row_cap=32768, chunk=4096, grow=0.05, pad=1.0):
    """Rows of the crossings of lines o + t d [n, 3] (windows [t0, t1) [n], float64; t1 may be inf; valid [n]: lines
    that take part) with the boxes of Frames fr whose entry lies within `pad` of the window (module docstring).
    pair_cap must be a multiple of chunk."""
    if pair_cap % chunk:
        raise ValueError(f"windowed_crossings: pair_cap {pair_cap} is not a multiple of chunk {chunk}")
    cd, sd = jnp.dtype(coords), jnp.dtype(search)
    n = o.shape[0]
    F, K = fr.ok.shape
    oc, dc = jnp.asarray(o).astype(cd), jnp.asarray(d).astype(cd)
    t0s = jnp.asarray(t0).astype(sd) - pad
    t1s = jnp.minimum(jnp.asarray(t1, jnp.float64), 1e30).astype(sd) + pad

    def reach_one(args):
        A, lo_, hi_ = args
        ol = _rows_times(A.astype(cd), oc).astype(sd)
        dl = _rows_times(A.astype(cd), dc).astype(sd)
        ti, to = _slab(ol, dl, (lo_ - grow).astype(sd)[None], (hi_ + grow).astype(sd)[None], _TINY_SEARCH)
        return (to > jnp.maximum(ti, 0)) & (to >= t0s) & (ti < t1s) & valid

    reach = jax.lax.map(reach_one, (fr.axes, fr.flo, fr.fhi))          # [F, n]
    flat = reach.reshape(-1)
    n_pairs = flat.sum(dtype=jnp.int32)
    (sel,) = jnp.nonzero(flat, size=pair_cap, fill_value=0)
    live = jnp.arange(pair_cap) < n_pairs
    pf, pl = (sel // n).astype(jnp.int32), (sel % n).astype(jnp.int32)  # (frame, line) order
    k = min(capacity, K)
    lo_s, hi_s = (fr.lo - grow).astype(sd), (fr.hi + grow).astype(sd)    # [F, K, 3] search bounds, once per call

    def candidates(args):
        f, l, lv = args
        A = fr.axes[f].astype(cd)
        ol = _rows_times(A, oc[l])
        dl = _rows_times(A, dc[l])
        ti, to = _slab(ol.astype(sd)[:, None], dl.astype(sd)[:, None], lo_s[f], hi_s[f], _TINY_SEARCH)
        ti = jnp.maximum(ti, 0)
        hit = (to > ti) & (to >= t0s[l][:, None]) & (ti < t1s[l][:, None]) & fr.ok[f] & lv[:, None]
        _, kb = jax.lax.top_k(-jnp.where(hit, ti, jnp.inf), k)
        okk = jnp.take_along_axis(hit, kb, axis=1)
        le, he = fr.lo[f[:, None], kb], fr.hi[f[:, None], kb]           # [c, k, 3]: the k candidates only
        tin, tout = _slab(ol.astype(jnp.float64)[:, None], dl.astype(jnp.float64)[:, None], le, he, _TINY_EXACT)
        tin = jnp.maximum(tin, 0.0)
        return kb.astype(jnp.int32), tin, tout, okk & (tout > tin), hit.sum(1, dtype=jnp.int32), ol, dl

    shp = (pair_cap // chunk, chunk)
    kb, tin, tout, keep, cnt, ol, dl = (x.reshape((pair_cap,) + x.shape[2:]) for x in jax.lax.map(
        candidates, (pf.reshape(shp), pl.reshape(shp), live.reshape(shp))))
    count = keep.sum(dtype=jnp.int32)
    (rs,) = jnp.nonzero(keep.reshape(-1), size=row_cap, fill_value=0)
    rv = jnp.arange(row_cap) < count
    pi, ki = rs // k, rs % k
    box = kb[pi, ki]
    bound = pair_cap * K
    order = keysort.stable_order(jnp.where(rv, pi.astype(jnp.int64) * K + box, bound), bound)  # (pair, box)
    pi, ki, box = pi[order], ki[order], box[order]
    most = cnt.max(initial=0)
    overflow = (n_pairs > pair_cap) | (most > capacity) | (count > row_cap)
    return Rows(pf[pi], pl[pi], box, tin[pi, ki], tout[pi, ki], ol[pi], dl[pi], rv, count, n_pairs, most, overflow)
