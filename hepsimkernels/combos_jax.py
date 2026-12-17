"""The layered combination search of combos.py on the JAX device, inside jit and with static shapes.

Same decisions as combos.combination_ok on the same inputs: every slope is (x_b - x_a) / (y_b - y_a), compared with
lo and hi, and the spread is max - min of the slopes, in the hits' dtype; each of these is one correctly rounded
operation, so a float64 search gives the NumPy decision (a float32 one too, where the device divides as IEEE does).
The search runs in two passes, as the NumPy reference does: every group with the first hit of each layer, then
only the groups that failed and hold more hits, compacted and searched a chunk at a time (device.compact), with at
most combos.hits_per_layer(m) hits per layer and combos.CHUNK combinations per chunk.

Rows come in priority order (the first max_hits rows of each (group, layer) are its hits). Group ids are dense,
0 <= gid < ng (static), layers 0 <= layer < nmax (not checked inside jit), and rows with valid False are ignored.
Importing the module turns on jax_enable_x64, as the other device modules do (float64 hits stay float64).
"""
from itertools import combinations

import jax
import jax.numpy as jnp
import numpy as np

from . import combos
from .device import compact, keysort

jax.config.update("jax_enable_x64", True)


def cells(gid, layer, valid, ng, nmax):
    """Rows by (group, layer) cell: (order [r] rows sorted by cell, stable; start [ng * nmax] first position of each
    cell in order; count [ng * nmax] rows per cell). Invalid rows sort last and belong to no cell."""
    r = gid.shape[0]
    nc = ng * nmax
    key = jnp.where(valid, gid.astype(jnp.int64) * nmax + layer, nc)
    order = keysort.stable_order(key, nc)
    count = jnp.zeros(nc + 1, jnp.int32).at[key].add(1)[:nc]
    start = jnp.concatenate([jnp.zeros(1, jnp.int32), jnp.cumsum(count)[:-1].astype(jnp.int32)])
    del r
    return order, start, count


def gather(order, start, count, x, y, groups, nmax, hits):
    """X, Y [c, nmax, hits] (NaN: no hit) and has [c, nmax] of the groups [c] (a group id of -1 or beyond the cells:
    empty), from cells(...) and the rows' x, y."""
    nc = start.shape[0]
    g = groups.astype(jnp.int64)
    cell = g[:, None] * nmax + jnp.arange(nmax)[None, :]                       # [c, nmax]
    ok_g = (g >= 0)[:, None] & (cell < nc)
    cell = jnp.where(ok_g, cell, 0)
    n_ = jnp.where(ok_g, count[cell], 0)
    j = jnp.arange(hits)
    pos = start[cell][..., None] + j                                          # [c, nmax, hits]
    live = j < jnp.minimum(n_, hits)[..., None]
    row = order[jnp.where(live, pos, 0)]
    X = jnp.where(live, x[row], jnp.nan)
    Y = jnp.where(live, y[row], jnp.nan)
    return X, Y, n_ > 0


def search(X, Y, has, lo, hi, msd, mm, nmax):
    """[c] bool: some mm-layer subset (all in has) with one hit per layer passes; X, Y [c, nmax, C], lo, hi, msd [c];
    mm static (>= 2). Every C hits of a layer are tried."""
    c, _, C = X.shape
    ok = jnp.zeros(c, bool)
    for subset in combinations(range(nmax), mm):
        hs = jnp.all(has[:, list(subset)], axis=1)
        good = smin = smax = None
        for d in range(mm - 1):
            la, lb = subset[d], subset[d + 1]
            s = (X[:, lb, None, :] - X[:, la, :, None]) / (Y[:, lb, None, :] - Y[:, la, :, None])   # [c, Ca, Cb]
            w = (s >= lo[:, None, None]) & (s <= hi[:, None, None])           # NaN (no hit) fails
            shape = (c,) + (1,) * d + (C, C)
            s, w = s.reshape(shape), w.reshape(shape)
            if good is None:
                good, smin, smax = w, s, s
            else:
                good = good[..., None] & w
                smin = jnp.minimum(smin[..., None], s)
                smax = jnp.maximum(smax[..., None], s)
        good = good & ((smax - smin) <= msd.reshape((-1,) + (1,) * (good.ndim - 1)))
        ok = ok | (hs & good.reshape(c, -1).any(1))
    return ok


def combination_ok(gid, layer, x, y, valid, lo, hi, msd, m, ng, nmax, max_hits=combos.MAX_HITS,
                   chunk=combos.CHUNK):
    """combos.combination_ok on the device: [ng] bool per group. gid, layer, x, y, valid [r]; lo, hi, msd, m [ng];
    ng, nmax, max_hits, chunk static. Call inside jit (or not)."""
    if int(max_hits) < 1:
        raise ValueError(f"max_hits {max_hits}: need >= 1")
    order, start, count = cells(gid, layer, valid, ng, nmax)
    groups = jnp.arange(ng)
    X1, Y1, has = gather(order, start, count, x, y, groups, nmax, 1)
    ncl = has.sum(1)
    m = jnp.broadcast_to(jnp.asarray(m, jnp.int64), (ng,))
    lo, hi, msd = (jnp.broadcast_to(jnp.asarray(v, x.dtype), (ng,)) for v in (lo, hi, msd))
    ok = (ncl >= 1) & (m <= 1)
    todo = (m >= 2) & (ncl >= m)
    more = jnp.any(count.reshape(ng, nmax) >= 2, axis=1)
    for mm in range(2, nmax + 1):                     # pass 1: the first hit of each layer, every group
        ok = ok | (todo & (m == mm) & search(X1, Y1, has, lo, hi, msd, mm, nmax))
    for mm in range(2, nmax + 1):                     # pass 2: every hit, where pass 1 failed
        C = combos.hits_per_layer(mm, max_hits, chunk)
        if C < 2:
            continue
        step = max(1, min(chunk // C ** mm, ng))         # never more slots per chunk than groups
        need = todo & (m == mm) & ~ok & more

        def body(acc, idx, live, C=C, mm=mm):
            X, Y, hs = gather(order, start, count, x, y, jnp.where(live, idx, -1), nmax, C)
            got = search(X, Y, hs, lo[idx], hi[idx], msd[idx], mm, nmax) & live
            return acc.at[jnp.where(got, idx, ng)].set(True, mode="drop")
        ok = compact.foreach_chunk(need, int(step), body, ok)
    return ok


def combination_ok_np(gid, layer, x, y, lo, hi, msd, m, ng, nmax, max_hits=combos.MAX_HITS, chunk=combos.CHUNK):
    """Host convenience: combination_ok on NumPy inputs (jitted per static shape), returning NumPy."""
    r = len(gid)
    if int(max_hits) < 1:
        raise ValueError(f"max_hits {max_hits}: need >= 1")
    if not r:                                         # no hits: as combos.combination_ok
        return np.zeros(int(ng), bool)
    lay_ = np.asarray(layer)
    if lay_.min() < 0 or lay_.max() >= nmax or np.min(gid) < 0 or np.max(gid) >= ng:
        raise ValueError("need 0 <= layer < nmax and 0 <= gid < ng")
    f = _jitted(int(ng), int(nmax), int(max_hits), int(chunk))
    dt = np.asarray(x).dtype if np.asarray(x).dtype in (np.float32, np.float64) else np.float64
    out = f(jnp.asarray(np.asarray(gid, np.int64)), jnp.asarray(np.asarray(layer, np.int64)),
            jnp.asarray(np.asarray(x, dt)), jnp.asarray(np.asarray(y, dt)), jnp.ones(r, bool),
            jnp.asarray(np.broadcast_to(np.asarray(lo, dt), (ng,))), jnp.asarray(np.broadcast_to(np.asarray(hi, dt), (ng,))),
            jnp.asarray(np.broadcast_to(np.asarray(msd, dt), (ng,))),
            jnp.asarray(np.broadcast_to(np.asarray(m, np.int64), (ng,))))
    return np.asarray(out)


_JIT = {}


def _jitted(ng, nmax, max_hits, chunk):
    k = (ng, nmax, max_hits, chunk)
    if k not in _JIT:
        _JIT[k] = jax.jit(lambda g, l, x, y, v, lo, hi, msd, m: combination_ok(
            g, l, x, y, v, lo, hi, msd, m, ng, nmax, max_hits, chunk))
    return _JIT[k]
