"""Layered combination search of a straight-line coincidence finder (NumPy reference; JAX twin: combos_jax).

A layered detector reports hits per (group, layer): a group is, for example, one track's hits in one detector
module. A finder accepts the group if some m-layer subset of its layers, with one hit per layer, lies on a straight
line in the sense of a slope window: taken in increasing layer order, every consecutive slope dx / dy is in
[lo, hi] and the slopes spread by at most msd (max - min <= msd). Only the first `max_hits` hits of each
(group, layer) are tried (pass them in priority order, e.g. the highest signal first), and a search over m layers
tries at most int(chunk ** (1 / m)) hits per layer, so one group never needs more than `chunk` combinations.

The result depends only on the comparisons above, made in the hits' own dtype: (x_b - x_a) / (y_b - y_a) per pair,
then [lo, hi] and the spread. A NaN slope (no hit, or two hits at one y) fails. A group with hits in fewer than m
layers fails; with m <= 1 a group passes if it has a hit.
"""
from itertools import combinations

import numpy as np

MAX_HITS = 8          # hits kept per (group, layer), in the order given
CHUNK = 1 << 22       # combinations per chunk of groups; also bounds the hits per layer of an m-layer search


def hits_per_layer(m, max_hits=MAX_HITS, chunk=CHUNK):
    """Hits per layer an m-layer search tries: min(max_hits, int(chunk ** (1 / m)))."""
    return min(int(max_hits), max(1, int(chunk ** (1.0 / max(int(m), 1)))))


def combination_ok(gid, layer, x, y, lo, hi, msd, m, ng, nmax, max_hits=MAX_HITS, chunk=CHUNK, dtype=np.float64):
    """Per group [ng] bool: some m-layer subset with one hit per layer passes the slope window (module docstring).

    gid, layer, x, y [r]: hits, any number per (group, layer); the first max_hits of each (group, layer) in row order
    are used. lo, hi, msd, m: per group [ng] or scalars. nmax: layers 0..nmax - 1. dtype: the arithmetic dtype of the
    slopes (float64 or float32)."""
    if int(max_hits) < 1:
        raise ValueError(f"max_hits {max_hits}: need >= 1")
    gid = np.asarray(gid, np.int64)
    layer = np.asarray(layer, np.int64)
    ok = np.zeros(ng, bool)
    if not len(gid):
        return ok
    if layer.min() < 0 or layer.max() >= nmax or gid.min() < 0 or gid.max() >= ng:
        raise ValueError("need 0 <= layer < nmax and 0 <= gid < ng")
    key = gid * nmax + layer
    order = np.argsort(key, kind="stable")
    k_o = key[order]
    start = np.r_[True, k_o[1:] != k_o[:-1]]
    first = np.maximum.accumulate(np.where(start, np.arange(len(k_o)), 0))
    slot = np.arange(len(k_o)) - first
    keep = slot < max_hits
    order, slot = order[keep], slot[keep]
    has = np.zeros((ng, nmax), bool)
    has[gid[order], layer[order]] = True
    ncl = has.sum(1)
    m = np.broadcast_to(np.asarray(m, np.int64), (ng,))
    ok[(ncl >= 1) & (m <= 1)] = True
    todo = np.flatnonzero((m >= 2) & (ncl >= m))
    if not len(todo):
        return ok
    pos = np.full(ng, -1)
    pos[todo] = np.arange(len(todo))
    r = pos[gid[order]] >= 0
    order, slot = order[r], slot[r]
    C = int(slot.max()) + 1
    t = pos[gid[order]]
    X = np.full((len(todo), nmax, C), np.nan, dtype)
    Y = np.full((len(todo), nmax, C), np.nan, dtype)
    X[t, layer[order], slot] = np.asarray(x, dtype)[order]
    Y[t, layer[order], slot] = np.asarray(y, dtype)[order]
    lo, hi, msd = (np.broadcast_to(np.asarray(v, dtype), (ng,))[todo] for v in (lo, hi, msd))
    has, m_t, ok_t = has[todo], m[todo], np.zeros(len(todo), bool)
    more = np.isfinite(X[:, :, 1:]).any((1, 2))
    for cu in sorted({1, C}):              # the first hits first (cheap), every hit only where they fail
        for mm in np.unique(m_t):
            gm = np.flatnonzero((m_t == mm) & ~ok_t & (more if cu > 1 else True))
            _search(ok_t, gm, has, X[:, :, :cu], Y[:, :, :cu], lo, hi, msd, int(mm), nmax, chunk)
    ok[todo] = ok_t
    return ok


def _search(ok, gm, has, X, Y, lo, hi, msd, mm, nmax, chunk):
    """combination_ok's search for groups gm (all with combination size mm): sets ok[g] where some mm-layer subset
    and one hit per layer pass (has [n, nmax], X, Y [n, nmax, C] (NaN = no hit), lo, hi, msd [n])."""
    C = min(X.shape[2], max(1, int(chunk ** (1.0 / mm))))
    X, Y = X[:, :, :C], Y[:, :, :C]
    step = max(1, chunk // C ** mm)
    for subset in combinations(range(nmax), mm):
        sub = gm[has[gm][:, list(subset)].all(1) & ~ok[gm]]
        for c0 in range(0, len(sub), step):
            g = sub[c0:c0 + step]
            lo_, hi_ = lo[g], hi[g]
            good = smin = smax = None
            for d in range(mm - 1):
                la, lb = subset[d], subset[d + 1]
                with np.errstate(invalid="ignore", divide="ignore"):
                    s = (X[g, lb][:, None, :] - X[g, la][:, :, None]) / (Y[g, lb][:, None, :] - Y[g, la][:, :, None])
                w = (s >= lo_[:, None, None]) & (s <= hi_[:, None, None])            # NaN (no hit) fails
                shape = (len(g),) + (1,) * d + (C, C)
                s, w = s.reshape(shape), w.reshape(shape)
                if good is None:
                    good, smin, smax = w, s, s
                else:
                    good = good[..., None] & w
                    smin = np.minimum(smin[..., None], s)
                    smax = np.maximum(smax[..., None], s)
            good = good & ((smax - smin) <= msd[g].reshape((-1,) + (1,) * (good.ndim - 1)))
            ok[g] |= good.reshape(len(g), -1).any(1)


def any_combination(xs, ys, k, lo, hi, msd, limit=20000):
    """The same search for one group, one combination at a time (a scalar reference for tests): some subset of >= k
    layers and one hit per layer passes. xs, ys: per layer (in layer order) the hits. None if more than `limit`
    combinations would be needed."""
    import itertools
    n = len(xs)
    tried = 0
    for size in range(n, max(int(k), 1) - 1, -1):
        for sub in itertools.combinations(range(n), size):
            for pick in itertools.product(*(range(len(xs[i])) for i in sub)):
                tried += 1
                if tried > limit:
                    return None
                px = [xs[i][j] for i, j in zip(sub, pick)]
                py = [ys[i][j] for i, j in zip(sub, pick)]
                sl = [(px[a + 1] - px[a]) / (py[a + 1] - py[a]) for a in range(size - 1)]
                if all(lo <= v <= hi for v in sl) and (not sl or max(sl) - min(sl) <= msd):
                    return True
    return False
