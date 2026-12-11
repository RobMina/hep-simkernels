"""Resident lane pool: run a jitted chunk function over many independent lanes (particles, tracks) on the device.

A pool of lanes runs at a time; after each chunk the finished lanes are replaced by the next inputs, and once the
inputs are exhausted the live lanes are compacted into power-of-two buckets. Only the live count crosses to the
host. An optional warm-up compiles every bucket size (the ladder) on killed lanes first, so a run never compiles on
new data. Plus two small selection helpers (rank_fit, gather) for fixed-size slot assignment inside kernels.

The state is a pytree (e.g. a NamedTuple) of arrays with the lane axis first; the caller gives live_of(state) -> bool
[n] and kill(state, mask) -> state with the masked lanes made inactive. This module never changes the JAX x64 setting:
the caller's precision scope applies (a chain may run a float32 scope with x64 off), and the warm-up cache is keyed on
it, so a ladder warmed under one x64 state is warmed again under the other.
"""
import time
from functools import partial

import jax
import jax.numpy as jnp

from .shapes import bucket


def _tree(f, *trees):
    return jax.tree_util.tree_map(f, *trees)


@partial(jax.jit, donate_argnums=0)
def _scatter(result, rows, cur):
    return _tree(lambda r, c: r.at[rows].set(c, mode="drop"), result, cur)


@jax.jit
def _refill(cur, rows, full, live, nl, k, nxt):
    """Live lanes first, then the next k inputs (from full) into the following slots; returns the mask of slots
    left empty (inputs exhausted)."""
    order = jnp.argsort(~live, stable=True)
    cur, rows = _tree(lambda a: a[order], cur), rows[order]
    pos = jnp.arange(rows.shape[0])
    fill = (pos >= nl) & (pos < nl + k)
    src = jnp.clip(nxt + pos - nl, 0, full[0].shape[0] - 1)
    cur = _tree(lambda c, f: jnp.where(fill.reshape((-1,) + (1,) * (c.ndim - 1)), f[src], c), cur, full)
    return cur, jnp.where(fill, src, rows), pos >= nl + k


@partial(jax.jit, static_argnums=(4, 5, 6))
def _compact(cur, rows, live, nl, n, m, kill):
    """The first m slots after a stable sort that puts live lanes first; slots past the live count are killed and
    their rows set out of range (n, dropped on scatter)."""
    order = jnp.argsort(~live, stable=True)[:m]
    cur = _tree(lambda a: a[order], cur)
    pad = jnp.arange(m) >= nl
    return kill(cur, pad), jnp.where(pad, n, rows[order])


_WARMED = set()


def ladder(size, min_bucket):
    """Every lane-bucket size run_resident can run: the starting size, then each power of two from min_bucket
    below it (compaction picks the smallest power of two >= the live count, floored at min_bucket)."""
    out, m = [size], min_bucket
    while m < size:
        out.append(m)
        m *= 2
    return sorted(set(out), reverse=True)


def _chunk_for(run_chunk, tail):
    """The chunk function of a bucket size: tail = (lanes, chunk function) for buckets of at most `lanes` lanes."""
    if tail is None:
        return lambda m: run_chunk
    lanes, tail_chunk = tail
    return lambda m: tail_chunk if m <= lanes else run_chunk


def _warm(run_chunk, state, live_of, kill, key, size, min_bucket, result, tail=None):
    """Compile every bucket size of the ladder once, on killed lanes (no result changes: their rows are out of
    range), so that new inputs whose tails reach other sizes never compile during a run."""
    n = state[0].shape[0]
    chunk_of = _chunk_for(run_chunk, tail)
    sig = (run_chunk, tail, live_of, kill, n, size, min_bucket, str(jax.dtypes.canonicalize_dtype(jnp.int64)),
           tuple((a.shape[1:], str(a.dtype)) for a in jax.tree_util.tree_leaves(state)))
    if sig in _WARMED:
        return result
    sizes = ladder(size, min_bucket)
    dead = kill(_tree(lambda a: a[:size], state), jnp.ones(size, bool))
    for i, s in enumerate(sizes):
        cur = _tree(lambda a: a[:s], dead)
        rows = jnp.where(jnp.ones(s, bool), n, jnp.arange(s))
        cur = chunk_of(s)(jax.random.fold_in(key, i), cur)
        result = _scatter(result, rows, cur)
        live = live_of(cur)
        int(jnp.sum(live))
        for m in sizes[i + 1:]:
            _compact(cur, rows, live, 0, n, m, kill)
    _WARMED.add(sig)
    return result


def run_resident(run_chunk, state, live_of, kill, key, max_chunks=100000, min_bucket=1024, pool=None,
                 strict=True, warm_ladder=False, tail=None, progress=False):
    """Run a jitted chunk function (key, state) -> state over every lane of `state`, all on the device.

    A pool of `pool` lanes (default: all) runs at a time; after each chunk finished lanes are replaced by the next
    inputs, and once the inputs are exhausted the live lanes are compacted into power-of-two buckets. Only the live
    count crosses to the host. Returns the full-size final state and the number of lane-chunks run. After max_chunks
    with live lanes: raise when strict, else return them still live (the caller labels them). Chunk `it` gets the key
    fold_in(key, it).

    warm_ladder: compile every bucket size of the ladder before the first chunk (once per chunk function, input
    size and pool), so the run never compiles on new data; kill and live_of must then be stable functions (they
    key the compile cache). The results are the same either way.

    tail: (lanes, chunk function) run instead of run_chunk on buckets of at most `lanes` lanes (same signature; e.g.
    the same physics with a layout for few lanes).

    progress: print one line per chunk (lanes, live, inputs consumed, elapsed)."""
    n = state[0].shape[0]
    size = n if pool is None or pool >= n else int(pool)
    result = _tree(jnp.copy, state)
    if warm_ladder:
        result = _warm(run_chunk, state, live_of, kill, jax.random.fold_in(key, -1 & 0x7FFFFFFF), size, min_bucket,
                       result, tail)
    chunk_of = _chunk_for(run_chunk, tail)
    rows = jnp.arange(size)
    cur = _tree(lambda a: a[:size], state)
    nxt, lane_chunks = size, 0
    t0 = time.perf_counter()
    for it in range(max_chunks):
        cur = chunk_of(rows.shape[0])(jax.random.fold_in(key, it), cur)
        lane_chunks += rows.shape[0]
        result = _scatter(result, rows, cur)
        live = live_of(cur)
        nl = int(jnp.sum(live))
        if progress:
            print(f"chunk {it} lanes {rows.shape[0]} live {nl} next {nxt}/{n} t {time.perf_counter() - t0:.2f}s",
                  flush=True)
        if nxt < n:
            k = min(rows.shape[0] - nl, n - nxt)
            cur, rows, pad = _refill(cur, rows, state, live, jnp.int64(nl), jnp.int64(k), jnp.int64(nxt))
            nxt += k
            if nxt >= n:
                cur, rows = kill(cur, pad), jnp.where(pad, n, rows)
            continue
        if nl == 0:
            return result, lane_chunks
        m = bucket(nl, min_bucket)
        if m < rows.shape[0]:
            cur, rows = _compact(cur, rows, live, nl, n, m, kill)     # padded rows out of range: dropped on scatter
    if strict:
        raise RuntimeError("chunk limit reached with live lanes")
    return result, lane_chunks


def rank_fit(sel, slots):
    """sel [n] -> bool [n]: the selected lanes among the first `slots` selected ones (in lane order)."""
    return sel & (jnp.cumsum(sel.astype(jnp.int32)) <= slots)


def gather(mask, slots):
    """Indices of the first `slots` true lanes of mask [n]: (idx with n for an empty slot, idx clipped to a valid
    lane, slot filled)."""
    n = mask.shape[0]
    idx = jnp.nonzero(mask, size=slots, fill_value=n)[0]
    return idx, jnp.minimum(idx, n - 1), idx < n
