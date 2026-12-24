"""Order-independent and fixed-order sums on the device.

A floating-point reduction on a GPU may sum in an order that depends on the batch shape or on atomics, so the last
bits of a sum can change with padding or between runs. quantize() maps values to int64 fixed point; integer sums
(onehot_sum, seg_reduce) are then exact in any order, and the result is the same for any padding. ordered_dot()
contracts a short last axis in a fixed order (no batch-dependent contraction). add_at_ordered() / multiply_at_ordered()
are np.add.at / np.multiply.at with NumPy's own order (row order per element), so a device port of host bookkeeping
gives the host's sums bit for bit.
"""
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)   # int64 fixed point (the precision contract: x64 on in both modes)


def quantize(x, scale):
    """x as int64 fixed point: round(x * scale). Choose scale so that the largest sum fits 2**63."""
    return jnp.round(x * scale).astype(jnp.int64)


def onehot_sum(q, oh, axis):
    """Integer sum over `axis` of q into the one-hot slots oh (q[..., None] where oh, else 0): exact."""
    return jnp.sum(jnp.where(oh, q[..., None], 0), axis)


def seg_reduce(q, cstart, cend):
    """Sums of contiguous runs [cstart, cend) of rows of the integer array q [T, ...]: cumulative-sum difference,
    exact (wrap-around of the running sum cancels in the difference)."""
    cs = jnp.concatenate([jnp.zeros((1,) + q.shape[1:], q.dtype), jnp.cumsum(q, 0)], 0)
    return cs[cend] - cs[cstart]


def ordered_dot(x, w):
    """x [..., M] . w [M] summed in a fixed order, left to right. The order is fixed, so a device repeats its result
    bit for bit; XLA may still fuse a multiply and an add (FMA, on GPU in particular), so the result need not equal
    NumPy's bit for bit."""
    out = x[..., 0] * w[0]
    for i in range(1, x.shape[-1]):
        out = out + x[..., i] * w[i]
    return out


def ranks(idx, valid, bound):
    """rank [r] of each row among the valid rows with the same idx, in row order (0 for the first); idx [r] integers
    in 0..bound - 1 (bound static). Invalid rows get ranks too, among themselves; mask them."""
    from . import keysort
    key = jnp.where(valid, idx, bound).astype(jnp.int64)
    o = keysort.stable_order(key, int(bound))
    ks = key[o]
    start = jnp.concatenate([jnp.ones(1, bool), ks[1:] != ks[:-1]])
    pos = jnp.arange(key.shape[0])
    first = jax.lax.cummax(jnp.where(start, pos, 0))
    return jnp.zeros_like(pos).at[o].set(pos - first)


def _at_ordered(acc, idx, vals, valid, op):
    """The rows of each element folded in row order, without scatters: the valid rows sorted stably by element (row
    order within an element), each element's run located by a binary search, then pass j adds (multiplies) the j-th
    row of every element's run, the identity (-0.0 for add, 1.0 for multiply: exact for every value, -0.0 and NaN
    included) where an element has fewer rows. Passes = the most rows on one element; each pass gathers one row per
    element (O(k)), where a scatter per pass costs O(rows) and compiles, on CPU, to a dense select-reduce."""
    from . import keysort
    r = idx.shape[0]
    if r == 0:
        return acc
    if valid is None:
        valid = jnp.ones(r, bool)
    k = acc.shape[0]
    key = jnp.where(valid, idx, k).astype(jnp.int64)
    o = keysort.stable_order(key, k)
    ks = key[o]
    e = jnp.arange(k, dtype=jnp.int64)
    first = jnp.searchsorted(ks, e, side="left")
    count = jnp.searchsorted(ks, e, side="right") - first
    top = jnp.max(count, initial=0)
    vs = jnp.asarray(vals)[o].astype(acc.dtype)
    ident = jnp.asarray(-0.0 if op == "add" else 1.0, acc.dtype)
    use_shape = (k,) + (1,) * (acc.ndim - 1)

    def body(j, a):
        use = j < count
        v = jnp.where(use.reshape(use_shape), vs[jnp.where(use, first + j, 0)], ident)
        return a + v if op == "add" else a * v
    return jax.lax.fori_loop(0, top, body, acc)


def add_at_ordered(acc, idx, vals, valid=None):
    """np.add.at(acc, idx, vals) bit for bit: acc [k, ...] float, idx [r] in 0..k - 1, vals [r, ...] (cast to acc's
    dtype); the rows that land on one element are added in row order, one row per element per pass (passes = the
    most rows on one element), so no two additions race and the sum is NumPy's sequential one. valid [r]: rows to
    use (default all)."""
    return _at_ordered(acc, idx, vals, valid, "add")


def multiply_at_ordered(acc, idx, vals, valid=None):
    """np.multiply.at(acc, idx, vals) bit for bit, as add_at_ordered."""
    return _at_ordered(acc, idx, vals, valid, "multiply")
