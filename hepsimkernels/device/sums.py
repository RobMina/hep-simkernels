"""Order-independent and fixed-order sums on the device.

A floating-point reduction on a GPU may sum in an order that depends on the batch shape or on atomics, so the last
bits of a sum can change with padding or between runs. quantize() maps values to int64 fixed point; integer sums
(onehot_sum, seg_reduce) are then exact in any order, and the result is the same for any padding. ordered_dot()
contracts a short last axis in a fixed order (no batch-dependent contraction).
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
