"""Masked lanes in fixed slots: apply a lane-wise function only to the lanes a mask selects.

A fixed-capacity buffer (n lanes: particles, tracks) often needs an expensive per-lane step, such as a rejection
sampler, on a few of its lanes only, for example the photons that convert this step. Evaluating it on all n lanes
and selecting afterwards costs n evaluations. A batched rejection loop also runs until its slowest lane has
accepted, so lanes whose results are thrown away still set the pace. ``apply_masked`` gathers the selected lanes
into ``slots`` fixed slots, evaluates the function there, and scatters the results back. When more lanes are
selected than there are slots, it loops over further chunks, so no lane is ever dropped. The cost follows the
number of selected lanes, rounded up to whole chunks.

The function must be lane-wise: row i of its result depends only on row i of its arguments (a jax.vmap of a
per-lane function, with any randomness from per-lane keys). Each selected lane then gets the same values as a
full-width evaluation would give it, whatever the mask, the slot count or the other lanes. The loop is a
lax.while_loop (dynamic trip count), so it is differentiable in forward mode (jax.jvp) only, like the transport
loops that call it. Shapes are static and nothing goes to the host.
"""
import jax
import jax.numpy as jnp
from jax import lax


def apply_masked(f, mask, args, slots, fill=None):
    """Result of ``f`` on the lanes where ``mask`` is set, and ``fill`` elsewhere.

    f: f(*rows) -> pytree of arrays with leading axis ``slots``; rows are ``args`` taken at the selected lanes (an
    empty slot repeats the last lane, and its row of the result is discarded). mask: bool [n]. args: sequence of
    pytrees of arrays (typed PRNG key arrays included) with leading axis n. slots: lanes per evaluation (a Python
    int, at most n; larger values are clipped to n). fill: pytree like f's result with leading axis n, the values of
    unselected lanes (default zeros). Returns that pytree with leading axis n, in fill's dtypes."""
    n = mask.shape[0]
    slots = max(1, min(int(slots), n))
    args = tuple(args)
    take = lambda idx: jax.tree_util.tree_map(lambda a: a[idx], args)        # noqa: E731
    shape = jax.eval_shape(lambda r: f(*r), take(jnp.zeros((slots,), jnp.int32)))
    if fill is None:
        fill = jax.tree_util.tree_map(lambda s: jnp.zeros((n,) + s.shape[1:], s.dtype), shape)
    # selected lanes in lane order, padded with n (an empty slot) so that every chunk's slice is in range
    order = jnp.concatenate([jnp.nonzero(mask, size=n, fill_value=n)[0].astype(jnp.int32),
                             jnp.full((slots,), n, jnp.int32)])
    count = jnp.sum(mask.astype(jnp.int32))

    def body(c, out):
        idx = lax.dynamic_slice_in_dim(order, c * slots, slots)
        res = f(*take(jnp.minimum(idx, n - 1)))
        return jax.tree_util.tree_map(lambda o, r: o.at[idx].set(r.astype(o.dtype), mode="drop"), out, res)

    return lax.fori_loop(0, (count + slots - 1) // slots, body, fill)
