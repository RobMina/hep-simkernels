"""Masked lanes in fixed slots: apply a lane-wise function only to the lanes a mask selects.

A fixed-capacity buffer (n lanes: particles, tracks) often needs an expensive per-lane step, such as a rejection
sampler, on a few of its lanes only, for example the photons that convert this step. Evaluating it on all n lanes
and selecting afterwards costs n evaluations. A batched rejection loop also runs until its slowest lane has
accepted, so lanes whose results are thrown away still set the pace. ``apply_masked`` gathers the selected lanes
into ``slots`` fixed slots, evaluates the function there, and scatters the results back. When more lanes are
selected than there are slots, it loops over further chunks, so no lane is ever dropped. The cost follows the
number of selected lanes, rounded up to whole chunks.

The function must be lane-wise: row i of its result depends only on row i of its arguments (a jax.vmap of a
per-lane function, with any randomness from per-lane keys). Each selected lane then runs the same per-lane program
as in a full-width evaluation, whatever the mask, the slot count or the other lanes, and an unselected lane is never
evaluated (an empty slot repeats a selected lane, and its row is discarded). The results agree bit for bit wherever
XLA compiles that program the same at both widths, as in the CPU tests here. On a GPU, fusion (fused multiply-add),
the algorithm chosen for a dot (TF32 for float32 on A100 unless Precision.HIGHEST) and reduction tilings depend on
the array size, so they can differ in the last bits; elementwise per-lane code avoids that.

With a traced mask (under jit, the normal case) the chunk loop is a lax.while_loop, so only forward-mode derivatives
(jax.jvp) exist, like the transport loops that call it; with a concrete mask lax.fori_loop becomes a scan and reverse
mode also works. Shapes are static and nothing goes to the host. Under jax.vmap of apply_masked itself, a batch
member that selects no lanes still runs the batch's chunks on its lane n-1 (results discarded), so f must terminate
on every lane there.
"""
import jax
import jax.numpy as jnp
from jax import lax


def apply_masked(f, mask, args, slots, fill=None):
    """Result of ``f`` on the lanes where ``mask`` is set, and ``fill`` elsewhere.

    f: f(*rows) -> pytree of arrays with leading axis ``slots``; rows are ``args`` taken at the selected lanes (an
    empty slot repeats a selected lane, and its row of the result is discarded). mask: bool [n]. args: sequence of
    pytrees of arrays (typed PRNG key arrays included) with leading axis n. slots: lanes per evaluation (a Python
    int, at most n; larger values are clipped to n). fill: pytree like f's result with leading axis n, the values of
    unselected lanes (default zeros; required when f returns PRNG keys). Returns that pytree with leading axis n, in
    fill's dtypes (a float64 result goes into a float32 fill rounded)."""
    n = mask.shape[0]
    args = tuple(args)
    for leaf in jax.tree_util.tree_leaves(args):
        if leaf.shape[:1] != (n,):
            raise ValueError(f"apply_masked: an argument has leading shape {leaf.shape[:1]}, the mask ({n},)")
    slots = max(1, min(int(slots), n))
    take = lambda idx: jax.tree_util.tree_map(lambda a: a[idx], args)        # noqa: E731
    shape = jax.eval_shape(lambda r: f(*r), take(jnp.zeros((slots if n else 0,), jnp.int32)))
    if fill is None:
        def zeros(s):
            if jnp.issubdtype(s.dtype, jax.dtypes.prng_key):
                raise ValueError("apply_masked: f returns PRNG keys; pass an explicit fill")
            return jnp.zeros((n,) + s.shape[1:], s.dtype)
        fill = jax.tree_util.tree_map(zeros, shape)
    if n == 0:
        return fill
    # selected lanes in lane order, padded with n (an empty slot) so that every chunk's slice is in range
    order = jnp.concatenate([jnp.nonzero(mask, size=n, fill_value=n)[0].astype(jnp.int32),
                             jnp.full((slots,), n, jnp.int32)])
    count = jnp.sum(mask.astype(jnp.int32))

    def body(c, out):
        idx = lax.dynamic_slice_in_dim(order, c * slots, slots)
        # an empty slot evaluates the first selected lane, never an unselected one (whose inputs may be garbage)
        res = f(*take(jnp.minimum(jnp.where(idx < n, idx, order[0]), n - 1)))
        return jax.tree_util.tree_map(
            lambda o, r: o.at[idx].set(r if r.dtype == o.dtype else r.astype(o.dtype), mode="drop",
                                       indices_are_sorted=True), out, res)

    return lax.fori_loop(0, (count + slots - 1) // slots, body, fill)
