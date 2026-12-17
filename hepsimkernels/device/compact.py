"""Work on a data-dependent subset of rows inside jit: the selected rows, compacted in index order, a fixed-size chunk
at a time (lax.while_loop), so the cost follows the number selected and no shape depends on it."""
import jax
import jax.numpy as jnp

from . import keysort


def selected_first(mask):
    """(order [n] the rows with mask set first, each part in index order; count of selected rows)."""
    order = keysort.stable_order((~mask).astype(jnp.int32), 1)
    return order, jnp.sum(mask, dtype=jnp.int32)


def foreach_chunk(mask, chunk, body, carry):
    """carry = body(carry, idx [chunk], live [chunk]) for the rows where mask [n] is set, in index order, `chunk`
    (static) rows per call; live marks the slots that hold a selected row (the others hold row 0). Returns the
    final carry. No call when nothing is selected."""
    chunk = int(chunk)
    if chunk < 1:
        raise ValueError(f"foreach_chunk: chunk must be >= 1, not {chunk}")
    order, cnt = selected_first(mask)
    order = jnp.concatenate([order, jnp.zeros(chunk, order.dtype)])        # a slice never runs past the end
    lane = jnp.arange(chunk, dtype=jnp.int32)

    def cond(st):
        return st[0] < cnt

    def step(st):
        i, c = st
        idx = jax.lax.dynamic_slice(order, (i,), (chunk,))
        live = (i + lane) < cnt
        return i + chunk, body(c, jnp.where(live, idx, 0), live)

    return jax.lax.while_loop(cond, step, (jnp.int32(0), carry))[1]
