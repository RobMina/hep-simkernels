"""Segmented scans on the device: a running combination that restarts at flagged elements, in log depth
(jax.lax.associative_scan), for any associative fn on a pytree of values."""
import jax
import jax.numpy as jnp


def segmented(vals, flags, fn, reverse=False):
    """Segmented inclusive scan of the pytree vals along the last axis of flags: an element whose flag is set starts a
    new segment (ends one, when reverse). fn(a, b) combines two pytrees of vals elementwise and must be associative;
    flags is bool with the shape of every leaf (or broadcastable to it). Exact for any fn that is (max, min, a first-
    or last-element choice, integer sums); a float sum is combined in tree order, not left to right."""
    def comb(a, b):
        av, af = a
        bv, bf = b
        return jax.tree.map(lambda x, y: jnp.where(bf, y, x), fn(av, bv), bv), af | bf

    out, _ = jax.lax.associative_scan(comb, (vals, flags), axis=flags.ndim - 1, reverse=reverse)
    return out
