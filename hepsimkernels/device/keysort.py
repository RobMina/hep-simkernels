"""Stable ordering of bounded non-negative integer keys on the device: the permutation jnp.argsort(key, stable=True)
gives, by a cheaper sort.

A stable argsort of int64 keys (a two-operand sort of key and index) is slow on GPUs. When the keys have a known
static bound, the same permutation comes from either
  - the keys as int32 (bound below 2^31): the same stable two-operand sort on half-width keys, or
  - one int64 per element, key << index_bits | index: every packed value is unique, so a plain one-operand sort of
    them puts equal keys in index order (the stable order), and the low bits are the permutation.
Otherwise the int64 stable argsort itself is used. Every path returns the same permutation.
"""
import jax
import jax.numpy as jnp


def _index_dtype():
    return jax.dtypes.canonicalize_dtype(jnp.int64)        # jnp.argsort's index dtype (int32 without x64)


def stable_order(key, bound):
    """jnp.argsort(key, stable=True) for a 1-D integer array with 0 <= key <= bound (bound a static int; keys outside
    it give an undefined order: map sentinels to bound first). Same permutation and index dtype as jnp.argsort."""
    if key.ndim != 1:
        raise ValueError(f"stable_order: 1-D keys only, not shape {key.shape}")
    bound = int(bound)
    if bound < 0:
        raise ValueError(f"stable_order: bound must be >= 0, not {bound}")
    n = key.shape[0]
    out = _index_dtype()
    if bound < 2 ** 31:
        return jnp.argsort(key.astype(jnp.int32), stable=True).astype(out)
    ib = max(1, (n - 1).bit_length())
    if bound.bit_length() + ib <= 63 and jax.config.jax_enable_x64:
        packed = (key.astype(jnp.int64) << ib) | jnp.arange(n, dtype=jnp.int64)
        return (jnp.sort(packed) & ((1 << ib) - 1)).astype(out)
    return jnp.argsort(key, stable=True).astype(out)
