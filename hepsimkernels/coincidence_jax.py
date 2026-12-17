"""k-of-N layer coincidences with a time window, on the JAX device.

A group (one track in one detector module) has N layers; layer j fires with probability p_j, independently. A fired
layer offers candidate hits, each at a sampled time. The coincidence needs at least k fired layers with a candidate
each inside one window [t_a, t_a + W] anchored at a candidate t_a (a finder that searches combinations of one hit per
layer within its maximum time difference). Per time sample:
  1. the layers in the window of every anchor candidate (bitwise OR over the candidates within anchor + window);
  2. the hit patterns (2^N subsets of fired layers) that hold the anchor's layer and at least k layers of that window;
  3. q = sum over patterns of P(pattern) [some anchor passes], in pattern order.
Steps 1 and 2 are integer and comparison logic; step 3 sums in a fixed order per group, so a group's q does not depend
on the batch it is in. pattern_probs gives P(pattern) from p in layer order (a product of p_j or 1 - p_j).
"""
from functools import partial

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

ELEMENTS = 1 << 24     # [groups, samples, candidates, max(candidates, patterns)] elements per call (window_chunk)


def window_chunk(n_samples, n_patterns, k_pad, elements=ELEMENTS):
    """Groups per call: the largest power of two with [groups, samples, k_pad, max(k_pad, patterns)] <= elements."""
    g = max(1, elements // max(1, int(n_samples) * max(int(n_patterns), int(k_pad)) * int(k_pad)))
    return 1 << (g.bit_length() - 1)


def pattern_probs(p, nmax):
    """P(pattern) [..., 2^nmax] of the fired-layer patterns (bit j: layer j fired) from p [..., nmax], multiplied
    left to right over the layers (NumPy's order for np.where(bits, p, 1 - p).prod(-1))."""
    P = 1 << nmax
    B = jnp.arange(P)
    out = None
    for j in range(nmax):
        bit = ((B >> j) & 1).astype(bool)
        f = jnp.where(bit, p[..., j, None], 1.0 - p[..., j, None])
        out = f if out is None else out * f
    return out


def p_at_least(pb, k, nmax):
    """P(at least k fired layers) [...] from pattern probabilities pb [..., 2^nmax] and k [...] (jnp.sum: XLA's
    reduction order, not a fixed one; window_q's pattern sum is the fixed-order one)."""
    B = jnp.arange(1 << nmax)
    pop = jax.lax.population_count(B)
    return jnp.sum(jnp.where(pop >= k[..., None], pb, 0.0), axis=-1)


def window_q(ts, lay, valid, W, k, pb, nmax):
    """q [G, S]: P(a k-layer coincidence inside the window) per group and time sample. ts [G, S, K] candidate times
    (NaN in empty slots), lay [G, K] their layers, valid [G, K], W [G] the window, k [G] (int32), pb [G, 2^nmax]
    pattern probabilities; nmax static."""
    P = 1 << nmax
    B = jnp.arange(P, dtype=jnp.int32)
    lbit = jnp.left_shift(jnp.int32(1), lay.astype(jnp.int32))                     # [G, K]
    a = ts[:, :, :, None]                                                            # anchor
    j = ts[:, :, None, :]
    inw = (j >= a) & (j <= a + W[:, None, None, None]) & valid[:, None, None, :]     # [G, S, K, K] valid members
    mem = jnp.where(inw, lbit[:, None, None, :], 0)
    mem = jax.lax.reduce(mem, jnp.int32(0), jax.lax.bitwise_or, (3,))               # [G, S, K] layers in window
    cnt = jax.lax.population_count(B[None, None, None, :] & mem[..., None])          # [G, S, K, P]
    holds = ((B[None, None, :] >> lay[:, :, None]) & 1).astype(bool)                 # [G, K, P] pattern has anchor
    ok = (valid[:, None, :, None] & holds[:, None] & (cnt >= k[:, None, None, None])).any(2)   # [G, S, P]

    def add(p, acc):
        return acc + pb[:, p, None] * ok[:, :, p]
    return jax.lax.fori_loop(0, P, add, jnp.zeros(ok.shape[:2], pb.dtype))


window_q_jit = partial(jax.jit, static_argnames=("nmax",))(window_q)
