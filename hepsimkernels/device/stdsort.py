"""libstdc++'s std::sort on the device: the exact order the C++ standard library (GCC 13 / 14) gives, ties included.

std::sort is not stable for more than 16 elements, so a port that reads elements in the order a C++ reconstruction
sorted them (float sums in that order, the first of equal keys) needs the same permutation, not any sorted one.
std_sort() follows libstdc++ step by step: introsort (median of three moved to the first element, unguarded Hoare
partition, ranges above 16 elements partitioned, depth limit 2 floor(log2 n)); a range that reaches the depth limit is
heap sorted (heap_sort: std::__partial_sort(first, last, last), i.e. __make_heap then __sort_heap through
__adjust_heap and __push_heap); then the final insertion sort, which is stable and so equals a stable sort of the
arrangement the partitions leave. The partition ranges are kept on an explicit stack (libstdc++ recurses on the right
part and loops on the left one; the ranges are disjoint, so the order they are done in does not change the result).

Comparison only: keys of any ordered numeric dtype (integers, float32, float64), operator< on them; NaN keys are
undefined (as in C++). The arrangement and the returned indices are int32, and the reductions that pick slots ask for
int32 indices explicitly (argmax_i32), so the kernels also lower inside an x64 context that closes before the jit
lowers (a verifier error with jnp.argmax).
"""
import jax
import jax.numpy as jnp

SORT_THRESHOLD = 16                    # libstdc++ _S_threshold
I32 = jnp.int32


def argmax_i32(x, axis=None):
    """jnp.argmax with int32 indices (booleans as int32): the first index of the maximum."""
    x = jnp.asarray(x)
    if axis is None:
        x, axis = jnp.ravel(x), 0
    if x.dtype == jnp.bool_:
        x = x.astype(I32)
    return jax.lax.argmax(x, axis % x.ndim, I32)


def heap_sort(a, f, l, key, on):
    """std::__partial_sort(first, last, last) on the slots [f, l) of the arrangement a (int32 indices into key,
    operator< on key[a]): __make_heap, then __sort_heap, through __adjust_heap and __push_heap; a no-op where `on`
    is false. f, l and on may be traced."""
    ln = jnp.where(on, l - f, 0).astype(I32)

    def adjust(a, hole, length, value):
        top = hole

        def c1(c):
            return c[2] < (length - 1) // 2

        def b1(c):
            a, hole, second = c
            second = 2 * (second + 1)
            second = jnp.where(key[a[f + second]] < key[a[f + second - 1]], second - 1, second)
            return a.at[f + hole].set(a[f + second]), second, second

        a, hole, second = jax.lax.while_loop(c1, b1, (a, hole, hole))
        ev = ((length & 1) == 0) & (second == (length - 2) // 2)
        s2 = 2 * (second + 1)
        a = jnp.where(ev, a.at[f + hole].set(a[jnp.maximum(f + s2 - 1, 0)]), a)
        hole = jnp.where(ev, s2 - 1, hole)
        par = lambda h: jnp.maximum(h - 1, 0) // 2

        def c2(c):
            a, hole = c
            return (hole > top) & (key[a[f + par(hole)]] < key[value])

        def b2(c):
            a, hole = c
            return a.at[f + hole].set(a[f + par(hole)]), par(hole)

        a, hole = jax.lax.while_loop(c2, b2, (a, hole))
        return a.at[f + hole].set(value)

    p0 = (ln - 2) // 2
    a = jax.lax.fori_loop(0, jnp.where(ln >= 2, p0 + 1, 0),
                          lambda t, a: adjust(a, p0 - t, ln, a[f + p0 - t]), a)

    def pop(t, a):
        last = l - 1 - t
        value = a[last]
        return adjust(a.at[last].set(a[f]), I32(0), last - f, value)

    return jax.lax.fori_loop(0, jnp.maximum(ln - 1, 0), pop, a)


def _pad_value(dtype):
    if not (jnp.issubdtype(dtype, jnp.integer) or jnp.issubdtype(dtype, jnp.floating)):
        raise TypeError(f"std_sort: keys must be integer or floating, not {dtype}")
    return jnp.inf if jnp.issubdtype(dtype, jnp.floating) else jnp.iinfo(dtype).max


def std_sort(key, sel, depth=None):
    """The order std::sort gives the selected slots, taken in slot order, by key with operator<. key [L] (any ordered
    dtype), sel [L] bool. depth: the introsort depth limit (default 2 floor(log2 n), as libstdc++; a smaller value
    forces heap sorts, for tests; it is capped at the stack bound). Returns (perm, n, heap): perm [L] int32 lists the selected slots in that order,
    then the others in slot order; n the number selected; heap True when a range was heap sorted."""
    _pad_value(key.dtype)
    L = sel.shape[0]
    n = jnp.sum(sel).astype(I32)
    a = jnp.argsort(~sel, stable=True).astype(I32)                     # selected slots first, in slot order
    S = 2 * max(L, 2).bit_length() + 4                                  # stack bound: one pending range per level
    depth0 = jnp.where(n > 0, 2 * (31 - jax.lax.clz(jnp.maximum(n, 1))), 0) if depth is None else \
        jnp.minimum(jnp.asarray(depth, I32), S - 2)                     # at most depth + 1 pending ranges
    pos = jnp.arange(L, dtype=I32)

    def lt(i, j, a):
        return key[a[i]] < key[a[j]]

    def swap(a, i, j):
        ai, aj = a[i], a[j]
        return a.at[i].set(aj).at[j].set(ai)

    def partition(a, f, l, go):
        mid = f + (l - f) // 2
        x, y, z = f + 1, mid, l - 1
        sw = jnp.where(lt(x, y, a), jnp.where(lt(y, z, a), y, jnp.where(lt(x, z, a), z, x)),
                       jnp.where(lt(x, z, a), x, jnp.where(lt(y, z, a), z, y)))
        a = swap(a, f, sw)
        pk = key[a[f]]

        def body(st):
            a, first, last, _ = st
            ka = key[a]
            cand = (pos >= first) & ~(ka < pk)
            first = jnp.where(jnp.any(cand), argmax_i32(cand), L).astype(I32)
            last = (L - 1 - argmax_i32(((pos <= last - 1) & ~(pk < ka))[::-1])).astype(I32)
            done = ~(first < last)
            a = jnp.where(done, a, swap(a, first, last))
            return a, jnp.where(done, first, first + 1), last, done

        a, cut, _, _ = jax.lax.while_loop(lambda st: go & ~st[3], body, (a, f + 1, l, jnp.bool_(False)))
        return a, cut

    def body(st):
        a, sf, sl, sd, top, hs = st
        top = top - 1
        f, l, d = sf[top], sl[top], sd[top]
        big = (l - f) > SORT_THRESHOLD
        heap = big & (d == 0)
        a = heap_sort(a, f, l, key, heap)                               # std::__partial_sort(first, last, last)
        go = big & (d > 0)
        a2, cut = partition(a, f, l, go)
        a = jnp.where(go, a2, a)
        sf = jnp.where(go, sf.at[top].set(cut).at[top + 1].set(f, mode="drop"), sf)
        sl = jnp.where(go, sl.at[top].set(l).at[top + 1].set(cut, mode="drop"), sl)
        sd = jnp.where(go, sd.at[top].set(d - 1).at[top + 1].set(d - 1, mode="drop"), sd)
        return a, sf, sl, sd, jnp.where(go, top + 2, top), hs | heap

    z = jnp.zeros(S, I32)
    st = (a, z, z.at[0].set(n), z.at[0].set(depth0), I32(1), jnp.bool_(False))
    a, _, _, _, _, hs = jax.lax.while_loop(lambda st: st[4] > 0, body, st)
    fin = jnp.argsort(jnp.where(pos < n, key[a], _pad_value(key.dtype)), stable=True)   # the final insertion sort
    return a[fin].astype(I32), n, hs
