"""hepsimkernels.device keyed streams (rng.splitmix64 ... keyed_normal), stdsort, scans, graph and audit: keyed draws
against a pure-Python splitmix64 and NumPy against JAX bit for bit; std_sort / heap_sort against a pure-Python
transcription of libstdc++'s introsort, heap and final insertion sort; segmented scans and components against loops;
the jaxpr audit on device-only and host-calling programs. float32 and float64 throughout."""
import numpy as np
import pytest

from hepsimkernels.device import rng

M64 = (1 << 64) - 1


def _jax():
    """jax with x64 on (the precision contract: uint64 keys and float64 keys/values need it)."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    return jax


def _py_mix(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


def _py_uniform(key, stream, idx):
    """keyed_uniform of one element from Python integers (idx: trailing indices)."""
    ctr = 0
    for a, j in enumerate(idx):
        ctr |= j << (20 * (len(idx) - 1 - a))
    base = _py_mix(key ^ _py_mix(stream))
    h = _py_mix(base ^ _py_mix(ctr))
    return ((h >> 11) + 0.5) * 2.0 ** -53


# --- keyed streams, NumPy ---------------------------------------------------------------------------------------------

def test_splitmix64_reference_outputs():
    g = 0x9E3779B97F4A7C15
    got = rng.splitmix64(np.array([0, g, (2 * g) & M64], np.uint64))
    assert got.tolist() == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]   # splitmix64 seeded 0
    x = np.random.default_rng(1).integers(0, 2 ** 63, 50, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
    assert rng.splitmix64(x).tolist() == [_py_mix(int(v)) for v in x]


def test_keyed_uniform_matches_python_and_is_subset_stable():
    keys = np.random.default_rng(2).integers(0, 2 ** 63, 7, dtype=np.uint64)
    u = rng.keyed_uniform(keys, 3, rng.counters((4, 5)))
    assert u.shape == (7, 4, 5) and u.dtype == np.float64
    for i in (0, 6):
        for j0, j1 in ((0, 0), (3, 4), (1, 2)):
            assert u[i, j0, j1] == _py_uniform(int(keys[i]), 3, (j0, j1))
    assert np.all((u > 0) & (u < 1))
    wide = rng.keyed_uniform(keys[[6, 2]], 3, rng.counters((9, 11)))
    np.testing.assert_array_equal(wide[:, :4, :5], u[[6, 2]])                   # subset and width do not matter
    assert not np.array_equal(rng.keyed_uniform(keys, 4, rng.counters((4, 5))), u)   # another stream


def test_keyed_dtype_rounds_after_the_draw():
    keys = np.arange(1, 6, dtype=np.uint64)
    c = rng.counters((8,))
    for f in (rng.keyed_uniform, rng.keyed_normal):
        z64 = f(keys, 1, c)
        z32 = f(keys, 1, c, dtype=np.float32)
        assert z32.dtype == np.float32
        np.testing.assert_array_equal(z32, z64.astype(np.float32))


def test_keyed_normal_box_muller():
    keys = np.arange(100, dtype=np.uint64)
    c = rng.counters((1000,))
    z = rng.keyed_normal(keys, 5, c)
    u1, u2 = rng.keyed_uniform(keys, 10, c), rng.keyed_uniform(keys, 11, c)
    np.testing.assert_array_equal(z, np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2))
    assert abs(z.mean()) < 0.01 and abs(z.std() - 1) < 0.01


def test_row_keys_and_name_salts():
    r = np.random.default_rng(3)
    o, p = r.normal(size=(20, 3)), r.uniform(1, 2, 20)
    cols = [o[:, 0], o[:, 1], o[:, 2], p]
    k = rng.row_keys(cols)
    sub = [3, 7, 7, 19]
    np.testing.assert_array_equal(rng.row_keys([c[sub] for c in cols]), k[sub])
    h = 0x243F6A8885A308D3
    for c in cols:
        h = _py_mix(h ^ int(np.float64(c[5]).view(np.uint64)))
    assert int(k[5]) == h
    assert len(set(k.tolist())) == 20
    assert rng.row_keys([o[:, 0].astype(np.float32)])[0] != rng.row_keys([o[:, 0]])[0]
    s = rng.name_salts(["T1", "R2", "T1"])
    assert s.dtype == np.uint64 and s[0] == s[2] != s[1]
    with pytest.raises(ValueError):
        rng.counters((1 << 20,))


# --- keyed streams, JAX -----------------------------------------------------------------------------------------------

def test_keyed_jax_matches_numpy():
    jax = _jax()
    jnp = jax.numpy
    r = np.random.default_rng(4)
    keys = r.integers(0, 2 ** 63, 33, dtype=np.uint64)
    cols = [r.normal(size=33) for _ in range(4)]
    np.testing.assert_array_equal(np.asarray(rng.row_keys([jnp.asarray(c) for c in cols], xp=jnp)),
                                  rng.row_keys(cols))
    np.testing.assert_array_equal(np.asarray(rng.counters((3, 6), xp=jnp)), rng.counters((3, 6)))

    @jax.jit
    def draw(k):
        c = rng.counters((3, 6), xp=jnp)
        return (rng.keyed_uniform(k, 7, c, xp=jnp), rng.keyed_normal(k, 2, c, xp=jnp),
                rng.keyed_uniform(k, 7, c, dtype=jnp.float32, xp=jnp))

    u, z, u32 = draw(jnp.asarray(keys))
    c = rng.counters((3, 6))
    np.testing.assert_array_equal(np.asarray(u), rng.keyed_uniform(keys, 7, c))   # integer path: bit for bit
    np.testing.assert_allclose(np.asarray(z), rng.keyed_normal(keys, 2, c), rtol=1e-13, atol=1e-13)   # log/cos ulp
    assert u32.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(u32), rng.keyed_uniform(keys, 7, c).astype(np.float32))


# --- std::sort --------------------------------------------------------------------------------------------------------

def _ref_std_sort(key, sel, depth=None):
    """libstdc++ std::sort (GCC 13 / 14) of the selected slots, transcribed: __introsort_loop with
    __unguarded_partition_pivot, __partial_sort at the depth limit, then the (stable) final insertion sort."""
    L = len(key)
    a = [i for i in range(L) if sel[i]] + [i for i in range(L) if not sel[i]]
    n = int(np.sum(sel))
    used_heap = [False]

    def swap(i, j):
        a[i], a[j] = a[j], a[i]

    def lt(i, j):
        return key[a[i]] < key[a[j]]

    def partition(f, l):
        mid = f + (l - f) // 2
        x, y, z = f + 1, mid, l - 1
        if lt(x, y):
            swap(f, y if lt(y, z) else (z if lt(x, z) else x))
        elif lt(x, z):
            swap(f, x)
        elif lt(y, z):
            swap(f, z)
        else:
            swap(f, y)
        first, last = f + 1, l
        while True:
            while lt(first, f):
                first += 1
            last -= 1
            while lt(f, last):
                last -= 1
            if not first < last:
                return first
            swap(first, last)
            first += 1

    def loop(f, l, d):
        while l - f > 16:
            if d == 0:
                _ref_heap_sort(a, f, l, key)
                used_heap[0] = True
                return
            d -= 1
            cut = partition(f, l)
            loop(cut, l, d)
            l = cut

    d0 = (2 * (n.bit_length() - 1) if n > 0 else 0) if depth is None else depth
    loop(0, n, d0)
    return sorted(a[:n], key=lambda i: key[i]) + a[n:], n, used_heap[0]


def _ref_heap_sort(a, f, l, key):
    """std::__partial_sort(first, last, last): __make_heap then __sort_heap (__adjust_heap, __push_heap)."""
    def adjust(hole, length, value):
        top = second = hole
        while second < (length - 1) // 2:
            second = 2 * (second + 1)
            if key[a[f + second]] < key[a[f + second - 1]]:
                second -= 1
            a[f + hole] = a[f + second]
            hole = second
        if (length & 1) == 0 and second == (length - 2) // 2:
            second = 2 * (second + 1)
            a[f + hole] = a[f + second - 1]
            hole = second - 1
        parent = (hole - 1) // 2
        while hole > top and key[a[f + parent]] < key[value]:
            a[f + hole] = a[f + parent]
            hole = parent
            parent = (hole - 1) // 2
        a[f + hole] = value

    n = l - f
    if n >= 2:
        parent = (n - 2) // 2
        while True:
            adjust(parent, n, a[f + parent])
            if parent == 0:
                break
            parent -= 1
    while l - f > 1:
        l -= 1
        value = a[l]
        a[l] = a[f]
        adjust(0, l - f, value)


KEY_DTYPES = (np.int32, np.float32, np.float64)


@pytest.mark.parametrize("dtype", KEY_DTYPES, ids=lambda d: np.dtype(d).name)
def test_std_sort_matches_libstdcxx(dtype):
    jax = _jax()
    jnp = jax.numpy
    from hepsimkernels.device import stdsort
    fn = jax.jit(stdsort.std_sort)
    r = np.random.default_rng(5)
    heaps = 0
    for L in (1, 5, 16, 17, 40, 130):
        for trial in range(6):
            alphabet = (3, 10, 1000)[trial % 3]                          # many ties, some, few
            key = r.integers(0, alphabet, L).astype(dtype)
            if np.issubdtype(dtype, np.floating):
                key = key + r.choice([0.0, 0.25], L).astype(dtype)
            sel = r.random(L) < (0.6 if trial % 2 else 1.0)
            for depth in (None, 0, 1, 2):
                want, n_ref, h_ref = _ref_std_sort(key, sel, depth)
                perm, n, h = fn(jnp.asarray(key), jnp.asarray(sel), depth)
                assert perm.dtype == jnp.int32
                assert np.asarray(perm).tolist() == want, (L, trial, depth)
                assert int(n) == n_ref and bool(h) == h_ref
                heaps += h_ref
    assert heaps > 0                                                     # the heap path was exercised


@pytest.mark.parametrize("dtype", KEY_DTYPES, ids=lambda d: np.dtype(d).name)
def test_heap_sort_matches_libstdcxx(dtype):
    jax = _jax()
    jnp = jax.numpy
    from hepsimkernels.device import stdsort
    hs = jax.jit(stdsort.heap_sort)
    r = np.random.default_rng(6)
    for L in (1, 2, 3, 8, 33):
        for _ in range(5):
            key = r.integers(0, 6, L).astype(dtype)
            a0 = r.permutation(L).astype(np.int32)
            f = int(r.integers(0, L))
            l = int(r.integers(f, L + 1))
            want = a0.tolist()
            _ref_heap_sort(want, f, l, key)
            got = hs(jnp.asarray(a0), jnp.int32(f), jnp.int32(l), jnp.asarray(key), jnp.bool_(True))
            assert np.asarray(got).tolist() == want
            off = hs(jnp.asarray(a0), jnp.int32(f), jnp.int32(l), jnp.asarray(key), jnp.bool_(False))
            np.testing.assert_array_equal(np.asarray(off), a0)


def test_std_sort_vmapped_and_argmax_i32():
    jax = _jax()
    jnp = jax.numpy
    from hepsimkernels.device import stdsort
    r = np.random.default_rng(7)
    key = r.integers(0, 4, (3, 50)).astype(np.float32)
    sel = r.random((3, 50)) < 0.8
    perm, n, _ = jax.jit(jax.vmap(stdsort.std_sort))(jnp.asarray(key), jnp.asarray(sel))
    for b in range(3):
        assert np.asarray(perm[b]).tolist() == _ref_std_sort(key[b], sel[b])[0]
    x = jnp.asarray([[0, 3, 3, 1], [5, 5, 0, 5]])
    assert np.asarray(stdsort.argmax_i32(x, axis=1)).tolist() == [1, 0]
    assert int(stdsort.argmax_i32(jnp.asarray([False, True, True]))) == 1
    assert stdsort.argmax_i32(x).dtype == jnp.int32


# --- segmented scans --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", (np.float32, np.float64), ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("reverse", (False, True))
def test_segmented_scan(dtype, reverse):
    jax = _jax()
    jnp = jax.numpy
    from hepsimkernels.device import scans
    r = np.random.default_rng(8)
    v = r.normal(size=(4, 37)).astype(dtype)
    c = r.integers(0, 9, (4, 37))
    flags = r.random((4, 37)) < 0.2
    out = jax.jit(lambda v, c, f: scans.segmented((v, c), f, lambda a, b: (jnp.maximum(a[0], b[0]), a[1] + b[1]),
                                                  reverse=reverse))(v, c, flags)
    want_v, want_c = np.empty_like(v), np.empty_like(c)
    for b in range(4):
        idx = range(36, -1, -1) if reverse else range(37)
        for i in idx:
            prev = i + 1 if reverse else i - 1
            start = flags[b, i] or not (0 <= prev < 37)
            want_v[b, i] = v[b, i] if start else max(want_v[b, prev], v[b, i])
            want_c[b, i] = c[b, i] if start else want_c[b, prev] + c[b, i]
    assert out[0].dtype == dtype
    np.testing.assert_array_equal(np.asarray(out[0]), want_v)
    np.testing.assert_array_equal(np.asarray(out[1]), want_c)


# --- connected components ---------------------------------------------------------------------------------------------

def test_components_match_union_find():
    jax = _jax()
    jnp = jax.numpy
    from hepsimkernels.device import graph
    r = np.random.default_rng(9)
    for H in (1, 2, 7, 64, 130):
        valid = r.random((3, H)) < 0.85
        A = (r.random((3, H, H)) < 1.5 / H)
        A = (A | A.transpose(0, 2, 1)) & valid[:, :, None] & valid[:, None, :]
        A[:, np.arange(H), np.arange(H)] = valid
        lab = np.asarray(jax.jit(graph.components)(jnp.asarray(A), jnp.asarray(valid)))
        for b in range(3):
            parent = list(range(H))

            def find(i):
                while parent[i] != i:
                    parent[i] = parent[parent[i]]
                    i = parent[i]
                return i
            for i, j in zip(*np.nonzero(A[b])):
                ri, rj = find(i), find(j)
                parent[max(ri, rj)] = min(ri, rj)
            want = [min(k for k in range(H) if find(k) == find(i)) if valid[b, i] else -1 for i in range(H)]
            assert lab[b].tolist() == want


# --- jaxpr audit ------------------------------------------------------------------------------------------------------

def test_audit_finds_nested_host_operations():
    jax = _jax()
    jnp = jax.numpy
    from hepsimkernels.device import audit

    def clean(x):
        return jax.lax.fori_loop(0, 3, lambda i, y: y * 2 + 1, x)

    def calls(x):
        def body(i, y):
            return jax.pure_callback(lambda z: np.asarray(z) + 1, jax.ShapeDtypeStruct(y.shape, y.dtype), y)
        return jax.lax.cond(x.sum() > 0, lambda y: jax.lax.fori_loop(0, 2, body, y), lambda y: y, x)

    def prints(x):
        jax.debug.print("{}", x)
        return x

    x = jnp.ones(4, jnp.float32)
    assert audit.host_operations(jax.make_jaxpr(clean)(x)) == []
    audit.check_device_only((jax.make_jaxpr(clean)(x), {"a": jax.make_jaxpr(clean)(x)}))
    found = audit.host_operations(jax.make_jaxpr(calls)(x))
    assert found and "callback" in found[0]
    with pytest.raises(ValueError, match="host operation"):
        audit.check_device_only([jax.make_jaxpr(clean)(x), jax.make_jaxpr(calls)(x)])
    with pytest.raises(ValueError):
        audit.check_device_only(jax.make_jaxpr(prints)(x))
