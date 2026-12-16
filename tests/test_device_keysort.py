"""hepsimkernels.device.keysort: stable_order gives jnp.argsort(stable=True)'s permutation on every path."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from hepsimkernels import precision  # noqa: E402,F401  (x64 on: 64-bit integer keys)
from hepsimkernels.device import keysort  # noqa: E402


def _keys(n, bound, seed, dup=8):
    rng = np.random.default_rng(seed)
    hi = max(1, min(bound, n // dup))       # many repeated keys, so stability matters
    k = rng.integers(0, hi + 1, n, dtype=np.int64) * max(1, bound // max(hi, 1))
    k[rng.random(n) < 0.1] = bound          # sentinel-like entries at the bound
    return np.minimum(k, bound)


@pytest.mark.parametrize("bound", [0, 1, 1000, 2 ** 31 - 1, 2 ** 31, 2 ** 40, 2 ** 62])
@pytest.mark.parametrize("n", [1, 7, 4096, 100_003])
def test_same_permutation_as_stable_argsort(bound, n):
    k = jnp.asarray(_keys(n, bound, seed=n + bound % 97))
    ref = jnp.argsort(k, stable=True)
    got = keysort.stable_order(k, bound)
    assert got.dtype == ref.dtype
    assert np.array_equal(np.asarray(got), np.asarray(ref))


def test_each_path_is_taken_and_jit_works():
    k = jnp.asarray(_keys(5000, 2 ** 40, seed=3))
    f = jax.jit(keysort.stable_order, static_argnames="bound")
    for bound in (2 ** 31 - 1, 2 ** 40, 2 ** 62):        # int32, packed, fallback (62 + 13 bits > 63)
        kk = jnp.minimum(k, bound)
        assert np.array_equal(np.asarray(f(kk, bound=bound)), np.asarray(jnp.argsort(kk, stable=True)))


def test_bad_arguments():
    with pytest.raises(ValueError):
        keysort.stable_order(jnp.zeros((2, 2), jnp.int64), 3)
    with pytest.raises(ValueError):
        keysort.stable_order(jnp.zeros(4, jnp.int64), -1)


@pytest.mark.parametrize("bound", [2 ** 31, 2 ** 51 - 1, 2 ** 51])   # n = 4096: 12 index bits; 51 + 12 = 63 packs
@pytest.mark.parametrize("case", ["all_max", "max_and_zero", "descending", "ties_near_max"])
def test_int64_packing_at_the_edge_of_the_bound(bound, case):
    """The packed int64 path at its limits: keys at the bound itself, all ties, both extremes, keys just below the
    bound; 2^51 - 1 with 4096 keys fills all 63 bits, 2^51 needs 64 and takes the fallback."""
    n = 4096
    i = np.arange(n, dtype=np.int64)
    k = {"all_max": np.full(n, bound, np.int64),
         "max_and_zero": np.where(i % 3 == 0, bound, 0),
         "descending": bound - (i % 17) * max(1, bound // 17),
         "ties_near_max": bound - (i % 4)}[case]
    k = jnp.asarray(np.clip(k, 0, bound))
    got = keysort.stable_order(k, bound)
    ref = jnp.argsort(k, stable=True)
    assert got.dtype == ref.dtype and np.array_equal(np.asarray(got), np.asarray(ref))
