"""device.sums.add_at_ordered / multiply_at_ordered: np.add.at / np.multiply.at bit for bit (row order per element),
in float32 and float64, with deep runs on few elements, trailing dimensions, masked rows, an accumulator that holds
-0.0, NaN, inf and a subnormal on elements no row reaches, indices out of range, few rows on many elements, the dtype
cast of the values, int32 indices, integer masks, jit, vmap, the shape check, one row, no elements and no rows at
all."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
jax = pytest.importorskip("jax")
import jax.numpy as jnp                                                    # noqa: E402
from hepsimkernels.device import sums                                      # noqa: E402


def _bits(x):
    x = np.asarray(x)
    return x.view(np.int64 if x.dtype == np.float64 else np.int32)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("k, r", [(7, 3000), (300, 2000), (5000, 300)])   # deep runs, mixed, mostly single rows
def test_add_at_is_numpys(dtype, k, r):
    rng = np.random.default_rng(k + r)
    idx = rng.integers(0, k, r)
    v = (rng.normal(0, 1, (r, 3)) * 10.0 ** rng.uniform(-6, 6, (r, 1))).astype(dtype)
    valid = rng.random(r) < 0.8
    acc = rng.normal(0, 1, (k, 3)).astype(dtype)
    acc[0] = -0.0
    acc[1] = np.nan
    acc[2, 0] = np.inf
    keep = valid & (idx > 2)                       # elements 0-2 get no row: the identity must keep their bits
    ref = acc.copy()
    np.add.at(ref, idx[keep], v[keep])
    got = sums.add_at_ordered(jnp.asarray(acc), jnp.asarray(idx), jnp.asarray(v), jnp.asarray(keep))
    assert np.asarray(got).dtype == dtype
    np.testing.assert_array_equal(_bits(got), _bits(ref))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_multiply_at_is_numpys(dtype):
    rng = np.random.default_rng(11)
    k, r = 40, 2500
    idx = rng.integers(0, k, r)
    w = rng.uniform(0.5, 1.5, r).astype(dtype)
    acc = np.ones(k, dtype)
    acc[3] = -0.0
    acc[4] = np.nan
    keep = idx > 4
    ref = acc.copy()
    np.multiply.at(ref, idx[keep], w[keep])
    got = sums.multiply_at_ordered(jnp.asarray(acc), jnp.asarray(idx), jnp.asarray(w), jnp.asarray(keep))
    np.testing.assert_array_equal(_bits(got), _bits(ref))


def test_values_cast_to_the_accumulator_dtype():
    rng = np.random.default_rng(2)
    idx = rng.integers(0, 9, 500)
    v = rng.normal(0, 1, 500)                                              # float64 values, float32 accumulator
    ref = np.zeros(9, np.float32)
    np.add.at(ref, idx, v.astype(np.float32))
    got = sums.add_at_ordered(jnp.zeros(9, jnp.float32), jnp.asarray(idx), jnp.asarray(v))
    assert np.asarray(got).dtype == np.float32
    np.testing.assert_array_equal(_bits(got), _bits(ref))


def test_no_rows_and_no_valid_rows():
    acc = jnp.asarray(np.array([1.5, -0.0, np.nan]))
    got = sums.add_at_ordered(acc, jnp.zeros(0, jnp.int64), jnp.zeros(0))
    np.testing.assert_array_equal(_bits(got), _bits(acc))
    got = sums.add_at_ordered(acc, jnp.asarray([0, 1, 2]), jnp.asarray([1.0, 2.0, 3.0]), jnp.zeros(3, bool))
    np.testing.assert_array_equal(_bits(got), _bits(acc))


def test_jitted_with_traced_inputs():
    rng = np.random.default_rng(5)
    idx = rng.integers(0, 64, 4096)
    v = rng.normal(0, 1, 4096)
    ref = np.zeros(64)
    np.add.at(ref, idx, v)
    f = jax.jit(lambda i, x: sums.add_at_ordered(jnp.zeros(64), i, x))
    np.testing.assert_array_equal(_bits(f(jnp.asarray(idx), jnp.asarray(v))), _bits(ref))


def test_untouched_subnormal_and_out_of_range_rows():
    acc = np.zeros(6, np.float32)
    acc[0] = 1e-40                                                         # subnormal, no row: bits kept
    idx = np.array([3, -1, 6, 3, 9, 5, 3])                                 # -1, 6 and 9 are dropped
    v = np.arange(1, 8, dtype=np.float32) / 3
    ok = (idx >= 0) & (idx < 6)
    ref = acc.copy()
    np.add.at(ref, idx[ok], v[ok])
    got = sums.add_at_ordered(jnp.asarray(acc), jnp.asarray(idx), jnp.asarray(v))
    np.testing.assert_array_equal(_bits(got), _bits(ref))


def test_many_elements_few_rows_jitted_with_a_mask():
    rng = np.random.default_rng(8)
    k, r = 200_000, 64                                                     # the cost follows the rows, not k
    idx = rng.integers(0, k, r)
    idx[:8] = idx[8]                                                       # one run of nine rows
    w = rng.uniform(0.5, 1.5, r)
    keep = rng.random(r) < 0.7
    acc = rng.normal(0, 1, k)
    ref = acc.copy()
    np.multiply.at(ref, idx[keep], w[keep])
    f = jax.jit(lambda a, i, x, m: sums.multiply_at_ordered(a, i, x, m))
    got = f(jnp.asarray(acc), jnp.asarray(idx), jnp.asarray(w), jnp.asarray(keep))
    np.testing.assert_array_equal(_bits(got), _bits(ref))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_vmapped_over_a_batch(dtype):
    rng = np.random.default_rng(9)
    idx = rng.integers(0, 16, (3, 500))
    v = rng.normal(0, 1, (3, 500, 2)).astype(dtype)
    ref = np.zeros((3, 16, 2), dtype)
    for b in range(3):
        np.add.at(ref[b], idx[b], v[b])
    got = jax.vmap(lambda i, x: sums.add_at_ordered(jnp.zeros((16, 2), dtype), i, x))(jnp.asarray(idx), jnp.asarray(v))
    np.testing.assert_array_equal(_bits(got), _bits(ref))
    acc = rng.uniform(0.5, 1.5, (3, 16)).astype(dtype)                    # batched acc, values and mask; multiply
    w = rng.uniform(0.5, 1.5, (3, 500)).astype(dtype)
    keep = rng.random((3, 500)) < 0.6
    ref = acc.copy()
    for b in range(3):
        np.multiply.at(ref[b], idx[b][keep[b]], w[b][keep[b]])
    got = jax.vmap(sums.multiply_at_ordered)(jnp.asarray(acc), jnp.asarray(idx), jnp.asarray(w), jnp.asarray(keep))
    np.testing.assert_array_equal(_bits(got), _bits(ref))


def test_value_shape_must_match_the_accumulator():
    with pytest.raises(ValueError):
        sums.add_at_ordered(jnp.zeros((5, 2)), jnp.asarray([0, 1]), jnp.ones(2))
    with pytest.raises(ValueError):
        sums.add_at_ordered(jnp.zeros(5), jnp.asarray([0, 1]), jnp.ones(3))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_one_element_takes_every_row_and_touched_signed_zero_and_nan(dtype):
    rng = np.random.default_rng(12)
    v = rng.normal(0, 1, 3000).astype(dtype)
    acc = np.array([-0.0, np.nan, 2.0], dtype)
    idx = np.full(3000, 2, np.int32)                                       # int32 indices, one run of 3000 rows
    idx[:2] = [0, 1]
    v[0] = -0.0                                                            # -0.0 + -0.0 stays -0.0; NaN stays NaN
    ref = acc.copy()
    np.add.at(ref, idx, v)
    got = sums.add_at_ordered(jnp.asarray(acc), jnp.asarray(idx), jnp.asarray(v))
    np.testing.assert_array_equal(_bits(got), _bits(ref))


def test_one_row_no_elements_and_an_integer_mask():
    got = sums.add_at_ordered(jnp.asarray([1.0, 2.0]), jnp.asarray([1]), jnp.asarray([0.25]))
    np.testing.assert_array_equal(np.asarray(got), [1.0, 2.25])
    got = sums.add_at_ordered(jnp.zeros(0), jnp.asarray([0, 3]), jnp.ones(2))
    assert np.asarray(got).shape == (0,)
    got = sums.add_at_ordered(jnp.zeros(3), jnp.asarray([0, 1, 2]), jnp.ones(3), jnp.asarray([2, 0, 1]))
    np.testing.assert_array_equal(np.asarray(got), [1.0, 0.0, 1.0])     # a nonzero int marks a valid row
