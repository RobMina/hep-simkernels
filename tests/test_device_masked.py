"""hepsimkernels.device.masked.apply_masked: a lane-wise function on the masked lanes only, in fixed slots.

On CPU each selected lane gets exactly what a full-width evaluation gives it, and unselected lanes get the fill. This
holds for no lanes, fewer than one chunk, exactly one chunk, several chunks with a partial last one, and all lanes. It
holds for a per-lane keyed rejection sampler (a vmapped while_loop whose trip count differs per lane), in float32 and
float64, under jit, inside a lax.while_loop and under jax.vmap of apply_masked. An unselected lane is never evaluated,
even in a partial chunk. Forward-mode derivatives under jit match the full-width function's on the selected lanes.
Integer and PRNG-key results, an empty buffer and arguments of the wrong length are handled.
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from hepsimkernels import precision  # noqa: E402,F401  (x64 on, so float64 inputs stay float64)
from hepsimkernels.device.masked import apply_masked  # noqa: E402

N = 1000


def _sampler(key, scale):
    """A rejection sampler: x ~ exp(-x) on [0, scale), accepting with probability exp(-x); each lane draws until it
    accepts, so lanes take different numbers of trials."""
    def cond(s):
        return ~s[2]

    def body(s):
        k, _, _ = s
        k, ka, kb = jax.random.split(k, 3)
        x = jax.random.uniform(ka, (), scale.dtype) * scale
        return k, x, jax.random.uniform(kb, (), scale.dtype) < jnp.exp(-x)

    _, x, _ = jax.lax.while_loop(cond, body, (key, jnp.zeros((), scale.dtype), jnp.array(False)))
    return {"x": x, "pair": jnp.stack([x * scale, -x])}


def _lanes(dtype, seed=0):
    keys = jax.random.split(jax.random.key(seed), N)
    scale = jnp.asarray(np.random.default_rng(seed).uniform(0.5, 8.0, N), dtype)
    return keys, scale


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("n_sel,slots", [(0, 64), (17, 64), (64, 64), (300, 64), (N, 64), (300, 1), (300, 5000)])
def test_selected_lanes_match_the_full_width_evaluation(dtype, n_sel, slots):
    keys, scale = _lanes(dtype, seed=n_sel)
    rng = np.random.default_rng(n_sel + slots)
    mask = np.zeros(N, bool)
    mask[rng.choice(N, n_sel, replace=False)] = True
    full = jax.vmap(_sampler)(keys, scale)
    fill = {"x": jnp.full(N, -7.0, dtype), "pair": jnp.full((N, 2), 3.0, dtype)}
    got = jax.jit(lambda m, k, s: apply_masked(jax.vmap(_sampler), m, (k, s), slots, fill))(jnp.asarray(mask), keys,
                                                                                           scale)
    for name in ("x", "pair"):
        g, f, fl = (np.asarray(t[name]) for t in (got, full, fill))
        assert g.dtype == np.dtype(dtype)
        assert np.array_equal(g[mask], f[mask]), name            # bit for bit: lane-wise, per-lane keys
        assert np.array_equal(g[~mask], fl[~mask]), name


def test_default_fill_is_zero_and_pytree_args():
    keys, scale = _lanes(jnp.float64, 3)
    mask = jnp.arange(N) % 3 == 0

    def f(kv, s):
        return jax.vmap(_sampler)(kv["k"], s)["x"]

    got = np.asarray(jax.jit(lambda m, kv, s: apply_masked(f, m, (kv, s), 128))(mask, {"k": keys}, scale))
    want = np.asarray(jax.vmap(_sampler)(keys, scale)["x"])
    m = np.asarray(mask)
    assert np.array_equal(got[m], want[m]) and np.all(got[~m] == 0.0)


@pytest.mark.parametrize("slots", [1, 7, 64])
def test_unselected_lanes_are_never_evaluated(slots):
    """Unselected lanes, the last one included, hold NaN (a rejection sampler would never accept there). Each chunk
    reports how many NaN rows it was given; with partial chunks every count must still be zero."""
    a = jnp.where(jnp.arange(N) % 3 == 0, 1.0, jnp.nan)
    mask = jnp.arange(N) % 3 == 0                     # lane N-1 = 999 is unselected
    got = jax.jit(lambda m, v: apply_masked(lambda r: jnp.full(r.shape, jnp.sum(jnp.isnan(r))), m, (v,), slots,
                                            jnp.full(N, -1.0)))(mask, a)
    got = np.asarray(got)
    assert np.all(got[np.asarray(mask)] == 0.0) and np.all(got[~np.asarray(mask)] == -1.0)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_inside_a_while_loop_and_slot_count_invariance(dtype):
    """Inside a transport-style while_loop the results do not depend on the slot count and equal the full width."""
    keys, scale = _lanes(dtype, 5)

    def step_inputs(i):
        return (jnp.arange(N) + i) % 4 == 0, jax.vmap(lambda kk: jax.random.fold_in(kk, i))(keys)

    def run(slots):
        def body(c):
            i, acc = c
            m, k = step_inputs(i)
            if slots is None:
                r = jnp.where(m, jax.vmap(_sampler)(k, scale)["x"], 0.0)
            else:
                r = apply_masked(lambda kk, s: jax.vmap(_sampler)(kk, s)["x"], m, (k, scale), slots)
            return i + 1, acc + r

        return jax.lax.while_loop(lambda c: c[0] < 6, body, (0, jnp.zeros(N, dtype)))[1]

    a, b, full = (np.asarray(jax.jit(lambda s=s: run(s))()) for s in (7, N, None))
    assert np.array_equal(a, b) and np.array_equal(a, full)


def test_under_vmap_of_apply_masked():
    keys, scale = _lanes(jnp.float64, 9)
    masks = jnp.stack([jnp.arange(N) % 2 == 0, jnp.arange(N) < 3, jnp.zeros(N, bool)])
    f = lambda kk, s: jax.vmap(_sampler)(kk, s)["x"]                          # noqa: E731
    got = np.asarray(jax.jit(jax.vmap(lambda m: apply_masked(f, m, (keys, scale), 64)))(masks))
    full = np.asarray(f(keys, scale))
    for g, m in zip(got, np.asarray(masks)):
        assert np.array_equal(g, np.where(m, full, 0.0))


def test_forward_mode_derivative_on_selected_lanes():
    """Under jit with a traced mask (the while_loop path)."""
    x = jnp.linspace(0.1, 2.0, N)
    mask = jnp.arange(N) % 5 < 2

    def g(v, m):
        return apply_masked(lambda a: jnp.sin(a) * a, m, (v,), 64)

    _, t = jax.jit(lambda v, m: jax.jvp(lambda u: g(u, m), (v,), (jnp.ones(N),)))(x, mask)
    want = np.where(np.asarray(mask), np.cos(np.asarray(x)) * np.asarray(x) + np.sin(np.asarray(x)), 0.0)
    assert np.allclose(np.asarray(t), want, rtol=1e-12, atol=0)


def test_integer_and_key_results():
    keys, _ = _lanes(jnp.float64, 11)
    mask = jnp.arange(N) % 4 == 1
    ints = apply_masked(lambda k: jax.vmap(lambda kk: jax.random.randint(kk, (), 0, 100))(k), mask, (keys,), 32)
    want = np.asarray(jax.vmap(lambda kk: jax.random.randint(kk, (), 0, 100))(keys))
    m = np.asarray(mask)
    assert np.array_equal(np.asarray(ints)[m], want[m]) and np.all(np.asarray(ints)[~m] == 0)

    split = lambda k: jax.vmap(lambda kk: jax.random.split(kk)[0])(k)       # noqa: E731
    with pytest.raises(ValueError, match="explicit fill"):
        apply_masked(split, mask, (keys,), 32)
    out = apply_masked(split, mask, (keys,), 32, keys)
    d_out, d_want, d_keys = (np.asarray(jax.random.key_data(t)) for t in (out, split(keys), keys))
    assert np.array_equal(d_out[m], d_want[m]) and np.array_equal(d_out[~m], d_keys[~m])


def test_empty_buffer_and_wrong_lengths():
    got = apply_masked(lambda a: a * 2.0, jnp.zeros(0, bool), (jnp.zeros(0),), 64)
    assert got.shape == (0,)
    with pytest.raises(ValueError, match="leading shape"):
        apply_masked(lambda a: a, jnp.ones(N, bool), (jnp.zeros(N - 1),), 64)
