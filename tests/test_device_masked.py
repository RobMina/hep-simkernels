"""hepsimkernels.device.masked.apply_masked: a lane-wise function on the masked lanes only, in fixed slots.

Each selected lane gets exactly what a full-width evaluation gives it, and unselected lanes get the fill. This holds for
no lanes, fewer than one chunk, exactly one chunk, several chunks with a partial last one, and all lanes. It holds for
a per-lane keyed rejection sampler (a vmapped while_loop whose trip count differs per lane), in float32 and float64,
under jit and inside a lax.while_loop. Forward-mode derivatives match the full-width function's on the selected lanes.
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

    got = np.asarray(apply_masked(f, mask, ({"k": keys}, scale), 128))
    want = np.asarray(jax.vmap(_sampler)(keys, scale)["x"])
    m = np.asarray(mask)
    assert np.array_equal(got[m], want[m]) and np.all(got[~m] == 0.0)


def test_inside_a_while_loop_and_slot_count_invariance():
    """Inside a transport-style while_loop the results do not depend on the slot count."""
    keys, scale = _lanes(jnp.float64, 5)

    def run(slots):
        def body(c):
            i, acc = c
            m = (jnp.arange(N) + i) % 4 == 0
            k = jax.vmap(lambda kk: jax.random.fold_in(kk, i))(keys)
            r = apply_masked(lambda kk, s: jax.vmap(_sampler)(kk, s)["x"], m, (k, scale), slots)
            return i + 1, acc + r

        return jax.lax.while_loop(lambda c: c[0] < 6, body, (0, jnp.zeros(N)))[1]

    a, b = jax.jit(lambda: run(7))(), jax.jit(lambda: run(N))()
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_forward_mode_derivative_on_selected_lanes():
    x = jnp.linspace(0.1, 2.0, N)
    mask = jnp.arange(N) % 5 < 2

    def g(v):
        return apply_masked(lambda a: jnp.sin(a) * a, mask, (v,), 64)

    _, t = jax.jvp(g, (x,), (jnp.ones(N),))
    want = np.where(np.asarray(mask), np.cos(np.asarray(x)) * np.asarray(x) + np.sin(np.asarray(x)), 0.0)
    assert np.allclose(np.asarray(t), want, rtol=1e-12, atol=0)
