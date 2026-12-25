"""Unit tests: weighting (forced interactions along a piecewise hazard, stop-gradient process choice, systematic
resampling): NumPy and JAX on the same uniforms, the distributions they sample, and the gradients the weights carry
against closed forms."""
import numpy as np
import pytest

from hepsimkernels import weighting as W

jax = pytest.importorskip("jax")
import jax.numpy as jnp                                                    # noqa: E402

jax.config.update("jax_enable_x64", True)

# gap, material, gap, material, trailing gap
START = np.array([0.0, 2.0, 5.0, 6.0, 9.0])
LENGTH = np.array([2.0, 3.0, 1.0, 3.0, 4.0])
RATE = np.array([0.0, 0.2, 0.0, 0.5, 0.0])


def _expect_t(rate):
    """E[p_force t*] = integral of t h(t) exp(-tau(t)) dt over the ray, in closed form (differentiable in rate)."""
    tau_s = rate * LENGTH
    before = jnp.concatenate([jnp.zeros(1), jnp.cumsum(tau_s)[:-1]])
    hl = tau_s
    safe = jnp.where(rate > 0, rate, 1.0)
    seg = jnp.exp(-before) * (START * -jnp.expm1(-hl) + (1 - jnp.exp(-hl) * (1 + hl)) / safe)
    return jnp.sum(jnp.where(rate > 0, seg, 0.0))


def test_forced_point_numpy_and_jax_agree_and_conserve_probability():
    u = np.random.default_rng(1).random(10_000)
    args = [np.broadcast_to(a, (u.size, 5)) for a in (START, LENGTH, RATE)]
    t0, k0, p0 = W.forced_point(u, *args)
    t1, k1, p1 = W.forced_point(jnp.asarray(u), *(jnp.asarray(a) for a in args), xp=jnp)
    np.testing.assert_allclose(np.asarray(t1), t0, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(np.asarray(k1), k0)
    tau = (RATE * LENGTH).sum()
    np.testing.assert_allclose(p0, -np.expm1(-tau), rtol=1e-15)
    assert set(np.unique(k0)) == {1, 3}                        # never in a gap
    inside = ((t0 >= START[k0]) & (t0 <= START[k0] + LENGTH[k0]))
    assert inside.all()


def test_forced_point_distribution_and_segment_shares():
    n = 400_000
    u = np.random.default_rng(2).random(n)
    t, k, p = W.forced_point(u, *(np.broadcast_to(a, (n, 5)) for a in (START, LENGTH, RATE)))
    tau1, tau3 = RATE[1] * LENGTH[1], RATE[3] * LENGTH[3]
    share1 = -np.expm1(-tau1) / -np.expm1(-(tau1 + tau3))
    assert abs((k == 1).mean() - share1) < 5 * np.sqrt(share1 * (1 - share1) / n)
    # weighted mean position against the closed form
    np.testing.assert_allclose((p * t).mean(), float(_expect_t(jnp.asarray(RATE))), rtol=3e-3)


def test_forced_point_u0_and_rounding_land_in_material():
    args = [np.broadcast_to(a, (3, 5)) for a in (START, LENGTH, RATE)]
    t, k, p = W.forced_point(np.array([0.0, 1 - 2 ** -53, 0.5]), *args)
    assert list(k[:2]) == [1, 3]
    assert t[0] == START[1] and START[3] <= t[1] <= START[3] + LENGTH[3]


def test_forced_point_without_material():
    t, k, p = W.forced_point(np.array([0.3]), START[None], LENGTH[None], np.zeros((1, 5)))
    assert p[0] == 0.0 and k[0] == 0 and t[0] == START[0]


def test_forced_point_depth_at_a_rounded_segment_end_has_a_finite_gradient():
    # u1 clipped to 1 in a segment with tau_k = 30: in float32 1 - exp(-30) rounds to 1 and the log is infinite. The
    # point is the segment's end (as before) and the gradient must be finite (it was NaN: 0 * inf through the clip).
    for dt in (jnp.float32, jnp.float64):
        L = jnp.asarray(30.0, dt)

        def depth(r):
            return W._depth(jnp.asarray(1.0, dt), r * L, r, L, xp=jnp)

        r = jnp.asarray(1.0 if dt == jnp.float32 else 2.0, dt)                       # tau 30 / 60
        assert float(depth(r)) == 30.0
        assert np.isfinite(float(jax.grad(depth)(r)))
    assert W._depth(np.float32(1.0), np.float32(30.0), np.float32(1.0), np.float32(30.0)) == 30.0
    assert W._depth(0.5, 0.0, 0.0, 3.0) == 0.0                                         # a gap: depth 0


def test_forced_point_end_of_one_thick_segment_float32():
    # deterministic: one thick segment has q = [1] exactly, and u = 1 (standing in for a uniform that the rounding
    # clamp puts past the end) gives u1 = 1 exactly; with tau = 30 in float32 the old code's gradient was NaN
    s, L = jnp.asarray([2.0], jnp.float32), jnp.asarray([30.0], jnp.float32)

    def tp(r):
        t, k, p = W.forced_point(jnp.asarray(1.0, jnp.float32), s, L, r, xp=jnp)
        return t * p, (t, k)

    g, (t, k) = jax.grad(tp, has_aux=True)(jnp.asarray([1.0], jnp.float32))
    assert int(k) == 0 and float(t) == 32.0
    assert np.all(np.isfinite(np.asarray(g)))


def test_forced_point_depth_keeps_nan():
    assert np.isnan(W._depth(np.nan, 1.0, 1.0, 3.0)) and np.isnan(W._depth(0.5, np.nan, 1.0, 3.0))


def test_forced_point_float32_thick_segment_gradients_are_finite():
    # end to end in float32: a thin and a thick segment, uniforms at the top of [0, 1) (where the segment-end and
    # rounding clamps act); every gradient of the weighted point must be finite and every point inside its segment
    start = np.array([0.0, 1.0, 40.0], np.float32)
    length = np.array([1.0, 39.0, 5.0], np.float32)
    u = np.nextafter(np.float32(1.0), np.float32(0.0)) - np.arange(256, dtype=np.float32) * np.float32(2 ** -24)
    u = np.concatenate([u, np.float32(1.0) - np.logspace(-1, -7, 256).astype(np.float32)])
    b = lambda a: jnp.broadcast_to(jnp.asarray(a), (u.size, 3))                       # noqa: E731

    def mc(rate):
        t, _, p = W.forced_point(jnp.asarray(u), b(start), b(length), b(rate), xp=jnp)
        return jnp.sum(p * t)

    for rate in ([0.05, 1.0, 0.0], [0.3, 0.6, 0.2], [2.0, 5.0, 0.0]):
        r = jnp.asarray(rate, jnp.float32)
        t, k, p = W.forced_point(jnp.asarray(u), b(start), b(length), b(r), xp=jnp)
        assert t.dtype == jnp.float32
        k = np.asarray(k)
        assert np.all((np.asarray(t) >= start[k]) & (np.asarray(t) <= start[k] + length[k]))
        assert np.all(np.isfinite(np.asarray(jax.grad(mc)(r))))


def test_forced_point_gradients():
    # E[p_force] = 1 - exp(-tau): d/d rate_j = length_j exp(-tau) for material segments (the segment-choice factor
    # averages to it); the gradient of E[p t*] matches the closed form, inner gap included
    r = jnp.asarray(RATE)
    n = 400_000
    u = jnp.asarray((np.arange(n) + 0.5) / n)                  # stratified: the estimate is nearly exact

    def p_of(rate):
        b = lambda a: jnp.broadcast_to(a, (n, 5))               # noqa: E731
        return jnp.mean(W.forced_point(u, b(jnp.asarray(START)), b(jnp.asarray(LENGTH)), b(rate), xp=jnp)[2])

    g = np.asarray(jax.grad(p_of)(r))
    tau = float((RATE * LENGTH).sum())
    np.testing.assert_allclose(g[[1, 3]], LENGTH[[1, 3]] * np.exp(-tau), rtol=1e-4)

    def mc(rate):
        b = lambda a: jnp.broadcast_to(a, (n, 5))               # noqa: E731
        t, _, p = W.forced_point(u, b(jnp.asarray(START)), b(jnp.asarray(LENGTH)), b(rate), xp=jnp)
        return jnp.mean(p * t)

    ga = np.asarray(jax.grad(mc)(r))
    ge = np.asarray(jax.grad(_expect_t)(r))
    np.testing.assert_allclose(ga[[1, 3]], ge[[1, 3]], rtol=2e-3)


def test_choose_frequencies_and_gradient():
    n = 400_000
    rates = np.array([1.0, 3.0, 0.0, 6.0])
    u = np.random.default_rng(3).random(n)
    i, f = W.choose(u, np.broadcast_to(rates, (n, 4)))
    np.testing.assert_array_equal(f, 1.0)
    for j, r in enumerate(rates / rates.sum()):
        assert abs((i == j).mean() - r) < 5 * np.sqrt(r * (1 - r) / n) + 1e-12
    g = jnp.asarray([2.0, -1.0, 5.0, 0.5])
    uj = jnp.asarray((np.arange(n) + 0.5) / n)

    def mc(rt):
        idx, fac = W.choose(uj, jnp.broadcast_to(rt, (n, 4)), xp=jnp)
        return jnp.mean(fac * g[idx])

    exact = lambda rt: jnp.sum(rt * g) / jnp.sum(rt)            # noqa: E731
    np.testing.assert_allclose(np.asarray(jax.grad(mc)(jnp.asarray(rates)))[[0, 1, 3]],
                               np.asarray(jax.grad(exact)(jnp.asarray(rates)))[[0, 1, 3]], rtol=1e-3, atol=1e-6)
    i0, f0 = W.choose(np.array([0.5]), np.zeros((1, 3)))
    assert f0[0] == 0.0


def test_systematic_resample_counts_weights_and_gradient():
    w = np.array([0.0, 1.5, 0.2, 3.3, 0.0, 1.0, 0.0])
    n = 16
    for u in (0.0, 0.37, 0.999999):
        idx, wn = W.systematic_resample(u, w, n)
        cnt = np.bincount(idx, minlength=w.size)
        exp_ = n * w / w.sum()
        assert np.all((cnt >= np.floor(exp_)) & (cnt <= np.ceil(exp_)))
        assert not np.isin(idx, np.flatnonzero(w == 0)).any()
        np.testing.assert_allclose(wn.sum(), w.sum(), rtol=1e-14)
        i1, w1 = W.systematic_resample(jnp.asarray(u), jnp.asarray(w), n, xp=jnp)
        np.testing.assert_array_equal(np.asarray(i1), idx)
        np.testing.assert_allclose(np.asarray(w1), wn, rtol=1e-14)
    # expected gradient of the resampled sum of f is f (stratified over u)
    f = jnp.asarray([4.0, -2.0, 1.0, 0.5, 9.0, 3.0, 7.0])
    us = jnp.asarray((np.arange(4000) + 0.5) / 4000)

    def mc(wt):
        def one(uu):
            i, wn_ = W.systematic_resample(uu, wt, n, xp=jnp)
            return jnp.sum(wn_ * f[i])
        return jnp.mean(jax.vmap(one)(us))

    g = np.asarray(jax.grad(mc)(jnp.asarray(w)))
    pos = w > 0
    np.testing.assert_allclose(g[pos], np.asarray(f)[pos], rtol=1e-3)
    i0, w0 = W.systematic_resample(0.5, np.zeros(4), 3)
    assert np.all(w0 == 0.0)


def test_float32_stays_float32():
    u = jnp.asarray([0.3, 0.7], jnp.float32)
    b = lambda a: jnp.broadcast_to(jnp.asarray(a, jnp.float32), (2, 5))   # noqa: E731
    t, _, p = W.forced_point(u, b(START), b(LENGTH), b(RATE), xp=jnp)
    assert t.dtype == jnp.float32 and p.dtype == jnp.float32
    _, wn = W.systematic_resample(jnp.float32(0.4), jnp.asarray([1.0, 2.0], jnp.float32), 4, xp=jnp)
    assert wn.dtype == jnp.float32
