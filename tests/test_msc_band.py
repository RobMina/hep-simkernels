"""msc_jax band form: band_moments, band_kink, to_plane and band_scatter against a NumPy transcription (float64 to
rounding, float32 to float32 rounding), the covariance law, points on the plane, and transport.kick's frame."""
import numpy as np
import pytest

from hepsimkernels import eloss, transport as T

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
jnp = jax.numpy
from hepsimkernels import msc_jax as M  # noqa: E402

DTYPES = (np.float64, np.float32)


def _ref(zt, zy, o, d, p, plane, xx0, bh, blen=None):
    """NumPy band crossing: Highland on the summed x/X0 at p, x/X0 weights, correlated kink, transport.kick, plane."""
    total = xx0.sum(1)
    th = eloss.highland_theta0(p, total)
    w = xx0 / np.maximum(total[:, None], 1e-30)
    stt = th ** 2
    syt = stt * (w * bh).sum(1)
    syy = stt * (w * bh ** 2).sum(1)
    if blen is not None:
        syy = syy + stt * (w * blen ** 2).sum(1) / 12
    dth = zt * th[:, None]
    dy = zt * (syt / th)[:, None] + zy * np.sqrt(np.maximum(syy - syt ** 2 / stt, 0))[:, None]
    return _plane(o, d, dth, dy, plane, 1) + (dth, dy)


def _plane(o, d, dth, dy, plane, axis):
    L = (o[:, axis] - plane) / -d[:, axis]
    end, dn = T.kick(o + d * L[:, None], d, dth, dy)
    back = (end[:, axis] - plane) / dn[:, axis]
    return end - dn * back[:, None], dn, L - back


def _case(n, seed=1, K=6):
    rng = np.random.default_rng(seed)
    o = np.c_[rng.uniform(-500, 500, n), np.full(n, 2000.0), rng.uniform(-500, 500, n)]
    d = np.c_[rng.normal(0, 0.3, n), -np.ones(n), rng.normal(0, 0.3, n)]
    d /= np.linalg.norm(d, axis=1)[:, None]
    p = rng.uniform(150, 5000, n)
    xx0 = rng.uniform(0, 0.05, (n, K)) * (rng.random((n, K)) < 0.7)
    xx0[:8] = 0.0
    xx0[:4, 2] = 1e-13                       # tiny x/X0: Highland's log term makes theta0 negative
    edges = np.linspace(2000.0, 0.0, K + 1)
    L = (o[:, 1] - 0.0) / -d[:, 1]
    bh = L[:, None] * (1 - (edges[:-1] + edges[1:]) / 2 / 2000.0)[None, :]    # band centre to the plane
    zt, zy = rng.standard_normal((n, 2)), rng.standard_normal((n, 2))
    return zt, zy, o, d, p, xx0, bh


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda t: np.dtype(t).name)
def test_band_scatter_matches_numpy(dtype):
    zt, zy, o, d, p, xx0, bh = _case(4000)
    ref = _ref(zt, zy, o, d, p, 0.0, xx0, bh)
    c = lambda a: jnp.asarray(a, dtype)
    got = jax.jit(lambda *a: M.band_scatter(*a[:5], 0.0, *a[5:]))(c(zt), c(zy), c(o), c(d), c(p), c(xx0), c(bh))
    # float64 atol: single-band rows leave a rounding residue in syy - syt^2/stt (order of reduction dependent)
    tol = dict(rtol=1e-11, atol=1e-6) if dtype == np.float64 else dict(rtol=2e-4, atol=5e-2)
    for k, (g, r) in enumerate(zip(got, ref[:3])):
        assert np.asarray(g).dtype == dtype
        np.testing.assert_allclose(np.asarray(g, float), r, **(dict(tol, atol=1e-5) if k == 1 else tol))
    assert np.all(np.abs(np.asarray(got[0], float)[:8] - (o + d * ((o[:, 1]) / -d[:, 1])[:, None])[:8]) < 1e-3)
    np.testing.assert_allclose(np.asarray(got[0])[:, 1], 0.0, atol=1e-9 if dtype == np.float64 else 2e-3)


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda t: np.dtype(t).name)
def test_band_moments_spread_and_kink(dtype):
    zt, zy, o, d, p, xx0, bh = _case(2000, seed=2)
    blen = np.full_like(bh, 2000.0 / 6)
    th = eloss.highland_theta0(p, xx0.sum(1))
    w = xx0 / np.maximum(xx0.sum(1, keepdims=True), 1e-30)
    c = lambda a: jnp.asarray(a, dtype)
    syt, syy = M.band_moments(c(th), c(w), c(bh), c(blen))
    dth, dy = M.band_kink(c(zt), c(zy), c(th), syt, syy)
    ref = _ref(zt, zy, o, d, p, 0.0, xx0, bh, blen)
    rt = 1e-12 if dtype == np.float64 else 2e-5
    np.testing.assert_allclose(np.asarray(dth, float), ref[3], rtol=rt, atol=1e-30)
    np.testing.assert_allclose(np.asarray(dy, float), ref[4], rtol=rt * 50, atol=1e-6 * np.abs(ref[4]).max())


def test_band_kink_covariance():
    n = 400_000
    rng = np.random.default_rng(3)
    th, syt, syy = np.full(n, 2e-3), np.full(n, 2e-3 ** 2 * 400.0), np.full(n, 2e-3 ** 2 * 2.0e5)
    dth, dy = M.band_kink(jnp.asarray(rng.standard_normal((n, 2))), jnp.asarray(rng.standard_normal((n, 2))),
                          jnp.asarray(th), jnp.asarray(syt), jnp.asarray(syy))
    dth, dy = np.asarray(dth), np.asarray(dy)
    for k in range(2):
        c = np.cov(dth[:, k], dy[:, k])
        np.testing.assert_allclose([c[0, 0], c[0, 1], c[1, 1]], [th[0] ** 2, syt[0], syy[0]], rtol=0.02)


def test_zero_material_goes_straight_to_the_plane():
    zt, zy, o, d, p, xx0, bh = _case(50, seed=4)
    end, dn, path = M.band_scatter(jnp.asarray(zt), jnp.asarray(zy), jnp.asarray(o), jnp.asarray(d), jnp.asarray(p),
                                   -100.0, jnp.zeros_like(jnp.asarray(xx0)), jnp.asarray(bh))
    L = (o[:, 1] + 100.0) / -d[:, 1]
    # no material: Highland at the 1e-12 floor (negative there, ~1e-9 rad)
    np.testing.assert_allclose(np.asarray(end), o + d * L[:, None], atol=1e-5)
    np.testing.assert_allclose(np.asarray(path), L, rtol=1e-9)
    np.testing.assert_allclose(np.asarray(dn), d, atol=1e-6)


@pytest.mark.parametrize("axis", [0, 2])
def test_to_plane_other_axes(axis):
    rng = np.random.default_rng(5)
    n = 300
    o = rng.uniform(-100, 100, (n, 3))
    o[:, axis] = 1000.0
    d = rng.normal(0, 0.3, (n, 3))
    d[:, axis] = -1.0
    d /= np.linalg.norm(d, axis=1)[:, None]
    dth, dy = rng.normal(0, 0.01, (n, 2)), rng.normal(0, 1.0, (n, 2))
    got = M.to_plane(*(jnp.asarray(a) for a in (o, d, dth, dy)), 50.0, axis)
    for g, r in zip(got, _plane(o, d, dth, dy, 50.0, axis)):
        np.testing.assert_allclose(np.asarray(g), r, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(np.asarray(got[0])[:, axis], 50.0, atol=1e-9)
