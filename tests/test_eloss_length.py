"""Loss over a length: eloss_jax.sample_loss_rounds paired with sample_loss (float64 to 2e-12, float32 to rounding);
eloss_jax.delta_rate / delta_sum against eloss.delta_rate_per_mm / sample_deltas; eslab.electron_length_loss and
electron_restricted_loss; eslab_jax.electron_length_loss against the NumPy model. float32 and float64."""
import numpy as np
import pytest

from hepsimkernels import eloss, eslab, materials as M

DTYPES = (np.float64, np.float32)


def _jax():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    return jax


def _cases(n, rng):
    """Momenta, lengths and cuts across the Urban, Gaussian and Gamma regimes."""
    return [(M.POLYSTYRENE, np.geomspace(60, 1e4, n), rng.uniform(0.5, 40, n), 0.0872),
            (M.ALUMINIUM, np.geomspace(150, 3e3, n), rng.uniform(5, 50, n), 1e9),
            (M.MYLAR, np.geomspace(20, 300, n), rng.uniform(0.01, 0.5, n), 0.001),
            (M.AIR, np.geomspace(100, 1e4, n), rng.uniform(10, 2000, n), 0.0872)]


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: np.dtype(d).name)
def test_sample_loss_rounds_paired_with_sample_loss(dtype):
    jax = _jax()
    jnp = jax.numpy
    from hepsimkernels import eloss_jax as ej
    rng = np.random.default_rng(1)
    for i, (mat, p, L, tc) in enumerate(_cases(4000, rng)):
        args = (jax.random.key(10 + i), mat, jnp.asarray(p, dtype), jnp.asarray(L, dtype), tc)
        ref = np.asarray(ej.sample_loss(*args))
        got = np.asarray(ej.sample_loss_rounds(*args))
        assert got.dtype == dtype and np.isfinite(got).all() and (got >= 0).all()
        if dtype == np.float64:
            np.testing.assert_allclose(got, ref, rtol=2e-12, atol=2e-13, err_msg=mat.name)
        else:   # same draws; the ionisation sum is reduced in float32 here (float64 loop in sample_loss)
            close = np.abs(got - ref) <= 1e-4 * np.abs(ref) + 1e-6
            assert close.mean() > 0.999, (mat.name, close.mean())
            np.testing.assert_allclose(got.mean(), ref.mean(), rtol=1e-4)
    # Gamma regime with a long thick step and a caller-supplied mean
    p = jnp.full(2000, 400.0, dtype)
    ref = np.asarray(ej.sample_loss(jax.random.key(3), M.COPPER, p, 2.0, 1e9, mean=jnp.full(2000, 3.0, dtype)))
    got = np.asarray(ej.sample_loss_rounds(jax.random.key(3), M.COPPER, p, 2.0, 1e9, mean=jnp.full(2000, 3.0, dtype)))
    tol = dict(rtol=2e-12, atol=2e-13) if dtype == np.float64 else dict(rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(got, ref, **tol)


def test_sample_loss_rounds_as_slab_sampler():
    jax = _jax()
    jnp = jax.numpy
    from hepsimkernels import eloss_jax as ej, transport_jax as tj
    p = jnp.geomspace(80.0, 2000.0, 512)
    c = ej.consts(M.ALUMINIUM)                    # a jitted argument: the MatConsts pytree, not the Material
    a = np.asarray(tj.slab_loss(jax.random.key(5), c, p, jnp.full(512, 30.0)))
    b = np.asarray(tj.slab_loss(jax.random.key(5), c, p, jnp.full(512, 30.0), ej.sample_loss_rounds))
    np.testing.assert_allclose(b, a, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: np.dtype(d).name)
def test_delta_rate_matches_numpy(dtype):
    jax = _jax()
    jnp = jax.numpy
    from hepsimkernels import eloss_jax as ej
    p = np.geomspace(5, 1e5, 300)
    for mat, cut in ((M.POLYSTYRENE, 0.0872), (M.POLYSTYRENE, 0.001), (M.LEAD, 0.5)):
        ref = eloss.delta_rate_per_mm(mat, p, cut)
        got = np.asarray(jax.jit(lambda q: ej.delta_rate(mat, q, cut))(jnp.asarray(p, dtype)))
        assert got.dtype == dtype
        if dtype == np.float64:
            np.testing.assert_allclose(got, ref, rtol=2e-13, atol=0)
            assert (got[ref == 0] == 0).all()
        else:   # near the threshold tmax = cut the integral is a difference of nearly equal terms
            np.testing.assert_allclose(got, ref, rtol=2e-4, atol=1e-5 * ref.max())


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("p,cut", [(40.0, 0.0872), (3000.0, 0.0872), (3000.0, 0.001)])
def test_delta_sum_follows_sample_deltas(dtype, p, cut):
    jax = _jax()
    jnp = jax.numpy
    from hepsimkernels import eloss_jax as ej
    n = 20000
    pp, ll = np.full(n, p), np.full(n, 10.0)
    idx, values = eloss.sample_deltas(np.random.default_rng(981), M.POLYSTYRENE, pp, ll, cut)
    ref = np.bincount(idx, weights=values, minlength=n)
    f = jax.jit(lambda k, q, l, c: ej.delta_sum(k, M.POLYSTYRENE, q, l, c))
    got = np.asarray(f(jax.random.key(751), jnp.asarray(pp, dtype), jnp.asarray(ll, dtype), jnp.full(n, cut, dtype)))
    assert got.dtype == dtype and np.isfinite(got).all() and (got >= 0).all()
    se = np.sqrt(ref.var() / n + got.var() / n)
    assert abs(ref.mean() - got.mean()) < 6 * se + 1e-7
    assert abs(np.mean(got > 0) - np.mean(ref > 0)) < 6 * np.sqrt(0.25 / n)


def test_numpy_electron_length_losses():
    rng = np.random.default_rng(10)
    p = np.full(20000, 105.0)
    T = np.sqrt(p ** 2 + eloss.ME ** 2) - eloss.ME
    lost = eslab.electron_length_loss(rng, M.MYLAR, p, np.full(len(p), 0.5))
    assert np.all(lost >= 0) and np.all(lost <= T)
    assert 0.1 < lost.mean() < 0.8          # 0.5 mm Mylar at 105 MeV: ~0.14 MeV ionisation plus brem ~T x / X0
    gas = M.AIR
    e = eslab.electron_restricted_loss(rng, gas, p, np.full(len(p), 10.0), 0.001)
    from hepsimkernels import eioni
    mean = eioni.dedx_restricted(gas, T, 0.001) * 10.0
    assert np.all(e >= 0)
    np.testing.assert_allclose(e.mean(), mean[0], rtol=0.05)


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: np.dtype(d).name)
def test_device_electron_length_loss_follows_numpy(dtype):
    jax = _jax()
    jnp = jax.numpy
    from hepsimkernels import eslab_jax as sj
    mats = [M.MYLAR, M.AIR, M.ALUMINIUM, M.TUNGSTEN]
    tabs, mc = sj.length_tables(mats, dtype)
    T = {k: jnp.asarray(tabs[k], dtype) for k in sj.LENGTH_TABLES}
    n = 20000
    # 1 mm of tungsten (0.29 X0) at 104 MeV: brem carries ~90% of the loss, through the fori_loop path (nb > 4)
    # median tolerance: the W median (~16 MeV) has ~2% sampling error per sample (density ~0.011/MeV there)
    for mi, ln, nd, nb, mtol in ((0, 0.015, 4, 4, 0.05), (1, 20.0, 4, 4, 0.05), (2, 0.5, 24, 32, 0.05),
                                 (3, 1.0, 24, 32, 0.15)):
        ref = eslab.electron_length_loss(np.random.default_rng(5), mats[mi], np.full(n, 104.0), np.full(n, ln))
        dev, dcap, bcap = sj.electron_length_loss(jax.random.key(6), T, mc, tabs["lnt0"], tabs["dlnt"],
                                                  jnp.full(n, 104.0, dtype), jnp.full(n, ln, dtype),
                                                  jnp.full(n, mi, jnp.int32), nd=nd, nb=nb)
        dev = np.asarray(dev)
        assert dev.dtype == dtype and (dev >= 0).all()
        se = np.hypot(ref.std(), dev.std()) / np.sqrt(n)
        assert abs(dev.mean() - ref.mean()) < 5 * se + 1e-6, mats[mi].name
        assert int(dcap) == 0 and int(bcap) == 0
        np.testing.assert_allclose(np.median(dev), np.median(ref), rtol=mtol)
        for cut in (2.0, 20.0):                   # tail fractions: the brem photon spectrum
            fr, fd = np.mean(ref > cut), np.mean(dev > cut)
            assert abs(fd - fr) < 5 * np.sqrt(max(fr * (1 - fr), 1 / n) * 2 / n), (mats[mi].name, cut)
    zero, _, _ = sj.electron_length_loss(jax.random.key(1), T, mc, tabs["lnt0"], tabs["dlnt"],
                                         jnp.full(4, 104.0, dtype), jnp.zeros(4, dtype), jnp.zeros(4, jnp.int32))
    assert (np.asarray(zero) == 0).all()


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: np.dtype(d).name)
def test_device_positron_length_loss_follows_numpy(dtype):
    jax = _jax()
    jnp = jax.numpy
    from hepsimkernels import eslab_jax as sj
    mats = [M.MYLAR, M.ALUMINIUM]
    tabs, mc = sj.length_tables(mats, dtype, positron=True)
    n = 20000
    for mi, ln in ((0, 0.5), (1, 2.0)):
        ref = eslab.electron_length_loss(np.random.default_rng(7), mats[mi], np.full(n, 104.0), np.full(n, ln),
                                         positron=True)
        ele = eslab.electron_length_loss(np.random.default_rng(7), mats[mi], np.full(n, 104.0), np.full(n, ln))
        dev, dcap, bcap = sj.electron_length_loss(jax.random.key(8), tabs, mc, tabs["lnt0"], tabs["dlnt"],
                                                  jnp.full(n, 104.0, dtype), jnp.full(n, ln, dtype),
                                                  jnp.full(n, mi, jnp.int32), nd=24, nb=32, positron=True)
        dev = np.asarray(dev)
        assert dev.dtype == dtype and int(dcap) == 0 and int(bcap) == 0
        se = np.hypot(ref.std(), dev.std()) / np.sqrt(n)
        assert abs(dev.mean() - ref.mean()) < 5 * se + 1e-6, mats[mi].name
        np.testing.assert_allclose(np.median(dev), np.median(ref), rtol=0.05)
        assert np.mean(ref) != np.mean(ele)       # the positron model is really in use


def test_delta_kernels_keep_the_float32_dtype_with_float64_arguments():
    jax = _jax()
    jnp = jax.numpy
    from hepsimkernels import eloss_jax as ej
    p = jnp.full(64, 300.0, jnp.float32)
    r = ej.delta_rate(M.POLYSTYRENE, p, np.float64(0.0872))
    s = ej.delta_sum(jax.random.key(3), M.POLYSTYRENE, p, np.full(64, 20.0), np.float64(0.0872))
    assert r.dtype == jnp.float32 and s.dtype == jnp.float32
    from hepsimkernels import eslab_jax as sj
    tabs, mc = sj.length_tables([M.MYLAR], np.float32)                   # NumPy float64 tables, float32 tracks
    loss, _, _ = sj.electron_length_loss(jax.random.key(4), tabs, mc, tabs["lnt0"], tabs["dlnt"], p,
                                         np.full(64, 0.5), jnp.zeros(64, jnp.int32), nb=8)
    assert loss.dtype == jnp.float32
