"""ehelix.axis_circle, to_z_uniform_bz, rk4_to_z and bisect_path against the exact helix (ehelix.helix), the JAX
twins against NumPy in float64 and float32, ehelix.field_stack's map order and eslab.slab_local's frames."""
import numpy as np
import pytest

from hepsimkernels import ehelix as H


def _states(n, seed=1):
    rng = np.random.default_rng(seed)
    x = np.c_[rng.uniform(-300, 300, n), rng.uniform(-300, 300, n), rng.uniform(-100, 100, n)]
    cth = rng.uniform(0.3, 0.95, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    u = np.c_[np.sqrt(1 - cth ** 2) * np.cos(phi), np.sqrt(1 - cth ** 2) * np.sin(phi), cth]
    p = rng.uniform(40, 110, n)
    return x, u, p


@pytest.mark.parametrize("bz,q", [(1.0, -1.0), (1.0, 1.0), (-0.7, -1.0)])
def test_axis_circle_bounds_the_helix_radius(bz, q):
    x, u, p = _states(400)
    axis = (25.0, -40.0)
    R, rc = H.axis_circle(x, u * p[:, None], axis, bz, q)
    np.testing.assert_allclose(R, np.hypot(u[:, 0], u[:, 1]) * p / (H.K * abs(bz)), rtol=1e-12)
    B = np.tile([0.0, 0.0, bz], (len(x), 1))
    turn = 2 * np.pi * R / np.hypot(u[:, 0], u[:, 1])                  # path length of one transverse turn
    half, _ = H.helix(x, u, p, q, B, 0.5 * turn)                        # the diametrically opposite point
    centre = 0.5 * (x[:, :2] + half[:, :2])
    np.testing.assert_allclose(rc, np.hypot(centre[:, 0] - axis[0], centre[:, 1] - axis[1]), rtol=1e-9, atol=1e-9)
    r = np.array([np.hypot(*(H.helix(x, u, p, q, B, f * turn)[0][:, :2] - np.array(axis)).T)
                  for f in np.linspace(0, 1, 721)])
    np.testing.assert_allclose(r.max(0), rc + R, rtol=1e-4)            # the farthest radius, sampled
    assert np.all(r.min(0) >= np.abs(rc - R) - 1e-9)                    # never inside the closest radius


@pytest.mark.parametrize("bz,q", [(1.0, -1.0), (-1.2, 1.0), (1e-14, -1.0)])
def test_to_z_uniform_bz_is_the_exact_helix(bz, q):
    x, u, p = _states(500, seed=2)
    zp = 900.0
    xn, un = H.to_z_uniform_bz(x, u, p, bz, zp, q)
    s = (zp - x[:, 2]) / u[:, 2]
    xr, ur = H.helix(x, u, p, q, np.tile([0.0, 0.0, bz], (len(x), 1)), s)
    np.testing.assert_allclose(xn, xr, atol=1e-8)
    np.testing.assert_allclose(un, ur, atol=1e-12)
    np.testing.assert_array_equal(xn[:, 2], zp)


def test_rk4_to_z_follows_the_exact_helix_and_its_flight_time():
    x, u, p = _states(300, seed=3)
    m = np.full(300, 105.6583755)
    q = np.where(np.arange(300) % 2, 1.0, -1.0)
    B = np.array([0.0, 0.0, 1.0])
    t0 = np.zeros(300)
    zt = 600.0
    # 0.25 mm steps: RK4's phase error ~ R Phi theta^4 / 120 stays < 1e-7 mm over the sampled ranges
    xn, pn, tn, back = H.rk4_to_z(B, x, u * p[:, None], t0, q, m, zt, step_mm=0.25)
    assert not back.any()
    s = (zt - x[:, 2]) / u[:, 2]
    xr, _ = H.helix(x, u, p, q, np.tile(B, (300, 1)), s)
    np.testing.assert_allclose(xn, xr, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(pn, axis=1), p, rtol=1e-8)
    beta = p / np.hypot(p, m)
    np.testing.assert_allclose(tn, s / (beta * H.C_MM_NS), rtol=1e-8)       # p_z constant in an axial field
    np.testing.assert_array_equal(t0, 0.0)                                     # inputs not modified
    # a callable field gives the same; p_z below the floor is reported and the lane keeps its z
    xc, _, _, _ = H.rk4_to_z(lambda xx: np.broadcast_to(B, xx.shape), x, u * p[:, None], t0, q, m, zt, step_mm=0.25)
    np.testing.assert_array_equal(xc, xn)
    pb = u * p[:, None]
    pb[0, 2] = 0.5
    _, _, _, back = H.rk4_to_z(B, x, pb, t0, q, m, zt)
    assert back[0] and not back[1:].any()
    with pytest.raises(ValueError):
        H.rk4_to_z(B, x, u * p[:, None], t0, q, m, -1000.0)


@pytest.mark.parametrize("dtype", (np.float64, np.float32), ids=lambda t: np.dtype(t).name)
def test_jax_twins_match_numpy(dtype):
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    from hepsimkernels import ehelix_jax as HJ
    x, u, p = _states(1000, seed=4)
    c = lambda a: jnp.asarray(a, dtype)
    R, rc = H.axis_circle(x, u * p[:, None], (-3.0, 7.0), 1.0, -1.0)
    Rj, rcj = HJ.axis_circle(c(x), c(u * p[:, None]), (-3.0, 7.0), 1.0, -1.0)
    xn, un = H.to_z_uniform_bz(x, u, p, 1.0, 500.0)
    xj, uj = jax.jit(lambda a, b, d: HJ.to_z_uniform_bz(a, b, d, 1.0, 500.0))(c(x), c(u), c(p))
    if dtype == np.float64:
        for g, r in ((Rj, R), (rcj, rc), (xj, xn), (uj, un)):
            np.testing.assert_allclose(np.asarray(g), r, rtol=1e-13, atol=1e-10)
    else:
        for g, r in ((Rj, R), (rcj, rc), (xj, xn), (uj, un)):
            assert np.asarray(g).dtype == np.float32
            np.testing.assert_allclose(np.asarray(g, float), r, rtol=1e-4, atol=0.05)


def test_bisect_path_finds_the_plane_crossing():
    x, u, p = _states(200, seed=5)
    B = np.tile([0.0, 0.0, 1.0], (200, 1))
    zp = 400.0
    s_true = (zp - x[:, 2]) / u[:, 2]
    s = H.bisect_path(x, u, p, -1.0, B, 1.5 * s_true, lambda xs: xs[:, 2] - zp)
    np.testing.assert_allclose(s, s_true, rtol=0, atol=1e-8)


def _write_map(path, lo, d, n, value):
    path.with_suffix(".header").write_text(
        "grid X0=%g Y0=%g Z0=%g nX=%d nY=%d nZ=%d dX=%g dY=%g dZ=%g\n" % (*lo, *n, *d))
    B = np.broadcast_to(np.asarray(value, float), (*n, 3)).copy()
    with open(path.with_suffix(".bin"), "wb") as f:
        np.array([0xDEADBEEF], np.uint32).tofile(f)
        B.tofile(f)
    return str(path.with_suffix(".header"))


def test_field_stack_first_map_wins(tmp_path):
    inner = _write_map(tmp_path / "inner", (-10.0, -10.0, -10.0), (5.0, 5.0, 5.0), (5, 5, 5), (0.0, 0.0, 2.0))
    outer = _write_map(tmp_path / "outer", (-100.0, -100.0, -100.0), (50.0, 50.0, 50.0), (5, 5, 5), (0.0, 1.0, 0.0))
    f = H.field_stack([inner, outer])
    x = np.array([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [500.0, 0.0, 0.0], [-10.0, -10.0, -10.0]])
    np.testing.assert_allclose(f(x), [[0, 0, 2], [0, 1, 0], [0, 0, 0], [0, 0, 2]])
    np.testing.assert_allclose(H.field_stack([outer, inner])(x)[0], [0, 1, 0])      # the order decides


def test_slab_local_frames():
    from hepsimkernels import eslab, materials as M
    n = 64
    rng = np.random.default_rng(6)
    x = rng.uniform(-50, 50, (n, 3))
    e1, e2, nn = np.tile([0.0, 1.0, 0.0], (n, 1)), np.tile([0.0, 0.0, 1.0], (n, 1)), np.tile([1.0, 0.0, 0.0], (n, 1))
    u = np.c_[np.full(n, 0.8), np.full(n, 0.6), np.zeros(n)]
    T = np.full(n, 50.0)

    def stub(rng_, mat, T_, d, L, tcut, kcut, Bl, z0, msc, positron):
        np.testing.assert_allclose(d, np.c_[np.full(n, 0.6), np.zeros(n), np.full(n, 0.8)])   # u in (e1, e2, n)
        np.testing.assert_allclose(Bl, np.tile([1.0, 0.0, 0.0], (n, 1)))                    # B = (0, 1, 0) global
        return T_ - 1.0, np.c_[np.zeros(n), np.zeros(n), np.full(n, L)], d, np.zeros(n, bool), np.full(n, L / 0.8)

    lT, xn, un, stop, path = eslab.slab_local(rng, M.ALUMINIUM, T, x, u, e1, e2, nn, 2.0, 0.1, 0.1,
                                              B=np.tile([0.0, 1.0, 0.0], (n, 1)), slab=stub)
    np.testing.assert_allclose(xn, x + 2.0 * nn)                 # exit face: thickness along the normal
    np.testing.assert_allclose(un, u, atol=1e-15)
    np.testing.assert_array_equal(lT, 49.0)
    assert not stop.any()
    # the default crossing is eslab.electron_slab in the frame: same seed, same result
    a = eslab.slab_local(np.random.default_rng(7), M.ALUMINIUM, T, x, u, e1, e2, nn, 2.0, 0.1, 0.1)
    d = np.stack([(u * e1).sum(1), (u * e2).sum(1), (u * nn).sum(1)], 1)
    r = eslab.electron_slab(np.random.default_rng(7), M.ALUMINIUM, T, d, 2.0, 0.1, 0.1, msc=True)
    np.testing.assert_array_equal(a[0], r.T)
    np.testing.assert_array_equal(a[4], r.path)
