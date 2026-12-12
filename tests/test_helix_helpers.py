"""ehelix.axis_circle, to_z_uniform_bz and rk4_to_z against the exact helix (ehelix.helix), and the JAX twins against
NumPy in float64 and float32."""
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
    xn, pn, tn, back = H.rk4_to_z(B, x, u * p[:, None], t0, q, m, zt, step_mm=1.0)
    assert not back.any()
    s = (zt - x[:, 2]) / u[:, 2]
    xr, _ = H.helix(x, u, p, q, np.tile(B, (300, 1)), s)
    np.testing.assert_allclose(xn, xr, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(pn, axis=1), p, rtol=1e-9)
    beta = p / np.hypot(p, m)
    np.testing.assert_allclose(tn, s / (beta * H.C_MM_NS), rtol=1e-8)       # p_z constant in an axial field
    np.testing.assert_array_equal(t0, 0.0)                                     # inputs not modified
    # a callable field gives the same; p_z below the floor is reported and the lane keeps its z
    xc, _, _, _ = H.rk4_to_z(lambda xx: np.broadcast_to(B, xx.shape), x, u * p[:, None], t0, q, m, zt)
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
    jax.config.update("jax_enable_x64", True)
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
