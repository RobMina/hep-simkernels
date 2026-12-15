"""Axisymmetric toroidal field: field.ToroidalMap (NumPy) and its device twin field_jax.ToroidalMap.

Checks: the 1/r field of an ideal horn (exact under bilinear interpolation of r B_phi), direction and coverage, the
axis, the |B| bound, input checks, NumPy against the device in float64 and float32, the pytree (traced scale and
table without recompiling), gradients by central differences (position, scale, table; hepsimlib.testing.gradcheck),
and an RK4 step through ehelix_jax with the map as the field. An interpolation kernel: no Geant4 comparison here (a
map's values are the caller's, e.g. read from a Geant4 field scan)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
jax = pytest.importorskip("jax")
import jax.numpy as jnp                                                    # noqa: E402

from hepsimlib.testing import gradcheck as GC                              # noqa: E402

from hepsimkernels import ehelix as H, ehelix_jax as HJ, field as F, field_jax as FJ   # noqa: E402

jax.config.update("jax_enable_x64", True)

DTYPES = [pytest.param(np.float64, id="float64"), pytest.param(np.float32, id="float32")]
I_A = 200e3                                  # 200 kA horn
Z_LO, Z_HI, R_IN, R_OUT = 0.0, 2000.0, 20.0, 300.0
IDEAL = F.ideal_toroid(Z_LO, Z_HI, R_IN, R_OUT, I_A, dz=10.0, dr=0.5)


def smooth_map(seed=0):
    """(z, r, rb) of a smooth horn-like map with a non-uniform r grid: rb rises from 0 on the axis through an inner
    conductor, is flat in the neck and falls through the outer conductor, modulated in z, plus small noise so the
    interpolation is not exact."""
    z = -100.0 + 12.5 * np.arange(161)
    r = np.r_[np.linspace(0.0, 40.0, 41), np.linspace(41.5, 400.0, 120)]
    zz, rr = z[:, None], r[None]
    prof = np.clip(rr / 30.0, 0, 1) ** 2 * np.clip((380.0 - rr) / 60.0, 0, 1)
    env = 0.5 * (1 + np.tanh((zz - 100.0) / 80.0)) * 0.5 * (1 - np.tanh((zz - 1700.0) / 80.0))
    rb = F.MU0_2PI * I_A * prof * env
    rb += 1e-3 * F.MU0_2PI * I_A * np.random.default_rng(seed).normal(size=rb.shape) * (rr > 0)
    return z, r, rb


SMOOTH = smooth_map()


def _cyl(n, rng, r_max, z_lo, z_hi):
    r = r_max * np.sqrt(rng.uniform(0, 1, n))
    phi = rng.uniform(0, 2 * np.pi, n)
    return np.stack([r * np.cos(phi), r * np.sin(phi), rng.uniform(z_lo, z_hi, n)], 1)


# --------------------------------------------------------------------------------------------- physics and edges

@pytest.mark.parametrize("dev", [False, True], ids=["numpy", "device"])
def test_ideal_horn_is_mu0_i_over_2pi_r(dev):
    m = F.ToroidalMap(*IDEAL, scale=-1.0)
    rng = np.random.default_rng(1)
    x = _cyl(20000, rng, 700.0, -100.0, 2100.0)
    b, ok = (m.device().evaluate(jnp.asarray(x)) if dev else m.evaluate(x))
    b, ok = np.asarray(b), np.asarray(ok)
    r = np.hypot(x[:, 0], x[:, 1])
    assert np.array_equal(ok, (x[:, 2] >= IDEAL[0][0]) & (x[:, 2] <= IDEAL[0][-1]) & (r <= IDEAL[1][-1]))
    # away from the conductor and end cells the interpolated r B is the constant, so B_phi = mu0 I / (2 pi r)
    neck = (r > R_IN + 1) & (r < R_OUT - 1) & (x[:, 2] > Z_LO + 10) & (x[:, 2] < Z_HI - 10)
    phi_hat = np.stack([-x[:, 1], x[:, 0], 0 * r], 1) / np.where(r > 0, r, 1)[:, None]
    bphi = (b * phi_hat).sum(1)
    np.testing.assert_allclose(bphi[neck], -F.MU0_2PI * I_A / r[neck], rtol=1e-12)
    np.testing.assert_allclose(b[neck], bphi[neck, None] * phi_hat[neck], rtol=1e-12, atol=1e-15)
    out = (r < R_IN - 1) | (r > R_OUT + 1) | (x[:, 2] < Z_LO - 10) | (x[:, 2] > Z_HI + 10)
    assert np.all(b[out] == 0)
    # radial and axial components vanish everywhere
    assert np.all(b[:, 2] == 0)
    np.testing.assert_allclose((b[:, :2] * x[:, :2]).sum(1), 0, atol=1e-9)


def test_ampere_loop_and_polarity():
    """The circulation of B around the axis at radius r is 2 pi scale rb(r, z) (Ampere), with the sign of the scale."""
    m = F.ToroidalMap(*SMOOTH, scale=0.75)
    phi = np.linspace(0, 2 * np.pi, 4097)[:-1]
    for r, z in ((25.0, 900.0), (150.0, 300.0), (370.0, 1650.0)):
        x = np.stack([r * np.cos(phi), r * np.sin(phi), np.full_like(phi, z)], 1)
        b = m(x)
        dl = np.stack([-np.sin(phi), np.cos(phi), 0 * phi], 1) * r * (2 * np.pi / phi.size)
        circ = (b * dl).sum()
        rb_here = m(np.array([[r, 0.0, z]]))[0, 1] * r / 0.75
        np.testing.assert_allclose(circ, 2 * np.pi * 0.75 * rb_here, rtol=1e-12)
        np.testing.assert_allclose(F.ToroidalMap(*SMOOTH, scale=-0.75)(x), -b, rtol=0, atol=0)


def test_axis_closed_faces_and_safety():
    z, r, rb = SMOOTH
    m = F.ToroidalMap(z, r, rb)
    d = m.device()
    x = np.array([[0.0, 0.0, 500.0],                   # on the axis
                  [r[-1], 0.0, z[-1]],                  # closed upper corner
                  [0.0, r[-1], z[0]],                   # closed lower z face at the outer radius
                  [r[-1] + 1e-6, 0.0, 500.0],           # just outside radially
                  [1.0, 1.0, z[-1] + 1e-6]])            # just past the end
    b, ok = m.evaluate(x)
    assert ok.tolist() == [True, True, True, False, False]
    assert np.all(b[0] == 0) and np.all(b[3:] == 0)
    bd, okd = d.evaluate(jnp.asarray(x))
    assert np.asarray(okd).tolist() == ok.tolist()
    np.testing.assert_allclose(np.asarray(bd), b, rtol=1e-14, atol=1e-300)
    s = m.safety(np.array([[0.0, 0.0, 500.0], [100.0, 0.0, z[0] + 3.0], [r[-1] - 2.0, 0.0, 500.0],
                           [r[-1] + 5.0, 0.0, 500.0]]))
    np.testing.assert_allclose(s[:3], [r[-1], 3.0, 2.0], rtol=1e-12)
    assert s[3] == 0 and np.all(s[:3] < [r[-1], 3.0, 2.0])
    inner = F.ToroidalMap(z, r[10:], rb[:, 10:])        # a map that starts off the axis does not cover it
    assert not inner.evaluate(x[:1])[1][0]
    np.testing.assert_allclose(inner.safety(np.array([[r[10] + 4.0, 0.0, 500.0]])), 4.0, rtol=1e-12)


def test_field_bound():
    m = F.ToroidalMap(*SMOOTH, scale=-1.3)
    rng = np.random.default_rng(2)
    x = _cyl(200000, rng, 400.0, -100.0, 1900.0)
    x[:2000] = _cyl(2000, rng, 2.0, -100.0, 1900.0)    # near the axis
    bmag = np.linalg.norm(m(x), axis=1)
    assert np.all(bmag <= m.max_field_t) and bmag.max() > 0.9 * m.max_field_t
    assert m.max_field_t == pytest.approx(1.3 * m.max_field_unscaled_t)
    assert m.device().max_field_t == m.max_field_t
    z, r, rb = SMOOTH
    bad = rb.copy()
    bad[5, 0] = 1.0                                     # field on the axis: unbounded near it
    assert F.ToroidalMap(z, r, bad).max_field_t == np.inf
    ideal = F.ToroidalMap(*IDEAL)
    assert ideal.max_field_unscaled_t == pytest.approx(F.MU0_2PI * I_A / (R_IN + 0.5), rel=1e-11)


def test_input_checks():
    z, r, rb = SMOOTH
    bad_z = z.copy()
    bad_z[3] += 1.0
    for args in ((bad_z, r, rb), (z, r[::-1], rb), (z, r - 1.0, rb), (z, r, rb[:, :-1]), (z[:1], r, rb[:1]),
                 (z, r, np.where(rb > 0, np.nan, rb))):
        with pytest.raises(ValueError):
            F.ToroidalMap(*args)
        with pytest.raises(ValueError):
            FJ.ToroidalMap(*args)
    with pytest.raises(ValueError):
        F.ToroidalMap(z, r, rb, scale=np.inf)
    with pytest.raises(ValueError):
        FJ.ToroidalMap(z, r, rb, scale=np.nan)
    with pytest.raises(ValueError):
        F.ToroidalMap(z, r, rb).evaluate(np.zeros((3, 2)))
    with pytest.raises(TypeError):
        FJ.ToroidalMap.from_g4bl([])


# --------------------------------------------------------------------------------------------- device twin

@pytest.mark.parametrize("dtype", DTYPES)
def test_device_twin_matches_numpy(dtype):
    m = F.ToroidalMap(*SMOOTH, scale=0.9)
    d = m.device(dtype)
    rng = np.random.default_rng(4)
    x = _cyl(50000, rng, 450.0, -150.0, 2000.0)
    x[:20] = 0.0                                        # the axis
    x[:20, 2] = np.linspace(-150, 2000, 20)
    x[20:40, 0] = SMOOTH[1][rng.integers(0, SMOOTH[1].size, 20)]   # on r nodes
    x[20:40, 1] = 0.0
    x[40:60, 2] = SMOOTH[0][rng.integers(0, SMOOTH[0].size, 20)]   # on z nodes
    b, ok = m.evaluate(x)
    bd, okd = jax.jit(lambda m, x: m.evaluate(x))(d, jnp.asarray(x, dtype))
    assert bd.dtype == np.dtype(dtype) and d.scale.dtype == np.dtype(dtype) and d.r.dtype == np.dtype(dtype)
    if dtype == np.float64:
        assert np.array_equal(np.asarray(okd), ok)
        np.testing.assert_allclose(np.asarray(bd), b, rtol=1e-13, atol=1e-13 * m.max_field_t)
    else:
        # float32 positions can flip coverage on the closed faces only; compare where both agree
        same = np.asarray(okd) == ok
        assert same.mean() > 0.9999
        np.testing.assert_allclose(np.asarray(bd)[same], b[same], rtol=2e-4, atol=2e-5 * m.max_field_t)


def test_float32_table_in_float64_map():
    """with_grid with a float32 table casts the scale and the coordinates too: the map evaluates in float32."""
    d = FJ.ToroidalMap(*SMOOTH, 0.9)
    m32 = d.with_grid(d.grid.astype(np.float32))
    assert all(getattr(m32, k).dtype == np.float32 for k in ("grid", "scale", "r", "z0", "dz", "zhi"))
    x = jnp.asarray(INTERIOR, np.float32)
    assert m32(x).dtype == np.float32
    np.testing.assert_allclose(np.asarray(m32(x)), np.asarray(d(jnp.asarray(INTERIOR))), rtol=1e-5, atol=1e-6)


def test_pytree_and_no_recompilation():
    d = FJ.ToroidalMap(*SMOOTH, scale=0.9)
    leaves, tdef = jax.tree_util.tree_flatten(d)
    assert len(leaves) == 6 and leaves[0] is d.grid and leaves[1] is d.scale
    back = jax.tree_util.tree_unflatten(tdef, leaves)
    assert type(back) is FJ.ToroidalMap and back.max_field_t == d.max_field_t
    x = jnp.asarray(_cyl(1000, np.random.default_rng(5), 420.0, -120.0, 2000.0))
    traces = []

    @jax.jit
    def f(m, s, g, x):
        traces.append(1)
        return m.with_grid(g).with_scale(s).evaluate(x)[0]

    g2 = d.grid * 1.1
    for s, g in ((0.9, d.grid), (-0.4, d.grid), (1.7, g2)):
        np.testing.assert_allclose(f(d, s, g, x), d.with_grid(g).with_scale(s)(x), rtol=1e-13, atol=1e-15)
    assert len(traces) == 1
    assert d.with_scale(-2.0).max_field_t == pytest.approx(2.0 * d.max_field_unscaled_t)
    np.testing.assert_allclose(d.with_scale(-2.0)(x), -2.0 / 0.9 * d(x), rtol=1e-13, atol=1e-15)


def test_vmap_and_eval_shape():
    """The map as an unbatched argument of vmap (its tree is rebuilt from placeholders and flattened again), batched
    over the scale, and through eval_shape: all leaves survive."""
    d = FJ.ToroidalMap(*SMOOTH, scale=0.9)
    xs = jnp.asarray(_cyl(48, np.random.default_rng(9), 420.0, -120.0, 2000.0)).reshape(4, 12, 3)
    out = jax.vmap(lambda m, x: m(x), in_axes=(None, 0))(d, xs)
    np.testing.assert_allclose(out, d(xs.reshape(-1, 3)).reshape(4, 12, 3), rtol=1e-14, atol=1e-15)
    scales = jnp.asarray([0.5, -1.0, 2.0])
    per = jax.vmap(lambda s: d.with_scale(s)(xs[0]))(scales)
    np.testing.assert_allclose(per, scales[:, None, None] / 0.9 * d(xs[0])[None], rtol=1e-13, atol=1e-15)
    shape = jax.eval_shape(lambda m, x: m.evaluate(x), d, xs[0])
    assert shape[0].shape == (12, 3) and shape[1].shape == (12,)
    assert len(jax.tree_util.tree_leaves(jax.eval_shape(lambda m: m, d))) == 6


def test_ehelix_rk4_in_the_horn():
    """One RK4 step in the ideal horn through ehelix_jax (the map as an evaluate() field) agrees with the NumPy RK4 step
    in field.ToroidalMap, and |u| stays 1 to RK4 accuracy."""
    m = F.ToroidalMap(*IDEAL, scale=1.0)
    rng = np.random.default_rng(6)
    n = 64
    x = _cyl(n, rng, 200.0, 200.0, 1500.0)
    x[:, :2] *= np.maximum(1, 60.0 / np.hypot(x[:, 0], x[:, 1]))[:, None]   # stay outside the inner conductor
    u = np.c_[rng.normal(0, 0.05, (n, 2)), np.ones(n)]
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    p = rng.uniform(2e3, 2e4, n)                                    # MeV/c
    kq = H.K * 1.0 / p
    h = np.full(n, 5.0)
    xe, ue, ok = HJ.rk4(m.device(), jnp.asarray(x), jnp.asarray(u), jnp.asarray(kq), jnp.asarray(h))
    assert bool(np.all(np.asarray(ok)))
    xn, un = H.rk4(x, u, p, 1.0, m, h)
    np.testing.assert_allclose(np.asarray(xe), xn, rtol=0, atol=1e-9)
    np.testing.assert_allclose(np.asarray(ue), un, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(np.asarray(ue), axis=1), 1, atol=1e-9)
    # the bend is toward or away from the axis (B is azimuthal, u nearly along z): no azimuthal kick
    du = np.asarray(ue) - u
    rhat = x[:, :2] / np.hypot(x[:, 0], x[:, 1])[:, None]
    assert np.all(np.abs((du[:, :2] * rhat).sum(1)) > 10 * np.abs(du[:, 0] * rhat[:, 1] - du[:, 1] * rhat[:, 0]))


# --------------------------------------------------------------------------------------------- gradients

def _at_cell_centres():
    """Three points at the centres of SMOOTH's (r, z) cells (fine r cells near the axis, coarse ones further out), so
    the central differences (float32 step ~5e-3 mm in the offset) stay inside one bilinear cell."""
    z, r, _ = SMOOTH
    pts = []
    for ir, iz, phi in ((25 + 41, 64, -1.03), (15, 104, 2.5), (75 + 41, 44, 0.97)):
        rc, zc = 0.5 * (r[ir] + r[ir + 1]), 0.5 * (z[iz] + z[iz + 1])
        pts.append([rc * np.cos(phi), rc * np.sin(phi), zc])
    return np.array(pts)


INTERIOR = _at_cell_centres()


def _gc(f, x, dtype, jacobian=False, **kw):
    f = jax.jit(f)
    x = np.asarray(x, dtype)
    rep = (GC.check_jacobian if jacobian else GC.check_gradient)(f, x, **kw)
    assert f(jnp.asarray(x)).dtype == np.dtype(dtype)
    rep.assert_ok()
    return rep


@pytest.mark.parametrize("dtype", DTYPES)
def test_gradient_in_position(dtype):
    """In an offset from the cell-centre points (the difference step scales with max(1, |x|), so differentiating in
    the absolute position would step across cells)."""
    d = FJ.ToroidalMap(*SMOOTH, 0.9, dtype)
    base = jnp.asarray(INTERIOR, dtype)
    _gc(lambda v: d(base + v.reshape(3, 3)).ravel(), np.zeros(9), dtype, jacobian=True)


@pytest.mark.parametrize("dtype", DTYPES)
def test_gradient_in_scale_and_table(dtype):
    d = FJ.ToroidalMap(*SMOOTH, 0.9, dtype)
    x = jnp.asarray(INTERIOR, dtype)
    w = jnp.asarray(np.random.default_rng(7).normal(size=(3, 3)), dtype)
    _gc(lambda v: jnp.sum(w * d.with_scale(v[0]).evaluate(x)[0]), [0.9], dtype)
    # the table: d B / d grid is exact (B is linear in it); check along the corners the points read and a random
    # direction, and that it vanishes off them
    g = jax.grad(lambda gr: jnp.sum(w * d.with_grid(gr)(x)))(d.grid)
    assert g.dtype == np.dtype(dtype) and int(jnp.sum(g != 0)) <= 12
    rng = np.random.default_rng(8)
    dirs = rng.normal(size=(4, d.grid.size)) * (np.asarray(g) != 0).ravel()
    _gc(lambda v: jnp.sum(w * d.with_grid(v.reshape(d.grid.shape))(x)), np.asarray(d.grid).ravel(), dtype,
        directions=dirs)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("which", ["ideal", "smooth"])
def test_gradient_finite_next_to_the_axis(dtype, which):
    """Positions a hair off the axis (below and above axis_r2) and on it: finite field and finite Jacobian in the
    position, the scale and the table (the masked 1 / r^2 must not give 0 x inf)."""
    d = FJ.ToroidalMap(*(IDEAL if which == "ideal" else SMOOTH), 0.9, dtype)
    x = jnp.asarray([[0.0, 0.0, 700.0], [1e-12, 0.0, 700.0], [0.0, -3e-10, 900.0], [2e-8, 1e-8, 1100.0],
                     [1e-3, 0.0, 700.0]], dtype)
    b = d(x)
    jx = jax.jacfwd(lambda v: d(v))(x)
    jr = jax.jacrev(lambda v: d(v).sum())(x)
    js = jax.grad(lambda s: d.with_scale(s)(x).sum())(jnp.asarray(0.9, dtype))
    jg = jax.grad(lambda g: d.with_grid(g)(x).sum())(d.grid)
    for a in (b, jx, jr, js, jg):
        assert bool(jnp.all(jnp.isfinite(a))), which
    assert np.all(np.asarray(b[0]) == 0)
