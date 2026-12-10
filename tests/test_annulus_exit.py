"""Analytic checks of the straight-ray annular-slab exit (geometry.annulus_exit), NumPy reference and JAX twin; not
physical flux validation. The analytic cases run on both backends (JAX in float64); the twin is also compared with the
reference on random rays in float64 and float32 (float32 inputs, and the float32 device mode in a subprocess)."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hepsimkernels.geometry import annulus_exit as AE
from hepsimkernels.geometry.annulus_exit import INNER_HOLE, INVALID, OUTER_RIM, Z_MINUS, Z_PLUS

ROOT = Path(__file__).resolve().parent.parent


def _jax_exit(*args, **kwargs):
    jax = pytest.importorskip("jax")
    from hepsimkernels.geometry import annulus_exit_jax as AEJ
    arr = lambda a: np.asarray(a) if np.asarray(a).dtype == np.float32 else np.asarray(a, float)
    out = jax.jit(AEJ.foil_exit)(*map(arr, args), **{k: arr(v) for k, v in kwargs.items()})
    return {k: np.asarray(v) for k, v in out.items()}


@pytest.fixture(params=["numpy", "jax"])
def foil_exit(request):
    return AE.foil_exit if request.param == "numpy" else _jax_exit


@pytest.fixture
def exit_at(foil_exit):
    def run(p, d, **kwargs):
        params = dict(foil_z=0., foil_ht=2., foil_rin=1., foil_rout=5., axis_x=0.)
        params.update(kwargs)
        return foil_exit(p, d, **params)
    return run


def assert_exit(result, distance, position, face):
    assert np.all(result["valid"])
    np.testing.assert_allclose(result["distance"], distance, rtol=2e-14, atol=1e-14)
    np.testing.assert_allclose(result["position"], position, rtol=2e-14, atol=1e-14)
    np.testing.assert_array_equal(result["face"], face)
    np.testing.assert_allclose(np.linalg.norm(result["direction"], axis=-1), 1.)


def test_slab_faces_half_thickness_and_direction_normalization(exit_at):
    result = exit_at([[2., 0., 10.], [2., 0., 10.5]],
                     [[0., 0., 12.], [0., 0., -7.]], foil_z=10.)
    assert_exit(result, [2., 2.5], [[2., 0., 12.], [2., 0., 8.]], [Z_PLUS, Z_MINUS])
    np.testing.assert_array_equal(result["direction"], [[0., 0., 1.], [0., 0., -1.]])


def test_oblique_slab_distance_is_path_length(exit_at):
    result = exit_at([2., 0., 0.], [3., 0., 4.], foil_ht=1.)
    assert_exit(result, 1.25, [2.75, 0., 1.], Z_PLUS)
    np.testing.assert_allclose(result["direction"], [0.6, 0., 0.8])


def test_rim_and_hole_are_first_outward_boundaries(exit_at):
    result = exit_at([[2., 0., 0.], [2., 0., 0.], [0., 2., 0.]],
                     [[1., 0., 0.], [-1., 0., 0.], [0., -1., 0.]])
    assert_exit(result, [3., 1., 1.], [[5., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                [OUTER_RIM, INNER_HOLE, INNER_HOLE])


def test_nonzero_axis_and_broadcast_per_photon_parameters(exit_at, foil_exit):
    axis = np.array([[-3904.], [7.]])
    z = np.array([[10.], [-20.]])
    p = np.zeros((2, 3, 3))
    p[..., 0], p[..., 2] = axis + 2., z
    d = np.broadcast_to([0., 0., 1.], p.shape)
    ht = np.array([0.1, 0.2, 0.3])
    result = foil_exit(p, d, z, ht, np.ones((2, 1)), [4., 5., 6.], axis)
    expected = p.copy()
    expected[..., 2] += ht
    assert_exit(result, np.broadcast_to(ht, (2, 3)), expected, np.full((2, 3), Z_PLUS))
    assert_exit(exit_at([-3902., 0., 0.], [-1., 0., 0.], axis_x=-3904.),
                1., [-3903., 0., 0.], INNER_HOLE)


@pytest.mark.parametrize("p,d,distance,end,face", [
    ([2., 0., 2.], [0., 0., 1.], 0., [2., 0., 2.], Z_PLUS),
    ([2., 0., 2.], [0., 0., -1.], 4., [2., 0., -2.], Z_MINUS),
    ([2., 0., -2.], [0., 0., -1.], 0., [2., 0., -2.], Z_MINUS),
    ([2., 0., -2.], [0., 0., 1.], 4., [2., 0., 2.], Z_PLUS),
    ([5., 0., 0.], [1., 0., 0.], 0., [5., 0., 0.], OUTER_RIM),
    ([5., 0., 0.], [-1., 0., 0.], 4., [1., 0., 0.], INNER_HOLE),
    ([1., 0., 0.], [-1., 0., 0.], 0., [1., 0., 0.], INNER_HOLE),
    ([1., 0., 0.], [1., 0., 0.], 4., [5., 0., 0.], OUTER_RIM),
    ([2., 0., 2.], [1., 0., 0.], 3., [5., 0., 2.], OUTER_RIM),
    ([5., 0., 0.], [0., 0., 1.], 2., [5., 0., 2.], Z_PLUS),
])
def test_exact_surface_outward_inward_and_surface_parallel(p, d, distance, end, face, exit_at):
    assert_exit(exit_at(p, d), distance, end, face)


def test_tangency_does_not_enter_hole_but_leaves_outer_rim(exit_at):
    root = np.sqrt(24.)
    result = exit_at([[1., 0., 0.], [1., -2., 0.], [5., 0., 0.]],
                     [[0., 1., 0.], [0., 1., 0.], [0., 1., 0.]])
    assert_exit(result, [root, root + 2., 0.],
                [[1., root, 0.], [1., root, 0.], [5., 0., 0.]], [OUTER_RIM] * 3)


def test_near_tangent_hole_is_still_an_exit(exit_at):
    x = 1. - 1e-10
    y = -np.sqrt((1. - x) * (1. + x))
    result = exit_at([x, -2., 0.], [0., 1., 0.])
    assert result["valid"] and result["face"] == INNER_HOLE
    np.testing.assert_allclose(result["position"], [x, y, 0.], atol=1e-10)
    np.testing.assert_allclose(result["distance"], 2. + y, atol=1e-10)


def test_solid_disc_has_no_spurious_zero_radius_hole(exit_at):
    assert_exit(exit_at([2., 0., 0.], [-1., 0., 0.], foil_rin=0.),
                7., [-5., 0., 0.], OUTER_RIM)
    assert_exit(exit_at([0., 0., 0.], [1., 0., 0.], foil_rin=0.),
                5., [5., 0., 0.], OUTER_RIM)


def test_corner_ties_prefer_z_face(exit_at):
    assert_exit(exit_at([3., 0., 0.], [1., 0., 1.]),
                np.sqrt(8.), [5., 0., 2.], Z_PLUS)
    assert_exit(exit_at([5., 0., 2.], [1., 0., 1.]), 0., [5., 0., 2.], Z_PLUS)


def test_near_surface_roots_do_not_cancel(exit_at):
    near_outer, near_inner = np.nextafter(5., 0.), np.nextafter(1., 2.)
    result = exit_at([[near_outer, 0., 0.], [near_inner, 0., 0.]],
                     [[1., 0., 0.], [-1., 0., 0.]])
    np.testing.assert_allclose(result["distance"], [5. - near_outer, near_inner - 1.],
                               rtol=2e-14, atol=0.)
    np.testing.assert_array_equal(result["face"], [OUTER_RIM, INNER_HOLE])


@pytest.mark.parametrize("p,d,params", [
    ([0., 0., 0.], [1., 0., 0.], {}),  # hole birth
    ([6., 0., 0.], [-1., 0., 0.], {}),  # outside, even if it later enters
    ([2., 0., 3.], [0., 0., -1.], {}),
    ([2., 0., np.nextafter(2., 3.)], [0., 0., -1.], {}),
    ([np.nan, 0., 0.], [1., 0., 0.], {}),
    ([2., np.inf, 0.], [1., 0., 0.], {}),
    ([2., 0., 0.], [0., 0., 0.], {}),
    ([2., 0., 0.], [np.nan, 0., 1.], {}),
    ([2., 0., 0.], [np.inf, 0., 1.], {}),
    ([2., 0., 0.], [1., 0., 0.], {"foil_ht": 0.}),
    ([2., 0., 0.], [1., 0., 0.], {"foil_ht": -1.}),
    ([2., 0., 0.], [1., 0., 0.], {"foil_ht": np.inf}),
    ([2., 0., 0.], [1., 0., 0.], {"foil_rin": -1.}),
    ([2., 0., 0.], [1., 0., 0.], {"foil_rin": 5.}),
    ([2., 0., 0.], [1., 0., 0.], {"foil_rout": np.inf}),
    ([2., 0., 0.], [1., 0., 0.], {"foil_z": np.nan}),
    ([2., 0., 0.], [1., 0., 0.], {"axis_x": np.inf}),
    ([1e308, 0., 0.], [1., 0., 0.], {"axis_x": -1e308}),
])
def test_invalid_lanes_have_explicit_mask_and_nan_payload(p, d, params):
    full = dict(foil_z=0., foil_ht=2., foil_rin=1., foil_rout=5., axis_x=0.)
    full.update(params)
    with np.errstate(all="raise"):
        result = AE.foil_exit(p, d, **full)
    twin = _jax_exit(np.asarray(p, float), np.asarray(d, float), **full)
    assert not result["valid"] and not twin["valid"]
    assert twin["face"] == INVALID
    assert result["face"] == INVALID
    for name in ("distance", "position", "direction"):
        assert np.all(np.isnan(result[name]))


def test_invalid_lanes_do_not_poison_valid_lanes_or_modify_inputs():
    p = np.array([[2., 0., 0.], [np.nan, 0., 0.], [2., 0., 0.]])
    d = np.tile([0., 0., 1.], (3, 1))
    original = p.copy()
    with np.errstate(all="raise"):
        result = AE.foil_exit(p, d, 0., [2., 2., -1.], 1., 5., 0.)
    np.testing.assert_array_equal(result["valid"], [True, False, False])
    assert result["distance"][0] == 2.
    np.testing.assert_array_equal(p, original)
    np.testing.assert_array_equal(d, np.tile([0., 0., 1.], (3, 1)))


@pytest.mark.parametrize("magnitude", [1e-300, 1e300])
def test_finite_extreme_direction_scales(magnitude, exit_at):
    assert_exit(exit_at([2., 0., 0.], [0., 0., magnitude]), 2., [2., 0., 2.], Z_PLUS)


def test_empty_batches_and_bad_shapes():
    exit_at = lambda p, d, **kw: AE.foil_exit(p, d, **dict(dict(foil_z=0., foil_ht=2., foil_rin=1., foil_rout=5.), **kw))
    result = exit_at(np.empty((0, 3)), np.empty((0, 3)))
    assert result["distance"].shape == (0,)
    assert result["position"].shape == (0, 3)
    with pytest.raises(ValueError, match="identical"):
        exit_at(np.zeros((2, 3)), np.ones(3))
    with pytest.raises(ValueError, match="identical"):
        exit_at(np.zeros((2, 2)), np.ones((2, 2)))
    with pytest.raises(ValueError):
        exit_at(np.zeros((2, 3)), np.ones((2, 3)), foil_ht=np.ones(3))


def _rays(n, dtype, seed=3, axis=-3904., z=7.):
    """Random births inside an annulus (axis, z, half 0.2, radii 20..300) with isotropic directions."""
    rng = np.random.default_rng(seed)
    r = np.sqrt(rng.uniform(20.**2, 300.**2, n))
    phi = rng.uniform(0, 2 * np.pi, n)
    p = np.stack([axis + r * np.cos(phi), r * np.sin(phi), z + rng.uniform(-0.2, 0.2, n)], -1)
    cz = rng.uniform(-1, 1, n)
    a = rng.uniform(0, 2 * np.pi, n)
    s = np.sqrt(1 - cz * cz)
    d = np.stack([s * np.cos(a), s * np.sin(a), cz], -1)
    return p.astype(dtype), d.astype(dtype)


def test_twin_matches_reference_on_random_rays_float64():
    p, d = _rays(20000, np.float64)
    ref = AE.foil_exit(p, d, 7., 0.2, 20., 300., -3904.)
    got = _jax_exit(p, d, 7., 0.2, 20., 300., -3904.)
    assert got["distance"].dtype == np.float64
    np.testing.assert_array_equal(got["valid"], ref["valid"])
    np.testing.assert_array_equal(got["face"], ref["face"])
    np.testing.assert_allclose(got["distance"], ref["distance"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got["position"], ref["position"], rtol=1e-12, atol=1e-9)


def test_twin_float32_inputs_compute_in_float32():
    p, d = _rays(20000, np.float32, axis=0., z=0.)          # frame at the foil: float32 positions carry no offset
    ht = np.float32(0.2)
    ref = AE.foil_exit(p.astype(float), d.astype(float), 0., float(ht), 20., 300., 0.)
    got = _jax_exit(p, d, np.float32(0.), ht, np.float32(20.), np.float32(300.), np.float32(0.))
    assert got["distance"].dtype == np.float32
    same = got["face"] == ref["face"]
    assert same.mean() > 0.999                                     # faces differ only at float32 near-ties
    np.testing.assert_allclose(got["distance"][same], ref["distance"][same], rtol=1e-3, atol=1e-4)


FLOAT32 = """
import numpy as np, jax
from hepsimkernels import precision as dprec
from hepsimkernels.geometry import annulus_exit as AE, annulus_exit_jax as AEJ
assert dprec.SINGLE
rng = np.random.default_rng(4)
n = 5000
r = np.sqrt(rng.uniform(400., 90000., n)); phi = rng.uniform(0, 2 * np.pi, n)
p = np.stack([r * np.cos(phi), r * np.sin(phi), rng.uniform(-0.2, 0.2, n)], -1)
d = rng.normal(size=(n, 3))
got = dprec.jit(lambda p, d: AEJ.foil_exit(p, d, 0., 0.2, 20., 300.))(p, d)
assert got["distance"].dtype == np.float32, got["distance"].dtype
ref = AE.foil_exit(p.astype(np.float32).astype(float), d.astype(np.float32).astype(float), 0., float(np.float32(0.2)),
                   20., 300.)
same = np.asarray(got["face"]) == ref["face"]
assert same.mean() > 0.999, same.mean()
np.testing.assert_allclose(np.asarray(got["distance"], float)[same], ref["distance"][same], rtol=1e-3, atol=1e-4)
print("ok")
"""


def test_twin_in_float32_device_mode():
    pytest.importorskip("jax")
    env = dict(os.environ, HEPSIMK_DEVICE_FLOAT="float32", PYTHONPATH=os.pathsep.join(
        [str(ROOT), os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, "-c", FLOAT32], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]
