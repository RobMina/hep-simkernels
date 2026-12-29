"""next_boundary counts a plane within push of x along its normal as at x (csg.NestedNavigator, and
csg_jax.DeviceNestedNavigator on both of its box paths), however grazing the direction.

A stepping loop whose positions are coarser than the nest's frame (a lattice cell's nest under detector coordinates)
can hold a point a fraction of an ulp from a volume face, its distance to the face along a grazing u a little above
push: a step that far moves the coordinate by less than an ulp, so before this rule the point never crossed and
crawled along the face one push per step (seen as stalled photons in dune-fastsim's cascade). Lanes started on the
faces of boxes whose sizes and placements round in either dtype step 600 mm in a frame shifted by 3000 mm, in
float64 and float32; the box fast path and the general path give the same labels and distance bits on these lanes,
and the host navigator the same labels and distances to 1e-12 (test_csg_nested.test_device_parity's tolerance).
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp                                                    # noqa: E402

import test_csg_nested as T                                                # noqa: E402
from hepsimkernels import csg, csg_jax                                     # noqa: E402

# half sizes and centres that are not round in either dtype, so the faces fall between the coarse frame's floats
SLABS = [
    ("Hall", "G4_Galactic", ("box", 1500, 1500, 1500), (0, 0, 0), None, None),
    ("Tank", "LAr", ("box", 700.3183, 612.4471, 655.0917), (12.3456789, -7.654321, 3.1415926), None, "Hall"),
    ("Tile", "G10", ("box", 211.77713, 33.331217, 290.40417), (-123.4567891, 101.010101, -55.5555557), None, "Tank"),
    ("Chip", "Lead", ("box", 17.3205081, 9.8696044, 21.0213), (40.4040404, 7.0710678, 11.2233445), None, "Tile"),
    ("Plank", "Iron", ("box", 300.141421, 120.271828, 41.7320508), (250.25125, -300.3003, 400.04), None, "Tank"),
]
OFF = np.array([3000.0, -3000.0, 3000.0])      # the stepping frame: positions there are X = p + OFF
DTYPES = [np.float64, np.float32]


@pytest.fixture(scope="module")
def navs(tmp_path_factory):
    nav = csg.NestedNavigator.from_gdml(T.write(tmp_path_factory.mktemp("snap") / "s.gdml", SLABS), ("Hall",))
    return nav, csg_jax.DeviceNestedNavigator(nav), csg_jax.DeviceNestedNavigator(nav, box_fast=False)


def _lanes(dtype, n_per_face=12):
    """(X [N, 3] in the stepping frame, rounded to dtype; u [N, 3]) on every face of the four boxes: the normal
    coordinate is the face rounded in the coarse frame (a fraction of an ulp off it), the others inside the face, and u
    grazes the face, crossing it outward or inward with a normal component 1e-6 to 1e-2."""
    rng = np.random.default_rng(29)
    centre = {"Hall": np.zeros(3)}
    X, U = [], []
    for name, _, (_, *half), c, _, parent in SLABS[1:]:
        half = np.asarray(half, float)
        c = centre[name] = centre[parent] + np.asarray(c, float)       # unrotated placements: centres add up
        for k in range(3):
            for sg in (-1.0, 1.0):
                p = c + rng.uniform(-0.9, 0.9, (n_per_face, 3)) * half
                p[:, k] = c[k] + sg * half[k]
                u = rng.normal(size=(n_per_face, 3))
                u[:, k] = rng.choice([-1.0, 1.0], n_per_face) * 10.0 ** rng.uniform(-6, -2, n_per_face)
                U.append(u / np.linalg.norm(u, axis=1, keepdims=True))
                X.append(p + OFF)
    return np.concatenate(X).astype(dtype), np.concatenate(U).astype(dtype)


def _push(X):
    """16 ulps of the stepping frame's positions (what a lattice passes its nest)."""
    return 16 * np.finfo(X.dtype).eps * np.maximum(1.0, np.max(np.abs(X), axis=1)).astype(X.dtype)


def _walk(next_boundary, X, U, travel=600.0, cap=400):
    """Step every lane to its next boundary (at most what is left) until it has gone travel mm; returns the steps
    taken. A lane that crawls never gets there."""
    left = np.full(len(X), travel, X.dtype)
    for it in range(cap):
        live = left > 0
        if not live.any():
            return it
        _, d = next_boundary(X - OFF.astype(X.dtype), U, np.where(live, left, 1.0).astype(X.dtype), _push(X))
        d = np.where(live, np.asarray(d), 0).astype(X.dtype)
        X = (X + U * d[:, None]).astype(X.dtype)
        left = (left - d).astype(X.dtype)
    raise AssertionError(f"{int(np.sum(left > 0))} of {len(X)} lanes still short of {travel} mm after {cap} steps")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fast", [True, False])
def test_grazing_lanes_cross_volume_faces(navs, dtype, fast):
    _, dev_fast, dev_general = navs
    nav = dev_fast if fast else dev_general
    jnb = jax.jit(lambda p, u, s, push: nav.next_boundary(p, u, s, push))
    X, U = _lanes(dtype)
    assert _walk(jnb, X, U) < 100


def test_grazing_lanes_host(navs):
    host, _, _ = navs
    X, U = _lanes(np.float64)
    assert _walk(host.next_boundary, X, U) < 100


@pytest.mark.parametrize("dtype", DTYPES)
def test_grazing_lanes_same_on_every_path(navs, dtype):
    host, dev_fast, dev_general = navs
    X, U = _lanes(dtype)
    p, s, push = X - OFF.astype(dtype), np.full(len(X), 50.0, dtype), _push(X)
    lf, df = (np.asarray(a) for a in jax.jit(lambda *a: dev_fast.next_boundary(*a))(p, U, s, push))
    lg, dg = (np.asarray(a) for a in jax.jit(lambda *a: dev_general.next_boundary(*a))(p, U, s, push))
    iv = np.int64 if dtype == np.float64 else np.int32
    assert np.array_equal(lf, lg) and np.array_equal(df.view(iv), dg.view(iv))
    if dtype == np.float64:
        lh, dh = host.next_boundary(p, U, s, push)
        assert np.array_equal(lh, lf)               # host vs device: labels, distances as test_device_parity
        np.testing.assert_allclose(dh, df, rtol=1e-12, atol=1e-9)
    # every lane takes the volume across its face: the step is longer than push (no crawl step)
    assert np.all(df > push)


@pytest.mark.parametrize("dtype", DTYPES)
def test_grid_and_box_params_take_the_rule(navs, dtype):
    """GridNestedNavigator (its own gathered-box loop) gives the full search's labels and distance bits on the grazing
    lanes (at the grid's step limit), and the general path with box parameters (chord_intervals' box branch) its
    labels and distances to a few ulps."""
    _, dev_fast, dev_general = navs
    g = csg_jax.GridNestedNavigator(dev_fast, 100.0)
    X, U = _lanes(dtype)
    p, s, push = X - OFF.astype(dtype), np.full(len(X), 50.0, dtype), _push(X)
    iv = np.int64 if dtype == np.float64 else np.int32

    limit = getattr(g, "reach", g.cell_exit)      # the grid's step limit (reach once #91 is in, else the cell exit)

    def ref(a, b, sm, pu):
        _, e = limit(a, b, pu)
        lab, d = dev_fast.next_boundary(a, b, jnp.maximum(jnp.minimum(sm, e), pu), pu)
        return lab, jnp.minimum(jnp.minimum(d, e), sm)

    lg, dg = (np.asarray(a) for a in jax.jit(lambda *a: g.next_boundary(*a))(p, U, s, push))
    lr, dr = (np.asarray(a) for a in jax.jit(ref)(p, U, s, push))
    assert np.array_equal(lg, lr) and np.array_equal(dg.view(iv), dr.view(iv))
    prm = dev_general.box_params()
    lp, dp = (np.asarray(a) for a in jax.jit(lambda *a: dev_general.next_boundary(*a, params=prm))(p, U, s, push))
    lq, dq = (np.asarray(a) for a in jax.jit(lambda *a: dev_general.next_boundary(*a))(p, U, s, push))
    assert np.array_equal(lp, lq)                  # a few ulps apart at most (XLA folds the parameters differently)
    np.testing.assert_allclose(dp, dq, rtol=0, atol=8 * np.finfo(dtype).eps * 4000)


def test_gaps_line_up_with_cuts(tmp_path):
    """Solid.gaps and csg_jax.gaps have cuts' columns for every solid kind of the test nest (boxes, tubes with and
    without phi planes, booleans), agree host and device, are inf on curved roots only, and equal the root along the
    plane's normal (a box face's root along its unit normal is its gap)."""
    nav = csg.NestedNavigator.from_gdml(T.write(tmp_path / "n.gdml"), ("Hall",))
    rng = np.random.default_rng(5)
    o = rng.uniform(-900, 900, (64, 3))
    for s, *_ in nav.volumes:
        gh, ch = s.gaps(o), s.cuts(o, rng.normal(size=(64, 3)))
        assert gh.shape == ch.shape, s.tag
        gd = np.asarray(csg_jax.gaps(s, jnp.asarray(o)))
        assert np.allclose(np.where(np.isfinite(gh), gh, 0), np.where(np.isfinite(gd), gd, 0), rtol=0, atol=1e-9)
        assert np.array_equal(np.isfinite(gh), np.isfinite(gd))
        if s.tag == "box":
            q = np.concatenate(s.planes)
            for j in range(len(q)):
                root = s.cuts(o, np.broadcast_to(q[j, :3], o.shape))[:, j]
                assert np.allclose(root, gh[:, j], rtol=1e-12, atol=1e-9)
        if s.tag == "tube":
            assert np.all(np.isinf(gh[:, 2:6])) and np.all(np.isfinite(gh[:, :2]))
            assert np.array_equal(gh[:, 1], s.cuts(o, np.broadcast_to([0.0, 0.0, 1.0], o.shape))[:, 1])
