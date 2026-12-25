"""csg_jax.DeviceNestedNavigator's box fast path in next_boundary (box_fast=True, the default).

The fast path must give the general path's labels and distances bit for bit (box_fast=False), in float64 and float32
(the kernels compute in the positions' dtype): on random chords, on points on box faces, edges and corners and within
the 1e-10 mm containment margin of a face, along the box axes and grazing a face, for long, short (below the push)
and per-lane step limits, and for boxes placed rotated. The navigator's agreement with the host navigator is checked
by test_csg_nested (test_device_parity, test_device_float32), which runs the default, fast path.
"""
import itertools

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp                                                    # noqa: E402

import test_csg_nested as T                                                # noqa: E402
from hepsimkernels import csg, csg_jax                                     # noqa: E402

DTYPES = [np.float64, np.float32]
# boxes placed rotated (about x; the nest writer's rotation), with a rotated daughter, beside the test nest
TILTED = [
    ("Tilt", "Iron", ("box", 300, 200, 150), (0, 1800, -2500), (30, 0, 0), "Hall"),
    ("TiltIn", "Alu", ("box", 100, 80, 60), (50, -40, 20), (45, 0, 0), "Tilt"),
    ("TiltSeed", "Lead", ("box", 20, 20, 20), (0, 0, 0), None, "TiltIn"),
]


@pytest.fixture(scope="module")
def navs(tmp_path_factory):
    nav = csg.NestedNavigator.from_gdml(T.write(tmp_path_factory.mktemp("fast") / "n.gdml", T.NEST + TILTED),
                                        ("Hall",))
    return nav, csg_jax.DeviceNestedNavigator(nav), csg_jax.DeviceNestedNavigator(nav, box_fast=False)


def _bits(a):
    a = np.asarray(a)
    return a.view(np.int64 if a.dtype == np.float64 else np.int32)


_JIT = {}


def _jit(nav, push):
    """One jitted next_boundary per navigator and push (smax is passed per lane, so calls reuse the compilation)."""
    key = (id(nav), push)
    if key not in _JIT:
        _JIT[key] = jax.jit(lambda p, q, s: nav.next_boundary(p, q, s, push))
    return _JIT[key]


def _same(fast, general, x, u, smax, push=None):
    """Assert the two navigators' next_boundary give identical labels and distance bits."""
    smax = np.broadcast_to(np.asarray(smax, x.dtype), (len(x),))
    lf, df = _jit(fast, push)(x, u, smax)
    lg, dg = _jit(general, push)(x, u, smax)
    assert np.asarray(df).dtype == np.asarray(x).dtype
    bad = (np.asarray(lf) != np.asarray(lg)) | (_bits(df) != _bits(dg))
    assert not bad.any(), (np.flatnonzero(bad)[:10], np.asarray(lf)[bad][:5], np.asarray(lg)[bad][:5],
                           np.asarray(df)[bad][:5], np.asarray(dg)[bad][:5])
    return np.asarray(lf), np.asarray(df)


def _face_points(nav, margin):
    """(points [P, 3], directions [P, 3]) on every plain box: face centres, edge midpoints and corners, each also moved
    by +-margin along every local axis, with directions along the local axes (both signs), grazing (in a face's
    plane) and random."""
    rng = np.random.default_rng(3)
    pts, dirs = [], []
    for s, R, t, *_ in nav.volumes:
        if s.tag != "box":
            continue
        h = s.box[1]
        R = np.asarray(R, float)
        for c in itertools.product((-1, 0, 1), repeat=3):
            if c == (0, 0, 0):
                continue
            local = np.array(c) * h
            for k in range(3):
                for m in (-margin, 0.0, margin):
                    q = local.copy()
                    q[k] += m
                    for e in np.vstack([np.eye(3), -np.eye(3), np.array([[0, 1, 1], [1, 0, -1], [1, 1, 0]]) / np.sqrt(2),
                                        rng.normal(size=(2, 3))]):
                        pts.append(t + q @ R.T)
                        dirs.append(e / np.linalg.norm(e) @ R.T)
    return np.array(pts), np.array(dirs)


def test_sort_net_sorts():
    """Zero-one principle: a comparator network that sorts every 0/1 input sorts every input."""
    for n in range(1, 9):
        bits = np.array(list(itertools.product((0.0, 1.0), repeat=n)))
        out = np.stack([np.asarray(v) for v in csg_jax._sort_net([jnp.asarray(bits[:, i]) for i in range(n)])], 1)
        np.testing.assert_array_equal(out, np.sort(bits, axis=1))
    rng = np.random.default_rng(1)
    v = rng.normal(size=(1000, 6))
    v[:, 3] = v[:, 1]                                        # ties
    out = np.stack([np.asarray(a) for a in csg_jax._sort_net([jnp.asarray(v[:, i]) for i in range(6)])], 1)
    np.testing.assert_array_equal(out, np.sort(v, axis=1))


def test_box_faces(navs):
    nav, fast, _ = navs
    boxes = [i for i, (s, *_) in enumerate(nav.volumes) if s.tag == "box"]
    assert sorted(fast._fast) == boxes and len(boxes) == 11      # Hall is the envelope, Rack a transparent void
    for i in boxes:
        h = nav.volumes[i][0].box[1]
        faces = fast._fast[i]
        assert sorted((k, sg) for k, sg, *_ in faces) == [(k, sg) for k in range(3) for sg in (-1.0, 1.0)]
        for k, sg, off, tol in faces:
            assert off == h[k] and tol == h[k] + 1e-10
    # booleans of boxes and tubes keep the general path
    assert all(nav.volumes[i][0].tag != "box" for i in range(len(nav.volumes)) if i not in fast._fast)


@pytest.mark.parametrize("dt", DTYPES)
def test_random_chords_bit_for_bit(navs, dt):
    nav, fast, general = navs
    a, _ = T.random_chords(6000, 31)
    extra = np.random.default_rng(32).uniform([-600, 1300, -2900], [600, 2300, -2100], (2000, 3))   # tilted boxes
    x = np.vstack([a, extra]).astype(dt)
    u = T.unit(np.random.default_rng(33).normal(size=x.shape)).astype(dt)
    lab, dist = _same(fast, general, x, u, dt(300.0))
    assert np.mean(dist < 300.0) > 0.2 and len(np.unique(lab)) > 10
    _same(fast, general, x, u, dt(1e-13))                    # steps below the push: chord of max(4 push, CLASSIFY_MM)
    smax = np.random.default_rng(34).uniform(1e-6, 3000.0, len(x)).astype(dt)
    _same(fast, general, x, u, smax)
    _same(fast, general, x, u, dt(50.0), push=1.0)


@pytest.mark.parametrize("dt", DTYPES)
def test_faces_edges_corners_bit_for_bit(navs, dt):
    nav, fast, general = navs
    for margin in (1e-11, 1e-9, 1e-4 if dt == np.float32 else 1e-6):
        x, u = _face_points(nav, margin)
        lab, _ = _same(fast, general, x.astype(dt), u.astype(dt), dt(300.0))
        _same(fast, general, x.astype(dt), u.astype(dt), dt(1e-13))
    assert len(np.unique(lab)) > 10


@pytest.mark.parametrize("dt", DTYPES)
def test_zero_push_and_zero_direction_bit_for_bit(navs, dt):
    """push 0 (a root of -0.0 on a face is not snapped) and zero-length directions (every distance is then 0, so
    those calls compare the labels)."""
    nav, fast, general = navs
    x, u = _face_points(nav, 0.0)
    x, u = x.astype(dt), u.astype(dt)
    _same(fast, general, x, u, dt(300.0), push=0.0)
    _same(fast, general, x, np.zeros_like(u), dt(300.0))
    _same(fast, general, x, np.zeros_like(u), dt(300.0), push=0.0)


@pytest.mark.parametrize("dt", DTYPES)
def test_derivatives_match_away_from_ties(navs, dt):
    """d(distance)/d(position, direction, smax) on random chords, rotated boxes included: the general path's (no exact
    root ties there; compared to a tolerance, as the two paths' backward passes differ in their operations)."""
    nav, fast, general = navs
    a, _ = T.random_chords(2000, 41)
    extra = np.random.default_rng(43).uniform([-600, 1300, -2900], [600, 2300, -2100], (1000, 3))   # tilted boxes
    x = np.vstack([a, extra]).astype(dt)
    u = T.unit(np.random.default_rng(42).normal(size=x.shape)).astype(dt)
    smax = np.random.default_rng(44).uniform(1.0, 600.0, len(x)).astype(dt)

    def grads(n):
        return jax.jit(jax.grad(lambda p, q, s: jnp.sum(n.next_boundary(p, q, s)[1]), argnums=(0, 1, 2)))(x, u, smax)

    tol = dict(rtol=1e-12, atol=1e-12) if dt == np.float64 else dict(rtol=1e-5, atol=1e-5)
    for gf, gg in zip(grads(fast), grads(general)):
        np.testing.assert_allclose(np.asarray(gf), np.asarray(gg), **tol)


@pytest.mark.parametrize("dt", DTYPES)
def test_params_take_the_general_path(navs, dt):
    """With box parameters both navigators run the general path on the parameters given: moved and resized boxes give
    the same results from both, and differ from the geometry as read (a fast path on the solids' own planes would)."""
    nav, fast, general = navs
    x, u = _face_points(nav, 1e-9)
    x, u = x.astype(dt), u.astype(dt)
    p0 = fast.box_params()
    p = {"half": jnp.asarray(p0["half"]) * 1.02, "t": jnp.asarray(p0["t"]) + jnp.asarray([0.5, -0.25, 0.75])}
    lf, df = jax.jit(lambda a, b: fast.next_boundary(a, b, 300.0, params=p))(x, u)
    lg, dg = jax.jit(lambda a, b: general.next_boundary(a, b, 300.0, params=p))(x, u)
    np.testing.assert_array_equal(np.asarray(lf), np.asarray(lg))
    np.testing.assert_array_equal(_bits(df), _bits(dg))
    l0, d0 = jax.jit(lambda a, b: fast.next_boundary(a, b, 300.0))(x, u)
    assert np.mean((np.asarray(lf) != np.asarray(l0)) | (_bits(df) != _bits(d0))) > 0.1
