"""csg_jax.GridNestedNavigator: a uniform grid of candidate lists over a nest of boxes.

Its next_boundary must give the full search's labels and distances bit for bit (float64 and float32) when the full
search gets the step limit the grid uses (max(cell exit, margin - 2 push), reach), on random chords, on box faces, edges
and corners, on grid faces, edges and corners (along, against and across them), for rotated boxes, touching siblings and
a thin foil; locate must give the full locate's labels. A stepping loop through the nest must give the full stepping's
path length per label (the grid only adds stops) and never stall, also when the caller steps in a frame with coarser
float ulps than the grid's. Derivatives follow the full search's.
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp                                                    # noqa: E402

import test_csg_nested as T                                                # noqa: E402
from hepsimkernels import csg, csg_jax                                     # noqa: E402

DTYPES = [np.float64, np.float32]
BOXES = [
    ("Hall", "G4_Galactic", ("box", 4000, 4000, 4000), (0, 0, 0), None, None),
    ("Cryo", "Steel", ("box", 1000, 1000, 1500), tuple(T.CRYO_C), None, "Hall"),
    ("Gap", "G4_Galactic", ("box", 970, 970, 1470), (0, 0, 0), None, "Cryo"),
    ("Cage", "G10", ("box", 940, 940, 1440), (0, 0, 0), None, "Gap"),
    ("Argon", "LAr", ("box", 920, 920, 1420), (0, 0, 0), None, "Cage"),
    ("Cell", "Alu", ("box", 100, 100, 100), (-300, -400, 800), None, "Argon"),
    ("Seed", "Iron", ("box", 30, 30, 30), (20, 0, 0), None, "Cell"),
    ("Foil", "Copper", ("box", 400, 400, 0.05), (0, 0, 1000), None, "Argon"),
] + [(f"Tile{i}", "G10", ("box", 50, 200, 10), (-500 + 100 * i, 200, -800), None, "Argon") for i in range(6)] + [
    ("Tilt", "Iron", ("box", 300, 200, 150), (0, 1800, -2500), (30, 0, 0), "Hall"),
    ("TiltIn", "Alu", ("box", 100, 80, 60), (50, -40, 20), (45, 0, 0), "Tilt"),
    ("TiltSeed", "Lead", ("box", 20, 20, 20), (0, 0, 0), None, "TiltIn"),
    ("Rack", "G4_AIR", ("box", 300, 300, 300), (0, 0, 2800), None, "Hall"),
    ("Crate", "Alu", ("box", 200, 200, 200), (0, 50, 0), None, "Rack"),
    ("Floor", "Concrete", ("box", 3900, 300, 3900), (0, -3500, 0), None, "Hall"),
]
CELLS = [100.0, 250.0, (100.0, 333.3, 77.7)]


@pytest.fixture(scope="module")
def nest(tmp_path_factory):
    nav = csg.NestedNavigator.from_gdml(T.write(tmp_path_factory.mktemp("grid") / "b.gdml", BOXES), ("Hall",))
    return nav, csg_jax.DeviceNestedNavigator(nav)


@pytest.fixture(scope="module", params=range(len(CELLS) + 1), ids=["c100", "c250", "aniso", "crop"])
def grid(nest, request):
    if request.param < len(CELLS):
        # the anisotropic grid with a 12 mm margin: steps up to ~12 mm are never cut at its faces
        return nest[1], csg_jax.GridNestedNavigator(nest[1], CELLS[request.param], margin=12.0 if request.param == 2
                                                    else 0.1)
    # a grid over the middle of the nest only: boxes outside it are listed in its boundary cells
    whole = csg_jax.GridNestedNavigator(nest[1], 150.0)
    lo, hi = whole.lo, whole.lo + whole.cell * whole.shape
    return nest[1], csg_jax.GridNestedNavigator(nest[1], 150.0, lo=lo + 0.3 * (hi - lo), hi=hi - 0.3 * (hi - lo))


def _bits(a):
    a = np.asarray(a)
    return a.view(np.int64 if a.dtype == np.float64 else np.int32)


def _push(x):
    return 16 * np.finfo(x.dtype).eps * np.maximum(1.0, np.max(np.abs(x), axis=1))


_JIT = {}


def _fns(full, g):
    """Jitted grid and reference next_boundary per grid (smax and push per lane: one compilation per shape)."""
    if id(g) not in _JIT:
        def ref(a, b, s, p):
            _, e = g.reach(a, b, p)
            lab, d = full.next_boundary(a, b, jnp.maximum(jnp.minimum(s, e), p), p)
            return lab, jnp.minimum(jnp.minimum(d, e), s)

        _JIT[id(g)] = (jax.jit(lambda a, b, s, p: g.next_boundary(a, b, s, p)), jax.jit(ref))
    return _JIT[id(g)]


def _same(full, g, x, u, smax):
    """grid.next_boundary against the full search with the grid's step limit: identical labels and distance bits."""
    push = _push(x).astype(x.dtype)
    smax = np.broadcast_to(np.asarray(smax, x.dtype), (len(x),))
    fg, fr = _fns(full, g)
    lab, dist = fg(x, u, smax, push)
    lr, dr = fr(x, u, smax, push)
    assert np.asarray(dist).dtype == x.dtype
    bad = (np.asarray(lab) != np.asarray(lr)) | (_bits(dist) != _bits(dr))
    assert not bad.any(), (np.flatnonzero(bad)[:10], np.asarray(lab)[bad][:5], np.asarray(lr)[bad][:5],
                           np.asarray(dist)[bad][:5], np.asarray(dr)[bad][:5])
    return np.asarray(lab), np.asarray(dist)


def _random(n, seed, g):
    rng = np.random.default_rng(seed)
    a, _ = T.random_chords(n // 2, seed)
    b = rng.uniform(g.lo, g.lo + g.cell * g.shape, (n - n // 2, 3))
    x = np.vstack([a[:, :3], b])
    return x, T.unit(rng.normal(size=x.shape))


def _grid_face_points(g, n, seed):
    """Points with one, two or three coordinates on grid planes, with directions along, against and across them."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(g.lo, g.lo + g.cell * g.shape, (n, 3))
    on = rng.random((n, 3)) < np.array([0.6, 0.4, 0.3])
    j = rng.integers(0, g.shape + 1, (n, 3))
    x = np.where(on, g.lo + j * g.cell, x)
    u = T.unit(rng.normal(size=(n, 3)))
    kind = rng.integers(0, 4, n)
    u = np.where((kind == 1)[:, None] & on, 0.0, u)                                # in the plane (grazing)
    axis = np.eye(3)[rng.integers(0, 3, n)] * rng.choice([-1.0, 1.0], (n, 1))
    u = np.where((kind == 2)[:, None], axis, u)                                    # along an axis
    u = T.unit(np.where(np.all(u == 0, axis=1)[:, None], 1.0, u))
    return x, u


def test_lists_hold_every_overlapping_box_and_its_ancestors(grid):
    full, g = grid
    v = len(full.volumes)
    assert 1 <= g.k <= v and g.table.shape == (int(np.prod(g.shape)), g.k)
    idx = np.indices(tuple(g.shape)).reshape(3, -1).T
    clo, chi = g.lo + idx * g.cell, g.lo + (idx + 1) * g.cell
    edge_lo, edge_hi = idx == 0, idx == g.shape - 1                      # boundary cells extend outward
    clo, chi = np.where(edge_lo, -np.inf, clo), np.where(edge_hi, np.inf, chi)
    listed = np.zeros((len(idx), v + 1), bool)
    listed[np.arange(len(idx))[:, None], g.table] = True
    for i, (s, R, t, lo, hi) in enumerate(full.volumes):
        blo, bhi = csg._box_corners(np.asarray(lo, float), np.asarray(hi, float), np.asarray(R, float),
                                    np.asarray(t, float))
        meets = np.all(blo - g.margin <= chi, axis=1) & np.all(bhi + g.margin >= clo, axis=1)
        assert np.all(listed[meets, i]), i
        p = int(full.parent[i])
        if p >= 0:
            assert np.all(listed[listed[:, i], p]), (i, p)
    t = g.table
    assert np.all((np.diff(t, axis=1) > 0) | (t[:, 1:] == v))           # nest order, padding last
    if np.all(g.shape >= 3) and np.all(g.lo <= np.min([csg._box_corners(np.asarray(lo, float), np.asarray(hi, float),
                                         np.asarray(R, float), np.asarray(t, float))[0]
                                         for _, R, t, lo, hi in full.volumes], axis=0)):
        assert g.k < v                                                    # a grid over the whole nest prunes it


@pytest.mark.parametrize("dt", DTYPES)
def test_next_boundary_bit_for_bit(grid, dt):
    """Random chords, box faces, edges and corners (on them and 1e-9 / 1e-6 mm off; 1e-4 in float32), grid faces,
    edges and corners: one array, with a long, a below-push and a per-lane step limit."""
    full, g = grid
    import test_csg_box_fast as B
    x, u = _random(4000, 51, g)
    xs, us = [x], [u]
    for margin in (1e-9, 1e-4 if dt == np.float32 else 1e-6):
        a, b = B._face_points(full, margin)
        xs.append(a)
        us.append(b)
    a, b = _grid_face_points(g, 4000, 53)
    xs.append(a)
    us.append(b)
    x, u = np.vstack(xs).astype(dt), np.vstack(us).astype(dt)
    lab, dist = _same(full, g, x, u, dt(300.0))
    assert len(np.unique(lab)) > 8 and np.mean(dist < 300.0) > 0.3 and np.all(dist >= 0)
    _same(full, g, x, u, dt(1e-13))
    _same(full, g, x, u, np.random.default_rng(52).uniform(1e-6, 5000.0, len(x)).astype(dt))


@pytest.mark.parametrize("dt", DTYPES)
def test_cell_exit_holds_the_point_and_moves_on(grid, dt):
    """The chosen cell holds the point (within push along u and rounding); a step to its exit lands in the next cell."""
    _, g = grid
    x, u = _grid_face_points(g, 4000, 54)
    x, u = x.astype(dt), u.astype(dt)
    push = _push(x).astype(dt)
    flat, e = (np.asarray(a) for a in jax.jit(lambda a, b, p: g.cell_exit(a, b, p))(x, u, push))
    ijk = np.stack(np.unravel_index(flat, tuple(g.shape)), axis=1)
    lo, hi = g.lo + ijk * g.cell, g.lo + (ijk + 1) * g.cell
    tol = (push[:, None] + 4 * np.finfo(dt).eps * np.abs(x).max(axis=1, keepdims=True)).astype(float)
    assert np.all((x >= lo - tol) & (x <= hi + tol))
    inner = np.isfinite(e)
    assert np.all(e[inner] > 0)
    y = x[inner] + u[inner] * e[inner, None]
    f2, _ = jax.jit(lambda a, b, p: g.cell_exit(a, b, p))(y, u[inner], _push(y).astype(dt))
    assert np.mean(np.asarray(f2) != flat[inner]) > 0.99


@pytest.mark.parametrize("dt", DTYPES)
def test_locate_matches(grid, dt):
    full, g = grid
    x, _ = _random(6000, 55, g)
    xf, _ = _grid_face_points(g, 3000, 56)
    x = np.vstack([x, xf]).astype(dt)
    np.testing.assert_array_equal(np.asarray(jax.jit(g.locate)(x)), np.asarray(jax.jit(full.locate)(x)))


@pytest.mark.parametrize("dt", DTYPES)
def test_stepping_gives_the_same_path_per_label(nest, dt):
    """A stepping loop to 3000 mm: the grid's path length per label is the full search's (the grid only splits steps)
    and no lane stalls."""
    _, full = nest
    g = csg_jax.GridNestedNavigator(full, 100.0)
    rng = np.random.default_rng(57)
    n = 512
    x0 = np.vstack([T.random_chords(n // 2, 58)[0][:, :3], rng.uniform(g.lo, g.lo + g.cell * g.shape, (n // 2, 3))])
    u = T.unit(rng.normal(size=x0.shape)).astype(dt)
    nl = len(full.volumes) + 1
    out = {}
    for name, nav in (("grid", g), ("full", full)):
        step = jax.jit(lambda a, b, s, nav=nav: nav.next_boundary(a, b, s))
        x, left = x0.astype(dt), np.full(n, 3000.0, dt)
        acc = np.zeros((n, nl))
        for it in range(3000):
            if not np.any(left > 0):
                break
            lab, d = (np.asarray(a) for a in step(x, u, np.maximum(left, 0).astype(dt)))
            d = np.where(left > 0, d, 0)
            np.add.at(acc, (np.arange(n), lab), d.astype(float))
            x = (x + u * d[:, None]).astype(dt)
            left = (left - d).astype(dt)
        assert not np.any(left > 0), (name, it)
        out[name] = acc
    tol = dict(rtol=1e-9, atol=1e-6) if dt == np.float64 else dict(rtol=1e-3, atol=0.5)
    np.testing.assert_allclose(out["grid"], out["full"], **tol)


@pytest.mark.parametrize("dt", DTYPES)
def test_derivatives_follow_the_full_search(nest, dt):
    _, full = nest
    g = csg_jax.GridNestedNavigator(full, (100.0, 333.3, 77.7))
    x, u = _random(2000, 59, g)
    x, u = x.astype(dt), u.astype(dt)

    def gd(p, q):
        return jnp.sum(g.next_boundary(p, q, 300.0)[1])

    def fd(p, q):
        pu = 16 * jnp.finfo(p.dtype).eps * jnp.maximum(1.0, jnp.max(jnp.abs(p), axis=1))
        _, e = g.reach(p, q, pu)
        s = jnp.asarray(300.0, p.dtype)
        d = full.next_boundary(p, q, jnp.maximum(jnp.minimum(s, e), pu), pu)[1]
        return jnp.sum(jnp.minimum(jnp.minimum(d, e), s))

    tol = dict(rtol=1e-12, atol=1e-12) if dt == np.float64 else dict(rtol=1e-5, atol=1e-5)
    for a, b in zip(jax.jit(jax.grad(gd, argnums=(0, 1)))(x, u), jax.jit(jax.grad(fd, argnums=(0, 1)))(x, u)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), **tol)


@pytest.mark.parametrize("margin", [0.1, 12.0])
def test_steps_reach_past_grid_faces_from_a_coarser_frame(nest, margin):
    """Grazing rays started against grid faces, stepped in float32 in a frame shifted by 3000 mm (coarser ulps than
    the grid's frame, as a lattice cell's nest under detector coordinates): each step runs at least
    min(margin - 2 push, the full search's distance), and every lane covers 600 mm in a bounded number of steps."""
    _, full = nest
    g = csg_jax.GridNestedNavigator(full, 100.0, margin=margin)
    rng = np.random.default_rng(61)
    n, off = 512, np.array([3000.0, -3000.0, 3000.0])
    k = rng.integers(0, 3, n)
    x = rng.uniform(-1500.0, 1500.0, (n, 3))
    face = g.lo[k] + np.round((x[np.arange(n), k] - g.lo[k]) / g.cell[k]) * g.cell[k]
    x[np.arange(n), k] = face - rng.choice([-1.0, 1.0], n) * rng.uniform(0.0, 3e-4, n)    # within a few ulps
    u = rng.normal(size=(n, 3))
    u[np.arange(n), k] = rng.choice([-1.0, 1.0], n) * 10.0 ** rng.uniform(-6, -2, n)        # grazing the face
    u = (u / np.linalg.norm(u, axis=1, keepdims=True)).astype(np.float32)
    X = (x + off).astype(np.float32)                                                       # the caller's frame

    def step(a, b, s):
        p = a - jnp.asarray(off, a.dtype)
        push = 16 * jnp.finfo(a.dtype).eps * jnp.maximum(1.0, jnp.max(jnp.abs(a), axis=1))  # from the coarse frame
        lab, d = g.next_boundary(p, b, s, push)
        _, df = full.next_boundary(p, b, jnp.full(s.shape, 1e4, a.dtype), push)
        return lab, d, jnp.minimum(margin - 2 * push, df)

    jstep = jax.jit(step)
    left = np.full(n, 600.0, np.float32)
    for it in range(4000):
        if not np.any(left > 0):
            break
        _, d, floor = (np.asarray(a) for a in jstep(X, u, np.maximum(left, 0).astype(np.float32)))
        live = left > 0
        # the full search ran a 1e4 mm chord: its distances are good to ~1e4 * 4 eps (float32)
        assert np.all(d[live] >= np.minimum(floor[live], left[live]) - 5e-3), it
        d = np.where(live, d, 0).astype(np.float32)
        X = (X + u * d[:, None]).astype(np.float32)
        left = (left - d).astype(np.float32)
    assert not np.any(left > 0), (it, int(np.sum(left > 0)))
    assert it < 400, it


def test_rejects_non_boxes(tmp_path):
    nav = csg.NestedNavigator.from_gdml(T.write(tmp_path / "n.gdml"), ("Hall",))
    with pytest.raises(ValueError, match="not a single axis-face box"):
        csg_jax.GridNestedNavigator(csg_jax.DeviceNestedNavigator(nav), 100.0)
