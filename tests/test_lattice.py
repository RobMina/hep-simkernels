"""hepsimkernels.lattice.BoxLattice: a box lattice of one nested navigator, against the same lattice written out as one
GDML world (every module placed) and read by csg.NestedNavigator: the material at a point, and straight lines walked
with next_boundary give the full world's material columns. Host (NumPy) and device (JAX) in float64, device in
float32.
"""
import numpy as np
import pytest

import test_csg_nested as T
from hepsimkernels import csg
from hepsimkernels.lattice import BoxLattice

PITCH = np.array([1000.0, 1000.0, 2000.0])
SHAPE = (3, 2, 1)
ORIGIN = np.array([-1000.0, -500.0, 300.0])                    # the centre of cell (0, 0, 0)
# one cell, in its frame: a G10 module holding liquid argon with an iron rod and a steel panel, and a steel shelf
# flush with the module and with the cell's +x face (the cell's rest, a 20 mm gap around the module, is label 0)
CELL = [
    ("Hall", "G4_Galactic", ("box", 500, 500, 1000), (0, 0, 0), None, None),
    ("Module", "G10", ("box", 480, 480, 980), (0, 0, 0), None, "Hall"),
    ("Liquid", "LAr", ("box", 460, 460, 960), (0, 0, 0), None, "Module"),
    ("Rod", "Iron", ("tube", 0, 30, 500, 0, 360), (100, 0, 0), None, "Liquid"),
    ("Panel", "Steel", ("box", 200, 5, 400), (0, -300, 0), None, "Liquid"),
    ("Shelf", "Steel", ("box", 10, 300, 600), (490, 0, 0), None, "Hall"),
]


# a cell filled to all six faces (an argon bulk holding a steel wall flush with the +x face, an iron cap flush with
# the -z face and a G10 plate), on a lattice whose origin is not exact in float32, about 3.5 m from the frame origin
FILL = [
    ("Hall", "G4_Galactic", ("box", 500, 500, 1000), (0, 0, 0), None, None),
    ("Bulk", "LAr", ("box", 500, 500, 1000), (0, 0, 0), None, "Hall"),
    ("Wall", "Steel", ("box", 10, 500, 1000), (490, 0, 0), None, "Bulk"),
    ("Cap", "Iron", ("box", 490, 500, 10), (-10, 0, -990), None, "Bulk"),
    ("Plate", "G10", ("box", 200, 5, 400), (0, -300, 0), None, "Bulk"),
]
FILL_SHAPE = (3, 2, 2)
FILL_ORIGIN = np.array([3512.441, -2012.441, 1234.567])


def centres(origin=ORIGIN, shape=SHAPE):
    ijk = np.array([(i, j, k) for i in range(shape[0]) for j in range(shape[1]) for k in range(shape[2])])
    return ijk, origin + ijk * PITCH


def full_world(cell=CELL, cells=None):
    """The lattice as one nest: every cell's volumes placed in a hall (cells: the centres, default the lattice's)."""
    nest = [("Hall", "G4_Galactic", ("box", 8000, 8000, 8000), (0, 0, 0), None, None)]
    for c, cen in enumerate(centres()[1] if cells is None else cells):
        for name, mat, shape_, pos, rot, mother in cell[1:]:
            p = tuple(np.asarray(pos, float) + (cen if mother == "Hall" else 0))
            nest.append((f"{name}_{c}", mat, shape_, p, rot, "Hall" if mother == "Hall" else f"{mother}_{c}"))
    return nest


@pytest.fixture(scope="module")
def worlds(tmp_path_factory):
    d = tmp_path_factory.mktemp("lattice")
    cell = csg.NestedNavigator.from_gdml(T.write(d / "cell.gdml", CELL), ("Hall",))
    full = csg.NestedNavigator.from_gdml(T.write(d / "full.gdml", full_world()), ("Hall",))
    return cell, full


@pytest.fixture(scope="module")
def filled(tmp_path_factory):
    """The filled cell and its full world per dtype: in float32 with the cell centres as the float32 lattice rounds
    them (origin + k * pitch, about 1e-4 mm off at 3.5 m), so lanes on a face sit on the same side in both."""
    d = tmp_path_factory.mktemp("filled")
    cell = csg.NestedNavigator.from_gdml(T.write(d / "cell.gdml", FILL), ("Hall",))
    ijk, cen = centres(FILL_ORIGIN, FILL_SHAPE)
    cen32 = (np.float32(FILL_ORIGIN) + ijk.astype(np.float32) * PITCH.astype(np.float32)).astype(float)
    full = {dt: csg.NestedNavigator.from_gdml(T.write(d / f"full{n}.gdml", full_world(FILL, c)), ("Hall",))
            for n, (dt, c) in enumerate([(np.float64, cen), (np.float32, cen32)])}
    return cell, full


def tolerance(u, dt):
    """Column tolerance of walked lines: float64 1e-6 mm; float32 0.05 mm plus 1e-3 mm over the smallest non-zero
    direction component (positions advanced step by step round by ~2e-4 mm at 5 m, across a face hit at grazing
    incidence)."""
    if dt == np.float64:
        return 1e-6
    a = np.abs(u)
    return 0.05 + 1e-3 / np.min(np.where(a > 0, a, 1.0), axis=1)


def assert_columns(got, want, atol):
    for m, v in want.items():
        bad = np.abs(got[m] - v) > atol
        assert not bad.any(), (m, np.flatnonzero(bad)[:10], got[m][bad][:10], v[bad][:10])


def material_names(nav, label):
    names = list(nav.materials)
    idx = np.asarray(nav.material_index)[np.asarray(label)]
    return np.array([names[i] if i >= 0 else "-" for i in idx])


def sample(n, seed):
    """Points over the lattice box and 300 mm around it, unit directions, line lengths up to 3 m."""
    rng = np.random.default_rng(seed)
    lo = ORIGIN - 0.5 * PITCH - 300
    hi = ORIGIN + (np.array(SHAPE) - 0.5) * PITCH + 300
    x = lo + rng.uniform(0, 1, (n, 3)) * (hi - lo)
    return x, T.unit(rng.normal(size=(n, 3))), rng.uniform(50, 3000, n)


def lattices(cell, which, origin=ORIGIN, shape=SHAPE):
    if which == "host":
        return BoxLattice(cell, origin, PITCH, shape)
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from hepsimkernels import csg_jax
    lat = BoxLattice(csg_jax.DeviceNestedNavigator(cell), origin, PITCH, shape, xp=jnp)
    lat.next_boundary = jax.jit(lat.next_boundary)
    lat.locate = jax.jit(lat.locate)
    return lat


def test_cells_and_frames(worlds):
    cell, _ = worlds
    lat = BoxLattice(cell, ORIGIN, PITCH, SHAPE)
    ijk, cen = centres()
    got_ijk, flat, inside = lat.cell(cen)
    np.testing.assert_array_equal(got_ijk, ijk)
    np.testing.assert_array_equal(flat, np.arange(len(cen)))
    assert inside.all() and lat.n_cells == len(cen)
    np.testing.assert_array_equal(lat.centre(ijk), cen)
    np.testing.assert_allclose(lat.to_cell(cen + [1, 2, 3], ijk), np.tile([1, 2, 3], (len(cen), 1)))
    out = np.array([ORIGIN - 0.6 * PITCH, ORIGIN + np.array(SHAPE) * PITCH])
    _, flat, inside = lat.cell(out)
    assert not inside.any() and np.all(flat == -1)
    with pytest.raises(ValueError, match="lattice"):
        BoxLattice(cell, ORIGIN, PITCH, (3, 0, 1))


@pytest.mark.parametrize("which", ["host", "device"])
def test_locate_matches_the_full_world(worlds, which):
    cell, full = worlds
    lat = lattices(cell, which)
    x, _, _ = sample(20000, 1)
    flat, label = (np.asarray(v) for v in lat.locate(x))
    np.testing.assert_array_equal(material_names(cell, label), material_names(full, full.locate(x)))
    _, want_flat, _ = BoxLattice(cell, ORIGIN, PITCH, SHAPE).cell(x)
    np.testing.assert_array_equal(flat, want_flat)
    assert len(set(material_names(cell, label))) == 5                  # every material and the gaps are sampled


def walk(lat, x, u, length, dt, max_steps=400):
    """Straight lines walked with next_boundary: {material: [N] path}, and the steps taken."""
    names = list(lat.nav.names if hasattr(lat.nav, "names") else lat.nav.materials)
    x, u = np.asarray(x, dt), np.asarray(u, dt)
    left = np.asarray(length, dt).copy()
    out = {m: np.zeros(len(x)) for m in names}
    for step in range(max_steps):
        live = left > 0
        if not live.any():
            return out, step
        _, label, d = (np.asarray(v) for v in lat.next_boundary(x, u, np.maximum(left, 1e-3).astype(dt)))
        d = np.where(live, np.minimum(d, left), 0).astype(dt)
        assert np.all(d[live] > 0), "a step stalled"
        m = lat.material_index[label]
        for i, name in enumerate(names):
            out[name] += np.where(live & (m == i), d, 0.0)
        x = (x + u * d[:, None]).astype(dt)
        left = np.where(live, left - d, 0).astype(dt)
    raise AssertionError("lines not done after max_steps:\n" + stuck(lat, x, u, left))


def stuck(lat, x, u, left):
    """The lanes still going, for the failure message: position, direction, what is left, and one more step."""
    i = np.flatnonzero(left > 0)[:6]
    flat, label, d = (np.asarray(v) for v in lat.next_boundary(x[i], u[i], np.maximum(left[i], 1e-3)))
    ijk, _, _ = lat.cell(x[i], u[i])
    return "\n".join(f"lane {k}: x {x[k].tolist()!r} u {u[k].tolist()!r} left {float(left[k])!r} -> cell "
                     f"{np.asarray(ijk)[n].tolist()} flat {flat[n]} label {lat.labels[label[n]]} d {float(d[n])!r}"
                     for n, k in enumerate(i)) + f"\n({int(np.sum(left > 0))} lanes going)"


@pytest.mark.parametrize("which,dt", [("host", np.float64), ("device", np.float64), ("device", np.float32)])
def test_walked_lines_give_the_full_worlds_columns(worlds, which, dt):
    cell, full = worlds
    lat = lattices(cell, which)
    x, u, length = sample(600, 2)
    got, steps = walk(lat, x, u, length, dt)
    want = full.columns(x, x + u * length[:, None])
    atol = 1e-6 if dt == np.float64 else 0.05                         # float32: positions advanced step by step
    for m, v in want.items():
        np.testing.assert_allclose(got[m], v, rtol=0, atol=atol, err_msg=m)
    assert steps > 10 and sum(np.sum(v) for v in want.values()) > 1e5     # lines cross cells and materials
    assert all(np.sum(want[m] > 0) >= 3 for m in ("G10", "LAr", "Iron", "Steel")), {m: np.sum(v > 0)
                                                                                   for m, v in want.items()}


@pytest.mark.parametrize("which,dt", [("host", np.float64), ("device", np.float64), ("device", np.float32)])
def test_cell_faces(worlds, which, dt):
    cell, _ = worlds
    lat = lattices(cell, which)
    tol = 1e-6 if dt == np.float64 else 1e-3

    def step(x, u, smax):
        return (np.asarray(v) for v in lat.next_boundary(np.asarray(x, dt), np.asarray(u, dt), dt(smax)))

    face = ORIGIN + [500.0, 0, 0]                    # between cells (0,0,0) and (1,0,0), on the shelf's +x face
    x = np.array([face, face, face + [0, 0, 900.0], face + [0, 0, 900.0]])     # at z 900: above the shelf
    u = np.array([[1, 0, 0], [-1, 0, 0]] * 2, float)
    flat, label, d = step(x, u, 5000.0)
    np.testing.assert_array_equal(flat, [2, 0, 2, 0])                 # the cell u leads into (flat index: (i*2+j)*1+k)
    names = material_names(cell, label)
    assert list(names) == ["-", "Steel", "-", "-"]                    # the next cell's gap; this cell's shelf; gaps
    np.testing.assert_allclose(d, 20.0, atol=tol)                     # to a module face, or through the shelf
    # grazing directions (|u_x| ~ 3e-3): on an interior face going -x, and on the lattice's +x face going in
    g = T.unit(np.array([[-0.003, 0.99999, 0.0]] * 2))
    xg = np.array([ORIGIN + [500.0, 100.0, 0.0], ORIGIN + [2500.0, -400.0, 0.0]])
    flat, label, d = step(xg, g, 5000.0)
    np.testing.assert_array_equal(flat, [0, 4])                       # the lower cell in x: cell (0,0,0), cell (2,0,0)
    assert np.all(d > 1.0), d                                         # no stall, no lattice skipped
    np.testing.assert_array_equal(material_names(cell, label), ["Steel", "-"])   # the shelf; the gap by the +x face
    # 2^-11 mm (~5e-4, exact in float32) inside the shelf, next to the face (within push in float32), along y and
    # grazing toward the face: the shelf, for the whole step along y and for ~4.9 mm grazing
    xs = np.array([ORIGIN + [500.0 - 2.0 ** -11, 100.0, 0.0]] * 2)
    us = T.unit(np.array([[0.0, 1.0, 0.0], [1e-4, 1.0, 0.0]]))
    flat, label, d = step(xs, us, 5000.0)
    np.testing.assert_array_equal(flat, [0, 0])
    np.testing.assert_array_equal(material_names(cell, label), ["Steel", "Steel"])
    np.testing.assert_allclose(d, [200.0, 2.0 ** -11 / us[1, 0]], rtol=1e-4)   # the shelf's +y face; the cell face
    # outside the lattice: label 0, the distance to the lattice box, or smax on the way out
    o = np.array([ORIGIN - [800, 0, 0], ORIGIN - [800, 0, 0]])
    flat, label, d = step(o, np.array([[1, 0, 0], [-1, 0, 0]], float), 900.0)
    np.testing.assert_array_equal(flat, [-1, -1])
    np.testing.assert_array_equal(label, [0, 0])
    np.testing.assert_allclose(d, [300.0, 900.0], atol=tol)


@pytest.mark.parametrize("which", ["host", "device"])
def test_locate_next_to_faces(worlds, which):
    """A point past a cell face by less than the rounding of (x - corner) / pitch: the cell whose box holds it."""
    cell, _ = worlds
    lat = lattices(cell, which)
    for dt in (np.float64, np.float32) if which == "device" else (np.float64,):
        tiny = np.finfo(dt).eps * 256                                  # half an ulp of 1000, one ulp of 500
        x = np.array([ORIGIN + [500.0 - tiny, 0.0, 0.0], ORIGIN + [500.0 + tiny, 0.0, 900.0]], dt)
        flat, label = (np.asarray(v) for v in lat.locate(x))
        np.testing.assert_array_equal(flat, [0, 2])
        np.testing.assert_array_equal(material_names(cell, label), ["Steel", "-"])


def face_lanes(origin, shape, delta):
    """Points on and delta (mm) off the faces, edges and corners of the vertices of a lattice (an interior one and
    two outer corners), with directions that have exact zero, grazing and steep components; lanes running exactly
    along a face are left out (their material is either side's)."""
    lo = origin - 0.5 * PITCH
    verts = [lo, lo + PITCH * [1, 1, 1], lo + PITCH * np.array(shape)]
    dirs = T.unit(np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1], [1, 1, 0], [-1, 0, 1], [1, -1, 1], [-0.3, 0.4, -1],
                            [1e-3, 1, 0], [-1e-3, 0, 1], [0, 1e-3, -1], [0.3, -1, 1e-3], [-1, -1e-3, 0],
                            [0, -1e-3, -1]], float))
    offs = np.array(np.meshgrid(*[[-delta, 0.0, delta]] * 3, indexing="ij")).reshape(3, -1).T
    x, u = [], []
    for v in verts:
        for o in offs:
            for d in dirs:
                if not np.any((o == 0) & (d == 0)):
                    x.append(v + o)
                    u.append(d)
    return np.array(x), np.array(u)


@pytest.mark.parametrize("which,dt", [("host", np.float64), ("device", np.float64), ("device", np.float32)])
def test_filled_cells_on_faces_edges_and_corners(filled, which, dt):
    """Cells filled to every face, an origin not exact in float32 at 3.5 m: lanes on and next to faces, edges and
    corners (2e-3 mm off: within push in float32, beyond the rounding of the origin) walk the full world's columns,
    with no vacuum inside the lattice."""
    cell, full = filled
    lat = lattices(cell, which, FILL_ORIGIN, FILL_SHAPE)
    x, u = face_lanes(FILL_ORIGIN, FILL_SHAPE, 2e-3)
    length = np.full(len(x), 700.0)
    got, _ = walk(lat, x, u, length, dt)
    xs = np.asarray(np.asarray(x, dt), float)                         # the points as the walk saw them
    want = full[dt].columns(xs, xs + u * length[:, None])
    assert_columns(got, want, tolerance(u, dt))
    assert len(x) > 600 and all(np.sum(want[m] > 0) >= 20 for m in ("LAr", "Steel", "Iron")), {
        m: np.sum(v > 0) for m, v in want.items()}


@pytest.mark.parametrize("which,dt", [("host", np.float64), ("device", np.float64), ("device", np.float32)])
def test_grazing_lines_cross_faces_closer_than_an_ulp(filled, which, dt):
    """A grazing line next to the lattice's -y face, closer to it in the cell frame than an ulp of the coordinate: a
    step to the face would not change y, so the point goes across (out of the lattice) and the line ends in a few
    steps instead of crawling."""
    cell, _ = filled
    lat = lattices(cell, which, FILL_ORIGIN, FILL_SHAPE)
    face_y = FILL_ORIGIN[1] - 0.5 * PITCH[1]
    if dt == np.float64:
        x = np.array([[3012.4429999090503, face_y, 234.56900000000002],
                      [3012.4429999999998, face_y, 234.56899990905055]])
        u = T.unit(np.array([[-1.0, -1e-3, 0.0], [0.0, -1e-3, -1.0]]))
    else:
        x = np.array([[3694.12646484375, np.float32(face_y), 4023.0068359375]])
        u = np.array([[-0.6737204194068909, -0.011861803941428661, 0.7388911247253418]])
    x, u = np.asarray(x, dt), np.asarray(u, dt)
    _, flat, _ = (np.asarray(v) for v in lat.cell(x, u))
    np.testing.assert_array_equal(flat, -1)
    _, steps = walk(lat, x, u, np.full(len(x), 700.0), dt)
    assert steps <= 3, steps


@pytest.mark.parametrize("which,dt", [("host", np.float64), ("device", np.float64), ("device", np.float32)])
def test_grazing_lines_cross_faces_in_a_coarser_caller_frame(filled, which, dt):
    """A lattice placed in a caller's frame with coarser ulps (an array inside a module, stepped in a detector frame
    about 5.5 m from its origin, shifted in two parts as frames chain, so the face falls between the caller's ulps),
    with the caller's push: a grazing line just inside a cell face, closer to it along the normal than half an ulp of
    the caller's coordinate but at least 3 ulps of the lattice coordinate and more than push * |u_x| (the old reach,
    which with rounding already crosses a 2-ulp gap). A step to the face moves the caller's x by less than half an
    ulp, so x never changes: without the push / 10 reach the line crawls (as a float64 lane did)."""
    cell, _ = filled
    lat = lattices(cell, which, np.zeros(3), FILL_SHAPE)
    u = np.asarray(T.unit(np.array([[0.005, 1.0, 0.3]])), dt)
    big = dt(5000.0)

    def frame(x, fine):                                              # caller -> lattice frame, in two shifts
        return ((x - np.array([[big, 0, 0]], dt)) - np.array([[fine, 0, 0]], dt)).astype(dt)

    for k in range(200):                                             # a fine shift where the gap is in the window
        fine = dt(0.5 + 0.0123456789 * k)
        xd = np.nextafter(dt(big + fine + dt(500.0)), dt(np.inf))
        while frame(np.array([[xd, 0, 0]], dt), fine)[0, 0] >= dt(500.0):
            xd = np.nextafter(xd, dt(-np.inf))
        gap = 500.0 - float(frame(np.array([[xd, 0, 0]], dt), fine)[0, 0])
        push = 16 * float(np.finfo(dt).eps) * float(xd)
        lo = max(push * float(u[0, 0]), 3 * float(np.spacing(dt(500.0))))
        if lo <= gap < 0.5 * float(np.spacing(xd)):
            break
    else:
        pytest.fail("no fine shift puts the gap in the window")
    x = np.array([[xd, dt(-123.25), dt(60.5)]], dt)                  # in cell (0, 0, 0), next to its +x face
    travel, steps = 0.0, 0
    while travel < 10.0:
        assert steps < 20, f"crawling: gap {gap!r}, {steps} steps, {travel!r} mm"
        _, _, d = (np.asarray(v) for v in lat.next_boundary(frame(x, fine), u, dt(10.0), np.full(1, push, dt)))
        x = (x + u * d[:, None]).astype(dt)
        travel += float(d[0])
        steps += 1


@pytest.mark.parametrize("which,dt", [("host", np.float64), ("device", np.float64), ("device", np.float32)])
def test_filled_cells_random_lines(filled, which, dt):
    cell, full = filled
    lat = lattices(cell, which, FILL_ORIGIN, FILL_SHAPE)
    rng = np.random.default_rng(5)
    lo, hi = FILL_ORIGIN - 0.5 * PITCH - 200, FILL_ORIGIN + (np.array(FILL_SHAPE) - 0.5) * PITCH + 200
    x = lo + rng.uniform(0, 1, (400, 3)) * (hi - lo)
    u, length = T.unit(rng.normal(size=(400, 3))), rng.uniform(50, 3000, 400)
    got, _ = walk(lat, x, u, length, dt)
    xs = np.asarray(np.asarray(x, dt), float)
    assert_columns(got, full[dt].columns(xs, xs + u * length[:, None]), tolerance(u, dt))


def test_device_is_traceable_and_device_only(worlds):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from hepsimkernels import csg_jax
    from hepsimkernels.device import audit
    cell, _ = worlds
    lat = BoxLattice(csg_jax.DeviceNestedNavigator(cell), ORIGIN, PITCH, SHAPE, xp=jnp)
    x, u, _ = sample(512, 3)
    audit.check_device_only(jax.make_jaxpr(lambda a, b: lat.next_boundary(a, b, 300.0))(x, u))
    audit.check_device_only(jax.make_jaxpr(lat.locate)(x))
    host = BoxLattice(cell, ORIGIN, PITCH, SHAPE)
    hf, hl, hd = host.next_boundary(x, u, 300.0)
    df, dl, dd = (np.asarray(v) for v in jax.jit(lambda a, b: lat.next_boundary(a, b, 300.0))(x, u))
    np.testing.assert_array_equal(df, hf)
    np.testing.assert_array_equal(dl, hl)
    np.testing.assert_allclose(dd, hd, rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("dt", [np.float64, np.float32])
def test_device_stepping_loop_in_while_loop(filled, dt):
    """The device lattice inside one jitted lax.while_loop (lanes stepped together until every line is done), with the
    material of each step from material(): the full world's columns, as the host walk."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    cell, full = filled
    lat = lattices(cell, "device", FILL_ORIGIN, FILL_SHAPE)
    n_mat = len(cell.materials)
    rng = np.random.default_rng(7)
    lo, hi = FILL_ORIGIN - 0.5 * PITCH, FILL_ORIGIN + (np.array(FILL_SHAPE) - 0.5) * PITCH
    xf, uf = face_lanes(FILL_ORIGIN, FILL_SHAPE, 2e-3)
    x0 = np.concatenate([lo + rng.uniform(0, 1, (240, 3)) * (hi - lo), xf[::40]])
    u = np.concatenate([T.unit(rng.normal(size=(240, 3))), uf[::40]])
    length = np.full(len(x0), 1500.0)

    @jax.jit
    def run(x, u, left):
        def body(c):
            x, left, cols, it = c
            live = left > 0
            _, label, d = lat.next_boundary(x, u, jnp.maximum(left, 1e-3))
            d = jnp.where(live, jnp.minimum(d, left), 0)
            m = lat.material(label)
            cols = cols + jax.nn.one_hot(m, n_mat, dtype=cols.dtype) * d[:, None]   # -1 (no material): no column
            return x + u * d[:, None], jnp.where(live, left - d, 0), cols, it + 1

        def cond(c):
            return jnp.any(c[1] > 0) & (c[3] < 400)

        cols = jnp.zeros((x.shape[0], n_mat), x.dtype)
        return jax.lax.while_loop(cond, body, (x, left, cols, 0))

    xe, left, cols, it = run(jnp.asarray(x0, dt), jnp.asarray(u, dt), jnp.asarray(length, dt))
    left = np.asarray(left)
    assert int(it) < 400 and not np.any(left > 0), stuck(lat, np.asarray(xe), np.asarray(u, dt), left)
    xs = np.asarray(np.asarray(x0, dt), float)
    want = full[dt].columns(xs, xs + u * length[:, None])
    got = {m: np.asarray(cols[:, i], float) for i, m in enumerate(cell.materials)}
    assert_columns(got, want, tolerance(u, dt))
    assert all(np.sum(want[m] > 0) >= 10 for m in ("LAr", "Steel", "Iron", "G10"))


def test_material_table_is_traceable(filled):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    cell, _ = filled
    lat = lattices(cell, "device", FILL_ORIGIN, FILL_SHAPE)
    labels = jnp.arange(len(cell.labels))
    got = np.asarray(jax.jit(lat.material)(labels))
    np.testing.assert_array_equal(got, cell.material_index)
    assert got[0] == -1                                               # label 0: no material
    np.testing.assert_array_equal(BoxLattice(cell, FILL_ORIGIN, PITCH, FILL_SHAPE).material(np.arange(3)),
                                  cell.material_index[:3])


def test_distance_tangents_equal_finite_differences(filled):
    """jax.jvp of the step distance in the start point, through the lattice: finite, and the finite difference on lanes
    away from kinks (the distance is piecewise linear in the start point)."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    cell, _ = filled
    lat = lattices(cell, "device", FILL_ORIGIN, FILL_SHAPE)
    rng = np.random.default_rng(11)
    lo, hi = FILL_ORIGIN - 0.5 * PITCH, FILL_ORIGIN + (np.array(FILL_SHAPE) - 0.5) * PITCH
    x = jnp.asarray(lo + rng.uniform(0, 1, (2000, 3)) * (hi - lo))
    u = jnp.asarray(T.unit(rng.normal(size=(2000, 3))))
    v = jnp.asarray(T.unit(rng.normal(size=(2000, 3))))

    def dist(x):
        return lat.next_boundary(x, u, 1500.0)[2]

    d0, tan = jax.jvp(dist, (x,), (v,))
    tan = np.asarray(tan)
    assert np.all(np.isfinite(tan))
    h = 1e-3
    dp, dm = np.asarray(dist(x + h * v)), np.asarray(dist(x - h * v))
    fd = (dp - dm) / (2 * h)
    lin = np.abs((dp - np.asarray(d0)) - (np.asarray(d0) - dm)) < 1e-8      # no kink within h
    assert lin.mean() > 0.9 and np.sum(lin & (np.abs(fd) > 0.1)) > 100
    np.testing.assert_allclose(tan[lin], fd[lin], rtol=1e-6, atol=1e-6)
    # on a cell face, and snapped onto it from within push: the step's tangent, not half of it or none (the clip to
    # the cell box carries no derivative)
    xf = jnp.asarray([FILL_ORIGIN + [500.0, 0, 0], FILL_ORIGIN + [500.0 - 1e-12, 0, 0], FILL_ORIGIN + [500.0, 0, 0]])
    uf = jnp.asarray([[1.0, 0, 0], [1.0, 0, 0], T.unit(np.array([[1.0, 0.0, 1.0]]))[0]])
    d0, tan = jax.jvp(lambda a: lat.next_boundary(a, uf, 5000.0)[2], (xf,), (jnp.asarray([[1.0, 0, 0]] * 3),))
    np.testing.assert_allclose(np.asarray(d0)[:2], 980.0, atol=1e-9)        # across the next cell to its wall
    np.testing.assert_allclose(np.asarray(tan), [-1.0, -1.0, -np.sqrt(2)], rtol=1e-12)
