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


def centres():
    ijk = np.array([(i, j, k) for i in range(SHAPE[0]) for j in range(SHAPE[1]) for k in range(SHAPE[2])])
    return ijk, ORIGIN + ijk * PITCH


def full_world():
    """The lattice as one nest: every cell's volumes placed in a hall."""
    nest = [("Hall", "G4_Galactic", ("box", 4000, 4000, 4000), (0, 0, 0), None, None)]
    for c, cen in enumerate(centres()[1]):
        for name, mat, shape, pos, rot, mother in CELL[1:]:
            p = tuple(np.asarray(pos, float) + (cen if mother == "Hall" else 0))
            nest.append((f"{name}_{c}", mat, shape, p, rot, "Hall" if mother == "Hall" else f"{mother}_{c}"))
    return nest


@pytest.fixture(scope="module")
def worlds(tmp_path_factory):
    d = tmp_path_factory.mktemp("lattice")
    cell = csg.NestedNavigator.from_gdml(T.write(d / "cell.gdml", CELL), ("Hall",))
    full = csg.NestedNavigator.from_gdml(T.write(d / "full.gdml", full_world()), ("Hall",))
    return cell, full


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


def lattices(cell, which):
    if which == "host":
        return BoxLattice(cell, ORIGIN, PITCH, SHAPE)
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from hepsimkernels import csg_jax
    lat = BoxLattice(csg_jax.DeviceNestedNavigator(cell), ORIGIN, PITCH, SHAPE, xp=jnp)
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
    raise AssertionError("lines not done after max_steps")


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


@pytest.mark.parametrize("which", ["host", "device"])
def test_cell_faces(worlds, which):
    cell, _ = worlds
    lat = lattices(cell, which)
    face = ORIGIN + [500.0, 0, 0]                    # between cells (0,0,0) and (1,0,0), on the shelf's +x face
    x = np.array([face, face, face + [0, 0, 900.0], face + [0, 0, 900.0]])     # at z 900: above the shelf
    u = np.array([[1, 0, 0], [-1, 0, 0]] * 2, float)
    flat, label, d = (np.asarray(v) for v in lat.next_boundary(x, u, 5000.0))
    np.testing.assert_array_equal(flat, [2, 0, 2, 0])                 # the cell u leads into (flat index: (i*2+j)*1+k)
    names = material_names(cell, label)
    assert list(names) == ["-", "Steel", "-", "-"]                    # the next cell's gap; this cell's shelf; gaps
    np.testing.assert_allclose(d, 20.0, atol=1e-6)                    # to a module face, or through the shelf
    # grazing directions (|u_x| ~ 3e-3): on an interior face going -x, and on the lattice's +x face going in
    g = T.unit(np.array([[-0.003, 0.99999, 0.0]] * 2))
    xg = np.array([ORIGIN + [500.0, 100.0, 0.0], ORIGIN + [2500.0, -400.0, 0.0]])
    flat, label, d = (np.asarray(v) for v in lat.next_boundary(xg, g, 5000.0))
    np.testing.assert_array_equal(flat, [0, 4])                       # the lower cell in x: cell (0,0,0), cell (2,0,0)
    assert np.all(d > 1.0), d                                         # no stall, no lattice skipped
    np.testing.assert_array_equal(material_names(cell, label), ["Steel", "-"])   # the shelf; the gap by the +x face
    # outside the lattice: label 0, the distance to the lattice box, or smax on the way out
    o = np.array([ORIGIN - [800, 0, 0], ORIGIN - [800, 0, 0]])
    flat, label, d = (np.asarray(v) for v in lat.next_boundary(o, np.array([[1, 0, 0], [-1, 0, 0]], float), 900.0))
    np.testing.assert_array_equal(flat, [-1, -1])
    np.testing.assert_array_equal(label, [0, 0])
    np.testing.assert_allclose(d, [300.0, 900.0], atol=1e-9)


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
