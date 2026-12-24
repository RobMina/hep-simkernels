"""hepsimkernels.lattice.nested_arrays: a nest whose regular arrays of daughters are box lattices, against the same nest
read flat by csg.NestedNavigator: the volume at points (every array element at its own centre included), the volume
a step enters, and straight lines walked with next_boundary give each volume's own-region path. Host (NumPy) and
device (JAX) in float64, device in float32; arrays of arrays (tiles holding chips), several mothers sharing one array
(one of them rotated), elements of one mother in two rotations, an array at the nest's top level, and the
build's refusals.
"""
import numpy as np
import pytest

import test_csg_nested as T
from hepsimkernels import csg
from hepsimkernels.lattice import BoxLattice, NestedArrays, nested_arrays

CHIP_Y = (-60.0, 0.0, 60.0)                       # a 3 x 4 chip grid on one face of each tile, not filling it in y
CHIP_Z = (-75.0, -25.0, 25.0, 75.0)
TILE_Y = (-200.0, 0.0, 200.0)                     # a 3 x 2 tile grid filling each plane
TILE_Z = (-100.0, 100.0)
PLANES = (((-500.0, 0.0, 0.0), None), ((500.0, 0.0, 0.0), (90, 0, 0)))   # the second plane turned about x


def die_solid(die_rmin, ptc):
    """A die: a box, or with die_rmin = (p, t, c, rmin) a tube of the same bounds, hollow (rmin) in chip (p, t, c)."""
    if die_rmin is None:
        return ("box", 1, 8, 8)
    return ("tube", die_rmin[3] if ptc == die_rmin[:3] else 0, 8, 1, 0, 360)


def nest(chip_shift=None, drop_chip=None, pin=False, die_shift=None, chip_y=CHIP_Y, tile_rot=None, flip=False,
         die_rmin=None):
    """(name, material, shape, position, rotation, mother) of the synthetic nest; the arguments break one rule."""
    out = [("Hall", "G4_Galactic", ("box", 4000, 4000, 4000), (0, 0, 0), None, None),
           ("Block", "LAr", ("box", 600, 400, 300), (0, 0, 0), None, "Hall"),
           ("Bar", "Alu", ("box", 50, 50, 50), (0, 0, 0), None, "Block")]
    for p, (pos, rot) in enumerate(PLANES):
        out.append((f"Plane{p}", "LAr", ("box", 10, 300, 200), pos, rot, "Block"))
        for t, (ty, tz) in enumerate((y, z) for y in TILE_Y for z in TILE_Z):
            tile = f"Tile{p}_{t}"
            r = (180, 0, 0) if flip and tz > 0 else None
            if tile_rot is not None and (p, t) == (1, 3):
                r = tile_rot
            out += [(tile, "LAr", ("box", 10, 100, 100), (0, ty, tz), r, f"Plane{p}"),
                    (f"Board{p}_{t}", "G10", ("box", 4, 100, 100), (6, 0, 0), None, tile)]
            for c, (cy, cz) in enumerate((y, z) for y in chip_y for z in CHIP_Z):
                if (p, t, c) == drop_chip:
                    continue
                chip = f"Chip{p}_{t}_{c}"
                shift = np.array(chip_shift[3] if chip_shift and (p, t, c) == chip_shift[:3] else (0, 0, 0))
                die = np.array(die_shift[3] if die_shift and (p, t, c) == die_shift[:3] else (0, 0, 0))
                out += [(chip, "Copper", ("box", 3, 20, 15), tuple(np.array([-7, cy, cz]) + shift), None, tile),
                        (f"Die{p}_{t}_{c}", "Iron", die_solid(die_rmin, (p, t, c)), tuple(die), None, chip)]
            if pin:
                out.append((f"Pin{p}", "Steel", ("box", 2, 5, 5), (-7, 30, 0), None, tile))
    out += [(f"Post{k}", "Iron", ("box", 50, 50, 50), (x, 600, 0), None, "Hall") for k, x in enumerate((-1000, 1000))]
    return out


def read(path, n):
    """The nest read flat, its names without copy indices (Tile0_3 -> Tile): the array names."""
    return csg.NestedNavigator.from_gdml(T.write(path, n), ("Hall",), copy=r"[0-9_]+$")


@pytest.fixture(scope="module")
def flat(tmp_path_factory):
    return read(tmp_path_factory.mktemp("arrays") / "nest.gdml", nest())


ARRAYS = {"tiles": ("Tile", "Chip", "Post"), "chips": ("Chip",)}


def build(flat, which, arrays="tiles"):
    if which == "host":
        return nested_arrays(flat, ARRAYS[arrays])
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    na = nested_arrays(flat, ARRAYS[arrays], xp=jnp)
    na.locate = jax.jit(na.locate)
    na.next_boundary = jax.jit(na.next_boundary)
    return na


def centres(flat, name, offset=(0, 0, 0)):
    """[E, 3] global positions of the volumes called name (copies included), offset in their own frames, and [E] their
    labels."""
    i = [k for k, v in enumerate(flat.volumes) if v[5] == name]
    return np.array([flat.volumes[k][2] + flat.volumes[k][1] @ np.asarray(offset, float) for k in i]), np.array(i) + 1


def sample(flat, n, seed):
    """Points over the block and the posts (half of them near chip centres), unit directions."""
    rng = np.random.default_rng(seed)
    x = rng.uniform([-1100, -420, -320], [1100, 680, 320], (n - n // 2, 3))
    chips = centres(flat, "Chip")[0]
    near = chips[rng.integers(0, len(chips), n // 2)] + rng.normal(0, 15, (n // 2, 3))
    return np.r_[x, near], T.unit(rng.normal(size=(n, 3)))


def test_structure(flat):
    """The flat nest's labels; the arrays leave four volumes in the outer nest and one element per lattice."""
    na = nested_arrays(flat, ARRAYS["tiles"])
    assert isinstance(na, NestedArrays) and na.labels == flat.labels
    np.testing.assert_array_equal(na.material_index, flat.material_index)
    assert [v[5] for v in na.outer.volumes] == ["Block", "Bar", "Plane", "Plane"]
    tiles, posts = sorted(na.inserts, key=lambda i: i["name"], reverse=True)
    assert (tiles["name"], tiles["hosts"], tiles["lattice"].shape) == ("Tile", 2, (1, 3, 2))
    assert (posts["name"], posts["hosts"], posts["lattice"].shape) == ("Post", 1, (2, 1, 1))
    chip = tiles["lattice"].nav                             # the chips inside a tile's cell
    assert [v[5] for v in chip.outer.volumes] == ["Tile", "Board"]
    (chips,) = chip.inserts
    assert (chips["hosts"], chips["lattice"].shape) == (1, (1, 3, 4))
    np.testing.assert_allclose(chips["lattice"].pitch, [6, 60, 50])
    only = nested_arrays(flat, ARRAYS["chips"])               # chips only: every tile (12, two planes) shares one
    assert len(only.inserts) == 1 and only.inserts[0]["hosts"] == 12 and len(only.outer.volumes) == 30
    assert len(flat.volumes) == 2 + 2 * (1 + 6 * (2 + 2 * 12)) + 2


@pytest.mark.parametrize("arrays", ["tiles", "chips"])
@pytest.mark.parametrize("which,dt", [("host", np.float64), ("device", np.float64), ("device", np.float32)])
def test_locate_matches_the_flat_nest(flat, which, dt, arrays):
    na = build(flat, which, arrays)
    # every volume at its GDML centre (a chip's centre is in its die: 12 mm off it along the chip's y)
    for name, off in (("Die", 0), ("Chip", (0, 12, 0)), ("Tile", 0), ("Board", 0), ("Post", 0)):
        c, want = centres(flat, name, np.broadcast_to(off, 3))
        np.testing.assert_array_equal(np.asarray(na.locate(c.astype(dt))), want, err_msg=name)
    x, _ = sample(flat, 20000, 1)
    got, want = np.asarray(na.locate(x.astype(dt))), flat.locate(x.astype(dt).astype(float))
    bad = np.flatnonzero(got != want)
    # float64: every point; float32: positions shifted into the tile frames round by ~1e-4 mm, so a point that
    # close to a face may land on its other side (a fraction ~1e-6 of these points; at most 1 in 1000 allowed)
    assert len(bad) == 0 if dt == np.float64 else len(bad) <= len(x) // 1000, (bad[:10], got[bad][:10],
                                                                                want[bad][:10])
    assert len(np.unique(want)) > 200                                     # most volumes are sampled


@pytest.mark.parametrize("which", ["host", "device"])
def test_first_step_matches_the_flat_nest(flat, which):
    """The volume a step enters is the flat nest's; the distance is the flat one or stops earlier at a cell face."""
    na = build(flat, which)
    x, u = sample(flat, 20000, 2)
    lab, d = (np.asarray(v) for v in na.next_boundary(x, u, 500.0))
    want_lab, want_d = flat.next_boundary(x, u, 500.0)
    np.testing.assert_array_equal(lab, want_lab)
    assert np.all(d > 0) and np.all(d <= want_d + 1e-9)
    same = np.isclose(d, want_d, rtol=0, atol=1e-9)
    assert same.any() and not same.all()                          # some steps stop at a cell face


def walk(na, x, u, length, dt, n_labels, max_steps=3000):
    """Straight lines walked with next_boundary: [N, L] path per label, and the steps taken."""
    x, u = np.asarray(x, dt), np.asarray(u, dt)
    left = np.asarray(length, dt).copy()
    out = np.zeros((len(x), n_labels))
    rows = np.arange(len(x))
    for step in range(max_steps):
        live = left > 0
        if not live.any():
            return out, step
        label, d = (np.asarray(v) for v in na.next_boundary(x, u, np.maximum(left, 1e-3).astype(dt)))
        d = np.where(live, np.minimum(d, left), 0).astype(dt)
        assert np.all(d[live] > 0), "a step stalled"
        np.add.at(out, (rows, label), np.where(live, d, 0.0))
        x = (x + u * d[:, None]).astype(dt)
        left = np.where(live, left - d, 0).astype(dt)
    raise AssertionError(f"{int(np.sum(left > 0))} lines not done after {max_steps} steps")


@pytest.mark.parametrize("which,dt", [("host", np.float64), ("device", np.float64), ("device", np.float32)])
def test_walked_lines_give_the_flat_paths(flat, which, dt):
    """Path per volume of lines across the planes (both turns of the tiles) and the posts: the flat own-region
    lengths within 1e-6 mm (float64) or 0.05 mm (float32, positions advanced step by step)."""
    na = build(flat, which)
    rng = np.random.default_rng(3)
    n = 400
    x = np.c_[rng.choice([-700.0, 300.0], n), rng.uniform(-380, 380, n), rng.uniform(-280, 280, n)]
    x[: n // 8] = np.c_[np.full(n // 8, -1300.0), rng.uniform(560, 640, n // 8), rng.uniform(-40, 40, n // 8)]
    u = T.unit(np.c_[np.ones(n), rng.normal(0, 0.3, (n, 2))])
    u[: n // 8] = T.unit(np.c_[np.ones(n // 8), rng.normal(0, 0.01, (n // 8, 2))])
    length = np.full(n, 400.0)
    length[: n // 8] = 2600.0
    got, _ = walk(na, x, u, length, dt, len(flat.labels))
    want = np.c_[np.zeros(n), flat.volume_columns(x, x + u * length[:, None])]
    want[:, 0] = length - want[:, 1:].sum(axis=1)                   # label 0: outside every volume
    atol = 1e-6 if dt == np.float64 else 0.05
    worst = np.abs(got - want).max(axis=0)
    assert worst.max() <= atol, [(flat.labels[k], worst[k]) for k in np.argsort(worst)[-5:]]
    hit = want[:, 1:] > 0
    for name in ("Chip", "Die", "Board", "Post"):
        cols = [k for k, v in enumerate(flat.volumes) if v[5] == name]
        assert hit[:, cols].sum() >= 10, name                     # the lines cross many elements of each array


@pytest.mark.parametrize("dt", [np.float64, np.float32])
def test_device_is_resident_and_traceable(flat, dt):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from hepsimkernels.device import audit
    na = nested_arrays(flat, ARRAYS["tiles"], xp=jnp)
    x, u = (a.astype(dt) for a in sample(flat, 256, 4))
    audit.check_device_only(jax.make_jaxpr(lambda p, q: na.next_boundary(p, q, 300.0))(x, u))
    audit.check_device_only(jax.make_jaxpr(na.locate)(x))
    lab, d = jax.jit(lambda p, q: na.next_boundary(p, q, 300.0))(x, u)
    assert d.dtype == dt and np.all(np.asarray(d) > 0)
    g = jax.grad(lambda p: jnp.sum(na.next_boundary(p, jnp.asarray(u), 300.0)[1]))(jnp.asarray(x))
    assert np.all(np.isfinite(np.asarray(g)))


@pytest.mark.parametrize("which", ["host", "device"])
def test_in_a_box_lattice(flat, which):
    """The arrays nest as the cell of a box lattice (copies of the whole nest): the flat nest in each cell."""
    xp = np if which == "host" else pytest.importorskip("jax.numpy")
    lat = BoxLattice(nested_arrays(flat, ARRAYS["tiles"], xp=xp), (0, 0, 0), (2400, 1400, 700), (2, 1, 1), xp=xp)
    x, _ = sample(flat, 5000, 5)
    x = x[np.all(np.abs(x) < [1200, 700, 350], axis=1)]
    flat_idx, lab = (np.asarray(v) for v in lat.locate(x + [2400, 0, 0]))
    np.testing.assert_array_equal(flat_idx, 1)
    np.testing.assert_array_equal(lab, flat.locate(x))


@pytest.mark.parametrize("kw,arrays,match", [
    (dict(chip_shift=(0, 2, 5, (0, 0.5, 0))), "chips", "regular grid"),
    (dict(drop_chip=(1, 4, 7)), "chips", "fill"),
    (dict(chip_shift=(0, 2, 5, (0, 0.5, 0))), "tiles", "Tile elements in Plane are not identical"),
    (dict(die_shift=(0, 1, 3, (0, 1, 0))), "chips", "Chip elements in Tile are not identical"),
    (dict(die_rmin=(0, 1, 3, 2.0)), "chips", "Chip elements in Tile are not identical"),     # same bounds
    # the turned tile is an array of its own and leaves a hole in the others' grid
    (dict(tile_rot=(90, 0, 0)), "tiles", r"Tile elements in Plane: .*do not fill their \(1, 3, 2\) grid"),
])
def test_refusals(tmp_path, kw, arrays, match):
    """Each broken rule is refused (with tiles arrayed, a tile that differs is refused before its chips are read)."""
    bad = read(tmp_path / "bad.gdml", nest(**kw))
    with pytest.raises(ValueError, match=match):
        nested_arrays(bad, ARRAYS[arrays])


@pytest.fixture(scope="module")
def flipped(tmp_path_factory):
    """The nest with each plane's second column of tiles turned 180 degrees about x (the tiles face each other)."""
    return read(tmp_path_factory.mktemp("flip") / "nest.gdml", nest(flip=True))


@pytest.mark.parametrize("which,dt", [("host", np.float64), ("device", np.float64), ("device", np.float32)])
def test_turned_elements_form_their_own_array(flipped, which, dt):
    """Tiles of one mother in two rotations: two arrays (one column each), shared by both planes; the volume at
    points, the first step and walked lines are the flat nest's."""
    flat = flipped
    na = build(flat, which)
    tiles = [i for i in na.inserts if i["name"] == "Tile"]
    assert [(i["hosts"], i["lattice"].shape) for i in tiles] == [(2, (1, 3, 1))] * 2
    for name, off in (("Die", 0), ("Chip", (0, 12, 0)), ("Tile", 0), ("Board", 0)):
        c, want = centres(flat, name, np.broadcast_to(off, 3))
        np.testing.assert_array_equal(np.asarray(na.locate(c.astype(dt))), want, err_msg=name)
    x, u = sample(flat, 20000, 5)
    got = np.asarray(na.locate(x.astype(dt)))
    bad = np.flatnonzero(got != flat.locate(x.astype(dt).astype(float)))
    assert len(bad) == 0 if dt == np.float64 else len(bad) <= len(x) // 1000
    if dt == np.float64:
        lab, d = (np.asarray(v) for v in na.next_boundary(x, u, 500.0))
        want_lab, want_d = flat.next_boundary(x, u, 500.0)
        np.testing.assert_array_equal(lab, want_lab)
        assert np.all(d > 0) and np.all(d <= want_d + 1e-9)
    rng = np.random.default_rng(6)
    n = 200
    x = np.c_[rng.choice([-700.0, 300.0], n), rng.uniform(-380, 380, n), rng.uniform(-280, 280, n)]
    u = T.unit(np.c_[np.ones(n), rng.normal(0, 0.3, (n, 2))])
    length = np.full(n, 400.0)
    got, _ = walk(na, x, u, length, dt, len(flat.labels))
    want = np.c_[np.zeros(n), flat.volume_columns(x, x + u * length[:, None])]
    want[:, 0] = length - want[:, 1:].sum(axis=1)
    assert np.abs(got - want).max() <= (1e-6 if dt == np.float64 else 0.05)


@pytest.fixture(scope="module")
def loose(tmp_path_factory):
    """Chips at y = -75, 0, 75 (pitch 75: the chip lattice box, +-112.5, reaches out of the tile, +-100) and a pin
    between chips inside the chip lattice box: the nest is valid and the arrays build."""
    return read(tmp_path_factory.mktemp("loose") / "nest.gdml", nest(pin=True, chip_y=(-75.0, 0.0, 75.0)))


@pytest.mark.parametrize("which,dt", [("host", np.float64), ("device", np.float64), ("device", np.float32)])
def test_lattice_box_may_leave_the_mother_and_hold_its_daughters(loose, which, dt):
    flat = loose
    na = build(flat, which, "tiles")
    (chips,) = [i for i in na.inserts if i["name"] == "Tile"][0]["lattice"].nav.inserts
    assert chips["lattice"].shape == (1, 3, 4)
    for name, off in (("Die", 0), ("Chip", (0, 12, 0)), ("Pin", 0), ("Board", 0)):
        c, want = centres(flat, name, np.broadcast_to(off, 3))
        np.testing.assert_array_equal(np.asarray(na.locate(c.astype(dt))), want, err_msg=name)
    x, u = sample(flat, 20000, 7)
    bad = np.flatnonzero(np.asarray(na.locate(x.astype(dt))) != flat.locate(x.astype(dt).astype(float)))
    assert len(bad) == 0 if dt == np.float64 else len(bad) <= len(x) // 1000
    if dt == np.float64:
        lab, d = (np.asarray(v) for v in na.next_boundary(x, u, 500.0))
        want_lab, want_d = flat.next_boundary(x, u, 500.0)
        np.testing.assert_array_equal(lab, want_lab)
        assert np.all(d > 0) and np.all(d <= want_d + 1e-9)
    rng = np.random.default_rng(8)
    n = 200
    x = np.c_[rng.choice([-700.0, 300.0], n), rng.uniform(-380, 380, n), rng.uniform(-280, 280, n)]
    u = T.unit(np.c_[np.ones(n), rng.normal(0, 0.3, (n, 2))])
    length = np.full(n, 400.0)
    got, _ = walk(na, x, u, length, dt, len(flat.labels))
    want = np.c_[np.zeros(n), flat.volume_columns(x, x + u * length[:, None])]
    want[:, 0] = length - want[:, 1:].sum(axis=1)
    assert np.abs(got - want).max() <= (1e-6 if dt == np.float64 else 0.05)
    pins = [k + 1 for k, v in enumerate(flat.volumes) if v[5] == "Pin"]
    assert (want[:, pins] > 0).any()                              # some lines cross a pin


def test_host_runs_in_float64(flat):
    """float32 positions on the host give the float64 result (as csg.NestedNavigator, which promotes them)."""
    na = nested_arrays(flat, ARRAYS["tiles"])
    x, u = sample(flat, 4000, 9)
    x32, u32 = x.astype(np.float32), u.astype(np.float32)
    lab, d = na.next_boundary(x32, u32, 500.0)
    want_lab, want_d = na.next_boundary(x32.astype(float), u32.astype(float), 500.0)
    np.testing.assert_array_equal(lab, want_lab)
    assert d.dtype == np.float64
    np.testing.assert_array_equal(d, want_d)


def test_unknown_name(flat):
    with pytest.raises(ValueError, match="no volume named"):
        nested_arrays(flat, ("Chip", "Wafer"))
