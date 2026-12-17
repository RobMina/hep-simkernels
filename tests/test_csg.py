"""Unit tests: exact CSG navigation (hepsimkernels.csg) on a synthetic GDML file, with analytic chords per solid kind
and boolean, and its JAX twin (csg_jax) against it: float64 in process, float32 in a subprocess (the device float is
read at import)."""
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hepsimkernels import csg, eloss, world as WD                       # noqa: E402

ENVELOPES = ("Env", "Bend")
SOLIDS = ("Ring", "Cone", "Sector", "Box", "Prism", "Holed", "Twin", "Lens", "Foil")


def gdml_tree():
    """A world with a tube envelope (|z| <= 3000, r <= 1000) holding one solid of each supported kind, each in its
    own material, and a quarter-torus envelope; an air daughter and an unsupported solid outside the envelopes are
    skipped."""
    root = ET.Element("gdml")
    mats = ET.SubElement(root, "materials")
    for name, z, a in (("H", 1, 1.00794), ("Al", 13, 26.981538)):
        e = ET.SubElement(mats, "element", name=name + "0x1", Z=str(z))
        ET.SubElement(e, "atom", unit="g/mole", value=str(a))

    def material(name, rho, mee, element):
        m = ET.SubElement(mats, "material", name=name + "0x2", state="solid")
        ET.SubElement(m, "D", unit="g/cm3", value=str(rho))
        ET.SubElement(m, "MEE", unit="eV", value=str(mee))
        ET.SubElement(m, "fraction", n="1", ref=element + "0x1")

    material("G4_Galactic", 1e-25, 21.8, "H")
    material("G4_AIR", 0.0012, 85.7, "H")
    for name in SOLIDS:
        material(name + "Al", 2.699, 166.0, "Al")
    solids, structure = ET.SubElement(root, "solids"), ET.SubElement(root, "structure")

    def solid(tag, name, **kw):
        return ET.SubElement(solids, tag, name=name, lunit="mm", aunit="deg", **{k: str(v) for k, v in kw.items()})

    def boolean(tag, name, first, second, pos=None):
        b = solid(tag, name)
        ET.SubElement(b, "first", ref=first)
        ET.SubElement(b, "second", ref=second)
        if pos is not None:
            ET.SubElement(b, "position", unit="mm", **dict(zip("xyz", map(str, pos))))

    def volume(name, mat, shape):
        v = ET.SubElement(structure, "volume", name=name + "0x3")
        ET.SubElement(v, "materialref", ref=mat + "0x2")
        ET.SubElement(v, "solidref", ref=shape)
        return v

    def place(parent, name, pos, rot=None):
        p = ET.SubElement(parent, "physvol")
        ET.SubElement(p, "volumeref", ref=name + "0x3")
        ET.SubElement(p, "position", unit="mm", **dict(zip("xyz", map(str, pos))))
        if rot is not None:
            ET.SubElement(p, "rotation", unit="deg", **dict(zip("xyz", map(str, rot))))

    solid("box", "world", x=1e5, y=1e5, z=1e5)
    solid("tube", "Env", rmin=0, rmax=1000, z=6000)
    solid("torus", "Bend", rmin=0, rmax=200, rtor=3000, startphi=0, deltaphi=90)
    solid("tube", "Ring", rmin=100, rmax=200, z=100)
    solid("cone", "Cone", rmin1=0, rmin2=0, rmax1=50, rmax2=50, z=20)
    solid("tube", "Sector", rmin=100, rmax=200, z=100, startphi=0, deltaphi=90)
    solid("box", "Box", x=100, y=60, z=40)
    prism = solid("xtru", "Prism")
    for x, y in ((0, 0), (100, 0), (0, 100)):
        ET.SubElement(prism, "twoDimVertex", x=str(x), y=str(y))
    for z in (-10, 10):
        ET.SubElement(prism, "section", zPosition=str(z), scalingFactor="1", xOffset="0", yOffset="0")
    solid("box", "Slab", x=200, y=200, z=50)
    solid("tube", "Hole", rmin=0, rmax=50, z=60)
    boolean("subtraction", "Holed", "Slab", "Hole", (0, 40, 0))
    solid("box", "Cube", x=20, y=20, z=20)
    boolean("union", "Twin", "Cube", "Cube", (100, 0, 0))
    solid("box", "Block", x=100, y=100, z=100)
    solid("tube", "Rod", rmin=0, rmax=40, z=200)
    boolean("intersection", "Lens", "Block", "Rod")
    solid("tube", "Foil", rmin=0, rmax=300, z=0.15)
    solid("box", "Pocket", x=10, y=10, z=10)
    solid("sphere", "Elsewhere", rmax=20)

    world = volume("World", "G4_Galactic", "world")
    env = volume("Env", "G4_Galactic", "Env")
    place(world, "Env", (0, 0, 0))
    volume("Bend", "G4_Galactic", "Bend")
    place(world, "Bend", (0, 0, 5000))
    for name, z, rot in (("Ring", -2500, None), ("Cone", -2000, None), ("Sector", -1500, None),
                         ("Box", -1000, (0, 0, 90)), ("Prism", -500, None), ("Holed", 0, None), ("Twin", 500, None),
                         ("Lens", 1000, None), ("Foil", 1500, None)):
        volume(name, name + "Al", name)
        place(env, name, (0, 0, z), rot)
    volume("Pocket", "G4_AIR", "Pocket")
    place(env, "Pocket", (500, 500, 2000))
    volume("Elsewhere", "SectorAl", "Elsewhere")
    place(world, "Elsewhere", (5000, 5000, 0))
    setup = ET.SubElement(root, "setup")
    ET.SubElement(setup, "world", ref="World0x3")
    return root


def write_fixture(path):
    ET.ElementTree(gdml_tree()).write(path)
    return path


@pytest.fixture(scope="module")
def nav(tmp_path_factory):
    return csg.Navigator.from_gdml(write_fixture(tmp_path_factory.mktemp("csg") / "csg.gdml"), ENVELOPES)


# (solid, chord start, chord end, length): chords through each solid with their analytic lengths
CHORDS = [
    ("Ring", (-500, 0, -2500), (500, 0, -2500), 200.0),                        # two 100 mm walls
    ("Ring", (150, 0, -2600), (150, 0, -2400), 100.0),                         # axial, through the wall
    ("Ring", (0, 0, -2600), (0, 0, -2400), 0.0),                               # axial, in the bore
    ("Cone", (0, 0, -2100), (0, 0, -1900), 20.0),
    ("Cone", (-100, 0, -2000), (100, 0, -2000), 100.0),
    ("Sector", (-500, 50, -1500), (500, 50, -1500), np.sqrt(200**2 - 50**2) - np.sqrt(100**2 - 50**2)),
    ("Sector", (-500, -50, -1500), (500, -50, -1500), 0.0),                    # outside the 0-90 deg sector
    ("Box", (0, 0, -1100), (0, 0, -900), 40.0),
    ("Box", (-200, 0, -1000), (200, 0, -1000), 60.0),                          # rotated 90 deg: local y along x
    ("Box", (0, -200, -1000), (0, 200, -1000), 100.0),
    ("Prism", (10, 10, -600), (10, 10, -400), 20.0),
    ("Prism", (-200, 50, -500), (200, 50, -500), 50.0),
    ("Prism", (-200, -1, -500), (200, -1, -500), 0.0),
    ("Holed", (-300, 40, 0), (300, 40, 0), 100.0),                             # through the placed hole's axis
    ("Holed", (-300, 0, 0), (300, 0, 0), 200.0 - 2 * np.sqrt(50**2 - 40**2)),
    ("Holed", (-300, -80, 0), (300, -80, 0), 200.0),
    ("Twin", (-300, 0, 500), (300, 0, 500), 40.0),
    ("Lens", (-300, 0, 1000), (300, 0, 1000), 80.0),
    ("Lens", (0, 0, 800), (0, 0, 1200), 100.0),
    ("Lens", (-300, 45, 1000), (300, 45, 1000), 0.0),
    ("Foil", (0, 0, 1400), (0, 0, 1600), 0.15),                                # thin disk on a long chord
    ("Foil", (-100, 0, 1400), (100, 0, 1600), 0.15 * np.sqrt(2)),
]


def chords():
    a = np.array([c[1] for c in CHORDS], float)
    b = np.array([c[2] for c in CHORDS], float)
    return a, b


SOLID_Z = np.arange(-2500.0, 2000.0, 500.0)      # the solids' placement z


def random_chords(n, seed, scale=30.0):
    """Short chords as transport steps: half spread over the envelope (and beyond it), half started near the solids
    (so many chords cross material)."""
    rng = np.random.default_rng(seed)
    far = rng.uniform([-350, -350, -3100], [350, 350, 2100], (n - n // 2, 3))
    near = np.c_[rng.uniform(-250, 250, (n // 2, 2)), rng.choice(SOLID_Z, n // 2) + rng.normal(0, 80, n // 2)]
    a = np.r_[far, near]
    return a, a + rng.normal(0, scale, (n, 3))


def check_analytic(cols, atol):
    """cols: key -> (N,) lengths of the CHORDS rows."""
    for i, (name, _, _, length) in enumerate(CHORDS):
        for key in cols:
            want = length if key == name + "Al" else 0.0
            assert abs(cols[key][i] - want) <= atol, (i, name, key, cols[key][i], want)


def test_selection(nav):
    assert nav.envelope_names == list(ENVELOPES)
    assert [s.tag for s, _, _ in nav.envelopes] == ["tube", "torus"]
    assert list(nav.materials) == [n + "Al" for n in SOLIDS]                  # no air, nothing outside the envelopes
    assert [s.tag for s, _, _, _ in nav.matter] == ["tube", "tube", "tube", "box", "xtru", "subtraction", "union",
                                                     "intersection", "tube"]
    m = nav.materials["RingAl"]
    assert isinstance(m, csg.GDMLMaterial) and m.elements == {"Al": (13.0, 26.981538)} and m.rho == 2.699
    # the GDML X0 and the eloss one agree where Z, A agree; they are separate formulas (summation order differs)
    assert m.x0_mm == pytest.approx(eloss.radiation_length_mm(m), rel=1e-12)


def test_analytic_chords(nav):
    a, b = chords()
    check_analytic(nav.columns(a, b), 1e-9)
    check_analytic(nav.columns(b, a), 1e-9)                                     # reversed chords


def test_zero_length_and_empty(nav):
    a, _ = chords()
    assert all(not v.any() for v in nav.columns(a, a).values())
    assert all(v.shape == (0,) for v in nav.columns(np.empty((0, 3)), np.empty((0, 3))).values())


def test_inside_and_safety(nav):
    c45 = 3000 / np.sqrt(2)
    x = np.array([[0, 0, 0], [999, 0, 2999], [0, 0, 3001], [1001, 0, 0], [c45, c45, 5000], [-3000, 0, 5000],
                  [150, 0, -2500]])
    np.testing.assert_array_equal(nav.inside(x), [1, 1, 0, 0, 1, 0, 1])          # material is inside an envelope
    s = nav.safety(x)
    np.testing.assert_allclose(s, [1000, 1, 0, 0, 200, 0, 500], atol=1e-6)
    with pytest.raises(ValueError, match="positions"):
        nav.inside([[0, 0, np.nan]])


def test_unsupported_solids_fail():
    def element(tag, **kw):
        return ET.Element(tag, name="s", **{k: str(v) for k, v in kw.items()})
    with pytest.raises(ValueError, match="tapered cone"):
        csg.Solid(element("cone", rmin1=0, rmin2=0, rmax1=5, rmax2=6, z=10), {})
    with pytest.raises(ValueError, match="material torus"):
        csg.Solid(element("torus", rmin=0, rmax=2, rtor=10), {})
    with pytest.raises(ValueError, match="unsupported selected solid"):
        csg.Solid(element("sphere", rmax=2), {})
    with pytest.raises(ValueError, match="units"):
        csg.Solid(element("tube", rmax=2, z=2, lunit="cm"), {})
    with pytest.raises(ValueError, match="units"):
        csg.Solid(element("tube", rmax=2, z=2, aunit="grad", deltaphi=90), {})
    with pytest.raises(ValueError, match="without aunit"):                     # Geant4 reads rad, others deg
        csg.Solid(element("tube", rmax=2, z=2, deltaphi=90), {})
    cone = csg.Solid(element("cone", rmax1=5, rmax2=5, z=10), {})              # rmin absent: 0
    assert cone.tag == "tube" and (cone.rmin, cone.rmax) == (0.0, 5.0)
    sols = {"A": element("box", x=10, y=10, z=10), "B": element("box", x=2, y=2, z=20)}
    for extra in (("firstpositionref", {"ref": "p"}), ("firstrotationref", {"ref": "r"}), ("positionref", {"ref": "p"}),
                  ("rotation", {"z": "30"}), ("rotation", {"z": "1", "unit": "grad"})):
        b = element("subtraction")
        ET.SubElement(b, "first", ref="A")
        ET.SubElement(b, "second", ref="B")
        ET.SubElement(b, extra[0], **extra[1])
        with pytest.raises(ValueError):
            csg.Solid(b, sols)


# ---------------------------------------------------------------- device twin (float64; float32 in a subprocess)

def _device(nav):
    jax = pytest.importorskip("jax")
    from hepsimkernels import csg_jax
    return jax, csg_jax.DeviceNavigator(nav)


def test_device_analytic_and_parity(nav):
    jax, dn = _device(nav)
    a, b = chords()
    cols = np.asarray(jax.jit(dn.columns)(a, b))
    assert cols.dtype == np.float64 and dn.names == list(nav.materials)
    check_analytic({k: cols[:, m] for m, k in enumerate(dn.names)}, 1e-9)
    assert [s.tag for s, *_ in dn.solids] == ["tube", "box", "xtru", "subtraction", "union", "intersection"]
    a, b = random_chords(4000, 1)
    ref = nav.columns(a, b)
    got = np.asarray(jax.jit(dn.columns)(a, b))
    for m, k in enumerate(dn.names):
        np.testing.assert_allclose(got[:, m], ref[k], rtol=1e-12, atol=1e-9)
    assert sum(ref[k].astype(bool).sum() for k in ref) > 100                # the parity sees material (138 here)
    np.testing.assert_array_equal(np.asarray(jax.jit(dn.inside)(a)), nav.inside(a))
    # the torus envelope and the envelope edges, and integer positions (computed in the device float)
    x = np.array([[0, 0, 0], [999, 0, 2999], [0, 0, 3001], [1001, 0, 0], [3000 / np.sqrt(2), 3000 / np.sqrt(2), 5000],
                  [-3000, 0, 5000], [150, 0, -2500], [3000, 0, 5150], [3000, 0, 5201]])
    np.testing.assert_array_equal(np.asarray(dn.inside(x)), nav.inside(x))
    xi = np.array([[0, 0, 0], [3000, 0, 5150], [0, 0, 4000], [150, 0, -2500]])
    np.testing.assert_array_equal(np.asarray(dn.inside(xi)), nav.inside(xi))


def test_device_zero_length_and_axial_chords_have_finite_gradients(nav):
    """Reverse-mode gradients in the chord increment, zero-length chords and chords along a tube's axis included."""
    jax, dn = _device(nav)
    import jax.numpy as jnp
    a, b = random_chords(256, 2)
    delta = b - a
    delta[::4] = 0.0
    delta[1::4] = [0.0, 0.0, 700.0]
    g = jax.grad(lambda d: jnp.sum(dn.columns_d(jnp.asarray(a), d)))(jnp.asarray(delta))
    assert np.all(np.isfinite(np.asarray(g)))


def test_safety_balls_are_inside(nav):
    """A ball of the safety radius around a point lies in the envelopes (sampled on its surface)."""
    rng = np.random.default_rng(16)
    th = rng.uniform(0, np.pi / 2, 3000)
    x = np.r_[rng.uniform([-1000, -1000, -3000], [1000, 1000, 3000], (3000, 3)),
              np.c_[(3000 + rng.uniform(-200, 200, 3000)) * np.cos(th), (3000 + rng.uniform(-200, 200, 3000)) *
                    np.sin(th), 5000 + rng.uniform(-200, 200, 3000)]]
    s = nav.safety(x)
    keep = s > 0
    assert keep.mean() > 0.5
    u = rng.normal(size=(64, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    ball = (x[keep][:, None] + 0.999 * s[keep][:, None, None] * u[None]).reshape(-1, 3)
    assert nav.inside(ball).all()


# ---------------------------------------------------------------- placements: rotations, units, first constituents

PLACED_ENV = ((100.0, -50.0, 300.0), dict(x=20, z=30, unit="deg"))   # the rotated, off-origin envelope's placement
PLACED = {   # name: (solid builder kwargs are in placed_tree), local placement in the envelope, rotation
    "Tri": ((0, 0, -600), dict(z=30, y=10, unit="deg")),
    "Ell": ((0, 0, -400), dict(z=-45, unit="degree")),
    "Pac": ((0, 0, -200), None),
    "Wide": ((0, 0, 0), dict(x=0.3, unit="radian")),
    "Moved": ((0, 0, 200), None),
}


def placed_tree():
    """A rotated, off-origin tube envelope holding asymmetric solids under rotations in several units (an xtru
    triangle, an L-shaped xtru, phi sectors of 270 deg with rmin 0 and of 3.5 rad, a subtraction with a moved and
    turned first constituent and a turned hole), a second envelope with two coaxial rings that share a radius, in a
    single-element material and a mixture; placements that lead to no envelope (an assembly, a positionref, a
    rotation without unit) are not read."""
    root = ET.Element("gdml")
    mats = ET.SubElement(root, "materials")
    for n, a in (("Zn640x1", 63.929), ("Zn660x1", 65.926)):
        i = ET.SubElement(mats, "isotope", name=n, Z="30", N=n[2:4])
        ET.SubElement(i, "atom", unit="g/mole", value=str(a))
    zn = ET.SubElement(mats, "element", name="Zn0x5")
    for n in ("Zn640x1", "Zn660x1"):
        ET.SubElement(zn, "fraction", n="0.5", ref=n)
    al = ET.SubElement(mats, "element", name="Al0x5", Z="13")
    ET.SubElement(al, "atom", unit="g/mole", value="26.981538")

    def material(name, rho, fractions=None, z=None, a=None):
        m = ET.SubElement(mats, "material", name=name + "0x2", state="solid", **({"Z": str(z)} if z else {}))
        ET.SubElement(m, "D", unit="g/cm3", value=str(rho))
        ET.SubElement(m, "MEE", unit="eV", value="300")
        if z:
            ET.SubElement(m, "atom", unit="g/mole", value=str(a))
        for ref, w in (fractions or {}).items():
            ET.SubElement(m, "fraction", n=str(w), ref=ref)

    material("G4_Galactic", 1e-25, {"Al0x5": 1})
    material("Alu", 2.699, {"Al0x5": 1})
    material("CuZ", 8.96, z=29, a=63.546)
    material("Brass", 8.5, {"CuZ0x2": 0.7, "Zn0x5": 0.3})
    solids, structure = ET.SubElement(root, "solids"), ET.SubElement(root, "structure")

    def solid(tag, name, **kw):
        return ET.SubElement(solids, tag, name=name, **{k: str(v) for k, v in kw.items()})

    def xtru(name, v):
        x = solid("xtru", name, lunit="mm")
        for px, py in v:
            ET.SubElement(x, "twoDimVertex", x=str(px), y=str(py))
        for z in (-10, 10):
            ET.SubElement(x, "section", zPosition=str(z), scalingFactor="1", xOffset="0", yOffset="0")

    solid("box", "world", x=1e5, y=1e5, z=1e5, lunit="mm")
    solid("tube", "Env2", rmin=0, rmax=600, z=2000, lunit="mm")
    solid("tube", "Env3", rmin=0, rmax=400, z=400, lunit="mm")
    xtru("Tri", [(0, 0), (100, 0), (0, 100)])
    xtru("Ell", [(0, 0), (100, 0), (100, 20), (20, 20), (20, 100), (0, 100)])
    solid("tube", "Pac", rmin=0, rmax=100, z=40, startphi=30, deltaphi=270, aunit="deg", lunit="mm")
    solid("tube", "Wide", rmin=50, rmax=100, z=40, startphi=0, deltaphi=3.5, aunit="rad", lunit="mm")
    solid("box", "Slab2", x=200, y=100, z=20, lunit="mm")
    solid("tube", "Hole2", rmin=0, rmax=30, z=40, lunit="mm")
    b = solid("subtraction", "Moved", lunit="mm")
    ET.SubElement(b, "first", ref="Slab2")
    ET.SubElement(b, "second", ref="Hole2")
    ET.SubElement(b, "position", unit="mm", x="-30", y="0", z="0")
    ET.SubElement(b, "rotation", unit="deg", x="90", y="0", z="0")
    ET.SubElement(b, "firstposition", unit="mm", x="20", y="0", z="0")
    ET.SubElement(b, "firstrotation", unit="deg", x="0", y="0", z="15")
    solid("tube", "RingA", rmin=100, rmax=200, z=40, lunit="mm")
    solid("tube", "RingB", rmin=200, rmax=300, z=40, lunit="mm")
    solid("sphere", "Far", rmax=10)

    def volume(name, mat, shape):
        v = ET.SubElement(structure, "volume", name=name + "0x3")
        ET.SubElement(v, "materialref", ref=mat + "0x2")
        ET.SubElement(v, "solidref", ref=shape)
        return v

    def place(parent, ref, pos=None, rot=None, **extra):
        p = ET.SubElement(parent, "physvol")
        ET.SubElement(p, "volumeref", ref=ref)
        if pos is not None:
            ET.SubElement(p, "position", unit="mm", **dict(zip("xyz", map(str, pos))))
        if rot is not None:
            ET.SubElement(p, "rotation", **{k: str(v) for k, v in rot.items()})
        for k, v in extra.items():
            ET.SubElement(p, k, ref=v)

    env2 = volume("Env2", "G4_Galactic", "Env2")
    for name, (pos, rot) in PLACED.items():
        volume(name, "Alu", name)
        place(env2, name + "0x3", pos, rot)
    env3 = volume("Env3", "G4_Galactic", "Env3")
    volume("RingA", "CuZ", "RingA")
    volume("RingB", "Brass", "RingB")
    place(env3, "RingA0x3")
    place(env3, "RingB0x3")
    volume("Far", "Alu", "Far")
    asm = ET.SubElement(structure, "assembly", name="Asm0x4")
    place(asm, "Far0x3")
    world = volume("World", "G4_Galactic", "world")
    place(world, "Env20x3", PLACED_ENV[0], PLACED_ENV[1])
    place(world, "Env30x3", (0, 0, 3000))
    place(world, "Asm0x4", (5000, 0, 0))
    place(world, "Far0x3", positionref="somewhere")
    place(world, "Far0x3", (0, 5000, 0), dict(z=1))
    ET.SubElement(ET.SubElement(root, "setup"), "world", ref="World0x3")
    return root


@pytest.fixture(scope="module")
def placed(tmp_path_factory):
    path = tmp_path_factory.mktemp("csgp") / "placed.gdml"
    ET.ElementTree(placed_tree()).write(path)
    return csg.Navigator.from_gdml(path, ("Env2", "Env3"))


def _local(x, pos, rot, frame=(np.zeros(3), np.eye(3))):
    """Local coordinates of global points x for a placement (pos, rot) inside a mother placed at frame (t, R): a
    local p sits at R_m @ (R @ p + pos) + t_m (world._rot's convention, as GDML placements are read)."""
    tm, Rm = frame
    units = {"degree": "deg", "radian": "rad"}
    R = WD._rot(None if rot is None else ET.Element("rotation", {k: str(units.get(v, v)) for k, v in rot.items()}))
    return ((x - tm) @ Rm - np.asarray(pos, float)) @ R


def _placed_truth(x):
    """key -> membership of global points by the solids' own local predicates."""
    renv = dict(PLACED_ENV[1])
    frame = (np.asarray(PLACED_ENV[0]), WD._rot(ET.Element("rotation", {k: str(v) for k, v in renv.items()})))
    inside = {}
    for name, (pos, rot) in PLACED.items():
        p = _local(x, pos, rot, frame)
        r, ph, az = np.hypot(p[:, 0], p[:, 1]), np.arctan2(p[:, 1], p[:, 0]), np.abs(p[:, 2])
        if name == "Tri":
            v = (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] + p[:, 1] <= 100) & (az <= 10)
        elif name == "Ell":
            v = (az <= 10) & (p[:, 0] >= 0) & (p[:, 1] >= 0) & (((p[:, 0] <= 100) & (p[:, 1] <= 20)) |
                                                               ((p[:, 0] <= 20) & (p[:, 1] <= 100)))
        elif name == "Pac":
            v = (r < 100) & (az <= 20) & (np.mod(ph - np.radians(30), 2 * np.pi) <= np.radians(270))
        elif name == "Wide":
            v = (r >= 50) & (r < 100) & (az <= 20) & (np.mod(ph, 2 * np.pi) <= 3.5)
        else:
            q = _local(p, (20, 0, 0), dict(z=15))
            h = _local(p, (-30, 0, 0), dict(x=90))
            v = (np.abs(q[:, 0]) <= 100) & (np.abs(q[:, 1]) <= 50) & (np.abs(q[:, 2]) <= 10) & \
                ~((np.hypot(h[:, 0], h[:, 1]) < 30) & (np.abs(h[:, 2]) <= 20))
        inside["Alu"] = inside.get("Alu", False) | v
    r = np.hypot(x[:, 0], x[:, 1])
    slab = np.abs(x[:, 2] - 3000) <= 20
    inside["CuZ"] = slab & (r >= 100) & (r < 200)
    inside["Brass"] = slab & (r >= 200) & (r < 300)
    return inside


def placed_chords(n, seed):
    rng = np.random.default_rng(seed)
    renv = dict(PLACED_ENV[1])
    R = WD._rot(ET.Element("rotation", {k: str(v) for k, v in renv.items()}))
    centres = np.array([pos for pos, _ in PLACED.values()], float)
    local = centres[rng.integers(0, len(centres), n)] + rng.uniform([-120, -120, -40], [120, 120, 40], (n, 3))
    rings = np.c_[rng.uniform(-320, 320, (n // 2, 2)), 3000 + rng.uniform(-40, 40, n // 2)]
    a = np.r_[local @ R.T + PLACED_ENV[0], rings]
    return a, a + rng.normal(0, 40, a.shape)


def test_placed_selection_and_materials(placed):
    assert placed.envelope_names == ["Env2", "Env3"] and list(placed.materials) == ["Alu", "CuZ", "Brass"]
    cu, brass = placed.materials["CuZ"], placed.materials["Brass"]
    assert cu.elements == {"CuZ": (29.0, 63.546)} and cu.fractions == {"CuZ": 1.0}
    assert brass.fractions == pytest.approx({"CuZ": 0.7, "Zn": 0.3})
    assert brass.elements["Zn"] == (30.0, pytest.approx((63.929 + 65.926) / 2))
    moved = [s for s, *_ in placed.matter if s.tag == "subtraction"][0]
    assert moved.first is not None


def test_placed_columns_match_the_solids(placed):
    """Columns against the solids' own local predicates sampled along the chords: rotations (deg, degree, rad,
    radian), an off-origin rotated envelope, an L-shaped xtru, wide and rmin-0 phi sectors, a moved first
    constituent; and shared-radius rings (axial chords at r = 200 belong to the outer ring)."""
    a, b = placed_chords(300, 17)
    cols = placed.columns(a, b)
    s = (np.arange(4000) + 0.5) / 4000
    L = np.linalg.norm(b - a, axis=1)
    want = {k: np.zeros(len(a)) for k in cols}
    for i in range(len(a)):
        t = _placed_truth(a[i] + s[:, None] * (b[i] - a[i]))
        for k in want:
            want[k][i] = t[k].mean() * L[i]
    for k in cols:
        np.testing.assert_allclose(cols[k], want[k], atol=8 * L.max() / 4000, err_msg=k)
    assert all((cols[k] > 1).sum() > 5 for k in cols)
    ax = placed.columns([[200.0, 0, 2900], [150.0, 0, 2900]], [[200.0, 0, 3100], [150.0, 0, 3100]])
    np.testing.assert_allclose(ax["Brass"], [40.0, 0.0])
    np.testing.assert_allclose(ax["CuZ"], [0.0, 40.0])


def test_placed_device_parity(placed):
    jax, dn = _device(placed)
    a, b = placed_chords(1000, 18)
    ref = placed.columns(a, b)
    got = np.asarray(jax.jit(dn.columns)(a, b))
    for m, k in enumerate(dn.names):
        np.testing.assert_allclose(got[:, m], ref[k], rtol=1e-12, atol=1e-9, err_msg=k)
    ax = np.asarray(dn.columns(np.array([[200.0, 0, 2900]]), np.array([[200.0, 0, 3100]])))
    np.testing.assert_allclose(ax[0], [0.0, 0.0, 40.0])                         # the outer ring, as NumPy
    np.testing.assert_array_equal(np.asarray(jax.jit(dn.inside)(a)), placed.inside(a))


def test_read_gdml_refusals(tmp_path):
    """A non-void envelope and an assembly placed under an envelope are refused."""
    t = placed_tree()
    for m in t.find("materials"):
        if m.get("name") == "G4_Galactic0x2":
            m.set("name", "Steel0x2")
    for v in t.find("structure"):
        r = v.find("materialref")
        if r is not None and r.get("ref") == "G4_Galactic0x2":
            r.set("ref", "Steel0x2")
    ET.ElementTree(t).write(tmp_path / "a.gdml")
    with pytest.raises(ValueError, match="non-void"):
        csg.read_gdml(tmp_path / "a.gdml", ("Env2",))
    t = placed_tree()
    env3 = [v for v in t.find("structure") if v.get("name") == "Env30x3"][0]
    pv = ET.SubElement(env3, "physvol")
    ET.SubElement(pv, "volumeref", ref="Asm0x4")
    ET.ElementTree(t).write(tmp_path / "b.gdml")
    with pytest.raises(ValueError, match="assembly"):
        csg.read_gdml(tmp_path / "b.gdml", ("Env3",))


def test_device_bucket_equals_every_lane(nav):
    jax, dn = _device(nav)
    a, b = random_chords(4000, 2)
    d = b - a
    every = np.asarray(jax.jit(dn.columns_d)(a, d))
    assert every.any()
    for frac in (0.5, 0.001):                       # the bucket, and the every-lane branch when it overflows
        got = np.asarray(jax.jit(lambda x, y: dn.columns_d(x, y, frac, 4))(a, d))
        np.testing.assert_allclose(got, every, rtol=1e-12, atol=1e-9)


FLOAT32_CHECK = r'''
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import jax
import jax.numpy as jnp
from hepsimkernels import precision as dprec, csg, csg_jax
from test_csg import ENVELOPES, write_fixture, random_chords, chords, check_analytic
assert dprec.SINGLE and jax.config.jax_enable_x64
nav = csg.Navigator.from_gdml(write_fixture(sys.argv[2]), ENVELOPES)
dn = csg_jax.DeviceNavigator(nav)
# analytic chords in float32 (coordinates up to 2.6 m: float32 resolves ~2.4e-4 mm there)
a, b = chords()
cols = np.asarray(dprec.jit(dn.columns)(a, b))
assert cols.dtype == np.float32, cols.dtype
check_analytic({k: cols[:, m].astype(float) for m, k in enumerate(dn.names)}, 2e-3)
# random chords: NumPy on the same float32-rounded inputs
a, b = random_chords(4000, 3)
a32, d32 = a.astype(np.float32), (b - a).astype(np.float32)
a64, d64 = a32.astype(float), d32.astype(float)
ref = nav.columns(a64, a64 + d64)
got = np.asarray(dprec.jit(dn.columns_d)(a32, d32)).astype(float)
diff = np.abs(got - np.stack([ref[k] for k in dn.names], axis=1))
total = np.stack([ref[k] for k in dn.names], axis=1).sum()
assert np.mean(diff > 1e-2) < 2e-3 and diff.sum() < 1e-3 * total, (np.mean(diff > 1e-2), diff.sum() / total)
inside = np.asarray(dprec.jit(dn.inside)(a32))
assert np.mean(inside != nav.inside(a64)) < 1e-3
# float32 with x64 on (the precision contract) gives the same bits as float32 with x64 off
# (jax.enable_x64 from JAX 0.7; jax.experimental.enable_x64 at the JAX floor, 0.6.2)
enable_x64 = getattr(jax, "enable_x64", None)
if enable_x64 is None:
    from jax.experimental import enable_x64
runs = {}
for x64 in (True, False):
    with enable_x64(x64):
        x, d = jnp.asarray(a32, jnp.float32), jnp.asarray(d32, jnp.float32)
        runs[x64] = [np.asarray(f(x, d)) for f in (jax.jit(dn.columns_d),
                                                    jax.jit(lambda x, d: dn.columns_d(x, d, 0.25, 16)))]
        runs[x64].append(np.asarray(jax.jit(dn.inside)(x)))
for on, off in zip(runs[True], runs[False]):
    assert on.dtype == off.dtype and np.array_equal(on, off)
print("ok")
'''


def test_device_float32(tmp_path):
    pytest.importorskip("jax")
    env = dict(os.environ, HEPSIMK_DEVICE_FLOAT="float32", PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "tests")]))
    out = subprocess.run([sys.executable, "-c", FLOAT32_CHECK, str(ROOT / "tests"), str(tmp_path / "csg.gdml")],
                         env=env, capture_output=True, text=True, timeout=900)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr[-3000:]
