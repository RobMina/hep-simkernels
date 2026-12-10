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
from hepsimkernels import csg, eloss                                     # noqa: E402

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


def random_chords(n, seed, scale=30.0):
    """Short chords spread over the envelope (and beyond it), as transport steps."""
    rng = np.random.default_rng(seed)
    a = rng.uniform([-350, -350, -3100], [350, 350, 2100], (n, 3))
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
    assert sum(ref[k].astype(bool).sum() for k in ref) > 200
    np.testing.assert_array_equal(np.asarray(jax.jit(dn.inside)(a)), nav.inside(a))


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
runs = {}
for x64 in (True, False):
    with jax.enable_x64(x64):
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
