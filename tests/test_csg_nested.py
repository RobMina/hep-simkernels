"""Unit tests: nested material volumes in the exact CSG navigator (csg.read_gdml_nested, csg.NestedNavigator) and its
device twin (csg_jax.DeviceNestedNavigator), on synthetic nests written as GDML.

Reference: an independent brute-force classifier of the same geometry (written from the nest's description, not
from csg.Solid) gives the point census, and chords marched in fine samples with every label change bisected give the
path per material and the next boundary. Also: analytic chords, an ND-LAr-like nest (argon inside a G10 field cage
inside a cryostat), stepping loops with transport.material_step (host) and on the device (no host callbacks),
transport_jax.StepTransport and navigator / navigator_jax with the nest as their exact model, and a flat geometry
that gives csg.Navigator's columns bit for bit. Float64 in process; float32 in a subprocess (the device float is read
at import)."""
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hepsimkernels import csg, eloss, transport as T                     # noqa: E402
from hepsimkernels import precision as dprec                              # noqa: E402

# device-vs-host tolerance [mm] of the comparisons that run in the device float (tests run in float64 by conftest; a
# float32 run, HEPSIMK_DEVICE_FLOAT=float32, rounds chord ends to ulps of ~2.5e3 mm)
DEV_ATOL, DEV_RTOL = (2e-3, 1e-5) if dprec.SINGLE else (1e-6, 1e-10)

# ---------------------------------------------------------------- the nests

ELEMENTS = {"H": (1, 1.00794), "C": (6, 12.0107), "N": (7, 14.0067), "O": (8, 15.9994), "Si": (14, 28.0855),
            "Al": (13, 26.981538), "Ar": (18, 39.948), "Fe": (26, 55.845), "Cu": (29, 63.546), "W": (74, 183.84),
            "Pb": (82, 207.2), "Ca": (20, 40.078)}
MATERIALS = {   # name: (density g/cm3, MEE eV, {element: mass fraction})
    "G4_Galactic": (1e-25, 21.8, {"H": 1.0}),
    "G4_AIR": (0.0012, 85.7, {"N": 0.76, "O": 0.24}),
    "Steel": (7.86, 286.0, {"Fe": 0.99, "C": 0.01}),
    "G10": (1.70, 96.2, {"Si": 0.28, "O": 0.40, "C": 0.28, "H": 0.04}),
    "LAr": (1.396, 188.0, {"Ar": 1.0}),
    "Alu": (2.699, 166.0, {"Al": 1.0}),
    "Copper": (8.96, 322.0, {"Cu": 1.0}),
    "Iron": (7.874, 286.0, {"Fe": 1.0}),
    "Lead": (11.35, 823.0, {"Pb": 1.0}),
    "Tungsten": (19.3, 727.0, {"W": 1.0}),
    "Concrete": (2.3, 135.2, {"O": 0.53, "Si": 0.34, "Ca": 0.13}),
}

# shapes: ("box", hx, hy, hz); ("tube", rmin, rmax, hz, phi0 deg, dphi deg);
# (boolean "subtraction" | "intersection" | "union", first, second, position of second)
CRYO_C = np.array([-1500.0, 0.0, 0.0])
VESSEL_C = np.array([1800.0, 0.0, 0.0])
RX90 = (90, 0, 0)          # used on full tubes only (their axis flips sign with the rotation convention: no matter)
# (name, material, shape, position in the mother, rotation, mother); a mother is listed before its daughters
NEST = [
    ("Hall", "G4_Galactic", ("box", 4000, 4000, 4000), (0, 0, 0), None, None),
    # ND-LAr-like: argon in a G10 cage in an insulation gap in a steel cryostat, with daughters in the argon
    ("Cryo", "Steel", ("box", 1000, 1000, 1500), tuple(CRYO_C), None, "Hall"),
    ("Gap", "G4_Galactic", ("box", 970, 970, 1470), (0, 0, 0), None, "Cryo"),
    ("Cage", "G10", ("box", 940, 940, 1440), (0, 0, 0), None, "Gap"),
    ("Argon", "LAr", ("box", 920, 920, 1420), (0, 0, 0), None, "Cage"),
    ("Rod", "Iron", ("tube", 0, 60, 500, 0, 360), (300, 0, 200), RX90, "Argon"),
    ("Pipe", "Copper", ("tube", 40, 70, 600, 0, 360), (-400, 300, -300), None, "Argon"),
    ("Plate", "Alu", ("subtraction", ("box", 150, 150, 25), ("tube", 0, 50, 30, 0, 360), (0, 40, 0)),
     (0, -500, 600), None, "Argon"),
    ("Cell", "Alu", ("box", 100, 100, 100), (-300, -400, 800), None, "Argon"),
    ("Bubble", "G4_Galactic", ("tube", 0, 80, 80, 0, 360), (0, 0, 0), None, "Cell"),
    ("Seed", "Iron", ("box", 30, 30, 30), (20, 0, 0), None, "Bubble"),
    # round nest: a hollow copper liner, an iron phi sector, booleans, in an aluminium vessel
    ("Vessel", "Alu", ("tube", 0, 600, 800, 0, 360), tuple(VESSEL_C), None, "Hall"),
    ("Liner", "Copper", ("tube", 450, 550, 750, 0, 360), (0, 0, 0), None, "Vessel"),
    ("Core", "Iron", ("tube", 100, 400, 700, 0, 90), (0, 0, 0), None, "Vessel"),
    ("Lens", "Lead", ("intersection", ("box", 150, 150, 150), ("tube", 0, 120, 300, 0, 360), (0, 0, 0)),
     (-200, -200, 0), None, "Vessel"),
    ("Twin", "Tungsten", ("union", ("box", 50, 50, 50), ("box", 50, 50, 50), (120, 0, 0)), (-250, 150, 400), None,
     "Vessel"),
    # a void volume outside material is transparent: its material daughter is a top-level volume
    ("Rack", "G4_AIR", ("box", 300, 300, 300), (0, 0, 2800), None, "Hall"),
    ("Crate", "Alu", ("box", 200, 200, 200), (0, 50, 0), None, "Rack"),
    ("Floor", "Concrete", ("box", 3900, 300, 3900), (0, -3500, 0), None, "Hall"),
]
VOID = ("G4_Galactic", "G4_AIR")


def gdml_tree(nest=NEST, envelope="Hall"):
    """GDML of a nest: a world box holding the first entry (the envelope), each entry placed in its mother."""
    root = ET.Element("gdml")
    mats = ET.SubElement(root, "materials")
    for name, (z, a) in ELEMENTS.items():
        e = ET.SubElement(mats, "element", name=name + "0x1", Z=str(z))
        ET.SubElement(e, "atom", unit="g/mole", value=str(a))
    for name, (rho, mee, fr) in MATERIALS.items():
        m = ET.SubElement(mats, "material", name=name + "0x2", state="solid")
        ET.SubElement(m, "D", unit="g/cm3", value=str(rho))
        ET.SubElement(m, "MEE", unit="eV", value=str(mee))
        for el, w in fr.items():
            ET.SubElement(m, "fraction", n=str(w), ref=el + "0x1")
    solids, structure = ET.SubElement(root, "solids"), ET.SubElement(root, "structure")
    count = [0]

    def solid(shape):
        count[0] += 1
        name = f"s{count[0]}"
        if shape[0] == "box":
            ET.SubElement(solids, "box", name=name, lunit="mm", x=str(2 * shape[1]), y=str(2 * shape[2]),
                          z=str(2 * shape[3]))
        elif shape[0] == "tube":
            ET.SubElement(solids, "tube", name=name, lunit="mm", aunit="deg", rmin=str(shape[1]), rmax=str(shape[2]),
                          z=str(2 * shape[3]), startphi=str(shape[4]), deltaphi=str(shape[5]))
        else:
            a, b = solid(shape[1]), solid(shape[2])
            e = ET.SubElement(solids, shape[0], name=name, lunit="mm")
            ET.SubElement(e, "first", ref=a)
            ET.SubElement(e, "second", ref=b)
            ET.SubElement(e, "position", unit="mm", **dict(zip("xyz", map(str, shape[3]))))
        return name

    ET.SubElement(solids, "box", name="world", lunit="mm", x="1e5", y="1e5", z="1e5")
    vols = {}
    world = ET.Element("volume", name="World0x3")
    ET.SubElement(world, "materialref", ref="G4_Galactic0x2")
    ET.SubElement(world, "solidref", ref="world")
    for name, mat, shape, pos, rot, mother in nest:
        v = ET.Element("volume", name=name + "0x3")
        ET.SubElement(v, "materialref", ref=mat + "0x2")
        ET.SubElement(v, "solidref", ref=solid(shape))
        vols[name] = v
        p = ET.SubElement(world if mother is None else vols[mother], "physvol")
        ET.SubElement(p, "volumeref", ref=name + "0x3")
        ET.SubElement(p, "position", unit="mm", **dict(zip("xyz", map(str, pos))))
        if rot is not None:
            ET.SubElement(p, "rotation", unit="deg", **dict(zip("xyz", map(str, rot))))
    for name, *_ in reversed(nest):      # a volume must precede the volumes that place it (Geant4's reader)
        structure.append(vols[name])
    structure.append(world)
    ET.SubElement(ET.SubElement(root, "setup"), "world", ref="World0x3")
    return root


def write(path, nest=NEST):
    ET.ElementTree(gdml_tree(nest)).write(path)
    return str(path)


@pytest.fixture(scope="module")
def gdml(tmp_path_factory):
    return write(tmp_path_factory.mktemp("nested") / "nested.gdml")


@pytest.fixture(scope="module")
def nav(gdml):
    return csg.NestedNavigator.from_gdml(gdml, ("Hall",))


# ---------------------------------------------------------------- the brute-force reference

def _rot(rot):
    if rot is None:
        return np.eye(3)
    a = np.radians(rot[0])
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def ref_inside(shape, p):
    if shape[0] == "box":
        return np.all(np.abs(p) <= np.array(shape[1:4]), axis=1)
    if shape[0] == "tube":
        r = np.hypot(p[:, 0], p[:, 1])
        ok = (r >= shape[1]) & (r < shape[2]) & (np.abs(p[:, 2]) <= shape[3])
        if shape[5] < 360:
            phi = np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360
            ok &= ((phi - shape[4]) % 360) <= shape[5]
        return ok
    a, b = ref_inside(shape[1], p), ref_inside(shape[2], p - np.array(shape[3], float))
    return {"subtraction": a & ~b, "intersection": a & b, "union": a | b}[shape[0]]


class Reference:
    """The nest below the envelope classified straight from its description: label i + 1 is the i-th listed volume
    below the envelope that is material or lies inside material (the transparent void volumes are not labels)."""

    def __init__(self, nest=NEST):
        frames, self.entries = {}, []
        mat_ancestor = {}
        for name, mat, shape, pos, rot, mother in nest:
            R = _rot(rot)
            if mother is None:
                frames[name] = (np.eye(3), np.zeros(3))
                mat_ancestor[name] = None
                continue
            Rm, tm = frames[mother]
            frames[name] = (Rm @ R, tm + Rm @ np.array(pos, float))
            void = mat in VOID
            anc = mat_ancestor[mother]
            if not void or anc is not None:
                self.entries.append((name, None if void else mat, shape, *frames[name], anc))
                mat_ancestor[name] = len(self.entries) - 1
            else:
                mat_ancestor[name] = None
        self.depth = []
        for *_, parent in self.entries:
            self.depth.append(0 if parent is None else self.depth[parent] + 1)
        self.materials = [e[1] for e in self.entries]

    def locate(self, x):
        best = np.zeros(len(x), np.int64)
        bdepth = np.full(len(x), -1)
        ins = []
        for i, (_, _, shape, R, t, parent) in enumerate(self.entries):
            c = ref_inside(shape, (x - t) @ R)
            if parent is not None:
                c &= ins[parent]
            ins.append(c)
            take = c & (self.depth[i] >= bdepth)
            best[take], bdepth[take] = i + 1, self.depth[i]
        return best

    def segments(self, a, b, samples=6000):
        """[(start, end, label)] mm along the chord a -> b: labels at fine samples, every change bisected."""
        L = np.linalg.norm(b - a)
        s = np.linspace(0.0, 1.0, samples + 1)
        lab = self.locate(a + s[:, None] * (b - a))
        edges = [0.0]
        for j in np.flatnonzero(lab[1:] != lab[:-1]):
            lo, hi = s[j], s[j + 1]
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if self.locate((a + mid * (b - a))[None])[0] == lab[j]:
                    lo = mid
                else:
                    hi = mid
            edges.append(0.5 * (lo + hi))
        edges.append(1.0)
        e = np.array(edges)
        mids = self.locate(a + (0.5 * (e[1:] + e[:-1]))[:, None] * (b - a))
        return [(e[k] * L, e[k + 1] * L, mids[k]) for k in range(len(mids)) if e[k + 1] > e[k]]

    def columns(self, a, b):
        out = {}
        for s0, s1, lab in self.segments(a, b):
            m = self.materials[lab - 1] if lab else None
            if m is not None:
                out[m] = out.get(m, 0.0) + (s1 - s0)
        return out

    def next_boundary(self, x, u, smax):
        """(label, distance) of a step: the first segment's label and its end (merging equal labels)."""
        seg = self.segments(x, x + u * smax)
        return seg[0][2], seg[0][1]


REF = Reference()


def random_points(n, seed):
    """Points over both nests and the crate (half spread over their boxes, half near the inner daughters)."""
    rng = np.random.default_rng(seed)
    boxes = [(CRYO_C - [1010, 1010, 1510], CRYO_C + [1010, 1010, 1510]), (VESSEL_C - 610, VESSEL_C + 610),
             (np.array([-210, -160, 2590]), np.array([210, 260, 3010]))]
    centres = [CRYO_C + c for c in ([300, 0, 200], [-400, 300, -300], [0, -500, 600], [-300, -400, 800])] + \
              [VESSEL_C + c for c in ([200, 200, 0], [-200, -200, 0], [-250, 150, 400], [500, 0, 0])]
    k = rng.integers(0, len(boxes), n - n // 2)
    lo = np.array([boxes[i][0] for i in k])
    hi = np.array([boxes[i][1] for i in k])
    far = lo + rng.uniform(0, 1, (len(k), 3)) * (hi - lo)
    near = np.array(centres)[rng.integers(0, len(centres), n // 2)] + rng.normal(0, 120, (n // 2, 3))
    return np.r_[far, near]


def random_chords(n, seed, scale=60.0):
    rng = np.random.default_rng(seed + 1000)
    a = random_points(n, seed)
    return a, a + rng.normal(0, scale, (n, 3))


def unit(v):
    return v / np.linalg.norm(v, axis=1)[:, None]


# ---------------------------------------------------------------- reading the nest

def test_read_nested(nav):
    names = [v[5] for v in nav.volumes]
    assert names == ["Cryo", "Gap", "Cage", "Argon", "Rod", "Pipe", "Plate", "Cell", "Bubble", "Seed", "Vessel",
                     "Liner", "Core", "Lens", "Twin", "Crate", "Floor"]
    assert nav.envelope_names == ["Hall"]
    keys = [v[3] for v in nav.volumes]
    assert keys[1] is None and keys[8] is None and None not in keys[:1] + keys[2:8] + keys[9:]
    assert list(nav.parent) == [-1, 0, 1, 2, 3, 3, 3, 3, 7, 8, -1, 10, 10, 10, 10, -1, -1]
    assert list(nav.depth[:10]) == [0, 1, 2, 3, 4, 4, 4, 4, 5, 6]
    assert nav.labels[2] == "Gap|void" and nav.labels[4] == "Argon|LAr"
    assert [nav.material_index[i] >= 0 for i in (0, 2, 4)] == [False, False, True]
    assert set(nav.materials) == {"Steel", "G10", "LAr", "Iron", "Copper", "Alu", "Lead", "Tungsten", "Concrete"}
    assert [e[0] for e in REF.entries] == names                      # the reference labels are the navigator's


def test_flat_reader_still_refuses_nesting(gdml):
    with pytest.raises(ValueError, match="nested selected material volumes are unsupported"):
        csg.read_gdml(gdml, ("Hall",))


def test_material_envelope_is_the_top_of_its_nest(tmp_path):
    """A non-void envelope is a material volume (read_gdml refuses it)."""
    nest = [e for e in NEST if e[0] in ("Cryo", "Gap", "Cage", "Argon")]
    nest = [("Cryo", "Steel", nest[0][2], (0, 0, 0), None, None)] + nest[1:]
    path = write(tmp_path / "cryo.gdml", nest)
    nv = csg.NestedNavigator.from_gdml(path, ("Cryo",))
    assert [v[5] for v in nv.volumes] == ["Cryo", "Gap", "Cage", "Argon"] and list(nv.parent) == [-1, 0, 1, 2]
    x = np.array([[0, 0, 0], [0, 0, 1460], [0, 0, 1490], [0, 0, 1430], [0, 0, 1600]], float)
    assert list(nv.locate(x)) == [4, 2, 1, 3, 0]
    assert list(nv.inside(x)) == [True] * 4 + [False]
    with pytest.raises(ValueError, match="non-void"):
        csg.read_gdml(path, ("Cryo",))


def test_bad_tree():
    with pytest.raises(ValueError, match="follow its mother"):
        csg.NestedNavigator([], [(None, np.eye(3), np.zeros(3), None, 0, "A")], {})


def test_nest_is_not_flat_matter(nav):
    """The flat device navigator cannot take a nest (it would count mothers and daughters twice)."""
    with pytest.raises(AttributeError, match="DeviceNestedNavigator"):
        nav.matter
    pytest.importorskip("jax")
    from hepsimkernels import csg_jax
    with pytest.raises(AttributeError):
        csg_jax.DeviceNavigator(nav)


def test_exact_builder_names_and_void(gdml, tmp_path):
    build = csg.nested_exact_builder()
    with pytest.raises(ValueError, match="not placed"):
        build(gdml, "Nowhere", None, None)
    with pytest.raises(ValueError, match="material volume"):
        csg.NestedExact(csg.NestedNavigator([], [], {}))
    # the builder's void rule is the pieces' (gdml.VACUUM_MATERIALS, a case-sensitive expression): 'Air' is material
    # there, and void under csg's default substrings
    from hepsimkernels import gdml as GD
    assert csg._is_void("G4_AIR", GD.VACUUM_MATERIALS) and not csg._is_void("Air", GD.VACUUM_MATERIALS)
    assert csg._is_void("Air", csg.VOID_MATERIALS)
    # copy indices: the exact volume and the keys use the leaf name without them
    nest = [(n + ("_3" if n in ("Cryo", "Argon") else ""), *rest) for n, *rest in nd_nest()]
    nest = [(n, m, sh, p, r, None if mo is None else mo + ("_3" if mo in ("Cryo", "Argon") else ""))
            for n, m, sh, p, r, mo in nest]
    path = write(tmp_path / "copy.gdml", nest)
    from hepsimkernels import navigator as N
    ex = csg.nested_exact_builder(copy=GD.COPY_INDICES)(path, "Cryo", None, None)
    assert ex.keys == ["Argon|LAr", "Cage|G10", "Cryo|Steel"]
    assert ex.locate_layer(CRYO_C)[0] == 1 + ex.keys.index("Argon|LAr")      # one point, as navigator.locate allows
    geom = N.Navigator.from_gdml(path, mothers="Hall", exact_volume="Cryo", copy=GD.COPY_INDICES,
                                 exact_builder=csg.nested_exact_builder(copy=GD.COPY_INDICES))
    assert geom.labels[geom.locate(CRYO_C[None])[0]] == "Argon|LAr"


# ---------------------------------------------------------------- census, chords and boundaries (float64, host)

def test_point_census(nav):
    rng = np.random.default_rng(1)
    x = np.r_[random_points(20000, 1), CRYO_C + [-300, -400, 800] + rng.uniform(-100, 100, (1000, 3)),
              rng.uniform([-3950, -3850, -3950], [3950, -3150, 3950], (500, 3))]        # the cell; the floor
    got, want = nav.locate(x), REF.locate(x)
    np.testing.assert_array_equal(got, want)
    counts = np.bincount(got, minlength=len(nav.labels))
    assert np.all(counts[1:] > 5), dict(zip(nav.labels, counts))       # every volume, void ones included, is seen


# (chord start, chord end, {material: length}) with analytic lengths
_R = 1840.0 - 1000.0
CHORDS = [
    (CRYO_C + [-1500, 0, 0], CRYO_C + [1500, 0, 0], {"Steel": 60.0, "G10": 40.0, "LAr": 1840.0}),
    (CRYO_C + [300, -1500, 200], CRYO_C + [300, 1500, 200], {"Steel": 60.0, "G10": 40.0, "LAr": _R, "Iron": 1000.0}),
    (CRYO_C + [-400, 300, -2000], CRYO_C + [-400, 300, 2000], {"Steel": 60.0, "G10": 40.0, "LAr": 2840.0}),
    (CRYO_C + [-345, 300, -2000], CRYO_C + [-345, 300, 2000],
     {"Steel": 60.0, "G10": 40.0, "LAr": 1640.0, "Copper": 1200.0}),
    (CRYO_C + [0, -600, 0], CRYO_C + [0, -600, 1000], {"LAr": 950.0, "Alu": 50.0}),    # the plate, off its hole
    (CRYO_C + [0, -460, 0], CRYO_C + [0, -460, 1000], {"LAr": 1000.0}),                # the plate's hole axis
    (CRYO_C + [-340, -400, 600], CRYO_C + [-340, -400, 1000],              # cell and its void bubble, beside the seed
     {"LAr": 200.0, "Alu": 40.0}),
    (CRYO_C + [-280, -400, 600], CRYO_C + [-280, -400, 1000], {"LAr": 200.0, "Alu": 40.0, "Iron": 60.0}),
    (VESSEL_C + [-700, 200, 0], VESSEL_C + [700, 200, 0],
     {"Copper": 2 * (np.sqrt(550**2 - 200**2) - np.sqrt(450**2 - 200**2)), "Iron": np.sqrt(400**2 - 200**2),
      "Alu": 2 * np.sqrt(600**2 - 200**2) - 2 * (np.sqrt(550**2 - 200**2) - np.sqrt(450**2 - 200**2))
      - np.sqrt(400**2 - 200**2)}),
    (VESSEL_C + [-200, -200, -900], VESSEL_C + [-200, -200, 900], {"Alu": 1600.0 - 300.0, "Lead": 300.0}),
    (VESSEL_C + [-400, 150, 400], VESSEL_C + [0, 150, 400], {"Alu": 200.0, "Tungsten": 200.0}),  # union, gap
    (np.array([0, 0, 2400.0]), np.array([0, 0, 3200.0]), {"Alu": 400.0}),  # the crate in the transparent rack
]


def test_analytic_chords(nav):
    a = np.array([c[0] for c in CHORDS], float)
    b = np.array([c[1] for c in CHORDS], float)
    cols = nav.columns(a, b)
    for i, (_, _, want) in enumerate(CHORDS):
        for m in nav.materials:
            assert abs(cols[m][i] - want.get(m, 0.0)) < 1e-9, (i, m, cols[m][i], want.get(m, 0.0))


def test_chords_against_brute_force(nav):
    a, b = random_chords(400, 2)
    cols = nav.columns(a, b)
    worst = []
    for i in range(len(a)):
        ref = REF.columns(a[i], b[i])
        worst.append(max(abs(cols[m][i] - ref.get(m, 0.0)) for m in nav.materials))
    worst = np.array(worst)
    # the reference finds boundaries to ~1e-12 of the chord; it can only miss a grazing piece under its 0.02 mm
    # sample spacing
    assert np.mean(worst < 1e-8) > 0.99 and worst.max() < 0.05, (np.mean(worst < 1e-8), worst.max())
    assert sum(np.count_nonzero(cols[m]) for m in cols) > 300


def test_moments(nav):
    a, b = random_chords(300, 3)
    L, m1, m2 = nav.volume_columns(a, b, moments=True)
    np.testing.assert_array_equal(L, nav.volume_columns(a, b))
    length = np.linalg.norm(b - a, axis=1)
    for i in range(60):
        segs = REF.segments(a[i], b[i])
        want = np.zeros((3, len(nav.volumes)))
        for s0, s1, lab in segs:
            if lab:
                want[:, lab - 1] += (s1 - s0, (s1**2 - s0**2) / 2, (s1**3 - s0**3) / 3)
        got = np.stack([L[i], m1[i], m2[i]])
        tol = 1e-7 * np.array([[1.0], [length[i]], [length[i] ** 2]])
        assert np.all(np.abs(got - want) <= tol), (i, got, want)


def test_next_boundary(nav):
    x, _ = random_chords(400, 4)
    u = unit(np.random.default_rng(5).normal(size=x.shape))
    label, dist = nav.next_boundary(x, u, 300.0)
    np.testing.assert_array_equal(label, nav.locate(x))                 # off the boundaries: the point's own volume
    ok = []
    for i in range(len(x)):
        lab, d = REF.next_boundary(x[i], u[i], 300.0)
        ok.append(lab == label[i] and abs(d - dist[i]) < 1e-8)
    assert np.mean(ok) > 0.99, np.mean(ok)
    bad = ~((dist > 0) & (dist <= 300.0))
    assert not bad.any(), (np.flatnonzero(bad), dist[bad] - 300.0)
    assert np.mean(dist < 300.0) > 0.3


def test_next_boundary_on_faces(nav):
    """A point on a face goes to the side its direction leads into; stepping never stalls."""
    x = np.array([CRYO_C + [920, 0, 0]] * 2 + [CRYO_C + [940, 0, 0]] * 2 + [VESSEL_C + [550, 0, 0]] * 2)
    u = np.array([[1, 0, 0], [-1, 0, 0]] * 3, float)
    label, dist = nav.next_boundary(x, u, 3000.0)
    want = [nav.labels.index(k) for k in ("Cage|G10", "Argon|LAr", "Gap|void", "Cage|G10", "Vessel|Alu",
                                          "Liner|Copper")]
    assert list(label) == want
    np.testing.assert_allclose(dist, [20, 1840, 30, 20, 50, 100], atol=1e-9)
    # a step shorter than the push keeps its volume (only surface roots snap, never the step's end)
    lab_short, d_short = nav.next_boundary(x, u, 1e-13)
    np.testing.assert_array_equal(lab_short, label)
    np.testing.assert_allclose(d_short, 1e-13, rtol=1e-12)
    inner = CRYO_C[None] + [[0, 0, 0]]
    lab, d = nav.next_boundary(inner, np.array([[1.0, 0, 0]]), 1e-14, push=1.0)
    assert nav.labels[lab[0]] == "Argon|LAr" and abs(d[0] - 1e-14) < 1e-26


def test_stepping_loop_with_material_step(nav):
    """A host stepping loop: next_boundary limits steps, transport.material_step takes them. Without scattering the
    path per material equals the chord columns; with it, muons lose the mean dE/dx of their columns."""
    rng = np.random.default_rng(6)
    n = 200
    x0 = CRYO_C + np.c_[rng.uniform(-800, 800, (n, 2)), np.full(n, -1550.0)]
    u = unit(np.c_[rng.normal(0, 0.15, (n, 2)), np.ones(n)])
    total = 3200.0
    want = nav.columns(x0, x0 + u * total)
    names = list(nav.materials)
    path = np.zeros((n, len(names)))
    x, done, steps = x0.copy(), np.zeros(n), 0
    while np.any(done < total - 1e-9):
        label, d = nav.next_boundary(x, u, np.maximum(total - done, 1e-12))
        d = np.where(done < total - 1e-9, d, 0.0)
        m = nav.material_index[label]
        np.add.at(path, (np.flatnonzero(m >= 0), m[m >= 0]), d[m >= 0])
        x, done, steps = x + u * d[:, None], done + d, steps + 1
        assert steps < 200
    for j, k in enumerate(names):
        np.testing.assert_allclose(path[:, j], want[k], rtol=0, atol=1e-8)
    # material_step on the same lanes: 3 GeV/c muons, steps of at most 20 mm in material, restricted loss (1 MeV)
    p = u * 3000.0
    x, xx0 = x0.copy(), np.zeros(n)
    for _ in range(2000):
        live = np.all(np.abs(x - CRYO_C) < [1100, 1100, 1600], axis=1)
        if not live.any():
            break
        idx = np.flatnonzero(live)
        dirn = unit(p[idx])
        label, d = nav.next_boundary(x[idx], dirn, 50.0)
        m = nav.material_index[label]
        d = np.where(m >= 0, np.minimum(d, 20.0), d)
        frac = np.ones(len(idx))
        for j, k in enumerate(names):
            sel = m == j
            if sel.any():
                after, f, stopped = T.material_step(rng, nav.materials[k], p[idx[sel]], eloss.MMU, d[sel],
                                                    xx0[idx[sel]], tcut=1.0)
                assert not stopped.any()
                p[idx[sel]], frac[sel] = after, f
                xx0[idx[sel]] += d[sel] / nav.materials[k].x0_mm
        x[idx] = x[idx] + dirn * (d * frac)[:, None]
    else:
        raise AssertionError("the material_step loop did not finish")
    loss = np.sqrt(3000.0**2 + eloss.MMU**2) - np.sqrt(np.sum(p**2, 1) + eloss.MMU**2)
    assert np.all(loss > 0)
    expect = sum(np.mean(want[k]) * float(eloss.dedx_restricted(nav.materials[k], 3000.0, 1.0)) for k in names)
    assert abs(np.mean(loss) / expect - 1) < 0.05, (np.mean(loss), expect)


def test_flat_geometry_matches_navigator():
    """Without nesting the nested navigator gives csg.Navigator's columns bit for bit (the existing csg fixture)."""
    import test_csg as TC
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path = TC.write_fixture(Path(tmp) / "csg.gdml")
        flat = csg.Navigator.from_gdml(path, TC.ENVELOPES)
        nested = csg.NestedNavigator.from_gdml(path, TC.ENVELOPES)
        names, vac, matter, mats = csg.read_gdml(path, TC.ENVELOPES)
        n2, vac2, vols, mats2 = csg.read_gdml_nested(path, TC.ENVELOPES)
    assert n2 == names and list(mats2) == list(mats) and all(v[4] == -1 for v in vols)
    assert [(v[3], v[0].tag) for v in vols] == [(k, s.tag) for s, R, t, k in matter]
    for (s, R, t, k), v in zip(matter, vols):
        assert np.array_equal(R, v[1]) and np.array_equal(t, v[2])
    a, b = TC.random_chords(4000, 1)
    ref, got = flat.columns(a, b), nested.columns(a, b)
    assert list(ref) == list(got)
    for k in ref:
        assert np.array_equal(ref[k], got[k]), k
    x = TC.random_chords(2000, 2)[0]
    np.testing.assert_array_equal(nested.inside(x), flat.inside(x))
    np.testing.assert_array_equal(nested.safety(x), flat.safety(x))


# ---------------------------------------------------------------- navigator (pieces) with the nest as its exact model

def test_navigator_exact_model(gdml):
    from hepsimkernels import navigator as N
    geom = N.Navigator.from_gdml(gdml, mothers="Hall", exact_volume="Cryo",
                                 exact_builder=csg.nested_exact_builder())
    nest = geom.exact.nested
    assert [v[5] for v in nest.volumes] == ["Cryo", "Gap", "Cage", "Argon", "Rod", "Pipe", "Plate", "Cell", "Bubble",
                                            "Seed"]
    assert geom.exact.keys == sorted({"Cryo|Steel", "Cage|G10", "Argon|LAr", "Rod|Iron", "Pipe|Copper", "Plate|Alu",
                                      "Cell|Alu", "Seed|Iron"})
    x = random_points(6000, 7)
    inner = np.all(np.abs(x - CRYO_C) < [1000, 1000, 1500], axis=1)
    got = np.array(geom.labels)[geom.locate(x)]
    want = np.array(["vacuum"] + [f"{e[0]}|{e[1]}" if e[1] else "vacuum" for e in REF.entries])[REF.locate(x)]
    np.testing.assert_array_equal(got[inner], want[inner])
    # columns: the exact nest plus the vessel's polygon pieces; inside the cryostat's box only the nest
    a, b = random_chords(500, 8)
    in_cryo = np.all(np.abs(np.r_[[a], [b]] - CRYO_C) < [1000, 1000, 1500], axis=(0, 2))
    cols = geom.columns(a, b)
    ref = nest.columns(a, b)
    for k in nest.materials:
        lab = [i for i, l in enumerate(geom.labels) if l.endswith("|" + k)]
        np.testing.assert_allclose(cols[in_cryo][:, lab].sum(1), ref[k][in_cryo], rtol=1e-12, atol=1e-9)


# ---------------------------------------------------------------- device twin (float64; float32 in a subprocess)

def _device(nav):
    jax = pytest.importorskip("jax")
    from hepsimkernels import csg_jax
    return jax, csg_jax.DeviceNestedNavigator(nav)


def test_device_parity(nav):
    jax, dn = _device(nav)
    assert dn.names == list(nav.materials) and dn.labels == nav.labels
    x = random_points(20000, 11)
    np.testing.assert_array_equal(np.asarray(jax.jit(dn.locate)(x)), REF.locate(x))
    a, b = random_chords(4000, 12)
    ref = nav.columns(a, b)
    got = np.asarray(jax.jit(dn.columns)(a, b))
    assert got.dtype == np.float64
    for m, k in enumerate(dn.names):
        np.testing.assert_allclose(got[:, m], ref[k], rtol=1e-12, atol=1e-9)
    L, m1, m2 = nav.volume_columns(a, b, moments=True)
    gL, g1, g2 = (np.asarray(v) for v in jax.jit(lambda p, q: dn.volume_columns_d(p, q - p, True))(a, b))
    for g, r in ((gL, L), (g1, m1), (g2, m2)):
        np.testing.assert_allclose(g, r, rtol=1e-11, atol=1e-6)
    ca = np.array([c[0] for c in CHORDS], float)
    cb = np.array([c[1] for c in CHORDS], float)
    ac = np.asarray(dn.columns(ca, cb))
    for i, (_, _, want) in enumerate(CHORDS):
        for m, k in enumerate(dn.names):
            assert abs(ac[i, m] - want.get(k, 0.0)) < 1e-9, (i, k)
    u = unit(np.random.default_rng(13).normal(size=a.shape))
    hl, hd = nav.next_boundary(a, u, 300.0)
    dl, dd = (np.asarray(v) for v in jax.jit(lambda p, q: dn.next_boundary(p, q, 300.0))(a, u))
    np.testing.assert_array_equal(dl, hl)
    np.testing.assert_allclose(dd, hd, rtol=1e-12, atol=1e-9)


def device_walk(dn, total):
    """A device stepping loop (lax.while_loop) of straight lanes: next_boundary limits the steps, path per material."""
    import jax
    import jax.numpy as jnp
    M = len(dn.names)
    mat = jnp.asarray(dn.material_index)

    def walk(x, u):
        def body(st):
            x, done, path, k = st
            rem = jnp.maximum(total - done, 1e-6)
            lab, d = dn.next_boundary(x, u, rem)
            d = jnp.where(done < total - 1e-6, d, 0.0)
            m = mat[lab]
            path = path + jnp.where((m[:, None] == jnp.arange(M)[None]), d[:, None], 0.0)
            return x + u * d[:, None], done + d, path, k + 1

        st = (x, jnp.zeros(x.shape[0], x.dtype), jnp.zeros((x.shape[0], M), x.dtype), jnp.int32(0))
        return jax.lax.while_loop(lambda s: jnp.any(s[1] < total - 1e-6) & (s[3] < 400), body, st)
    return walk


def test_device_stepping_loop_is_resident(nav):
    jax, dn = _device(nav)
    from hepsimkernels.device import audit
    rng = np.random.default_rng(14)
    n, total = 500, 3000.0
    x0 = CRYO_C + np.c_[rng.uniform(-800, 800, (n, 2)), np.full(n, -1550.0)]
    u = unit(np.c_[rng.normal(0, 0.2, (n, 2)), np.ones(n)])
    walk = device_walk(dn, total)
    audit.check_device_only(jax.make_jaxpr(walk)(x0, u))
    audit.check_device_only(jax.make_jaxpr(dn.columns)(x0, x0 + u))
    audit.check_device_only(jax.make_jaxpr(dn.locate)(x0))
    x, done, path, k = jax.jit(walk)(x0, u)
    assert int(k) < 400
    ref = nav.columns(x0, x0 + u * total)
    for m, key in enumerate(dn.names):
        np.testing.assert_allclose(np.asarray(path)[:, m], ref[key], rtol=0, atol=1e-6)


def nd_nest():
    return [("Hall", "G4_Galactic", ("box", 4000, 4000, 4000), (0, 0, 0), None, None)] + \
        [e for e in NEST if e[0] in ("Cryo", "Gap", "Cage", "Argon")]


def nd_pieces():
    """The ND-LAr-like nest as world pieces: each shell of the box nest as six slabs (no overlaps)."""
    pieces = []

    def shell(mat, outer, inner):
        o, i = np.array(outer, float), np.array(inner, float)
        for ax in range(3):
            for sg in (-1, 1):
                lo, hi = -o.copy(), o.copy()
                for b in range(ax):                  # earlier axes' slabs own the corners
                    lo[b], hi[b] = -i[b], i[b]
                if sg < 0:
                    hi[ax] = -i[ax]
                else:
                    lo[ax] = i[ax]
                lo, hi = lo + CRYO_C, hi + CRYO_C
                planes = [[1, 0, 0, hi[0]], [-1, 0, 0, -lo[0]], [0, 1, 0, hi[1]], [0, -1, 0, -lo[1]],
                          [0, 0, 1, hi[2]], [0, 0, -1, -lo[2]]]
                pieces.append((mat, planes, lo, hi))

    shell("Steel", (1000, 1000, 1500), (970, 970, 1470))
    shell("G10", (940, 940, 1440), (920, 920, 1420))
    lo, hi = CRYO_C - [920, 920, 1420], CRYO_C + [920, 920, 1420]
    pieces.append(("LAr", [[1, 0, 0, hi[0]], [-1, 0, 0, -lo[0]], [0, 1, 0, hi[1]], [0, -1, 0, -lo[1]],
                           [0, 0, 1, hi[2]], [0, 0, -1, -lo[2]]], lo, hi))
    return pieces


def mean_loss(key, c, p, step, tcut, mean=None):
    """A slab_loss sampler with no fluctuations: dE/dx at the slice's starting |p| times its length (tcut as given),
    or the mean slab_loss passes with the dE/dx corrections."""
    from hepsimkernels import eloss_jax
    return eloss_jax.dedx_restricted(c, p, tcut) * step if mean is None else mean


def nd_lane_report(i, a, b, nv, dn, world):
    """One lane of the two ND transports, for a failure message: per segment its start, length and |p| at its start
    in both, how far apart the two transports' segment starts are (float32 ulps of the coordinate, largest axis), and
    where they differ by more than 1e-3 mm, the columns along the navigator transport's segment from the device
    navigator, the device pieces and the host float64 nest."""
    from hepsimkernels import world_jax as WJ
    sa = [np.asarray(v)[np.asarray(a[0][0]) == i] for v in a[0][1:]]
    sb = [np.asarray(v)[np.asarray(b[0][0]) == i] for v in b[0][1:]]
    x0, u, ln = (np.asarray(v, float) for v in sa[:3])
    o, d, L = (np.asarray(v, dprec.FLOAT) for v in (x0, u, ln))
    nav = np.asarray(dn.column_moments(o, d, L)[0])
    pcs = np.asarray(WJ.column(o, d, L, *world, len(dn.names), moments=True)[0])
    ref = nv.columns(x0, x0 + u * ln[:, None])
    lines = []
    for k in range(len(ln)):
        diffs = [f"{m} nav {nav[k, j]:.5f} pieces {pcs[k, j]:.5f} f64 {float(ref[m][k]):.5f}"
                 for j, m in enumerate(dn.names) if max(abs(nav[k, j] - ref[m][k]), abs(pcs[k, j] - ref[m][k])) > 1e-3]
        ulps = np.spacing(np.maximum(np.abs(x0[k]), 1.0).astype(np.float32))
        apart = np.max(np.abs(np.asarray(sb[0][k], float) - x0[k]) / ulps)
        lines.append(f"  seg {k}: x {np.round(x0[k], 3).tolist()} u {np.round(u[k], 4).tolist()} len {ln[k]:.4f} "
                     f"|p| nav {float(sa[3][k])!r} pieces {float(sb[3][k])!r} starts {apart:.3g} ulp apart"
                     + ("; " + ", ".join(diffs) if diffs else ""))
    return "\n".join(lines)


def nd_lane_report_or_error(*args):
    try:
        return nd_lane_report(*args)
    except Exception as e:                            # the report must not hide the failure it describes
        return f"  (no lane report: {e!r})"


ND_HALF = np.array([[1000, 1000, 1500], [970, 970, 1470], [940, 940, 1440], [920, 920, 1420]], float)   # nd_nest


def nd_min_incidence(a, n, step):
    """Per lane, the smallest |u.n| at which the navigator transport's path crosses a face of the ND box nest (inf if
    none): each segment's line from its start to one step past its end (a step charges its loss along its direction
    for its whole length, past the kink that closes the segment), a crossing counted inside the face's rectangle. The
    faces are planes of constant x, y or z, so |u.n| = |u_k|."""
    lane = np.asarray(a[0][0])
    x0, u, ln = (np.asarray(v, float) for v in a[0][1:4])
    x1 = x0 + u * (ln + step)[:, None]
    umin = np.full(len(lane), np.inf)
    for half in ND_HALF:
        for k in range(3):
            o = [j for j in range(3) if j != k]
            for f in (CRYO_C[k] - half[k], CRYO_C[k] + half[k]):
                t = np.where(u[:, k] != 0, (f - x0[:, k]) / np.where(u[:, k] != 0, u[:, k], 1.0), -1.0)
                inside = np.all(np.abs((x0 + u * t[:, None])[:, o] - CRYO_C[o]) <= half[o], axis=1)
                cross = (f >= np.minimum(x0[:, k], x1[:, k])) & (f <= np.maximum(x0[:, k], x1[:, k])) & inside
                umin = np.where(cross, np.minimum(umin, np.abs(u[:, k])), umin)
    out = np.full(n, np.inf)
    np.minimum.at(out, lane, umin)
    return out


def nd_step_transport_check(tmp_path):
    """ND-LAr-like nest in transport_jax.StepTransport, in this process's device float: the navigator's step columns
    equal the same nest as pieces, and the two transports agree lane by lane (same RNG streams: both order the
    materials alike). Returns the navigator and the transport's inputs, for the float32 x64 check (which runs the
    sampled physics itself).

    float32 conditioning cut: a face met at incidence |u.n| moves along the path by the two transports' perpendicular
    separation over |u.n|. The |p| tolerance covers a boundary moved by 64 ulps of the box diagonal; the positions'
    arithmetic scale is 64 ulps of the coordinate. So |p| is compared only for lanes whose path crosses no face below
    |u.n| = ulp(coordinate) / ulp(diagonal) = 0.5 (nd_min_incidence); every lane's path, stopped flag and segment
    count are still compared. 34 of the 400 lanes are skipped (JAX 0.6.2 and 0.11.2)."""
    import jax
    from hepsimkernels import csg_jax, materials as MA, transport_jax as TJ, world as W, world_jax as WJ
    nv = csg.NestedNavigator.from_gdml(write(tmp_path / "nd.gdml", nd_nest()), ("Hall",))
    assert list(nv.materials) == ["Steel", "G10", "LAr"]
    ps = W.PieceSet(nd_pieces())
    order = list(ps.mats)
    # the column order is the caller's: the pieces' (sorted), so both transports draw the same random streams
    nv = csg.NestedNavigator(nv.envelopes, nv.volumes, {k: nv.materials[k] for k in order})
    dn = csg_jax.DeviceNestedNavigator(nv)
    assert dn.names == order
    rng = np.random.default_rng(15)
    o = CRYO_C + rng.uniform(-1100, 1100, (3000, 3)) * [1, 1, 1.4]
    d = unit(rng.normal(size=o.shape))
    length = rng.uniform(0, 400, len(o))
    world, _ = WJ.pack(ps)
    ref = WJ.column(o, d, length, *world, len(order), moments=True)
    got = dn.column_moments(*(np.asarray(v, dprec.FLOAT) for v in (o, d, length)))    # in the device float, as WJ
    for r, g, scale in zip(ref, got, (1.0, 400.0, 400.0**2) if dprec.SINGLE else (1.0, 1.0, 1.0)):
        g = np.asarray(g)[:, [dn.names.index(k) for k in order]]
        np.testing.assert_allclose(g, np.asarray(r), rtol=DEV_RTOL, atol=DEV_ATOL * scale)
    lar = MA.Material("G4_lAr", 1.396, 188.0, {"Ar": 1.0})
    import example_materials as EM
    mats = {"Steel": EM.MILD_STEEL, "G10": EM.G10, "LAr": lar}
    lo, hi = CRYO_C - [1200, 1200, 1700], CRYO_C + [1200, 1200, 1700]
    n = 400
    to = np.c_[CRYO_C[0] + rng.uniform(-900, 900, n), np.full(n, 1150.0), CRYO_C[2] + rng.uniform(-1300, 1300, n)]
    td = unit(np.c_[rng.normal(0, 0.1, n), -np.ones(n), rng.normal(0, 0.1, n)])
    tp = rng.uniform(300.0, 3000.0, n)
    # float32: mean losses and no radiative draws. The two transports' positions and step columns differ by float32
    # rounding, and a sampled loss could turn such a difference into a whole collision (a Poisson count or a radiative
    # draw whose uniform falls between the two means), a jump no rounding margin covers. With mean losses the |p|
    # difference follows the column differences smoothly, the straggled range loss of a step past RANGE_NEAR included
    # (its normal draw is the same in both), except across the RANGE_NEAR, coarse/fine slicing and TK_STOP switches,
    # which two runs this close rarely straddle. float64 keeps the sampled physics: its columns differ by ~1e-12 mm.
    kw = dict(step=100.0, batch_size=256, sampler=mean_loss if dprec.SINGLE else None, radiative=not dprec.SINGLE)
    a = TJ.StepTransport(None, mats, lo, hi, navigator=dn, **kw).run(to, td, tp, 7)
    with pytest.raises(ValueError, match="not both"):
        TJ.StepTransport(ps, mats, lo, hi, navigator=dn)
    b = TJ.StepTransport(ps, mats, lo, hi, **kw).run(to, td, tp, 7)
    # every lane: same stopped flag and segment count; path [mm] and |p| [MeV/c] at the end within 1e-6 in float64.
    # In float32 the path within 64 ulps of the transport box diagonal (~0.031 mm; observed 12.5 ulps). |p| within 64
    # ulps of the lane's initial |p| for the arithmetic, plus the momentum lost over a material boundary moved along
    # the path by that same 0.031 mm: the largest mean dp/ds = (dE/dx)(E/p) of the three materials at the lane's
    # lowest |p| (its end; and p0, for the relativistic rise). The two transports' positions drift a few ulps apart
    # (their kinks come from moments that round differently), and a face met at incidence |u.n| moves the boundary
    # along the path by the perpendicular separation over |u.n|.
    # Conditioning cut (float32, the |p| comparison only): the boundary term above covers a face moved along the path
    # by tol_path. A perpendicular separation of 64 float32 ulps of the coordinate (the arithmetic scale of the
    # positions, |x| <= 2700 mm: 0.0156 mm) moves a face met at |u.n| by 0.0156 mm / |u.n|, so the |p| comparison is
    # conditioned only where |u.n| >= 64 ulp(coordinate) / (64 ulp(diagonal)) = 0.5 (both scales fixed by the box,
    # no lane's data). A lane whose path crosses a face below that skips the |p| comparison; its path, stopped flag
    # and segment count are still checked. The skips are printed, not capped. With JAX 0.6.2 and 0.11.2, 34 of the
    # 400 lanes are skipped, among them lane 296, which enters the steel side wall at |u_x| ~ 0.037 and parted by
    # 0.067 MeV/c (1.46x the |p| tolerance, JAX 0.6.2): about 0.047 mm more steel in one transport's step, from a
    # perpendicular separation of ~7 ulps. The other lanes come within 0.02x the |p| tolerance.
    np.testing.assert_array_equal(a[3], b[3])
    np.testing.assert_array_equal(np.bincount(a[0][0], minlength=n), np.bincount(b[0][0], minlength=n))
    ulp = lambda v: np.spacing(np.abs(np.asarray(v, np.float32)))
    if dprec.SINGLE:
        from hepsimkernels import eloss
        tol_path = 64 * ulp(np.linalg.norm(hi - lo))
        rate = lambda p: np.max([eloss.dedx_restricted(m, p, 1e9) * np.hypot(p, eloss.MMU) / np.maximum(p, 1.0)
                                 for m in mats.values()], axis=0)              # dp/ds [MeV/c per mm], mean loss
        pend = np.minimum(a[2], b[2])
        tol_p = 64 * ulp(tp) + np.maximum(rate(np.where(a[3], tp, pend)), rate(tp)) * tol_path
        graze = float(ulp(np.max(np.abs([lo, hi]))) / ulp(np.linalg.norm(hi - lo)))      # 0.5 for this box
        skip = nd_min_incidence(a, n, kw["step"]) < graze
        print(f"[nd transport] |p| comparison skipped for {int(skip.sum())} of {n} lanes (a face crossed at "
              f"|u.n| < {graze:g})")
        tol_p = np.where(skip, np.inf, tol_p)
    else:
        tol_path = tol_p = 1e-6
    for name, va, vb, tol in (("path", a[1], b[1], tol_path), ("|p|", a[2], b[2], tol_p)):
        r = np.abs(va - vb) / tol
        i = int(np.argmax(r))
        print(f"[nd transport] {name}: worst lane {i} at {float(r[i]):.3g} x tol")
        assert np.all(r <= 1), (f"lane {i}: {float(r[i]):.3g} x tol; nav {float(va[i])!r} pieces {float(vb[i])!r}, "
                                f"p0 {float(tp[i]):.6g}, end |p| {float(a[2][i])!r}, path {float(a[1][i])!r}, "
                                f"stopped {bool(a[3][i])}, segments {int(np.sum(a[0][0] == i))}, "
                                f"lanes past tol {int(np.sum(r > 1))}\n"
                                + nd_lane_report_or_error(i, a, b, nv, dn, world))
    assert np.all(a[2] < tp) and np.any(a[3]) and not np.all(a[3])       # losses, some range out, some cross
    from hepsimkernels.device import audit
    st = TJ.StepTransport(None, mats, lo, hi, step=100.0, batch_size=64, navigator=dn)
    args = (jax.random.key(0), to[:64], td[:64], tp[:64], np.ones(64, bool), *st._world_args(), st.lo, st.hi)
    audit.check_device_only(jax.make_jaxpr(st._batch)(*args))
    return dn, mats, lo, hi, (to, td, tp)


def test_nd_nest_step_transport(tmp_path):
    pytest.importorskip("jax")
    nd_step_transport_check(tmp_path)


ND_FLOAT32 = r'''
import pathlib
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import jax
from hepsimkernels import precision as dprec, transport_jax as TJ
import test_csg_nested as T
assert dprec.SINGLE
dn, mats, lo, hi, (to, td, tp) = T.nd_step_transport_check(pathlib.Path(sys.argv[2]))
# float32 with x64 off (the precision contract) gives the same lanes, bit for bit, with the sampled physics (Urban and
# radiative draws, whose integer dtypes follow x64): the navigator's transport against itself, no rounding between
# two geometries (jax.enable_x64 from JAX 0.7; jax.experimental.enable_x64 at the JAX floor, 0.6.2)
enable_x64 = getattr(jax, "enable_x64", None)
if enable_x64 is None:
    from jax.experimental import enable_x64
a = TJ.StepTransport(None, mats, lo, hi, step=100.0, batch_size=256, navigator=dn).run(to, td, tp, 7)
with enable_x64(False):
    c = TJ.StepTransport(None, mats, lo, hi, step=100.0, batch_size=256, navigator=dn).run(to, td, tp, 7)
for x, y in zip((*a[0], *a[1:]), (*c[0], *c[1:])):
    np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
print("ok")
'''


def test_nd_nest_step_transport_float32(tmp_path):
    """The step-transport check in a fresh float32 process (all 400 lanes, the float32 criterion), and x64 off."""
    pytest.importorskip("jax")
    env = dict(os.environ, HEPSIMK_DEVICE_FLOAT="float32", PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "tests")]))
    out = subprocess.run([sys.executable, "-c", ND_FLOAT32, str(ROOT / "tests"), str(tmp_path)],
                         env=env, capture_output=True, text=True, timeout=1200)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr[-12000:]


def test_navigator_jax_exact_model(gdml):
    jax = pytest.importorskip("jax")
    from hepsimkernels import csg_jax, navigator as N, navigator_jax as NJ
    geom = N.Navigator.from_gdml(gdml, mothers="Hall", exact_volume="Cryo",
                                 exact_builder=csg.nested_exact_builder())
    d = NJ.DeviceNavigator(geom, cell=200.0, reach=200.0, exact_device=csg_jax.NestedExactDevice)
    x0, x1 = random_chords(3000, 16, scale=40.0)
    reach = np.asarray(d.reach_at(x0))                        # a chord from x0 may be at most its leaf's reach long
    step = x1 - x0
    x1 = x0 + step * np.minimum(1.0, 0.999 * reach / np.linalg.norm(step, axis=1))[:, None]
    np.testing.assert_array_equal(np.asarray(jax.jit(d.locate)(x0)), geom.locate(x0))
    tol = dict(rtol=DEV_RTOL, atol=DEV_ATOL) if dprec.SINGLE else dict(rtol=1e-12, atol=1e-8)
    np.testing.assert_allclose(np.asarray(jax.jit(d.columns)(x0, x1)), geom.columns(x0, x1), **tol)


FLOAT32_CHECK = r'''
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import jax
import jax.numpy as jnp
from hepsimkernels import precision as dprec, csg, csg_jax, transport_jax as TJ, materials as MA
import test_csg_nested as T
import example_materials as EM
assert dprec.SINGLE and jax.config.jax_enable_x64
nav = csg.NestedNavigator.from_gdml(T.write(sys.argv[2]), ("Hall",))
dn = csg_jax.DeviceNestedNavigator(nav)
# census in float32: points rounded to float32 classify as the reference does, but for points within rounding of a face
x = T.random_points(20000, 21).astype(np.float32)
got = np.asarray(dprec.jit(dn.locate)(x))
want = T.REF.locate(x.astype(float))
assert np.mean(got == want) > 0.9995, np.mean(got == want)
# analytic chords (coordinates up to 3.2 m: float32 resolves ~2.4e-4 mm there)
ca = np.array([c[0] for c in T.CHORDS]); cb = np.array([c[1] for c in T.CHORDS])
cols = np.asarray(dprec.jit(dn.columns)(ca, cb))
assert cols.dtype == np.float32, cols.dtype
for i, (_, _, want) in enumerate(T.CHORDS):
    for m, k in enumerate(dn.names):
        assert abs(float(cols[i, m]) - want.get(k, 0.0)) < 2e-3, (i, k, cols[i, m], want.get(k, 0.0))
# random chords: the NumPy reference on the same float32-rounded inputs
a, b = T.random_chords(4000, 22)
a32, d32 = a.astype(np.float32), (b - a).astype(np.float32)
a64, d64 = a32.astype(float), d32.astype(float)
ref = nav.columns(a64, a64 + d64)
ref = np.stack([ref[k] for k in dn.names], axis=1)
got = np.asarray(dprec.jit(dn.columns_d)(a32, d32)).astype(float)
diff = np.abs(got - ref)
assert np.mean(diff > 1e-2) < 2e-3 and diff.sum() < 1e-3 * ref.sum(), (np.mean(diff > 1e-2), diff.sum() / ref.sum())
# next boundary and a resident stepping loop in float32
u = T.unit(np.random.default_rng(23).normal(size=a.shape)).astype(np.float32)
hl, hd = nav.next_boundary(a64, u.astype(float), 300.0)
dl, dd = (np.asarray(v) for v in dprec.jit(lambda p, q: dn.next_boundary(p, q, 300.0))(a32, u))
assert dd.dtype == np.float32
same = dl == hl
assert np.mean(same) > 0.999 and np.mean(np.abs(dd - hd)[same] < 1e-2) > 0.998
rng = np.random.default_rng(24)
n, total = 500, 3000.0
x0 = (T.CRYO_C + np.c_[rng.uniform(-800, 800, (n, 2)), np.full(n, -1550.0)]).astype(np.float32)
uu = T.unit(np.c_[rng.normal(0, 0.2, (n, 2)), np.ones(n)]).astype(np.float32)
from hepsimkernels.device import audit
walk = T.device_walk(dn, total)
audit.check_device_only(jax.make_jaxpr(walk)(x0, uu))
xe, done, path, k = dprec.jit(walk)(x0, uu)
assert int(k) < 400 and np.asarray(path).dtype == np.float32
ref = nav.columns(x0.astype(float), x0.astype(float) + uu.astype(float) * total)
for m, key in enumerate(dn.names):
    assert np.max(np.abs(np.asarray(path)[:, m] - ref[key])) < 0.05, key
# StepTransport with the navigator in float32
lar = MA.Material("G4_lAr", 1.396, 188.0, {"Ar": 1.0})
nv = csg.NestedNavigator.from_gdml(T.write(sys.argv[2] + ".nd", T.nd_nest()), ("Hall",))
st = TJ.StepTransport(None, {"Steel": EM.MILD_STEEL, "G10": EM.G10, "LAr": lar}, T.CRYO_C - [1200, 1200, 1700],
                      T.CRYO_C + [1200, 1200, 1700], step=100.0, batch_size=128,
                      navigator=csg_jax.DeviceNestedNavigator(nv))
to = np.c_[T.CRYO_C[0] + rng.uniform(-900, 900, 200), np.full(200, 1150.0), T.CRYO_C[2] + rng.uniform(-1300, 1300, 200)]
td = T.unit(np.c_[rng.normal(0, 0.1, 200), -np.ones(200), rng.normal(0, 0.1, 200)])
seg, dist, pend, stopped = st.run(to, td, np.full(200, 2000.0), 3)
assert np.all(pend < 2000.0) and np.all(np.isfinite(dist))
# float32 with x64 on (the precision contract) gives the same bits as float32 with x64 off
# (jax.enable_x64 from JAX 0.7; jax.experimental.enable_x64 at the JAX floor, 0.6.2)
enable_x64 = getattr(jax, "enable_x64", None)
if enable_x64 is None:
    from jax.experimental import enable_x64
runs = {}
for x64 in (True, False):
    with enable_x64(x64):
        p, q = jnp.asarray(a32, jnp.float32), jnp.asarray(d32, jnp.float32)
        uq = jnp.asarray(u, jnp.float32)
        runs[x64] = [np.asarray(jax.jit(dn.columns_d)(p, q)), np.asarray(jax.jit(dn.locate)(p)),
                     *[np.asarray(v) for v in jax.jit(lambda p, q: dn.next_boundary(p, q, 300.0))(p, uq)]]
for on, off in zip(runs[True], runs[False]):
    assert on.dtype.kind == off.dtype.kind and np.array_equal(on, off)
print("ok")
'''


def test_device_float32(tmp_path):
    pytest.importorskip("jax")
    env = dict(os.environ, HEPSIMK_DEVICE_FLOAT="float32", PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "tests")]))
    out = subprocess.run([sys.executable, "-c", FLOAT32_CHECK, str(ROOT / "tests"), str(tmp_path / "nested.gdml")],
                         env=env, capture_output=True, text=True, timeout=1200)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr[-3000:]
