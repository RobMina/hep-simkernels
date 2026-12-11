"""navigator and navigator_jax on a synthetic GDML: G4Regions from the volume tree, labels at points and path lengths
along chords against the analytic solids, the adaptive grid's candidates against brute force, an exact-solid model,
and the device twin against the NumPy reference (float64 here, float32 in a subprocess)."""
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hepsimkernels import cylinders as CY, gdml as GD, navigator as N, world as WD      # noqa: E402

NGON = 512
SHELL = (950.0, 970.0, 3000.0)          # rmin, rmax, half length: steel shell (its own region root)
FOIL = (75.0, 0.1, (-400.0, -200.0, 0.0))   # rmax, half thickness, z of the Al foils in the bore
PANEL = (300.0, 300.0, 5.0, 1500.0)     # half x, half y, half z, z: Al box in the inner mother
HOLE = 20.0                             # a steel plate with a round hole (subtraction) in the bore, at z = 2500
ROOTS = ("Bore", "Inner", "Shell")      # the G4Region roots
COPY = GD.COPY_INDICES                  # the foils carry copy indices (Foil_0, Foil_1, ...)


def make_gdml():
    r = ET.Element("gdml")
    sol = ET.SubElement(r, "solids")
    ET.SubElement(sol, "box", name="WorldBox", x="8000", y="8000", z="10000", lunit="mm")
    ET.SubElement(sol, "tube", name="ShellTube", rmin=str(SHELL[0]), rmax=str(SHELL[1]), z=str(2 * SHELL[2]),
                  deltaphi="360", aunit="deg", lunit="mm")
    ET.SubElement(sol, "tube", name="BoreTube", rmin="0", rmax=str(SHELL[0]), z=str(2 * SHELL[2]), deltaphi="360",
                  aunit="deg", lunit="mm")
    ET.SubElement(sol, "tube", name="FoilTube", rmin="0", rmax=str(FOIL[0]), z=str(2 * FOIL[1]), deltaphi="360",
                  aunit="deg", lunit="mm")
    ET.SubElement(sol, "tube", name="InnerTube", rmin="0", rmax="700", z="1200", deltaphi="360", aunit="deg",
                  lunit="mm")
    ET.SubElement(sol, "box", name="PanelBox", x=str(2 * PANEL[0]), y=str(2 * PANEL[1]), z=str(2 * PANEL[2]))
    ET.SubElement(sol, "box", name="PlateBox", x="400", y="400", z="10")
    ET.SubElement(sol, "tube", name="HoleTube", rmin="0", rmax=str(HOLE), z="20", deltaphi="360", aunit="deg")
    sub = ET.SubElement(sol, "subtraction", name="PlateWithHole")
    ET.SubElement(sub, "first", ref="PlateBox")
    ET.SubElement(sub, "second", ref="HoleTube")
    st = ET.SubElement(r, "structure")

    def vol(name, mat, solid, kids=()):
        v = ET.SubElement(st, "volume", name=name)
        ET.SubElement(v, "materialref", ref=mat)
        ET.SubElement(v, "solidref", ref=solid)
        for kid, z in kids:
            pv = ET.SubElement(v, "physvol")
            ET.SubElement(pv, "volumeref", ref=kid)
            ET.SubElement(pv, "position", name=kid + "_pos", x="0", y="0", z=str(z), unit="mm")
        return v

    vol("Panel0xa1", "G4_Al", "PanelBox")
    vol("Inner0xa2", "Vacuum", "InnerTube", [("Panel0xa1", PANEL[3] - 1500.0)])
    vol("Plate0xa4", "StainlessSteel", "PlateWithHole")
    # placements appended in order: the foils get copy-number suffixes as Geant4's exporter writes them
    bore = vol("Bore0xa5", "Vacuum", "BoreTube", [("Inner0xa2", 1500.0), ("Plate0xa4", 2500.0)])
    for i, z in enumerate(FOIL[2]):
        name = f"Foil_{i}0xb{i}"
        vol(name, "G4_Al", "FoilTube")
        pv = ET.SubElement(bore, "physvol")
        ET.SubElement(pv, "volumeref", ref=name)
        ET.SubElement(pv, "position", name=f"f{i}", x="0", y="0", z=str(z))
    vol("Shell0xa6", "StainlessSteel", "ShellTube")
    vol("World0xa0", "G4_Galactic", "WorldBox", [("Bore0xa5", 0.0), ("Shell0xa6", 0.0)])
    ET.SubElement(ET.SubElement(r, "setup"), "world", ref="World0xa0")
    return r


@pytest.fixture(scope="module")
def gdml(tmp_path_factory):
    p = tmp_path_factory.mktemp("g") / "geom.gdml"
    ET.ElementTree(make_gdml()).write(p)
    return p


@pytest.fixture(scope="module")
def geom(gdml):
    return N.Navigator.from_gdml(gdml, copy=COPY, roots=ROOTS, ngon=NGON)


def truth(x):
    """Analytic label key per point (None: vacuum)."""
    r = np.hypot(x[:, 0], x[:, 1])
    z = x[:, 2]
    out = np.full(len(x), None, object)
    out[(r > SHELL[0]) & (r < SHELL[1]) & (np.abs(z) < SHELL[2])] = "Shell|StainlessSteel"
    for zf in FOIL[2]:
        out[(r < FOIL[0]) & (np.abs(z - zf) < FOIL[1])] = "Foil|G4_Al"
    out[(np.abs(x[:, 0]) < PANEL[0]) & (np.abs(x[:, 1]) < PANEL[1]) & (np.abs(z - PANEL[3]) < PANEL[2])] = \
        "Panel|G4_Al"
    out[(np.abs(x[:, 0]) < 200) & (np.abs(x[:, 1]) < 200) & (np.abs(z - 2500) < 5) & (r > HOLE)] = \
        "Plate|StainlessSteel"
    return out


def near_round_edge(x, tol=0.05):
    r = np.hypot(x[:, 0], x[:, 1])
    return np.any(np.abs(r[:, None] - np.array([SHELL[0], SHELL[1], FOIL[0], HOLE])) < tol, axis=1)


def test_regions_from_the_volume_tree(gdml, geom):
    reg = GD.region_of_volumes(gdml, ROOTS, copy=COPY)
    assert reg["Panel"] == "Inner" and reg["Inner"] == "Inner"
    assert reg["Foil"] == "Bore" and reg["Plate"] == "Bore"
    assert reg["Shell"] == "Shell" and reg["World"] == GD.DEFAULT_REGION
    assert set(GD.region_of_volumes(gdml, ()).values()) == {GD.DEFAULT_REGION}
    by = dict(zip(geom.labels, geom.region))
    assert by["Panel|G4_Al"] == "Inner" and by["Foil|G4_Al"] == "Bore"
    assert by["Shell|StainlessSteel"] == "Shell" and by[N.VACUUM] == GD.DEFAULT_REGION
    names, idx = geom.regions()
    assert names == sorted(set(geom.region)) and [names[i] for i in idx] == geom.region
    assert not geom.skipped
    # without a copy pattern each foil keeps its own name
    plain = N.Navigator.from_gdml(gdml, roots=ROOTS, ngon=64)
    assert {f"Foil_{i}|G4_Al" for i in range(len(FOIL[2]))} <= set(plain.labels) and "Foil|G4_Al" not in plain.labels


def test_locate_matches_the_solids(geom):
    rng = np.random.default_rng(1)
    x = np.r_[rng.uniform([-1000, -1000, -3100], [1000, 1000, 3100], (20000, 3)),
              np.c_[rng.uniform(-80, 80, (3000, 2)), rng.choice(FOIL[2], 3000) + rng.uniform(-0.2, 0.2, 3000)],
              np.c_[rng.uniform(-250, 250, (3000, 2)), 2500 + rng.uniform(-6, 6, 3000)]]
    x = x[~near_round_edge(x)]
    got = np.array([geom.labels[i] for i in geom.locate(x)], object)
    want = np.array([N.VACUUM if t is None else t for t in truth(x)], object)
    assert (got == want).all(), np.unique(np.c_[got[got != want], want[got != want]], axis=0)[:10]
    assert {"Foil|G4_Al", "Panel|G4_Al", "Plate|StainlessSteel", "Shell|StainlessSteel"} <= set(got)


def test_columns_against_analytic_chords(geom):
    sh = geom.label_index("Shell|StainlessSteel")
    # radial chords through the shell at several azimuths: wall length rmax - rmin (n-gon: sagitta < 0.02 mm)
    phi = np.linspace(0, 2 * np.pi, 37)[:-1]
    u = np.c_[np.cos(phi), np.sin(phi), np.zeros_like(phi)]
    c = geom.columns(900.0 * u, 1000.0 * u)
    np.testing.assert_allclose(c[:, sh], SHELL[1] - SHELL[0], atol=0.05)
    np.testing.assert_allclose(c.sum(1), 100.0, rtol=1e-12)
    # along z through the foils, the panel and the plate's hole (no steel)
    f = geom.label_index("Foil|G4_Al")
    c = geom.columns([[10.0, 5.0, -1000.0]], [[10.0, 5.0, 3000.0]])
    np.testing.assert_allclose(c[0, f], len(FOIL[2]) * 2 * FOIL[1], rtol=1e-9)
    np.testing.assert_allclose(c[0, geom.label_index("Panel|G4_Al")], 2 * PANEL[2], rtol=1e-9)
    assert c[0, geom.label_index("Plate|StainlessSteel")] == 0.0
    c = geom.columns([[100.0, 0.0, 2400.0]], [[100.0, 0.0, 2600.0]])
    np.testing.assert_allclose(c[0, geom.label_index("Plate|StainlessSteel")], 10.0, rtol=1e-9)


def test_columns_are_consistent_with_locate(geom):
    """Random short chords: the length per label equals the chord length times the fraction of points there."""
    rng = np.random.default_rng(2)
    x0 = rng.uniform([-1000, -1000, -500], [1000, 1000, 2600], (300, 3))
    x1 = x0 + rng.normal(0, 40, x0.shape)
    c = geom.columns(x0, x1)
    s = np.linspace(0, 1, 1001)[:, None, None]
    pts = (x0[None] + s * (x1 - x0)[None]).reshape(-1, 3)
    lab = geom.locate(pts).reshape(len(s), len(x0))
    L = np.linalg.norm(x1 - x0, axis=1)
    for k in range(geom.n_labels):
        np.testing.assert_allclose(c[:, k], (lab == k).mean(0) * L, atol=L.max() / 150 + 1e-6)


def test_exclude_sides_and_vacuum(gdml):
    """Excluded volumes leave no pieces and are counted; with chord_tol each round solid gets its own sides; the
    vacuum materials are the caller's."""
    g = N.Navigator.from_gdml(gdml, copy=COPY, roots=ROOTS, ngon=NGON, exclude=r"Foil")
    assert "Foil|G4_Al" not in g.labels
    assert g.skipped[("Foil", "excluded", "G4_Al")] == 3
    assert g.locate(np.array([[0.0, 0.0, -200.0]]))[0] == 0          # a foil point is its mother's (vacuum)
    coarse = N.Navigator.from_gdml(gdml, copy=COPY, roots=ROOTS, ngon=NGON, chord_tol=1.0)
    assert coarse.planes.shape[1] < N.Navigator.from_gdml(gdml, copy=COPY, roots=ROOTS,
                                                          ngon=NGON).planes.shape[1]
    only_shell = N.Navigator.from_gdml(gdml, copy=COPY, mothers="Shell", ngon=64)
    assert only_shell.labels == [N.VACUUM, "Shell|StainlessSteel"]
    steel_is_vacuum = N.Navigator.from_gdml(gdml, copy=COPY, ngon=64, vacuum=r"Vacuum|Galactic|StainlessSteel")
    assert not any("StainlessSteel" in k for k in steel_is_vacuum.labels)
    assert "Bore|Vacuum" in N.Navigator.from_gdml(gdml, copy=COPY, ngon=64, vacuum=r"Galactic").labels
    with pytest.raises(ValueError):
        N.Navigator.from_gdml(gdml, copy=COPY, mothers="Nothing")


# ---- the adaptive grid --------------------------------------------------------------------------------------------

def solid(tag, **kw):
    return ET.Element(tag, {k: str(v) for k, v in kw.items()})


def dense_geometry():
    """A big steel tube and a 20 x 20 x 2 block of 9 mm Al cubes (pitch 10 mm): one level-0 cell is crowded."""
    rng = np.random.default_rng(3)
    pieces = [(s, "Tube|StainlessSteel", P, lo, hi)
              for s, P, lo, hi in WD.signed_local(solid("tube", rmin=500, rmax=520, z=2000, deltaphi=360,
                                                        aunit="deg"), {}, 64)]
    for i in range(20):
        for j in range(20):
            for k in range(2):
                c = np.array([i * 10.0 + 5, j * 10.0 + 5, k * 10.0 + 5])
                planes = np.array([[1, 0, 0, c[0] + 4.5], [-1, 0, 0, -c[0] + 4.5], [0, 1, 0, c[1] + 4.5],
                                   [0, -1, 0, -c[1] + 4.5], [0, 0, 1, c[2] + 4.5], [0, 0, -1, -c[2] + 4.5]], float)
                pieces.append((1, "Cube|G4_Al", planes, c - 4.5, c + 4.5))
    return N.Navigator.from_pieces(pieces, {}), rng


def chords_within_reach(grid, x, rng):
    _, reach = N.candidates(grid, x)
    u = rng.normal(size=x.shape)
    return x + u / np.linalg.norm(u, axis=1)[:, None] * (reach * rng.uniform(0.05, 0.999, len(x)))[:, None]


@pytest.mark.parametrize("which", ["dense", "gdml"])
def test_grid_candidates_hold_every_piece_a_chord_touches(which, geom):
    """Brute force: every piece a chord within its start's reach crosses is a candidate of the start's leaf."""
    g, rng = dense_geometry() if which == "dense" else (geom, np.random.default_rng(12))
    grid = N.build_grid(g, cell=100.0, reach=100.0, cap=32, depth=4)
    if which == "dense":
        assert (grid.child >= 0).any() and grid.reach.min() < 100.0
        x = np.r_[rng.uniform([-10, -10, -10], [210, 210, 30], (1500, 3)), rng.uniform(-600, 600, (500, 3))]
    else:
        x = np.r_[rng.uniform([-1000, -1000, -3100], [1000, 1000, 3100], (1500, 3)),
                  np.c_[rng.uniform(-80, 80, (500, 2)), rng.choice(FOIL[2], 500) + rng.uniform(-0.3, 0.3, 500)]]
    x1 = chords_within_reach(grid, x, rng)
    cand, _ = N.candidates(grid, x)
    total = 0
    for a in range(0, len(x), 50):
        t = N.clip(g.planes[None], x[a:a + 50, None], x1[a:a + 50, None])            # [50, P]
        for i, row in enumerate(t):
            hit = np.flatnonzero(row > 0)
            total += hit.size
            assert np.isin(hit, cand[a + i]).all(), (a + i, np.setdiff1d(hit, cand[a + i]))
    assert total > 100
    tot = np.sum([np.diff(off) for off, _ in grid.lists], axis=0)
    assert tot.max() < len(g)                                   # the lists are not the whole geometry


def test_grid_drops_pieces_a_face_plane_separates():
    """A thin ring's trapezoids are not candidates of cells in its bore, though their boxes overlap them."""
    tube = solid("tube", rmin=700, rmax=720, z=200, startphi=0, deltaphi=360, aunit="deg")
    pieces = [(s, "Ring|G4_Al", P, lo, hi) for s, P, lo, hi in GD.signed_local(tube, {}, 64)]
    geom = N.Navigator.from_pieces(pieces, {})
    g = N.build_grid(geom, cell=100.0, reach=100.0, cap=1 << 20)
    tot = np.sum([np.diff(off) for off, _ in g.lists], axis=0)
    centre = g.origin + (np.stack(np.unravel_index(np.arange(tot.size), tuple(g.shape)), 1) + 0.5) * g.cell
    assert tot[np.hypot(centre[:, 0], centre[:, 1]) < 400].max() == 0
    assert tot.max() <= 16


# ---- an exact-solid model: the foils as exact discs ----------------------------------------------------------------

class Discs:
    """Exact coaxial discs along z (centres c [m, 3], half thickness h, layer radii): the navigator's exact model."""

    def __init__(self, centres, half, radii, keys):
        self.c, self.h, self.radii, self.keys = np.asarray(centres, float), float(half), np.asarray(radii), keys

    def box(self):
        r = np.array([self.radii[-1], self.radii[-1], self.h])
        return self.c - r, self.c + r

    def locate_layer(self, x, xp=np):
        x = xp.asarray(x)
        w = x[:, None] - xp.asarray(self.c)[None]
        rho = xp.sqrt(w[..., 0] ** 2 + w[..., 1] ** 2)
        ins = (xp.abs(w[..., 2]) <= self.h) & (rho < self.radii[-1])
        lay = xp.searchsorted(xp.asarray(self.radii), rho, side="right")
        return xp.max(xp.where(ins, lay, 0), axis=1)

    def layer_columns(self, x0, x1, xp=np):
        x0, x1 = xp.asarray(x0), xp.asarray(x1)
        a = xp.asarray([0.0, 0.0, 1.0], x0.dtype)
        return CY.chord_layers(x0[:, None], x1[:, None], xp.asarray(self.c, x0.dtype), a, self.h,
                               xp.asarray(self.radii, x0.dtype), xp).sum(1)


class DeviceDiscs:
    def __init__(self, exact, origin, cell, shape, reach, dtype):
        import jax.numpy as jnp
        self.host, self.jnp = exact, jnp

    def locate_layer(self, x):
        return self.host.locate_layer(x, self.jnp)

    def layer_columns(self, x0, x1):
        return self.host.layer_columns(x0, x1, self.jnp)


def disc_builder(calls):
    def build(gdml_path, volume, mothers, bbox):
        calls.append((volume, mothers, bbox))
        return Discs([[0.0, 0.0, z] for z in FOIL[2]], FOIL[1], [0.0, 50.0, FOIL[0]], ["Core|G4_Cu", "Foil|G4_Al"])
    return build


@pytest.fixture(scope="module")
def exact_geom(gdml):
    calls = []
    g = N.Navigator.from_gdml(gdml, copy=COPY, roots=ROOTS, ngon=NGON, exact_volume="Foil",
                              exact_builder=disc_builder(calls))
    assert calls == [("Foil", None, None)]
    return g


def test_exact_model_replaces_its_volume(exact_geom):
    g = exact_geom
    assert {"Core|G4_Cu", "Foil|G4_Al"} <= set(g.labels) and not g.skipped
    assert [g.labels[i] for i in g.exact_label] == ["Core|G4_Cu", "Foil|G4_Al"]
    # a key takes the region of its volume (a volume the GDML does not have: the default region)
    assert g.region[g.label_index("Foil|G4_Al")] == "Bore"
    assert g.region[g.label_index("Core|G4_Cu")] == GD.DEFAULT_REGION
    # exact circles: points 1 um inside and outside the foil radius (where the n-gon would be off)
    phi = np.linspace(0, 2 * np.pi, 50)
    for dr, want in ((-1e-3, "Foil|G4_Al"), (1e-3, N.VACUUM)):
        x = np.c_[(FOIL[0] + dr) * np.cos(phi), (FOIL[0] + dr) * np.sin(phi), np.full(50, -200.0)]
        assert {g.labels[i] for i in g.locate(x)} == {want}
    assert g.labels[g.locate([[10.0, 0.0, 0.0]])[0]] == "Core|G4_Cu"
    # along z at radius 60 (the Al ring of each disc) and at radius 10 (the Cu core)
    c = g.columns([[60.0, 0.0, -1000.0], [10.0, 0.0, -1000.0]], [[60.0, 0.0, 1000.0], [10.0, 0.0, 1000.0]])
    np.testing.assert_allclose(c[:, g.label_index("Foil|G4_Al")], [6 * FOIL[1], 0.0], atol=1e-12)
    np.testing.assert_allclose(c[:, g.label_index("Core|G4_Cu")], [0.0, 6 * FOIL[1]], atol=1e-12)
    np.testing.assert_allclose(c.sum(1), 2000.0, rtol=1e-12)
    lo, hi = g.extent()
    assert (lo <= g.exact.box()[0].min(0)).all() and (hi >= g.exact.box()[1].max(0)).all()


# ---- placements: rotations, units, a cone, references and assemblies, an exact volume in a material mother --------

BLOCK, TARGET = 100.0, (50.0, 5.0)      # Al block half size; W target disc radius, half thickness (centred in it)


def placed_gdml():
    r = ET.Element("gdml")
    sol = ET.SubElement(r, "solids")
    ET.SubElement(sol, "box", name="WorldBox", x="2000", y="2000", z="2000", lunit="mm")
    ET.SubElement(sol, "box", name="BlockBox", x=str(2 * BLOCK), y=str(2 * BLOCK), z=str(2 * BLOCK), lunit="mm")
    ET.SubElement(sol, "tube", name="TargetTube", rmin="0", rmax=str(TARGET[0]), z=str(2 * TARGET[1]),
                  deltaphi="360", aunit="deg", lunit="mm")
    ET.SubElement(sol, "box", name="SlabBox", x="100", y="10", z="10", lunit="mm")
    ET.SubElement(sol, "cone", name="CapCone", rmin1="0", rmax1="40", rmin2="0", rmax2="20", z="40", startphi="0",
                  deltaphi="6.283185307179586", aunit="rad", lunit="mm")
    st = ET.SubElement(r, "structure")

    def vol(name, mat, solid):
        v = ET.SubElement(st, "volume", name=name)
        ET.SubElement(v, "materialref", ref=mat)
        ET.SubElement(v, "solidref", ref=solid)
        return v

    def place(mother, ref, pos=None, rot=None, posref=None):
        pv = ET.SubElement(mother, "physvol")
        ET.SubElement(pv, "volumeref", ref=ref)
        if pos is not None:
            ET.SubElement(pv, "position", name=ref + "_p", **pos)
        if rot is not None:
            ET.SubElement(pv, "rotation", name=ref + "_r", **rot)
        if posref is not None:
            ET.SubElement(pv, "positionref", ref=posref)

    vol("Target_00xc1", "G4_W", "TargetTube")
    block = vol("Block0xc2", "G4_Al", "BlockBox")
    place(block, "Target_00xc1")
    vol("Slab0xc3", "G4_Fe", "SlabBox")
    vol("Cap0xc4", "G4_Al", "CapCone")
    asm = ET.SubElement(st, "assembly", name="Asm0xc5")
    place(asm, "Slab0xc3")
    world = vol("World0xc0", "G4_Galactic", "WorldBox")
    place(world, "Block0xc2")
    place(world, "Slab0xc3", dict(x="0", y="0", z="300", unit="mm"), dict(x="0", y="0", z="90", unit="deg"))
    place(world, "Slab0xc3", dict(x="0", y="0", z="500"), dict(z="1.5707963267948966", unit="radian"))
    place(world, "Cap0xc4", dict(x="0", y="0", z="-30", unit="cm"))
    place(world, "Asm0xc5", dict(x="0", y="0", z="700"))
    place(world, "Slab0xc3", posref="SomewhereDefined")
    ET.SubElement(ET.SubElement(r, "setup"), "world", ref="World0xc0")
    return r


@pytest.fixture(scope="module")
def placed(tmp_path_factory):
    p = tmp_path_factory.mktemp("p") / "placed.gdml"
    ET.ElementTree(placed_gdml()).write(p)
    return p


def test_rotated_scaled_and_referenced_placements(placed):
    """Rotations in deg and radian, a position in cm and a cone are placed where Geant4 puts them; assembly and
    positionref placements are not followed but counted."""
    g = N.Navigator.from_gdml(placed, ngon=256, copy=COPY)
    assert g.skipped == {("Asm", "assembly", ""): 1, ("Slab", "placement", ""): 1}
    lab = lambda x: [g.labels[i] for i in g.locate(np.asarray(x, float))]        # noqa: E731
    for z in (300.0, 500.0):                    # the slab turned by 90 degrees: long along y
        assert lab([[0, 40, z], [4, -45, z]]) == ["Slab|G4_Fe"] * 2
        assert lab([[40, 0, z], [0, 0, z + 6]]) == [N.VACUUM] * 2
    # the cone at z = -300 mm (-30 cm): radius 40 at its bottom (z = -320) to 20 at its top (z = -280)
    assert lab([[0, 0, -300], [35, 0, -315], [0, -22, -290]]) == ["Cap|G4_Al"] * 3
    assert lab([[35, 0, -285], [0, 0, -325], [0, 0, -275]]) == [N.VACUUM] * 3
    c = g.columns([[3.0, 2.0, -400.0]], [[3.0, 2.0, -200.0]])     # off the axis, where the wedges meet
    np.testing.assert_allclose(c[0, g.label_index("Cap|G4_Al")], 40.0, rtol=1e-12)


def target_builder(gdml_path, volume, mothers, bbox):
    return Discs([[0.0, 0.0, 0.0]], TARGET[1], [0.0, 30.0, TARGET[0]], ["Core|G4_Cu", "Target|G4_W"])


def test_exact_volume_cuts_its_material_mother(placed):
    """The exact target inside the Al block: the block's path is its chord minus the target's, nothing is counted
    twice, and locate agrees with the columns."""
    g = N.Navigator.from_gdml(placed, mothers="Block", ngon=512, copy=COPY, exact_volume="Target",
                              exact_builder=target_builder)
    assert {"Block|G4_Al", "Target|G4_W", "Core|G4_Cu"} <= set(g.labels)
    al_pieces = g.sign[g.label == g.label_index("Block|G4_Al")]
    assert (al_pieces == -1).any()                                     # the target's solid cuts the block
    assert set(g.skipped) == {("Asm", "assembly", ""), ("Slab", "placement", "")}     # placements not followed
    al, w, cu = (g.label_index(k) for k in ("Block|G4_Al", "Target|G4_W", "Core|G4_Cu"))
    x0 = np.array([[10.0, 0.0, -150.0], [40.0, 0.0, -150.0], [0.0, 80.0, -150.0]])
    c = g.columns(x0, x0 + [0.0, 0.0, 300.0])
    np.testing.assert_allclose(c[:, al], [2 * BLOCK - 2 * TARGET[1]] * 2 + [2 * BLOCK], rtol=1e-12)
    np.testing.assert_allclose(c[:, cu], [2 * TARGET[1], 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(c[:, w], [0.0, 2 * TARGET[1], 0.0], atol=1e-12)
    np.testing.assert_allclose(c.sum(1), 300.0, rtol=1e-12)
    assert [g.labels[i] for i in g.locate([[10.0, 0, 0], [40.0, 0, 0], [0, 0, 50.0], [0, 0, 150.0]])] == \
        ["Core|G4_Cu", "Target|G4_W", "Block|G4_Al", N.VACUUM]
    rng = np.random.default_rng(13)
    a = np.r_[rng.uniform(-120, 120, (200, 3)), np.c_[rng.uniform(-60, 60, (200, 2)), rng.uniform(-8, 8, 200)]]
    b = a + rng.normal(0, 30, a.shape)
    c = g.columns(a, b)
    s = np.linspace(0, 1, 2001)[:, None, None]
    lab = g.locate((a[None] + s * (b - a)[None]).reshape(-1, 3)).reshape(len(s), len(a))
    L = np.linalg.norm(b - a, axis=1)
    for k in range(g.n_labels):
        np.testing.assert_allclose(c[:, k], (lab == k).mean(0) * L, atol=L.max() / 300 + 1e-6)


def test_empty_geometry_has_no_extent():
    g = N.Navigator.from_pieces([], {})
    with pytest.raises(ValueError):
        g.extent()
    with pytest.raises(ValueError):
        N.build_grid(g, cell=100.0, reach=100.0)


# ---- the device twin -------------------------------------------------------------------------------------------------

def test_device_twin_float64(geom):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from hepsimkernels import navigator_jax as NJ
    d = NJ.DeviceNavigator(geom, cell=100.0, reach=120.0, dtype=jnp.float64)
    rng = np.random.default_rng(3)
    x0 = rng.uniform([-1000, -1000, -3100], [1000, 1000, 3100], (4000, 3))
    x0 = np.r_[x0, np.c_[rng.uniform(-80, 80, (500, 2)), rng.choice(FOIL[2], 500) + rng.uniform(-0.2, 0.2, 500)]]
    x1 = x0 + rng.normal(0, 40, x0.shape).clip(-60, 60)
    np.testing.assert_array_equal(np.asarray(jax.jit(d.locate)(jnp.asarray(x0))), geom.locate(x0))
    np.testing.assert_allclose(np.asarray(jax.jit(d.columns)(jnp.asarray(x0), jnp.asarray(x1))),
                               geom.columns(x0, x1), rtol=1e-12, atol=1e-9)
    _, reach = N.candidates(d.grid, x0)
    np.testing.assert_array_equal(np.asarray(d.reach_at(jnp.asarray(x0))), reach)
    far = np.array([[1e5, 0.0, 0.0]])
    assert float(d.reach_at(jnp.asarray(far))[0]) == 120.0 and int(d.locate(jnp.asarray(far))[0]) == 0


def test_device_adaptive_grid_matches_the_reference():
    jnp = pytest.importorskip("jax.numpy")
    from hepsimkernels import navigator_jax as NJ
    geom, rng = dense_geometry()
    d = NJ.DeviceNavigator(geom, cell=100.0, reach=100.0, dtype=jnp.float64, cap=32, depth=4)
    g = d.grid
    assert (g.child >= 0).any() and g.reach.min() < 100.0
    assert max(int(np.diff(off).max()) for off, _ in g.lists if off.size > 1) <= 4 * 32
    x = np.r_[rng.uniform([-10, -10, -10], [210, 210, 30], (3000, 3)), rng.uniform(-600, 600, (2000, 3))]
    np.testing.assert_array_equal(np.asarray(d.locate(jnp.asarray(x))), geom.locate(x))
    reach = np.asarray(d.reach_at(jnp.asarray(x)))
    assert reach[:3000].min() < 100.0
    np.testing.assert_array_equal(reach, N.candidates(g, x)[1])
    u = rng.normal(size=x.shape)
    x1 = x + u / np.linalg.norm(u, axis=1)[:, None] * (reach * rng.uniform(0.2, 1.0, len(x)))[:, None]
    np.testing.assert_allclose(np.asarray(d.columns(jnp.asarray(x), jnp.asarray(x1))), geom.columns(x, x1),
                               atol=1e-9)
    fr = rng.uniform(0, 1, (len(x), 5))                         # points on the chords, located from x's leaf
    pts = x[:, None] + fr[..., None] * (x1 - x)[:, None]
    np.testing.assert_array_equal(np.asarray(d.locate_chord(jnp.asarray(x), jnp.asarray(pts))),
                                  geom.locate(pts.reshape(-1, 3)).reshape(len(x), 5))


def test_device_exact_model(exact_geom):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from hepsimkernels import navigator_jax as NJ
    with pytest.raises(ValueError):
        NJ.DeviceNavigator(exact_geom, cell=100.0, reach=100.0)
    d = NJ.DeviceNavigator(exact_geom, cell=100.0, reach=100.0, exact_device=DeviceDiscs)
    rng = np.random.default_rng(4)
    x0 = np.c_[rng.uniform(-90, 90, (2000, 2)), rng.choice(FOIL[2], 2000) + rng.uniform(-30, 30, 2000)]
    x1 = x0 + rng.normal(0, 30, x0.shape).clip(-55, 55)
    np.testing.assert_array_equal(np.asarray(jax.jit(d.locate)(jnp.asarray(x0))), exact_geom.locate(x0))
    np.testing.assert_allclose(np.asarray(jax.jit(d.columns)(jnp.asarray(x0), jnp.asarray(x1))),
                               exact_geom.columns(x0, x1), rtol=1e-12, atol=1e-9)
    pts = x0[:, None] + rng.uniform(0, 1, (len(x0), 3))[..., None] * (x1 - x0)[:, None]
    np.testing.assert_array_equal(np.asarray(jax.jit(d.locate_chord)(jnp.asarray(x0), jnp.asarray(pts))),
                                  exact_geom.locate(pts.reshape(-1, 3)).reshape(len(x0), 3))


FLOAT32_CHECK = r'''
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import xml.etree.ElementTree as ET
import jax, jax.numpy as jnp
from hepsimkernels import precision as dprec, navigator as N, navigator_jax as NJ
import test_navigator as T
assert dprec.SINGLE
out = sys.argv[2]
ET.ElementTree(T.make_gdml()).write(out + ".gdml")
g = N.Navigator.from_gdml(out + ".gdml", copy=T.COPY, roots=T.ROOTS, ngon=T.NGON)
d = NJ.DeviceNavigator(g, cell=100.0, reach=120.0, dtype=dprec.FLOAT)
rng = np.random.default_rng(4)
x0 = rng.uniform([-1000, -1000, -3100], [1000, 1000, 3100], (4000, 3))
x1 = x0 + rng.normal(0, 40, x0.shape).clip(-60, 60)
loc = np.asarray(dprec.jit(d.locate)(x0))
col = np.asarray(dprec.jit(d.columns)(x0, x1))
assert col.dtype == np.float32, col.dtype
near = T.near_round_edge(x0, 0.01)
assert (loc == g.locate(x0))[~near].mean() > 0.999
err = np.abs(col - g.columns(x0, x1))
assert err.max() < 0.01, err.max()
ge = N.Navigator.from_gdml(out + ".gdml", copy=T.COPY, roots=T.ROOTS, ngon=T.NGON, exact_volume="Foil",
                           exact_builder=T.disc_builder([]))
de = NJ.DeviceNavigator(ge, cell=100.0, reach=100.0, exact_device=T.DeviceDiscs)
x0 = np.c_[rng.uniform(-90, 90, (2000, 2)), rng.choice(T.FOIL[2], 2000) + rng.uniform(-30, 30, 2000)]
x1 = x0 + rng.normal(0, 30, x0.shape).clip(-55, 55)
col = np.asarray(dprec.jit(de.columns)(x0, x1))
assert col.dtype == np.float32
# float32 rounding near a disc rim (a chord grazing it) moves its path by ~sqrt(2 r ulp(x)): a few 0.01 mm here
err = np.abs(col - ge.columns(x0, x1))
assert np.mean(err < 0.01) > 0.999 and err.max() < 0.1, err.max()
print("ok")
'''


def test_device_float32(tmp_path):
    pytest.importorskip("jax")
    env = dict(os.environ, HEPSIMK_DEVICE_FLOAT="float32", PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "tests")]))
    out = subprocess.run([sys.executable, "-c", FLOAT32_CHECK, str(ROOT / "tests"), str(tmp_path / "f32")], env=env,
                         capture_output=True, text=True, timeout=900)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr[-3000:]
