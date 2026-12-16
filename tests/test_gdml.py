"""gdml: signed convex pieces of cone, polyhedra, torus, slab xtru and ring solids (and booleans of them) against the
analytic solids, polygon sides per solid, and the GDML material table (read without changing materials.ELEMENTS)."""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hepsimkernels import gdml as G, materials as HM, world as WD         # noqa: E402


def count(pieces, x):
    """Signed piece count at points x [n, 3] of signed local pieces [(sign, P, lo, hi)]."""
    c = np.zeros(len(x))
    for s, P, lo, hi in pieces:
        c += s * np.all(x @ P[:, :3].T <= P[:, 3] + 1e-9, axis=1)
    return c


def solid(tag, **kw):
    return ET.Element(tag, {k: str(v) for k, v in kw.items()})


def test_cone_against_the_solid():
    rng = np.random.default_rng(5)
    # hollow cone frustum: rmin 20 -> 40, rmax 100 -> 60 over z in [-50, 50], 270 deg from 30 deg
    cone = solid("cone", rmin1=20, rmax1=100, rmin2=40, rmax2=60, z=100, startphi=30, deltaphi=270, aunit="deg")
    x = rng.uniform([-110, -110, -60], [110, 110, 60], (40000, 3))
    r, z = np.hypot(x[:, 0], x[:, 1]), x[:, 2]
    phi = np.mod(np.degrees(np.arctan2(x[:, 1], x[:, 0])) - 30, 360)
    f = (z + 50) / 100
    truth = (np.abs(z) < 50) & (r < 100 + f * (60 - 100)) & (r > 20 + f * (40 - 20)) & (phi < 270)
    got = count(G.signed_local(cone, {}, 512), x) > 0
    edge = (np.abs(r - (100 - 40 * f)) < 0.3) | (np.abs(r - (20 + 20 * f)) < 0.3) | (np.abs(phi) < 0.3) | \
        (np.abs(phi - 270) < 0.3) | (np.abs(np.abs(z) - 50) < 0.3)
    assert np.array_equal(got[~edge], truth[~edge])
    # volume against the frustum's (outer minus inner, 3/4 of a turn)
    full = solid("cone", rmin1=0, rmax1=100, rmin2=0, rmax2=60, z=100, startphi=0, deltaphi=360, aunit="deg")
    x = rng.uniform([-100, -100, -50], [100, 100, 50], (100000, 3))
    vol = 200 * 200 * 100 * np.mean(count(G.signed_local(full, {}, 256), x) > 0)
    assert vol == pytest.approx(np.pi * 100 / 3 * (100 ** 2 + 100 * 60 + 60 ** 2), rel=0.01)


def test_polyhedra_is_exact():
    rng = np.random.default_rng(6)
    # hexagonal polyhedra, tapered: tangent radii rmax 50 -> 80, rmin 10 over z in [0, 40]
    poly = solid("polyhedra", startphi=0, deltaphi=360, numsides=6, aunit="deg")
    for zz, rmax in ((0, 50), (40, 80)):
        poly.append(solid("zplane", z=zz, rmin=10, rmax=rmax))
    x = rng.uniform([-95, -95, -5], [95, 95, 45], (40000, 3))
    a = np.mod(np.arctan2(x[:, 1], x[:, 0]), np.pi / 3) - np.pi / 6     # angle from the face normal
    t = np.hypot(x[:, 0], x[:, 1]) * np.cos(a)                          # distance to the face plane's line
    rm = 50 + 30 * x[:, 2] / 40
    truth = (x[:, 2] > 0) & (x[:, 2] < 40) & (t < rm) & (t > 10)
    edge = (np.abs(t - rm) < 1e-6) | (np.abs(t - 10) < 1e-6)
    assert np.array_equal((count(G.signed_local(poly, {}), x) > 0)[~edge], truth[~edge])


def test_torus_tiles_the_arc():
    rng = np.random.default_rng(7)
    tor = solid("torus", rmin=10, rmax=25, rtor=300, startphi=0, deltaphi=90, aunit="deg")
    pieces = G.signed_local(tor, {}, 256)
    x = rng.uniform([-30, -30, -30], [330, 330, 30], (200000, 3))
    rho = np.hypot(np.hypot(x[:, 0], x[:, 1]) - 300, x[:, 2])
    ph = np.degrees(np.arctan2(x[:, 1], x[:, 0]))
    truth = (rho < 25) & (rho > 10) & (ph > 0) & (ph < 90)
    got = count(pieces, x)
    assert got.max() <= 1 and got.min() >= 0                            # segments tile without overlap
    edge = (np.abs(rho - 25) < 0.5) | (np.abs(rho - 10) < 0.5) | (np.abs(ph) < 0.2) | (np.abs(ph - 90) < 0.2)
    assert np.mean(got[~edge].astype(bool) != truth[~edge]) < 1e-3
    vol = 360 * 360 * 60 * got.mean()
    assert vol == pytest.approx(np.pi * (25 ** 2 - 10 ** 2) * 2 * np.pi * 300 / 4, rel=0.02)


def test_booleans_of_the_new_solids():
    rng = np.random.default_rng(8)
    cone = solid("cone", rmin1=20, rmax1=100, rmin2=40, rmax2=60, z=100, startphi=30, deltaphi=270, aunit="deg")
    sols = {"C": cone, "B": solid("box", x=400, y=400, z=50)}
    x = rng.uniform([-110, -110, -60], [110, 110, 60], (20000, 3))
    inside_cone = count(G.signed_local(cone, {}, 512), x) > 0
    near = np.abs(np.abs(x[:, 2]) - 25) < 1e-6
    for tag, want in (("subtraction", inside_cone & (np.abs(x[:, 2]) >= 25)),
                      ("intersection", inside_cone & (np.abs(x[:, 2]) < 25)),
                      ("union", inside_cone | ((np.abs(x[:, 2]) < 25) & (np.abs(x[:, :2]) < 200).all(1)))):
        b = ET.Element(tag, name="CB")
        ET.SubElement(b, "first", ref="C")
        ET.SubElement(b, "second", ref="B")
        assert np.array_equal((count(G.signed_local(b, sols, 512), x) > 0)[~near], want[~near]), tag
    # a placed second solid (inline position): the box shifted up by 40 cuts only the top of the cone
    b = ET.Element("subtraction", name="CB")
    ET.SubElement(b, "first", ref="C")
    ET.SubElement(b, "second", ref="B")
    ET.SubElement(b, "position", name="p", x="0", y="0", z="40")
    near = np.abs(x[:, 2] - 15) < 1e-6
    want = inside_cone & (x[:, 2] <= 15)
    assert np.array_equal((count(G.signed_local(b, sols, 512), x) > 0)[~near], want[~near])
    # a part that is not supported makes the whole boolean unsupported
    sols["S"] = solid("sphere", rmax=10)
    u = ET.Element("union", name="CS")
    ET.SubElement(u, "first", ref="C")
    ET.SubElement(u, "second", ref="S")
    assert G.signed_local(sols["S"], sols) is None and G.signed_local(u, sols) is None


def _even_odd(v, p):
    v = np.asarray(v, float)
    a, b = v, np.roll(v, -1, axis=0)
    inside = np.zeros(len(p), bool)
    for (x0, y0), (x1, y1) in zip(a, b):
        c = (y0 > p[:, 1]) != (y1 > p[:, 1])
        xi = x0 + (p[:, 1] - y0) * (x1 - x0) / np.where(y1 != y0, y1 - y0, 1.0)
        inside ^= c & (p[:, 0] < xi)
    return inside


def test_xtru_slabs_are_exact_and_few():
    """A stepped outline and a slanted non-convex outline: the slab pieces give the polygon exactly, the stairs in
    about one piece per step and side."""
    rng = np.random.default_rng(9)
    stairs = [(0, 0), (100, 0), (100, 20), (80, 20), (80, 40), (60, 40), (60, 60), (0, 60)]
    slant = [(0, 0), (50, 10), (100, 0), (70, 50), (100, 100), (30, 80), (0, 100), (20, 50)]
    for v, most in ((stairs, 6), (slant, 12)):
        x = ET.Element("xtru")
        for px, py in v:
            x.append(solid("twoDimVertex", x=px, y=py))
        x.append(solid("section", zOrder=0, zPosition=-5, xOffset=0, yOffset=0, scalingFactor=1))
        x.append(solid("section", zOrder=1, zPosition=5, xOffset=0, yOffset=0, scalingFactor=1))
        pieces = G.signed_local(x, {})
        assert len(pieces) <= most
        p = np.c_[rng.uniform(-5, 105, (20000, 2)), rng.uniform(-6, 6, 20000)]
        got = count(pieces, p)
        assert got.max() <= 1
        truth = _even_odd(v, p[:, :2]) & (np.abs(p[:, 2]) < 5)
        edge = np.abs(np.abs(p[:, 2]) - 5) < 1e-9
        assert np.array_equal(got[~edge] > 0, truth[~edge])


def test_rings_are_trapezoids_at_the_ring():
    """A tube with rmin > RING rmax is built from one trapezoid per polygon edge: the same polygonal solid as
    world.signed_local's axis wedges, with no piece reaching into the bore."""
    rng = np.random.default_rng(11)
    tube = solid("tube", rmin=900, rmax=1000, z=200, startphi=10, deltaphi=300, aunit="deg")
    ring = G.signed_local(tube, {}, 64)
    assert all(s == 1 for s, *_ in ring) and len(ring) == 4 * int(np.ceil(64 * 75 / 360))
    assert all(np.hypot(max(lo[0], -hi[0], 0), max(lo[1], -hi[1], 0)) > 600 for _, _, lo, hi in ring)
    x = rng.uniform([-1010, -1010, -110], [1010, 1010, 110], (200000, 3))
    want = count(WD.signed_local(tube, {}, 64), x)
    got = count(ring, x)
    assert got.max() <= 1 and np.array_equal(got, want)
    pc = solid("polycone", startphi=0, deltaphi=360, aunit="deg")
    for zz in (0, 30):
        pc.append(solid("zplane", z=zz, rmin=400, rmax=420))
    assert np.array_equal(count(G.signed_local(pc, {}, 128), x), count(WD.signed_local(pc, {}, 128), x))
    # a thick tube keeps world's wedges
    thick = solid("tube", rmin=100, rmax=1000, z=200, deltaphi=360, aunit="deg")
    assert len(G.signed_local(thick, {}, 64)) == len(WD.signed_local(thick, {}, 64))


def test_sides_per_solid():
    assert G.ngon_for(2.5, 128, None) == 128
    assert G.ngon_for(2.5, 128, 0.1) == 12
    assert G.ngon_for(1000.0, 128, 0.1) == 128
    assert G.ngon_for(None, 64, 0.1) == 64
    for r in (5.0, 50.0, 300.0):
        n = G.ngon_for(r, 4096, 0.1)
        assert n % 4 == 0 and r * (np.pi / n) ** 2 / 2 <= 0.1 < r * (np.pi / (n - 4)) ** 2 / 2 + 1e-12


def test_leaf_names():
    assert G.leaf("Foil_10x7f3a") == "Foil_1" and G.leaf("Panel_3_12") == "Panel_3_12" and G.leaf("Box2") == "Box2"
    c = G.COPY_INDICES
    assert G.leaf("Foil_10x7f3a", c) == "Foil" and G.leaf("Panel_3_12", c) == "Panel" and G.leaf("Box2", c) == "Box2"


def inside(solid, sols, x, ngon=256):
    pieces = G.signed_local(solid, sols, ngon)
    assert pieces is not None
    return count(pieces, np.asarray(x, float)) > 0


def boolean(tag, first, second, *extra):
    b = ET.Element(tag, name="AB")
    ET.SubElement(b, "first", ref=first)
    ET.SubElement(b, "second", ref=second)
    for k, attrs in extra:
        ET.SubElement(b, k, {a: str(v) for a, v in attrs.items()})
    return b


def test_boolean_placements_and_units():
    """A boolean's second solid rotated (unit degree or rad) and its first solid moved (firstposition, in cm):
    both placed as Geant4 places them; an unknown unit or a reference to a defined position is not supported."""
    sols = {"A": solid("box", x=200, y=20, z=20, lunit="mm"), "B": solid("box", x=200, y=10, z=100, lunit="mm")}
    pts = [[0, 0, 0], [50, 0, 0], [120, 0, 0], [-80, 0, 0], [-60, 0, 0], [3, 5, 0], [0, 8, 0]]
    want = [False, True, True, False, True, False, False]
    for rot in (dict(z=90, unit="degree"), dict(z=np.pi / 2, unit="rad"), dict(z=-90)):
        b = boolean("subtraction", "A", "B", ("firstposition", dict(x=3, unit="cm")), ("rotation", rot))
        assert inside(b, sols, pts).tolist() == want, rot
    # unrotated, the second box covers the first's whole length near y = 0
    b = boolean("subtraction", "A", "B", ("firstposition", dict(x=30)))
    assert not inside(b, sols, [[50, 0, 0]])[0] and inside(b, sols, [[50, 7, 0]])[0]
    for extra in (("position", dict(x=1, unit="inch")), ("rotation", dict(z=1, unit="grad")),
                  ("positionref", dict(ref="p")), ("firstrotationref", dict(ref="r"))):
        assert G.signed_local(boolean("union", "A", "B", extra), sols) is None, extra


def test_units_of_solids():
    """mm only for lengths; angles in deg, degree, rad or radian."""
    assert G.signed_local(solid("box", x=10, y=10, z=10, lunit="cm"), {}) is None
    assert G.signed_local(solid("tube", rmax=10, z=10, deltaphi=1, aunit="grad"), {}) is None
    x = np.random.default_rng(14).uniform(-12, 12, (5000, 3))
    ref = inside(solid("tube", rmin=2, rmax=10, z=10, startphi=0, deltaphi=180, aunit="deg"), {}, x)
    for kw in (dict(deltaphi=180, aunit="degree"), dict(deltaphi=np.pi, aunit="rad"),
               dict(deltaphi=np.pi, aunit="radian")):
        assert np.array_equal(inside(solid("tube", rmin=2, rmax=10, z=10, startphi=0, **kw), {}, x), ref), kw
    pc = solid("polycone", startphi=0, deltaphi=np.pi, aunit="radian")
    for zz in (-5, 5):
        pc.append(solid("zplane", z=zz, rmin=2, rmax=10))
    assert np.array_equal(inside(pc, {}, x), ref)


def test_polyhedra_sector():
    """A polyhedra of 4 sides over 240 degrees from 30: each face planar at its tangent radius; a side of 180
    degrees or more is not supported."""
    rng = np.random.default_rng(15)
    poly = solid("polyhedra", startphi=30, deltaphi=240, numsides=4, aunit="deg")
    for zz in (-10, 10):
        poly.append(solid("zplane", z=zz, rmin=0, rmax=50))
    x = rng.uniform([-110, -110, -12], [110, 110, 12], (40000, 3))
    rel = np.mod(np.degrees(np.arctan2(x[:, 1], x[:, 0])) - 30, 360)
    k = np.floor(rel / 60)
    t = np.hypot(x[:, 0], x[:, 1]) * np.cos(np.radians(rel - 60 * k - 30))
    truth = (rel < 240) & (t < 50) & (np.abs(x[:, 2]) < 10)
    edge = (np.abs(t - 50) < 1e-6) | (np.minimum(rel, 360 - rel) < 1e-6) | (np.abs(rel - 240) < 1e-6)
    assert np.array_equal(inside(poly, {}, x)[~edge], truth[~edge])
    wide = solid("polyhedra", startphi=0, deltaphi=240, numsides=1, aunit="deg")
    for zz in (-10, 10):
        wide.append(solid("zplane", z=zz, rmin=0, rmax=50))
    assert G.signed_local(wide, {}) is None


def test_xtru_offsets():
    v = [(0, 0), (10, 0), (10, 10), (0, 10)]

    def xtru(o0, o1):
        x = ET.Element("xtru")
        for px, py in v:
            x.append(solid("twoDimVertex", x=px, y=py))
        x.append(solid("section", zOrder=0, zPosition=-5, xOffset=o0[0], yOffset=o0[1], scalingFactor=1))
        x.append(solid("section", zOrder=1, zPosition=5, xOffset=o1[0], yOffset=o1[1], scalingFactor=1))
        return x

    assert inside(xtru((20, 5), (20, 5)), {}, [[25, 10, 0], [5, 5, 0]]).tolist() == [True, False]
    assert G.signed_local(xtru((0, 0), (5, 0)), {}) is None


MATS = """<gdml><materials>
<isotope N="27" Z="13" name="Al270x1"><atom unit="g/mole" value="26.9815"/></isotope>
<isotope N="1" Z="1" name="H10x2"><atom unit="g/mole" value="1.00782"/></isotope>
<isotope N="2" Z="1" name="H20x3"><atom unit="g/mole" value="2.0141"/></isotope>
<isotope N="12" Z="6" name="C120x4"><atom unit="g/mole" value="12"/></isotope>
<isotope N="181" Z="73" name="Ta1810x5"><atom unit="g/mole" value="180.948"/></isotope>
<element name="Al0x10"><fraction n="1" ref="Al270x1"/></element>
<element name="H0x11"><fraction n="0.999885" ref="H10x2"/><fraction n="0.000115" ref="H20x3"/></element>
<element name="C0x12"><fraction n="1" ref="C120x4"/></element>
<element name="Tantalum0x13"><fraction n="1" ref="Ta1810x5"/></element>
<material name="Poly0x20" state="solid"><MEE unit="eV" value="57.4"/><D unit="g/cm3" value="0.94"/>
  <composite n="2" ref="H0x11"/><composite n="1" ref="C0x12"/></material>
<material name="Mix0x21" state="solid"><MEE unit="eV" value="150"/><D unit="g/cm3" value="2.0"/>
  <fraction n="0.5" ref="Poly0x20"/><fraction n="0.3" ref="Al0x10"/><fraction n="0.2" ref="Tantalum0x13"/></material>
<material Z="13" name="TargetAl0x22" state="solid"><MEE unit="eV" value="166"/><D unit="g/cm3" value="2.699"/>
  <atom unit="g/mole" value="26.9815"/></material>
<material Z="92" name="Uranium0x24" state="solid"><MEE unit="eV" value="890"/><D unit="g/cm3" value="18.95"/>
  <atom unit="g/mole" value="238.029"/></material>
<material name="Gas0x23" state="gas"><MEE unit="eV" value="100"/><D unit="mg/cm3" value="1.7"/>
  <fraction n="1" ref="C0x12"/></material>
</materials></gdml>"""


def test_gdml_materials_leave_the_element_table_alone(tmp_path):
    p = tmp_path / "m.gdml"
    p.write_text(MATS)
    before = dict(HM.ELEMENTS)
    m, added = G.gdml_materials(p)
    assert HM.ELEMENTS == before                                       # no global change
    assert added == {"Tantalum": (73.0, 180.948), "Z92": (92.0, 238.029)}
    poly = m["Poly"]
    wh = 2 * HM.ELEMENTS["H"][1] / (2 * HM.ELEMENTS["H"][1] + HM.ELEMENTS["C"][1])
    assert poly.rho == 0.94 and poly.I_eV == 57.4 and poly.fractions["H"] == pytest.approx(wh)
    mix = m["Mix"]
    assert sum(mix.fractions.values()) == pytest.approx(1.0)
    assert mix.fractions["C"] == pytest.approx(0.5 * (1 - wh)) and mix.fractions["Tantalum"] == pytest.approx(0.2)
    assert m["TargetAl"].fractions == {"Al": 1.0} and m["Uranium"].fractions == {"Z92": 1.0}
    assert m["Gas"].state == "gas" and m["Gas"].rho == pytest.approx(1.7e-3)
    # an explicit table that has the element already: nothing to add, its symbol is used
    table = dict(HM.ELEMENTS, Ta=(73, 180.94788))
    m2, added2 = G.gdml_materials(p, table)
    assert "Ta" in m2["Mix"].fractions and added2 == {"Z92": (92.0, 238.029)} and "Tantalum" not in table
    # a caller registers the added elements before a kernel uses the materials
    saved = dict(HM.ELEMENTS)
    try:
        HM.ELEMENTS.update(added)
        assert m["Mix"].zeff == pytest.approx(sum(w * HM.ELEMENTS[e][0] for e, w in mix.fractions.items()))
    finally:
        HM.ELEMENTS.clear()
        HM.ELEMENTS.update(saved)
    get = G.materials_lookup(m)
    assert get("G4_Al") is HM.ALUMINIUM and get("Mix") == mix
    with pytest.raises(KeyError):
        get("Nothing")
    assert G.materials_lookup(m, registry=lambda n: m["Gas"])("Mix") is m["Gas"]


ENRICHED = """<gdml><materials>
<isotope N="10" Z="5" name="B100x1"><atom unit="g/mole" value="10.0129"/></isotope>
<isotope N="11" Z="5" name="B110x2"><atom unit="g/mole" value="11.0093"/></isotope>
<element name="Boron0x10"><fraction n="0.199" ref="B100x1"/><fraction n="0.801" ref="B110x2"/></element>
<element name="B10Enriched0x11"><fraction n="0.95" ref="B100x1"/><fraction n="0.05" ref="B110x2"/></element>
<element name="B0x12"><fraction n="0.95" ref="B100x1"/><fraction n="0.05" ref="B110x2"/></element>
<material name="Natural0x20" state="solid"><MEE unit="eV" value="76"/><D unit="g/cm3" value="2.37"/>
  <fraction n="1" ref="Boron0x10"/></material>
<material name="Enriched0x21" state="solid"><MEE unit="eV" value="76"/><D unit="g/cm3" value="2.2"/>
  <fraction n="0.5" ref="B10Enriched0x11"/><fraction n="0.5" ref="B0x12"/></material>
<material name="NoMee0x22" state="solid"><D unit="g/cm3" value="2.2"/><fraction n="1" ref="Boron0x10"/></material>
</materials></gdml>"""


def test_enriched_elements_keep_their_mass(tmp_path):
    """An element whose A is more than ENRICHED_TOL from the table's for its Z keeps its own symbol and A (also one
    named like a table symbol); a natural one takes the table's symbol; a material without MEE gets Geant4's I and
    density effect (test_g4ionis checks their values), or is left out with missing_mee="skip"."""
    p = tmp_path / "e.gdml"
    p.write_text(ENRICHED)
    m, added = G.gdml_materials(p)
    a = 0.95 * 10.0129 + 0.05 * 11.0093
    assert m["Natural"].fractions == {"B": 1.0}
    assert set(added) == {"B10Enriched", f"B_A{a:.4f}"}
    for k in added:
        assert added[k][0] == 5.0 and added[k][1] == pytest.approx(a)
    assert m["Enriched"].fractions == pytest.approx({"B10Enriched": 0.5, f"B_A{a:.4f}": 0.5})
    assert m["NoMee"].I_eV == pytest.approx(76.0) and m["NoMee"].fractions == {"B": 1.0}
    assert "NoMee" not in G.gdml_materials(p, missing_mee="skip")[0]
