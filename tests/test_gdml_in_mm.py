"""gdml.in_mm and csg's GDML materials as some writers give them: a nest in cm and m with placements by reference
(defined positions and rotations, also of a boolean's first and second constituents) reads, after in_mm, as the same
nest written in mm inline, by csg.NestedNavigator and by gdml.subtree_pieces; materials given as composites by atom
count, with a density without unit and no MEE, read with Geant4's I and the same values gdml.gdml_materials gives."""
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from hepsimkernels import csg, g4ionis, gdml

MATERIALS = """
<materials>
  <element name="argon" formula="Ar" Z="18"><atom value="39.948"/></element>
  <element name="hydrogen" formula="H" Z="1"><atom value="1.00794"/></element>
  <element name="oxygen" formula="O" Z="8"><atom value="15.9994"/></element>
  <element name="iron" formula="Fe" Z="26"><atom value="55.845"/></element>
  <material name="Vacuum" formula=""><D value="1e-25"/><composite ref="hydrogen" n="1"/></material>
  <material name="LAr" formula=""><D value="1.4"/><composite ref="argon" n="1"/></material>
  <material name="Water" formula="H2O"><D value="1.0"/><composite ref="hydrogen" n="2"/><composite ref="oxygen" n="1"/>
  </material>
  <material name="Steel" state="solid"><MEE unit="eV" value="286"/><D unit="g/cm3" value="7.86"/>
    <fraction n="1.0" ref="iron"/></material>
</materials>"""

# the same nest twice: in cm with defined placements, and in mm inline
CM = """<gdml>
<define>
  <position name="tank_pos" unit="cm" x="10" y="0" z="-5"/>
  <rotation name="rx90" unit="deg" x="90" y="0" z="0"/>
  <position name="rod_pos" unit="cm" x="3" y="2" z="0"/>
  <position name="hole_pos" unit="cm" x="1.5" y="0" z="0"/>
  <position name="first_pos" unit="cm" x="0.5" y="0" z="0"/>
  <rotation name="first_rot" unit="deg" x="0" y="0" z="90"/>
</define>
""" + MATERIALS + """
<solids>
  <box name="world" lunit="cm" x="1000" y="1000" z="1000"/>
  <box name="hall" lunit="cm" x="400" y="400" z="400"/>
  <box name="tank" lunit="cm" x="60" y="40" z="80"/>
  <tube name="rod" lunit="cm" aunit="deg" rmin="0" rmax="2.5" z="30" startphi="0" deltaphi="360"/>
  <box name="plate_a" lunit="cm" x="8" y="8" z="1"/>
  <tube name="plate_b" lunit="cm" aunit="deg" rmin="0" rmax="1" z="4" startphi="0" deltaphi="360"/>
  <subtraction name="plate"><first ref="plate_a"/><second ref="plate_b"/><positionref ref="hole_pos"/>
    <firstpositionref ref="first_pos"/><firstrotationref ref="first_rot"/></subtraction>
  <cone name="cup" lunit="cm" aunit="deg" rmin1="0" rmax1="3" rmin2="0" rmax2="3" z="4" startphi="0" deltaphi="360"/>
</solids>
<structure>
  <volume name="Rod"><materialref ref="Steel"/><solidref ref="rod"/></volume>
  <volume name="Plate"><materialref ref="Steel"/><solidref ref="plate"/></volume>
  <volume name="Cup"><materialref ref="Water"/><solidref ref="cup"/></volume>
  <volume name="Tank"><materialref ref="LAr"/><solidref ref="tank"/>
    <physvol><volumeref ref="Rod"/><positionref ref="rod_pos"/><rotationref ref="rx90"/></physvol>
    <physvol><volumeref ref="Plate"/><position name="p" unit="cm" x="-10" y="-5" z="20"/></physvol>
    <physvol><volumeref ref="Cup"/><position name="c" unit="m" x="-0.15" y="0.1" z="-0.2"/></physvol>
  </volume>
  <volume name="Hall"><materialref ref="Vacuum"/><solidref ref="hall"/>
    <physvol><volumeref ref="Tank"/><positionref ref="tank_pos"/></physvol></volume>
  <volume name="World"><materialref ref="Vacuum"/><solidref ref="world"/>
    <physvol><volumeref ref="Hall"/></physvol></volume>
</structure>
<setup name="Default" version="1.0"><world ref="World"/></setup>
</gdml>"""

MM = """<gdml>""" + MATERIALS + """
<solids>
  <box name="world" lunit="mm" x="10000" y="10000" z="10000"/>
  <box name="hall" x="4000" y="4000" z="4000"/>
  <box name="tank" x="600" y="400" z="800"/>
  <tube name="rod" aunit="deg" rmin="0" rmax="25" z="300" startphi="0" deltaphi="360"/>
  <box name="plate_a" x="80" y="80" z="10"/>
  <tube name="plate_b" aunit="deg" rmin="0" rmax="10" z="40" startphi="0" deltaphi="360"/>
  <subtraction name="plate"><first ref="plate_a"/><second ref="plate_b"/><position name="h" unit="mm" x="15"/>
    <firstposition name="f" unit="mm" x="5"/><firstrotation name="g" unit="deg" z="90"/></subtraction>
  <cone name="cup" aunit="deg" rmin1="0" rmax1="30" rmin2="0" rmax2="30" z="40" startphi="0" deltaphi="360"/>
</solids>
<structure>
  <volume name="Rod"><materialref ref="Steel"/><solidref ref="rod"/></volume>
  <volume name="Plate"><materialref ref="Steel"/><solidref ref="plate"/></volume>
  <volume name="Cup"><materialref ref="Water"/><solidref ref="cup"/></volume>
  <volume name="Tank"><materialref ref="LAr"/><solidref ref="tank"/>
    <physvol><volumeref ref="Rod"/><position name="r" unit="mm" x="30" y="20" z="0"/>
      <rotation name="q" unit="deg" x="90"/></physvol>
    <physvol><volumeref ref="Plate"/><position name="p" unit="mm" x="-100" y="-50" z="200"/></physvol>
    <physvol><volumeref ref="Cup"/><position name="c" unit="mm" x="-150" y="100" z="-200"/></physvol>
  </volume>
  <volume name="Hall"><materialref ref="Vacuum"/><solidref ref="hall"/>
    <physvol><volumeref ref="Tank"/><position name="t" unit="mm" x="100" y="0" z="-50"/></physvol></volume>
  <volume name="World"><materialref ref="Vacuum"/><solidref ref="world"/>
    <physvol><volumeref ref="Hall"/></physvol></volume>
</structure>
<setup name="Default" version="1.0"><world ref="World"/></setup>
</gdml>"""


def write(path, text, convert=False):
    root = ET.fromstring(text)
    ET.ElementTree(gdml.in_mm(root) if convert else root).write(path)
    return str(path)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("in_mm")
    return write(d / "cm.gdml", CM, convert=True), write(d / "mm.gdml", MM)


def test_cm_and_references_need_conversion(tmp_path):
    with pytest.raises(ValueError):
        csg.NestedNavigator.from_gdml(write(tmp_path / "raw.gdml", CM), ("Hall",))


def test_converted_nest_is_the_mm_nest(files):
    a, b = (csg.NestedNavigator.from_gdml(f, ("Hall",)) for f in files)
    assert a.labels == b.labels == ["vacuum", "Tank|LAr", "Rod|Steel", "Plate|Steel", "Cup|Water"]
    for va, vb in zip(a.volumes, b.volumes):
        np.testing.assert_allclose(va[1], vb[1], rtol=0, atol=1e-15)
        np.testing.assert_allclose(va[2], vb[2], rtol=0, atol=1e-12)
        for x, y in zip(va[0].bounds(), vb[0].bounds()):
            np.testing.assert_allclose(x, y, rtol=0, atol=1e-12)
    rng = np.random.default_rng(1)
    near = np.array([[130.0, 20.0, -50.0], [0.0, -50.0, 150.0], [-50.0, 100.0, -250.0]])     # rod, plate, cup
    x = np.r_[rng.uniform([-250, -250, -500], [450, 250, 400], (20000, 3)),
              near[rng.integers(0, 3, 6000)] + rng.normal(0, 30, (6000, 3))]
    la = a.locate(x)
    np.testing.assert_array_equal(la, b.locate(x))
    assert set(np.unique(la)) == {0, 1, 2, 3, 4}                   # every volume is sampled
    y = x + np.random.default_rng(2).normal(0, 80, x.shape)
    ca, cb = a.columns(x, y), b.columns(x, y)
    for m in cb:
        np.testing.assert_allclose(ca[m], cb[m], rtol=0, atol=1e-9)


def test_converted_pieces_are_the_mm_pieces(files):
    (pa, sa), (pb, sb) = (gdml.subtree_pieces(f, "Tank") for f in files)
    assert sa == sb == {} and len(pa) == len(pb) > 0
    for (ga, ka, Pa, la, ha), (gb, kb, Pb, lb, hb) in zip(pa, pb):
        assert (ga, ka) == (gb, kb)
        np.testing.assert_allclose(Pa, Pb, rtol=1e-12, atol=1e-9)


def test_materials_from_composites_without_mee(files):
    """LAr and water by atom count, density without unit, no MEE: Geant4's I from the elements, and the values
    gdml.gdml_materials reads; a material with an MEE keeps it."""
    nav = csg.NestedNavigator.from_gdml(files[0], ("Hall",))
    lar, water, steel = nav.materials["LAr"], nav.materials["Water"], nav.materials["Steel"]
    assert lar.rho == 1.4 and lar.fractions == {"argon": 1.0}
    assert lar.I_eV == g4ionis.mean_excitation_eV({"argon": 1.0}, {"argon": (18.0, 39.948)}, name="LAr")
    assert lar.I_eV == pytest.approx(188.0, abs=0.5)               # Geant4's argon I
    h = 2 * 1.00794 / (2 * 1.00794 + 15.9994)
    assert water.fractions == pytest.approx({"hydrogen": h, "oxygen": 1 - h}, rel=1e-12)
    assert steel.I_eV == 286.0
    ref = gdml.gdml_materials(files[0])[0]["LAr"]          # (water: gdml_materials takes its table's A for H and O)
    assert lar.rho == ref.rho and lar.I_eV == pytest.approx(ref.I_eV, rel=1e-12)
    assert ref.fractions == {"Ar": 1.0}
    np.testing.assert_allclose(lar.sternheimer, ref.sternheimer, rtol=1e-9)


def test_angles_without_unit_are_rad(tmp_path, files):
    """A rotation without unit and a solid's angles without aunit are rad (Geant4): in_mm writes the unit out, and
    the nest reads as the one in deg."""
    text = CM.replace('<rotation name="rx90" unit="deg" x="90" y="0" z="0"/>',
                      '<rotation name="rx90" x="1.5707963267948966" y="0" z="0"/>')
    text = text.replace('aunit="deg" rmin="0" rmax="2.5" z="30" startphi="0" deltaphi="360"',
                        'rmin="0" rmax="2.5" z="30" startphi="0" deltaphi="6.283185307179586"')
    assert text.count("1.5707963267948966") == 1 and text.count("6.283185307179586") == 1
    out = gdml.in_mm(ET.fromstring(text))
    assert out.find("solids/tube[@name='rod']").get("aunit") == "rad"
    assert out.find("structure/volume[@name='Tank']/physvol/rotation").get("unit") == "rad"
    a = csg.NestedNavigator.from_gdml(write(tmp_path / "rad.gdml", text, convert=True), ("Hall",))
    b = csg.NestedNavigator.from_gdml(files[1], ("Hall",))
    for va, vb in zip(a.volumes, b.volumes):
        np.testing.assert_allclose(va[1], vb[1], rtol=0, atol=1e-15)
    x = np.random.default_rng(3).uniform([-250, -250, -500], [450, 250, 400], (20000, 3))
    np.testing.assert_array_equal(a.locate(x), b.locate(x))
    (pa, _), (pb, _) = (gdml.subtree_pieces(f, "Tank") for f in (str(tmp_path / "rad.gdml"), files[1]))
    for (_, _, Pa, _, _), (_, _, Pb, _, _) in zip(pa, pb):
        np.testing.assert_allclose(Pa, Pb, rtol=1e-12, atol=1e-9)


def test_scaled_placement_stays_refused(tmp_path):
    """A scaleref is written inline as its scale: the pieces skip the placement and csg refuses it."""
    text = CM.replace('<position name="tank_pos" unit="cm" x="10" y="0" z="-5"/>',
                      '<position name="tank_pos" unit="cm" x="10" y="0" z="-5"/>'
                      '<scale name="refl" x="-1" y="1" z="1"/>')
    text = text.replace('<rotationref ref="rx90"/></physvol>',
                        '<rotationref ref="rx90"/><scaleref ref="refl"/></physvol>')
    out = gdml.in_mm(ET.fromstring(text))
    pv = out.find("structure/volume[@name='Tank']/physvol")
    assert pv.find("scaleref") is None and pv.find("scale").get("x") == "-1"
    path = write(tmp_path / "scaled.gdml", text, convert=True)
    _, skipped = gdml.subtree_pieces(path, "Tank")
    assert skipped == {("Rod", "placement", ""): 1}
    with pytest.raises(ValueError, match="scaled"):
        csg.NestedNavigator.from_gdml(path, ("Hall",))


def test_placements_in_assemblies():
    root = ET.fromstring('<gdml><define><position name="p" unit="cm" x="1" y="2" z="3"/></define><structure>'
                         '<assembly name="A"><physvol><volumeref ref="V"/><positionref ref="p"/></physvol></assembly>'
                         '</structure></gdml>')
    q = gdml.in_mm(root).find("structure/assembly/physvol/position")
    assert [float(q.get(a)) for a in "xyz"] == [10.0, 20.0, 30.0] and q.get("unit") == "mm"


def test_lengths_of_child_elements():
    """zplanes, xtru vertices and sections scale with their solid's unit; unitless attributes do not."""
    root = ET.fromstring('<gdml><solids><polycone name="p" lunit="cm" aunit="deg" startphi="0" deltaphi="90">'
                         '<zplane z="-2" rmin="0.5" rmax="3"/></polycone><xtru name="x" lunit="m">'
                         '<twoDimVertex x="1" y="2"/><section zOrder="0" zPosition="-0.5" xOffset="0.25" yOffset="0" '
                         'scalingFactor="1"/></xtru></solids></gdml>')
    out = gdml.in_mm(root)
    z, v, sec = (out.find(f"solids/{k}") for k in ("polycone/zplane", "xtru/twoDimVertex", "xtru/section"))
    assert [float(z.get(a)) for a in ("z", "rmin", "rmax")] == [-20.0, 5.0, 30.0]
    assert [float(v.get(a)) for a in "xy"] == [1000.0, 2000.0]
    assert [float(sec.get(a)) for a in ("zPosition", "xOffset", "yOffset")] == [-500.0, 250.0, 0.0]
    assert sec.get("scalingFactor") == "1" and out.find("solids/polycone").get("deltaphi") == "90"
    assert {s.get("lunit") for s in out.find("solids")} == {"mm"}


def test_input_is_unchanged():
    root = ET.fromstring(CM)
    before = ET.tostring(root)
    gdml.in_mm(root)
    assert ET.tostring(root) == before


@pytest.mark.parametrize("old,new,match", [
    ('lunit="cm" x="60"', 'lunit="inch" x="60"', "unknown length unit"),
    ('rmax="2.5"', 'rmax="2.5*cm"', "not a number"),
    ('<positionref ref="rod_pos"/>', '<positionref ref="nowhere"/>', "no defined position"),
    ('<rotationref ref="rx90"/>', '<rotationref ref="rod_pos"/>', "no defined rotation"),
    ('<box name="hall" lunit="cm"', '<tet name="t" lunit="cm"/><box name="hall" lunit="cm"', "not converted"),
    ('aunit="deg" rmin="0" rmax="2.5"', 'aunit="grad" rmin="0" rmax="2.5"', "unknown angle unit"),
    ('rmax="2.5"', 'rmax="nan"', "not a number"),
    ('rmax="2.5"', 'rmax="2_5"', "not a number"),
    ('unit="deg" x="90"', 'unit="deg" x="pi/2"', "not a number"),
    ('<scaleref', '<scaleref', ""),
    ('<physvol><volumeref ref="Hall"/></physvol>',
     '<physvol><volumeref ref="Hall"/></physvol><divisionvol axis="kXAxis" number="2" unit="cm" width="0" offset="0">'
     '<volumeref ref="Rod"/></divisionvol>', "divisionvol in cm"),
])
def test_refusals(old, new, match):
    if old == "<scaleref":                                       # a scale by reference that is not defined
        text = CM.replace('<rotationref ref="rx90"/></physvol>',
                          '<rotationref ref="rx90"/><scaleref ref="no"/></physvol>')
        match = "no defined scale"
    else:
        assert CM.count(old) == 1
        text = CM.replace(old, new)
    with pytest.raises(ValueError, match=match):
        gdml.in_mm(ET.fromstring(text))


def test_expressions_in_mm_are_refused():
    """Lengths in mm are checked as numbers too (nothing to convert, but the readers would not evaluate them)."""
    assert MM.count('rmax="25"') == 1
    with pytest.raises(ValueError, match="not a number"):
        gdml.in_mm(ET.fromstring(MM.replace('rmax="25"', 'rmax="2.5*cm"')))


def _material(body):
    nodes = {e.get("name"): e for e in ET.fromstring(MATERIALS)}
    m = ET.fromstring(body)
    nodes[m.get("name")] = m
    return csg.gdml_material(m.get("name"), nodes)


@pytest.mark.parametrize("body", [
    '<material name="M"><D value="1"/><composite ref="hydrogen" n="2"/><fraction ref="oxygen" n="0.5"/></material>',
    '<material name="M"><D value="1"/><composite ref="LAr" n="1"/></material>',
    '<material name="M"><D value="1"/><composite ref="hydrogen" n="1.5"/></material>',
])
def test_composite_refusals(body):
    """Composites count atoms (integers) of elements, not mixed with fractions (Geant4)."""
    with pytest.raises(ValueError, match="composition"):
        _material(body)


def test_density_and_mee_units():
    """A density in mg/cm3 and an MEE without unit (eV) as Geant4 reads them; the MEE material's density effect is
    gdml_materials'."""
    a = _material('<material name="M" state="gas"><D value="1.784" unit="mg/cm3"/><MEE value="188"/>'
                  '<composite ref="argon" n="1"/></material>')
    assert a.rho == pytest.approx(1.784e-3, rel=1e-12) and a.I_eV == 188.0


def test_mee_material_density_effect(files):
    steel = csg.NestedNavigator.from_gdml(files[0], ("Hall",)).materials["Steel"]
    np.testing.assert_allclose(steel.sternheimer, gdml.gdml_materials(files[0])[0]["Steel"].sternheimer, rtol=1e-9)
