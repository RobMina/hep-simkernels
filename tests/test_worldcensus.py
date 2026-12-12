"""worldcensus: which GDML volumes the world loaders keep, on a small synthetic GDML (no data files)."""
import numpy as np
import pytest

from hepsimkernels import worldcensus as W

GDML = """<?xml version="1.0"?>
<gdml>
 <materials>
  <material name="G4_Al0xabc"><D value="2.699"/></material>
  <material name="G4_Fe0xdef"><D value="7.874"/></material>
  <material name="G4_AIR0x1"><D value="0.0012"/></material>
 </materials>
 <solids>
  <box name="World" x="40000" y="40000" z="40000"/>
  <box name="Slab" x="1000" y="100" z="1000"/>
  <tube name="Pipe" rmin="90" rmax="100" z="2000" deltaphi="360" aunit="deg"/>
  <sphere name="Ball" rmin="0" rmax="100" deltaphi="360" starttheta="0" deltatheta="180" aunit="deg"/>
  <box name="Cut" x="10" y="10" z="10"/>
  <subtraction name="Holed"><first ref="Slab"/><second ref="Cut"/></subtraction>
  <box name="Hall" x="5000" y="5000" z="5000"/>
 </solids>
 <structure>
  <volume name="SlabLV"><materialref ref="G4_Al0xabc"/><solidref ref="Slab"/></volume>
  <volume name="PipeLV"><materialref ref="G4_Fe0xdef"/><solidref ref="Pipe"/></volume>
  <volume name="BallLV"><materialref ref="G4_Fe0xdef"/><solidref ref="Ball"/></volume>
  <volume name="HoledLV"><materialref ref="G4_Al0xabc"/><solidref ref="Holed"/></volume>
  <volume name="HallLV"><materialref ref="G4_AIR0x1"/><solidref ref="Hall"/>
   <physvol><volumeref ref="SlabLV"/><position name="p1" x="0" y="1000" z="0"/></physvol>
   <physvol><volumeref ref="PipeLV"/><position name="p2" x="0" y="-5000" z="0"/></physvol>
  </volume>
  <volume name="WorldLV"><materialref ref="G4_AIR0x1"/><solidref ref="World"/>
   <physvol><volumeref ref="HallLV"/></physvol>
   <physvol><volumeref ref="BallLV"/><position name="p3" x="0" y="3000" z="0"/></physvol>
   <physvol><volumeref ref="HoledLV"/><position name="p4" x="0" y="5000" z="0"/></physvol>
  </volume>
 </structure>
 <setup name="Default" version="1.0"><world ref="WorldLV"/></setup>
</gdml>
"""


@pytest.fixture
def gdml(tmp_path):
    p = tmp_path / "w.gdml"
    p.write_text(GDML)
    return str(p)


def test_census_classes_and_mass(gdml):
    c = W.census(gdml)
    assert set(c) == {("load", "box", "G4_Al"), ("load_tubes", "tube", "G4_Fe"), ("skipped", "sphere", "G4_Fe"),
                      ("load_subtraction_first_only", "box", "G4_Al")}
    assert c[("load", "box", "G4_Al")]["kg"] == pytest.approx(1e8 * 1e-3 * 2.699 * 1e-3)   # 0.1 m3 of Al
    pipe = np.pi * (100 ** 2 - 90 ** 2) * 2000
    assert c[("load_tubes", "tube", "G4_Fe")]["kg"] == pytest.approx(pipe * 1e-6 * 7.874)
    assert c[("skipped", "sphere", "G4_Fe")]["kg"] == pytest.approx(4 / 3 * np.pi * 1e6 * 1e-6 * 7.874)


def test_census_y_min_drops_low_volumes(gdml):
    c = W.census(gdml, y_min=0.0)
    assert ("load_tubes", "tube", "G4_Fe") not in c and ("load", "box", "G4_Al") in c


def test_main_prints_the_totals(gdml, capsys):
    W.main([gdml, "--top", "2"])
    out = capsys.readouterr().out
    assert "volumes reaching above y = None mm" in out and out.count("\n") == 1 + 4 + 1 + 2


XTRU = """<?xml version="1.0"?>
<gdml>
 <materials><material name="G4_Al0xabc"><D value="2.699"/></material><material name="G4_AIR0x1"><D value="0.0012"/></material></materials>
 <solids>
  <box name="World" x="40000" y="40000" z="40000"/>
  <xtru name="Bar" lunit="mm"><twoDimVertex x="-10" y="-10"/><twoDimVertex x="10" y="-10"/><twoDimVertex x="10" y="10"/>
   <twoDimVertex x="-10" y="10"/><section zOrder="0" zPosition="-1000" xOffset="0" yOffset="0" scalingFactor="1"/>
   <section zOrder="1" zPosition="1000" xOffset="0" yOffset="0" scalingFactor="1"/></xtru>
  <xtru name="Taper" lunit="mm"><twoDimVertex x="-10" y="-10"/><twoDimVertex x="10" y="-10"/><twoDimVertex x="10" y="10"/>
   <section zOrder="0" zPosition="-5" xOffset="0" yOffset="0" scalingFactor="1"/>
   <section zOrder="1" zPosition="0" xOffset="0" yOffset="0" scalingFactor="1"/>
   <section zOrder="2" zPosition="5" xOffset="0" yOffset="0" scalingFactor="1"/></xtru>
 </solids>
 <structure>
  <volume name="BarLV"><materialref ref="G4_Al0xabc"/><solidref ref="Bar"/></volume>
  <volume name="TaperLV"><materialref ref="G4_Al0xabc"/><solidref ref="Taper"/></volume>
  <volume name="WorldLV"><materialref ref="G4_AIR0x1"/><solidref ref="World"/>
   <physvol><volumeref ref="BarLV"/><position name="p1" x="0" y="-900" z="0"/><rotation name="r1" x="90" unit="deg"/></physvol>
   <physvol><volumeref ref="TaperLV"/><position name="p2" x="0" y="3000" z="0"/></physvol>
  </volume>
 </structure>
 <setup name="Default" version="1.0"><world ref="WorldLV"/></setup>
</gdml>
"""


def test_census_xtru_sections_and_rotated_extent(tmp_path):
    """An xtru of three sections is skipped (world.load skips it); a bar extruded along global y (rotated) whose
    centre is 900 mm below y_min = 0 still reaches above it (1000 mm half-length along the extrusion axis)."""
    p = tmp_path / "x.gdml"
    p.write_text(XTRU)
    c = W.census(str(p), y_min=0.0)
    assert set(c) == {("load", "xtru", "G4_Al"), ("skipped", "xtru", "G4_Al")}
    assert c[("load", "xtru", "G4_Al")]["kg"] == pytest.approx(400 * 2000 * 1e-6 * 2.699)
