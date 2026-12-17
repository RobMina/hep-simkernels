"""g4ionis against Geant4 11.4.0: the mean excitation energy and density-effect parameters Geant4 printed
(G4IonisParamMat getters) for materials built without an I: element entries at and off their nominal density (shifted,
or too far off and computed), a compound dominated by one element (above and at the 90 % atom fraction), solids on both
sides of C = 3.681 (I below 100 eV) and 5.215, gases on every step of X0 and both X1, the hydrogen and helium special
cases, gas temperature and pressure on entries and on computed values, and DUNE's ND-LAr GDML materials. gdml_materials
is checked against materials Geant4's GDML reader built (formula, undefined state at and below 10 mg/cm3, T and P, zero
density, names with a G4DensityEffectData entry) and, for materials with an MEE, against what Geant4 printed before and
after SetMeanExcitationEnergy (element and name entries shifted, computed cases keeping their branch, gases, liquid
hydrogen) and what its GDML reader built."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hepsimkernels import g4ionis as GI      # noqa: E402
from hepsimkernels import gdml as G          # noqa: E402

# Geant4 NIST elements' (Z, A) for the probe materials (G4NistManager::FindOrBuildElement)
NIST = {"H": (1, 1.00794), "C": (6, 12.0107), "N": (7, 14.00674), "O": (8, 15.9994), "Ne": (10, 20.1797),
        "Al": (13, 26.981538), "Si": (14, 28.0855), "Ar": (18, 39.948), "Fe": (26, 55.845), "W": (74, 183.84),
        "Pb": (82, 207.217)}


def _by_atoms(counts, elements):
    tot = sum(n * elements[s][1] for s, n in counts.items())
    return {s: n * elements[s][1] / tot for s, n in counts.items()}


# name, density, state, atom counts (or mass fractions with "mass"), Geant4's I and (C, X0, X1, a, m, delta0)
PROBES = [
    ("Fe_nom", 7.874, "solid", {"Fe": 1}, 286, (4.2911, -0.0012, 3.1531, 0.1468, 2.9632, 0.12)),
    ("Fe_7.0", 7.0, "solid", {"Fe": 1}, 286, (4.408756, 0.024348685, 3.1786487, 0.1468, 2.9632, 0.12)),
    ("Fe_2.5", 2.5, "solid", {"Fe": 1}, 286, (5.438321, 0.27289266, 3, 0.20617509, 3, 0)),
    ("Fe_20", 20.0, "solid", {"Fe": 1}, 286, (3.3589339, -0.20361729, 2.9506827, 0.1468, 2.9632, 0.12)),
    ("Al_2.0", 2.0, "solid", {"Al": 1}, 166, (4.5392342, 0.23588644, 3.0777864, 0.08024, 3.6345, 0.12)),
    ("C_1.7", 1.7, "solid", {"C": 1}, 81, (3.1550189, 0.00019053714, 2.5212905, 0.2024, 3.0036, 0.1)),
    ("Si_2.33", 2.33, "solid", {"Si": 1}, 173, (4.4351, 0.2014, 2.8715, 0.14921, 3.2546, 0.14)),
    ("W_19.3", 19.3, "solid", {"W": 1}, 727, (5.4059, 0.2167, 3.496, 0.15509, 2.8447, 0.14)),
    ("Ar_1.4", 1.4, "solid", {"Ar": 1}, 188, (5.2117536, 0.2, 3, 0.19545916, 3, 0)),
    ("Ar_liq_1.4", 1.4, "liquid", {"Ar": 1}, 188, (5.2117536, 0.2, 3, 0.19545916, 3, 0)),
    ("Ar_gas", 1.784e-3, "gas", {"Ar": 1}, 188, (11.87717, 1.7481194, 4.4701194, 0.19714335, 2.9618, 0)),
    ("Ne_gas_nom", 8.385e-4, "gas", {"Ne": 1}, 137, (11.904106, 2.0735013, 4.6421013, 0.080633814, 3.5771, 0)),
    ("H_liq", 0.0708, "liquid", {"H": 1}, 19.2, (2.8437689, 0.425, 2, 0.059441776, 5.949, 0)),
    ("H_gas", 8.3748e-5, "gas", {"H": 1}, 19.2, (9.5835, 1.8639, 3.2718, 0.14094555, 5.7273, 0)),
    ("Pb_liq", 11.35, "liquid", {"Pb": 1}, 823, (6.2018, 0.3776, 3.8073, 0.09359, 3.1608, 0.14)),
    ("SiO_19to1", 2.33, "solid", {"Si": 19, "O": 1}, 169.99864, (4.4351, 0.2014, 2.8715, 0.14921, 3.2546, 0.14)),
    ("SiO_9to1", 2.33, "solid", {"Si": 9, "O": 1}, 166.9185, (4.3632931, 0.2, 3, 0.15680845, 3, 0)),
    ("SiO_4to1", 2.33, "solid", {"Si": 4, "O": 1}, 160.51137, (4.2848104, 0.2, 3, 0.15323325, 3, 0)),
    ("FeC_99to1_7.0", 7.0, "solid", {"Fe": 99, "C": 1}, 285.16216,
     (4.408756, 0.024348685, 3.1786487, 0.1468, 2.9632, 0.12)),
    ("FeC_99to1_2.0", 2.0, "solid", {"Fe": 99, "C": 1}, 285.16216, (5.6554387, 0.34367303, 3, 0.21729256, 3, 0)),
    ("N2O_gas", 1.8e-3, "gas", {"N": 2, "O": 1}, 86.5075, (10.212015, 1.7, 4, 0.19587616, 3, 0)),
    ("CH4_gas", 6.67e-4, "gas", {"C": 1, "H": 4}, 45.541937, (9.7007867, 1.6, 4, 0.16872934, 3, 0)),
    ("H2O_noformula", 1.0, "solid", {"H": 2, "O": 1}, 68.998417, (3.3349446, 0.2, 2, 0.41390784, 3, 0)),
    ("CH2", 0.94, "solid", {"C": 1, "H": 2}, 56.518298, (2.9706622, 0.2, 2, 0.35144516, 3, 0)),
    ("Steelish_99mass", 7.8, "solid", {"Fe": 0.99, "C": 0.01, "mass": True}, 282.15753,
     (4.3005425, 0.00085040388, 3.1551504, 0.1468, 2.9632, 0.12)),
]

# DUNE ND-LAr GDML (nd_hall_with_lar_tms_sand_stt1_v2026.03.06) materials as Geant4 11.4.0 read them: the GDML's
# element A (boron-11 and zinc-64 are single isotopes), mass fractions, density, no MEE, no state (solid)
DUNE_EL = {"H": (1, 1.00791), "C": (6, 12.0107), "N": (7, 14.0671), "O": (8, 15.999), "boron": (5, 11.0),
           "Na": (11, 22.99), "Al": (13, 26.9815), "Si": (14, 28.0855), "P": (15, 30.973), "S": (16, 32.065),
           "Ar": (18, 39.948), "K": (19, 39.0983), "Ti": (22, 47.867), "Cr": (24, 51.9961), "Mn": (25, 54.938),
           "Fe": (26, 55.845), "Ni": (28, 58.6934), "zinc": (30, 63.93)}
G10 = {"C": 0.1577422281, "H": 0.01323736078, "O": 0.3875564111, "Si": 0.2177942, "boron": 0.0131804, "Al": 0.0164358,
       "Na": 0.0356506, "K": 0.0651874, "zinc": 0.0700308, "Ti": 0.0231848}
DUNE = [
    ("LAr", 1.4, {"Ar": 1.0}, 188, (5.2117612, 0.2, 3, 0.19545951, 3, 0)),
    ("G10", 1.85, G10, 119.47317, (3.9213786, 0.2, 3, 0.1366775, 3, 0)),
    ("PVT", 1.023, {"C": 0.9147106758, "H": 0.08528932417}, 64.684474, (3.2077325, 0.2, 2, 0.39209507, 3, 0)),
    ("PSA", 1.18, {"C": 0.5580644794, "H": 0.07024720909, "O": 0.3716883115}, 70.961419,
     (3.2636326, 0.2, 2, 0.40168014, 3, 0)),
    ("Silicon", 2.33, {"Si": 1.0}, 173, (4.4351, 0.2014, 2.8715, 0.14921, 3.2546, 0.14)),
    ("SSteel304", 7.9, {"C": 0.0008, "Mn": 0.02, "P": 0.00045, "S": 0.0003, "Si": 0.0075, "Cr": 0.18, "Ni": 0.08,
                        "N": 0.001, "Fe": 0.70995}, 280.33212, (4.2470428, 0.2, 3, 0.15151279, 3, 0)),
]


# name, density, state, atom counts, T [K], P [atm], Geant4's I and (C, X0, X1, a, m, delta0)
PROBES_TP = [
    ("N2O_gas_1.05e-3", 1.05e-3, "gas", {"N": 2, "O": 1}, 293.15, 1, 86.5075, (10.751011, 1.8, 4, 0.2311894, 3, 0)),
    ("N2O_gas_6.4e-4", 6.4e-4, "gas", {"N": 2, "O": 1}, 293.15, 1, 86.5075, (11.246088, 1.9, 4, 0.26954594, 3, 0)),
    ("N2O_gas_3e-4", 3.0e-4, "gas", {"N": 2, "O": 1}, 293.15, 1, 86.5075, (12.003774, 2, 4, 0.3491792, 3, 0)),
    ("N2O_gas_1.1e-4", 1.1e-4, "gas", {"N": 2, "O": 1}, 293.15, 1, 86.5075, (13.007076, 2, 5, 0.14061984, 3, 0)),
    ("N2O_gas_2.5e-5", 2.5e-5, "gas", {"N": 2, "O": 1}, 293.15, 1, 86.5075,
     (14.488681, 2.2233099, 5, 0.19851925, 3, 0)),
    ("He_gas_1e-3", 1e-3, "gas", {"He": 1}, 293.15, 1, 41.8, (9.3454983, 2.191, 3, -1.4973294, 3.297, 0)),
    ("CH2_0.3", 0.3, "solid", {"C": 1, "H": 2}, 293.15, 1, 56.518298, (4.1127596, 0.34075964, 2, 0.55680667, 3, 0)),
    ("Ar_gas_P2", 0.00166, "gas", {"Ar": 1}, 293.15, 2, 188,
     (11.256063, 1.6132478, 4.3352478, 0.19714335, 2.9618, 0)),
    ("Ar_gas_T250", 0.00166, "gas", {"Ar": 1}, 250, 1, 188,
     (11.789987, 1.7291878, 4.4511878, 0.19714335, 2.9618, 0)),
    ("N2O_P10", 0.018, "gas", {"N": 2, "O": 1}, 293.15, 10, 86.5075, (5.6068443, 1.1, 3.5, 0.039146204, 3, 0)),
    ("Ar_solid_P2", 1.4, "solid", {"Ar": 1}, 293.15, 2, 188, (5.2117536, 0.2, 3, 0.19545916, 3, 0)),
]


def _check(got, want):
    """C, X0, X1 to 2e-5 (the printed digits and A rounding), a to 1e-4 relative, m and delta0 exactly."""
    c, x0, x1, a, m, d0 = got
    wc, wx0, wx1, wa, wm, wd0 = want
    assert abs(c - wc) < 2e-5 * max(1.0, abs(wc)) and abs(x0 - wx0) < 2e-5 and abs(x1 - wx1) < 2e-5, (got, want)
    assert abs(a - wa) < 1e-4 * abs(wa) and m == pytest.approx(wm, abs=1e-9) and d0 == pytest.approx(wd0, abs=1e-12), \
        (got, want)


@pytest.mark.parametrize("name,rho,state,comp,mee,want", PROBES, ids=[p[0] for p in PROBES])
def test_geant4_probe_materials(name, rho, state, comp, mee, want):
    comp = dict(comp)
    fr = {s: w for s, w in comp.items() if s != "mass"} if comp.pop("mass", False) else _by_atoms(comp, NIST)
    i = GI.mean_excitation_eV(fr, NIST)
    assert i == pytest.approx(mee, rel=2e-7)
    _check(GI.density_effect(rho, fr, i, state, NIST), want)


@pytest.mark.parametrize("name,rho,state,comp,temp,pres,mee,want", PROBES_TP, ids=[p[0] for p in PROBES_TP])
def test_geant4_probe_materials_branches_and_gas_conditions(name, rho, state, comp, temp, pres, mee, want):
    els = dict(NIST, He=(2, 4.002602))
    fr = _by_atoms(comp, els)
    i = GI.mean_excitation_eV(fr, els)
    assert i == pytest.approx(mee, rel=2e-7)
    _check(GI.density_effect(rho, fr, i, state, els, temperature_K=temp, pressure_atm=pres), want)


def test_unknown_element_is_an_error():
    with pytest.raises(ValueError, match="Z = 99"):
        GI.mean_excitation_eV({"Es": 1.0}, {"Es": (99, 252.0)})


@pytest.mark.parametrize("name,rho,fr,mee,want", DUNE, ids=[d[0] for d in DUNE])
def test_dune_gdml_materials(name, rho, fr, mee, want):
    i = GI.mean_excitation_eV(fr, DUNE_EL)
    assert i == pytest.approx(mee, rel=2e-7)
    _check(GI.density_effect(rho, fr, i, "solid", DUNE_EL), want)


def test_element_table():
    assert sorted(GI.ELEMENT_DATA) == list(range(1, 99))
    assert GI.ELEMENT_DATA[18][:2] == (188.0, 0.00166201) and GI.ELEMENT_DATA[26][2][0] == 4.2911
    assert [z for z, v in GI.ELEMENT_DATA.items() if v[2] is None] == [85, 87, 98]   # no G4DensityEffectData entry


def test_material_matches_its_parts():
    m = GI.material("pvt", 1.023, {"C": 0.9147106758, "H": 0.08528932417}, elements=DUNE_EL)
    assert m.I_eV == pytest.approx(64.684474, rel=2e-7) and m.density_params() == m.sternheimer
    assert GI.material("g", 1.784e-3, {"Ar": 1.0}, state="gas").state == "gas"


DUNE_GDML = """<gdml><materials>
<element Z="6" formula="C" name="carbon"><atom value="12.0107"/></element>
<element Z="1" formula="H" name="hydrogen"><atom value="1.00791"/></element>
<element Z="8" formula="O" name="oxygen"><atom value="15.999"/></element>
<element Z="18" formula="Ar" name="argon"><atom value="39.948"/></element>
<material name="LAr" formula=""><D value="1.4"/><composite ref="argon" n="1"/></material>
<material name="PVT" formula=""><D value="1.023"/><composite ref="carbon" n="9"/><composite ref="hydrogen" n="10"/>
</material>
<material name="Water" formula="H_2O"><D value="1.0"/><composite ref="hydrogen" n="2"/><composite ref="oxygen" n="1"/>
</material>
<material name="ArAt10mg" formula=""><D value="0.01"/><composite ref="argon" n="1"/></material>
<material name="ArBelow10mg" formula=""><D value="0.0099"/><composite ref="argon" n="1"/></material>
<material name="ArGasP10" formula="" state="gas"><T value="293.15" unit="K"/><P value="10" unit="atmosphere"/>
  <D value="0.01661"/><composite ref="argon" n="1"/></material>
<material name="ArGasT" formula="" state="gas"><T value="87" unit="K"/><D value="0.0056"/><composite ref="argon" n="1"/>
</material>
<material name="ArZero" formula=""><D value="0"/><composite ref="argon" n="1"/></material>
<material name="G4_WATER0x1"><D value="1.0"/><composite ref="hydrogen" n="2"/><composite ref="oxygen" n="1"/></material>
</materials></gdml>"""

# what Geant4 11.4.0's GDML reader built from the same materials (G4GDMLParser, then the G4IonisParamMat getters)
GDML_G4 = {
    "Water": ("solid", 68.998417, (3.3349195, 0.2, 2, 0.41390354, 3, 0)),
    "ArAt10mg": ("gas", 188, (10.153404, 1.7, 4, 0.19105896, 3, 0)),
    "ArBelow10mg": ("gas", 188, (10.163454, 1.7, 4, 0.19188499, 3, 0)),
    "ArGasP10": ("gas", 188, (7.3433987, 1.1, 3.5, 0.16476501, 3, 0)),
    "ArGasT": ("gas", 188, (9.5184459, 1.5362147, 3.7362147, 0.22951877, 3, 0)),
    "ArZero": ("gas", 188, (63.112861, 18.074793, 5, 0.0090037534, 3, 0)),
}


def test_gdml_material_without_mee_comes_through(tmp_path):
    """A GDML material without an MEE (DUNE's GDML has none) gets what Geant4's GDML reader gives it: the formula
    attribute changes nothing, an undefined state is a gas up to 10 mg/cm3, a gas's T and P count, a zero density is
    1e-25 g/cm3. A name with a G4DensityEffectData entry (after the 0x... suffix is stripped) takes it, with its I."""
    p = tmp_path / "dune.gdml"
    p.write_text(DUNE_GDML)
    m, added = G.gdml_materials(p)
    assert added == {}
    assert m["G4_WATER"].I_eV == 75.0
    _check(m["G4_WATER"].density_params(), (3.5017, 0.24, 2.8004, 0.09115096148, 3.4773, 0))
    assert m["LAr"].I_eV == 188.0 and m["LAr"].state == "solid"
    _check(m["LAr"].density_params(), DUNE[0][4])
    assert m["PVT"].I_eV == pytest.approx(64.684474, rel=2e-6)       # hydrogen's A from the table here: 1.00794
    _check(m["PVT"].density_params(), (3.2077325, 0.2, 2, 0.39209507, 3, 0))
    for name, (state, mee, want) in GDML_G4.items():
        assert m[name].state == state and m[name].I_eV == pytest.approx(mee, rel=2e-6), name
        _check(m[name].density_params(), want)
    assert m["ArZero"].rho == 1e-25
    assert set(G.gdml_materials(p, missing_mee="skip")[0]) == set()
    with pytest.raises(ValueError, match="missing_mee"):
        G.gdml_materials(p, missing_mee="nist")


# Geant4 11.4.0, materials built in code: I and parameters before and after SetMeanExcitationEnergy(I)
# name, density, atom counts, state, I set, (I, params) before, (I, params) after
SET_MEE = [
    ("G4_WATER", 1.0, {"H": 2, "O": 1}, "solid", 78,
     (75, (3.5017, 0.24, 2.8004, 0.09115096148, 3.4773, 0)),
     (78, (3.580141426, 0.2570333393, 2.817433339, 0.09115096148, 3.4773, 0))),
    ("G4_POLYETHYLENE", 0.5, {"C": 1, "H": 2}, "solid", 60,
     (57.4, (3.0016, 0.137, 2.5177, 0.1210819524, 3.4292, 0)),
     (60, (3.090200518, 0.156239358, 2.536939358, 0.1210819524, 3.4292, 0))),
    ("G4_POLYETHYLENE_b", 0.5, {"C": 1, "H": 2}, "solid", 60,
     (56.51829753, (3.601934014, 0.2, 2, 0.4596879247, 3, 0)),
     (60, (3.721494267, 0.225962179, 2.025962179, 0.4596879247, 3, 0))),
    ("G4_AIRISH", 0.0012, {"N": 4, "O": 1}, "gas", 85.7,
     (84.72586662, (10.57593302, 1.8, 4, 0.2147470587, 3, 0)),
     (85.7, (10.59879677, 1.804964802, 4.004964802, 0.2147470587, 3, 0))),
    ("FeLow", 7.0, {"Fe": 1}, "solid", 300,
     (286, (4.408756043, 0.02434868522, 3.178648685, 0.1468, 2.9632, 0.12)),
     (300, (4.504337371, 0.04510390681, 3.199403907, 0.1468, 2.9632, 0.12))),
    ("CH2b", 0.94, {"C": 1, "H": 2}, "solid", 70,
     (56.51829753, (2.970662237, 0.2, 2, 0.3514451646, 3, 0)),
     (70, (3.39852385, 0.2929089687, 2.092908969, 0.3514451646, 3, 0))),
    ("G4_Si", 2.0, {"Si": 1}, "solid", 180,
     (173, (4.4351, 0.2014, 2.8715, 0.14921, 3.2546, 0.14)),
     (180, (4.514430513, 0.218626402, 2.888726402, 0.14921, 3.2546, 0.14))),
    ("Si_same", 2.33, {"Si": 1}, "solid", 173,
     (173, (4.4351, 0.2014, 2.8715, 0.14921, 3.2546, 0.14)),
     (173, (4.4351, 0.2014, 2.8715, 0.14921, 3.2546, 0.14))),
]


@pytest.mark.parametrize("name,rho,counts,state,mee,before,after", SET_MEE, ids=[r[0] for r in SET_MEE])
def test_set_mean_excitation_energy(name, rho, counts, state, mee, before, after):
    """A name with an entry starts from it and its I (whatever the density); an MEE shifts C, X0, X1 by 2 ln(I/I0)
    (X0, X1 over 2 ln 10) and keeps a, m, delta0, so a computed case keeps the X0, X1 of its construction I."""
    w = _by_atoms(counts, NIST)
    i0 = GI.mean_excitation_eV(w, NIST, name=name)
    assert i0 == pytest.approx(before[0], rel=2e-8)
    _check(GI.density_effect(rho, w, i0, state, NIST, name=name), before[1])
    i, params = GI.parameters(name, rho, w, mee, state, NIST)
    assert i == after[0]
    _check(params, after[1])
    m = GI.material(name, rho, w, state, NIST, mee_eV=mee)
    assert m.I_eV == after[0] and m.sternheimer == params


def test_set_mean_excitation_ignores_nonpositive_and_equal():
    p = (3.0, 0.2, 2.0, 0.35, 3.0, 0.0)
    assert GI.set_mean_excitation(p, 57.4, 0.0) == p and GI.set_mean_excitation(p, 57.4, -1.0) == p
    assert GI.set_mean_excitation(p, 57.4, 57.4) == p and GI.set_mean_excitation(p, 57.4, None) == p
    w = _by_atoms({"C": 1, "H": 2}, NIST)
    assert GI.parameters("CH2", 0.94, w, 0.0, "solid", NIST) == GI.parameters("CH2", 0.94, w, None, "solid", NIST)


MEE_GDML = """<gdml><materials>
<element Z="1" formula="H" name="hydrogen"><atom value="1.00794"/></element>
<element Z="6" formula="C" name="carbon"><atom value="12.0107"/></element>
<element Z="7" formula="N" name="nitrogen"><atom value="14.0067"/></element>
<element Z="8" formula="O" name="oxygen"><atom value="15.9994"/></element>
<element Z="14" formula="Si" name="silicon"><atom value="28.0855"/></element>
<element Z="18" formula="Ar" name="argon"><atom value="39.948"/></element>
<element Z="26" formula="Fe" name="iron"><atom value="55.845"/></element>
<element Z="82" formula="Pb" name="lead"><atom value="207.217"/></element>
<material name="SiMEE173"><MEE value="173" unit="eV"/><D value="2.33"/><composite ref="silicon" n="1"/></material>
<material name="SiMEE180"><MEE value="180" unit="eV"/><D value="2.33"/><composite ref="silicon" n="1"/></material>
<material name="FeMEE300"><MEE value="300" unit="eV"/><D value="7.0"/><composite ref="iron" n="1"/></material>
<material name="FeFarMEE"><MEE value="286" unit="eV"/><D value="2.0"/><composite ref="iron" n="1"/></material>
<material name="PbMEE823"><MEE value="823" unit="eV"/><D value="11.35"/><composite ref="lead" n="1"/></material>
<material name="G10MEE"><MEE value="110" unit="eV"/><D value="1.7"/><fraction ref="silicon" n="0.28"/>
  <fraction ref="oxygen" n="0.40"/><fraction ref="carbon" n="0.27"/><fraction ref="hydrogen" n="0.05"/></material>
<material name="CH2MEE"><MEE value="57.4" unit="eV"/><D value="0.94"/><composite ref="carbon" n="1"/>
  <composite ref="hydrogen" n="2"/></material>
<material name="CH2MEEkeV"><MEE value="0.0574" unit="keV"/><D value="0.94"/><composite ref="carbon" n="1"/>
  <composite ref="hydrogen" n="2"/></material>
<material name="N2OgasMEE" state="gas"><MEE value="90" unit="eV"/><D value="0.00105"/><composite ref="nitrogen" n="2"/>
  <composite ref="oxygen" n="1"/></material>
<material name="ArGasP2MEE" state="gas"><MEE value="200" unit="eV"/><T value="293.15" unit="K"/>
  <P value="2" unit="atmosphere"/><D value="0.00332"/><composite ref="argon" n="1"/></material>
<material name="LH2MEE" state="liquid"><MEE value="21.8" unit="eV"/><D value="0.0708"/><composite ref="hydrogen" n="1"/>
</material>
<material name="WaterMEE"><MEE value="78" unit="eV"/><D value="1.0"/><composite ref="hydrogen" n="2"/>
  <composite ref="oxygen" n="1"/></material>
<material name="G4_WATER0x55d0c0ffee"><MEE value="78" unit="eV"/><D value="1.0"/><composite ref="hydrogen" n="2"/>
  <composite ref="oxygen" n="1"/></material>
<material name="G4_AIR"><MEE value="85.7" unit="eV"/><D value="0.00120479"/><fraction ref="nitrogen" n="0.7553"/>
  <fraction ref="oxygen" n="0.2318"/><fraction ref="argon" n="0.0129"/></material>
<material name="G4_POLYETHYLENE"><MEE value="57.4" unit="eV"/><D value="0.5"/><composite ref="carbon" n="1"/>
  <composite ref="hydrogen" n="2"/></material>
<material name="G4_Fe"><D value="7.0"/><composite ref="iron" n="1"/></material>
</materials></gdml>"""

# what Geant4 11.4.0's GDML reader built from MEE_GDML: I and (C, X0, X1, a, m, delta0)
MEE_G4 = {
    "SiMEE173": (173, (4.4351, 0.2014, 2.8715, 0.14921, 3.2546, 0.14)),
    "SiMEE180": (180, (4.5144305, 0.2186264, 2.8887264, 0.14921, 3.2546, 0.14)),
    "FeMEE300": (300, (4.5043374, 0.045103907, 3.1994039, 0.1468, 2.9632, 0.12)),
    "FeFarMEE": (286, (5.6614626, 0.34563681, 3, 0.21761373, 3, 0)),
    "PbMEE823": (823, (6.2018, 0.3776, 3.8073, 0.09359, 3.1608, 0.14)),
    "G10MEE": (110, (3.7946106, 0.27788918, 2.0778892, 0.43122148, 3, 0)),
    "CH2MEE": (57.4, (3.0016193, 0.20672282, 2.0067228, 0.3514447, 3, 0)),
    "CH2MEEkeV": (57.4, (3.0016193, 0.20672282, 2.0067228, 0.3514447, 3, 0)),
    "N2OgasMEE": (90, (10.830165, 1.8171887, 4.0171887, 0.23118912, 3, 0)),
    "ArGasP2MEE": (200, (10.686667, 1.4896049, 4.2116049, 0.19714335, 2.9618, 0)),
    "LH2MEE": (21.8, (3.0977676, 0.48015526, 2.0551553, 0.059441726, 5.949, 0)),
    "WaterMEE": (78, (3.5801955, 0.25325547, 2.0532555, 0.41390792, 3, 0)),
    "G4_WATER": (78, (3.5801414, 0.25703334, 2.8174333, 0.091150961, 3.4773, 0)),
    "G4_AIR": (85.7, (10.5961, 1.7418, 4.2759, 0.10914089, 3.3994, 0)),
    "G4_POLYETHYLENE": (57.4, (3.0016, 0.137, 2.5177, 0.12108195, 3.4292, 0)),
    "G4_Fe": (286, (4.2911, -0.0012, 3.1531, 0.1468, 2.9632, 0.12)),
}


def test_gdml_material_with_mee_as_geant4(tmp_path):
    """Materials with an MEE take what Geant4's GDML reader gives them: entries by name (suffix stripped, no density
    correction) or element (density-corrected), or Sternheimer 1971 at the elements' I, then shifted to the MEE; the
    old Sternheimer 1971 at the MEE stays available as with_mee="sternheimer1971"."""
    p = tmp_path / "mee.gdml"
    p.write_text(MEE_GDML)
    m, _ = G.gdml_materials(p)
    assert set(m) == set(MEE_G4)
    for name, (mee, want) in MEE_G4.items():
        assert m[name].I_eV == pytest.approx(mee, rel=1e-12), name
        _check(m[name].density_params(), want)
    old = G.gdml_materials(p, with_mee="sternheimer1971")[0]
    assert "G4_Fe" in old and old["G4_Fe"] == m["G4_Fe"]            # no MEE: unchanged by with_mee
    assert old["G10MEE"].density_model == "sternheimer1971" and old["G10MEE"].sternheimer == ()
    assert old["G10MEE"].density_params()[2] == 3.0                 # Sternheimer 1971 at 110 eV: X1 = 3
    with pytest.raises(ValueError, match="with_mee"):
        G.gdml_materials(p, with_mee="nist")


def test_material_without_table_takes_geant4s_parameters():
    """materials.Material without sternheimer: what Geant4 gives that name, composition and density with I_eV as its
    MEE (hepsimkernels' G4_MYLAR, G4_POLYETHYLENE, G4_SILICON_DIOXIDE take their entries); density_model
    "sternheimer1971" keeps the old parametrisation."""
    from dataclasses import replace

    from hepsimkernels import materials as HM
    for mat in (HM.MYLAR, HM.POLYETHYLENE, HM.SILICA):
        i_tab, entry = GI.NAME_DATA[mat.name]
        assert i_tab == mat.I_eV                                     # NIST's I is the entry's for these three
        _check(mat.density_params(), entry[:3] + (mat.density_params()[3],) + entry[4:])
        c, x0, x1, a, m_, _ = mat.density_params()
        assert a == pytest.approx(GI.TWOLN10 * (c / GI.TWOLN10 - x0) / (x1 - x0) ** m_)
    old = replace(HM.POLYETHYLENE, density_model="sternheimer1971")
    assert old.density_params() != HM.POLYETHYLENE.density_params() and old.density_params()[4] == 3.0
    with pytest.raises(ValueError, match="density_model"):
        replace(HM.POLYETHYLENE, density_model="nist").density_params()
    # a computed case with I_eV the elements' own: the same as g4ionis builds it
    w = _by_atoms({"C": 1, "H": 2}, HM.ELEMENTS)
    ch2 = HM.Material("CH2plain", 0.94, GI.mean_excitation_eV(w), w)
    assert ch2.density_params() == GI.density_effect(0.94, w, ch2.I_eV)


# Geant4 11.4.0, materials built in code by mass fraction (NIST elements), then SetMeanExcitationEnergy(MEE): Mu2e's
# dominant-element alloys (their MEE is the elements' own I: no shift), NIST's G4_CONCRETE by name, a gas
ZA = dict(NIST, Mn=(25, 54.938045), Zn=(30, 65.38), Mg=(12, 24.305), Cu=(29, 63.546), Na=(11, 22.98977),
          K=(19, 39.0983), Ca=(20, 40.078))
SET_MEE_MASS = [
    ("MildSteel", 7.86, {"Mn": 0.01, "Si": 0.0025, "C": 0.0025, "Fe": 0.985}, "solid", 284.511116716604,
     (4.292879586, -0.0008135677926, 3.153486432, 0.1468, 2.9632, 0.12)),
    ("Al7075", 2.81, {"Al": 0.903, "Zn": 0.056, "Mg": 0.025, "Cu": 0.016}, "solid", 173.678276646971,
     (4.199196851, 0.1620482823, 3.003948282, 0.08024, 3.6345, 0.12)),
    ("Al6061", 2.70, {"Al": 0.98, "Mg": 0.01, "Si": 0.006, "Fe": 0.004}, "solid", 166.28607227249,
     (4.239129561, 0.1707195602, 3.01261956, 0.08024, 3.6345, 0.12)),
    ("G4_CONCRETE", 2.3, {"H": 0.01, "C": 0.001, "O": 0.529107, "Na": 0.016, "Mg": 0.002, "Al": 0.033872,
                          "Si": 0.337021, "K": 0.013, "Ca": 0.044, "Fe": 0.014}, "solid", 135.2,
     (3.9464, 0.1301, 3.0466, 0.07515613109, 3.5467, 0)),
    ("ArCO2gas", 0.001696, {"Ar": 0.784, "O": 0.157, "C": 0.059}, "gas", 158.62,
     (11.56448812, 2.000020203, 4.000020203, 0.2942568384, 3, 0)),
]


@pytest.mark.parametrize("name,rho,w,state,mee,want", SET_MEE_MASS, ids=[r[0] for r in SET_MEE_MASS])
def test_set_mean_excitation_energy_by_mass(name, rho, w, state, mee, want):
    """Dominant-element alloys with an MEE keep the dominant element's density-corrected entry (Al7075's C is pure
    aluminium's, not 1 + 2 ln(I / E_p)); a NIST name takes its entry; a gas keeps its X0 step and shifts. The same
    through materials.Material's default."""
    from hepsimkernels import materials as HM
    i, params = GI.parameters(name, rho, w, mee, state, ZA)
    assert i == mee
    _check(params, want)
    saved = dict(HM.ELEMENTS)
    try:
        HM.ELEMENTS.update(ZA)
        _check(HM.Material(name, rho, mee, w, state="gas" if state == "gas" else "solid").density_params(), want)
    finally:
        HM.ELEMENTS.clear()
        HM.ELEMENTS.update(saved)


CSG_GDML = """<gdml><materials>
<element Z="1" name="H0x1"><atom unit="g/mole" value="1.00794"/></element>
<element Z="8" name="O0x2"><atom unit="g/mole" value="15.9994"/></element>
<element Z="18" name="Ar0x3"><atom unit="g/mole" value="39.948"/></element>
<element Z="26" name="Fe0x4"><atom unit="g/mole" value="55.845"/></element>
<element Z="14" name="Si0x5"><atom unit="g/mole" value="28.0855"/></element>
<material name="G4_WATER0x10" state="liquid"><MEE unit="eV" value="78"/><D unit="g/cm3" value="1"/>
  <fraction n="0.111894" ref="H0x1"/><fraction n="0.888106" ref="O0x2"/></material>
<material name="FeMEE3000x11" state="solid"><MEE unit="eV" value="300"/><D unit="g/cm3" value="7"/>
  <fraction n="1" ref="Fe0x4"/></material>
<material name="SiMEE1800x12"><MEE unit="eV" value="180"/><D unit="g/cm3" value="2.33"/>
  <fraction n="1" ref="Si0x5"/></material>
<material name="ArGasP2MEE0x13" state="gas"><T unit="K" value="293.15"/><P unit="atmosphere" value="2"/>
  <MEE unit="eV" value="200"/><D unit="g/cm3" value="0.00332"/><fraction n="1" ref="Ar0x3"/></material>
<material name="ArThin0x14"><MEE unit="eV" value="188"/><D unit="g/cm3" value="0.0099"/>
  <fraction n="1" ref="Ar0x3"/></material>
</materials></gdml>"""


def test_csg_gdml_material_as_geant4():
    """csg's GDML materials: name entries (suffix stripped), element entries shifted to the MEE, a gas's T and P, and a
    material without a state taken as a gas below 10 mg/cm3."""
    import xml.etree.ElementTree as ET

    from hepsimkernels import csg
    nodes = {e.get("name"): e for e in ET.fromstring(CSG_GDML).find("materials")}
    m = {k: csg.gdml_material(k, nodes) for k in nodes if nodes[k].tag == "material"}
    by = {v.name: v for v in m.values()}
    _check(by["G4_WATER"].density_params(), MEE_G4["G4_WATER"][1])
    _check(by["FeMEE300"].density_params(), MEE_G4["FeMEE300"][1])
    _check(by["SiMEE180"].density_params(), MEE_G4["SiMEE180"][1])
    _check(by["ArGasP2MEE"].density_params(), MEE_G4["ArGasP2MEE"][1])
    assert by["ArGasP2MEE"].state == "gas" and by["ArThin"].state == "gas" and by["FeMEE300"].state == "solid"
    _check(by["ArThin"].density_params(), GDML_G4["ArBelow10mg"][2])     # I 188 = the elements' own: no shift


def test_material_beyond_z98_keeps_sternheimer_1971():
    from dataclasses import replace

    from hepsimkernels import materials as HM
    saved = dict(HM.ELEMENTS)
    try:
        HM.ELEMENTS["Cf"] = (98, 251.0)
        HM.ELEMENTS["Es"] = (99, 252.0)
        es = HM.Material("Es", 8.8, 980.0, {"Es": 1.0})
        assert es.density_params() == replace(es, density_model="sternheimer1971").density_params()
        cf = HM.Material("Cf", 15.1, 966.0, {"Cf": 1.0})
        assert cf.density_params() == GI.parameters("Cf", 15.1, {"Cf": 1.0}, 966.0, "solid", HM.ELEMENTS)[1]
        with pytest.raises(ValueError):
            GI.parameters("Es", 8.8, {"Es": 1.0}, 980.0, "solid", HM.ELEMENTS)
        for m in (es, cf):
            with pytest.raises(ValueError, match="density_model"):
                replace(m, density_model="g4").density_params()
    finally:
        HM.ELEMENTS.clear()
        HM.ELEMENTS.update(saved)
