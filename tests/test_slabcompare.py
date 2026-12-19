"""slabcompare: the couple-table reader, the fast arm of a case and the reader-agnostic report (no data files)."""
import json

import numpy as np
import pytest

from hepsimkernels import slabcompare as S

LOG = """
 ========= Table of registered couples ============================
Index : 0     used in the geometry : Yes
 Material : G4_Galactic
 Range cuts        :  gamma  700 um     e-  700 um     e+  700 um  proton 700 um
 Energy thresholds :  gamma  990 eV     e-  990 eV     e+  990 eV  proton 70 keV
Index : 1     used in the geometry : Yes
 Material : G4_Al
 Range cuts        :  gamma  700 um     e-  700 um     e+  700 um  proton 700 um
 Energy thresholds :  gamma  6.88731 keV    e-  596.68 keV    e+  568.011 keV proton 70 keV
"""
CASE = {"case": "al_1_e-_20", "material": "G4_Al", "thickness_mm": 1.0, "T_MeV": 20.0, "pdg": 11, "seed": 3}


def test_positron_cut_from_log_reads_the_material_couple():
    assert S.positron_cut_from_log(LOG, "G4_Al") == pytest.approx(0.568011)
    with pytest.raises(ValueError):
        S.positron_cut_from_log(LOG, "G4_W")


def test_cuts_from_log_reads_the_material_couple():
    k, t = S.cuts_from_log(LOG, "G4_Al")
    assert k == pytest.approx(6.88731e-3) and t == pytest.approx(0.59668)
    with pytest.raises(ValueError):
        S.cuts_from_log(LOG, "G4_W")


def test_theta_small_angles():
    d = np.array([[0.0, 0.0, 1.0], [1e-9, 0.0, 1.0], [0.0, 0.0, -1.0]])
    np.testing.assert_allclose(S.theta(d), [0.0, 1e-9, np.pi], rtol=1e-12, atol=0)


def _fast(n=4000, seed=None, msc=True):
    k, t = S.cuts_from_log(LOG, "G4_Al")
    return S.run_fast(CASE, n, t, k, msc, True, seed), t, k


def test_run_fast_sample_layout_and_seed():
    f, _, _ = _fast()
    assert f["n"] == 4000 and set(f) >= {"T", "trans", "refl", "stop", "annih", "theta", "r", "sec"}
    assert 0.99 < f["trans"].mean() <= 1.0
    assert set(f["sec"]) == {"photons", "deltas", "annihilation"}
    g, _, _ = _fast()
    np.testing.assert_array_equal(f["T"], g["T"])             # the case seed by default
    h, _, _ = _fast(seed=4)
    assert not np.array_equal(f["T"], h["T"])


def test_compare_case_against_an_independent_fast_sample():
    g, t, k = _fast(seed=11)
    rep = S.compare_case(CASE, g, t, k, events=4000, seed=12)
    json.dumps(rep)                                             # JSON-serialisable report
    assert rep["events"] == [4000, 4000] and rep["fast_msc"] and rep["fast_options"] == {}
    chi2, nb = rep["loss_chi2_ndf"]
    assert nb > 10 and chi2 / nb < 2.5                          # same model: no difference
    assert len(rep["theta_ratio_fast_g4"]) <= 50 and len(rep["theta_chi2_core_tail"]) == 2
    assert S.table([rep]).count("\n") == 2


def test_loss_pair_same_case_twice():
    g, t, k = _fast(seed=21)
    out = S.loss_pair((CASE, g, t, k), (dict(CASE, case="b"), g, t, k), events=3000, seed=22)
    assert out["cases"] == [CASE["case"], "b"]
    assert out["g4_a_vs_b"]["chi2"][0] == 0.0                   # identical reference samples
    assert len(out["edges"]) == 42 and set(out["summaries"]) == {"g4_a", "g4_b", "fast_a", "fast_b"}


def test_nothing_transmitted_and_cut_above_the_delta_limit():
    """A slab that stops every primary (1 MeV in 20 mm Al) gives a report with nan comparisons, not an error; the
    delta cut (0.6 MeV) lies above the delta energy limit T0/2, so there is no delta energy comparison."""
    case = dict(CASE, case="al_20_e-_1", thickness_mm=20.0, T_MeV=1.0)
    k, t = S.cuts_from_log(LOG, "G4_Al")
    g = S.run_fast(case, 400, t, k, True, True, 31)
    assert not g["trans"].any()
    rep = S.compare_case(case, g, t, k, events=400, seed=32)
    json.dumps(rep)
    assert rep["theta_chi2_ndf"][1] == 0 and np.isnan(rep["theta_chi2_ndf"][0]) and rep["r_chi2_ndf"][1] == 0
    assert rep["theta_g4"] == {"n": 0} and rep["theta_ratio_fast_g4"] == []
    assert rep["deltas"]["energy_chi2_ndf"][1] == 0
    assert S.table([rep]).count("\n") == 2


def test_positron_case_and_pdg_check():
    case = dict(CASE, case="al_1_e+_20", pdg=-11)
    k, t = S.cuts_from_log(LOG, "G4_Al")
    g = S.run_fast(case, 2000, t, k, True, True, 41)
    rep = S.compare_case(case, g, t, k, events=2000, seed=42)
    assert rep["positron"] and rep["frac_trans"][0] > 0.9 and set(rep["annihilation"]) >= {"per_event", "theta_chi2_ndf"}
    with pytest.raises(ValueError, match="pdg"):
        S.run_fast(dict(CASE, pdg=13), 10, t, k, True, True)
