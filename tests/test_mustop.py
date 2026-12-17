"""Unit tests: muons at rest as in Geant4 11.3.2 (mustop): rates and lifetimes against Geant4's formulas written out
here and the measured values they reproduce, the K-level table, G4ElementSelector's fractions, the mu+ Michel
spectrum of G4MuonDecayChannel, and the mu- bound decay and capture."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hepsimkernels import materials as M      # noqa: E402
from hepsimkernels import mustop as S         # noqa: E402
from hepsimkernels.eloss import ALPHA, ME, MMU  # noqa: E402


def _chi2_p(sample, pdf, edges):
    h, _ = np.histogram(sample, edges)
    w = np.diff(edges)
    mid = 0.5 * (edges[1:] + edges[:-1])
    e = pdf(mid) * w
    e = e / e.sum() * h.sum()
    keep = e > 5
    chi2 = ((h[keep] - e[keep]) ** 2 / e[keep]).sum()
    return stats.chi2.sf(chi2, keep.sum() - 1)


def test_free_and_bound_rates():
    assert 1 / S.FREE_DECAY_RATE == pytest.approx(2196.9811, rel=1e-7)
    assert 1 / float(S.bound_decay_rate(0, 0)) == pytest.approx(2196.9811, rel=1e-7)
    # Al-27: table capture 0.6985/us; Huff below Z = 14
    x = 13 * ALPHA
    ld = S.FREE_DECAY_RATE * (1 - x * x * (0.5 + 0.06 * MMU / (27 * S.AMU)))
    assert float(S.bound_decay_rate(13, 27)) == pytest.approx(ld, rel=1e-12)
    tau_al = 1 / (float(S.capture_rate(13, 27)) + ld)
    assert tau_al == pytest.approx(1 / (0.6985e-3 + ld), rel=1e-12)
    assert tau_al == pytest.approx(864.0, rel=0.01)                    # measured mu- lifetime in Al
    tau_c = 1 / float(S.capture_rate(6, 12) + S.bound_decay_rate(6, 12))
    assert tau_c == pytest.approx(2026.3, rel=0.005)                   # measured in C-12
    # Z >= 14: the empirical fit
    x = 26 * ALPHA
    ld_fe = S.FREE_DECAY_RATE * (1 - x * x * (0.868699 - x * 0.708985))
    assert float(S.bound_decay_rate(26, 56)) == pytest.approx(ld_fe)


def test_goulard_primakoff_fallback():
    gp = float(S.capture_rate(13, 26))                                 # not in the table
    assert gp == pytest.approx(float(S._goulard_primakoff(13, 26.0)))
    assert 0.3e-3 < gp < 1.5e-3                                        # same scale as Al-27's 0.6985/us
    assert float(S.capture_rate(82, 208)) == pytest.approx(float(S._goulard_primakoff(82, 208.0)))
    np.testing.assert_allclose(S.capture_rate([13, 6], [27, 12]), [0.6985e-3, 0.03807e-3])


def test_k_levels():
    assert float(S.k_level_energy(11)) == pytest.approx(0.326)
    assert float(S.k_level_energy(92)) == pytest.approx(11.984)
    assert float(S.k_level_energy(100)) == pytest.approx(11.984)
    y1, y2 = 0.326 / 121, 0.524 / 196
    assert float(S.k_level_energy(13)) == pytest.approx((y1 + (y2 - y1) * 2 / 3) * 169)


def test_element_selector_fractions():
    rng = np.random.default_rng(1)
    n = 400_000
    Z, A = S.select_nucleus(rng, M.POLYSTYRENE, n)
    nh = M.POLYSTYRENE.fractions["H"] / M.ELEMENTS["H"][1]
    nc = M.POLYSTYRENE.fractions["C"] / M.ELEMENTS["C"][1]
    p_h = nh / (nh + 6 * nc)
    f = (Z == 1).mean()
    assert abs(f - p_h) < 4 * np.sqrt(p_h * (1 - p_h) / n)
    c13 = ((Z == 6) & (A == 13)).sum() / (Z == 6).sum()
    assert abs(c13 - 0.0107) < 4 * np.sqrt(0.0107 / (Z == 6).sum())
    # oxygen's 0.56 factor in Mylar
    zs, As, cum = S.nucleus_weights(M.MYLAR)
    p = np.diff(np.concatenate([[0], cum]))
    w = {s: M.MYLAR.fractions[s] / M.ELEMENTS[s][1] for s in ("H", "C", "O")}
    tot = w["H"] + 6 * w["C"] + 0.56 * 8 * w["O"]
    assert p[zs == 8].sum() == pytest.approx(0.56 * 8 * w["O"] / tot)


def test_mu_plus_michel_spectrum_and_time():
    rng = np.random.default_rng(2)
    n = 300_000
    t, T, d = S.mu_plus_decay(rng, n)
    ee = T / S.EMAX
    assert ee.min() >= 0 and ee.max() <= 1
    assert _chi2_p(ee, lambda e: e * e * (3 - 2 * e), np.linspace(0, 1, 41)) > 1e-3
    assert abs(t.mean() - S.MU_PLUS_LIFETIME_NS) < 4 * S.MU_PLUS_LIFETIME_NS / np.sqrt(n)
    np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1, rtol=1e-12)
    assert np.all(np.abs(d.mean(0)) < 4 / np.sqrt(3 * n))


def test_bound_electron_without_binding_is_the_michel_spectrum():
    rng = np.random.default_rng(3)
    n = 200_000
    T, d = S.bound_electron(rng, np.zeros(n))
    x = (T + ME) / (MMU / 2)
    assert x.min() >= S.XMIN_BOUND - 1e-12 and x.max() <= S.XMAX + 1e-12
    assert _chi2_p(x, lambda v: (3 - 2 * v) * v * v, np.linspace(S.XMIN_BOUND, 1, 41)) > 1e-3


def test_bound_electron_in_aluminium():
    rng = np.random.default_rng(4)
    n = 200_000
    K = float(S.k_level_energy(13))
    T, d = S.bound_electron(rng, np.full(n, K))
    assert T.min() >= 0
    # an isotropic boost scales the mean energy by gamma = 1 + K / m: gamma x the Michel mean (0.7 of m/2 on [0, 1];
    # the cut at XMIN_BOUND and XMAX > 1 move it by < 1e-4) less m_e and 2K
    gamma = 1 + K / MMU
    assert abs(T.mean() - (gamma * 0.7 * MMU / 2 - ME - 2 * K)) < 4 * T.std() / np.sqrt(n)
    pmu = np.sqrt(K * (K + 2 * MMU))
    gb = pmu / MMU
    assert T.max() <= (S.XMAX * MMU / 2) * (np.sqrt(1 + gb * gb) + gb) - ME - 2 * K + 1e-9
    np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1, rtol=1e-12)


def test_mu_minus_at_rest_aluminium():
    rng = np.random.default_rng(5)
    n = 200_000
    r = S.mu_minus_at_rest(rng, M.ALUMINIUM, n)
    assert np.all(r.Z == 13) and np.all(r.A == 27)
    lc, ld = 0.6985e-3, float(S.bound_decay_rate(13, 27))
    f = ld / (lc + ld)
    assert abs(r.decayed.mean() - f) < 4 * np.sqrt(f * (1 - f) / n)
    assert abs(r.time.mean() * (lc + ld) - 1) < 4 / np.sqrt(n)
    assert np.all(r.T[~r.decayed] == 0) and np.all(r.T[r.decayed] >= 0)


def test_at_rest_mixed_charges():
    rng = np.random.default_rng(6)
    q = np.where(rng.random(50_000) < 0.56, 1, -1)
    r = S.at_rest(rng, q, M.POLYSTYRENE)
    assert np.all(r.pdg[q > 0] == -11) and np.all(r.electron[q > 0])
    assert set(np.unique(r.pdg[q < 0])) <= {0, 11}
    assert np.all(np.isin(r.Z[q < 0], (1, 6)))
    # in scintillator nearly every mu- decays (C capture 0.038/us, H 0.0007/us)
    assert r.electron[q < 0].mean() > 0.9


def test_geant4_reference_numbers():
    """Values Geant4 11.3.2 itself gives (G4MuonMinusBoundDecay, G4EmCaptureCascade), written out."""
    tau_al = 1 / float(S.capture_rate(13, 27) + S.bound_decay_rate(13, 27))
    assert tau_al == pytest.approx(868.3, rel=2e-4)
    assert float(S.k_level_energy(13)) == pytest.approx(0.4530, rel=1e-3)
    assert float(S.k_level_energy(82)) == pytest.approx(10.398, rel=1e-3)


def test_isotopes_match_geant4():
    """Every element of materials.ELEMENTS has G4NistElementBuilder's abundances (spot values, percent)."""
    for z, _ in M.ELEMENTS.values():
        assert int(round(z)) in S.ISOTOPES
    iso = {z: dict(v) for z, v in S.ISOTOPES.items()}
    assert iso[7] == {14: 99.632, 15: 0.368}
    assert iso[29] == {63: 69.17, 65: 30.83}
    assert iso[42][92] == 14.84 and iso[42][98] == 24.13
    assert iso[71] == {175: 97.41, 176: 2.59}
    assert iso[13] == {27: 100}


def test_cesium_iodide_halogen_factor():
    zs, As, cum = S.nucleus_weights(M.CESIUM_IODIDE)
    p = np.diff(np.concatenate([[0], cum]))
    w = {s: M.CESIUM_IODIDE.fractions[s] / M.ELEMENTS[s][1] for s in ("Cs", "I")}
    tot = 55 * w["Cs"] + 0.66 * 53 * w["I"]
    assert p[zs == 53].sum() == pytest.approx(0.66 * 53 * w["I"] / tot)
    assert set(As[zs == 53]) == {127} and set(As[zs == 55]) == {133}


def test_element_tables():
    mat = SimpleNamespace(name="own", fractions={"X": 1.0}, elements={"X": (13, 26.98)})
    zs, As, cum = S.nucleus_weights(mat)
    assert list(zs) == [13] and list(As) == [27] and cum[-1] == 1.0
    with pytest.raises(KeyError, match="no isotopes"):
        S.nucleus_weights(SimpleNamespace(name="u", fractions={"X": 1.0}, elements={"X": (95, 243.0)}))


def test_argument_shapes():
    rng = np.random.default_rng(7)
    r = S.mu_minus_at_rest(rng, None, Z=13, A=27)
    assert r.Z.shape == (1,) and r.time.shape == (1,)
    r = S.mu_minus_at_rest(rng, None, n=5, Z=13, A=27)
    assert r.Z.shape == (5,)
    rates = S.capture_rate(np.array([[13, 6], [13, 82]]), np.array([[27, 12], [27, 208]]))
    assert rates.shape == (2, 2) and rates[0, 0] == rates[1, 0] == pytest.approx(0.6985e-3)
    with pytest.raises(ValueError):
        S.at_rest(rng, np.array([1, 0, -1]), M.ALUMINIUM)
