"""ebrem_rel (G4eBremsstrahlungRelModel with LPM) and its JAX twin, without Geant4 output (validation/g4brem has the
Geant4 comparison):

* model properties: the screening DCS tends to complete screening at high energy; the total radiative loss is E / X0
  within the 1/12 term (3 %); LPM suppresses the soft photons only, more at higher energy and in denser material;
  lpm=False removes it; the process functions of ebrem are continuous at the 1 GeV switch;
* the NumPy sampler against the model's own DCS (photon energies chi2 in ln k bins, element shares of a compound);
* the JAX twin (tests/test_ebrem_rel_jax.py).
"""
import numpy as np
import pytest
from scipy import stats as sst

from hepsimkernels import ebrem as B
from hepsimkernels import ebrem_rel as R
from hepsimkernels import materials as M
from hepsimkernels.eloss import ME, radiation_length_mm

LAR = M.Material("G4_lAr", 1.396, 188.0, {"Ar": 1.0})
FE = M.Material("G4_Fe", 7.874, 286.0, {"Fe": 1.0})
W = M.TUNGSTEN
PS = M.POLYSTYRENE
KCUT = 1.0                                  # MeV


def test_lpm_table_and_functions():
    g, p = R.lpm_table()
    assert g.size == p.size == 201 and g[0] == 0 and p[0] == 0
    assert np.all(np.diff(p) >= 0) and abs(g[-1] - 1) < 0.01 and abs(p[-1] - 1) < 0.01
    gs, ps = R.lpm_gs_phis(np.array([0.005, 0.5, 1.999, 2.0, 50.0]))
    assert np.all((gs > 0) & (gs <= 1.0 + 1e-12) & (ps > 0) & (ps <= 1.0 + 1e-12))
    assert gs[-1] == pytest.approx(1 - 0.0230655 / 50.0 ** 4)


def test_screening_tends_to_complete_screening():
    for Z in (18, 26, 74):
        d = R.element_data(Z)
        f = R.dxs_no_lpm(Z, 1e-3 * 1e7, 1e7)              # y = 1e-3 at 10 TeV: gamma, epsilon ~ 1e-4
        assert float(f) == pytest.approx((1 - 1e-3 + 0.75e-6) * d["zf1"] + (1 - 1e-3) * d["zf2"], rel=2e-3)


@pytest.mark.parametrize("mat", [LAR, FE, W], ids=lambda m: m.name)
def test_total_loss_is_energy_over_x0(mat):
    T = np.array([2e3, 2e4])
    d = R.dedx_restricted(mat, T, 1e12, lpm=False)
    ratio = d * radiation_length_mm(mat) / (T + ME)
    assert np.all(np.abs(ratio - 1) < 0.03), ratio


def test_lpm_suppresses_soft_photons_more_at_higher_energy():
    """In W at 100 GeV (E^2 / E_LPM ~ 4 GeV) the dielectric cutoff k_p ~ 16 MeV masks LPM below a few k_p, so the
    suppression is deepest near k ~ 20-30 MeV; at 1 TeV it is deeper (k_p ~ 160 MeV). Where both effects vanish the LPM
    form is exact complete screening and the no-LPM form the Tsai fit just below it (as in Geant4): ratios may exceed 1
    by ~4e-7."""
    k = np.geomspace(1.0, 5e4, 80)                              # up to y = 0.5 at 100 GeV
    s1 = R.kdsdk(W, k, 1e5) / R.kdsdk(W, k, 1e5, lpm=False)
    s2 = R.kdsdk(W, k, 1e6) / R.kdsdk(W, k, 1e6, lpm=False)
    assert np.all(s1 <= 1 + 1e-5) and np.all(s2 <= 1 + 1e-5)
    assert s1.min() < 0.5 and s2.min() < s1.min() and abs(s1[-1] - 1) < 0.05
    hard = k >= 1e3                                             # k >> k_p in both materials
    sl = R.kdsdk(LAR, k, 1e5) / R.kdsdk(LAR, k, 1e5, lpm=False)  # larger X0: weaker suppression
    assert np.all(sl[hard] >= s1[hard] - 1e-5)
    assert R.material_consts(W, lpm=False)[2] == np.inf


@pytest.mark.parametrize("positron", [False, True])
@pytest.mark.parametrize("mat", [LAR, W], ids=lambda m: m.name)
def test_process_functions_continuous_at_one_gev(mat, positron):
    T = np.array([B.T_MAX, B.T_MAX * (1 + 1e-9)])
    d = B.dedx_restricted(mat, T, KCUT, positron)
    s = B.xsec_per_mm(mat, T, KCUT, positron)
    assert d[1] == pytest.approx(d[0], rel=1e-6) and s[1] == pytest.approx(s[0], rel=1e-6)
    # far above, the factor fades as 1 / T
    far = 1e6
    assert B.dedx_restricted(mat, far, KCUT, positron)[0] == pytest.approx(
        R.dedx_restricted(mat, far, KCUT)[0], rel=2e-3)


def _ln_k_pdf(mat, T, kcut, edges):
    """Probability per ln k bin from the model's DCS (fine Gauss-Legendre per bin)."""
    x, w = np.polynomial.legendre.leggauss(32)
    p = []
    for a, b in zip(edges[:-1], edges[1:]):
        lk = 0.5 * (b - a) * x + 0.5 * (a + b)
        p.append(0.5 * (b - a) * np.sum(w * R.kdsdk(mat, np.exp(lk), np.full(lk.size, T))))
    p = np.array(p)
    return p / p.sum()


@pytest.mark.parametrize("mat,T", [(W, 1e4), (W, 1e6), (LAR, 5e3), (FE, 1e5)],
                         ids=["W-10GeV", "W-1TeV", "lAr-5GeV", "Fe-100GeV"])
def test_numpy_sampler_follows_the_dcs(mat, T):
    rng = np.random.default_rng(3)
    n = 200_000
    k = R.sample_k(rng, mat, np.full(n, T), KCUT)
    assert np.all((k >= KCUT * (1 - 1e-12)) & (k <= T))
    edges = np.linspace(np.log(KCUT), np.log(T), 41)
    obs = np.histogram(np.log(k), edges)[0]
    exp = n * _ln_k_pdf(mat, T, KCUT, edges)
    chi2 = np.sum((obs - exp) ** 2 / exp)
    assert sst.chi2.sf(chi2, edges.size - 2) > 1e-3, chi2


def test_element_shares_follow_the_partial_cross_sections():
    rng = np.random.default_rng(4)
    n, T = 200_000, 2e4
    _, z = R.sample_k(rng, PS, np.full(n, T), KCUT, return_z=True)
    part = R.partial_xsec(PS, np.array([T]), KCUT)[:, 0]
    zs = [Z for Z, _ in R.atoms(PS)]
    share_h = part[zs.index(1)] / part.sum()
    assert abs(np.mean(z == 1) - share_h) < 5 * np.sqrt(share_h * (1 - share_h) / n)


def test_ebrem_dispatch_keeps_the_seltzer_berger_draws():
    """Tracks at or below 1 GeV draw as before: with no track above 1 GeV the lpm flag changes nothing, and the
    Seltzer-Berger tracks of a mixed call draw first, exactly as in a call with only them."""
    T = np.full(1000, 500.0)
    a = B.sample_k(np.random.default_rng(1), W, T, KCUT)
    b = B.sample_k(np.random.default_rng(1), W, T, KCUT, lpm=False)
    assert np.array_equal(a, b)
    mixed = B.sample_k(np.random.default_rng(1), W, np.r_[T, np.full(10, 1e5)], KCUT)
    assert np.array_equal(mixed[:1000], a)
    k, z = B.sample_k(np.random.default_rng(2), W, np.r_[T[:10], np.full(10, 1e5)], KCUT, return_z=True)
    assert np.all(k[10:] > KCUT) and np.all(z == 74)


def test_emit_angles_and_momentum_balance():
    rng = np.random.default_rng(5)
    n, T = 50_000, 1e4
    k, z = R.sample_k(rng, W, np.full(n, T), KCUT, return_z=True)
    d = np.tile([0.0, 0.0, 1.0], (n, 1))
    for angle in ("2bs", "tsai"):
        dg, dn = R.emit(rng, np.full(n, T), d, k, z, angle)
        assert np.allclose(np.linalg.norm(dg, axis=1), 1) and np.allclose(np.linalg.norm(dn, axis=1), 1)
        theta = np.arccos(np.clip(dg[:, 2], -1, 1))
        assert 0.3 < np.median(theta) * (T + ME) / ME < 3       # angles of order 1 / gamma
    with pytest.raises(ValueError):
        R.photon_angle(rng, np.ones(2) * T, np.ones(2), np.ones(2) * 74, "dipole")
