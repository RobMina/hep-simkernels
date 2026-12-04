"""Unit tests of the option-4 photon conversion (G4BetheHeitler5DModel) in gammasec: kinematics, the energy sharing
against the Bethe-Heitler DCS, the lepton angles and the recoil against the model's own 5D pdf, and the angle
difference to option 0 (G4ModifiedTsai), which is the fidelity cost of running option 0 in the tracker."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hepsimkernels import gammasec as G                                    # noqa: E402
from hepsimkernels import materials as M                                   # noqa: E402
from hepsimkernels.eloss import ME                                         # noqa: E402

ELEMENTS = {13: 26.981538, 29: 63.546, 82: 207.2}


def _theta(d):
    return np.arctan2(np.hypot(d[:, 0], d[:, 1]), d[:, 2])


def _chi2_p(counts, expect, expect_var=None):
    """chi2 p-value of counts against expected counts (normalised to the counts in the bins kept), with an optional
    variance of the expectation (a weighted Monte Carlo integral)."""
    keep = expect * counts.sum() / expect.sum() > 20
    c = counts[keep]
    scale = c.sum() / expect[keep].sum()
    e = expect[keep] * scale
    v = e + (0.0 if expect_var is None else expect_var[keep] * scale * scale)
    return stats.chi2.sf(((c - e) ** 2 / v).sum(), keep.sum() - 1)


def test_model_choice_and_option0_unchanged():
    eg = np.full(1000, 300.0)
    a = G.sample_conv(np.random.default_rng(7), M.COPPER, eg)
    b = G.sample_conv(np.random.default_rng(7), M.COPPER, eg, model="option0")
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    d = G.sample_conv(np.random.default_rng(7), M.COPPER, eg, model="option4")
    assert {"ke_recoil", "dir_recoil", "triplet"} <= set(d)
    with pytest.raises(ValueError):
        G.sample_conv(np.random.default_rng(7), M.COPPER, eg, model="option3")


@pytest.mark.parametrize("ctype", [1, 2])
@pytest.mark.parametrize("eg", [5.0, 100.0, 2e3])
def test_final_state_conserves_four_momentum(eg, ctype):
    rng = np.random.default_rng(1)
    n = 20_000
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    Z = 29
    mass = G.target_mass(Z, ELEMENTS[Z])
    d = G.sample_bh5d(rng, np.full(n, eg), Z, mass, u, conversion_type=ctype)
    rm = ME if ctype == 2 else mass
    # Geant4's two boosts (pair -> CMS -> lab) keep the energy to about 1e-8 at 2 GeV
    np.testing.assert_allclose(d["ke_minus"] + d["ke_plus"] + d["ke_recoil"] + 2 * ME, eg, rtol=1e-7)
    p = sum(np.sqrt(d["ke_" + k] * (d["ke_" + k] + 2 * m))[:, None] * d["dir_" + k]
            for k, m in (("minus", ME), ("plus", ME), ("recoil", rm)))
    np.testing.assert_allclose(p, eg * u, atol=2e-5 * eg)
    for k in ("dir_minus", "dir_plus", "dir_recoil"):
        np.testing.assert_allclose(np.linalg.norm(d[k], axis=1), 1.0, rtol=1e-12)
    for k in ("minus", "plus"):
        np.testing.assert_allclose(d["omc_" + k], 1.0 - np.sum(d["dir_" + k] * u, 1), atol=1e-12)


def test_triplet_share_is_one_over_z_plus_one():
    rng = np.random.default_rng(2)
    n = 100_000
    d = G.sample_conv(rng, M.ALUMINIUM, np.full(n, 100.0), model="option4")
    assert abs(d["triplet"].mean() - 1 / 14) < 5 * np.sqrt(1 / 14 * 13 / 14 / n)
    assert not G.bh5d_choose_triplet(rng, np.full(1000, 2.0), 13).any()          # below 4 m_e: nuclear only
    # the recoil of a triplet is the atomic electron and takes a visible share; the nucleus takes almost none
    assert np.median(d["ke_recoil"][d["triplet"]]) > 1e-2
    assert np.median(d["ke_recoil"][~d["triplet"]]) < 1e-4


def _bethe_heitler_x(x, k, Z):
    """High-energy Bethe-Heitler energy-sharing DCS in the Born approximation (Bethe and Heitler 1934; Tsai, RMP 46
    (1974) 815, Eqs. 3.5-3.6 for pairs) with the model's atomic form factor F(q) = 1/(1 + (217 MeV^-1 q Z^-1/3)^2):
    (x^2 + (1-x)^2) phi1(delta) + 2/3 x (1-x) phi2(delta), momenta in m_e, delta = k / (2 E+ E-)."""
    kk = k / ME
    d = 1.0 / (2.0 * kk * x * (1.0 - x))
    a = 217.0 * ME * Z ** (-1.0 / 3.0)

    def g(q):
        return (1.0 - 1.0 / (1.0 + (a * q) ** 2)) ** 2

    phi1 = 4 * integrate.quad(lambda q: (q - d) ** 2 / q ** 3 * g(q), d, 1.0, limit=200, points=[1 / a])[0] + 4
    phi2 = 4 * integrate.quad(lambda q: (q ** 3 - 6 * d * d * q * np.log(q / d) + 3 * d * d * q - 4 * d ** 3)
                              / q ** 4 * g(q), d, 1.0, limit=200, points=[1 / a])[0] + 10.0 / 3.0
    return (x * x + (1 - x) ** 2) * phi1 + 2.0 / 3.0 * x * (1 - x) * phi2


@pytest.mark.parametrize("eg,Z", [(1e3, 13), (1e3, 82), (5e3, 29)])
def test_energy_sharing_follows_the_bethe_heitler_dcs(eg, Z):
    """The 5D model is the Born-approximation DCS with screening (no Coulomb correction): at high energy its energy
    sharing must follow the screened Bethe-Heitler formula, away from the ends (E+- of order m_e). Without Geant4
    11.3's cut of the proposal (BH5D_EXPLOWLIM), which removes the low-recoil part of this DCS."""
    rng = np.random.default_rng(3)
    n = 100_000
    d = G.sample_bh5d(rng, np.full(n, eg), Z, G.target_mass(Z, ELEMENTS[Z]), conversion_type=1, explowlim_cut=False)
    x = (d["ke_plus"] + ME) / eg
    edges = np.linspace(0.05, 0.95, 37)
    expect = np.array([integrate.quad(lambda t: _bethe_heitler_x(t, eg, Z), a, b)[0]
                       for a, b in zip(edges[:-1], edges[1:])])
    assert _chi2_p(np.histogram(x, edges)[0], expect) > 1e-4


def _pdf_marginals(rng, eg, Z, triplet, fns, edges, cut=True, n_prop=4_000_000, chunk=500_000):
    """Histograms (and their variances) of fns(trial) weighted by the model's pdf, clipped at ymax as the rejection
    clips it, over uniform proposals: the distributions SampleSecondaries must produce."""
    mass = G.target_mass(Z, ELEMENTS[Z])
    h = [np.zeros(e.size - 1) for e in edges]
    h2 = [np.zeros(e.size - 1) for e in edges]
    for _ in range(n_prop // chunk):
        t = G.bh5d_trial(rng.random((6, chunk)), np.full(chunk, eg), Z, np.full(chunk, mass), np.full(chunk, triplet), cut)
        w = np.minimum(t["pdf"], t["ymax"])
        for i, (f, e) in enumerate(zip(fns, edges)):
            v = f(t)
            h[i] += np.histogram(v, e, weights=w)[0]
            h2[i] += np.histogram(v, e, weights=w * w)[0]
    return h, h2


def _scaled_angle(lv):
    x, y, z, t = lv
    return np.log(np.arctan2(np.hypot(x, y), z) * t / ME)


def _log_q(t):
    x, y, z, _ = t["rec"]
    return np.log(np.sqrt(x * x + y * y + z * z))


@pytest.mark.parametrize("eg,triplet,cut", [(50.0, False, True), (200.0, False, True), (1e3, False, True),
                                           (50.0, True, True), (1e3, True, True), (1e3, False, False)])
def test_angles_recoil_and_sharing_follow_the_5d_pdf(eg, triplet, cut):
    """The sampled lepton angles (theta E / m_e), recoil momentum and energy fraction against the marginals of
    Geant4's 5D pdf (bh5d_trial: its kinematics, DCS and form factor, term for term)."""
    Z = 13
    rng = np.random.default_rng(4)
    n = 60_000
    d = G.sample_bh5d(rng, np.full(n, eg), Z, G.target_mass(Z, ELEMENTS[Z]), conversion_type=2 if triplet else 1,
                      explowlim_cut=cut)
    em, ep = d["ke_minus"] + ME, d["ke_plus"] + ME
    rm = ME if triplet else G.target_mass(Z, ELEMENTS[Z])
    q = np.sqrt(d["ke_recoil"] * (d["ke_recoil"] + 2 * rm))
    samples = [np.log(_theta(d["dir_minus"]) * em / ME), np.log(_theta(d["dir_plus"]) * ep / ME), np.log(q),
               ep / eg]
    fns = [lambda t: _scaled_angle(t["lm"]), lambda t: _scaled_angle(t["lp"]), _log_q, lambda t: t["lp"][3] / eg]
    edges = [np.linspace(-5, 3, 41), np.linspace(-5, 3, 41),
             np.linspace(*np.quantile(np.log(q), [0.002, 0.998]), 41), np.linspace(0, 1, 41)]
    h, h2 = _pdf_marginals(rng, eg, Z, triplet, fns, edges, cut)
    for s, e, hh, vv in zip(samples, edges, h, h2):
        assert _chi2_p(np.histogram(s, e)[0].astype(float), hh, vv) > 1e-4


@pytest.mark.parametrize("triplet", [False, True])
@pytest.mark.parametrize("eg", [5.0, 50.0, 1e3, 1e5])
def test_rejection_bound_and_acceptance(eg, triplet):
    """The model's bound 1.5 x MaxDiffCrossSection covers its pdf (Geant4 clips nothing here: the largest pdf/bound
    is about 0.7) and the acceptance (measured: 1-2 % to 1 GeV, 0.5 % nuclear at 1 GeV, 1e-4 nuclear at 100 GeV) is
    one the reference's BH5D_MAX_PROPOSALS allows for."""
    rng = np.random.default_rng(5)
    n = 400_000
    for Z in (13, 82):
        t = G.bh5d_trial(rng.random((6, n)), np.full(n, eg), Z, np.full(n, G.target_mass(Z, ELEMENTS[Z])),
                         np.full(n, triplet))
        r = t["pdf"] / t["ymax"]
        assert np.isfinite(r).all() and (r >= 0).all()
        assert r.max() < 1.0
        assert np.minimum(r, 1).mean() > (3e-5 if eg > 1e4 else 3e-3)


def test_geant4_113_cut_drops_low_recoil_momenta():
    """BH5D_EXPLOWLIM: Geant4 11.3's guard removes the part of the 5D pdf with z1 < -20, a share that grows with
    energy (measured, G4_Al nuclear: below 1e-3 at 50 MeV, about 35 % at 1 GeV), and with it the small recoil
    momenta."""
    rng = np.random.default_rng(8)
    n = 1_000_000
    share = {}
    for eg in (50.0, 1e3):
        r = rng.random((6, n))
        a = G.bh5d_trial(r, np.full(n, eg), 13, np.full(n, G.target_mass(13, ELEMENTS[13])), np.zeros(n, bool))
        b = G.bh5d_trial(r, np.full(n, eg), 13, np.full(n, G.target_mass(13, ELEMENTS[13])), np.zeros(n, bool), False)
        share[eg] = 1 - a["pdf"].sum() / b["pdf"].sum()
        qa = np.sqrt(sum(c ** 2 for c in a["rec"][:3]))
        if eg == 1e3:
            assert np.average(qa, weights=a["pdf"]) > np.average(qa, weights=b["pdf"])
    print(f"\nshare of the 5D pdf removed by the Geant4 11.3 cut: 50 MeV {share[50.0]:.4f}, 1 GeV {share[1e3]:.3f}")
    assert share[50.0] < 1e-3
    assert 0.2 < share[1e3] < 0.5


# Measured (n = 100000, G4_Al, both leptons; option 4 / option 0): the ratio of the median polar angles to the photon
# and the KS distance between the angle distributions, with Geant4 11.3.2's cut of the 5D proposal (the default) and
# without it (the model as in Geant4 11.2). Option 0 in the tracker is listed as an approximation of mu2e-fastsim; this
# is its fidelity cost.
ANGLE_COST = {(50.0, True): (0.897, 0.045), (200.0, True): (0.974, 0.015), (1e3, True): (1.142, 0.046),
              (50.0, False): (0.902, 0.043), (200.0, False): (0.956, 0.022), (1e3, False): (1.012, 0.020)}


@pytest.mark.parametrize("eg,cut", sorted(ANGLE_COST))
def test_option4_versus_option0_lepton_angles(eg, cut):
    n = 100_000
    d4 = G.sample_conv(np.random.default_rng(6), M.ALUMINIUM, np.full(n, eg), model="option4", explowlim_cut=cut)
    d0 = G.sample_conv(np.random.default_rng(6), M.ALUMINIUM, np.full(n, eg), model="option0")
    a4 = np.concatenate([_theta(d4["dir_minus"]), _theta(d4["dir_plus"])])
    a0 = np.concatenate([_theta(d0["dir_minus"]), _theta(d0["dir_plus"])])
    ratio = np.median(a4) / np.median(a0)
    ks = stats.ks_2samp(a4, a0).statistic
    q = [np.quantile(a4, f) / np.quantile(a0, f) for f in (0.68, 0.95)]
    s4 = a4 * np.concatenate([d4["ke_minus"], d4["ke_plus"]]) / ME
    s0 = a0 * np.concatenate([d0["ke_minus"], d0["ke_plus"]]) / ME
    open4 = np.arccos(np.clip(np.sum(d4["dir_minus"] * d4["dir_plus"], 1), -1, 1))
    open0 = np.arccos(np.clip(np.sum(d0["dir_minus"] * d0["dir_plus"], 1), -1, 1))
    ks_e = stats.ks_2samp(d4["ke_minus"], d0["ke_minus"]).statistic
    print(f"\n{eg:g} MeV cut={cut}: median theta option4 {np.median(a4) * 1e3:.3f} mrad, option0 "
          f"{np.median(a0) * 1e3:.3f} mrad, ratio {ratio:.3f}, 68%/95% quantile ratios {q[0]:.3f}/{q[1]:.3f}, KS D "
          f"{ks:.3f}; median theta T/m ratio {np.median(s4) / np.median(s0):.3f}; opening angle median ratio "
          f"{np.median(open4) / np.median(open0):.3f}; e- energy KS D {ks_e:.3f}")
    want_ratio, want_ks = ANGLE_COST[(eg, cut)]
    if want_ratio is not None:
        assert abs(ratio - want_ratio) < 0.02
        assert abs(ks - want_ks) < 0.01
