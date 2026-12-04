"""Unit tests of gammasec (photon conversion and Compton, Geant4 option 0) against closed forms and fine integrals."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hepsimkernels import gammasec as G                                    # noqa: E402
from hepsimkernels import materials as M                                   # noqa: E402
from hepsimkernels.eloss import ME, radiation_length_mm                    # noqa: E402


def _chi2_p(counts, expect):
    e = expect * counts.sum() / expect.sum()
    keep = e > 20
    c, e = counts[keep], e[keep] * counts[keep].sum() / e[keep].sum()
    return stats.chi2.sf(((c - e) ** 2 / e).sum(), keep.sum() - 1)


@pytest.mark.parametrize("Z", [6, 13, 29, 82])
def test_conversion_cross_section_switches_at_30_gev(Z):
    """The model's own switch: the parametrisation below 30 GeV, the integrated DCS above; Geant4's pieces differ
    there by up to about 5 % (light elements), and conv_xs_atom must reproduce that step, not smooth it."""
    e = np.array([29.99e3, 30.0e3])
    xs = G.conv_xs_atom(e, Z)
    np.testing.assert_allclose(xs, [G.conv_xs_param(e[:1], Z)[0], G.conv_xs_integrated(e[1:], Z)[0]], rtol=1e-12)
    assert abs(xs[0] / xs[1] - 1) < 0.06


@pytest.mark.parametrize("mat", [M.ALUMINIUM, M.COPPER, M.STAINLESS_STEEL])
def test_conversion_length_is_nine_sevenths_x0_at_high_energy(mat):
    lam = 1.0 / G.conv_rate_per_mm(mat, np.array([50e3]))[0]
    assert abs(lam / (9.0 / 7.0 * radiation_length_mm(mat)) - 1) < 0.05


def test_lpm_suppresses_only_at_very_high_energy():
    el = G.e_lpm(M.COPPER)
    x = np.linspace(0.01, 0.5, 50)
    for eg in (150e3, 1e7):
        a = G.conv_dxs(x * eg, eg, 29)
        b = G.conv_dxs(x * eg, eg, 29, el)
        assert (b <= a * (1 + 1e-3)).all()
    np.testing.assert_allclose(G.conv_dxs(x * 150e3, 150e3, 29, el), G.conv_dxs(x * 150e3, 150e3, 29), rtol=2e-2)
    assert G.conv_dxs(np.array([0.5e9]), 1e9, 29, el)[0] < 0.7 * G.conv_dxs(np.array([0.5e9]), 1e9, 29)[0]
    np.testing.assert_allclose(G.conv_dxs(x * 1e9, 1e9, 29, np.inf), G.conv_dxs(x * 1e9, 1e9, 29), rtol=1e-12)


@pytest.mark.parametrize("eg,Z", [(100.0, 13), (1e3, 29), (2e4, 82), (3e5, 26)])
def test_conversion_energy_fraction_follows_the_dcs(eg, Z):
    rng = np.random.default_rng(1)
    n = 200_000
    el = G.e_lpm(M.STAINLESS_STEEL) if Z == 26 else np.inf
    eps = G.sample_conv_eps(rng, np.full(n, eg), Z, el)
    d = G.element_data(Z)
    eps0 = ME / eg
    epsp = 0.5 - 0.5 * np.sqrt(1 - 4 * eps0 * d["delta_factor"] / d["delta_max_high"])
    lo = max(eps0, epsp)
    assert eps.min() >= lo - 1e-12 and eps.max() <= 0.5
    edges = np.linspace(lo, 0.5, 41)
    e_lpm = None if eg <= G.CONV_LPM_EMIN else el
    expect = np.array([integrate.quad(lambda x: G.conv_dxs(np.array([x * eg]), eg, Z, e_lpm)[0], a, b)[0]
                       for a, b in zip(edges[:-1], edges[1:])])
    counts = np.histogram(eps, edges)[0]
    assert _chi2_p(counts, expect) > 1e-4


def test_conversion_final_state_conserves_energy_and_is_forward():
    rng = np.random.default_rng(2)
    n = 50_000
    eg = np.full(n, 500.0)
    d = G.sample_conv(rng, M.COPPER, eg)
    np.testing.assert_allclose(d["ke_minus"] + d["ke_plus"] + 2 * ME, eg, rtol=1e-12)
    for k in ("dir_minus", "dir_plus"):
        np.testing.assert_allclose(np.linalg.norm(d[k], axis=1), 1.0, rtol=1e-12)
    th = np.arccos(np.clip(d["dir_minus"][:, 2], -1, 1))
    assert np.median(th) < 10 * ME / 250.0
    assert set(np.unique(d["Z"])) <= {29.0}
    assert abs(np.mean(d["ke_minus"] > d["ke_plus"]) - 0.5) < 0.01


def test_tsai_angle_scale():
    rng = np.random.default_rng(3)
    for t in (10.0, 100.0, 1000.0):
        c = G.tsai_cost(rng, np.full(100_000, t))
        assert (c <= 1).all() and (c >= -1).all()
        u = np.sqrt((1 - c) / 2) * 2 * (1 + t / ME)          # back to the sampled u
        mean_u = (0.25 * G.TSAI_A1 + 0.75 * G.TSAI_A1 / 3) * 2   # E[-ln(r1 r2)] = 2, umax far away
        assert abs(u.mean() / mean_u - 1) < 0.02


def _kn_per_electron(eg):
    k = eg / ME
    return 2 * np.pi * G.RE_MM ** 2 * ((1 + k) / k ** 2 * (2 * (1 + k) / (1 + 2 * k) - np.log(1 + 2 * k) / k)
                                        + np.log(1 + 2 * k) / (2 * k) - (1 + 3 * k) / (1 + 2 * k) ** 2)


@pytest.mark.parametrize("Z", [6, 13, 29, 82])
def test_compton_cross_section_is_z_times_klein_nishina(Z):
    eg = np.geomspace(10.0, 1e4, 20)
    np.testing.assert_allclose(G.compton_xs_atom(eg, Z), Z * _kn_per_electron(eg), rtol=0.06)


@pytest.mark.parametrize("eg", [30.0, 300.0, 5e3])
def test_compton_spectrum_and_kinematics(eg):
    rng = np.random.default_rng(4)
    n = 200_000
    d = G.sample_compton(rng, np.full(n, eg))
    k = eg / ME
    eps0 = 1 / (1 + 2 * k)
    eps = d["e_gamma"] / eg
    assert eps.min() >= eps0 * (1 - 1e-12) and eps.max() <= 1 + 1e-12

    def dsde(e):
        oc = (1 - e) / (e * k)
        return (1 / e + e) * (1 - e * oc * (2 - oc) / (1 + e * e))

    edges = np.geomspace(eps0, 1.0, 41)
    expect = np.array([integrate.quad(dsde, a, b)[0] for a, b in zip(edges[:-1], edges[1:])])
    assert _chi2_p(np.histogram(eps, edges)[0], expect) > 1e-4
    ee = d["ke_e"] + ME
    pe = eg * np.array([0, 0, 1.0])[None, :] - d["e_gamma"][:, None] * d["dir_gamma"]
    np.testing.assert_allclose(ee * ee - (pe ** 2).sum(1), ME * ME, rtol=1e-6, atol=1e-6 * eg)
    np.testing.assert_allclose(pe / np.linalg.norm(pe, axis=1)[:, None], d["dir_e"], atol=1e-12)
