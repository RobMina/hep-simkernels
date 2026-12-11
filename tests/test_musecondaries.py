"""Unit tests: a muon's hard secondaries (musecondaries), the NumPy reference of the Geant4 11.3.2 models.

Checks against closed forms and direct integrations of the same differential cross sections, and the kinematic limits;
the comparison with Geant4 itself is validation/g4musec."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hepsimkernels import eloss as L                                       # noqa: E402
from hepsimkernels import materials as M                                   # noqa: E402
from hepsimkernels import muradiative as R                                 # noqa: E402
from hepsimkernels import musecondaries as S                               # noqa: E402
from _g4_reference import G4_CU_EPLUS_CUT_MEV, G4_PAIR_CU                   # noqa: E402

MMU, ME = S.MMU, S.ME


def _p(tk):
    return np.sqrt(tk * (tk + 2 * MMU))


def _chi2_p(a, edges, pdf_counts):
    """p-value of the counts of a in edges against expected counts (chi2, bins with expectation >= 5)."""
    from scipy import stats
    h, _ = np.histogram(a, edges)
    keep = pdf_counts >= 5
    chi2 = np.sum((h[keep] - pdf_counts[keep]) ** 2 / pdf_counts[keep])
    return stats.chi2.sf(chi2, keep.sum() - 1)


# --- deltas --------------------------------------------------------------------------------------------------------

def test_delta_rate_equals_eloss_below_the_radiative_correction():
    tk = np.array([1.0, 30.0, 120.0, 249.0])
    for mat in (M.ALUMINIUM, M.COPPER, M.POLYSTYRENE):
        a = S.delta_rate_per_mm(mat, tk, 0.5)
        b = L.delta_rate_per_mm(mat, _p(tk), 0.5)
        np.testing.assert_allclose(a, b, rtol=1e-12)


def test_delta_tmax_and_threshold():
    tk = np.array([10.0, 1e3, 1e5])
    tmax = S.delta_tmax(tk)
    np.testing.assert_allclose(tmax, L.kinematics(_p(tk))[4], rtol=1e-12)
    assert S.delta_xs_per_electron(1e3, tmax[1] * 1.0001) == 0
    assert S.delta_xs_per_electron(1e3, tmax[1] * 0.9) > 0


@pytest.mark.parametrize("tk,cut", [(500.0, 20.0), (5e3, 80.0), (2e5, 80.0)])
def test_delta_rate_is_the_integral_of_the_sampled_density(tk, cut):
    """The cross section (closed form + the model's 8-point radiative correction) against a fine integral of
    f(T) (1 + radiative factor) / T^2, the density the sampler draws from."""
    tmax = float(S.delta_tmax(tk))
    tot = tk + MMU
    beta2 = tk * (tk + 2 * MMU) / tot ** 2
    t = np.geomspace(cut, tmax, 20001)
    f = 1 - beta2 * t / tmax + 0.5 * t * t / tot ** 2
    a1 = np.log(1 + 2 * t / ME)
    a3 = np.log(4 * tot * (tot - t) / MMU ** 2)
    rad = (1 + S.ALPHAPRIME * a1 * (a3 - a1)) if tk > S.DELTA_RAD_TKIN else 1.0
    num = np.trapezoid(f * rad / t ** 2, t) * S.TWOPI_MC2_RCL2 / beta2
    assert abs(S.delta_xs_per_electron(tk, cut) / num - 1) < 2e-3


@pytest.mark.parametrize("tk", [2e3, 2e4])
def test_delta_energy_and_angle(tk):
    rng = np.random.default_rng(11)
    cut = 80.0
    n = 200_000
    t, cost = S.sample_delta(rng, np.full(n, tk), cut)
    tmax = float(S.delta_tmax(tk))
    assert (t >= cut).all() and (t <= tmax).all()
    edges = np.geomspace(cut, tmax, 41)
    tot = tk + MMU
    beta2 = tk * (tk + 2 * MMU) / tot ** 2
    x = np.geomspace(cut, tmax, 40001)
    f = (1 - beta2 * x / tmax + 0.5 * x * x / tot ** 2) / x ** 2
    if tk > S.DELTA_RAD_TKIN:
        a1 = np.log(1 + 2 * x / ME)
        f = f * (1 + S.ALPHAPRIME * a1 * (np.log(4 * tot * (tot - x) / MMU ** 2) - a1))
    c = np.concatenate([[0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(x))])
    expect = np.diff(np.interp(edges, x, c)) / c[-1] * n
    assert _chi2_p(t, edges, expect) > 1e-3
    # two-body kinematics on a free electron: the delta's energy fixes its angle
    pd = np.sqrt(t * (t + 2 * ME))
    np.testing.assert_allclose(cost, np.minimum(t * (tot + ME) / (pd * _p(tk)), 1.0), rtol=1e-12)
    assert (cost > 0).all() and (cost <= 1).all()


def test_delta_no_secondary_above_tmax():
    t, c = S.sample_delta(np.random.default_rng(1), np.array([100.0, 1e4]), 80.0)
    assert t[0] == 0 and c[0] == 1 and t[1] >= 80


# --- bremsstrahlung ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("tk,Z,A", [(2e3, 13, 26.98), (5e4, 26, 55.845), (1e6, 82, 207.2)])
def test_brems_quadrature_matches_a_fine_integral(tk, Z, A):
    cut = 80.0
    eps = np.geomspace(cut, tk, 20001)
    num = np.trapezoid(R.brems_dxs(np.full(eps.size, tk + MMU), eps, Z, A), eps)
    assert abs(S.brems_xs_atom(tk, Z, A, cut) / num - 1) < 5e-3


def test_brems_threshold():
    assert S.brems_rate_per_mm(M.COPPER, S.BREMS_TK_MIN, 1.0) == 0
    assert S.brems_rate_per_mm(M.COPPER, 1.01 * S.BREMS_TK_MIN, 1.0) > 0
    assert S.brems_rate_per_mm(M.COPPER, 70.0, 80.0) == 0


@pytest.mark.parametrize("mat,tk", [(M.COPPER, 3e3), (M.STAINLESS_STEEL, 4e4)])
def test_brems_energy_distribution_and_elements(mat, tk):
    rng = np.random.default_rng(5)
    cut, n = 80.0, 100_000
    g, cost, Z = S.sample_brems(rng, mat, np.full(n, tk), cut)
    assert (g >= cut).all() and (g <= tk).all() and (cost <= 1).all()
    edges = np.geomspace(cut, tk, 31)
    x = np.geomspace(cut, tk, 30001)
    atoms = S._atoms(mat)
    f = sum(nn * R.brems_dxs(np.full(x.size, tk + MMU), x, zz, aa) for zz, aa, nn in atoms)
    c = np.concatenate([[0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(x))])
    expect = np.diff(np.interp(edges, x, c)) / c[-1] * n
    assert _chi2_p(g, edges, expect) > 1e-3
    share = np.array([nn * S.brems_xs_atom(tk, zz, aa, cut) for zz, aa, nn in atoms])
    share = share / share.sum()
    for (zz, _, _), s in zip(atoms, share):
        k = np.mean(Z == zz)
        assert abs(k - s) < 5 * np.sqrt(s * (1 - s) / n) + 1e-4
    # ModifiedMephi: the photon goes forward within a few 1/gamma
    gam = 1 + tk / MMU
    assert np.median(np.arccos(cost)) * gam < 3


# --- pairs ---------------------------------------------------------------------------------------------------------

def test_pair_table_choice_as_the_model():
    T = S.PairTables
    assert T.table_pair(1) == (4, 4) and T.table_pair(2) == (4, 4) and T.table_pair(4) == (1, 1)
    assert T.table_pair(6) == (1, 2) and T.table_pair(13) == (2, 2) and T.table_pair(26) == (2, 3)
    assert T.table_pair(82) == (3, 4) and T.table_pair(92) == (4, 4) and T.table_pair(94) == (4, 4)


def test_pair_tables_shape_and_monotone():
    t = S.pair_tables()
    assert t.v.shape == (5, 21, S.PAIR_NBINY + 1)
    assert np.isclose(t.ylog[0], np.log(S.PAIR_TK_MIN)) and np.isclose(t.ylog[-1], np.log(S.PAIR_EMAX))
    assert (np.diff(t.v, axis=-1) >= 0).all() and (t.v[..., -1] > 0).all()


@pytest.mark.parametrize("tk,Z", [(3e3, 13), (1e5, 29), (1e6, 82)])
def test_pair_quadrature_close_to_a_fine_integral(tk, Z):
    """Geant4's single 8-point interval: within 2 % of a fine integral above 80 MeV."""
    cut = 80.0
    eps = np.geomspace(cut, float(S.pair_max_energy(tk, Z)), 20001)
    num = np.trapezoid(R.pair_dxs(np.full(eps.size, tk + MMU), eps, Z), eps)
    assert abs(S.pair_xs_atom(tk, Z, cut) / num - 1) < 0.02


@pytest.mark.parametrize("tk,Z", [(5e3, 13), (2e5, 26)])
def test_pair_energy_follows_the_table_cross_section(tk, Z):
    """Pair energies above the cut against the exact eps distribution: the table interpolation is within a few %
    per bin, so the test uses wide bins and a ratio tolerance, not a chi2."""
    rng = np.random.default_rng(7)
    cut, n = 80.0, 200_000
    e = S.sample_pair_energy(rng, np.full(n, tk), Z, cut)
    emax = float(S.pair_max_energy(tk, Z))
    assert (e >= cut * (1 - 1e-9)).all() and (e <= emax * (1 + 1e-9)).all()
    edges = np.geomspace(cut, emax, 9)
    x = np.geomspace(cut, emax, 20001)
    f = R.pair_dxs(np.full(x.size, tk + MMU), x, Z)
    c = np.concatenate([[0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(x))])
    expect = np.diff(np.interp(edges, x, c)) / c[-1] * n
    h, _ = np.histogram(e, edges)
    ok = expect > 500
    assert np.all(np.abs(h[ok] / expect[ok] - 1) < 0.08)


def test_pair_leptons_conserve_the_pair_energy():
    rng = np.random.default_rng(3)
    n = 50_000
    d = S.sample_pair(rng, M.COPPER, np.full(n, 2e4), 80.0)
    live = d["ke_minus"] + d["ke_plus"] > 0
    assert live.all()
    eps = d["ke_minus"] + d["ke_plus"] + 2 * ME
    assert (eps >= 80.0 * (1 - 1e-9)).all()
    asym = (d["ke_plus"] - d["ke_minus"]) / eps
    assert abs(asym.mean()) < 4 * asym.std() / np.sqrt(n)        # uniform in r: symmetric
    assert (d["cos_minus"] <= 1).all() and set(np.unique(d["Z"])) == {29.0}


# --- decay ---------------------------------------------------------------------------------------------------------

def test_michel_spectrum():
    """Electron energy fraction of the model's sampling against the V-A spectrum of its matrix element,
    dGamma/dEe proportional to the integral of x (1 - x) from 1 - Ee to 1 (= Ee^2 (3 - 2 Ee) / 6)."""
    rng = np.random.default_rng(2)
    n = 200_000
    ke, u = S.michel_rest(rng, n)
    emax = MMU / 2 - ME
    y = ke / emax
    assert (y > 0).all() and (y <= 1).all()
    np.testing.assert_allclose(np.linalg.norm(u, axis=1), 1.0, rtol=1e-12)
    edges = np.linspace(0, 1, 26)
    cdf = lambda e: e ** 3 - e ** 4 / 2            # integral of e^2 (3 - 2e), normalised to 1/2 at e = 1
    expect = np.diff(cdf(edges)) / cdf(1.0) * n
    assert _chi2_p(y, edges, expect) > 1e-3
    assert abs(u[:, 2].mean()) < 4 / np.sqrt(3 * n)


def test_decay_boost_conserves_invariants_and_limits():
    rng = np.random.default_rng(4)
    n = 20_000
    pmu = np.zeros((n, 3))
    pmu[:, 2] = 1000.0
    ke, p = S.sample_decay(rng, pmu)
    e = ke + ME
    np.testing.assert_allclose(e * e - np.sum(p * p, axis=1), ME * ME, rtol=1e-6, atol=1e-6)
    emu = np.hypot(1000.0, MMU)
    # lab endpoint: gamma (E* + beta p*) at E* = mass/2
    gam, beta = emu / MMU, 1000.0 / emu
    estar = MMU / 2
    assert e.max() <= gam * (estar + beta * np.sqrt(estar ** 2 - ME ** 2)) * (1 + 1e-9)
    assert np.mean(p[:, 2] > 0) > 0.95


def test_proper_time_before_window():
    rng = np.random.default_rng(9)
    t, prob = S.proper_time_before(rng, 100_000, 50.0)
    assert np.isclose(prob, 1 - np.exp(-50 / S.TAU_MU_NS)) and (t >= 0).all() and (t <= 50).all()
    # nearly uniform for window << tau: mean close to window/2
    assert abs(t.mean() - 25.0) < 0.5


def test_rotate_uz_matches_clhep_for_the_minus_z_axis():
    u = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [0.6, 0.0, 0.8]])
    v = np.array([[0.3, 0.4, np.sqrt(0.75)]] * 3)
    r = S.rotate_uz(u, v)
    np.testing.assert_allclose(r[0], [-0.3, 0.4, -np.sqrt(0.75)])
    np.testing.assert_allclose(r[1], v[1])
    np.testing.assert_allclose(S.rotate_uz(u[2:], np.array([[0.0, 0.0, 1.0]]))[0], u[2])
    np.testing.assert_allclose(np.linalg.norm(r, axis=1), 1.0)


def test_pair_rate_is_the_geant4_lambda_table():
    """The default pair rate is Geant4's muPairProd table (first bin from zero at 0.85 GeV); xs="model" is the model."""
    t, tab, mod = np.array(G4_PAIR_CU).T
    np.testing.assert_allclose(S.pair_rate_per_mm(M.COPPER, t, G4_CU_EPLUS_CUT_MEV), tab, rtol=5e-4)
    np.testing.assert_allclose(S.pair_rate_per_mm(M.COPPER, t, G4_CU_EPLUS_CUT_MEV, xs="model"), mod, rtol=5e-4)
    with pytest.raises(ValueError):
        S.pair_rate_per_mm(M.COPPER, t, 80.0, xs="spline")


def test_pair_table_factor():
    """Zero at the threshold, below 1 in the first bin, within 1.1 % of 1 above 1.2 GeV (the spline overshoots by
    1.0 % at 1.27 GeV, as Geant4's own table does); any cut below 4 m_e gives the
    factor at 4 m_e; above the table cut the rate is the model's times the factor."""
    f = lambda t, c=S.PAIR_MIN_ENERGY: S.pair_table_factor(M.COPPER, np.asarray(t, float), c)
    assert f(S.PAIR_TK_MIN) == 0.0 and f(800.0) == 0.0
    first = f(np.geomspace(860.0, 1150.0, 40))
    assert (first > 0).all() and (first < 1).all() and (np.diff(first) > 0).all()
    np.testing.assert_allclose(f(np.geomspace(1250.0, 1e7, 300)), 1.0, atol=0.011)
    t = np.geomspace(860.0, 1e5, 50)
    np.testing.assert_array_equal(f(t, 0.5), f(t))
    np.testing.assert_allclose(S.pair_rate_per_mm(M.COPPER, t, 80.0),
                               S.pair_rate_per_mm(M.COPPER, t, 80.0, xs="model") * f(t), rtol=1e-12)


def test_geant4_spline_follows_a_cubic():
    """G4PhysicsVector's spline (ComputeSecDerivative1 and Interpolation) on log nodes follows a cubic: exactly at
    the nodes, and to 1e-4 between them (its end conditions are not exact for a cubic; the first bins differ)."""
    x = S.g4_log_vector_nodes(10.0, 1e4)
    y = 2.0 + x - 3e-4 * x ** 2 + 1e-8 * x ** 3
    e = np.geomspace(10.0, 1e4, 999)
    np.testing.assert_allclose(S.g4_log_vector_value(x, y, S.g4_spline_second_derivatives(x, y), e),
                               2.0 + e - 3e-4 * e ** 2 + 1e-8 * e ** 3, rtol=1e-4)
    np.testing.assert_allclose(S.g4_log_vector_value(x, y, S.g4_spline_second_derivatives(x, y), x), y, rtol=1e-12)


def test_pair_lambda_table_built_once(monkeypatch):
    """musecondaries.pair_table_factor caches Geant4's lambda table per material (by content), cut and mass: the same
    factor as a fresh table, one build per key (counted), read-only arrays, and a new table for a material of the same
    name but another density."""
    from dataclasses import replace
    x, y, d = S.pair_lambda_table(M.LEAD)
    tk = np.geomspace(900.0, 1e6, 50)
    tab = np.maximum(S.g4_log_vector_value(x, y, d, tk), 0.0)
    mod = S.pair_model_rate_per_mm(M.LEAD, tk, S.PAIR_MIN_ENERGY)
    ref = np.where(mod > 0, tab / np.where(mod > 0, mod, 1.0), 0.0)
    builds = []
    build = S.pair_lambda_table
    monkeypatch.setattr(S, "_LAMBDA_TABLES", {})
    monkeypatch.setattr(S, "pair_lambda_table", lambda *a: builds.append(a) or build(*a))
    np.testing.assert_array_equal(S.pair_table_factor(M.LEAD, tk), ref)
    S.pair_table_factor(M.LEAD, tk)
    S.pair_rate_per_mm(M.LEAD, tk, 80.0)
    assert len(builds) == 1
    assert not any(a.flags.writeable for a in next(iter(S._LAMBDA_TABLES.values())))
    dense = replace(M.LEAD, rho=2 * M.LEAD.rho)
    f = S.pair_table_factor(dense, tk)
    assert len(builds) == 2 and builds[1][0] is dense
    np.testing.assert_allclose(f, ref, rtol=1e-12)       # the factor is a ratio of rates: density cancels
