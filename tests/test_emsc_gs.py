"""Unit tests: Geant4's Goudsmit-Saunderson msc step of option 4 (hepsimkernels.emsc_gs: fUseSafetyPlus step limit,
single scattering, SampleMSC with the accurate displacement, ComputeGeomPathLength) and the material Mott factors of
G4GSMottCorrection (hepsimkernels.emsc.gs_mott_factors)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hepsimkernels import emsc as E                                        # noqa: E402
from hepsimkernels import emsc_gs as G                                     # noqa: E402
from hepsimkernels import eslab as S                                       # noqa: E402
from hepsimkernels import materials as M                                   # noqa: E402

AL, W, MY = M.BY_NAME["G4_Al"], M.BY_NAME["G4_W"], M.BY_NAME["G4_MYLAR"]
TCUT = 0.0341


def _energy_of(mat, positron=False):
    return lambda r: S.csda_energy(mat, r, TCUT, TCUT, positron)


# --- Mott factors and GetTransportMeanFreePath -----------------------------------------------------------------------

def test_mott_node_energies_are_geant4s():
    ek = E.gs_node_energies()
    assert ek[0] == pytest.approx(1e-3) and ek[15] == pytest.approx(0.1)
    assert ek[-1] == pytest.approx(E.ME * 99.0)              # beta^2 = 0.9999
    assert np.all(np.diff(ek) > 0)
    i, w = E.gs_node(ek)
    assert i + w == pytest.approx(np.arange(31.0), abs=1e-9)


@pytest.mark.parametrize("positron", [False, True])
def test_single_element_mott_factors_are_the_element_data(positron):
    """For one element the material factors reduce to the element's: mcToQ1 is the tabulated first-moment factor, and
    mcToG2PerG1 the tabulated G2/G1 over the screened-Rutherford G2/G1 at the corrected screening."""
    fac = E.gs_mott_data()[0][int(positron), 74]
    scr, q1, g2 = E.gs_mott_factors(W, positron)
    assert scr == pytest.approx(E.gs_material(W, positron)[0], rel=1e-14)
    assert q1 == pytest.approx(fac[:, 1], rel=1e-12)
    ek = E.gs_node_energies()
    s = (E.ME * E.ALPHA / 0.88534) ** 2 * 74.0 ** (2.0 / 3.0) * fac[:, 0] / (4.0 * ek * (ek + 2 * E.ME))
    d0 = np.log1p(1.0 / s)
    g2sr = 3.0 * (1.0 + s) * ((1.0 + 2.0 * s) * d0 - 2.0) / ((1.0 + s) * d0 - 1.0)
    assert g2 == pytest.approx(fac[:, 2] / g2sr, rel=1e-12)


@pytest.mark.parametrize("positron", [False, True])
@pytest.mark.parametrize("mat", [AL, W, MY])
def test_params_are_the_transport_mean_free_path_of_geant4(mat, positron):
    T = np.geomspace(1e-3, 100.0, 30)
    p = G.params(mat, T, TCUT, positron)
    A, s0, _, _ = E.gs_params(mat, T, TCUT, positron)
    assert p.A == pytest.approx(A, rel=1e-14) and p.lam0 == pytest.approx(1.0 / s0, rel=1e-14)
    assert p.G1 == pytest.approx(2.0 * A * ((1.0 + A) * np.log(1.0 / A + 1.0) - 1.0), rel=1e-12)
    assert p.lam1 == pytest.approx(p.lam0 / p.G1, rel=1e-14)
    assert (p.q1 > 0.5).all() and (p.q1 < 2.0).all() and (p.g2 > 0.5).all() and (p.g2 < 2.0).all()


# --- step limit ------------------------------------------------------------------------------------------------------

def test_step_modes_follow_the_safety_plus_algorithm():
    T = np.array([5.0, 5.0, 5.0, 5.0, 0.05])
    rng_mm = S.csda_range(AL, T, TCUT, TCUT)
    p = G.params(AL, T, TCUT)
    lam0 = p.lam0
    safety = np.array([0.0, 2.0 * lam0[1], 1.0, 1.0, 10.0 * rng_mm[4]])
    phys = np.array([1e3, 1e3, 1e3, 0.5 * lam0[3], 1e-3])
    st = G.step_limit(np.random.default_rng(1), AL, T, phys, rng_mm, safety, TCUT)
    S_, M_, T_ = G.MODE_SINGLE, G.MODE_MSC, G.MODE_TRAPPED
    assert list(st.mode) == [S_, S_, M_, S_, T_]
    assert st.single[0] and st.single[1] and 0 < st.t[0] < 1e3 and 0 < st.t[1] < 1e3
    assert st.t[2] == pytest.approx(min(G.RANGE_FACTOR * rng_mm[2], 1.0, G.LAMBDA1_FRACTION * p.lam1[2]))
    assert st.t[3] <= phys[3] and st.t[4] == phys[4] and not st.single[4]


def test_single_scattering_path_is_exponential_in_lambda0():
    n = 40_000
    T = np.full(n, 2.0)
    lam0 = G.params(W, T[:1], TCUT).lam0[0]
    st = G.step_limit(np.random.default_rng(2), W, T, np.full(n, 1e3), np.full(n, 10.0), np.zeros(n), TCUT)
    assert (st.mode == G.MODE_SINGLE).all() and st.single.all()
    assert st.t.mean() == pytest.approx(lam0, rel=5 / np.sqrt(n))


def test_trapped_range_factor():
    z = E.moliere(W)[2]
    assert G.distance_factor(W) == pytest.approx(1.20 - z * (1.62e-2 - 9.22e-5 * z))
    assert 0.45 < G.distance_factor(W) < 0.55 and 1.0 < G.distance_factor(AL) < 1.1


# --- angular samplers ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("positron", [False, True])
@pytest.mark.parametrize("mat,T0", [(AL, 0.5), (W, 0.5), (W, 20.0)])
def test_single_scattering_follows_the_mott_corrected_rutherford_density(mat, T0, positron):
    n = 100_000
    u = G.sample_single(np.random.default_rng(3), mat, np.full(n, T0), TCUT, positron)
    A = G.params(mat, np.array([T0]), TCUT, positron).A[0]
    for k in (1.0, 10.0, 100.0, 1000.0):
        x = 2.0 * k * A
        *_, above, norm = E._gs_integrals(mat, np.array([T0]), x, positron)
        p = (above / norm)[0]
        assert (u > x).mean() == pytest.approx(p, abs=5 * np.sqrt(p * (1 - p) / n) + 1e-4)


@pytest.mark.parametrize("mat,T0", [(AL, 0.5), (W, 0.5), (W, 10.0)])
@pytest.mark.parametrize("f", [0.002, 0.05, 0.2])
def test_half_step_mean_cosine_is_exp_of_path_over_lambda1(mat, T0, f):
    n = 100_000
    lam1 = E.lambda1(mat, np.array([T0]), TCUT)[0]
    u = G.sample_half_step(np.random.default_rng(4), mat, np.full(n, T0), f * lam1, TCUT)
    c = 1.0 - u
    assert c.mean() == pytest.approx(np.exp(-f), abs=5 * c.std() / np.sqrt(n))


def test_short_half_step_is_sampled_collision_by_collision():
    """Below HARD_PER_HALF_STEP collisions every collision is hard: no scattering with probability exp(-s / lambda_0)."""
    n = 100_000
    lam0 = G.params(AL, np.array([1.0]), TCUT).lam0[0]
    u = G.sample_half_step(np.random.default_rng(5), AL, np.full(n, 1.0), 0.5 * lam0, TCUT)
    p0 = np.exp(-0.5)
    assert (u == 0).mean() == pytest.approx(p0, abs=5 * np.sqrt(p0 * (1 - p0) / n))


@pytest.mark.parametrize("mat,f", [(W, 0.01), (W, 0.1), (AL, 0.01)])
def test_msc_step_mean_cosine_and_depth(mat, f):
    """Small energy loss: <cos theta> = exp(-tau) and <z> = t (1 - exp(-tau)) / tau, tau = t / lambda_1 (Mott) at the
    mean energy; Kawrakow's position formula holds the depth to a few 1e-3."""
    n = 100_000
    T0 = 10.0
    T = np.full(n, T0)
    rng_mm = S.csda_range(mat, T, TCUT, TCUT)
    t = f * G.params(mat, T[:1], TCUT).lam1[0]
    res = G.sample_msc(np.random.default_rng(6), mat, T, np.full(n, t), rng_mm, _energy_of(mat), TCUT)
    tm = T0 - 0.5 * (T0 - _energy_of(mat)(rng_mm[0] - t))
    tau = t / E.lambda1(mat, np.array([tm]), TCUT)[0]
    w = res.direction[:, 2]
    assert w.mean() == pytest.approx(np.exp(-tau), abs=5 * w.std() / np.sqrt(n) + 2e-4)
    z = (res.zpath + res.displacement[:, 2]) / t
    assert z.mean() == pytest.approx(-np.expm1(-tau) / tau, rel=3e-3)
    assert np.linalg.norm(res.direction, axis=1) == pytest.approx(np.ones(n))
    assert (res.zpath <= t * (1 + 1e-12)).all() and (res.zpath > 0).all()


def test_trapped_steps_have_no_displacement():
    n = 1000
    T = np.full(n, 1.0)
    rng_mm = S.csda_range(AL, T, TCUT, TCUT)
    t = np.full(n, 0.2 * rng_mm[0])
    res = G.sample_msc(np.random.default_rng(7), AL, T, t, rng_mm, _energy_of(AL), TCUT, displace=np.zeros(n, bool))
    assert not res.displacement.any() and (res.zpath == t).all() and (res.direction[:, 2] < 1).any()


def test_geom_length_limits():
    T = np.full(4, 5.0)
    rng_mm = S.csda_range(AL, T, TCUT, TCUT)
    lam1 = G.params(AL, T, TCUT).lam1
    t = np.array([1e-9, 1e-7 * lam1[0], 0.01 * rng_mm[0], 0.5 * rng_mm[0]])
    z = G.geom_length(AL, T, t, rng_mm, lam1, _energy_of(AL), TCUT)
    assert z[0] == t[0]
    assert z[1] == pytest.approx(t[1] * (1 - 0.5 * t[1] / lam1[1]), rel=1e-12)
    assert z[2] == pytest.approx(lam1[2] * -np.expm1(-t[2] / lam1[2]), rel=1e-12)
    assert 0 < z[3] < t[3] and z[3] < lam1[3]
    zz = G.geom_length(AL, np.full(50, 5.0), np.linspace(0.001, 1.0, 50) * rng_mm[0], np.full(50, rng_mm[0]),
                       np.full(50, lam1[0]), _energy_of(AL), TCUT)
    assert np.all(np.diff(zz) > 0)


def test_true_length_inverts_the_mean_geometric_length():
    """ComputeTrueStepLength on a face: the inverse of ComputeGeomPathLength's z(t) on both of its forms, kept
    between the distance and the planned step."""
    T = np.full(6, 5.0)
    rng_mm = S.csda_range(AL, T, TCUT, TCUT)
    lam1 = G.params(AL, T, TCUT).lam1
    t = np.array([0.01, 0.03, 0.2, 0.5, 0.8, 0.99]) * rng_mm
    z, par1 = G.geom_length(AL, T, t, rng_mm, lam1, _energy_of(AL), TCUT, return_par=True)
    assert (par1[:1] < 0).all() and (par1[2:] > 0).all()
    np.testing.assert_allclose(G.true_length(z, t * (1 + 1e-9), lam1, par1, rng_mm), t, rtol=1e-8)
    # a face at part of the mean distance: a true length between it and the planned step, above it (z concave)
    tl = G.true_length(0.5 * z, t, lam1, par1, rng_mm)
    assert (tl > 0.5 * z).all() and (tl < t).all()
    # exponential form directly, tiny steps and a distance past the mean one
    assert G.true_length(np.array([0.1]), np.array([1.0]), 1.0, -1.0, 10.0)[0] == pytest.approx(-np.log(0.9))
    assert G.true_length(np.array([5e-7]), np.array([1.0]), 1.0, -1.0, 10.0)[0] == 5e-7
    assert G.true_length(np.array([0.9]), np.array([0.5]), 1.0, -1.0, 10.0)[0] == 0.9


def test_no_scattering_on_tiny_or_last_steps():
    np.testing.assert_array_equal(G.scatters(np.array([1e-8, 1e-3, 0.5, 1.0, 2.0]), 1.0),
                                  [False, True, True, False, False])


# --- slab ------------------------------------------------------------------------------------------------------------

def test_slab_lateral_spread_follows_the_msc_depth_relation():
    """A thin slab at normal incidence: the mean exit cosine follows exp(-L / lambda_1) (energy loss small) and the
    median displacement keeps its ratio to the median angle."""
    n = 20_000
    T0, L = 20.0, 0.2
    r = S.electron_slab(np.random.default_rng(8), AL, np.full(n, T0), np.tile([0.0, 0.0, 1.0], (n, 1)), L, TCUT, TCUT,
                        msc=True)
    tr = ~r.stopped & ~r.reflected
    assert tr.mean() > 0.99
    lam1 = E.lambda1(AL, np.array([T0]), TCUT)[0]
    assert r.direction[tr, 2].mean() == pytest.approx(np.exp(-L / lam1), rel=0.02)
    rr = np.hypot(r.position[tr, 0], r.position[tr, 1])
    theta = np.arctan2(np.hypot(r.direction[tr, 0], r.direction[tr, 1]), r.direction[tr, 2])
    # medians (the second moments are single-scattering tails): r50 / (L theta50 / sqrt 3) is 0.92-0.93 here
    ratio = np.median(rr) / (L * np.median(theta) / np.sqrt(3.0))
    assert 0.89 < ratio < 0.96
