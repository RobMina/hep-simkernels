"""Unit tests: e+- multiple scattering of option 4 (hepsimkernels.emsc: Goudsmit-Saunderson cross section with the Mott
correction; hepsimkernels.emsc_vi: WentzelVI step and single Coulomb scattering) and positron annihilation
(hepsimkernels.eannihil)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hepsimkernels import eannihil as A                                    # noqa: E402
from hepsimkernels import emsc as E                                        # noqa: E402
from hepsimkernels import emsc_vi as V                                     # noqa: E402
from hepsimkernels import materials as M                                   # noqa: E402

AL, W, MY = M.BY_NAME["G4_Al"], M.BY_NAME["G4_W"], M.BY_NAME["G4_MYLAR"]
TCUT = 0.0341


# --- GS data and material tables -------------------------------------------------------------------------------------

def test_bundled_gs_mott_data_is_complete_and_unnormalised():
    fac, rej, spl = E.gs_mott_data()
    assert fac.shape == (2, 99, 31, 3) and rej.shape == (2, 99, 31, 32) and spl.shape == (2, 99, 31, 4)
    assert not rej[:, 0].any() and (rej[:, 1:] > 0).any(axis=-1).all()
    # heavy elements: e- enhanced above Rutherford at intermediate angles, e+ suppressed
    assert rej[0, 74, 15].max() > 1.3 and rej[1, 74, 15].max() < 1.05
    assert np.all(np.isfinite(fac)) and (fac[:, 1:, :, 0] > 0).all()


@pytest.mark.parametrize("positron", [False, True])
@pytest.mark.parametrize("mat", [AL, W, MY])
def test_material_rejection_has_maximum_one(mat, positron):
    kappa, rej, spl = E.gs_material(mat, positron)
    assert kappa.shape == (31,) and (kappa > 0).all()
    assert rej.max(axis=1) == pytest.approx(np.ones(31))
    T = np.geomspace(1e-3, 100.0, 50)
    for u in (0.0, 1e-4, 0.3, 1.0, 1.99, 2.0):
        r = E.gs_rejection(mat, T, np.full(T.size, u), positron)
        # the G4EMLOW tables hold the rejection to ~1e-7, so the maximum overshoots 1 by up to a few 1e-7
        assert (r >= -1e-9).all() and (r <= 1 + 1e-6).all()


def test_gs_node_follows_the_geant4_grid():
    i, w = E.gs_node(np.array([1e-4, 1e-3, 0.1, 50.0, 60.0, 1000.0]))
    assert list(i[:2]) == [0, 0] and w[1] == pytest.approx(0, abs=1e-9)
    assert i[2] + w[2] == pytest.approx(15.0, abs=1e-9)    # 100 keV: the first beta^2 node
    assert i[3] == 29 and list(i[4:]) == [30, 30] and not w[4:].any()
    # ln T below 100 keV: one node per (ln 100) / 15
    i, w = E.gs_node(np.exp(np.log(1e-3) + 2.5 * np.log(100.0) / 15))
    assert int(i) == 2 and float(w) == pytest.approx(0.5)


def test_bin_integrals_are_exact_for_rutherford_and_linear_rejection():
    A = np.array([1e-6, 1e-3, 0.3])
    lo = np.broadcast_to(E._A_NODES[:-1], (3, 31))
    hi = np.broadcast_to(E._A_NODES[1:], (3, 31))
    f0, f1 = E._bin_integrals(np.ones((3, 32)), np.tile([1.0, 0, 0, 0], (3, 1)), A, lo, hi)
    # p(u) = 2A(1+A)/(u+2A)^2 is normalised on [0, 2]; <u> = 2A((1+A) ln(1+1/A) - 1) (Moliere's G1 in 1 - cos)
    assert f0.sum(axis=1) == pytest.approx(np.ones(3), rel=1e-9)
    assert f1.sum(axis=1) == pytest.approx(2 * A * ((1 + A) * np.log1p(1 / A) - 1), rel=1e-9)
    # rejection linear in a = sin(theta/2): compare with a fine quadrature in a
    r = np.tile(1 - 0.5 * E._A_NODES, (3, 1))
    s = np.tile([1 - 0.5 * 30 / 31, -0.5, 0, 0], (3, 1))
    f0, f1 = E._bin_integrals(r, s, A, lo, hi)
    a = np.linspace(0, 1, 2_000_001)
    for k, Ak in enumerate(A):
        dens = 2 * Ak * (1 + Ak) * 2 * a / (2 * a * a + 2 * Ak) ** 2 * 2 * (1 - 0.5 * a)   # p(u) du/da R
        assert f0[k].sum() == pytest.approx(np.trapezoid(dens, a), rel=2e-4)
        assert f1[k].sum() == pytest.approx(np.trapezoid(dens * 2 * a * a, a), rel=2e-4)


def test_scattering_power_correction():
    T = np.array([0.01, 0.06, 1.0, 50.0])
    xi = E.scp_correction(AL, T, 0.05)
    assert xi[0] == 1.0 and xi[1] == 1.0                    # e-: no correction below 2 ecut
    assert (xi[2:] < 1).all() and (xi[2:] > 0.9).all()      # 1 - g/(Z+1): a few % in Al
    assert E.scp_correction(AL, T, 0.05, positron=True)[1] < 1.0      # e+: threshold ecut
    # the e+ threshold pcut is used for positrons only
    a = E.gs_params(AL, T, 0.05, True, pcut=0.04)[1]
    b = E.gs_params(AL, T, 0.04, True)[1]
    assert a == pytest.approx(b)
    assert E.gs_params(AL, T, 0.05, False, pcut=0.04)[1] == pytest.approx(E.gs_params(AL, T, 0.05, False)[1])


def test_hard_rate_at_u_cut_is_sigma1_over_c1():
    T = np.array([1.0, 5.0, 95.0])    # at low T and in heavy elements C1 lambda_1 can be below lambda_0 (all hard)
    for mat, positron in ((AL, False), (W, True), (MY, False)):
        uc = E.u_cut(mat, T, TCUT, positron)
        rate = E.hard_rate(mat, T, uc, TCUT, positron)
        assert rate == pytest.approx(E.transport_xsec(mat, T, 2.0, TCUT, positron) / E.C1, rel=0.02)
        soft = E.transport_xsec(mat, T, uc, TCUT, positron)
        assert np.all((0 < soft) & (soft < E.transport_xsec(mat, T, 2.0, TCUT, positron)))
        # trial rate times mean acceptance is the accepted rate
        assert (E.hard_xsec(mat, T, uc, TCUT, positron) >= rate * (1 - 1e-9)).all()


def test_lambda1_scale():
    # Al, 1 MeV: lambda_1 ~ 0.36 g/cm2 (ICRU 77 transport cross sections), i.e. ~1.3 mm
    assert E.lambda1(AL, 1.0, TCUT)[0] == pytest.approx(1.33, rel=0.1)
    # e+ scatter less than e- in W at low energy
    assert E.lambda1(W, 0.1, TCUT, True)[0] > 1.1 * E.lambda1(W, 0.1, TCUT)[0]


def test_hard_sampler_follows_rutherford_times_rejection():
    rng = np.random.default_rng(5)
    n, T = 400_000, 2.0
    uc = np.full(n, 0.05)
    u, acc = E.sample_hard(rng, W, np.full(n, T), uc, TCUT)
    u = u[acc]
    assert (u >= 0.05).all()
    edges = np.geomspace(0.05, 2.0, 21)
    A, _, _, _ = E.gs_params(W, np.array([T]), TCUT)
    uu = np.geomspace(0.05, 2.0, 200_001)
    dens = 1 / (uu + 2 * A[0]) ** 2 * E.gs_rejection(W, np.full(uu.size, T), uu)
    cdf = np.concatenate([[0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(uu))])
    expect = np.diff(np.interp(edges, uu, cdf)) / cdf[-1]
    h = np.histogram(u, edges)[0]
    assert h / h.sum() == pytest.approx(expect, rel=0.03, abs=2e-4)
    # acceptance = accepted rate / trial rate
    assert acc.mean() == pytest.approx((E.hard_rate(W, np.array([T]), 0.05, TCUT)
                                        / E.hard_xsec(W, np.array([T]), 0.05, TCUT))[0], rel=0.01)


def test_mean_cosine_follows_lewis():
    # fixed energy, no loss: soft steps plus Poisson hard collisions give <cos theta> = exp(-s Sigma_1)
    rng = np.random.default_rng(3)
    n, T, h, nstep = 100_000, 20.0, 0.05, 20
    uc = E.u_cut(AL, np.full(n, T), TCUT)
    d = np.tile([0.0, 0.0, 1.0], (n, 1))
    rate = E.hard_xsec(AL, np.full(n, T), uc, TCUT)
    for _ in range(nstep):
        d = E.deflect(rng, d, E.sample_soft(rng, AL, np.full(n, T), h, uc, TCUT))
        k = rng.poisson(rate * h)
        for j in range(1, k.max() + 1):
            m = np.flatnonzero(k >= j)
            u, acc = E.sample_hard(rng, AL, np.full(m.size, T), uc[m], TCUT)
            d[m[acc]] = E.deflect(rng, d[m[acc]], u[acc])
    expect = np.exp(-h * nstep * E.transport_xsec(AL, T, 2.0, TCUT)[0])
    assert d[:, 2].mean() == pytest.approx(expect, abs=4 * d[:, 2].std() / np.sqrt(n))


def test_wentzel_screening_hydrogen_and_high_energy():
    T = np.array([10.0, 1000.0])
    p2 = T * (T + 2 * E.ME)
    assert E.screening([1], T)[0] == pytest.approx(E.SCREEN_A0 / p2)
    z = 13
    a_mol = 0.25 * (E.ALPHA * E.ME * z ** (1 / 3) / 0.88534) ** 2 / p2[1] * (1.13 + 3.76 * (E.ALPHA * z) ** 2)
    assert E.screening([z], T[1:])[0, 0] == pytest.approx(2 * a_mol, rel=2e-3)
    assert E.form_factor_const([1, 13], [1.008, 26.98]) == pytest.approx([3.097e-6, 6.937e-6 * 26.98 ** 0.54])


def test_tabulated_mott_ratio_limits():
    c = E.mott_coefficients()
    assert c.shape == (93, 5, 6) and c[1, 0, 0] == 1.0
    b = np.sqrt(1 - (E.ME / (105.0 + E.ME)) ** 2)
    assert E.mott_ratio_table(74, 1e-8, b) == pytest.approx(1.0, abs=5e-3)
    assert E.mott_ratio_table(74, 0.5, b) > E.mott_ratio_table(13, 0.5, b) + 0.5


# --- WentzelVI (emsc_vi) ---------------------------------------------------------------------------------------------

def test_vi_cross_sections():
    T = np.array([150.0, 400.0])
    k = V.Kin(AL, T, 0.6)
    assert k.u_nuc == pytest.approx(V.FACTOR_A2 * 26.98 ** (-2 / 3) / k.mom2, rel=1e-3)
    lam = V.lambda_eff(k)
    assert (lam > 0).all() and lam[1] > lam[0] * 5          # ~ p^2
    cum, prob = V.single_rates(k, np.zeros(2))
    assert cum.shape == (1, 2) and ((prob > 0) & (prob < 0.2)).all()
    full = cum[-1]
    half, _ = V.single_rates(k, 0.5 * k.u_nuc)
    assert (half[-1] < full).all()
    c, _ = V.coulomb_xsec(k)
    assert (c[-1] > 0).all() and (c[-1] < 1e-2 * full).all()
    assert (V.single_rates(k, k.u_nuc)[0] == 0).all()
    # Mott factor 1 + 2e-4 Z^2 on e- only
    kp = V.Kin(AL, T, 0.6, positron=True)
    assert V.single_rates(kp, np.zeros(2))[0][-1] == pytest.approx(full / (1 + 2e-4 * 169), rel=0.02)


def test_vi_lambda_eff_leaves_out_atomic_electrons():
    # Geant4 fills the msc table with CrossSectionPerVolume at a cut of 0 (cosTetMaxElec = 1): nucleus only
    for mat, lo, hi in ((W, 1.002, 1.02), (AL, 1.02, 1.06), (MY, 1.04, 1.12)):
        k = V.Kin(mat, np.array([200.0]), 0.6)
        lam = V.lambda_eff(k)[0]
        assert lam == pytest.approx(1.0 / V.transport_xsec(k, k.u_nuc, electrons=False)[0], rel=1e-12)
        assert lo < lam * V.transport_xsec(k, k.u_nuc)[0] < hi        # the electron share at a 0.6 MeV cut


def test_vi_path_conversion_is_independent_of_the_other_lanes():
    # tracks in the big (step_limit) and medium (true_length) branches next to plain ones, together and one by one;
    # the last one takes the big branch only (g = z), so its effective energy must survive the others' medium step
    Tv = np.array([110.0, 130.0, 150.0, 300.0, 200.0])
    rng_mm = np.array([50.0, 55.0, 60.0, 110.0, 90.0])
    phys = np.array([1e4, 1e4, 1e4, 5.0, 1e4])
    pres = np.array([1e4, 1e4, 1e4, 0.5, 1e4])
    gfrac = np.array([0.5, 0.5, 0.5, 0.5, 1.0])
    energy_of = lambda r: 0.9 * np.full(np.shape(r), 100.0)           # noqa: E731

    def run(m):
        st = V.step_limit(V.Kin(W, Tv[m], 0.6), phys[m], rng_mm[m], pres[m], 3.5, energy_of)
        V.true_length(st, gfrac[m] * st.z, phys[m], energy_of)
        return st

    whole = run(np.arange(Tv.size))
    assert (whole.kin.T < Tv).any() and (whole.kin.T == Tv).any()     # both effective and pre-step kinematics
    for i in range(Tv.size):
        one = run(np.array([i]))
        for name in ("t", "z", "u_min", "xtsec", "lam"):
            assert getattr(one, name)[0] == getattr(whole, name)[i], name
        assert one.kin.T[0] == whole.kin.T[i]


def test_vi_step_limit_and_path_conversion():
    T = np.full(4, 200.0)
    k = V.Kin(AL, T, 0.6)
    rng_mm = np.full(4, 300.0)
    phys = np.array([0.5, 5.0, 1e4, 1e-7])
    st = V.step_limit(k, phys, rng_mm, np.full(4, 0.1), 88.97, lambda r: np.full(np.shape(r), 150.0))
    assert st.t[0] == pytest.approx(0.5) and st.t[1] == pytest.approx(5.0)
    rlimit = max(0.08 * 300.0, k.u_nuc[2] * V.lambda_eff(k)[2] / 1.2)     # range factor or theta_max
    assert st.t[2] == pytest.approx(min(300.0, rlimit, 50 * 88.97 / 2.5))
    assert st.t[3] == pytest.approx(1e-7)                   # below tlimitminfix G4 keeps the step as proposed
    assert (st.z <= st.t).all() and (st.z > 0.99 * st.t).all()
    g = np.minimum(st.z, 0.2)
    V.true_length(st, g, phys, lambda r: np.full(np.shape(r), 150.0))
    assert (st.t >= g).all() and st.t[1] == pytest.approx(0.2, rel=1e-3)
    assert (st.u_min[~st.single] == pytest.approx(V.SS_FACTOR * st.t[~st.single] / V.lambda_eff(k)[~st.single],
                                                  rel=0.05))


def test_vi_sample_scattering_reproduces_the_transport_mean_free_path():
    rng = np.random.default_rng(11)
    n, T, t = 400_000, 200.0, 2.0
    k = V.Kin(W, np.full(n, T), 0.08)
    st = V.step_limit(k, np.full(n, t), np.full(n, 500.0), np.full(n, 10.0), 3.5, lambda r: np.full(np.shape(r), T))
    V.true_length(st, st.z, np.full(n, t), lambda r: np.full(np.shape(r), T))
    d = np.tile([0.0, 0.0, 1.0], (n, 1))
    dn, disp = V.sample_scattering(rng, st, d)
    u = 1 - dn[:, 2]
    k1 = V.Kin(W, np.array([T]), 0.08)
    lam = 1.0 / V.transport_xsec(k1, k1.u_nuc)[0]           # nucleus and atomic electrons up to the cut
    # the singles carry the Mott ratio and form factor that this Wentzel lambda leaves out: ~1 % in W here
    assert u.mean() == pytest.approx(-np.expm1(-st.t[0] / lam), rel=0.05)
    # lateral displacement of order t theta / sqrt(3); z displacement pulls back (geometric < true path)
    r = np.hypot(disp[:, 0], disp[:, 1])
    th0 = np.sqrt(u.mean())
    assert 0.1 * t * th0 < np.sqrt((r ** 2).mean()) < 1.5 * t * th0
    assert np.linalg.norm(dn, axis=1) == pytest.approx(np.ones(n))


def test_vi_displacement_cap():
    disp = np.array([[3e-3, 0, 0], [3e-3, 0, 0], [3e-3, 0, 0]])
    out = V.cap_displacement(disp, np.array([1.0, 1e-3, 0.0]))
    assert out[0] == pytest.approx(disp[0]) and out[1, 0] == pytest.approx(0.99e-3) and not out[2].any()


def test_coulomb_recoil_is_small_and_deflects():
    rng = np.random.default_rng(2)
    n = 20_000
    k = V.Kin(AL, np.full(n, 150.0), 0.6)
    d, trec = V.sample_coulomb(rng, k, np.tile([0.0, 0.0, 1.0], (n, 1)))
    deflected = d[:, 2] < 1 - 1e-12
    assert deflected.mean() > 0.3 and (1 - d[deflected, 2] >= k.u_nuc[0] * (1 - 1e-9)).all()
    assert (trec >= 0).all() and trec.max() < 2.0 and np.median(trec[deflected]) < 0.2


# --- annihilation -----------------------------------------------------------------------------------------------------

def test_heitler_high_energy_limit():
    T = 105.0
    gam = T / A.ME + 1
    approx = A.PI_RE2 / gam * (np.log(2 * gam) - 1)
    assert A.xsec_per_electron(T) == pytest.approx(approx, rel=0.02)


def test_annihilation_photons_conserve_four_momentum():
    rng = np.random.default_rng(7)
    T = np.array([0.01, 1.0, 105.0, 50.0])
    d = np.array([[0, 0, 1.0], [1.0, 0, 0], [0, 0.6, 0.8], [0, 0, -1.0]])
    e, u = A.in_flight(rng, T, d)
    assert e.sum(axis=1) == pytest.approx(T + 2 * A.ME)
    p = np.sqrt(T * (T + 2 * A.ME))
    assert (e[:, :, None] * u).sum(axis=1) == pytest.approx(p[:, None] * d, abs=1e-9)
    assert np.linalg.norm(u, axis=2) == pytest.approx(1.0)
    e0, u0 = A.at_rest(rng, 3)
    assert e0 == pytest.approx(A.ME) and (u0[:, 0] + u0[:, 1]) == pytest.approx(0.0, abs=1e-12)
