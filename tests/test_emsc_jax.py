"""Unit tests: the JAX twins of emsc (GS class II) and emsc_vi (WentzelVI step) against the NumPy references: tables and
closed forms in float64, samplers by KS, float32 lanes and small angles."""
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
from scipy import stats                                                    # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import jax.numpy as jnp                                                    # noqa: E402

jax.config.update("jax_enable_x64", True)
from hepsimkernels import emsc as E                                        # noqa: E402
from hepsimkernels import emsc_jax as EJ                                   # noqa: E402
from hepsimkernels import emsc_vi as V                                     # noqa: E402
from hepsimkernels import emsc_vi_jax as VJ                                # noqa: E402
from hepsimkernels import eslab_jax as SJ                                  # noqa: E402
from hepsimkernels import materials as M                                   # noqa: E402

MATS = [M.ALUMINIUM, M.TUNGSTEN, M.POLYSTYRENE]
TCUT = 0.2
T = np.geomspace(1e-3, 100.0, 41)


@pytest.fixture(scope="module")
def tab():
    return EJ.table(MATS, TCUT)


def _lanes(i, positron, t=T):
    return jnp.full(t.size, i), jnp.full(t.size, positron), jnp.asarray(t, jnp.float64)


@pytest.mark.parametrize("positron", [False, True])
@pytest.mark.parametrize("i", range(len(MATS)))
def test_tables_match_the_reference(tab, i, positron):
    m, p, t = _lanes(i, positron)
    mat = MATS[i]
    uc = np.asarray(EJ.u_cut(tab, m, p, t))
    np.testing.assert_allclose(uc, E.u_cut(mat, T, TCUT, positron), rtol=1e-9)
    np.testing.assert_allclose(EJ.soft_transport_xsec(tab, m, p, t, jnp.asarray(uc)),
                               E.transport_xsec(mat, T, uc, TCUT, positron), rtol=3e-3)
    np.testing.assert_allclose(EJ.hard_xsec(tab, m, p, t, jnp.asarray(uc)),
                               E.hard_xsec(mat, T, uc, TCUT, positron), rtol=3e-3)
    for u in (1e-6, 0.01, 0.4, 1.9):
        np.testing.assert_allclose(EJ.rejection(tab, m, p, t, jnp.full(T.size, u)),
                                   E.gs_rejection(mat, T, np.full(T.size, u), positron), rtol=1e-9, atol=1e-12)
    i_, w_ = EJ.gs_node(t)
    ir, wr = E.gs_node(T)
    assert np.array_equal(np.asarray(i_), ir) and np.allclose(np.asarray(w_), wr, atol=1e-9)


@pytest.mark.parametrize("positron", [False, True])
@pytest.mark.parametrize("t0", [0.05, 5.0])
def test_samplers_match_the_reference(tab, t0, positron):
    n = 100_000
    m, p, t = _lanes(1, positron, np.full(n, t0))
    uc = EJ.u_cut(tab, m, p, t)
    u, acc = EJ.sample_hard(jax.random.PRNGKey(1), tab, m, p, t, uc)
    ur, ar = E.sample_hard(np.random.default_rng(1), MATS[1], np.full(n, t0), np.asarray(uc), TCUT, positron)
    assert abs(float(acc.mean()) - ar.mean()) < 5 * np.sqrt(ar.mean() * (1 - ar.mean()) / n)
    assert stats.ks_2samp(np.asarray(u)[np.asarray(acc)], ur[ar]).pvalue > 1e-3
    us = EJ.sample_soft(jax.random.PRNGKey(2), tab, m, p, t, jnp.full(n, 0.01), uc)
    usr = E.sample_soft(np.random.default_rng(2), MATS[1], np.full(n, t0), 0.01, np.asarray(uc), TCUT, positron)
    assert stats.ks_2samp(np.asarray(us), usr).pvalue > 1e-3


def test_deflect_keeps_small_angles_in_float32():
    d = jnp.tile(jnp.array([0.0, 0.0, 1.0], jnp.float32), (4, 1))
    u = jnp.array([1e-10, 1e-8, 1e-6, 1e-3], jnp.float32)
    out = EJ.deflect(jax.random.PRNGKey(0), d, u)
    sint = np.hypot(np.asarray(out[:, 0], float), np.asarray(out[:, 1], float))
    np.testing.assert_allclose(sint, np.sqrt(np.asarray(u, float) * (2 - np.asarray(u, float))), rtol=1e-5)


@pytest.mark.parametrize("positron", [False, True])
def test_float32_lanes(tab, positron):
    t32 = jnp.asarray(T, jnp.float32)
    m, p, _ = _lanes(0, positron)
    t32tab = EJ.table(MATS, TCUT, dtype=np.float32)
    uc = EJ.u_cut(t32tab, m, p, t32)
    assert uc.dtype == jnp.float32
    np.testing.assert_allclose(uc, E.u_cut(MATS[0], T, TCUT, positron), rtol=2e-4)
    np.testing.assert_allclose(EJ.hard_xsec(t32tab, m, p, t32, uc),
                               E.hard_xsec(MATS[0], T, np.asarray(uc, float), TCUT, positron), rtol=5e-3)


# --- WentzelVI twin ---------------------------------------------------------------------------------------------------

def _vitab(mat, dt=np.float64):
    tb = SJ.build_tables(mat, 0.6, 0.02)
    return SJ.Tables(*(jnp.asarray(v, dt) for v in tb))


@pytest.mark.parametrize("positron", [False, True])
@pytest.mark.parametrize("mat", [M.ALUMINIUM, M.BY_NAME["G4_MYLAR"]])
def test_vi_closed_forms_match_numpy(mat, positron):
    Tv = np.geomspace(101.0, 900.0, 17)
    k = V.Kin(mat, Tv, 0.6, positron)
    kj = VJ.kin(_vitab(mat), jnp.asarray(Tv), 0.6, positron)
    np.testing.assert_allclose(kj["u_nuc"], k.u_nuc, rtol=1e-12)
    np.testing.assert_allclose(kj["u_el"], k.u_el, rtol=1e-9)
    np.testing.assert_allclose(VJ.transport_xsec(kj, kj["u_nuc"]), V.transport_xsec(k, k.u_nuc), rtol=1e-9)
    np.testing.assert_allclose(VJ.transport_xsec(kj, kj["u_nuc"], electrons=False), 1.0 / V.lambda_eff(k), rtol=1e-9)
    u1 = 0.1 * k.u_nuc
    cum, prob = VJ.single_rates(kj, jnp.asarray(u1))
    cr, pr = V.single_rates(k, u1)
    np.testing.assert_allclose(np.stack(cum), cr, rtol=1e-9)
    np.testing.assert_allclose(np.stack(prob), pr, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(np.stack(VJ.coulomb_xsec(kj)[0]), V.coulomb_xsec(k)[0], rtol=1e-9)


def test_vi_step_and_path_conversion_match_numpy():
    mat = M.ALUMINIUM
    tb = SJ.build_tables(mat, 0.6, 0.02)
    tj = _vitab(mat)
    n = 9
    Tv = np.geomspace(110.0, 800.0, n)
    phys = np.geomspace(1e-5, 30.0, n)
    rng_mm = np.interp(np.log(Tv), tb.lnt0 + tb.dlnt * np.arange(SJ.NT), tb.rng)
    pres = np.full(n, 0.5)
    k = V.Kin(mat, Tv, 0.6)
    energy_of = lambda r: np.asarray(VJ.inverse_range(tj, jnp.asarray(r, jnp.float64)))   # noqa: E731
    st = V.step_limit(k, phys, rng_mm, pres, float(tb.radlen), energy_of)
    sj = VJ.step_limit(tj, jnp.asarray(Tv), 0.6, False, jnp.asarray(phys), jnp.asarray(rng_mm), jnp.asarray(pres))
    np.testing.assert_allclose(sj["t"], st.t, rtol=1e-9)
    np.testing.assert_allclose(sj["z"], st.z, rtol=1e-9)
    g = 0.5 * st.z
    V.true_length(st, g, phys, energy_of)
    sj = VJ.true_length(tj, sj, jnp.asarray(g), jnp.asarray(phys), 0.6, False)
    for a, b in ((sj["t"], st.t), (sj["u_min"], st.u_min), (sj["xtsec"], st.xtsec)):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-300)
    assert np.array_equal(np.asarray(sj["single"]), st.single)


def test_vi_effective_energy_branches_match_numpy():
    # tungsten lanes whose range is below the safety take t = range > 0.1 lambda_eff (big branch); g = z / 2 then
    # stays above 0.1 lambda (medium branch); the other lanes are boundary- or phys-limited
    mat = M.TUNGSTEN
    tb = SJ.build_tables(mat, 0.6, 0.02)
    tj = _vitab(mat)
    Tv = np.array([110.0, 130.0, 150.0, 300.0, 110.0, 400.0])
    rng_mm = np.interp(np.log(Tv), tb.lnt0 + tb.dlnt * np.arange(SJ.NT), tb.rng)
    phys = np.array([1e4, 1e4, 1e4, 1e4, 3.0, 1e4])
    pres = np.array([1e4, 1e4, 1e4, 0.5, 0.5, 0.5])
    k = V.Kin(mat, Tv, 0.6)
    energy_of = lambda r: np.asarray(VJ.inverse_range(tj, jnp.asarray(r, jnp.float64)))   # noqa: E731
    st = V.step_limit(k, phys, rng_mm, pres, float(tb.radlen), energy_of)
    sj = VJ.step_limit(tj, jnp.asarray(Tv), 0.6, False, jnp.asarray(phys), jnp.asarray(rng_mm), jnp.asarray(pres))
    assert (st.kin.T < Tv).sum() >= 2                                    # the big branch is taken
    for a, b in ((sj["t"], st.t), (sj["z"], st.z), (sj["teff"], st.kin.T), (sj["lam"], st.lam)):
        np.testing.assert_allclose(a, b, rtol=1e-9)
    g = 0.5 * st.z
    V.true_length(st, g, phys, energy_of)
    sj = VJ.true_length(tj, sj, jnp.asarray(g), jnp.asarray(phys), 0.6, False)
    for a, b in ((sj["t"], st.t), (sj["u_min"], st.u_min), (sj["xtsec"], st.xtsec), (sj["teff"], st.kin.T)):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-300)
    assert np.array_equal(np.asarray(sj["single"]), st.single)


def test_inverse_range_inverts_the_range_table():
    tj = _vitab(M.TUNGSTEN)
    lnt = float(tj.lnt0) + float(tj.dlnt) * np.arange(SJ.NT)
    Tq = np.geomspace(0.01, 900.0, 50)
    R = np.interp(np.log(Tq), lnt, np.asarray(tj.rng))
    np.testing.assert_allclose(VJ.inverse_range(tj, jnp.asarray(R)), Tq, rtol=1e-6)


@pytest.mark.parametrize("dt", [np.float64, np.float32])
def test_vi_sample_scattering_matches_numpy(dt):
    mat = M.TUNGSTEN
    n, Tv, t = 100_000, 200.0, 2.0
    tj = _vitab(mat, dt)
    k = V.Kin(mat, np.full(n, Tv), 0.6)
    energy_of = lambda r: np.full(np.shape(r), Tv)                     # noqa: E731
    st = V.step_limit(k, np.full(n, t), np.full(n, 500.0), np.full(n, 10.0), 3.5, energy_of)
    V.true_length(st, st.z, np.full(n, t), energy_of)
    dn, disp = V.sample_scattering(np.random.default_rng(3), st, np.tile([0.0, 0.0, 1.0], (n, 1)))
    Tj = jnp.full(n, Tv, dt)
    sj = VJ.step_limit(tj, Tj, 0.6, False, jnp.full(n, t, dt), jnp.full(n, 500.0, dt), jnp.full(n, 10.0, dt))
    sj = VJ.true_length(tj, sj, sj["z"], jnp.full(n, t, dt), 0.6, False)
    dj, dispj = VJ.sample_scattering(jax.random.PRNGKey(3), tj, sj, jnp.tile(jnp.array([0.0, 0.0, 1.0], dt), (n, 1)),
                                     0.6, False, jnp.ones(n, bool))
    assert dj.dtype == dt
    th, thj = np.arccos(np.clip(dn[:, 2], -1, 1)), np.hypot(*np.asarray(dj[:, :2], float).T)
    assert stats.ks_2samp(np.hypot(*dn[:, :2].T), thj).pvalue > 1e-3
    r, rj = np.hypot(*disp[:, :2].T), np.hypot(*np.asarray(dispj[:, :2], float).T)
    assert stats.ks_2samp(r, rj).pvalue > 1e-3
    assert np.isfinite(th).all()


def test_u_electron_float32_has_no_cancellation():
    Tv = np.geomspace(100.0, 1e3, 20)
    for positron in (False, True):
        ref = E.u_electron(Tv, 0.6, positron)
        got = np.asarray(VJ.u_electron(jnp.asarray(Tv, jnp.float32), 0.6, positron), float)
        np.testing.assert_allclose(got, ref, rtol=1e-4)
