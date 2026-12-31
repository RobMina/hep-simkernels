"""Unit tests: the JAX twin of emsc_gs (Geant4's GS msc step) against the NumPy reference: tables and closed forms in
float64, the step limit, and the samplers' distributions in float64 and float32."""
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import jax.numpy as jnp                                                    # noqa: E402

jax.config.update("jax_enable_x64", True)
from hepsimkernels import emsc as E                                        # noqa: E402
from hepsimkernels import emsc_gs as G                                     # noqa: E402
from hepsimkernels import emsc_gs_jax as GJ                                # noqa: E402
from hepsimkernels import eslab as S                                       # noqa: E402
from hepsimkernels import eslab_jax as SJ                                  # noqa: E402
from hepsimkernels import materials as M                                   # noqa: E402

AL, W = M.BY_NAME["G4_Al"], M.BY_NAME["G4_W"]
TCUT = 0.0341


def _tab(mat, positron=False, dt=np.float64):
    tab = SJ.Tables(*(jnp.asarray(v, dt) for v in SJ.build_tables(mat, TCUT, TCUT, positron)))
    return tab, (lambda tv, T: SJ._interp(tv, tab.lnt0, tab.dlnt, T))


def _energy_of(mat, positron=False):
    return lambda r: S.csda_energy(mat, r, TCUT, TCUT, positron)


@pytest.mark.parametrize("positron", [False, True])
@pytest.mark.parametrize("mat", [AL, W])
def test_closed_forms_and_tables_match_numpy(mat, positron):
    tab, I = _tab(mat, positron)
    T = np.geomspace(1.5e-3, 99.0, 37)
    Tj = jnp.asarray(T)
    for a, b in zip(G.params(mat, T, TCUT, positron), GJ.params(tab, I, Tj)):
        np.testing.assert_allclose(np.asarray(b), a, rtol=5e-4)
    hp = T * 1e-3
    uc = E.u_cut(mat, T, TCUT, positron, hp)
    np.testing.assert_allclose(np.asarray(GJ.u_cut(tab, Tj, jnp.asarray(hp))), uc, rtol=1e-9)
    np.testing.assert_allclose(np.asarray(GJ.soft_xsec(tab, Tj, jnp.asarray(uc))),
                               E.transport_xsec(mat, T, uc, TCUT, positron), rtol=2e-3)
    np.testing.assert_allclose(np.asarray(GJ.hard_xsec(tab, I, Tj, jnp.asarray(uc))),
                               E.hard_xsec(mat, T, uc, TCUT, positron), rtol=5e-4)
    rng_mm = S.csda_range(mat, T, TCUT, TCUT, positron)
    lam1 = G.params(mat, T, TCUT, positron).lam1
    for f in (1e-3, 0.03, 0.3, 1.0):
        zn = G.geom_length(mat, T, f * rng_mm, rng_mm, lam1, _energy_of(mat, positron), TCUT, positron)
        zj = GJ.geom_length(tab, I, Tj, jnp.asarray(f * rng_mm), jnp.asarray(rng_mm), jnp.asarray(lam1))
        np.testing.assert_allclose(np.asarray(zj), zn, rtol=5e-4)
        zn, pn = G.geom_length(mat, T, f * rng_mm, rng_mm, lam1, _energy_of(mat, positron), TCUT, positron,
                               return_par=True)
        tn = G.true_length(0.7 * zn, f * rng_mm, lam1, pn, rng_mm)
        tj = GJ.true_length(jnp.asarray(0.7 * zn), jnp.asarray(f * rng_mm), jnp.asarray(lam1), jnp.asarray(pn),
                            jnp.asarray(rng_mm))
        np.testing.assert_allclose(np.asarray(tj), tn, rtol=1e-9)
        np.testing.assert_array_equal(np.asarray(GJ.scatters(jnp.asarray(f * rng_mm), jnp.asarray(rng_mm))),
                                      G.scatters(f * rng_mm, rng_mm))


def test_step_limit_matches_numpy():
    tab, I = _tab(AL)
    T = np.array([5.0, 5.0, 5.0, 5.0, 0.05])
    rng_mm = S.csda_range(AL, T, TCUT, TCUT)
    lam0 = G.params(AL, T, TCUT).lam0
    safety = np.array([0.0, 2.0 * lam0[1], 1.0, 1.0, 10.0 * rng_mm[4]])
    phys = np.array([1e3, 1e3, 1e3, 0.5 * lam0[3], 1e-3])
    a = G.step_limit(np.random.default_rng(1), AL, T, phys, rng_mm, safety, TCUT)
    b = GJ.step_limit(jax.random.key(1), tab, I, jnp.asarray(T), jnp.asarray(phys), jnp.asarray(rng_mm),
                      jnp.asarray(safety))
    assert list(np.asarray(b.mode)) == list(a.mode)
    assert float(b.t[2]) == pytest.approx(a.t[2], rel=5e-4) and float(b.t[4]) == phys[4]
    assert bool(b.single[0]) and bool(b.single[1]) and not bool(b.single[4])


@pytest.mark.parametrize("dt", [np.float64, np.float32])
@pytest.mark.parametrize("T0,f", [(1.0, 0.02), (10.0, 0.1), (50.0, 0.5)])
def test_sample_msc_matches_numpy(T0, f, dt):
    n = 100_000
    tab, I = _tab(W, dt=dt)
    T = np.full(n, T0)
    rng_mm = S.csda_range(W, T, TCUT, TCUT)
    t = f * G.params(W, T[:1], TCUT).lam1[0]
    a = G.sample_msc(np.random.default_rng(2), W, T, np.full(n, t), rng_mm, _energy_of(W), TCUT)
    on = jnp.ones(n, bool)
    b = GJ.sample_msc(jax.random.key(4), tab, I, jnp.asarray(T, dt), jnp.full(n, t, dt), jnp.asarray(rng_mm, dt), on, on)
    assert b.direction.dtype == dt and b.displacement.dtype == dt
    bd, bx, bz = (np.asarray(x, float) for x in b)

    def stats(dirn, disp, z):
        return dirn[:, 2], z / t, np.hypot(disp[:, 0], disp[:, 1]) / t

    for x, y in zip(stats(a.direction, a.displacement, a.zpath), stats(bd, bx, bz)):
        err = np.hypot(x.std(), y.std()) / np.sqrt(n)
        assert y.mean() == pytest.approx(x.mean(), abs=5 * err + 1e-6)
        assert np.quantile(y, 0.9) == pytest.approx(np.quantile(x, 0.9), rel=0.01, abs=1e-6)


@pytest.mark.parametrize("dt", [np.float64, np.float32])
@pytest.mark.parametrize("positron", [False, True])
def test_single_scattering_matches_numpy(positron, dt):
    n = 100_000
    T0 = 2.0
    tab, I = _tab(W, positron, dt)
    u = np.asarray(GJ.sample_single(jax.random.key(5), tab, I, jnp.full(n, T0, dt), jnp.ones(n, bool)), float)
    A = G.params(W, np.array([T0]), TCUT, positron).A[0]
    for k in (1.0, 10.0, 100.0, 1000.0):
        x = 2.0 * k * A
        *_, above, norm = E._gs_integrals(W, np.array([T0]), x, positron)
        p = (above / norm)[0]
        assert (u > x).mean() == pytest.approx(p, abs=5 * np.sqrt(p * (1 - p) / n) + 1e-3 * p + 1e-4)
    off = GJ.sample_single(jax.random.key(6), tab, I, jnp.full(4, T0, dt), jnp.zeros(4, bool))
    assert not np.asarray(off).any()


@pytest.mark.parametrize("dt", [np.float64, np.float32])
def test_half_step_mean_cosine_and_no_scattering(dt):
    n = 100_000
    tab, I = _tab(AL, dt=dt)
    T0 = 1.0
    on = jnp.ones(n, bool)
    lam1 = E.lambda1(AL, np.array([T0]), TCUT)[0]
    u = np.asarray(GJ.sample_half_step(jax.random.key(7), tab, I, jnp.full(n, T0, dt), jnp.full(n, 0.05 * lam1, dt),
                                       jnp.zeros(n, bool), on), float)
    assert (1 - u).mean() == pytest.approx(np.exp(-0.05), abs=5 * u.std() / np.sqrt(n) + 1e-6)
    lam0 = G.params(AL, np.array([T0]), TCUT).lam0[0]
    u = np.asarray(GJ.sample_half_step(jax.random.key(8), tab, I, jnp.full(n, T0, dt), jnp.full(n, 0.5 * lam0, dt),
                                       jnp.zeros(n, bool), on), float)
    p0 = np.exp(-0.5)
    assert (u == 0).mean() == pytest.approx(p0, abs=5 * np.sqrt(p0 * (1 - p0) / n))


@pytest.mark.parametrize("dt", [np.float64, np.float32])
@pytest.mark.parametrize("mu", [0.3, 4.0, 25.0])
def test_hard_collisions_are_poisson_thinned_by_mott(mu, dt):
    # the hard collisions of a half step: Poisson(mu) arrivals, each kept by the Mott rejection, so the accepted
    # count is Poisson(mu p_acc); two halves in one loop keep their own counts
    n = 100_000
    tab, I = _tab(W, dt=dt)
    T = jnp.full(n, 2.0, dt)
    uc = GJ.u_cut(tab, T, jnp.full(n, 0.01, dt))
    A = jnp.exp(I(tab.lna, T))
    k1, k2, k3, k4 = jax.random.split(jax.random.key(9), 4)
    uh = GJ._rutherford(jax.random.uniform(k1, (n,), dt), A, uc)
    p = float(jnp.mean(GJ.rejection(tab, T, uh)))
    z = jnp.zeros((n, 3), dt).at[:, 2].set(1.0)
    zero = jnp.zeros(n, dt)
    halves = [GJ._Half(zero, z, uc, jnp.full(n, m, dt), ka, kl) for m, (ka, kl) in ((mu, (k2, k3)), (0.5 * mu, (k4, k1)))]
    for h, (d, nacc) in zip(halves, GJ._hard_halves(tab, I, T, halves)):
        m = float(h.mu[0]) * p
        c = np.asarray(nacc, float)
        assert d.dtype == dt
        assert c.mean() == pytest.approx(m, abs=5 * np.sqrt(m / n) + 1e-4)
        assert (c == 0).mean() == pytest.approx(np.exp(-m), abs=5 * np.sqrt(np.exp(-m) / n) + 1e-4)
        assert c.var() == pytest.approx(m, rel=0.05)


@pytest.mark.parametrize("dt", [np.float64, np.float32])
def test_rejection_reads_entries_bit_identical_to_rows(dt):
    # the Mott rejection reads the entries a lane needs; same values and arithmetic as the whole-row form, on one
    # material's tables and through the per-lane view of stacked layers
    from hepsimkernels import emsc_jax as EJ
    n = 50_000
    k1, k2 = jax.random.split(jax.random.key(10))
    T = jnp.exp(jax.random.uniform(k1, (n,), dt, np.log(1e-3), np.log(200.0)))
    u = 2.0 * jax.random.uniform(k2, (n,), dt) ** 3

    def rows(tab):
        gi, gw = EJ.gs_node(T)
        gj = jnp.minimum(gi + 1, E.GS_NUM_EKIN - 1)
        return EJ.rejection_rows(tab.gs_rej[gi], tab.gs_rej[gj], tab.gs_spl[gi], tab.gs_spl[gj], gw, u)

    tab, _ = _tab(W, dt=dt)
    a, b = np.asarray(jax.jit(GJ.rejection)(tab, T, u)), np.asarray(jax.jit(rows)(tab))
    assert a.dtype == dt
    np.testing.assert_array_equal(a, b)
    tw, ta = _tab(W, dt=dt)[0], _tab(AL, dt=dt)[0]
    mi = (jnp.arange(n) % 2).astype(jnp.int32)
    lanes = tw._replace(gs_rej=SJ._Lanes(jnp.stack([tw.gs_rej, ta.gs_rej]), mi),
                        gs_spl=SJ._Lanes(jnp.stack([tw.gs_spl, ta.gs_spl]), mi))
    a = np.asarray(GJ.rejection(lanes, T, u))
    np.testing.assert_array_equal(a[0::2], np.asarray(GJ.rejection(tw, T, u))[0::2])
    np.testing.assert_array_equal(a[1::2], np.asarray(GJ.rejection(ta, T, u))[1::2])
