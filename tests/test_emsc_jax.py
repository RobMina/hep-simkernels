"""Unit tests: the JAX twin of emsc against the NumPy reference: the boundary u_c, the soft and hard cross sections
(float64, to rounding), the soft and hard samplers (KS), deflections from u in float32, a compound material."""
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
from hepsimkernels import materials as M                                   # noqa: E402

MATS = [M.ALUMINIUM, M.COPPER, M.POLYSTYRENE]
TCUT = 0.2
T = np.geomspace(1e-3, 1e3, 61)


@pytest.fixture(scope="module")
def tab():
    return EJ.table(MATS, TCUT)


def _lanes(i, positron, t=T):
    return jnp.full(t.size, i), jnp.full(t.size, positron), jnp.asarray(t, jnp.float64)


@pytest.mark.parametrize("positron", [False, True])
@pytest.mark.parametrize("i", range(len(MATS)))
def test_tables_match_the_reference(tab, i, positron):
    m, p, t = _lanes(i, positron)
    uc = np.asarray(EJ.u_cut(tab, m, p, t))
    np.testing.assert_allclose(uc, E.u_cut(MATS[i], T, TCUT, positron), rtol=1e-9)
    uc2 = np.asarray(EJ.u_cut(tab, m, p, t, max_hard_path=0.5))
    np.testing.assert_allclose(uc2, E.u_cut(MATS[i], T, TCUT, positron, max_hard_path=0.5), rtol=1e-9)
    s1 = np.asarray(EJ.soft_transport_xsec(tab, m, p, t, jnp.asarray(uc)))
    np.testing.assert_allclose(s1, E.soft_transport_xsec(MATS[i], T, uc, TCUT, positron), rtol=1e-9)
    h = np.asarray(EJ.hard_xsec(tab, m, p, t, jnp.asarray(uc)))
    np.testing.assert_allclose(h, E.hard_xsec(MATS[i], T, uc, TCUT, positron), rtol=1e-9)


@pytest.mark.parametrize("positron", [False, True])
@pytest.mark.parametrize("i,t0", [(0, 1.0), (1, 30.0), (2, 300.0)])
def test_samplers_match_the_reference(tab, i, t0, positron):
    n = 20000
    tt = np.full(n, t0)
    uc = E.u_cut(MATS[i], tt, TCUT, positron)
    m, p, tj = _lanes(i, positron, tt)
    rng = np.random.default_rng(5)
    soft_ref = E.sample_soft(rng, MATS[i], tt, 2.0, uc, TCUT, positron)
    soft = np.asarray(EJ.sample_soft(jax.random.PRNGKey(1), tab, m, p, tj, jnp.full(n, 2.0), jnp.asarray(uc)))
    assert stats.ks_2samp(soft, soft_ref).pvalue > 1e-3
    u_ref, acc_ref = E.sample_hard(rng, MATS[i], tt, uc, TCUT, positron)
    u, acc = (np.asarray(x) for x in EJ.sample_hard(jax.random.PRNGKey(2), tab, m, p, tj, jnp.asarray(uc)))
    assert abs(acc.mean() - acc_ref.mean()) < 5 * np.sqrt(acc_ref.mean() * (1 - acc_ref.mean()) * 2 / n) + 1e-3
    assert stats.ks_2samp(np.log(u[acc]), np.log(u_ref[acc_ref])).pvalue > 1e-3


def test_deflect_keeps_small_angles_in_float32():
    d = jnp.tile(jnp.array([0.0, 0.0, 1.0], jnp.float32), (1000, 1))
    u = jnp.full(1000, 1e-9, jnp.float32)                    # theta ~ 4.5e-5 rad: cos rounds to 1 in float32
    out = EJ.deflect(jax.random.PRNGKey(0), d, u)
    assert out.dtype == jnp.float32
    sin = np.hypot(np.asarray(out)[:, 0], np.asarray(out)[:, 1])
    np.testing.assert_allclose(sin, np.sqrt(1e-9 * (2 - 1e-9)), rtol=1e-3)


@pytest.mark.parametrize("positron", [False, True])
def test_float32_lanes(tab, positron):
    t32 = EJ.table(MATS, TCUT, dtype=np.float32)
    m, p, t = jnp.full(T.size, 2), jnp.full(T.size, positron), jnp.asarray(T, jnp.float32)
    uc = EJ.u_cut(t32, m, p, t)
    s1 = EJ.soft_transport_xsec(t32, m, p, t, uc)
    h = EJ.hard_xsec(t32, m, p, t, uc)
    assert uc.dtype == jnp.float32 and s1.dtype == jnp.float32 and h.dtype == jnp.float32
    # below the cut (T <= tcut) the electron term must survive in float32 (no 0/0 in the largest angle)
    ref = E.soft_transport_xsec(M.POLYSTYRENE, T, np.asarray(uc, float), TCUT, positron)
    np.testing.assert_allclose(np.asarray(s1), ref, rtol=2e-4)
    np.testing.assert_allclose(np.asarray(h), E.hard_xsec(M.POLYSTYRENE, T, np.asarray(uc, float), TCUT, positron),
                               rtol=2e-4)


def test_g_has_no_float32_cancellation():
    # ln(1 + x) - x / (1 + x) cancels near the old series cutoff x = 1e-3 (CI saw 1.6e-3 relative on the cross sections)
    x = np.geomspace(1e-6, 1e3, 2001)
    g32 = np.asarray(EJ._g(jnp.asarray(x, jnp.float32)), np.float64)
    g64 = np.asarray(EJ._g(jnp.asarray(x, jnp.float64)))
    np.testing.assert_allclose(g64, E._g(x), rtol=1e-12)
    np.testing.assert_allclose(g32, E._g(x), rtol=2e-6)


@pytest.mark.parametrize("positron", [False, True])
def test_u_electron_float32_has_no_cancellation(positron):
    # 1 - cos with cos ~ 1 - 1e-6 lost up to 12 % in float32 above ~100 MeV (CI: 1.6e-3 on the soft cross section)
    T = np.geomspace(1e-3, 1e5, 241)
    ref = E.u_electron(T, TCUT, positron)
    u32 = np.asarray(EJ.u_electron(jnp.asarray(T, jnp.float32), TCUT, jnp.full(T.size, positron)), np.float64)
    u64 = np.asarray(EJ.u_electron(jnp.asarray(T, jnp.float64), TCUT, jnp.full(T.size, positron)))
    np.testing.assert_allclose(u64, ref, rtol=1e-12)
    # float32 inputs (T rounded to 6e-8) and a dozen operations: well within 1e-5; the float64 reference itself
    # cancels to ~1e-16 / u, below 3e-10 here
    np.testing.assert_allclose(u32, ref, rtol=1e-5)
