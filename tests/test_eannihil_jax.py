"""Unit tests: the JAX twin of eannihil against the NumPy reference: the cross section, the kinematics given the same
centre-of-mass direction (float64), conservation in float32 and float64, and the sampled spectra (KS)."""
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
from scipy import stats                                                    # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import jax.numpy as jnp                                                    # noqa: E402

jax.config.update("jax_enable_x64", True)                                  # as the library: float dtypes are explicit
from hepsimkernels import eannihil as A                                    # noqa: E402
from hepsimkernels import eannihil_jax as AJ                               # noqa: E402
from hepsimkernels.eloss import ME                                         # noqa: E402

N = 20000


def _dirs(rng, n):
    d = rng.normal(size=(n, 3))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def test_xsec_matches_the_reference():
    T = np.geomspace(1e-3, 1e5, 400)
    got = np.asarray(AJ.xsec_per_electron(jnp.asarray(T, jnp.float64)))
    np.testing.assert_allclose(got, A.xsec_per_electron(T), rtol=1e-12)


def test_kinematics_match_the_reference_given_the_same_draws():
    rng = np.random.default_rng(3)
    T = 10 ** rng.uniform(-2, 4, 2000)
    d = _dirs(rng, T.size)
    e_ref, dir_ref = A.in_flight(np.random.default_rng(7), T, d)     # its draws: cos from random(n), phi from random(n)
    u = np.random.default_rng(7)
    u1, u2 = u.random(T.size), u.random(T.size)
    f = lambda a: jnp.asarray(a, jnp.float64)                              # noqa: E731
    e, dirs = AJ.in_flight_from(f(T), f(d), AJ.isotropic(f(u1), f(u2)))
    np.testing.assert_allclose(np.asarray(e), e_ref, rtol=1e-10)
    np.testing.assert_allclose(np.asarray(dirs), dir_ref, atol=1e-10)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_energy_and_momentum_are_conserved(dtype):
    rng = np.random.default_rng(5)
    T = 10 ** rng.uniform(-2, 4, N)
    d = _dirs(rng, N)
    e, dirs = AJ.in_flight(jax.random.PRNGKey(0), jnp.asarray(T, dtype), jnp.asarray(d, dtype))
    assert e.dtype == dtype and dirs.dtype == dtype
    e, dirs = np.asarray(e, np.float64), np.asarray(dirs, np.float64)
    rtol = 1e-12 if dtype == jnp.float64 else 3e-6
    np.testing.assert_allclose(e.sum(1), T + 2 * ME, rtol=rtol)
    p = np.sqrt(T * (T + 2 * ME))[:, None] * d
    k = e[:, :, None] * dirs
    # momentum residual in units of the total energy (an array atol breaks assert_allclose in NumPy 2.5)
    res = np.abs(k.sum(1) - p) / (T + 2 * ME)[:, None]
    assert res.max() <= rtol * 10, f"max momentum residual {res.max():.3g} of the total energy"
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=2), 1.0, atol=rtol * 10)


@pytest.mark.parametrize("T0", [0.1, 10.0, 1000.0])
def test_spectra_match_the_reference(T0):
    rng = np.random.default_rng(11)
    d = np.tile([0.0, 0.0, 1.0], (N, 1))
    e_ref, dir_ref = A.in_flight(rng, np.full(N, T0), d)
    e, dirs = AJ.in_flight(jax.random.PRNGKey(4), jnp.full(N, T0, jnp.float64), jnp.asarray(d, jnp.float64))
    assert stats.ks_2samp(np.asarray(e)[:, 0], e_ref[:, 0]).pvalue > 1e-3
    assert stats.ks_2samp(np.asarray(dirs)[:, 0, 2], dir_ref[:, 0, 2]).pvalue > 1e-3


def test_at_rest_back_to_back():
    e, dirs = AJ.at_rest(jax.random.PRNGKey(1), 1000, jnp.float64)
    np.testing.assert_allclose(np.asarray(e), ME)
    np.testing.assert_allclose(np.asarray(dirs)[:, 0] + np.asarray(dirs)[:, 1], 0.0, atol=1e-15)
    assert abs(np.asarray(dirs)[:, 0, 2].mean()) < 0.1
