"""Unit tests: G4UniversalFluctuation's one-level Glandz sampler (EM option 0) for e+-, the JAX twin against the
NumPy transcription (same distributions), the mean kept, Geant4's pass-through cases, float32."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hepsimkernels import materials as M                                   # noqa: E402
from hepsimkernels import ufluct as U                                      # noqa: E402

jax = pytest.importorskip("jax")
from scipy import stats                                                    # noqa: E402
import jax.numpy as jnp                                                    # noqa: E402

jax.config.update("jax_enable_x64", True)
from hepsimkernels import eloss_jax                                        # noqa: E402
from hepsimkernels import ufluct_jax as UJ                                 # noqa: E402

# (mean loss MeV, cut MeV) in aluminium: steps of 0.1-4 mm at about 0.4 MeV/mm restricted loss under a 0.2 MeV delta
# cut; a low-energy electron whose Tmax sets the cut; a tiny loss in the Poisson-only regime
CASES = [(0.04, 0.2), (0.2, 0.2), (0.8, 0.2), (1.6, 0.2), (0.3, 0.05), (2e-4, 0.2)]


@pytest.fixture(scope="module")
def al():
    c = eloss_jax.consts(M.ALUMINIUM)
    return float(c.I), float(c.e0)


def test_constants_are_geant4s():
    assert (U.RATE, U.FW, U.A0, U.NMAXCONT, U.MINLOSS) == (0.56, 4.0, 42.0, 8.0, 10e-6)


@pytest.mark.parametrize("mean,cut", CASES)
def test_jax_matches_the_transcription(al, mean, cut):
    I, e0 = al
    ref = U.sample_universal(np.random.default_rng(7), np.full(100000, mean), cut, I, e0)
    m = jnp.full((400000,), mean, jnp.float64)
    got = np.asarray(UJ.sample_universal(jax.random.PRNGKey(3), m, jnp.full_like(m, cut), I, e0))
    assert np.all(np.isfinite(got)) and got.min() >= 0.0
    for x in (got, ref):            # unbiased by construction: the mean within 5 standard errors
        assert abs(x.mean() - mean) < 5 * x.std() / np.sqrt(x.size), (x.mean(), mean)
    assert stats.ks_2samp(got, ref).pvalue > 1e-3          # the same distribution (not the same draws)


def test_pass_through_below_thresholds(al):
    I, e0 = al
    m = jnp.array([5e-6, 0.1, 0.1], jnp.float64)
    c = jnp.array([0.2, 0.5 * e0, e0], jnp.float64)
    out = np.asarray(UJ.sample_universal(jax.random.PRNGKey(0), m, c, I, e0))
    assert np.array_equal(out, np.asarray(m))
    assert np.array_equal(U.sample_universal(np.random.default_rng(0), np.asarray(m), np.asarray(c), I, e0), np.asarray(m))


def test_ion_split_closed_form_matches_geant4s(al):
    a3 = np.geomspace(8.5, 1e6, 50)
    w1 = np.geomspace(1.0001, 1e5, 50)
    alfa, _, namean, p3 = U.ion_split(a3, w1)
    np.testing.assert_allclose(namean, a3 * w1 * (alfa - 1.0) / ((w1 - 1.0) * alfa), rtol=1e-8)
    np.testing.assert_allclose(p3, a3 - namean, rtol=0, atol=1e-9 * a3.max())     # a3 - namean cancels: atol in a3


def test_float32(al):
    I, e0 = al
    m = jnp.full((100000,), 0.8, jnp.float32)
    out = UJ.sample_universal(jax.random.PRNGKey(1), m, jnp.full_like(m, 0.2), jnp.float32(I), jnp.float32(e0))
    assert out.dtype == jnp.float32 and abs(float(out.mean()) / 0.8 - 1) < 0.01
    # float64 inputs with a float32 mean: computed in float32
    out = UJ.sample_universal(jax.random.PRNGKey(1), m, jnp.full(m.shape, 0.2, jnp.float64), np.float64(I), np.float64(e0))
    assert out.dtype == jnp.float32
