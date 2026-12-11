"""Unit tests: the JAX twin of the decay kinematics (decays_jax) against the NumPy reference (decays): the same
arithmetic on the same inputs (boost, rest-frame momentum, pi -> mu nu given its directions), the same distributions
from jax.random keys, and float32 mode in a subprocess (the device float is read at import)."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import jax.numpy as jnp                                                    # noqa: E402
from hepsimkernels import decays as D                                     # noqa: E402
from hepsimkernels import decays_jax as DJ                                # noqa: E402

jax.config.update("jax_enable_x64", True)
M = D.PDG_MASS_MEV
MPI, MMU, MK, MPI0 = M[211], M[13], M[321], M[111]


def test_boost_and_momentum_match_numpy_in_float64():
    rng = np.random.default_rng(1)
    pv = rng.normal(size=(200, 3)) * 100
    e = np.sqrt((pv ** 2).sum(1) + 50.0 ** 2)
    P = rng.normal(size=(200, 3)) * 300
    P[:5] = 0.0
    E = np.sqrt((P ** 2).sum(1) + 400.0 ** 2)
    Mv = np.full(200, 400.0)
    a = D.boost(e, pv, P, E, Mv)
    b = np.asarray(jax.jit(DJ.boost)(e, pv, P, E, Mv))
    np.testing.assert_allclose(b, a, rtol=1e-13, atol=1e-10)
    np.testing.assert_array_equal(b[:5], pv[:5])
    for args in ((MPI, MMU, 0.0), (MK, MPI, MPI0), (MK, MPI, MPI)):
        assert float(DJ.two_body_momentum(*args)) == pytest.approx(D.two_body_momentum(*args), rel=1e-15, abs=0)


def test_isotropic_distribution_and_dtype():
    n = 200_000
    a = np.asarray(jax.jit(DJ.isotropic, static_argnums=(1, 2))(jax.random.key(3), n, jnp.float64))
    assert a.dtype == np.float64
    np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1.0, rtol=1e-13)
    assert np.all(np.abs(a.mean(0)) < 5 / np.sqrt(n))
    np.testing.assert_allclose((a ** 2).mean(0), 1 / 3, atol=5 / np.sqrt(n))
    b = DJ.isotropic(jax.random.key(3), 4, jnp.float32)
    assert b.dtype == np.float32


def test_two_body_massless_matches_numpy_given_the_same_angles():
    # the device decay with the NumPy sampler's angles: cos(theta) and phi from the same uniforms
    n = 5000
    rng = np.random.default_rng(2)
    parent = rng.normal(size=(n, 3)) * 200
    kc, kp = jax.random.split(jax.random.key(5))
    mu = np.asarray(jax.jit(DJ.two_body_massless, static_argnums=(3, 4, 5, 6))(kc, kp, parent, MPI, MMU,
                                                                            jnp.float64, True)[0])
    costh = np.asarray(jax.random.uniform(kc, (n,), jnp.float64, -1.0, 1.0))
    phi = np.asarray(jax.random.uniform(kp, (n,), jnp.float64, 0.0, 2 * np.pi))

    class Replay:
        def __init__(self):
            self.k = 0

        def uniform(self, lo, hi, size):
            self.k += 1
            return costh if self.k == 1 else phi
    ref, _ = D.two_body_massless(Replay(), parent, MPI, MMU)
    np.testing.assert_allclose(mu, ref, rtol=1e-13, atol=1e-10)
    # without the partner, the daughter is the same (eager: XLA may fuse differently, so to rounding)
    only = np.asarray(DJ.two_body_massless(kc, kp, parent, MPI, MMU, jnp.float64))
    np.testing.assert_allclose(only, mu, rtol=1e-13, atol=1e-10)


def test_two_body_massless_distribution_in_flight():
    n = 200_000
    p = jnp.zeros((n, 3)).at[:, 2].set(300.0)
    kc, kp = jax.random.split(jax.random.key(7))
    mu, nu = DJ.two_body_massless(kc, kp, p, MPI, MMU, jnp.float64, partner=True)
    mu, nu = np.asarray(mu), np.asarray(nu)
    np.testing.assert_allclose(mu + nu, np.asarray(p), atol=1e-9)
    ref, _ = D.two_body_massless(np.random.default_rng(7), np.asarray(p), MPI, MMU)
    e = np.hypot(np.linalg.norm(mu, axis=1), MMU)
    er = np.hypot(np.linalg.norm(ref, axis=1), MMU)
    assert abs(e.mean() - er.mean()) < 5 * np.sqrt(e.var() / n + er.var() / n)
    assert abs(e.std() - er.std()) < 0.02 * er.std()


def test_default_dtype_follows_the_momenta():
    # dtype=None outside a precision.jit kernel: the draws follow p, so eager and plain-jit callers mix no dtypes
    kc, kp = jax.random.split(jax.random.key(2))
    p32 = jnp.ones((5, 3), jnp.float32)
    assert DJ.two_body_massless(kc, kp, p32, MPI, MMU).dtype == np.float32
    assert jax.jit(DJ.two_body_massless, static_argnums=(3, 4))(kc, kp, p32, MPI, MMU).dtype == np.float32
    assert DJ.two_body_massless(kc, kp, jnp.ones((5, 3), jnp.float64), MPI, MMU).dtype == np.float64


FLOAT32 = r'''
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from hepsimkernels import precision as dprec, decays as D, decays_jax as DJ
assert dprec.SINGLE
M = D.PDG_MASS_MEV

@dprec.jit
def k(key, p):
    kc, kp, ki = jax.random.split(key, 3)
    mu, nu = DJ.two_body_massless(kc, kp, p, M[211], M[13], partner=True)
    return mu, nu, DJ.isotropic(ki, p.shape[0])

n = 200_000
p = np.zeros((n, 3)); p[:, 2] = 300.0
mu, nu, iso = k(jax.random.key(11), p)
assert mu.dtype == np.float32 and nu.dtype == np.float32 and iso.dtype == np.float32
iso64 = DJ.isotropic(jax.random.key(1), 3, jnp.float64)
assert iso64.dtype == np.float64                           # an explicit dtype is kept
kc, kp = jax.random.split(jax.random.key(3))               # outside a dprec.jit kernel the draws follow p
assert DJ.two_body_massless(kc, kp, jnp.ones((4, 3), jnp.float64), M[211], M[13]).dtype == np.float64
assert DJ.two_body_massless(kc, kp, jnp.ones((4, 3), jnp.float32), M[211], M[13]).dtype == np.float32
np.savez(OUT, mu=np.asarray(mu, float), nu=np.asarray(nu, float), iso=np.asarray(iso, float))
print("ok")
'''


def test_float32_mode(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "HEPSIMK_DEVICE_FLOAT"}
    env["PYTHONPATH"] = str(ROOT)
    out = tmp_path / "f32.npz"
    r = subprocess.run([sys.executable, "-c", f"OUT = {str(out)!r}\n" + FLOAT32], env=env, capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]
    a = np.load(out)
    n = a["mu"].shape[0]
    np.testing.assert_allclose(a["mu"] + a["nu"], np.tile([0.0, 0.0, 300.0], (n, 1)), atol=1e-3)
    e = np.hypot(np.linalg.norm(a["mu"], axis=1), MMU)
    ref, _ = D.two_body_massless(np.random.default_rng(11), np.tile([0.0, 0.0, 300.0], (n, 1)), MPI, MMU)
    er = np.hypot(np.linalg.norm(ref, axis=1), MMU)
    assert abs(e.mean() - er.mean()) < 5 * np.sqrt(e.var() / n + er.var() / n) + 1e-4 * er.mean()
    np.testing.assert_allclose(np.linalg.norm(a["iso"], axis=1), 1.0, rtol=1e-6)
    assert np.all(np.abs(a["iso"].mean(0)) < 5 / np.sqrt(n))
