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


# ---------------------------------------------------------------- decays at rest and in flight with massive daughters
META = 547.862
CHANNELS = {321: ((0.6, (211, 111)), (0.4, (211, 111, 111))),
            221: ((0.4, (22, 22)), (0.33, (111, 111, 111)), (0.27, (211, -211, 111)))}
MASSES = {321: MK, 211: MPI, 111: MPI0, 22: 0.0, 221: META}   # positive codes only: conjugates share them


def _energy(pv, m):
    return np.sqrt((np.asarray(pv) ** 2).sum(-1) + m ** 2)


def _chi2ndf(a, b, edges):
    ha, _ = np.histogram(a, edges)
    hb, _ = np.histogram(b, edges)
    use = ha + hb > 0
    return float((((ha - hb) ** 2)[use] / (ha + hb)[use]).sum() / use.sum())


def test_two_body_and_three_body_at_rest_conserve_four_momentum():
    two = np.asarray(DJ.two_body(jax.random.key(1), MK, MPI, MPI0, 1000, jnp.float64))
    np.testing.assert_allclose(two.sum(1), 0.0, atol=1e-10)
    np.testing.assert_allclose(_energy(two[:, 0], MPI) + _energy(two[:, 1], MPI0), MK, rtol=1e-13)
    ms = (MPI, MPI0, MPI0)
    three, acc = DJ.three_body(jax.random.key(2), MK, ms, 20_000, jnp.float64)
    three = np.asarray(three)
    assert bool(np.all(acc))
    np.testing.assert_allclose(three.sum(1), 0.0, atol=1e-9)
    e = sum(_energy(three[:, j], ms[j]) for j in range(3))
    np.testing.assert_allclose(e, MK, rtol=1e-12)
    with pytest.raises(ValueError):
        DJ.three_body(jax.random.key(0), 300.0, (MPI, MPI, MPI), 4, jnp.float64)
    with pytest.raises(ValueError):
        DJ.three_body(jax.random.key(0), MK, ms, 4, jnp.float64, phase_space="nope")


@pytest.mark.parametrize("phase_space", ["flat", "legacy_m12sq"])
def test_three_body_dalitz_plot_matches_numpy(phase_space):
    n = 200_000
    ms = (MPI0, MPI0, MPI0)
    a, acc = DJ.three_body(jax.random.key(4), META, ms, n, jnp.float64, phase_space)
    a = np.asarray(a)
    assert bool(np.all(acc))
    b = D.three_body(META, ms, n, np.random.default_rng(4), phase_space)

    def msq(x, i, j):
        e = _energy(x[:, i], ms[i]) + _energy(x[:, j], ms[j])
        return e ** 2 - ((x[:, i] + x[:, j]) ** 2).sum(1)

    for i, j in ((0, 1), (1, 2)):
        lo, hi = (2 * MPI0) ** 2, (META - MPI0) ** 2
        assert _chi2ndf(msq(a, i, j), msq(b, i, j), np.linspace(lo, hi, 41)) < 2.1


def test_three_body_reports_lanes_out_of_rounds():
    _, acc = DJ.three_body(jax.random.key(5), MK, (MPI, MPI0, MPI0), 20_000, jnp.float64, rounds=1)
    frac = float(np.mean(acc))
    assert 0.2 < frac < 0.95                     # one candidate per lane: the acceptance efficiency


def _parents(n, rng):
    codes = rng.choice(np.array([321, -321, 221, 0, 2212]), n, p=[0.35, 0.25, 0.3, 0.05, 0.05])
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    p = rng.uniform(100.0, 5000.0, n)
    return codes, u, p


def test_decay_in_flight_channels_charges_and_conservation():
    n = 100_000
    codes, u, p = _parents(n, np.random.default_rng(6))
    out = jax.jit(lambda k, c, u_, p_: DJ.decay(k, c, u_, p_, CHANNELS, MASSES, dtype=jnp.float64))(
        jax.random.key(6), codes, u, p)
    pdg, pv, valid, acc = (np.asarray(out[k]) for k in ("pdg", "pvec", "valid", "accepted"))
    assert pdg.shape == (n, 3) and pv.shape == (n, 3, 3)
    assert bool(np.all(acc))
    dead = (codes == 0) | (codes == 2212)
    assert not valid[dead].any()
    m = np.vectorize(lambda c: MASSES.get(abs(int(c)), 0.0))(pdg)
    live = ~dead
    P = u * p[:, None]
    np.testing.assert_allclose(np.where(valid[..., None], pv, 0.0).sum(1)[live], P[live], rtol=1e-9, atol=1e-7)
    mp = np.vectorize(lambda c: MASSES.get(abs(int(c)), 0.0))(codes)
    e = np.where(valid, np.sqrt((pv ** 2).sum(-1) + m ** 2), 0.0).sum(1)
    np.testing.assert_allclose(e[live], np.hypot(p, mp)[live], rtol=1e-10)
    kp, km = codes == 321, codes == -321
    assert np.all(pdg[kp, 0] == 211) and np.all(pdg[km, 0] == -211) and np.all(pdg[kp | km, 1] == 111)
    three = valid[:, 2]
    for sel, br in ((kp | km, 0.4), (codes == 221, 0.33 + 0.27)):
        f = three[sel].mean()
        assert abs(f - br) < 5 * np.sqrt(br * (1 - br) / sel.sum())
    eta = codes == 221
    gg = eta & (pdg[:, 0] == 22)
    assert abs(gg.sum() / eta.sum() - 0.4) < 5 * np.sqrt(0.24 / eta.sum())
    assert np.all(pdg[gg, 2] == 0) and not valid[gg, 2].any()


def test_decay_lab_spectrum_matches_numpy():
    n = 100_000
    rng = np.random.default_rng(8)
    codes = np.full(n, 321)
    u = np.tile([0.0, 0.0, 1.0], (n, 1))
    p = np.full(n, 2000.0)
    ch = {321: ((1.0, (211, 111, 111)),)}
    out = DJ.decay(jax.random.key(8), codes, u, p, ch, MASSES, dtype=jnp.float64)
    a = _energy(np.asarray(out["pvec"])[:, 0], MPI)
    ref = D.decay(rng, codes, u, p, ch, MASSES)
    b = _energy(ref["pvec"][ref["pdg"] == 211], MPI)
    assert _chi2ndf(a, b, np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), 41)) < 2.1


def test_decay_gradient_is_momentum_conservation():
    # summed daughter momentum is the parent's: d(sum p_z)/d|p| = u_z exactly, per lane
    n = 64
    rng = np.random.default_rng(9)
    codes = np.where(rng.random(n) < 0.5, 321, 221)
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    p = rng.uniform(200.0, 3000.0, n)

    def f(p_):
        out = DJ.decay(jax.random.key(9), codes, u, p_, CHANNELS, MASSES, dtype=jnp.float64)
        return jnp.sum(jnp.where(out["valid"], out["pvec"][..., 2], 0.0))

    g = np.asarray(jax.grad(f)(jnp.asarray(p)))
    np.testing.assert_allclose(g, u[:, 2], rtol=1e-9, atol=1e-11)
    # padding lanes (pdg 0) and parents at rest keep every gradient finite (no 0/0 in the masked boosts)
    c2, p2 = codes.copy(), p.copy()
    c2[:4], p2[4:8] = 0, 0.0

    def f2(p_):
        out = DJ.decay(jax.random.key(9), c2, u, p_, CHANNELS, MASSES, dtype=jnp.float64)
        return jnp.sum(jnp.where(out["valid"], out["pvec"][..., 2], 0.0))

    g2 = np.asarray(jax.grad(f2)(jnp.asarray(p2)))
    assert np.all(np.isfinite(g2))
    np.testing.assert_allclose(g2[4:], u[4:, 2], rtol=1e-9, atol=1e-11)
    assert np.all(g2[:4] == 0.0)


FLOAT32_DECAY = r'''
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from hepsimkernels import precision as dprec, decays as D, decays_jax as DJ
assert dprec.SINGLE
M = D.PDG_MASS_MEV
ch = {321: ((0.6, (211, 111)), (0.4, (211, 111, 111)))}
ms = {321: M[321], 211: M[211], -211: M[211], 111: M[111]}

@dprec.jit
def k(key, c, u, p):
    return DJ.decay(key, c, u, p, ch, ms)

n = 50_000
c = np.full(n, 321); u = np.tile([0.0, 0.0, 1.0], (n, 1)); p = np.full(n, 2000.0)
out = k(jax.random.key(3), c, u, p)
assert out["pvec"].dtype == np.float32, out["pvec"].dtype
assert bool(np.all(out["accepted"]))
s = np.where(np.asarray(out["valid"])[..., None], np.asarray(out["pvec"], float), 0.0).sum(1)
np.testing.assert_allclose(s, np.tile([0.0, 0.0, 2000.0], (n, 1)), atol=0.05)
print("ok")
'''


def test_decay_float32_mode():
    env = {k: v for k, v in os.environ.items() if k != "HEPSIMK_DEVICE_FLOAT"}
    env["PYTHONPATH"] = str(ROOT)
    r = subprocess.run([sys.executable, "-c", FLOAT32_DECAY], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]
