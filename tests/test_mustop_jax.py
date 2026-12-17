"""Unit tests: the JAX twin of mustop against the NumPy reference: the same distributions (two-sample tests) for the
mu+ positron energy, the mu- nucleus, decay fraction, time and decay-electron energy, in float64 in process and in
float32 in a subprocess (the device float is read at import)."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

jax = pytest.importorskip("jax")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hepsimkernels import materials as M      # noqa: E402
from hepsimkernels import mustop as S         # noqa: E402
from hepsimkernels import mustop_jax as SJ    # noqa: E402

jax.config.update("jax_enable_x64", True)
N = 100_000


def _ks(a, b):
    return stats.ks_2samp(np.asarray(a), np.asarray(b)).pvalue


def test_mu_plus_matches_numpy():
    t, T, d, ok = jax.jit(SJ.mu_plus_decay, static_argnums=1)(jax.random.key(1), N)
    assert bool(ok.all())
    tr, Tr, dr = S.mu_plus_decay(np.random.default_rng(1), N)
    assert _ks(T, Tr) > 1e-3 and _ks(t, tr) > 1e-3
    assert np.asarray(T).max() <= S.EMAX * (1 + 1e-12)
    np.testing.assert_allclose(np.linalg.norm(np.asarray(d), axis=1), 1, rtol=1e-12)


def test_bound_electron_matches_numpy():
    K = float(S.k_level_energy(13))
    T, d, ok = jax.jit(SJ.bound_electron)(jax.random.key(2), jax.numpy.full(N, K))
    assert bool(ok.all())
    Tr, _ = S.bound_electron(np.random.default_rng(2), np.full(N, K))
    assert _ks(T, Tr) > 1e-3


@pytest.mark.parametrize("mat", [M.ALUMINIUM, M.POLYSTYRENE, M.TUNGSTEN, M.LEAD], ids=["al", "ps", "w", "pb"])
def test_mu_minus_matches_numpy(mat):
    tab = SJ.nucleus_tables(mat)
    r = jax.jit(SJ.mu_minus_at_rest, static_argnums=2)(jax.random.key(3), tab, N)
    assert bool(r.accepted.all())
    rr = S.mu_minus_at_rest(np.random.default_rng(3), mat, N)
    for z in np.unique(rr.Z):
        a, b = (np.asarray(r.Z) == z).mean(), (rr.Z == z).mean()
        assert abs(a - b) < 5 * np.sqrt(b * (1 - b) * 2 / N) + 1e-12
    fa, fb = float(np.asarray(r.decayed).mean()), float(rr.decayed.mean())
    assert abs(fa - fb) < 5 * np.sqrt(fb * (1 - fb) * 2 / N) + 1e-12
    assert _ks(r.time, rr.time) > 1e-3
    assert _ks(np.asarray(r.T)[np.asarray(r.decayed)], rr.T[rr.decayed]) > 1e-3


FLOAT32 = """
import numpy as np, jax
from hepsimkernels import materials as M, mustop as S, mustop_jax as SJ
t, T, d, ok = SJ.mu_plus_decay(jax.random.key(4), 50000)
assert T.dtype == np.float32 and t.dtype == np.float32 and bool(ok.all())
r = SJ.mu_minus_at_rest(jax.random.key(5), SJ.nucleus_tables(M.ALUMINIUM), 50000)
assert r.T.dtype == np.float32 and r.time.dtype == np.float32 and bool(r.accepted.all())
np.savez(OUT, T=np.asarray(T), Tm=np.asarray(r.T), dec=np.asarray(r.decayed), tm=np.asarray(r.time))
print("ok")
"""


def test_float32_mode(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "HEPSIMK_DEVICE_FLOAT"}
    env["PYTHONPATH"] = str(ROOT)
    out = tmp_path / "f32.npz"
    r = subprocess.run([sys.executable, "-c", f"OUT = {str(out)!r}\n" + FLOAT32], env=env, capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]
    a = np.load(out)
    _, Tr, _ = S.mu_plus_decay(np.random.default_rng(4), 50000)
    assert _ks(a["T"], Tr) > 1e-3
    rr = S.mu_minus_at_rest(np.random.default_rng(5), M.ALUMINIUM, 50000)
    assert _ks(a["Tm"][a["dec"]], rr.T[rr.decayed]) > 1e-3
    assert _ks(a["tm"], rr.time) > 1e-3
