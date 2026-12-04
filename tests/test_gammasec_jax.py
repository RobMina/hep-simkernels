"""Unit tests: the JAX twin of gammasec against the NumPy reference (same distributions), float64 in process, float32
in a subprocess (the device float is read at import)."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
from scipy import stats                                                    # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import jax.numpy as jnp                                                    # noqa: E402
from hepsimkernels import gammasec as G                                    # noqa: E402
from hepsimkernels import gammasec_jax as GJ                               # noqa: E402
from hepsimkernels import materials as M                                   # noqa: E402

MATS = [M.ALUMINIUM, M.COPPER, M.STAINLESS_STEEL]


@pytest.fixture(scope="module")
def tab():
    return GJ.table(MATS)


def _ks(a, b):
    return stats.ks_2samp(np.asarray(a), np.asarray(b)).pvalue


def test_rates_match_the_reference(tab):
    eg = np.geomspace(5.0, 5e7, 500)
    for i, m in enumerate(MATS):
        r = np.asarray(GJ.rates(tab, jnp.asarray(eg), jnp.full(eg.size, i)))
        ref = np.stack([G.conv_rate_per_mm(m, eg), G.compton_rate_per_mm(m, eg)], -1)
        np.testing.assert_allclose(r, ref, rtol=3e-3)


@pytest.mark.parametrize("i,eg", [(0, 100.0), (1, 1e3), (2, 3e5)])
def test_conversion_distribution(tab, i, eg):
    n = 80_000
    d = jax.jit(GJ.sample_conv)(jax.random.PRNGKey(1), tab, jnp.full(n, eg), jnp.full(n, i))
    r = G.sample_conv(np.random.default_rng(1), MATS[i], np.full(n, eg))
    assert not bool(d["open"].any())
    for k in ("ke_minus", "ke_plus"):
        assert _ks(d[k], r[k]) > 1e-3, k
    for k in ("dir_minus", "dir_plus"):
        assert _ks(np.asarray(d[k])[:, 2], r[k][:, 2]) > 1e-3, k
    np.testing.assert_allclose(np.asarray(d["ke_minus"] + d["ke_plus"]) + 2 * G.ME, eg, rtol=1e-12)
    for zz in np.unique(r["Z"]):
        a, b = np.mean(np.asarray(d["Z"]) == zz), np.mean(r["Z"] == zz)
        assert abs(a - b) < 5 * np.sqrt(b * (1 - b) * 2 / n) + 1e-4


@pytest.mark.parametrize("eg", [30.0, 1e3])
def test_compton_distribution(eg):
    n = 100_000
    d = jax.jit(GJ.sample_compton)(jax.random.PRNGKey(2), jnp.full(n, eg))
    r = G.sample_compton(np.random.default_rng(2), np.full(n, eg))
    assert not bool(d["open"].any())
    assert _ks(d["e_gamma"], r["e_gamma"]) > 1e-3
    assert _ks(np.asarray(d["dir_e"])[:, 2], r["dir_e"][:, 2]) > 1e-3


def test_tsai_matches_the_reference():
    n = 100_000
    c, op = GJ.tsai_cost(jax.random.PRNGKey(3), jnp.full(n, 50.0))
    assert not bool(op.any())
    assert _ks(c, G.tsai_cost(np.random.default_rng(3), np.full(n, 50.0))) > 1e-3


FLOAT32 = r'''
import numpy as np, jax, jax.numpy as jnp
from hepsimkernels import precision as dprec, materials as M, gammasec_jax as GJ
assert dprec.SINGLE
tab = GJ.table([M.COPPER])
n = 100_000
f32 = lambda a: jnp.asarray(a, jnp.float32)
r = GJ.rates(tab, f32(np.geomspace(5.0, 1e7, 200)), jnp.zeros(200, int))
d = jax.jit(GJ.sample_conv)(jax.random.PRNGKey(1), tab, f32(np.full(n, 1e3)), jnp.zeros(n, int))
c = jax.jit(GJ.sample_compton)(jax.random.PRNGKey(2), f32(np.full(n, 1e3)))
for a in (r, d["ke_minus"], d["dir_plus"], c["e_gamma"], c["dir_e"]):
    assert a.dtype == np.float32, a.dtype
assert not bool(d["open"].any()) and not bool(c["open"].any())
assert bool(jnp.all(jnp.isfinite(c["dir_e"]))) and bool(jnp.all(jnp.isfinite(d["dir_minus"])))
np.savez(OUT, r=np.asarray(r), em=np.asarray(d["ke_minus"]), eg=np.asarray(c["e_gamma"]))
print("ok")
'''


def test_float32_mode_matches_float64(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "HEPSIMK_DEVICE_FLOAT"}
    env["PYTHONPATH"] = str(ROOT)
    out = tmp_path / "f32.npz"
    r = subprocess.run([sys.executable, "-c", f"OUT = {str(out)!r}\n" + FLOAT32], env=env, capture_output=True,
                       text=True, timeout=900)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]
    a = np.load(out)
    eg = np.geomspace(5.0, 1e7, 200)
    ref = np.stack([G.conv_rate_per_mm(M.COPPER, eg), G.compton_rate_per_mm(M.COPPER, eg)], -1)
    np.testing.assert_allclose(a["r"], ref, rtol=5e-3)
    n = a["em"].size
    assert _ks(a["em"], G.sample_conv(np.random.default_rng(1), M.COPPER, np.full(n, 1e3))["ke_minus"]) > 1e-3
    assert _ks(a["eg"], G.sample_compton(np.random.default_rng(2), np.full(n, 1e3))["e_gamma"]) > 1e-3
