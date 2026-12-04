"""Unit tests: the JAX twin of the option-4 conversion (G4BetheHeitler5DModel) against the NumPy reference, float64 in
process, float32 in a subprocess (the device float is read at import)."""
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
from hepsimkernels.eloss import ME                                         # noqa: E402

MATS = [M.ALUMINIUM, M.COPPER, M.MYLAR]
AL = 26.981538


@pytest.fixture(scope="module")
def tab():
    return GJ.table(MATS)


def _ks(a, b):
    return stats.ks_2samp(np.asarray(a, float), np.asarray(b, float)).pvalue


def _theta(d):
    d = np.asarray(d, float)
    return np.arctan2(np.hypot(d[:, 0], d[:, 1]), d[:, 2])


def _reference_events(eg, Z, triplet, n, seed):
    rng = np.random.default_rng(seed)
    t = G.bh5d_trial(rng.random((6, n)), np.full(n, eg), Z, np.full(n, G.target_mass(Z, AL)), np.full(n, triplet))
    rec = np.stack(t["rec"][:3], -1)
    return t, np.stack(t["lp"][:3], -1), np.stack(t["lm"][:3], -1), rec


def _stable_dcs(dt, eg, Z, triplet, pp, pm, rec):
    n = pp.shape[0]
    f = lambda a: jnp.asarray(a, dt)                                       # noqa: E731
    return np.asarray(GJ.bh5d_dcs(f(np.full(n, eg)), f(float(Z)), jnp.full(n, triplet), f(pp), f(pm), f(rec[:, :2]),
                                  f(np.linalg.norm(rec, axis=1))), float)


@pytest.mark.parametrize("triplet", [False, True])
@pytest.mark.parametrize("eg", [10.0, 100.0, 1e3])
def test_stable_dcs_equals_geant4_expression(eg, triplet):
    """The cancellation-free DCS of the twin against Geant4's expression on the reference's own proposals: the
    pdf-weighted 99 % of relative differences."""
    t, pp, pm, rec = _reference_events(eg, 13, triplet, 100_000, 1)
    lit = G.bh5d_dcs(np.full(pp.shape[0], eg), 13, np.full(pp.shape[0], triplet), t["lp"], t["lm"], t["rec"])
    st = _stable_dcs(jnp.float64, eg, 13, triplet, pp, pm, rec)
    rel = np.abs(st / lit - 1)
    w = np.abs(t["pdf"])
    o = np.argsort(rel)
    # the bound is Geant4's own float64 rounding: it reaches 1e-5 for triplets at 1 GeV (the twin's float32 stays at
    # the same level, see the float32 test)
    assert rel[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), 0.99)] < (5e-5 if triplet else 1e-6)


@pytest.mark.parametrize("i,eg", [(0, 50.0), (0, 1e3), (1, 200.0), (2, 5e3), (0, 3.0)])
def test_conversion_distribution(tab, i, eg):
    n = 50_000
    f = jax.jit(lambda k, e, m: GJ.sample_conv(k, tab, e, m, model="option4"))
    d = f(jax.random.PRNGKey(1), jnp.full(n, eg), jnp.full(n, i))
    r = G.sample_conv(np.random.default_rng(1), MATS[i], np.full(n, eg), model="option4")
    assert not bool(d["open"].any())
    np.testing.assert_allclose(np.asarray(d["ke_minus"] + d["ke_plus"] + d["ke_recoil"]) + 2 * ME, eg, rtol=1e-9)
    for k in ("ke_minus", "ke_plus"):
        assert _ks(d[k], r[k]) > 1e-3, k
    for k in ("dir_minus", "dir_plus"):
        assert _ks(_theta(d[k]), _theta(r[k])) > 1e-3, k
    for k in ("omc_minus", "omc_plus"):
        assert _ks(d[k], r[k]) > 1e-3, k
    np.testing.assert_allclose(np.asarray(d["omc_minus"]), 1.0 - np.asarray(d["dir_minus"])[:, 2], atol=1e-12)
    tr = np.asarray(d["triplet"])
    assert abs(tr.mean() - r["triplet"].mean()) < 5 * np.sqrt(r["triplet"].mean() * 2 / n) + 1e-4
    assert _ks(np.asarray(d["ke_recoil"])[~tr], r["ke_recoil"][~r["triplet"]]) > 1e-3
    if tr.sum() > 1000:
        assert _ks(np.asarray(d["ke_recoil"])[tr], r["ke_recoil"][r["triplet"]]) > 1e-3
    for zz in np.unique(r["Z"]):
        a, b = np.mean(np.asarray(d["Z"]) == zz), np.mean(r["Z"] == zz)
        assert abs(a - b) < 5 * np.sqrt(b * (1 - b) * 2 / n) + 1e-4


def test_without_the_geant4_113_cut(tab):
    n = 60_000
    d = GJ.sample_conv(jax.random.PRNGKey(6), tab, jnp.full(n, 1e3), jnp.zeros(n, int), model="option4",
                       explowlim_cut=False)
    r = G.sample_conv(np.random.default_rng(6), M.ALUMINIUM, np.full(n, 1e3), model="option4", explowlim_cut=False)
    assert not bool(d["open"].any())
    assert _ks(d["ke_minus"], r["ke_minus"]) > 1e-3
    assert _ks(_theta(d["dir_minus"]), _theta(r["dir_minus"])) > 1e-3
    tr = np.asarray(d["triplet"])
    assert _ks(np.asarray(d["ke_recoil"])[~tr], r["ke_recoil"][~r["triplet"]]) > 1e-3


def test_option0_unchanged_by_the_model_argument(tab):
    n = 1000
    a = GJ.sample_conv(jax.random.PRNGKey(4), tab, jnp.full(n, 300.0), jnp.zeros(n, int))
    b = GJ.sample_conv(jax.random.PRNGKey(4), tab, jnp.full(n, 300.0), jnp.zeros(n, int), model="option0")
    for k in a:
        np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]))


def test_photon_direction_is_followed(tab):
    n = 20_000
    rng = np.random.default_rng(5)
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    d = GJ.sample_conv(jax.random.PRNGKey(5), tab, jnp.full(n, 200.0), jnp.zeros(n, int), jnp.asarray(u),
                       model="option4")
    r = G.sample_conv(rng, M.ALUMINIUM, np.full(n, 200.0), model="option4")
    cd = np.arccos(np.clip(np.sum(np.asarray(d["dir_minus"]) * u, 1), -1, 1))
    assert _ks(cd, _theta(r["dir_minus"])) > 1e-3


FLOAT32 = r'''
import numpy as np, jax, jax.numpy as jnp
from hepsimkernels import precision as dprec, materials as M, gammasec as G, gammasec_jax as GJ
assert dprec.SINGLE
tab = GJ.table([M.ALUMINIUM])
n = 100_000
f32 = lambda a: jnp.asarray(a, jnp.float32)
out = {}
for eg in (50.0, 1e3):
    d = jax.jit(lambda k, e, m: GJ.sample_conv(k, tab, e, m, model="option4"))(jax.random.PRNGKey(1), f32(np.full(n, eg)),
                                                                              jnp.zeros(n, int))
    for k in ("ke_minus", "ke_plus", "ke_recoil", "dir_minus", "dir_plus", "dir_recoil", "omc_minus", "omc_plus"):
        assert d[k].dtype == np.float32, (k, d[k].dtype)
        assert bool(jnp.all(jnp.isfinite(d[k]))), k
    assert not bool(d["open"].any())
    for k in ("ke_minus", "ke_recoil", "dir_minus", "omc_minus", "triplet"):
        out[f"{k}_{eg:g}"] = np.asarray(d[k])
# the DCS on the reference's proposals, in float32
rng = np.random.default_rng(1)
m = 100_000
for trip in (False, True):
    t = G.bh5d_trial(rng.random((6, m)), np.full(m, 1e3), 13, np.full(m, G.target_mass(13, 26.981538)), np.full(m, trip))
    rec = np.stack(t["rec"][:3], -1)
    st = GJ.bh5d_dcs(f32(np.full(m, 1e3)), f32(13.0), jnp.full(m, trip), f32(np.stack(t["lp"][:3], -1)),
                     f32(np.stack(t["lm"][:3], -1)), f32(rec[:, :2]), f32(np.linalg.norm(rec, axis=1)))
    assert st.dtype == np.float32
    lit = G.bh5d_dcs(np.full(m, 1e3), 13, np.full(m, trip), t["lp"], t["lm"], t["rec"])
    rel = np.abs(np.asarray(st, float) / lit - 1)
    w = np.abs(t["pdf"]); o = np.argsort(rel)
    out[f"dcs_rel99_{trip:d}"] = rel[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), 0.99)]
np.savez(OUT, **out)
print("ok")
'''


def test_float32_mode_matches_the_reference(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "HEPSIMK_DEVICE_FLOAT"}
    env["PYTHONPATH"] = str(ROOT)
    out = tmp_path / "f32.npz"
    r = subprocess.run([sys.executable, "-c", f"OUT = {str(out)!r}\n" + FLOAT32], env=env, capture_output=True,
                       text=True, timeout=900)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]
    a = np.load(out)
    assert a["dcs_rel99_0"] < 2e-3 and a["dcs_rel99_1"] < 2e-3
    n = a["ke_minus_50"].size
    for eg in (50.0, 1e3):
        ref = G.sample_conv(np.random.default_rng(1), M.ALUMINIUM, np.full(n, eg), model="option4")
        assert _ks(a[f"ke_minus_{eg:g}"], ref["ke_minus"]) > 1e-3
        assert _ks(_theta(a[f"dir_minus_{eg:g}"]), _theta(ref["dir_minus"])) > 1e-3
        # 1 - cos below the float32 floor of 1 - cos(theta) (about 6e-8) survives: same distribution as float64
        assert _ks(a[f"omc_minus_{eg:g}"], ref["omc_minus"]) > 1e-3
        tr = a[f"triplet_{eg:g}"]
        assert _ks(a[f"ke_recoil_{eg:g}"][~tr], ref["ke_recoil"][~ref["triplet"]]) > 1e-3
