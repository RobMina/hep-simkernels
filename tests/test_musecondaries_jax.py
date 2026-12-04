"""Unit tests: the JAX twin of musecondaries against the NumPy reference (same distributions), float64 in process,
float32 in a subprocess (the device float is read at import)."""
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
from hepsimkernels import materials as M                                   # noqa: E402
from _g4_reference import G4_CU_EPLUS_CUT_MEV, G4_PAIR_CU                   # noqa: E402
from hepsimkernels import musecondaries as S                               # noqa: E402
from hepsimkernels import musecondaries_jax as SJ                          # noqa: E402

CUT = 80.0
MATS = [M.ALUMINIUM, M.COPPER, M.STAINLESS_STEEL]


@pytest.fixture(scope="module")
def tab():
    return SJ.table(MATS, CUT)


def _ks(a, b):
    return stats.ks_2samp(np.asarray(a), np.asarray(b)).pvalue


def test_rates_match_the_reference(tab):
    tk = np.geomspace(90.0, 5e7, 400)
    for i, m in enumerate(MATS):
        r = np.asarray(SJ.rates(tab, jnp.asarray(tk), jnp.full(tk.size, i)))
        ref = np.stack([S.delta_rate_per_mm(m, tk, CUT), S.brems_rate_per_mm(m, tk, CUT), S.pair_rate_per_mm(m, tk, CUT)], -1)
        on = ref > 0
        rel = np.where(on, np.abs(r / np.where(on, ref, 1.0) - 1), 0.0)
        k, p = np.unravel_index(np.argmax(rel), rel.shape)
        assert rel.max() < 3e-3, f"{m.name}: {SJ.PROCESSES[p]} at T = {tk[k]:.6g} MeV off by {rel.max():.3g}"
        assert (r[~on] == 0).all() or np.abs(r[~on]).max() < 1e-3 * ref.max()


def test_pair_rate_is_the_geant4_lambda_table():
    """float64: the device pair rate is Geant4's muPairProd table (musec mode=xs), first bin included; with
    pair_xs="model" it is the model's cross section."""
    t, tab_g4, mod_g4 = np.array(G4_PAIR_CU).T
    z = jnp.zeros(t.size, int)
    r = np.asarray(SJ.rates(SJ.table([M.COPPER], G4_CU_EPLUS_CUT_MEV), jnp.asarray(t), z))[:, 2]
    np.testing.assert_allclose(r, tab_g4, rtol=2e-3)
    r = np.asarray(SJ.rates(SJ.table([M.COPPER], G4_CU_EPLUS_CUT_MEV, pair_xs="model"), jnp.asarray(t), z))[:, 2]
    np.testing.assert_allclose(r, mod_g4, rtol=2e-3)


def test_pair_rate_through_the_first_table_bin(tab):
    """Dense in 0.85-1.3 GeV, where Geant4's table rises from zero: the device follows the reference."""
    tk = np.geomspace(S.PAIR_TK_MIN * 1.002, 1300.0, 400)
    for i, m in enumerate(MATS):
        r = np.asarray(SJ.rates(tab, jnp.asarray(tk), jnp.full(tk.size, i)))[:, 2]
        np.testing.assert_allclose(r, S.pair_rate_per_mm(m, tk, CUT), rtol=3e-3, err_msg=m.name)


@pytest.mark.parametrize("tk", [2e3, 3e4])
def test_delta_distribution(tk):
    n = 100_000
    t, c = jax.jit(SJ.sample_delta)(jax.random.PRNGKey(1), jnp.full(n, tk), CUT)
    tr, cr = S.sample_delta(np.random.default_rng(1), np.full(n, tk), CUT)
    assert _ks(t, tr) > 1e-3 and _ks(c, cr) > 1e-3
    assert np.asarray(t).min() >= CUT * (1 - 1e-9)


def test_delta_none_above_tmax():
    t, c = SJ.sample_delta(jax.random.PRNGKey(0), jnp.array([100.0, 1e4]), CUT)
    assert float(t[0]) == 0 and float(c[0]) == 1 and float(t[1]) >= CUT


@pytest.mark.parametrize("i,tk", [(1, 2.5e3), (2, 6e4)])
def test_brems_distribution(tab, i, tk):
    n = 100_000
    g, c, z = jax.jit(SJ.sample_brems)(jax.random.PRNGKey(2), tab, jnp.full(n, tk), jnp.full(n, i))
    gr, cr, zr = S.sample_brems(np.random.default_rng(2), MATS[i], np.full(n, tk), CUT)
    assert _ks(g, gr) > 1e-3 and _ks(c, cr) > 1e-3
    for zz in np.unique(zr):
        a, b = np.mean(np.asarray(z) == zz), np.mean(zr == zz)
        assert abs(a - b) < 5 * np.sqrt(b * (1 - b) * 2 / n) + 1e-4


@pytest.mark.parametrize("i,tk", [(0, 4e3), (2, 2e5)])
def test_pair_distribution(tab, i, tk):
    n = 60_000
    d = jax.jit(SJ.sample_pair)(jax.random.PRNGKey(3), tab, jnp.full(n, tk), jnp.full(n, i))
    r = S.sample_pair(np.random.default_rng(3), MATS[i], np.full(n, tk), CUT)
    for k in ("ke_minus", "ke_plus", "cos_minus"):
        assert _ks(d[k], r[k]) > 1e-3, k
    eps = np.asarray(d["ke_minus"] + d["ke_plus"]) + 2 * S.ME
    assert eps.min() >= CUT * (1 - 1e-6)


def test_pair_energy_on_one_element_matches_the_reference(tab):
    n = 60_000
    for z in (1.0, 6.0, 26.0, 82.0):
        e = SJ.sample_pair_energy(jax.random.PRNGKey(4), tab, jnp.full(n, 3e4), jnp.full(n, z))
        er = S.sample_pair_energy(np.random.default_rng(4), np.full(n, 3e4), z, CUT)
        assert _ks(e, er) > 1e-3, z


def test_decay_distribution():
    n = 100_000
    p = np.zeros((n, 3))
    p[:, 0] = 300.0
    p[:, 2] = -2000.0
    ke, pl = jax.jit(SJ.sample_decay)(jax.random.PRNGKey(5), jnp.asarray(p))
    kr, plr = S.sample_decay(np.random.default_rng(5), p)
    assert _ks(ke, kr) > 1e-3
    assert _ks(np.asarray(pl)[:, 2], plr[:, 2]) > 1e-3
    e = np.asarray(ke) + S.ME
    np.testing.assert_allclose(e * e - np.sum(np.asarray(pl) ** 2, 1), S.ME ** 2, atol=1e-5)


def test_mephi_and_rotation_match_the_reference():
    rng = np.random.default_rng(6)
    u = rng.random(1000)
    tk = np.geomspace(200.0, 1e6, 1000)
    e = 0.3 * tk
    np.testing.assert_allclose(np.asarray(SJ.mephi_cost(jnp.asarray(u), jnp.asarray(tk), jnp.asarray(e))),
                               S.mephi_cost(u, tk, e), rtol=1e-12)
    d = rng.normal(size=(1000, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    d[0] = [0, 0, -1]
    loc = rng.normal(size=(1000, 3))
    np.testing.assert_allclose(np.asarray(SJ.rotate_uz(jnp.asarray(d), jnp.asarray(loc))), S.rotate_uz(d, loc),
                               rtol=1e-10, atol=1e-12)


FLOAT32 = r'''
import numpy as np, jax, jax.numpy as jnp
from hepsimkernels import precision as dprec, materials as M, musecondaries_jax as SJ
assert dprec.SINGLE
tab = SJ.table([M.COPPER], 80.0)
n = 100_000
f32 = lambda a: jnp.asarray(a, jnp.float32)
r = SJ.rates(tab, f32(np.geomspace(90.0, 1e7, 200)), jnp.zeros(200, int))
rg = SJ.rates(SJ.table([M.COPPER], G4_CUT), f32(G4_T), jnp.zeros(len(G4_T), int))[:, 2]
assert rg.dtype == np.float32
t, c = jax.jit(SJ.sample_delta)(jax.random.PRNGKey(1), f32(np.full(n, 3e4)), 80.0)
g, gc, z = jax.jit(SJ.sample_brems)(jax.random.PRNGKey(2), tab, f32(np.full(n, 6e4)), jnp.zeros(n, int))
d = jax.jit(SJ.sample_pair)(jax.random.PRNGKey(3), tab, f32(np.full(n, 2e5)), jnp.zeros(n, int))
pm = np.zeros((n, 3), np.float32); pm[:, 2] = 2000.0
ke, pl = jax.jit(SJ.sample_decay)(jax.random.PRNGKey(5), jnp.asarray(pm))
for a in (r, t, c, g, gc, d["ke_minus"], d["cos_plus"], ke, pl):
    assert a.dtype == np.float32, a.dtype
assert bool(jnp.all(jnp.isfinite(r))) and float(t.min()) >= 80.0 * (1 - 1e-5)
np.savez(OUT, r=np.asarray(r), rg=np.asarray(rg), t=np.asarray(t), g=np.asarray(g), em=np.asarray(d["ke_minus"]), ke=np.asarray(ke))
print("ok")
'''


def test_float32_mode_matches_float64(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "HEPSIMK_DEVICE_FLOAT"}
    env["PYTHONPATH"] = str(ROOT)
    out = tmp_path / "f32.npz"
    g4 = f"G4_CUT = {G4_CU_EPLUS_CUT_MEV!r}\nG4_T = {[t for t, _, _ in G4_PAIR_CU]!r}\n"
    r = subprocess.run([sys.executable, "-c", f"OUT = {str(out)!r}\n" + g4 + FLOAT32], env=env, capture_output=True,
                       text=True, timeout=900)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]
    a = np.load(out)
    # the pair rate in float32 is Geant4's lambda table (as musec mode=xs gave it)
    np.testing.assert_allclose(a["rg"], [tab_ for _, tab_, _ in G4_PAIR_CU], rtol=5e-3)
    tk = np.geomspace(90.0, 1e7, 200).astype(np.float32).astype(float)     # the energies the device was given
    ref = np.stack([S.delta_rate_per_mm(M.COPPER, tk, CUT), S.brems_rate_per_mm(M.COPPER, tk, CUT),
                    S.pair_rate_per_mm(M.COPPER, tk, CUT)], -1)
    # float32: 5e-3 relative, or 1e-4 of the process's peak (1 - cut / Tmax cancels within ~1e-6 of the delta onset)
    np.testing.assert_array_less(np.abs(a["r"] - ref), 5e-3 * ref + 1e-4 * ref.max(0) + 1e-300)
    n = a["t"].size
    assert _ks(a["t"], S.sample_delta(np.random.default_rng(1), np.full(n, 3e4), CUT)[0]) > 1e-3
    assert _ks(a["g"], S.sample_brems(np.random.default_rng(2), M.COPPER, np.full(n, 6e4), CUT)[0]) > 1e-3
    assert _ks(a["em"], S.sample_pair(np.random.default_rng(3), M.COPPER, np.full(n, 2e5), CUT)["ke_minus"]) > 1e-3
    pm = np.zeros((n, 3))
    pm[:, 2] = 2000.0
    assert _ks(a["ke"], S.sample_decay(np.random.default_rng(5), pm)[0]) > 1e-3


def test_one_minus_cos_matches_cos_in_float64(tab):
    """omc (1 - cos, carried for small angles) agrees with the cosines wherever float64 resolves them."""
    n = 50_000
    key = jax.random.PRNGKey(11)
    for tk in (2e3, 3e5):
        t = jnp.full(n, tk)
        m = jnp.zeros(n, int)
        _, c, o = SJ.sample_delta(key, t, CUT, with_omc=True)
        _, gc, _, go = SJ.sample_brems(key, tab, t, m, with_omc=True)
        d = SJ.sample_pair(key, tab, t, m)
        for cos_, omc in ((c, o), (gc, go), (d["cos_minus"], d["omc_minus"]), (d["cos_plus"], d["omc_plus"])):
            cos_, omc = np.asarray(cos_), np.asarray(omc)
            big = omc > 1e-6
            np.testing.assert_allclose(omc[big], 1 - cos_[big], rtol=1e-7)
    t = np.geomspace(81.0, 2e3, 200)
    np.testing.assert_allclose(np.asarray(SJ.delta_omc(jnp.asarray(t), jnp.full(t.size, 3e5))),
                               S.delta_omc(t, np.full(t.size, 3e5)), rtol=1e-12)
    cos_ = t * (3e5 + S.MMU + S.ME) / (np.sqrt(t * (t + 2 * S.ME)) * np.sqrt(3e5 * (3e5 + 2 * S.MMU)))
    np.testing.assert_allclose(S.delta_omc(t, np.full(t.size, 3e5)), 1 - cos_, rtol=1e-6)


SMALL_ANGLES_F32 = r'''
import numpy as np, jax, jax.numpy as jnp
from hepsimkernels import precision as dprec, materials as M, musecondaries_jax as SJ, gammasec_jax as GJ
assert dprec.SINGLE
tab = SJ.table([M.COPPER], 80.0)
gt = GJ.table([M.COPPER])
n = 200_000
t = jnp.full(n, 3e5, jnp.float32)
m = jnp.zeros(n, int)
_, gc, _, go = jax.jit(lambda k: SJ.sample_brems(k, tab, t, m, with_omc=True))(jax.random.PRNGKey(2))
d = jax.jit(lambda k: SJ.sample_pair(k, tab, t, m))(jax.random.PRNGKey(3))
c = jax.jit(lambda k: GJ.sample_conv(k, gt, jnp.full(n, 1e4, jnp.float32), m))(jax.random.PRNGKey(4))
for a in (go, d["omc_minus"], c["dir_minus"]):
    assert a.dtype == np.float32, a.dtype
np.savez(OUT, gc=np.asarray(gc), go=np.asarray(go), pc=np.asarray(d["cos_minus"]), po=np.asarray(d["omc_minus"]),
         cd=np.asarray(c["dir_minus"]))
print("ok")
'''


def test_float32_small_angles_at_300_GeV(tmp_path):
    """In float32 a cosine cannot resolve angles below sqrt(2 eps) = 3.5e-4 rad (it rounds to 1); the 1 - cos outputs
    and the directions keep them: at 300 GeV the brems and pair angles (about 1 / gamma) and the 10 GeV conversion
    angles match the float64 reference."""
    env = {k: v for k, v in os.environ.items() if k != "HEPSIMK_DEVICE_FLOAT"}
    env["PYTHONPATH"] = str(ROOT)
    out = tmp_path / "f32small.npz"
    r = subprocess.run([sys.executable, "-c", f"OUT = {str(out)!r}\n" + SMALL_ANGLES_F32], env=env,
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]
    a = np.load(out)
    th = lambda omc: 2.0 * np.arcsin(np.sqrt(np.clip(omc.astype(float), 0, 2) / 2.0))
    n = a["go"].size
    rng = np.random.default_rng(7)
    _, _, _, go = S.sample_brems(rng, M.COPPER, np.full(n, 3e5), CUT, with_omc=True)
    d = S.sample_pair(rng, M.COPPER, np.full(n, 3e5), CUT)
    from hepsimkernels import gammasec as G
    c = G.sample_conv(rng, M.COPPER, np.full(n, 1e4))
    assert (a["gc"] == 1.0).mean() > 0.05                    # the cosine itself has lost many of these angles
    for f32, ref in ((a["go"], go), (a["po"], d["omc_minus"])):
        assert (f32 == 0).mean() < 1e-4
        assert _ks(th(f32), th(ref)) > 1e-3
    tdir = lambda v: np.arctan2(np.hypot(v[:, 0], v[:, 1]), v[:, 2])
    assert (tdir(a["cd"].astype(float)) == 0).mean() < 1e-4
    assert _ks(tdir(a["cd"].astype(float)), tdir(c["dir_minus"])) > 1e-3
