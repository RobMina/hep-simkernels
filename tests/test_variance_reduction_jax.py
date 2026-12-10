"""variance_reduction_jax against the NumPy reference: the copy rule (exact), split samples and forced emissions (same
distributions), the reservoir (step chosen with probability lam_i / sum) and its flush, stripped weights against
families; float64 in process, float32 in a subprocess (the device float is read at import)."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp                                                    # noqa: E402
from scipy import stats                                                    # noqa: E402

from hepsimkernels import materials as M                                   # noqa: E402
from hepsimkernels import musecondaries_jax as SJ                          # noqa: E402
from hepsimkernels import variance_reduction as V                          # noqa: E402
from hepsimkernels import variance_reduction_jax as VJ                     # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MATS = [M.COPPER, M.LEAD]
CUT = 80.0


@pytest.fixture(scope="module")
def tab():
    return SJ.table(MATS, CUT)


def test_copy_rule_equals_the_reference():
    rng = np.random.default_rng(1)
    for factor, emax in ((1, 5000.0), (3, 5000.0), (10, 0.0), (100, 5000.0)):
        ke = rng.choice([0.0, 100.0, 4000.0, 6000.0, 60000.0], size=(1, factor, 2))
        keep, w, forced = VJ.copy_rule(jnp.asarray(ke), jnp.array([factor]), jnp.array([emax]))
        got = sorted((i, j, float(w[0, i, j]), bool(forced[0, i, j])) for i, j in zip(*np.nonzero(np.asarray(keep)[0])))
        ref = sorted((i, j, ww, ff) for i, j, ww, ff in V.copies_of(None, ke[0], None, V.Copies(factor, emax)))
        assert [(a, b, ff) for a, b, _, ff in got] == [(a, b, ff) for a, b, _, ff in ref]
        np.testing.assert_allclose([x[2] for x in got], [x[2] for x in ref], rtol=1e-15)


def test_copy_rule_masks_samples_beyond_the_lane_factor():
    ke = jnp.full((2, 100, 2), 100.0)
    keep, w, forced = VJ.copy_rule(ke, jnp.array([10, 100]), jnp.array([0.0, 0.0]))
    assert int(keep[0].sum()) == 20 and int(keep[1].sum()) == 200
    np.testing.assert_allclose(float(w[0].sum()), 2.0)
    np.testing.assert_allclose(float(w[1].sum()), 2.0)


@pytest.mark.parametrize("proc,tk", [(0, 5e3), (1, 2e4), (2, 5e4)])
def test_split_samples_match_the_reference_draws(tab, proc, tk):
    n, nmax = 400, 100
    u = np.tile([0.0, 0.0, 1.0], (n, 1))
    d = jax.jit(VJ.split_samples, static_argnums=(2, 8))(
        jax.random.PRNGKey(proc), tab, proc, jnp.full(n, tk), jnp.zeros(n, int), jnp.asarray(u),
        jnp.full(n, nmax), jnp.full(n, 0.0), nmax)
    ke = np.asarray(d["ke"])[np.asarray(d["keep"])]
    ref = V.draw(np.random.default_rng(proc), MATS[0], proc, tk, [0, 0, 1.0], n * nmax, CUT)[1]
    ref = ref[ref > 0]
    assert stats.ks_2samp(ke, ref).pvalue > 1e-3
    assert np.allclose(np.asarray(d["weight"])[np.asarray(d["keep"])], 1.0 / nmax)
    np.testing.assert_allclose(np.asarray(d["transfer"]),
                               np.asarray(d["ke"])[:, -1].sum(-1) + (2 * V.ME if proc == 2 else 0.0), rtol=1e-12)


def _three_steps(n, lam):
    res = VJ.reservoir(n, jnp.float64)
    for i in range(3):
        res = VJ.reservoir_update(res, jax.random.PRNGKey(10 + i), jnp.tile(jnp.asarray(lam[i]), (n, 1)),
                                  jnp.full(n, 1000.0 * (i + 1)), jnp.tile(jnp.array([0.0, 0.0, 1.0]), (n, 1)),
                                  jnp.tile(jnp.array([0.0, 0.0, float(i)]), (n, 1)), jnp.full(n, 1.0),
                                  jnp.full(n, float(i)), jnp.ones(n, bool))
    return res


def test_reservoir_chooses_steps_by_their_rate(tab):
    n = 200_000
    lam = np.array([[0.1, 0.0, 0.02], [0.3, 0.0, 0.02], [0.6, 0.0, 0.06]])          # three steps, three processes
    res = _three_steps(n, lam)
    np.testing.assert_allclose(np.asarray(res.lam[0]), lam.sum(0))
    for p in (0, 2):
        chosen = np.asarray(res.tau[:, p]).astype(int)
        counts = np.bincount(chosen, minlength=3)
        assert stats.chisquare(counts, lam[:, p] / lam[:, p].sum() * n).pvalue > 1e-3
    assert float(jnp.abs(res.lam[:, 1]).max()) == 0.0
    e = VJ.reservoir_emit(jax.random.PRNGKey(3), tab, res, jnp.zeros(n, int), 0)
    np.testing.assert_allclose(np.asarray(e["weight"]), lam[:, 0].sum())
    z = np.asarray(e["pos"])[:, 2] - np.asarray(res.x[:, 0, 2])
    assert z.min() >= 0 and z.max() <= 1.0 and abs(z.mean() - 0.5) < 0.01


def test_reservoir_flush_emits_every_accumulated_process(tab):
    n = 2000
    lam = np.array([[0.1, 0.0, 0.02], [0.3, 0.0, 0.02], [0.6, 0.0, 0.06]])
    res = _three_steps(n, lam)
    f = VJ.reservoir_flush(jax.random.PRNGKey(4), tab, res, jnp.zeros(n, int))
    assert f["ke"].shape == (n, 3, 2) and f["dir"].shape == (n, 3, 2, 3) and f["pos"].shape == (n, 3, 3)
    np.testing.assert_allclose(np.asarray(f["weight"]), np.tile(lam.sum(0), (n, 1)))
    forced = np.asarray(f["forced"])
    assert not forced[:, 1].any()                          # nothing accumulated for brems: no emission
    assert forced[:, 0, 0].all() and (np.asarray(f["pdg"])[:, 0, 0] == 11).all()
    ke2 = np.asarray(f["ke"])[:, 2]
    assert (forced[:, 2] == (ke2 > 0)).all()
    e0 = VJ.reservoir_emit(jax.random.split(jax.random.PRNGKey(4), 3)[0], tab, res, jnp.zeros(n, int), 0)
    np.testing.assert_array_equal(np.asarray(f["ke"])[:, 0], np.asarray(e0["ke"]))


def test_stripped_weights_equal_the_families():
    ev = jnp.array([0, 0, 1, 2, 2, 2])
    w = jnp.array([0.1, 0.2, 1.0, 0.01, 0.01, 0.5])
    f = jnp.array([True, True, False, True, True, False])
    np.testing.assert_allclose(np.asarray(VJ.stripped_weights(ev, w, f, 4)), [0.7, 1.0, 0.98, 1.0])
    res = [V.Result(dict(forced=np.asarray(f)[np.asarray(ev) == i], weight=np.asarray(w)[np.asarray(ev) == i]))
           for i in range(4)]
    events, _ = V.families(res, "split", stride=100)
    np.testing.assert_allclose(events["weight"][events["j"] == 0], np.asarray(VJ.stripped_weights(ev, w, f, 4)),
                               rtol=1e-15)


FLOAT32 = r'''
import numpy as np, jax, jax.numpy as jnp
from hepsimkernels import precision as dprec, materials as M, musecondaries_jax as SJ
from hepsimkernels import variance_reduction_jax as VJ
assert dprec.SINGLE
tab = SJ.table([M.COPPER], 80.0)
n, nmax = 400, 100
f32 = lambda a: jnp.asarray(a, jnp.float32)
d = jax.jit(VJ.split_samples, static_argnums=(2, 8))(jax.random.PRNGKey(0), tab, 0, f32(np.full(n, 5e3)),
    jnp.zeros(n, int), f32(np.tile([0.0, 0.0, 1.0], (n, 1))), jnp.full(n, nmax), f32(np.zeros(n)), nmax)
for k in ("ke", "dir", "weight", "transfer"):
    assert d[k].dtype == np.float32, (k, d[k].dtype)
res = VJ.reservoir(n, jnp.float32)
res = VJ.reservoir_update(res, jax.random.PRNGKey(1), f32(np.full((n, 3), 0.1)), f32(np.full(n, 5e3)),
                          f32(np.tile([0.0, 0.0, 1.0], (n, 1))), f32(np.zeros((n, 3))), f32(np.ones(n)), f32(np.zeros(n)),
                          jnp.ones(n, bool))
for k in res._fields:
    assert getattr(res, k).dtype == np.float32, k
e = VJ.reservoir_emit(jax.random.PRNGKey(2), tab, res, jnp.zeros(n, int), 2)
assert e["ke"].dtype == np.float32 and bool(jnp.all(jnp.isfinite(e["dir"])))
fl = VJ.reservoir_flush(jax.random.PRNGKey(3), tab, res, jnp.zeros(n, int))
assert fl["ke"].dtype == np.float32 and fl["weight"].dtype == np.float32 and bool(fl["forced"][:, 0, 0].all())
sw = VJ.stripped_weights(jnp.array([0, 0, 1]), f32([0.1, 0.2, 1.0]), jnp.array([True, True, False]), 2)
assert sw.dtype == np.float32
np.savez(OUT, ke=np.asarray(d["ke"])[np.asarray(d["keep"])])
print("ok")
'''


def test_float32_mode(tmp_path):
    env = dict(os.environ)
    env["HEPSIMK_DEVICE_FLOAT"] = "float32"
    env["PYTHONPATH"] = str(ROOT)
    out = tmp_path / "f32.npz"
    r = subprocess.run([sys.executable, "-c", f"OUT = {str(out)!r}\n" + FLOAT32], env=env, capture_output=True,
                       text=True, timeout=900)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]
    ke = np.load(out)["ke"]
    ref = V.draw(np.random.default_rng(0), M.COPPER, 0, 5e3, [0, 0, 1.0], ke.size, CUT)[1][:, 0]
    assert stats.ks_2samp(ke, ref).pvalue > 1e-3
