"""Unit tests: the JAX twin of munuclear against the NumPy reference (same distributions, KS and chi2), float64 in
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
from hepsimkernels import materials as M                                   # noqa: E402
from hepsimkernels import munuclear as N                                   # noqa: E402
from hepsimkernels import munuclear_jax as NJ                              # noqa: E402

IRON = M.Material("munucl_test_fe", 7.874, 286.0, {"Fe": 1.0})
MATS = [M.ALUMINIUM, M.COPPER, IRON, M.LEAD]        # the elements of the shipped CI library


@pytest.fixture(scope="module")
def lib():
    return N.library(N.CI_NAME)


@pytest.fixture(scope="module")
def tab(lib):
    return NJ.table(MATS, lib=lib)


def _deff(rec):
    """Design effect of samples that come in clusters (the products of one library record, the lanes that drew the
    same record): sum n_r^2 / sum n_r over the records r. The library is finite (the CI copy holds 50 interactions
    per bin), so a large batch draws each record many times and its products are not independent samples."""
    _, c = np.unique(np.asarray(rec), return_counts=True)
    return float(np.sum(c.astype(float) ** 2) / max(c.sum(), 1))


def _ks(a, b, da=1.0, db=1.0):
    """Two-sample KS p (asymptotic), each sample size divided by its design effect."""
    a, b = np.asarray(a), np.asarray(b)
    d = stats.ks_2samp(a, b).statistic
    na, nb = a.size / da, b.size / db
    return float(stats.kstwobign.sf(d * np.sqrt(na * nb / (na + nb))))


def _chi2_counts(a, b, hi=30, deff=1.0):
    ha = np.bincount(np.minimum(a, hi), minlength=hi + 1)
    hb = np.bincount(np.minimum(b, hi), minlength=hi + 1)
    keep = ha + hb >= 10
    na, nb = ha.sum(), hb.sum()
    k1, k2 = np.sqrt(nb / na), np.sqrt(na / nb)
    c = np.sum((k1 * ha[keep] - k2 * hb[keep]) ** 2 / (ha[keep] + hb[keep])) / deff
    return stats.chi2.sf(c, keep.sum() - 1)


def _omc(v):
    """1 - cos to +z from the transverse components (precise where 1 - v_z cancels)."""
    v = np.asarray(v, float).reshape(-1, 3)
    pt2 = v[:, 0] ** 2 + v[:, 1] ** 2
    m = np.sqrt(pt2 + v[:, 2] ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(v[:, 2] > 0, pt2 / (m * (m + v[:, 2])), 1.0 - v[:, 2] / m)


def _lanes(o):
    m = np.asarray(o.mask)
    return np.nonzero(m)[0], np.asarray(o.energy)[m], _omc(np.asarray(o.p)[m]), np.asarray(o.pdg)[m]


def test_rates_match_the_reference(tab):
    tk = np.geomspace(300.0, 5e9, 500)
    for i, m in enumerate(MATS):
        r = np.asarray(NJ.rate_per_mm(tab, jnp.asarray(tk), jnp.full(tk.size, i)))
        np.testing.assert_allclose(r, N.nuclear_rate_per_mm(m, tk), rtol=1e-12)


@pytest.mark.parametrize("tk", [1.2e3, 4.5e4, 7e6])
def test_eps_and_muon_angle(tab, tk):
    n = 100_000
    o = jax.jit(NJ.sample)(jax.random.PRNGKey(1), tab, jnp.full(n, tk), jnp.tile(jnp.asarray([0.0, 0.0, 1.0]),
                                                                                  (n, 1)), jnp.zeros(n, jnp.int32))
    eps, tout, d, q = N.em_vertex(np.random.default_rng(1), np.full(n, tk))
    assert _ks(np.asarray(o.eps), eps) > 1e-3
    np.testing.assert_allclose(np.asarray(o.eps) + np.asarray(o.tkin_out), tk, rtol=1e-12)
    # both round the muon angle as Geant4's double arithmetic does (0 or at least 1.49e-8 rad)
    a, b = _omc(o.mu_dir), _omc(d)
    assert _ks(np.log10(np.maximum(a, 1e-18)), np.log10(np.maximum(b, 1e-18))) > 1e-3
    assert abs(np.mean(a == 0) - np.mean(b == 0)) < 5 * np.sqrt(np.mean(b == 0) / n) + 1e-4
    assert _ks(np.log10(np.maximum(_omc(o.q_dir), 1e-18)), np.log10(np.maximum(_omc(q), 1e-18))) > 1e-3


@pytest.mark.parametrize("i,tk", [(0, 3e3), (1, 2e5), (2, 5e4), (3, 1e7)])
def test_secondaries_match_the_reference(tab, lib, i, tk):
    n = 100_000
    plus = jnp.arange(n) % 2 == 1                          # half mu+, half mu-
    o = jax.jit(NJ.sample)(jax.random.PRNGKey(2 + i), tab, jnp.full(n, tk),
                           jnp.tile(jnp.asarray([0.0, 0.0, 1.0]), (n, 1)), jnp.full(n, i, jnp.int32), plus)
    lane, en, cm, pdg = _lanes(o)
    s = N.sample_nuclear(np.random.default_rng(2 + i), MATS[i], np.full(n, tk), lib=lib,
                         mu_pdg=np.where(np.arange(n) % 2 == 1, -13, 13))
    ra, rb = np.asarray(o.rec), s.rec
    assert np.all(ra >= 0) and np.all(rb >= 0)
    # the record each lane draws (lanes are independent): same distribution over the library's records
    assert _chi2_counts(ra, rb, hi=lib.rec_eps.size) > 1e-3
    # what follows from the record is clustered by it: sample sizes over their design effects
    dl = max(_deff(ra), _deff(rb))
    assert _chi2_counts(np.bincount(lane, minlength=n), np.bincount(s.lane, minlength=n), deff=dl) > 1e-3
    da, db = _deff(ra[lane]), _deff(rb[s.lane])
    assert _ks(np.log(en), np.log(s.energy), da, db) > 1e-3
    assert _ks(np.log(np.maximum(cm, 1e-12)), np.log(np.maximum(_omc(s.p), 1e-12)), da, db) > 1e-3
    fa, fb = (pdg == 22).mean(), (s.pdg == 22).mean()
    assert abs(fa - fb) < 5 * np.sqrt(fa * (1 - fa) * (da / pdg.size + db / s.pdg.size)) + 1e-12
    assert np.all(np.asarray(o.p)[np.asarray(o.mask)].std() > 0)


def test_below_threshold_and_switches(tab, lib):
    n = 1000
    u = jnp.tile(jnp.asarray([0.0, 0.0, 1.0]), (n, 1))
    o = NJ.sample(jax.random.PRNGKey(3), tab, jnp.full(n, 400.0), u, jnp.zeros(n, jnp.int32))
    assert float(jnp.max(o.eps)) == 0.0 and not bool(jnp.any(o.mask))
    off = NJ.table(MATS, library=False)
    o = NJ.sample(jax.random.PRNGKey(3), off, jnp.full(n, 1e5), u, jnp.zeros(n, jnp.int32))
    assert not bool(jnp.any(o.mask)) and float(jnp.min(o.eps)) > N.CUT_FIXED
    for bpd in (10, 5, 2, 1):
        t = NJ.table(MATS, bins_per_decade=bpd, lib=lib, select="bin")
        o = NJ.sample(jax.random.PRNGKey(4), t, jnp.full(n, 1e5), u, jnp.ones(n, jnp.int32))
        assert bool(jnp.all(jnp.isfinite(o.energy)))
    with pytest.raises(ValueError):
        NJ.table(MATS, lib=lib, select="mean")


@pytest.mark.parametrize("sel", ["nearest", "bin"])
def test_record_choice_matches_the_reference(lib, sel):
    """The record a lane draws: same distribution of ln eps_recorded - ln eps as the reference, for each select."""
    n = 100_000
    t = NJ.table([M.COPPER], lib=lib, select=sel)
    tk = np.full(n, 3e5)
    o = jax.jit(NJ.sample)(jax.random.PRNGKey(9), t, jnp.asarray(tk), jnp.tile(jnp.asarray([0.0, 0.0, 1.0]), (n, 1)),
                           jnp.zeros(n, jnp.int32))
    s = N.sample_nuclear(np.random.default_rng(9), M.COPPER, tk, lib=lib, select=sel)
    lane, en, _, _ = _lanes(o)
    ra, rb = np.asarray(o.rec), s.rec
    assert _chi2_counts(ra, rb, hi=lib.rec_eps.size) > 1e-3
    x = np.log(lib.rec_eps)
    assert _ks(x[ra] - np.log(np.asarray(o.eps)), x[rb] - np.log(s.eps)) > 1e-3
    fa = np.bincount(lane, weights=en, minlength=n) / np.asarray(o.eps)
    fb = np.bincount(s.lane, weights=s.energy, minlength=n) / s.eps
    assert _ks(fa[fa > 0], fb[fb > 0], _deff(ra[fa > 0]), _deff(rb[fb > 0])) > 1e-3


def test_capacity_covers_every_record(tab, lib):
    assert tab.K >= int(np.max(np.asarray(tab.rec_count)))
    assert int(np.sum(np.asarray(tab.rec_count))) <= lib.prod_p.shape[0]


FLOAT32 = r'''
import numpy as np, jax, jax.numpy as jnp
from hepsimkernels import precision as dprec, materials as M, munuclear as N, munuclear_jax as NJ
assert dprec.SINGLE
tab = NJ.table([M.COPPER], lib=N.library(N.CI_NAME))
n = 100_000
f32 = lambda a: jnp.asarray(a, jnp.float32)
u = jnp.tile(f32([0.0, 0.0, 1.0]), (n, 1))
r = NJ.rate_per_mm(tab, f32(np.geomspace(300.0, 5e9, 200)), jnp.zeros(200, jnp.int32))
out = {}
for k, tk in enumerate((3e3, 2e5, 1e7)):
    o = jax.jit(NJ.sample)(jax.random.PRNGKey(10 + k), tab, f32(np.full(n, tk)), u, jnp.zeros(n, jnp.int32))
    for a in (o.eps, o.mu_dir, o.q_dir, o.p, o.energy, o.cos_mu):
        assert a.dtype == np.float32, a.dtype
    m = np.asarray(o.mask)
    assert np.all(np.isfinite(np.asarray(o.p))) and np.all(np.asarray(o.eps) > 200.0)
    out[f"eps{k}"] = np.asarray(o.eps)
    out[f"mu{k}"] = np.asarray(o.mu_dir)
    out[f"lane{k}"] = np.nonzero(m)[0]
    out[f"en{k}"] = np.asarray(o.energy)[m]
    out[f"p{k}"] = np.asarray(o.p)[m]
    out[f"rec{k}"] = np.asarray(o.rec)
np.savez(OUT, r=np.asarray(r), **out)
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
    tk = np.geomspace(300.0, 5e9, 200).astype(np.float32).astype(float)
    np.testing.assert_allclose(a["r"], N.nuclear_rate_per_mm(M.COPPER, tk), rtol=2e-5)
    for k, t in enumerate((3e3, 2e5, 1e7)):
        n = a[f"eps{k}"].size
        s = N.sample_nuclear(np.random.default_rng(10 + k), M.COPPER, np.full(n, t), lib=N.library(N.CI_NAME))
        assert _ks(a[f"eps{k}"], s.eps) > 1e-3
        # the muon's angle from the transverse components (float32 keeps their relative precision); at TeV it sits on
        # Geant4's double grid (1 - cos a multiple of 2^-53), where float32 rounding breaks KS ties: binned chi2
        e = np.arange(-18.0, 0.25, 0.25)
        ha, _ = np.histogram(np.log10(np.maximum(_omc(a[f"mu{k}"]), 1e-18)), e)
        hb, _ = np.histogram(np.log10(np.maximum(_omc(s.mu_dir), 1e-18)), e)
        keep = ha + hb >= 10
        c2 = np.sum((ha[keep] - hb[keep]) ** 2 / (ha[keep] + hb[keep]))
        assert stats.chi2.sf(c2, keep.sum() - 1) > 1e-3
        ra, rb = a[f"rec{k}"], s.rec
        assert _chi2_counts(ra, rb, hi=int(max(ra.max(), rb.max())) + 1) > 1e-3
        dl = max(_deff(ra), _deff(rb))
        assert _chi2_counts(np.bincount(a[f"lane{k}"], minlength=n), np.bincount(s.lane, minlength=n), deff=dl) > 1e-3
        da, db = _deff(ra[a[f"lane{k}"]]), _deff(rb[s.lane])
        assert _ks(np.log(a[f"en{k}"]), np.log(s.energy), da, db) > 1e-3
        assert _ks(np.log10(np.maximum(_omc(a[f"p{k}"]), 1e-12)), np.log10(np.maximum(_omc(s.p), 1e-12)), da, db) \
            > 1e-3
