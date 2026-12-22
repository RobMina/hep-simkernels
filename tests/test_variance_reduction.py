"""variance_reduction: the copy rule, families, momentum copies, and that analog, split and forced give the same
expectation of the secondaries (counts and spectra) and of the decays (two streams)."""
from dataclasses import replace

import numpy as np
import pytest

from hepsimkernels import materials as M
from hepsimkernels import munuclear as N
from hepsimkernels import musecondaries as S
from hepsimkernels import variance_reduction as V

MATS = [M.COPPER, M.LEAD, M.ALUMINIUM, M.AIR]
CUT = 80.0
# an example configuration: three split regions (factor, max energy) and a region left analog
COPIES = {"Vacuum": V.Copies(100, 5000.0), "Shell": V.Copies(10, 50000.0), "Inner": V.Copies(10, 50000.0)}
LAYERS = [(0, "Vacuum", 100.0), (1, "Shell", 50.0), (2, "Inner", 30.0), (2, "Elsewhere", 30.0)]
WINDOW = 50.0
DECAY_COPIES = V.Copies(10, 50000.0)
STRIDE = 4000
T0 = 5000.0


def _run(rng, path, tkin, scheme="split", stream="main", **kw):
    kw.setdefault("decay_copies", DECAY_COPIES if scheme == "split" else V.Copies())
    return V.run_muon(rng, MATS, path, tkin, cut=CUT, scheme=scheme, stream=stream, copies=COPIES,
                      decay_window=WINDOW, **kw)


def _expected(layers, tkin, cut=CUT, step=1.0):
    """Expected interactions per process along the mean path (continuous loss only), per region."""
    out = {}
    for m, reg, length in layers:
        acc = np.zeros(3)
        s = 0.0
        while s < length:
            h = min(step, length - s)
            acc += V.rates(MATS[m], tkin, cut) * h
            tkin -= float(V.continuous_dedx(MATS[m], tkin, cut)) * h
            s += h
        out[reg] = out.get(reg, 0.0) + acc
    return out, tkin


def _weighted(results, sel):
    """Per muon: sum of weights of the secondaries passing sel(sec) -> (mean, standard error, values)."""
    v = np.array([np.sum(r.sec["weight"][sel(r.sec)]) for r in results])
    return v.mean(), v.std(ddof=1) / np.sqrt(v.size), v


def test_copy_rule_matches_the_process_copier():
    ke = np.array([[100.0, 0.0], [6000.0, 0.0], [200.0, 7000.0]])
    rows = V.copies_of(None, ke, None, V.Copies(3, 5000.0))
    # sample 0: kept at 1/3; sample 1: the hard one deleted (not last); sample 2 (last): 200 at 1/3, 7000 at 1
    assert rows == [(0, 0, 1 / 3, True), (2, 0, 1 / 3, True), (2, 1, 1.0, False)]
    assert V.copies_of(None, ke[:1], None, V.Copies()) == [(0, 0, 1.0, False)]
    assert V.copies_of(None, ke, None, V.Copies(3, 0.0)) == [(0, 0, 1 / 3, True), (1, 0, 1 / 3, True),
                                                             (2, 0, 1 / 3, True), (2, 1, 1 / 3, True)]


def test_forced_decay_weight():
    assert abs(V.forced_decay_weight(50.0) - 0.0225) < 1e-4
    assert V.forced_decay_weight(50.0) == -np.expm1(-50.0 / V.TAU_MU_NS)


def test_momentum_copies():
    kw = dict(pdgs=(11, -11, 22), p_min=80.0, p_max=10000.0, copies=14, max_copied=30)
    n, w = V.momentum_copies([11, 22, -11, 11, 13], [50.0, 100.0, 9000.0, 20000.0, 500.0], **kw)
    assert list(n) == [1, 14, 14, 1, 1] and np.allclose(w, 1 / n)
    n, _ = V.momentum_copies([22] * 31, [100.0] * 31, **kw)
    assert (n == 1).all()


def test_families_weights_add_to_the_stream_weight():
    rng = np.random.default_rng(3)
    path = V.Path.line(LAYERS)
    res = [_run(rng, path, T0, decays=False, photonuclear="mean_loss") for _ in range(60)]
    ev, rows = V.families(res, "split", stride=STRIDE)
    for n in np.unique(ev["n"]):
        m = ev["n"] == n
        assert abs(ev["weight"][m].sum() - 1.0) < 1e-12
        assert (ev["ev"][m] == n * STRIDE + ev["j"][m]).all()
    assert rows["j"].max() == max(int(r.sec["forced"].sum()) for r in res)
    assert any(r.sec["forced"].any() for r in res)
    with pytest.raises(ValueError):
        V.families(res, "split", stride=1)


def test_analog_default_makes_nothing_copied():
    rng = np.random.default_rng(4)
    r = V.run_muon(rng, MATS, V.Path.line(LAYERS[:1]), T0, cut=CUT, decays=False, photonuclear="mean_loss")
    assert (r.sec["weight"] == 1.0).all() and not r.sec["forced"].any()


FORCED_REGIONS = ["Vacuum", "Shell", "Inner"]
MIN_DRAWS = 25          # a (process, region) is checked only where the scheme makes that many draws on average


def _draws(scheme, reg, n, e):
    """Mean number of independent interactions behind an expectation e per muon over n muons: the forced scheme
    forces one per muon and region crossing; split copies each analog interaction (its occurrence stays analog)."""
    return float(n) if scheme == "forced" and reg in FORCED_REGIONS else n * e


def _check_schemes(scheme, n, layers=LAYERS):
    rng = np.random.default_rng({"analog": 1, "split": 2, "forced": 3}[scheme])
    path = V.Path.line(layers)
    res = [_run(rng, path, T0, scheme=scheme, decays=False, forced_regions=FORCED_REGIONS, photonuclear="mean_loss")
           for _ in range(n)]
    exp, _ = _expected(layers, T0)
    checked = set()
    for p, pname in enumerate(V.PROCESSES):
        mult = 2 if p == 2 else 1
        for reg in exp:
            e = exp[reg][p] * mult
            if _draws(scheme, reg, n, e / mult) < MIN_DRAWS:
                continue
            mean, se, _ = _weighted(res, lambda s: (s["process"] == pname) & (s["region"] == reg) & (s["ke"] > 0))
            assert abs(mean - e) < 4.5 * se + 0.02 * e, (scheme, pname, reg, mean, se, e)
            checked.add(pname)
    return checked


@pytest.mark.slow   # NumPy stepping of 600-3000 muons: minutes per scheme
@pytest.mark.parametrize("scheme,n", [("analog", 3000), ("split", 600), ("forced", 600)])
def test_schemes_give_the_expected_secondaries(scheme, n):
    checked = _check_schemes(scheme, n)
    assert "muIoni" in checked and len(checked) >= (1 if scheme != "forced" else 3), checked


def test_forced_scheme_quick():
    """Nightly: 60 muons through one forced layer, every process forced (the expectations of all schemes: slow)."""
    assert _check_schemes("forced", 60, LAYERS[:1]) == set(V.PROCESSES)


@pytest.mark.slow   # 2800 muons through 100 mm of copper
def test_forced_has_lower_variance_than_split_and_analog():
    rng = np.random.default_rng(5)
    path = V.Path.line(LAYERS[:1])
    sel = lambda s: (s["pdg"] == 11) & (s["ke"] > 80.0) & (s["ke"] < 200.0)
    var = {}
    for scheme, n in (("analog", 2000), ("split", 400), ("forced", 400)):
        res = [_run(rng, path, T0, scheme=scheme, decays=False, photonuclear="mean_loss") for _ in range(n)]
        var[scheme] = _weighted(res, sel)[2].var()
    assert var["forced"] < var["split"] < var["analog"]


@pytest.mark.slow   # 8000 muons through 4 m of air
def test_decay_streams_add_up_to_the_analog_decay_rate():
    rng = np.random.default_rng(7)
    path = V.Path.line([(3, "Elsewhere", 4000.0)])           # 4 m of air: no loss to speak of, ~13 ns proper time
    tk = 300.0
    p = np.sqrt(tk * (tk + 2 * V.MMU))
    tau_path = 4000.0 * V.MMU / (p * V.C_MM_NS)
    expect = -np.expm1(-tau_path / V.TAU_MU_NS)
    n = 4000
    run = lambda stream: _run(rng, path, tk, stream=stream, step_max=4000.0, photonuclear="mean_loss")
    forced = [run("forced_decay") for _ in range(n)]
    main = [run("main") for _ in range(n)]
    c_forced = np.array([r.stream_weight * r.sec["weight"][r.sec["process"] == V.DECAY].sum() if r.keep else 0.0
                        for r in forced])
    c_main = np.array([r.sec["weight"][r.sec["process"] == V.DECAY].sum() if r.keep else 0.0 for r in main])
    tot = c_forced.mean() + c_main.mean()
    se = np.hypot(c_forced.std() / np.sqrt(n), c_main.std() / np.sqrt(n))
    assert abs(tot - expect) < 4 * se + 1e-3 * expect, (tot, se, expect)
    assert c_main.sum() == 0                                  # every decay in the path is before the window: dropped
    assert all(r.sec["forced"][r.sec["process"] == V.DECAY].all() for r in forced)
    assert all(abs(r.stream_weight - V.forced_decay_weight(WINDOW)) < 1e-12 for r in forced)


def test_forced_decay_stream_quick():
    """Nightly: the forced-decay stream decays every muon within the window, copied, at the stream weight. The decay is
    drawn anywhere in the window (50 ns of proper time), so the path must hold the whole window: 60 m of air at 300 MeV
    is ~54 ns (a shorter path lets the muon leave undecayed, which is correct, not a failure)."""
    rng = np.random.default_rng(8)
    path = V.Path.line([(3, "Elsewhere", 60000.0)])
    p = np.sqrt(300.0 * (300.0 + 2 * V.MMU))
    assert 60000.0 * V.MMU / (p * V.C_MM_NS) > WINDOW
    for _ in range(20):
        r = _run(rng, path, 300.0, stream="forced_decay", step_max=4000.0, photonuclear="mean_loss")
        m = r.sec["process"] == V.DECAY
        assert r.decayed and r.keep and m.sum() > 0 and r.sec["tau"][m].max() < WINDOW
        assert abs(r.stream_weight - V.forced_decay_weight(WINDOW)) < 1e-12


@pytest.fixture(scope="module")
def ci_lib():
    return N.library(N.CI_NAME)          # Al, Fe, Cu, Pb, both signs: shipped in git


def test_nuclear_secondaries(ci_lib):
    rng = np.random.default_rng(11)
    n_sec = 0
    for _ in range(300):
        eps, pdg, ke, d = V.nuclear(rng, M.COPPER, 2.0e4, [0.0, 0.0, 1.0], CUT, -1, ci_lib)
        assert 0 < eps < 2.0e4
        assert set(pdg.tolist()) <= {22, 11, -11} and (ke > CUT).all()
        np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0, rtol=1e-12)
        n_sec += ke.size
    assert n_sec > 0


def test_photonuclear_switch_moves_the_loss(ci_lib, monkeypatch):
    """With the rate scaled up (plumbing, not physics): library makes Poisson(rate L) muonNuclear interactions per
    muon, their secondaries at weight 1 in every scheme, and its continuous loss leaves the photonuclear part out."""
    for tk in (2e3, 2e4):
        assert V.continuous_dedx(M.LEAD, tk, 80.0, False) < V.continuous_dedx(M.LEAD, tk, 80.0, True)
    rate = 2e-3                                                          # per mm
    monkeypatch.setattr(N, "nuclear_rate_per_mm", lambda mat, tkin, mass=V.MMU: np.full(np.size(tkin), rate))
    path = V.Path.line([(0, "Vacuum", 200.0)])
    rng = np.random.default_rng(12)
    for scheme in ("split", "forced"):
        res = [_run(rng, path, T0, scheme=scheme, decays=False, nuc_lib=ci_lib) for _ in range(400)]
        nuc = [r.sec["process"] == V.NUCLEAR for r in res]
        assert all((r.sec["weight"][m] == 1.0).all() and not r.sec["forced"][m].any() for r, m in zip(res, nuc))
        assert sum(m.sum() for m in nuc) > 0
        mean = np.mean([r.extra["n_nuclear"] for r in res])
        assert abs(mean - rate * 200.0) < 4.5 * np.sqrt(rate * 200.0 / 400)
    off = [_run(rng, path, T0, decays=False, photonuclear="mean_loss") for _ in range(50)]
    assert all((r.sec["process"] != V.NUCLEAR).all() and r.extra.get("n_nuclear", 0) == 0 for r in off)


def test_pair_xs_switch():
    for tk in (1.0e3, 1.1e3):
        assert V.rates(M.COPPER, tk, 80.0, "table")[2] < V.rates(M.COPPER, tk, 80.0, "model")[2]
    np.testing.assert_allclose(V.rates(M.COPPER, 3e4, 80.0, "table")[2], V.rates(M.COPPER, 3e4, 80.0, "model")[2],
                               rtol=0.01)
    for xs in V.PAIR_XS:
        for tk in (900.0, 1.1e3, 5e3, 3e5):
            assert V.rates(M.COPPER, tk, 80.0, xs)[2] == S.pair_rate_per_mm(M.COPPER, np.array([tk]), 80.0, xs=xs)[0]
    with pytest.raises(ValueError):
        _run(np.random.default_rng(0), V.Path.line(LAYERS[:1]), T0, pair_xs="other")


def test_rad_restricted_cached_by_material_content():
    """The radiative-loss table is cached by material content: a material of the same name but another density gets
    its own table (the loss per mm scales with the density), and a repeated call builds nothing."""
    dense = replace(M.LEAD, rho=2 * M.LEAD.rho)
    a = V.rad_restricted(M.LEAD, CUT, False)
    n = len(V._RAD)
    b = V.rad_restricted(dense, CUT, False)
    assert len(V._RAD) == n + 1
    np.testing.assert_allclose(b, 2 * a, rtol=1e-12)
    V.rad_restricted(dense, CUT, False)
    V.rad_restricted(M.LEAD, CUT, False)
    assert len(V._RAD) == n + 1


def test_t_stop_argument():
    """A muon below t_stop is stopped: a high t_stop stops it at once."""
    r = V.run_muon(np.random.default_rng(0), MATS, V.Path.line(LAYERS[:1]), 500.0, cut=CUT, decays=False,
                   photonuclear="mean_loss", t_stop=1000.0)
    assert r.n_steps == 0 and r.tkin_end == 500.0
