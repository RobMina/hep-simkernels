"""Unit tests: muonNuclear rate, EM vertex and e+-/gamma library (munuclear), the NumPy reference of Geant4 11.3.2.

Rates against direct integrations of the same double-differential cross section and against Geant4's own values;
the eps draw against the model's table; the t loop's acceptance; the library's checks; the sampled e+-/gamma against
the held-out Geant4 summaries of validation/g4munucl/record.json (other muon energies and seeds than the library's)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hepsimkernels import materials as M                                   # noqa: E402
from hepsimkernels import muradiative as R                                 # noqa: E402
from hepsimkernels import munuclear as N                                   # noqa: E402

MMU = N.MMU
RECORD = ROOT / "validation" / "g4munucl" / "record.json"
sys.path.insert(0, str(RECORD.parent))
import compare as CP                                                       # noqa: E402
SYM = {z: s for s, (z, a) in M.ELEMENTS.items()}

# Geant4 11.3.2 ShieldingM, G4HadronicProcessStore::GetCrossSectionPerAtom of muonNuclear for mu- [mm2]
# (munucl xs; T in MeV): filled from the campaign's xs run
G4_XS = json.loads((ROOT / "validation" / "g4munucl" / "xs_points.json").read_text())["rows"]


def element_material(z):
    return M.Material(f"munucl_test_{z}", 2.0, 100.0, {SYM[z]: 1.0})


def test_xs_nodes_are_the_integral_of_the_double_differential():
    for z in (6, 13, 26, 82):
        nodes, val = N.xs_table(z)
        A = next(a for zz, a in M.ELEMENTS.values() if zz == z)
        for t in nodes[::10]:
            E = t + MMU
            eps = np.geomspace(N.CUT_FIXED * (1 + 1e-12), E - 0.5 * N.MP, 200001)
            ref = np.trapezoid(R.nuclear_dxs(E, eps, A), eps)
            # the model's 4-digit Gauss nodes and weights: 2e-3
            assert abs(N._xs_micro(t, A)[0] / ref - 1) < 2e-3, (z, t)


def test_xs_log_vector_interpolation_and_clamps():
    nodes, val = N.xs_table(13)
    mid = np.sqrt(nodes[3] * nodes[4])
    f = (mid - nodes[3]) / (nodes[4] - nodes[3])
    assert N.nuclear_xs_atom(mid, 13) == pytest.approx(val[3] + f * (val[4] - val[3]), rel=1e-14)
    assert N.nuclear_xs_atom(300.0, 13) == val[0]            # below 1 GeV: the first node (the vector's clamp)
    assert N.nuclear_xs_atom(1e9, 13) == val[-1]
    assert N.nuclear_xs_atom(1e10, 13) == val[N.XS_ABOVE]     # above 1 PeV: the node Geant4 11.3.2 returns
    assert N.nuclear_xs_atom(1e5, 94) == N.nuclear_xs_atom(1e5, 92)


def test_xs_matches_geant4():
    rel = [abs(N.nuclear_xs_atom(t, z) / s - 1) for z, t, s, *_ in G4_XS if s > 0]
    assert max(rel) < 1e-6, max(rel)
    am = json.loads((ROOT / "validation" / "g4munucl" / "xs_points.json").read_text())["atomic_mass_amu"]
    assert {int(k): v for k, v in am.items()} == N.G4_ATOMIC_MASS
    assert set(N.G4_ATOMIC_MASS) == {z for z, _ in M.ELEMENTS.values()}


def test_rate_per_mm_sums_the_elements():
    mat = M.CESIUM_IODIDE
    t = np.geomspace(500.0, 1e8, 30)
    want = sum(n * N.nuclear_xs_atom(t, Z) for Z, A, n in N._atoms(mat))
    np.testing.assert_allclose(N.nuclear_rate_per_mm(mat, t), want, rtol=1e-14)


def test_tdat_nearest_node():
    assert N.TDAT.size == 73
    assert N.tdat_node(1.4e3) == 0 and N.tdat_node(1.5e3) == 1            # ln: 1.5 is nearer 2 than 1 (sqrt 2)
    assert N.tdat_node(9.6e3) == 9                                         # 1e4 (index 9) is nearer than 9e3
    assert N.tdat_node(700.0) == 0 and N.tdat_node(1e12) == 72


def test_sampling_table_is_a_cdf():
    cum, X = N.sampling_table()
    assert cum.shape == (73, 800) and X.shape == (801,)
    assert np.all(np.diff(cum, axis=1) >= 0) and np.all(cum[:, -1] == 1.0) and np.all(cum[:, 0] > 0)
    assert X[-1] == 0.0 and X[0] == pytest.approx(-5.0 + 2.5 / 800)


@pytest.mark.parametrize("tk", [2e3, 3.3e4, 1e6])
def test_eps_follows_the_table(tk):
    """y = ln x is drawn bin by bin with the table's probabilities, uniform between the bin's X and the next."""
    n = 400_000
    rng = np.random.default_rng(3)
    eps = N.sample_eps(rng, np.full(n, tk))
    epmax = tk + MMU - 0.5 * N.MP
    assert eps.min() > N.CUT_FIXED and eps.max() <= epmax * (1 + 1e-12)
    y = np.log(np.log(eps / N.CUT_FIXED) / np.log(epmax / N.CUT_FIXED))
    cum, X = N.sampling_table()
    pr = np.diff(np.concatenate([[0.0], cum[N.tdat_node(tk)]]))
    h, _ = np.histogram(y, X)
    from scipy import stats
    groups = np.array_split(np.arange(800), 80)               # 80 groups of 10 bins
    hh = np.array([h[g].sum() for g in groups])
    ee = np.array([pr[g].sum() for g in groups]) * n
    keep = ee > 5
    chi2 = np.sum((hh[keep] - ee[keep]) ** 2 / ee[keep])
    assert stats.chi2.sf(chi2, keep.sum() - 1) > 1e-3


@pytest.mark.parametrize("tk", [700.0, 3e3, 1e5, 1e7])
def test_t_loop_acceptance_and_range(tk):
    """The device twin's fixed rounds rely on an acceptance above 1/2 (checked here on the model's own loop)."""
    rng = np.random.default_rng(4)
    n = 50_000
    eps = N.sample_eps(rng, np.full(n, tk))
    tot = tk + MMU
    yy = eps / tot
    tmin = MMU ** 2 * yy * yy / (1 - yy)
    tmax = 2 * N.MP * eps
    t = N.sample_t(rng, np.full(n, tk), eps)
    assert np.all(t >= tmin * (1 - 1e-9)) and np.all(t <= tmax * (1 + 1e-9))
    # acceptance: mean of min(1, max(0, rej)) over proposals
    t1 = N.CUT_FIXED ** 2
    t2 = eps * eps
    w1, w2 = tmax * t1, tmax + t1
    w3 = tmax * (tmin + t1) / (tmin * w2)
    prop = w1 / (w2 * np.exp(rng.random(n) * np.log(w3)) - tmax)
    y1, y2 = 1 - yy, 0.5 * yy * yy
    rej = (1 - prop / tmax) * (y1 * (1 - tmin / prop) + y2) / ((y1 + y2) * (1 - prop / t2))
    assert np.clip(rej, 0, 1).mean() > 0.5


def test_em_vertex_kinematics():
    rng = np.random.default_rng(5)
    tk = np.geomspace(800.0, 1e7, 2000)
    eps, tout, d, q = N.em_vertex(rng, tk)
    np.testing.assert_allclose(eps + tout, tk, rtol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0, rtol=1e-12)
    q2 = np.sum(q * q, axis=1) - eps * eps                   # t = -q^2 > 0: space-like
    assert np.all(q2 > 0)


def test_library_loads_and_is_consistent():
    lib = N.library(N.CI_NAME)
    assert lib.manifest["name"] == N.CI_NAME and lib.manifest["kind"] == "pool"
    assert set(lib.species) == {13, -13} and set(lib.z) == {13, 26, 29, 82}
    assert lib.rec_start.size == lib.rec_eps.size == lib.rec_count.size
    assert lib.rec_count.sum() == lib.prod_p.shape[0] == lib.prod_code.size
    assert np.all(np.linalg.norm(lib.prod_p, axis=1) > lib.pmin * (1 - 1e-6))
    nb = lib.edges.size - 1
    e = np.log(lib.rec_eps)
    for iz in range(lib.z.size * lib.species.size):          # every record sits in its own bin
        for ib in range(nb):
            s, c = lib.cell_start[iz * nb + ib], lib.cell_count[iz * nb + ib]
            if c:
                assert np.all((e[s:s + c] >= lib.edges[ib] - 1e-12) & (e[s:s + c] < lib.edges[ib + 1] + 1e-12))
    assert np.any(np.isclose(lib.edges, np.log(N.BERTINI_MAX)))
    s0, s1, key, seg = N.segments(lib)                       # a row's records ascend in eps on each side of 10 GeV
    for r in range(s0.shape[0]):
        for side in (0, 1):
            x = lib.rec_eps[s0[r, side]:s1[r, side]]
            assert x.size and np.all(np.diff(x) >= 0)
            assert np.all((x >= N.BERTINI_MAX) == bool(seg[r, side] % 2))


def test_nearest_draws_stay_close_in_eps():
    """The default draw takes one of the NEIGHBOURS records nearest in ln eps on its side of 10 GeV; select="bin"
    takes any record of the bin."""
    lib = N.library(N.CI_NAME)
    rng = np.random.default_rng(8)
    row = N.library_row(lib, 29, 13)
    eps = np.exp(rng.uniform(np.log(300.0), np.log(3e6), 20_000))
    rec = N._pick_nearest(rng, lib, np.full(eps.size, row), eps)
    s0, s1, _, _ = N.segments(lib)
    side = (eps >= N.BERTINI_MAX).astype(int)
    assert np.all((rec >= s0[row, side]) & (rec < s1[row, side]))
    x = np.log(lib.rec_eps)
    a, b = s0[row, 0], s1[row, 0]
    pos = np.searchsorted(lib.rec_eps[a:b], eps[side == 0]) + a
    lo = np.clip(pos - N.NEIGHBOURS // 2, a, b - N.NEIGHBOURS)             # the window, clipped to the range
    assert np.all((rec[side == 0] >= lo) & (rec[side == 0] < lo + N.NEIGHBOURS))
    near = np.abs(x[rec] - np.log(eps))
    rb = N._pick_records(rng, lib, np.full(eps.size, row), N.eps_bin(lib, eps), 10)
    assert np.median(near) < 0.75 * np.median(np.abs(x[rb] - np.log(eps)))     # CI copy: 50 per bin
    with pytest.raises(ValueError):
        N.sample_nuclear(rng, M.COPPER, eps, lib=lib, select="mean")


@pytest.mark.parametrize("bpd", N.BINS_PER_DECADE)
def test_merged_cells_cover_the_pool(bpd):
    lib = N.library(N.CI_NAME)
    inv, start, count = N.merged_cells(lib, bpd)
    assert np.all(count > 0)
    assert inv.max() + 1 == start.shape[1]


def test_sample_nuclear_outputs():
    rng = np.random.default_rng(6)
    mat = M.ALUMINIUM
    tk = np.concatenate([np.full(100, 400.0), np.geomspace(1e3, 1e7, 5000)])
    lib = N.library(N.CI_NAME)
    s = N.sample_nuclear(rng, mat, tk, lib=lib)
    assert np.all(s.eps[:100] == 0) and not np.any(s.lane < 100)            # below T_ACTIVE: nothing happens
    assert np.all(s.eps[100:] > N.CUT_FIXED)
    pm = np.linalg.norm(s.p, axis=1)
    assert np.all(pm > N.CUT) and set(np.unique(s.pdg)) <= {22, 11, -11}
    assert np.all(np.abs(s.cos_mu) <= 1 + 1e-12)
    np.testing.assert_allclose(np.linalg.norm(s.q_dir, axis=1), 1.0, rtol=1e-12)
    off = N.sample_nuclear(np.random.default_rng(6), mat, tk, library=False, lib=lib)
    assert off.lane.size == 0 and np.all(off.eps[100:] > 0)
    with pytest.raises(ValueError):
        N.sample_nuclear(rng, mat, tk, cut=1.0, lib=lib)
    with pytest.raises(KeyError):                            # no pool of its own: refused, no substitute
        N.sample_nuclear(rng, M.TUNGSTEN, tk, lib=lib)


def test_scale_keeps_the_energy_fraction():
    """With scaling, the e+-/gamma energy over eps does not depend on where eps falls inside its bin."""
    rng = np.random.default_rng(7)
    lib = N.library(N.CI_NAME)
    s = N.sample_nuclear(rng, M.COPPER, np.full(200_000, 2e5), cut=lib.pmin, lib=lib)
    esum = np.bincount(s.lane, weights=s.energy, minlength=s.eps.size)
    assert np.all(esum <= s.eps * 1.3 + 1e-9)


def _record():
    if not RECORD.exists():
        pytest.skip("no validation record")
    return json.loads(RECORD.read_text())


def _points():
    if not RECORD.exists():
        return []
    return [(p["muon"], p["z"], p["T_GeV"]) for p in json.loads(RECORD.read_text())["points"]]


@pytest.mark.parametrize("mu,z,tgev", _points())
def test_heldout_geant4_summaries(mu, z, tgev):
    """The default kernel against Geant4's held-out summary numbers at muon energies the library was not built on:
    mean multiplicity above 80 MeV/c and gamma fraction (z < 5 with both errors), quantiles of log10 eps / T, log10
    E and log10 (1 - cos) to the muon (within 5 combined bootstrap errors plus 0.02). Per-secondary errors resample
    whole interactions (their secondaries are correlated), and the kernel's errors are scaled by the root of the
    design effect the record gives for its library reuse."""
    pt = next(p for p in _record()["points"] if p["muon"] == mu and p["z"] == z and p["T_GeV"] == tgev)
    g = pt["g4"]
    n = max(g["n"], 20_000)
    rng = np.random.default_rng(z * 7 + int(tgev))
    tk = np.full(n, tgev * 1e3)
    s = N.sample_nuclear(rng, element_material(z), tk, mu_pdg=mu)
    deff = (pt["arms"].get("numpy") or {}).get("deff") or 1.0
    mult = np.bincount(s.lane, minlength=n)
    boot = np.random.default_rng(1)
    zm = (mult.mean() - g["mean_mult"]) / np.hypot(g["err_mean_mult"], mult.std() * np.sqrt(deff / n))
    assert abs(zm) < 5, (mult.mean(), g["mean_mult"])
    if g["gamma_fraction"] is not None and s.pdg.size:
        f = (s.pdg == 22).mean()
        ef = CP.cluster_fraction_error(s.pdg == 22, mult, boot, nb=40)
        zf = (f - g["gamma_fraction"]) / np.hypot(g["err_gamma_fraction"], ef * np.sqrt(deff))
        assert abs(zf) < 5
    obs = dict(leps=np.log10(s.eps / tk), lE=np.log10(s.energy), lang=np.log10(np.maximum(1 - s.cos_mu, 1e-9)))
    for k, a in obs.items():
        if g[f"q_{k}"] is None or a.size < 100 or g[f"qerr_{k}"] is None:
            continue
        q = np.quantile(a, [0.1, 0.5, 0.9])
        if k == "leps":
            qerr = np.std([np.quantile(boot.choice(a, a.size), [0.1, 0.5, 0.9]) for _ in range(40)], axis=0)
        else:
            qerr = CP.cluster_quantile_errors(a, mult, [0.1, 0.5, 0.9], boot, nb=40)
        tol = 5 * np.hypot(np.asarray(g[f"qerr_{k}"]), qerr * np.sqrt(deff)) + 0.02
        assert np.all(np.abs(q - np.asarray(g[f"q_{k}"])) < tol), (k, q, g[f"q_{k}"])
