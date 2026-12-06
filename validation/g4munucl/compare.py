"""Held-out comparison of munuclear (NumPy and JAX, every switch) with Geant4 muonNuclear, and the speed of each arm.

    python validation/g4munucl/compare.py RUN_DIR --library LIB.npz --xs XS.json [--arms numpy,device,switches]
        [--criteria validation/g4munucl/criteria.json] --output record.json
    python validation/g4munucl/compare.py --combine rec_*.json --output record.json

RUN_DIR holds the munucl vertex shards (campaign.py names: heldout_<mum|mup>_z<Z>_t<T>GeV_<shard>.txt and their
.time files).
Per held-out point (muon sign, element, muon energy) and arm, on as many interactions as Geant4 recorded:
  * observables: log10 eps / T, log10 (1 - cos) of the muon, the multiplicity of e+-/gamma above the cut (80 MeV/c),
    their log10 energy, log10 (1 - cos) to the incoming muon, the gamma fraction, and the e+-/gamma energy above the
    cut over eps;
  * tests: two-sample chi2 of each histogram (bins with at least 10 entries in the two samples together), z tests of
    the mean multiplicity and of the gamma fraction; the null arm is Geant4's even events against its odd events;
  * summary numbers kept for the unit tests (tests/test_munuclear.py): Geant4's mean multiplicity, gamma fraction and
    quantiles, with their statistical errors (no histograms are stored).
Arms: null; numpy (default switches); device64 / device32 (munuclear_jax, default switches); and the switches
(numpy, SWITCHES): library off; select "bin" at bins_per_decade 10, 5, 2, 1; 8 and 128 neighbours; scale off. mu- and
mu+ points are compared each with its own pools. Angles are taken from transverse components (one_minus_cos).
Speed: seconds per interaction of each arm (one batch of 200k lanes, warm for JAX) and of Geant4 (shard wall time
less the start-up, the shortest shard's time, over its interactions). The rate: Geant4's cross sections (xs.json)
against munuclear.nuclear_xs_atom. Everything written is summary statistics.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hepsimkernels import materials as M          # noqa: E402
from hepsimkernels import munuclear as N          # noqa: E402
from hepsimkernels import musecondaries as S      # noqa: E402

CUT = 80.0
SWITCHES = {"library_off": dict(library=False), "select_bin": dict(select="bin"),
            "bins5": dict(select="bin", bins_per_decade=5), "bins2": dict(select="bin", bins_per_decade=2),
            "bins1": dict(select="bin", bins_per_decade=1), "nn8": dict(neighbours=8), "nn128": dict(neighbours=128),
            "scale_off": dict(scale=False)}
DEV_LANES = 10240                                 # device lanes per held-out point (padded; the first n are used)
SYM = {z: s for s, (z, a) in M.ELEMENTS.items()}
EDGES = dict(
    leps=np.linspace(np.log10(N.CUT_FIXED), 7.0, 49),     # log10 eps [MeV]; divided by T below
    lmu=np.linspace(-14.0, 0.0, 57),
    mult=np.arange(-0.5, 40.5, 1.0),
    lE=np.linspace(np.log10(CUT), 7.0, 61),
    lang=np.linspace(-9.0, np.log10(2.0), 61),
    frac=np.linspace(0.0, 1.5, 61),
)


def element_material(z):
    """A one-element Material (rates per mm are proportional to its density; ratios are density-free)."""
    return M.Material(f"munucl_el_{z}", 1.0, 100.0, {SYM[z]: 1.0})


def one_minus_cos(v):
    """1 - cos of the angle of the vectors v [m, 3] to +z (the incoming muon), from the transverse components:
    pT^2 / (|v| (|v| + v_z)) keeps its precision where 1 - v_z / |v| cancels (the shards print 9 digits)."""
    v = np.asarray(v, float).reshape(-1, 3)
    pt2 = v[:, 0] ** 2 + v[:, 1] ** 2
    m = np.sqrt(pt2 + v[:, 2] ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(v[:, 2] > 0, pt2 / (m * (m + v[:, 2])), 1.0 - v[:, 2] / m)


def observables(eps, tin, mu_dir, lane, energy, p, is_gamma, n):
    """Per-interaction and per-secondary arrays of one arm (muons in along +z)."""
    mult = np.bincount(lane, minlength=n)
    esum = np.bincount(lane, weights=energy, minlength=n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return dict(leps=np.log10(eps / tin) + 0.0, lmu=np.log10(np.maximum(one_minus_cos(mu_dir), 1e-14)),
                    mult=mult, lE=np.log10(energy), lang=np.log10(np.maximum(one_minus_cos(p), 1e-9)),
                    frac=esum / eps, gamma=is_gamma, eps=eps)


def from_g4(events):
    eps, tin, mud, lane, en, pv, isg = [], [], [], [], [], [], []
    k = 0
    for e in events:
        if e["z"] == 0:
            continue
        eps.append(e["tin"] - e["tout"])
        tin.append(e["tin"])
        mud.append(e["u"])
        for pdg, _, _, px, py, pz in e["prods"]:
            p = np.sqrt(px * px + py * py + pz * pz)
            if p > CUT:
                m = 0.0 if pdg == 22 else S.ME
                lane.append(k)
                en.append(np.sqrt(p * p + m * m))
                pv.append((px, py, pz))
                isg.append(pdg == 22)
        k += 1
    return observables(np.array(eps), np.array(tin), np.array(mud).reshape(-1, 3), np.array(lane, int),
                       np.array(en), np.array(pv).reshape(-1, 3), np.array(isg, bool), k)


def from_numpy(s, tin, n):
    act = s.eps > 0
    if not act.all():
        raise RuntimeError("held-out energies are above T_ACTIVE: every lane must interact")
    return observables(s.eps, tin, s.mu_dir, s.lane, s.energy, s.p, s.pdg == 22, n)


def from_device(o, tin, n):
    mask = np.asarray(o.mask)
    lane = np.nonzero(mask)[0]
    return observables(np.asarray(o.eps, float), tin, np.asarray(o.mu_dir, float), lane,
                       np.asarray(o.energy, float)[mask], np.asarray(o.p, float)[mask],
                       np.asarray(o.pdg)[mask] == 22, n)


def deff(rec):
    """Design effect of the lanes' library records: sum n_r^2 / sum n_r (1: every lane its own record). An arm's
    per-interaction observables are clustered by record, so its effective sample is the lanes over this."""
    r = np.asarray(rec)
    _, c = np.unique(r[r >= 0], return_counts=True)
    return float(np.sum(c.astype(float) ** 2) / c.sum()) if c.size else None


def chi2_two(a, b, edges):
    h1, _ = np.histogram(a, edges)
    h2, _ = np.histogram(b, edges)
    n1, n2 = h1.sum(), h2.sum()
    keep = (h1 + h2) >= 10
    if n1 == 0 or n2 == 0 or keep.sum() < 2:
        return dict(chi2=0.0, ndf=0, p=1.0)
    k1, k2 = np.sqrt(n2 / n1), np.sqrt(n1 / n2)
    c = float(np.sum((k1 * h1[keep] - k2 * h2[keep]) ** 2 / (h1[keep] + h2[keep])))
    ndf = int(keep.sum() - 1)
    return dict(chi2=c, ndf=ndf, p=float(stats.chi2.sf(c, ndf)))


def ztest(m1, s1, m2, s2):
    s = np.hypot(s1, s2)
    z = 0.0 if s == 0 else (m1 - m2) / s
    return dict(a=float(m1), b=float(m2), z=float(z), p=float(2 * stats.norm.sf(abs(z))))


def compare(ref, arm):
    out = {}
    for k, e in EDGES.items():
        if k == "leps":
            continue
        out[k] = chi2_two(ref[k], arm[k], e)
    out["leps"] = chi2_two(ref["leps"], arm["leps"], np.linspace(-6.5, 0.0, 53))
    n1, n2 = ref["mult"].size, arm["mult"].size
    out["mean_mult"] = ztest(ref["mult"].mean(), ref["mult"].std() / np.sqrt(n1), arm["mult"].mean(),
                             arm["mult"].std() / np.sqrt(n2))
    g1, g2 = ref["gamma"], arm["gamma"]
    f1, f2 = (g1.mean() if g1.size else 0.0), (g2.mean() if g2.size else 0.0)
    out["gamma_fraction"] = ztest(f1, np.sqrt(f1 * (1 - f1) / max(g1.size, 1)), f2,
                                  np.sqrt(f2 * (1 - f2) / max(g2.size, 1)))
    out["bias_mean_mult"] = float(arm["mult"].mean() / ref["mult"].mean() - 1) if ref["mult"].mean() > 0 else None
    em1, em2 = np.sum(10 ** ref["lE"]) / n1, np.sum(10 ** arm["lE"]) / n2
    out["bias_em_energy"] = float(em2 / em1 - 1) if em1 > 0 else None
    return out


def cluster_quantile_errors(a, mult, qq, rng, nb=100):
    """Bootstrap errors of the quantiles qq of the per-secondary array a [m], resampling interactions (mult [n]
    secondaries each, a ordered by interaction): the secondaries of one interaction are correlated."""
    a, mult = np.asarray(a), np.asarray(mult)
    start = np.cumsum(mult) - mult
    bs = []
    for _ in range(nb):
        pick = rng.integers(0, mult.size, mult.size)
        c = mult[pick]
        idx = np.repeat(start[pick], c) + (np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c))
        bs.append(np.quantile(a[idx], qq) if idx.size else np.full(len(qq), np.nan))
    return np.nanstd(bs, axis=0)


def cluster_fraction_error(flag, mult, rng, nb=100):
    """Bootstrap error of the fraction of secondaries with flag [m], resampling interactions (mult [n])."""
    flag, mult = np.asarray(flag, float), np.asarray(mult)
    per = np.bincount(np.repeat(np.arange(mult.size), mult), weights=flag, minlength=mult.size)
    f = []
    for _ in range(nb):
        pick = rng.integers(0, mult.size, mult.size)
        f.append(per[pick].sum() / max(mult[pick].sum(), 1))
    return float(np.std(f))


def summary(ref):
    """Geant4 summary numbers with statistical errors (for the unit tests). The errors of per-secondary numbers
    (quantiles of log10 E and of the angle, the gamma fraction) resample whole interactions."""
    n = ref["mult"].size
    q = lambda a, qq: [float(x) for x in np.quantile(a, qq)] if a.size else None
    boot = np.random.default_rng(0)
    QQ = [0.1, 0.5, 0.9]

    def qerr(a, per_secondary):
        if a.size < 20:
            return None
        if per_secondary:
            return [float(x) for x in cluster_quantile_errors(a, ref["mult"], QQ, boot)]
        bs = [np.quantile(boot.choice(a, a.size), QQ) for _ in range(100)]
        return [float(x) for x in np.std(bs, axis=0)]
    g = ref["gamma"]
    return dict(n=int(n), mean_mult=float(ref["mult"].mean()), err_mean_mult=float(ref["mult"].std() / np.sqrt(n)),
                gamma_fraction=float(g.mean()) if g.size else None,
                err_gamma_fraction=cluster_fraction_error(g, ref["mult"], boot) if g.size else None,
                q_leps=q(ref["leps"], QQ), qerr_leps=qerr(ref["leps"], False),
                q_lE=q(ref["lE"], QQ), qerr_lE=qerr(ref["lE"], True),
                q_lang=q(ref["lang"], QQ), qerr_lang=qerr(ref["lang"], True))


def heldout_points(run):
    pts = {}
    for p in sorted(Path(run).glob("heldout_mu*_z*_t*GeV_*.txt")):
        m = re.match(r"heldout_(mum|mup)_z(\d+)_t([\d.e+]+)GeV_(\d+)\.txt", p.name)
        sp = 13 if m.group(1) == "mum" else -13
        pts.setdefault((sp, int(m.group(2)), float(m.group(3))), []).append(p)
    return pts


def g4_seconds(run, xs_log_time=None):
    """Seconds per interaction of Geant4 per point: (wall - start-up) / events, start-up from the shortest shard."""
    rows = []
    for t in Path(run).glob("*.time"):
        line = [x for x in t.read_text().splitlines() if x.startswith("TIME ")]
        if not line:
            continue
        v = line[-1].split()
        stem = Path(v[1]).stem
        txt = Path(run) / f"{stem}.txt"
        n = sum(1 for x in open(txt) if x.startswith("E ")) if txt.exists() else 0
        rows.append((stem, float(v[2]), n, int(v[4])))
    return rows


def factorisation(run, zs=(9, 26, 82), tgev=("1", "1.585", "10", "100", "1000"),
                  windows=((220, 300), (300, 450), (450, 650), (650, 900), (1500, 3000))):
    """The library's assumption that the hadronic vertex depends on (nucleus, eps) only: Geant4's mean e+-/gamma
    multiplicity above the cut and E_em / eps in windows of eps, from training shards of different muon energies
    (mu-), with their errors, and the chi2 of each window's multiplicities across the energies."""
    out = []
    for z in zs:
        per = {}
        for t in tgev:
            files = sorted(Path(run).glob(f"train_mum_z{z:03d}_t{t}GeV_*.txt"))
            if files:
                per[t] = from_g4([e for f in files for e in N.read_shard(f)])
        for lo, hi in windows:
            row = dict(z=z, eps_MeV=[lo, hi], T_GeV=[], n=[], mean_mult=[], err_mean_mult=[], mean_frac=[])
            for t, g in per.items():
                m = (g["eps"] > lo) & (g["eps"] < hi)
                if m.sum() >= 200:
                    row["T_GeV"].append(float(t))
                    row["n"].append(int(m.sum()))
                    row["mean_mult"].append(float(g["mult"][m].mean()))
                    row["err_mean_mult"].append(float(g["mult"][m].std() / np.sqrt(m.sum())))
                    row["mean_frac"].append(float(g["frac"][m].mean()))
            if len(row["n"]) >= 2:
                mu, er = np.array(row["mean_mult"]), np.array(row["err_mean_mult"])
                w = 1 / er ** 2
                c = float(np.sum((mu - np.sum(w * mu) / w.sum()) ** 2 * w))
                row.update(chi2=c, ndf=len(mu) - 1, p=float(stats.chi2.sf(c, len(mu) - 1)))
                out.append(row)
    return out


def arm_numpy(rng, mat, tin, **kw):
    t0 = time.perf_counter()
    s = N.sample_nuclear(rng, mat, tin, **kw)
    return s, time.perf_counter() - t0


def run(args):
    crit = json.loads(Path(args.criteria).read_text())
    lib = N.library(args.library)
    arms = set(args.arms.split(","))
    out = dict(library=dict(name=lib.manifest["name"], content_hash=lib.manifest["content_hash"]),
               criteria=crit, cut_MeV_c=CUT, points=[], speed={}, xs=None, yield_share=[])
    if args.xs:
        xs = json.loads(Path(args.xs).read_text())
        rel = []
        for z, t, s, *_ in xs["rows"]:
            k = float(N.nuclear_xs_atom(t, z))
            if s > 0:
                rel.append(abs(k / s - 1))
        out["xs"] = dict(geant4=xs["geant4"], rows=len(xs["rows"]), max_rel_diff=float(max(rel)))
    dev = None
    if arms & {"device"}:
        import jax
        import jax.numpy as jnp
        from hepsimkernels import munuclear_jax as NJ
        dev = (jax, jnp, NJ)
        # one table of every held-out element and one jitted kernel at a fixed lane count: a point compiles nothing
        dev_z = sorted({k[1] for k in heldout_points(args.run)})
        dev_tab = NJ.table([element_material(z) for z in dev_z], CUT, lib=lib)
        dev_f = jax.jit(NJ.sample)
    timing = {}
    for (sp, z, tgev), files in sorted(heldout_points(args.run).items()):
        events = [e for f in files for e in N.read_shard(f)]
        ev_even = [e for i, e in enumerate(events) if i % 2 == 0]
        ev_odd = [e for i, e in enumerate(events) if i % 2 == 1]
        g4 = from_g4(events)
        n = g4["mult"].size
        tin = np.full(n, tgev * 1e3)
        mat = element_material(z)
        pt = dict(muon=sp, z=z, T_GeV=tgev, interactions=int(n), g4=summary(g4), arms={})
        if "null" in arms:
            pt["arms"]["null"] = compare(from_g4(ev_even), from_g4(ev_odd))
        rng = np.random.default_rng(1000 * z + int(tgev) + (7 if sp < 0 else 0))
        variants = {"numpy": {}} if "numpy" in arms else {}
        if "switches" in arms:
            variants.update(SWITCHES)
        for name, kw in variants.items():
            s, dt = arm_numpy(rng, mat, tin, lib=lib, mu_pdg=sp, **kw)
            pt["arms"][name] = compare(g4, from_numpy(s, tin, n))
            pt["arms"][name]["deff"] = deff(s.rec)
            timing.setdefault(name, []).append((n, dt))
        if dev is not None:
            jax, jnp, NJ = dev
            npad = max(DEV_LANES, -(-n // 1024) * 1024)
            for dname, dtp in (("device64", jnp.float64), ("device32", jnp.float32)):
                u = jnp.tile(jnp.asarray([0.0, 0.0, 1.0], dtp), (npad, 1))
                o = dev_f(jax.random.PRNGKey(z * 100 + int(tgev) % 97 + (5 if sp < 0 else 0)), dev_tab,
                          jnp.full(npad, tgev * 1e3, dtp), u, jnp.full(npad, dev_z.index(z), jnp.int32),
                          jnp.full(npad, sp < 0))
                o = type(o)(*(np.asarray(x)[:n] for x in o))
                pt["arms"][dname] = compare(g4, from_device(o, tin, n))
                pt["arms"][dname]["deff"] = deff(o.rec)
        out["points"].append(pt)
        # e+-/gamma above the cut per mm: muonNuclear against muIoni deltas + muBrems photons above the cut + muPairProd
        # pairs above it (one per pair) -- the share of the muon's hard e+-/gamma lost with the library off
        T = tgev * 1e3
        nuc = float(N.nuclear_rate_per_mm(mat, T)) * float(g4["mult"].mean())
        em = float(S.delta_rate_per_mm(mat, T, CUT) + S.brems_rate_per_mm(mat, T, CUT)
                   + S.pair_rate_per_mm(mat, T, CUT))
        out["yield_share"].append(dict(muon=sp, z=z, T_GeV=tgev, nuclear_per_mm=nuc, em_processes_per_mm=em,
                                       nuclear_share=nuc / (nuc + em)))
    # speed: one large batch per arm
    big = 200_000
    mat = element_material(26 if 26 in lib.z else int(lib.z[0]))
    tin = np.exp(np.random.default_rng(5).uniform(np.log(1e3), np.log(1e7), big))
    for name, kw in [("numpy", {})] + list(SWITCHES.items()):
        if name not in timing and not (name == "numpy" and "numpy" in arms):
            if "switches" not in arms:
                continue
        _, dt = arm_numpy(np.random.default_rng(6), mat, tin, lib=lib, **kw)
        out["speed"][name] = dict(lanes=big, seconds=dt, s_per_interaction=dt / big)
    if dev is not None:
        jax, jnp, NJ = dev
        for dname, dtp in (("device64", jnp.float64), ("device32", jnp.float32)):
            for sw, kw in (("", {}), ("_library_off", dict(library=False)), ("_select_bin", dict(select="bin"))):
                tab = NJ.table([mat], CUT, lib=lib, **kw)
                f = jax.jit(NJ.sample)
                u = jnp.tile(jnp.asarray([0.0, 0.0, 1.0], dtp), (big, 1))
                args_ = (tab, jnp.asarray(tin, dtp), u, jnp.zeros(big, jnp.int32))
                jax.block_until_ready(f(jax.random.PRNGKey(0), *args_).eps)
                t0 = time.perf_counter()
                jax.block_until_ready(f(jax.random.PRNGKey(1), *args_).eps)
                dt = time.perf_counter() - t0
                out["speed"][dname + sw] = dict(lanes=big, seconds=dt, s_per_interaction=dt / big, K=tab.K)
    out["factorisation"] = factorisation(args.run)
    rows = g4_seconds(args.run)
    if rows:
        start = min(r[1] for r in rows if r[2] > 0) if args.g4_startup is None else args.g4_startup
        per = [(r[1] - start) / r[2] for r in rows if r[2] > 0 and r[0].startswith("heldout")]
        out["speed"]["geant4"] = dict(shards=len(rows), startup_s=start, s_per_interaction=float(np.mean(per)),
                                      core_s_total=float(sum(r[1] for r in rows)), max_rss_kB=max(r[3] for r in rows))
    verdict(out)
    Path(args.output).write_text(json.dumps(out, indent=1) + "\n")


def verdict(out):
    """Bonferroni over every test of an arm: pass if the corrected minimum p is at least the criteria's alpha."""
    crit = out["criteria"]
    alpha = crit["alpha"]
    lined = set(crit["arms_with_pass_line"])
    res = {}
    for pt in out["points"]:
        for arm, r in pt["arms"].items():
            ps = [v["p"] for k, v in r.items() if isinstance(v, dict) and "p" in v]
            res.setdefault(arm, []).extend(ps)
    out["verdict"] = {arm: dict(tests=len(ps), bonferroni_min_p=float(min(1.0, min(ps) * len(ps))) if ps else None,
                                result=("pass" if ps and min(1.0, min(ps) * len(ps)) >= alpha else "fail")
                                if arm in lined else "no pass line")
                      for arm, ps in res.items()}


TESTS = ("lmu", "mult", "lE", "lang", "frac", "leps", "mean_mult", "gamma_fraction")


def arm_summary(out):
    """Per arm over every point: tests failing alpha after Bonferroni (by observable and by muon energy), and the
    median and largest |bias| of the mean multiplicity and of the e+-/gamma energy above the cut."""
    res = {}
    alpha = out["criteria"]["alpha"]
    arms = sorted({a for pt in out["points"] for a in pt["arms"]})
    for arm in arms:
        rows = [(pt, pt["arms"][arm]) for pt in out["points"] if arm in pt["arms"]]
        ntest = sum(1 for _, r in rows for k in TESTS if k in r)
        fail_obs, fail_t = {}, {}
        for pt, r in rows:
            for k in TESTS:
                if k in r and r[k]["p"] * ntest < alpha:
                    fail_obs[k] = fail_obs.get(k, 0) + 1
                    fail_t[str(pt["T_GeV"])] = fail_t.get(str(pt["T_GeV"]), 0) + 1
        bm = np.array([abs(r["bias_mean_mult"]) for _, r in rows if r["bias_mean_mult"] is not None])
        be = np.array([abs(r["bias_em_energy"]) for _, r in rows if r["bias_em_energy"] is not None])
        med = (lambda a: dict(median=float(np.median(a)), max=float(np.max(a))) if a.size else None)
        res[arm] = dict(tests=ntest, failing=sum(fail_obs.values()), failing_by_observable=fail_obs,
                        failing_by_T_GeV=fail_t, abs_bias_mean_mult=med(bm), abs_bias_em_energy=med(be))
    out["arm_summary"] = res
    return res


def slim(out):
    """The record kept in the repository: per point Geant4's summary and, for the arms with a pass line, the p of each
    test (TESTS order, 3 digits) and the two biases; the switches only in arm_summary; the verdict, speed, rate and
    yield sections as they are."""
    def g(x):
        return None if x is None else float(f"{x:.3g}")
    arm_summary(out)
    keep = set(out["criteria"]["arms_with_pass_line"])
    out["tests"] = list(TESTS)
    for pt in out["points"]:
        pt["arms"] = {arm: dict(p=[g(r[k]["p"]) for k in TESTS], bias_mean_mult=g(r["bias_mean_mult"]),
                                bias_em_energy=g(r["bias_em_energy"]), deff=g(r.get("deff")))
                      for arm, r in pt["arms"].items() if arm in keep}
    return out


def combine(paths, output, slim_record=False):
    recs = [json.loads(Path(p).read_text()) for p in paths]
    out = recs[0]
    by = {(p["muon"], p["z"], p["T_GeV"]): p for p in out["points"]}
    for r in recs[1:]:
        for p in r["points"]:
            k = (p["muon"], p["z"], p["T_GeV"])
            if k in by:
                by[k]["arms"].update(p["arms"])
            else:
                out["points"].append(p)
        out["speed"].update(r["speed"])
        out["xs"] = out["xs"] or r["xs"]
        if not out["yield_share"]:
            out["yield_share"] = r["yield_share"]
    verdict(out)
    if slim_record:
        slim(out)
    Path(output).write_text(json.dumps(out, separators=(",", ":")) + "\n" if slim_record
                            else json.dumps(out, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?")
    ap.add_argument("--library")
    ap.add_argument("--xs")
    ap.add_argument("--arms", default="null,numpy,device,switches")
    ap.add_argument("--criteria", default=str(Path(__file__).with_name("criteria.json")))
    ap.add_argument("--g4-startup", type=float, default=None)
    ap.add_argument("--combine", nargs="+")
    ap.add_argument("--slim", action="store_true", help="with --combine: the repository's record (slim)")
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    if a.combine:
        combine(a.combine, a.output, a.slim)
    else:
        run(a)


if __name__ == "__main__":
    main()
