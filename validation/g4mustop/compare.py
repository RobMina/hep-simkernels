"""Muons at rest: mustop and mustop_jax against Geant4 11.3.2 (g4mustop outputs), with the criteria of criteria.json.

  python compare.py commands RUN [--events 500000]       # g4mustop command lines (one per shard) into RUN/commands.txt
  python compare.py draw RUN --arm numpy|jax [--n N]     # kernel draws per case, RUN/arms/<arm>_<dtype>_<case>.npz
                                                         # (the JAX dtype is HEPSIMK_DEVICE_FLOAT's)
  python compare.py compare RUN                          # tests, RUN/summary.json and a markdown table on stdout

Each case is a (material, sign); Geant4 runs it in halves A and B (independent seeds). The null compares A with B;
every arm is compared with A + B. The kernel arms use the material as Geant4 built it (mass fractions, elements and
their molar masses from the run's JSON)."""
import argparse
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
CRIT = json.loads((HERE / "criteria.json").read_text())
CASES = [(m, s) for m in CRIT["materials"] for s in ("mu+", "mu-")]
SEEDS = {"A": 1001, "B": 2002}


def tag(mat, sign):
    return f"{mat.replace('G4_', '').lower()}_{'plus' if sign == 'mu+' else 'minus'}"


# ---------------------------------------------------------------- inputs

def load_g4(run, mat, sign, half):
    import pandas as pd
    b = Path(run) / "g4" / f"{tag(mat, sign)}_{half}"
    df = pd.read_csv(f"{b}.csv")
    meta = json.loads(Path(f"{b}.json").read_text())
    return {"Z": df.Z.to_numpy(int), "A": df.A.to_numpy(int), "decayed": df.decayed.to_numpy(bool),
            "t": df.dt_ns.to_numpy(float), "T": df.T_MeV.to_numpy(float),
            "u": df[["ux", "uy", "uz"]].to_numpy(float)}, meta


def g4_material(meta):
    """The material as Geant4 built it, for mustop.nucleus_weights."""
    m = meta["material"]
    el = {e["symbol"]: (int(round(e["Z"])), e["A_g_mole"]) for e in m["elements"]}
    return SimpleNamespace(name=m["name"], fractions={e["symbol"]: e["mass_fraction"] for e in m["elements"]},
                           elements=el)


def concat(a, b):
    return {k: np.concatenate([a[k], b[k]]) for k in a}


# ---------------------------------------------------------------- stages

def cmd_commands(a):
    run = Path(a.run)
    (run / "g4").mkdir(parents=True, exist_ok=True)
    lines = []
    for mat, sign in CASES:
        for half, seed in SEEDS.items():
            s = seed + 10 * CASES.index((mat, sign))
            lines.append(f"physics=ShieldingM material={mat} particle={sign} T_keV=1 events={a.events} seed={s} "
                         f"out={tag(mat, sign)}_{half}")
    (run / "commands.txt").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} shards -> {run / 'commands.txt'}")


def cmd_draw(a):
    from hepsimkernels import mustop as S
    run = Path(a.run)
    (run / "arms").mkdir(exist_ok=True)
    if a.arm == "numpy":
        dtype = "float64"
    else:
        import jax
        from hepsimkernels import mustop_jax as SJ
        from hepsimkernels import precision as P
        dtype = P.NAME
        mp = jax.jit(SJ.mu_plus_decay, static_argnums=1)
        mm = jax.jit(SJ.mu_minus_at_rest, static_argnums=2)
    for k, (mat, sign) in enumerate(CASES):
        _, meta = load_g4(run, mat, sign, "A")
        g4m = g4_material(meta)
        n = a.n
        if a.arm == "numpy":
            rng = np.random.default_rng(7000 + k + 100 * a.seed)
            r = S.at_rest(rng, np.full(n, 1 if sign == "mu+" else -1), g4m)
            out = dict(Z=r.Z, A=r.A, decayed=r.electron, t=r.time, T=r.T, u=r.direction, rejected=0)
        else:
            key = jax.random.key(9000 + k + 100 * a.seed)
            parts, rej, chunk = [], 0, 50_000
            tables = SJ.nucleus_tables(g4m)
            for i in range(0, n, chunk):
                key, sk = jax.random.split(key)
                m = min(chunk, n - i)
                if sign == "mu+":
                    t, T, d, ok = mp(sk, m)
                    parts.append(dict(Z=np.zeros(m, int), A=np.zeros(m, int), decayed=np.ones(m, bool),
                                      t=np.asarray(t, float), T=np.asarray(T, float), u=np.asarray(d, float)))
                else:
                    r = mm(sk, tables, m)
                    ok = r.accepted
                    parts.append(dict(Z=np.asarray(r.Z, int), A=np.asarray(r.A, int),
                                      decayed=np.asarray(r.decayed, bool), t=np.asarray(r.time, float),
                                      T=np.asarray(r.T, float), u=np.asarray(r.direction, float)))
                rej += int((~np.asarray(ok)).sum())
            out = {kk: np.concatenate([p[kk] for p in parts]) for kk in parts[0]}
            out["rejected"] = rej
        np.savez_compressed(run / "arms" / f"{a.arm}_{dtype}_{tag(mat, sign)}.npz", **out)
        print(f"{a.arm} {dtype} {mat} {sign}: {n} draws, rejected lanes {out['rejected']}")


# ---------------------------------------------------------------- tests

ALPHA_Z = float(2 * stats.norm.sf(CRIT["z_max"]))


def p_z(z):
    return float(2 * stats.norm.sf(abs(z)))


def t_prop(k1, n1, k2, n2):
    """Two binomial fractions: z with the combined sigma (each sample's own variance)."""
    p1, p2 = k1 / n1, k2 / n2
    s = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return (p1 - p2) / s if s > 0 else (0.0 if p1 == p2 else math.inf)


def t_mean(x1, x2):
    """Exponential MLE (mean) of two samples, z with sigma tau / sqrt(n) each."""
    m1, m2 = x1.mean(), x2.mean()
    return (m1 - m2) / math.sqrt(m1 ** 2 / x1.size + m2 ** 2 / x2.size)


def chi2_two(x1, x2, edges, min_count):
    """Two-sample chi2 on fixed bins (overflow appended), merging adjacent bins below min_count combined."""
    h1 = np.histogram(np.clip(x1, edges[0], np.nextafter(edges[-1], edges[0])), edges)[0].astype(float)
    h2 = np.histogram(np.clip(x2, edges[0], np.nextafter(edges[-1], edges[0])), edges)[0].astype(float)
    m1, m2 = [], []
    a1 = a2 = 0.0
    for u, v in zip(h1, h2):
        a1, a2 = a1 + u, a2 + v
        if a1 + a2 >= min_count:
            m1.append(a1); m2.append(a2); a1 = a2 = 0.0
    if a1 + a2 and m1:
        m1[-1] += a1; m2[-1] += a2
    m1, m2 = np.array(m1), np.array(m2)
    N1, N2 = m1.sum(), m2.sum()
    c = (((math.sqrt(N2 / N1) * m1 - math.sqrt(N1 / N2) * m2) ** 2) / (m1 + m2)).sum()
    dof = m1.size - 1
    return c, float(stats.chi2.sf(c, dof)) if dof > 0 else 1.0


def chi2_uniform(x, lo, hi, nb):
    h = np.histogram(x, np.linspace(lo, hi, nb + 1))[0]
    e = h.sum() / nb
    c = ((h - e) ** 2 / e).sum()
    return c, float(stats.chi2.sf(c, nb - 1))


def tests(ref, arm, sign):
    """[(name, statistic, p, passed)] of one arm against the reference sample (both dicts of arrays)."""
    out = []
    zcut, pcut = CRIT["z_max"], CRIT["p_min"]

    def z(name, val):
        out.append((name, float(val), p_z(val), abs(val) < zcut, ALPHA_Z))

    def p(name, val, pv):
        out.append((name, float(val), pv, pv > pcut, pcut))

    n1, n2 = ref["t"].size, arm["t"].size
    if sign == "mu-":
        z("C1 decay fraction", t_prop(ref["decayed"].sum(), n1, arm["decayed"].sum(), n2))
        zs = np.unique(ref["Z"])
        if zs.size == 1:                  # one element: the per-element C1 is the material's; C2 per element only
            z(f"C2 lifetime Z={zs[0]}", t_mean(ref["t"], arm["t"]))
            zs = zs[:0]
        for zz in zs:
            s1, s2 = ref["Z"] == zz, arm["Z"] == zz
            if s1.sum() >= CRIT["min_class"] and s2.sum() >= CRIT["min_class"]:
                z(f"C1 decay fraction Z={zz}", t_prop(ref["decayed"][s1].sum(), s1.sum(),
                                                       arm["decayed"][s2].sum(), s2.sum()))
                z(f"C2 lifetime Z={zz}", t_mean(ref["t"][s1], arm["t"][s2]))
        isos = sorted(set(zip(ref["Z"], ref["A"])) | set(zip(arm["Z"], arm["A"])))
        for zz, aa in (isos if len(isos) > 1 else []):    # a single nucleus has fraction 1 in both
            k1 = ((ref["Z"] == zz) & (ref["A"] == aa)).sum()
            k2 = ((arm["Z"] == zz) & (arm["A"] == aa)).sum()
            z(f"C4 fraction Z={zz} A={aa}", t_prop(k1, n1, k2, n2))
    else:
        z("C2 lifetime", t_mean(ref["t"], arm["t"]))
    ks = stats.ks_2samp(ref["t"], arm["t"])
    p("C2 time KS", ks.statistic, float(ks.pvalue))
    e1, e2 = ref["decayed"], arm["decayed"]
    edges = np.linspace(0, CRIT["T_max_MeV"], CRIT["T_bins"] + 1)
    edges = np.append(edges, np.inf)
    c, pv = chi2_two(ref["T"][e1], arm["T"][e2], edges, CRIT["min_bin_count"])
    p("C3 electron T chi2", c, pv)
    if sign == "mu-":                     # electrons per stop (mu+: one per stop by construction)
        r1, r2 = e1.sum() / n1, e2.sum() / n2
        z("C3 electrons per stop", (r1 - r2) / math.sqrt(r1 / n1 + r2 / n2))
    u1, u2 = ref["u"][e1], arm["u"][e2]
    phi1, phi2 = np.arctan2(u1[:, 1], u1[:, 0]), np.arctan2(u2[:, 1], u2[:, 0])
    nb = CRIT["iso_bins"]
    for nm, x in (("cos", u2[:, 2]), ("phi", phi2)):
        lo, hi = (-1, 1) if nm == "cos" else (-math.pi, math.pi)
        c, pv = chi2_uniform(x, lo, hi, nb)
        p(f"C5 {nm} uniform", c, pv)
    for nm, x, y, lo, hi in (("cos", u1[:, 2], u2[:, 2], -1, 1), ("phi", phi1, phi2, -math.pi, math.pi)):
        c, pv = chi2_two(x, y, np.linspace(lo, hi, nb + 1), CRIT["min_bin_count"])
        p(f"C5 {nm} two-sample", c, pv)
    return out


def cmd_compare(a):
    run = Path(a.run)
    arms = sorted({f.name.split("_")[0] + "_" + f.name.split("_")[1] for f in (run / "arms").glob("*.npz")})
    res = {"null": [], **{arm: [] for arm in arms}}
    g4info = {}
    for mat, sign in CASES:
        A, ma = load_g4(run, mat, sign, "A")
        B, mb = load_g4(run, mat, sign, "B")
        g4info[tag(mat, sign)] = {"geant4": ma["geant4"], "processes": [ma["processes"], mb["processes"]],
                                  "no_at_rest": ma["no_at_rest"] + mb["no_at_rest"],
                                  "decay_without_electron": ma["decay_without_electron"] + mb["decay_without_electron"]}
        # the null also checks Geant4's own isotropy (the uniform tests run on its second sample)
        res["null"] += [(tag(mat, sign),) + t for t in tests(A, B, sign)]
        AB = concat(A, B)
        for arm in arms:
            d = dict(np.load(run / "arms" / f"{arm}_{tag(mat, sign)}.npz"))
            d["decayed"] = d["decayed"].astype(bool)
            rej = int(d.pop("rejected"))
            if rej:                       # a lane that never accepted fails the arm outright
                res[arm].append((tag(mat, sign), "rejected lanes", float(rej), 0.0, False, 0.0))
            res[arm] += [(tag(mat, sign),) + t for t in tests(AB, d, sign)]
    summary = {"criteria": CRIT, "g4": g4info, "arms": {}}
    print("| arm | tests | failures | expected | allowed | min p | pass |\n|---|---:|---:|---:|---:|---:|---|")
    for arm, rows in res.items():
        nf = sum(not r[-2] for r in rows)
        pmin = min(r[3] for r in rows)
        expected = sum(r[-1] for r in rows)          # false failures expected by chance: sum of the tests' alphas
        allowed = int(stats.poisson.ppf(CRIT["count_quantile"], expected))
        ok = nf <= allowed and pmin >= CRIT["p_floor"]
        summary["arms"][arm] = {"tests": len(rows), "failures": nf, "expected": expected, "allowed": allowed,
                                "min_p": pmin, "pass": bool(ok), "failed": [r[:2] + (r[3],) for r in rows if not r[-2]],
                                "rows": rows}
        print(f"| {arm} | {len(rows)} | {nf} | {expected:.1f} | {allowed} | {pmin:.2g} | {'yes' if ok else 'NO'} |")
    (run / "summary.json").write_text(json.dumps(summary, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("commands"); c.add_argument("run"); c.add_argument("--events", type=int, default=500_000)
    d = sp.add_parser("draw"); d.add_argument("run"); d.add_argument("--arm", choices=["numpy", "jax"], required=True)
    d.add_argument("--n", type=int, default=1_000_000)
    d.add_argument("--seed", type=int, default=0, help="offset of the arm seeds (a rerun with fresh seeds)")
    m = sp.add_parser("compare"); m.add_argument("run")
    a = ap.parse_args()
    {"commands": cmd_commands, "draw": cmd_draw, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    main()
