"""Markdown summary tables of a combined g4musec record (the README's Results section).

    python validation/g4musec/table.py record.json

Arm names in the record: <arm> for the first kernel tree, <arm>_fix and <arm>_g4tab for later trees
(analyze.py --arm-suffix). The current kernel ("latest") takes, per case, the _g4tab arm where it ran (muon cases),
else the _fix arm (the photon and decay kernels are the same in both trees).
"""
from __future__ import annotations

import json
import sys

BASE = [("numpy", "NumPy f64"), ("device_float64", "JAX f64"), ("device_float32", "JAX f32")]
TREES = [("", "42fb224, model pair cross section"), ("_fix", "7f7b76b, 1 − cos"),
         ("_latest", "6343381, 1 − cos and Geant4's pair table")]
PROCS = {"muon": [("muIoni_rate", "delta"), ("muBrems_rate", "brems"), ("muPairProd_rate", "pair")],
         "gamma": [("conv_rate", "conversion"), ("compt_rate", "Compton")],
         "decay": [("decay_above_pmin", "e above 80 MeV/c"), ("decay_inside", "decays inside")]}
MATS = {"al": 0, "cu": 1, "ss": 2, "vac": 3}
PASS_MIN_P = 0.001


def fmt_p(p):
    if p is None:
        return "-"
    return "< 1e-300" if p == 0 else (f"{p:.2g}" if p < 0.01 else f"{p:.2f}")


def rate(t):
    if t is None or not t.get("ref"):
        return "-"
    return f"{t['ratio']:.3f} ± {t['err']:.3f}"


def spectrum_p(tests):
    ps = [t["p"] for k, t in tests.items() if k.endswith("_chi2") or k.endswith("_ks")]
    return min(ps) if ps else None


def max_dev(tests):
    d = [t["max_dev"] for k, t in tests.items() if k.endswith("_chi2")]
    return max(d, key=abs) if d else None


def order(name):
    mode, mat, part, t = name.split("_")
    return (MATS[mat], part, float(t))


def label(name):
    mode, mat, part, t = name.split("_")
    mat = {"al": "Al", "cu": "Cu", "ss": "steel", "vac": "vacuum"}[mat]
    return f"{part} {float(t) / 1000.0:g} GeV, {mat}"


def add_latest(rec):
    for c in rec["cases"].values():
        for a, _ in BASE:
            src = c["arms"].get(a + "_g4tab", c["arms"].get(a + "_fix"))
            if src is not None:
                c["arms"][a + "_latest"] = src


def verdict(rec, arm):
    ps = [t["p"] for c in rec["cases"].values() for t in c["arms"].get(arm, {}).values() if "p" in t]
    if not ps:
        return None
    b = min(1.0, min(ps) * len(ps))
    return len(ps), b, b >= PASS_MIN_P


def main(path):
    rec = json.load(open(path))
    add_latest(rec)
    out = ["| Kernel | arm | tests | Bonferroni min p | verdict |", "|---|---|---|---|---|"]
    v = verdict(rec, "null")
    out.append(f"| - | Geant4 B vs A (null) | {v[0]} | {fmt_p(v[1])} | {'pass' if v[2] else 'fail'} |")
    for suf, tree in TREES:
        for a, n in BASE:
            v = verdict(rec, a + suf)
            if v:
                out.append(f"| {tree} | {n} | {v[0]} | {fmt_p(v[1])} | {'pass' if v[2] else 'fail'} |")
    out.append("")
    sp_arms = [(a + "_latest", n) for a, n in BASE]
    for mode, procs in PROCS.items():
        cases = {k: rec["cases"][k] for k in sorted((k for k in rec["cases"] if k.startswith(mode + "_")), key=order)}
        head = ["Case", "Geant4 events"] + [f"{n}: kernel / G4" for _, n in procs]
        if mode == "muon":
            head.append("pair at 42fb224 (model)")
        head += ["min spectrum p, " + " / ".join(n for _, n in sp_arms), "max bin dev", "element-share p"]
        out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for name, c in cases.items():
            t = c["arms"].get("numpy_latest", {})
            row = [label(name), f"{sum(c['events_g4']):.3g}"] + [rate(t.get(p)) for p, _ in procs]
            if mode == "muon":
                row.append(rate(c["arms"].get("numpy", {}).get("muPairProd_rate")))
            sp = " / ".join(fmt_p(spectrum_p(c["arms"][a])) if a in c["arms"] else "-" for a, _ in sp_arms)
            el = [x["p"] for k, x in t.items() if k.endswith("_element_share")]
            md = max_dev(t)
            row += [sp, f"{md:+.2f}" if md is not None else "-", fmt_p(min(el)) if el else "-"]
            out.append("| " + " | ".join(row) + " |")
        out.append("")
    # the float32 angle floor at 42fb224: lanes with theta = 0 exactly, the largest over the materials
    floor = {}
    for name in sorted(rec["cases"], key=lambda k: (k.split("_")[0], k.split("_")[2], float(k.split("_")[3]))):
        c = rec["cases"][name]
        f32, fix = c["arms"].get("device_float32", {}), c["arms"].get("device_float32_latest", {})
        for k, t in f32.items():
            z = t.get("theta_zero_frac") if k.endswith("_rate") else None
            if z is None:
                continue
            proc = k[:-5]
            ang = lambda tests: min([x["p"] for kk, x in tests.items() if kk.startswith(proc + "_theta")] or [1.0])
            _, _, part, e = name.split("_")
            f = floor.setdefault((f"{part} {float(e) / 1000:g} GeV", proc), [0.0, 0.0, 1.0, 1.0])
            f[0] = max(f[0], z)
            f[1] = max(f[1], fix.get(k, {}).get("theta_zero_frac") or 0.0)
            f[2], f[3] = min(f[2], ang(f32)), min(f[3], ang(fix) if fix else 1.0)
    out += ["| Primary | process | theta = 0, JAX f32 at 42fb224 | theta = 0, JAX f32 with 1 − cos | "
            "min angle p, 42fb224 / 1 − cos |", "|---|---|---|---|---|"]
    for (lab, proc), (z, zf, p, pf) in floor.items():
        if z >= 1e-4:
            out.append(f"| {lab} | {proc} | {z:.2%} | {zf:.2%} | {fmt_p(p)} / {fmt_p(pf)} |")
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1])
