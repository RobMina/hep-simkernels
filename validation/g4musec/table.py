"""Markdown summary tables of a combined g4musec record (the README's Results section).

    python validation/g4musec/table.py record.json
"""
from __future__ import annotations

import json
import sys

ARMS = [("numpy", "NumPy f64"), ("device_float64", "JAX f64"), ("device_float32", "JAX f32"),
        ("numpy_fix", "NumPy f64, 1 - cos"), ("device_float64_fix", "JAX f64, 1 - cos"),
        ("device_float32_fix", "JAX f32, 1 - cos")]
PROCS = {"muon": [("muIoni_rate", "delta"), ("muBrems_rate", "brems"), ("muPairProd_rate", "pair")],
         "gamma": [("conv_rate", "conversion"), ("compt_rate", "Compton")],
         "decay": [("decay_above_pmin", "e above 80 MeV/c"), ("decay_inside", "decays inside")]}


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


SP_ARMS = [("numpy", "NumPy f64"), ("device_float64", "JAX f64"), ("device_float32", "JAX f32"),
           ("device_float32_fix", "JAX f32 1 - cos")]
MATS = {"al": 0, "cu": 1, "ss": 2, "vac": 3}


def order(name):
    mode, mat, part, t = name.split("_")
    return (MATS[mat], part, float(t))


def label(name):
    mode, mat, part, t = name.split("_")
    mat = {"al": "Al", "cu": "Cu", "ss": "steel", "vac": "vacuum"}[mat]
    e = float(t) / 1000.0
    return f"{part} {e:g} GeV, {mat}"


def main(path):
    rec = json.load(open(path))
    arms = [(a, n) for a, n in ARMS if any(a in c["arms"] for c in rec["cases"].values())]
    out = ["| Arm | tests | Bonferroni min p | verdict |", "|---|---|---|---|"]
    for a, n in [("null", "Geant4 B vs A (null)")] + arms:
        v = rec["verdict"].get(a)
        if v:
            out.append(f"| {n} | {v['n_tests']} | {fmt_p(v['bonferroni_min_p'])} | {'pass' if v['pass'] else 'fail'} |")
    out.append("")
    for mode, procs in PROCS.items():
        cases = {k: rec["cases"][k] for k in sorted((k for k in rec["cases"] if k.startswith(mode + "_")), key=order)}
        sp_arms = [(a, n) for a, n in SP_ARMS if any(a in c["arms"] for c in cases.values())]
        head = ["Case", "Geant4 events"] + [f"{n}: kernel / G4" for _, n in procs] + \
            ["min spectrum p, " + " / ".join(n for _, n in sp_arms), "max bin dev", "element-share p"]
        out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for name, c in cases.items():
            t = c["arms"].get("numpy", {})
            rates = [rate(t.get(p)) for p, _ in procs]
            sp = " / ".join(fmt_p(spectrum_p(c["arms"][a])) if a in c["arms"] else "-" for a, _ in sp_arms)
            el = [x["p"] for k, x in t.items() if k.endswith("_element_share")]
            md = max_dev(t)
            out.append("| " + " | ".join([label(name), f"{sum(c['events_g4']):.3g}", *rates, sp,
                                          f"{md:+.2f}" if md is not None else "-", fmt_p(min(el)) if el else "-"])
                       + " |")
        out.append("")
    # the float32 angle floor: lanes with theta = 0 exactly, the largest over the materials
    floor = {}
    for name in sorted(rec["cases"], key=lambda k: (k.split("_")[0], k.split("_")[2], float(k.split("_")[3]))):
        c = rec["cases"][name]
        f32, fix = c["arms"].get("device_float32", {}), c["arms"].get("device_float32_fix", {})
        for k, t in f32.items():
            z = t.get("theta_zero_frac") if k.endswith("_rate") else None
            if z is None:
                continue
            proc = k[:-5]
            ang = lambda tests: min([x["p"] for kk, x in tests.items() if kk.startswith(proc + "_theta")] or [1.0])
            mode, _, part, e = name.split("_")
            f = floor.setdefault((f"{part} {float(e) / 1000:g} GeV", proc), [0.0, 0.0, 1.0, 1.0])
            f[0] = max(f[0], z)
            f[1] = max(f[1], fix.get(k, {}).get("theta_zero_frac") or 0.0)
            f[2], f[3] = min(f[2], ang(f32)), min(f[3], ang(fix) if fix else 1.0)
    out += ["| Primary | process | theta = 0, JAX f32 | theta = 0, JAX f32 1 - cos | min angle p, f32 / f32 1 - cos |",
            "|---|---|---|---|---|"]
    for (lab, proc), (z, zf, p, pf) in floor.items():
        if z >= 1e-4:
            out.append(f"| {lab} | {proc} | {z:.2%} | {zf:.2%} | {fmt_p(p)} / {fmt_p(pf)} |")
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1])
