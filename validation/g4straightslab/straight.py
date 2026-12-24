"""Compare the straight-line transport (step_transport / StepTransport, field=None) with the field-free Geant4 captures
of this folder's campaign.json (validation/g4fieldslab fieldslab.cc, field=none), with and without Geant4's mean rule
per slice (range_mean) and Geant4's delta-ray cut (delta_cut, campaign.json kernel_delta_cut_MeV).

    python validation/g4straightslab/straight.py RUN_DIR --arms null,numpy --output rec_np.json
    HEPSIMK_DEVICE_FLOAT=float32 python validation/g4straightslab/straight.py RUN --arms device --output rec_d32.json
    python validation/g4straightslab/straight.py --combine WORK/out/*.json --output record.json

Per case it reads the Geant4 halves A and B and builds the arms of criteria.json: Geant4 B vs A (null), the NumPy
transport with the rule and the cut (numpy_rule), with the cut alone (numpy_cut) and with the current default, neither
(numpy_default), and the device transport with the rule and the cut in the float of HEPSIMK_DEVICE_FLOAT (device_rule_float64 / _float32), against Geant4 A+B, with the observables
and tests of validation/g4fieldslab (analyze.compare) except the bend-sign fraction, which has no meaning without a
field. --combine merges the partial records and the parity checks (validation/g4fieldslab parity.py --compare) into one
record and gives the verdicts of criteria.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "g4fieldslab"))
import analyze as A  # noqa: E402
import campaign as C  # noqa: E402

ZERO_FIELD = np.zeros(3)          # observe() reads the last plane from the segments; with B = 0 its direction is theirs
RULE_ARMS = ("numpy_rule", "device_rule_float64", "device_rule_float32")
SEEDS = {"numpy_rule": 7919, "numpy_cut": 7919, "numpy_default": 7919, "device_rule_float64": 104729, "device_rule_float32": 104779}


def numpy_arm(camp, case, n, seed, rule, cut, chunk=10000):
    from hepsimkernels import transport as T
    zl = A.ZLayers(camp, case)
    lo, hi = C.box(camp, case)
    rng = np.random.default_rng(seed)
    mats = A.kernel_mats(zl)
    parts = []
    for s in range(0, n, chunk):
        o, d, p = A.gun(camp, case, min(chunk, n - s))
        seg, dist, pc, stopped, end, dend = T.step_transport(rng, zl.column, mats, o, d, p, lo, hi,
                                                             step=float(camp["kernel_step_mm"]), return_end=True,
                                                             range_mean=True if rule else None,
                                                             delta_cut=A.kernel_cuts(camp) if cut else None)
        parts.append(A.observe(camp, case, zl, ZERO_FIELD, seg, pc, stopped, end, dend))
    return A.cat_obs(parts)


def device_arm(camp, case, n, seed, batch=4096, per_chunk=4):
    from hepsimkernels import transport_jax as TJ
    zl = A.ZLayers(camp, case)
    lo, hi = C.box(camp, case)
    st = TJ.StepTransport(None, A.kernel_mats(zl), lo, hi, step=float(camp["kernel_step_mm"]), batch_size=batch,
                          navigator=zl, range_mean=True, delta_cut=A.kernel_cuts(camp))
    parts, chunk = [], batch * per_chunk
    for s in range(0, n, chunk):
        o, d, p = A.gun(camp, case, min(chunk, n - s))
        seg, dist, pc, stopped, end, dend = st.run(o, d, p, seed, first_batch=s // batch, return_end=True)
        parts.append(A.observe(camp, case, zl, ZERO_FIELD, seg, pc, stopped, end, dend))
    return A.cat_obs(parts)


def compare(ref, arm, nbins):
    out = A.compare(ref, arm, 0.0, True, nbins)
    out.pop("frac_correct_sign", None)
    return out


def analyse(a, crit, sha) -> int:
    arms = set(a.arms.split(","))
    dt_name = "float64"
    if "device" in arms:
        import jax
        from hepsimkernels import precision
        if precision.FLOAT == np.float64:
            jax.config.update("jax_enable_x64", True)
        dt_name = np.dtype(precision.FLOAT).name
    camp = json.loads((a.run / "campaign.json").read_text())
    nbins = int(crit["bins"])
    nmax = int(crit["kernels"]["events"]["per_arm"])
    wanted = set(a.cases.split(",")) if a.cases else None
    rec = {"criteria_sha256": sha, "campaign": camp, "cases": {}, "timing_s": {},
           "meta": {"host": platform.processor() or platform.machine()}}
    for ci, case in enumerate(camp["cases"]):
        name = case["case"]
        if wanted and name not in wanted:
            continue
        if case["field"] != "none" or case["layout"] != "stack":
            raise SystemExit(f"{name}: this campaign holds field-free stack cases only")
        ha, hb = A.read_half(a.run, case, "A"), A.read_half(a.run, case, "B")
        A.check_reference(camp, ha, case)
        A.check_reference(camp, hb, case)
        G = A.merge(ha, hb)
        c = {"case": name, "as": case.get("as"), "events_g4": [ha["events"], hb["events"]],
             "removed_g4": [ha["n_removed"], hb["n_removed"]],
             "geant4_ms_per_muon": 1e3 * (ha["cpu_s"] + hb["cpu_s"]) / (ha["events"] + hb["events"]),
             "pdg_csda_iron_mm": A.pdg_range(case["p_MeV"]), "arms": {},
             "summary": {"geant4": A.summary(G, 0.0, True, camp, case)}}
        rec["meta"]["geant4"] = ha["geant4"]
        rec["meta"]["geant4_materials"] = ha["materials"]
        if "null" in arms:
            c["arms"]["null"] = compare(ha, hb, nbins)
        kernels = []
        if "numpy" in arms:
            kernels += [(arm, lambda n, arm=arm, r=r, k=k: numpy_arm(camp, case, n, SEEDS[arm] + ci, r, k))
                        for arm, r, k in (("numpy_rule", True, True), ("numpy_cut", False, True),
                                          ("numpy_default", False, False))]
        if "device" in arms:
            arm = f"device_rule_{dt_name}"
            kernels.append((arm, lambda n, arm=arm: device_arm(camp, case, n, SEEDS[arm] + ci)))
        for arm, fn in kernels:
            n = min(G["n"], nmax, a.events or nmax)
            t0 = time.perf_counter()
            obs = fn(n)
            dt = time.perf_counter() - t0
            rec["timing_s"][f"{name}/{arm}"] = dt
            c["arms"][arm] = compare(G, obs, nbins)
            c["summary"][arm] = A.summary(obs, 0.0, True, camp, case) | {"muons_per_s": n / dt}
        rec["cases"][name] = c
        worst = {k: min((t["p"] for t in v.values()), default=1.0) for k, v in c["arms"].items()}
        print(f"{name}: G4 {ha['n']}+{hb['n']} (removed {ha['n_removed']}+{hb['n_removed']}), "
              f"{c['geant4_ms_per_muon']:.3g} ms/muon; min p " + ", ".join(f"{k} {v:.2g}" for k, v in worst.items()),
              flush=True)
    a.output.write_text(json.dumps(rec, indent=1) + "\n")
    return 0


ARMS = ("null", "numpy_rule", "numpy_cut", "numpy_default", "device_rule_float64", "device_rule_float32")
PARITY_MAIN = "1187a58"     # criteria.json deterministic_checks.parity: field=None against main at this commit


def verdict(cases, arm, keys, alpha):
    ps = [(t["p"], k, c["case"]) for c in cases.values() for k, t in c["arms"].get(arm, {}).items()
          if keys is None or k in keys]
    if not ps:
        return None
    p, k, case = min(ps)
    b = min(1.0, p * len(ps))
    return {"n_tests": len(ps), "bonferroni_min_p": b, "worst": f"{case}/{k}", "pass": b >= alpha}


def check_complete(camp, cases, crit):
    """Refuse a record set that is not the whole campaign: every case of campaign.json with the null and every kernel
    arm, each kernel arm on min(criteria events, Geant4 A+B) muons (no pilot records)."""
    if not camp:
        raise SystemExit("no campaign in the records")
    per_arm = int(crit["kernels"]["events"]["per_arm"])
    missing = []
    for c in camp["cases"]:
        got = cases.get(c["case"], {"arms": {}, "summary": {}})
        for arm in ARMS:
            if arm not in got["arms"]:
                missing.append(f"{c['case']}/{arm}")
            elif arm != "null":
                n, want = got["summary"][arm].get("n"), min(per_arm, got["summary"]["geant4"]["n"])
                if n != want:
                    raise SystemExit(f"{c['case']}/{arm}: {n} kernel muons, the criteria need {want}")
    if set(cases) != {c["case"] for c in camp["cases"]}:
        raise SystemExit(f"records hold cases {sorted(cases)}, the campaign {[c['case'] for c in camp['cases']]}")
    if missing:
        raise SystemExit("incomplete records: missing " + ", ".join(missing))


def range_shift(cases):
    """Mean iron to the stop [mm] of the NumPy arms and Geant4, and the shifts the options make: the rule
    (numpy_rule - numpy_cut) and the cut (numpy_cut - numpy_default), each with its statistical error. The NumPy arms
    share a seed, so their samples are correlated: the quadrature sum bounds the error from above."""
    out = {}
    for name, c in cases.items():
        s = c["summary"]
        arms = ("numpy_rule", "numpy_cut", "numpy_default")
        if not all(a in s and "iron_to_stop_mm" in s[a] for a in arms):
            continue
        m = {a: s[a]["iron_to_stop_mm"]["mean"] for a in arms}
        e = {a: s[a]["iron_to_stop_mm"]["rms_over_mean"] * m[a] / np.sqrt(s[a]["stopped"]) for a in arms}
        g = s["geant4"]["iron_to_stop_mm"]["mean"] if "iron_to_stop_mm" in s["geant4"] else None
        out[name] = {"geant4_mm": g, **{f"{a}_mm": m[a] for a in arms},
                     "rule_shift_mm": m["numpy_rule"] - m["numpy_cut"],
                     "rule_shift_error_bound_mm": float(np.hypot(e["numpy_rule"], e["numpy_cut"])),
                     "cut_shift_mm": m["numpy_cut"] - m["numpy_default"],
                     "cut_shift_error_bound_mm": float(np.hypot(e["numpy_cut"], e["numpy_default"]))}
    return out


def combine(paths, crit, sha, out: Path) -> int:
    cases, timing, checks, meta, camp = {}, {}, {}, {}, None
    for f in paths:
        r = json.loads(Path(f).read_text())
        if "cases" in r and r.get("criteria_sha256") != sha:     # parity.py --compare records carry g4fieldslab's
            raise SystemExit(f"{f}: made under other criteria")
        if "campaign" in r:
            if camp is not None and r["campaign"] != camp:
                raise SystemExit(f"{f}: another campaign")
            camp = r["campaign"]
        for k, v in r.get("checks", {}).items():
            if k in checks:
                raise SystemExit(f"{f}: {k} in two records")
            checks[k] = v
        for name, c in r.get("cases", {}).items():
            have = cases.setdefault(name, {k: v for k, v in c.items() if k not in ("arms", "summary")}
                                    | {"arms": {}, "summary": {"geant4": c["summary"]["geant4"]}})
            for arm, v in c["arms"].items():
                if arm in have["arms"]:
                    raise SystemExit(f"{f}: {name}/{arm} in two records")
                have["arms"][arm] = v
                if arm in c["summary"]:
                    have["summary"][arm] = c["summary"][arm]
        timing.update(r.get("timing_s", {}))
        meta.update(r.get("meta", {}))
    check_complete(camp, cases, crit)
    t, alpha = crit["tests"], float(crit["pass"]["alpha"])
    verdicts = {"null": verdict(cases, "null", None, alpha)}
    for arm in RULE_ARMS:
        verdicts[arm] = verdict(cases, arm, set(t["loss_observables"]), alpha)
    reported = {f"{arm}/{part}": verdict(cases, arm, set(t[f"{part}_observables"]), alpha)
                for arm in (*RULE_ARMS, "numpy_cut", "numpy_default") for part in ("loss", "scattering")}
    reported = {k: v for k, v in reported.items() if v is not None}
    for v in reported.values():
        v.pop("pass")
    par = {k: dict(v) for k, v in checks.items() if k.startswith("parity/")}
    for v in par.values():      # against main at the declared commit, the branch with corrections off
        v["pass"] = bool(v["pass"] and str(v.get("main_rev", "")).startswith(PARITY_MAIN)
                         and v.get("branch_corrections_off") is True)
    need = {"parity/numpy_float64", "parity/device_float64", "parity/device_float32"}
    det = {"parity": {"runs": par, "pass": need <= set(par) and all(v["pass"] for v in par.values())}}
    validated = all(v is not None and v["pass"] for v in verdicts.values()) and det["parity"]["pass"]
    rec = {"criteria_sha256": sha, "verdicts": verdicts, "reported_no_pass_line": reported,
           "deterministic_checks": det, "range_shift": range_shift(cases), "complete": True,
           "campaign_void": not verdicts["null"]["pass"], "option_validated": validated, "campaign": camp,
           "cases": cases, "timing_s": timing, "meta": meta}
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("verdicts", "reported_no_pass_line", "range_shift", "campaign_void",
                                          "option_validated")}, indent=1))
    print("parity", det["parity"]["pass"])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", type=Path, nargs="?")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--criteria", type=Path, default=HERE / "criteria.json")
    ap.add_argument("--cases")
    ap.add_argument("--arms", default="null,numpy", help="null,numpy and/or device (in HEPSIMK_DEVICE_FLOAT)")
    ap.add_argument("--events", type=int, help="cap the kernel events per arm (pilot)")
    ap.add_argument("--combine", nargs="+")
    a = ap.parse_args(argv)
    crit_bytes = a.criteria.read_bytes()
    crit, sha = json.loads(crit_bytes), hashlib.sha256(crit_bytes).hexdigest()
    if a.combine:
        return combine(a.combine, crit, sha, a.output)
    return analyse(a, crit, sha)


if __name__ == "__main__":
    raise SystemExit(main())
