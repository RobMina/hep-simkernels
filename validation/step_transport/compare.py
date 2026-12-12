"""Benchmark the stepping transport (transport.step_transport, transport_jax.StepTransport) on public tables only: the
CSDA range table and the transports' mean stop depth against the PDG muon tables (validation/tables/pdg_muon.json),
Highland closure, the device transport against the NumPy one, and throughput.

    HEPSIMK_DEVICE_FLOAT=float64 python validation/step_transport/compare.py --out record_float64.json
    HEPSIMK_DEVICE_FLOAT=float32 python validation/step_transport/compare.py --out record_float32.json
    python validation/step_transport/compare.py --report record_float64.json record_float32.json   # Markdown

Criteria: criteria.json, declared before the first comparison. Throughput is reported without a criterion (it depends
on the host and the device: the record names both).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TABLES = HERE.parent / "tables"
LO, HI = np.array([-1e5, -1e5, -1e5]), np.array([1e5, 1.0, 1e5])


def box(name, lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    planes = [[1, 0, 0, hi[0]], [-1, 0, 0, -lo[0]], [0, 1, 0, hi[1]], [0, -1, 0, -lo[1]], [0, 0, 1, hi[2]],
              [0, 0, -1, -lo[2]]]
    return (name, planes, lo, hi)


def slabs(W, *layers):
    return W.PieceSet([box(m.name, [-1e5, ya, -1e5], [1e5, yb, 1e5]) for m, ya, yb in layers])


def vertical(n, p):
    return np.tile([0.0, 0.0, 0.0], (n, 1)), np.tile([0.0, -1.0, 0.0], (n, 1)), np.full(n, float(p))


def p_of(T, mmu):
    return np.sqrt((T + mmu) ** 2 - mmu ** 2)


def run(out: Path) -> int:
    import jax
    from hepsimkernels import eloss, materials, precision, transport as T, transport_jax as TJ, world as W
    crit_bytes = (HERE / "criteria.json").read_bytes()
    crit = json.loads(crit_bytes)
    pdg = json.loads((TABLES / "pdg_muon.json").read_text())["materials"]
    rec = {"dtype": precision.FLOAT.name, "criteria_sha256": hashlib.sha256(crit_bytes).hexdigest(),
           "tables_sha256": hashlib.sha256((TABLES / "pdg_muon.json").read_bytes()).hexdigest(),
           "host": platform.processor() or platform.machine(),
           "device": f"{jax.devices()[0]} ({jax.devices()[0].device_kind})",
           "csda_range": {}, "stop_depth": {}, "checks": {}}
    ok = True

    # 1. CSDA range table against the PDG CSDA range
    worst = 0.0
    for name, q in pdg.items():
        mat = materials.BY_NAME[name]
        dens = q["density_g_cm3"] or mat.rho
        match = abs(dens / mat.rho - 1) <= 0.01 and abs(q["I_eV"] / mat.I_eV - 1) <= 0.01
        Tm = np.asarray(q["T_MeV"], float)
        tab = np.asarray(q["csda_g_cm2"], float) / dens * 10.0                       # mm in the table's density
        ker = T.csda_range(mat, p_of(Tm, eloss.MMU)) * mat.rho / dens               # same areal density
        r = ker / tab - 1
        lo, hi = crit["csda_range"]["range"]
        w = (Tm >= lo) & (Tm <= hi)
        i = np.flatnonzero(w)[np.argmax(np.abs(r[w]))]
        low = (Tm >= 10.0) & (Tm < lo)
        rec["csda_range"][name] = {"material_match": bool(match), "max_abs_rel": float(abs(r[i])),
                                   "at_T_MeV": float(Tm[i]), "signed": float(r[i]),
                                   "below_range_max_abs_rel": float(np.abs(r[low]).max()) if low.any() else None}
        if match:
            worst = max(worst, float(abs(r[i])))
    rec["checks"]["csda_range"] = {"worst_matched": worst, "pass": worst <= crit["csda_range"]["max_rel"]}
    ok &= rec["checks"]["csda_range"]["pass"]

    # 2. mean stop depth of the transports (NumPy and device) against the PDG CSDA range
    c = crit["stop_depth"]
    worst, spreads = 0.0, []
    for name in c["materials"]:
        mat = materials.BY_NAME[name]
        q = pdg[name]
        for Tk in c["T_MeV"]:
            Rt = float(np.interp(Tk, q["T_MeV"], q["csda_g_cm2"])) / mat.rho * 10.0
            ps = slabs(W, (mat, -1.6 * Rt - 1.0, 0.0))
            lo = np.array([-1e5, -1.6 * Rt - 10.0, -1e5])
            o, d, p = vertical(2000, p_of(Tk, eloss.MMU))
            step = float(max(Rt / 20.0, 5.0))
            res_np = T.step_transport(np.random.default_rng(1), lambda o_, d_, t_: ps.column(o_, d_, t_, moments=True),
                                      {name: mat}, o, d, p, lo, HI, step=step)
            res_jx = TJ.StepTransport(ps, {name: mat}, lo, HI, step=step, batch_size=2048).run(o, d, p, 1)
            row = {}
            for tag, (_, dist, _, stopped) in (("numpy", res_np), ("device", res_jx)):
                rel = float(np.mean(dist[stopped]) / Rt - 1)
                spr = float(np.std(dist[stopped]) / np.mean(dist[stopped]))
                row[tag] = {"stopped": float(stopped.mean()), "rel": rel, "spread": spr}
                worst = max(worst, abs(rel))
                spreads.append(spr)
            rec["stop_depth"][f"{name} {Tk:g} MeV"] = row
    rec["checks"]["stop_depth"] = {"worst": worst, "spread_range": [min(spreads), max(spreads)],
                                   "pass": worst <= c["max_rel"] and c["spread"][0] <= min(spreads)
                                   and max(spreads) <= c["spread"][1]}
    ok &= rec["checks"]["stop_depth"]["pass"]

    # 3. Highland closure: exit-angle width after one slab
    worst = 0.0
    rec["highland"] = {}
    for name, frac in (("G4_Al", 0.02), ("G4_Cu", 0.1), ("G4_Pb", 0.2)):
        mat = materials.BY_NAME[name]
        x0 = eloss.radiation_length_mm(mat)
        L, P = frac * x0, 5000.0
        ps = slabs(W, (mat, -1000.0 - L, -1000.0))
        lo = np.array([-1e5, -1000.0 - L - 100.0, -1e5])
        o, d, p = vertical(6000, P)
        beta = P / np.hypot(P, eloss.MMU)
        th0 = 13.6 / (beta * P) * np.sqrt(frac) * (1 + 0.038 * np.log(frac / beta ** 2))
        row = {}
        for tag, res in (("numpy", T.step_transport(np.random.default_rng(2),
                                                    lambda o_, d_, t_: ps.column(o_, d_, t_, moments=True),
                                                    {name: mat}, o, d, p, lo, HI, step=L + 50.0)),
                         ("device", TJ.StepTransport(ps, {name: mat}, lo, HI, step=L + 50.0,
                                                     batch_size=2048).run(o, d, p, 2))):
            seg = res[0]
            last = np.r_[seg[0][1:] != seg[0][:-1], True]
            r = float(np.std(seg[2][last][:, 0]) / th0 - 1)
            row[tag] = r
            worst = max(worst, abs(r))
        rec["highland"][f"{name} {frac:g} X0"] = row
    rec["checks"]["highland"] = {"worst": worst, "pass": worst <= crit["highland"]["max_rel"]}
    ok &= rec["checks"]["highland"]["pass"]

    # 4. device against NumPy in a layered world, and throughput
    rng = np.random.default_rng(3)
    n = 20000
    o = np.c_[rng.uniform(-2000, 2000, n), np.zeros(n), rng.uniform(-2000, 2000, n)]
    ct, ph = rng.uniform(0.6, 1.0, n), rng.uniform(0, 2 * np.pi, n)
    d = np.c_[np.sqrt(1 - ct ** 2) * np.cos(ph), -ct, np.sqrt(1 - ct ** 2) * np.sin(ph)]
    p = rng.uniform(150.0, 3000.0, n)
    cu, al = materials.BY_NAME["G4_Cu"], materials.BY_NAME["G4_Al"]
    ps = slabs(W, (al, -1800.0, -1000.0), (cu, -2600.0, -2400.0))
    lo = np.array([-1e4, -4000.0, -1e4])
    mats = {al.name: al, cu.name: cu}
    t0 = time.perf_counter()
    rn = T.step_transport(np.random.default_rng(4), lambda o_, d_, t_: ps.column(o_, d_, t_, moments=True), mats,
                          o, d, p, lo, HI, step=300.0)
    t_np = time.perf_counter() - t0
    st = TJ.StepTransport(ps, mats, lo, HI, step=300.0, batch_size=8192)
    t0 = time.perf_counter()
    rj = st.run(o, d, p, 4)
    t_cold = time.perf_counter() - t0
    t0 = time.perf_counter()
    rj = st.run(o, d, p, 5)
    t_warm = time.perf_counter() - t0
    fn, fj = float(rn[3].mean()), float(rj[3].mean())
    sig = np.sqrt(2 * fn * (1 - fn) / n)
    dn, dj = float(np.mean(rn[1][rn[3]])), float(np.mean(rj[1][rj[3]]))
    c = crit["device_vs_numpy"]
    rec["checks"]["device_vs_numpy"] = {"stopped_numpy": fn, "stopped_device": fj, "sigma": float(sig),
                                        "stop_depth_rel": dj / dn - 1,
                                        "pass": abs(fn - fj) <= c["stopped_fraction_sigma"] * sig
                                        and abs(dj / dn - 1) <= c["mean_stop_depth_rel"]}
    ok &= rec["checks"]["device_vs_numpy"]["pass"]
    rec["throughput"] = {"tracks": n, "numpy_one_core_tracks_per_s": n / t_np, "device_warm_tracks_per_s": n / t_warm,
                         "device_first_call_s": t_cold, "device_over_numpy": t_np / t_warm}
    rec["pass"] = bool(ok)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec["checks"], indent=1))
    print(json.dumps(rec["throughput"], indent=1))
    return 0 if ok else 1


def report(paths):
    recs = [json.loads(Path(p).read_text()) for p in paths]
    print("| Check | " + " | ".join(r["dtype"] for r in recs) + " |")
    print("|---|" + "---|" * len(recs))
    for k in recs[0]["checks"]:
        cells = []
        for r in recs:
            ch = r["checks"][k]
            v = {kk: vv for kk, vv in ch.items() if kk != "pass"}
            cells.append(("pass " if ch["pass"] else "FAIL ") + ", ".join(
                f"{kk} {vv:.4g}" if isinstance(vv, float) else f"{kk} {vv}" for kk, vv in v.items()))
        print(f"| {k} | " + " | ".join(cells) + " |")
    print()
    print("| Throughput | " + " | ".join(r["dtype"] for r in recs) + " |")
    print("|---|" + "---|" * len(recs))
    for k in recs[0]["throughput"]:
        print(f"| {k} | " + " | ".join(f"{r['throughput'][k]:.4g}" for r in recs) + " |")
    print()
    print("Devices: " + "; ".join(f"{r['dtype']}: {r['device']} (host {r['host']})" for r in recs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--report", nargs="+")
    a = ap.parse_args()
    if a.report:
        report(a.report)
        return 0
    return run(a.out or HERE / "record.json")


if __name__ == "__main__":
    raise SystemExit(main())
