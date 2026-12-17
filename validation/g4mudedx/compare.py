"""Muon ionisation loss with the G4MuBetheBlochModel corrections: hep-simkernels against Geant4 (mudedx.cc).

    python validation/g4mudedx/energies.py > energies.txt
    mudedx QGSP_BERT energies.txt mudedx.json G4_AIR G4_Al ...          # Geant4 (build: CMakeLists.txt)
    python validation/g4mudedx/compare.py mudedx.json --output record.json [--dune g4.txt]

Checks every criterion of criteria.json (declared before the Geant4 output existed) and writes summary statistics only:
per criterion the largest deviation, where it occurs and the verdict. The device twins run in float64 and float32.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(path: Path) -> dict:
    """mudedx output -> {"meta": ..., "rows": {column: array}} with the material and particle columns as lists."""
    g4 = json.loads(Path(path).read_text())
    cols = g4["columns"]
    rows = g4["rows"]
    out = {c: [r[i] for r in rows] for i, c in enumerate(cols[:2])}
    out.update({c: np.array([r[i] for r in rows], float) for i, c in enumerate(cols) if i >= 2})
    return {"meta": {k: v for k, v in g4.items() if k != "rows"}, "rows": out}


def worst(dev, mats, parts, T, ok=None):
    """Largest |dev| over the rows in ok and where: {"max": value, "material", "particle", "T_MeV", "n"}. A row in ok
    with a non-finite deviation makes max infinite (the criterion fails); an empty ok raises."""
    dev = np.asarray(dev, float)
    ok = np.ones(dev.shape, bool) if ok is None else np.asarray(ok, bool)
    if not ok.any():
        raise ValueError("no rows to compare")
    bad = int((ok & ~np.isfinite(dev)).sum())
    if bad:
        return {"max": float("inf"), "n_nonfinite": bad, "n": int(ok.sum())}
    m = ok
    i = np.flatnonzero(m)[np.argmax(np.abs(dev[m]))]
    return {"max": float(abs(dev[i])), "signed": float(dev[i]), "material": mats[i], "particle": parts[i],
            "T_MeV": float(T[i]), "n": int(m.sum())}


def kernel_values(rows, cut, mats_obj, dtype=None):
    """Per row (kernel materials only): dict of kernel arrays; dtype None = NumPy, else the device twins in dtype."""
    from hepsimkernels import eloss, mucorr
    T, mat, part = rows["T_MeV"], rows["material"], rows["particle"]
    q = np.where(np.array(part) == "mu+", 1.0, -1.0)
    p = np.sqrt(T * (T + 2 * eloss.MMU))
    out = {k: np.full(len(T), np.nan) for k in ("shell", "barkas", "bloch", "mott", "table_dev", "dedx", "dedx_cut",
                                                 "rate", "dedx_nocorr")}
    for name, m in mats_obj.items():
        s = np.array([x == name for x in mat])
        for qq in (1.0, -1.0):
            k = s & (q == qq)
            if not k.any():
                continue
            pk = p[k]
            if dtype is None:
                sh = mucorr.shell_exact(m, pk)
                bk = mucorr.barkas_exact(m, pk)
                bl = mucorr.bloch(pk)
                mo = mucorr.mott(pk)
                out["shell"][k], out["barkas"][k], out["bloch"][k], out["mott"][k] = sh, qq * bk, bl, qq * mo
                tmax = eloss.kinematics(pk)[4]
                exact = -2 * sh + 2 * bl + qq * (2 * bk + mo)
                tab = mucorr.bracket(m, pk, 1e9, qq) - mucorr.kokoulin(pk, tmax)
                out["table_dev"][k] = tab - exact
                out["dedx"][k] = eloss.dedx_restricted(m, pk, 1e9, corrections=True, charge=qq)
                out["dedx_cut"][k] = eloss.dedx_restricted(m, pk, cut, corrections=True, charge=qq)
                out["rate"][k] = eloss.delta_rate_per_mm(m, pk, cut, corrections=True)
                out["dedx_nocorr"][k] = eloss.dedx_restricted(m, pk, 1e9)
            else:
                import jax.numpy as jnp
                from hepsimkernels import eloss_jax as ej, mucorr_jax as mj
                tab = mj.plan(m)
                pj = jnp.asarray(pk, dtype)
                out["dedx"][k] = np.asarray(ej.dedx_restricted(m, pj, 1e9, corrections=tab, charge=qq), float)
                out["dedx_cut"][k] = np.asarray(ej.dedx_restricted(m, pj, cut, corrections=tab, charge=qq), float)
                out["rate"][k] = np.asarray(ej.delta_rate(m, pj, cut, corrections=True), float)
    return out


def dune_points(path: Path, mats_obj) -> dict:
    """DUNE's dedxcheck output: 'MU name p_MeV T_MeV delta dedx_MeV_mm' lines (mu-, cut DBL_MAX); the kernel with
    corrections at those points, for materials whose names are kernel materials."""
    from hepsimkernels import eloss
    out = {}
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if len(f) == 6 and f[0] == "MU" and f[1] in mats_obj:
            p, g4 = float(f[2]), float(f[5])
            k = float(eloss.dedx_restricted(mats_obj[f[1]], np.array([p]), 1e9, corrections=True, charge=-1.0)[0])
            out.setdefault(f[1], []).append({"p_MeV": p, "rel": k / g4 - 1})
    return out


def main(argv=None) -> int:
    from hepsimkernels import materials
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mudedx", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--dune", type=Path, help="DUNE dedxcheck output (information only)")
    a = ap.parse_args(argv)
    crit_bytes = (HERE / "criteria.json").read_bytes()
    crit = json.loads(crit_bytes)
    g4 = load(a.mudedx)
    meta, rows = g4["meta"], g4["rows"]
    major, minor, patch = crit["geant4"].split(".")
    if f"geant4-{int(major):02d}-{int(minor):02d}-patch-{int(patch):02d}" not in meta["geant4"]:
        raise SystemExit(f"Geant4 version {meta['geant4']!r} is not the declared {crit['geant4']}")
    if meta["physics_list"] != crit["physics_list"]:
        raise SystemExit(f"physics list {meta['physics_list']} is not the declared {crit['physics_list']}")
    cut = float(crit["cut_MeV"])
    mats_obj = {n: materials.BY_NAME[n] for n in crit["materials"] if n in materials.BY_NAME}
    T, mat, part = rows["T_MeV"], rows["material"], rows["particle"]
    inker = np.array([x in mats_obj for x in mat])
    kn = kernel_values(rows, cut, mats_obj)
    C = crit["criteria"]
    res = {}
    terms = {t: worst(kn[t] - rows[t], mat, part, T, inker) for t in ("shell", "barkas", "bloch", "mott")}
    tmax_t = max(v["max"] for v in terms.values())
    res["terms"] = {"per_term": terms, "max_abs": tmax_t, "limit": C["terms"]["max_abs"],
                    "pass": bool(tmax_t <= C["terms"]["max_abs"])}
    w = worst(kn["table_dev"], mat, part, T, inker)
    res["bracket_table"] = {**w, "limit": C["bracket_table"]["max_abs"], "pass": bool(w["max"] <= C["bracket_table"]["max_abs"])}
    lo, hi = C["dedx"]["range_MeV"]
    band = inker & (T >= lo * (1 - 1e-9)) & (T <= hi * (1 + 1e-9))
    dd = {"cut_DBL_MAX": worst(kn["dedx"] / rows["dedx_MeV_mm"] - 1, mat, part, T, band),
          f"cut_{cut:g}_MeV": worst(kn["dedx_cut"] / rows["dedx_cut_MeV_mm"] - 1, mat, part, T, band)}
    md = max(v["max"] for v in dd.values())
    res["dedx"] = {"per_cut": dd, "max_rel": md, "limit": C["dedx"]["max_rel"], "pass": bool(md <= C["dedx"]["max_rel"])}
    from hepsimkernels import eloss
    tmax = eloss.kinematics(np.sqrt(T * (T + 2 * eloss.MMU)))[4]
    rb = inker & (tmax > 1.01 * cut)
    w = worst(kn["rate"] / rows["delta_xs_per_mm"] - 1, mat, part, T, rb)
    res["delta_rate"] = {**w, "limit": C["delta_rate"]["max_rel"], "pass": bool(w["max"] <= C["delta_rate"]["max_rel"])}
    for name, dt in (("device_float64", np.float64), ("device_float32", np.float32)):
        kd = kernel_values(rows, cut, mats_obj, dt)
        per = {k: worst(kd[k] / kn[k] - 1, mat, part, T, (rb if k == "rate" else inker) & (kn[k] > 0))
               for k in ("dedx", "dedx_cut", "rate")}
        mx = max(v["max"] for v in per.values())
        res[name] = {"per_quantity": per, "max_rel": mx, "limit": C[name]["max_rel"], "pass": bool(mx <= C[name]["max_rel"])}
    info = {}
    sm = rows["dedx_smoothed_MeV_mm"] / rows["dedx_MeV_mm"] - 1
    info["smoothing"] = {"above_1_MeV": worst(sm, mat, part, T, T > 1.0), "above_10_MeV": worst(sm, mat, part, T, T > 10.0)}
    nc = kn["dedx_nocorr"] / rows["dedx_MeV_mm"] - 1
    info["kernel_without_corrections"] = {f"{b0:g}-{b1:g}_MeV": worst(nc, mat, part, T, inker & (T >= b0) & (T < b1))
                                          for b0, b1 in ((0.3, 10.0), (10.0, 250.0), (250.0, 1e4), (1e4, 1.01e5))}
    if a.dune:
        info["dune_geant4_11_4"] = dune_points(a.dune, mats_obj)
    rec = {"criteria_sha256": hashlib.sha256(crit_bytes).hexdigest(), "geant4": meta["geant4"],
           "physics_list": meta["physics_list"], "cut_MeV": cut,
           "materials_compared": sorted(mats_obj), "materials_not_in_kernel": sorted(set(crit["materials"]) - set(mats_obj)),
           "rows_compared": int(inker.sum()), "results": res, "information_only": info,
           "pass": all(v["pass"] for v in res.values())}
    a.output.write_text(json.dumps(rec, indent=1) + "\n")
    for k, v in res.items():
        print(f"{k:16s} {'PASS' if v['pass'] else 'FAIL'}  max {v.get('max_abs', v.get('max_rel', v.get('max'))):.3g}"
              f"  limit {v['limit']}")
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
