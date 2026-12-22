"""Check (i) of criteria.json: field=None is the transport of main (the branch with corrections=False, amendment 2).
Hashes the outputs of the validation/step_transport track sets from the hep-simkernels tree on PYTHONPATH (run it once
with main, once with the branch; --rev records the tree's commit), then compares.

    PYTHONPATH=MAIN  HEPSIMK_DEVICE_FLOAT=float64 python validation/g4fieldslab/parity.py --hash main_float64.json \
        --rev $(git -C MAIN rev-parse HEAD)
    PYTHONPATH=BRANCH HEPSIMK_DEVICE_FLOAT=float64 python validation/g4fieldslab/parity.py --hash branch_float64.json
    python validation/g4fieldslab/parity.py --compare main_float64.json branch_float64.json --output parity_float64.json

The NumPy transport is float64 in every run (its hashes are compared in the float64 run); the device transport runs in
the float of HEPSIMK_DEVICE_FLOAT. The track sets are those of validation/step_transport/compare.py: mean stop depth
(4 materials x 3 energies x 2000 vertical muons), Highland closure (3 slabs x 6000) and the layered world (20000 tracks).
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STEP = HERE.parent / "step_transport"
HI = np.array([1e5, 1.0, 1e5])


def _box(name, lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    planes = [[1, 0, 0, hi[0]], [-1, 0, 0, -lo[0]], [0, 1, 0, hi[1]], [0, -1, 0, -lo[1]], [0, 0, 1, hi[2]],
              [0, 0, -1, -lo[2]]]
    return (name, planes, lo, hi)


def _slabs(W, *layers):
    return W.PieceSet([_box(m.name, [-1e5, ya, -1e5], [1e5, yb, 1e5]) for m, ya, yb in layers])


def _vertical(n, p):
    return np.tile([0.0, 0.0, 0.0], (n, 1)), np.tile([0.0, -1.0, 0.0], (n, 1)), np.full(n, float(p))


def track_sets():
    """(name, PieceSet, materials, o, d, p, lo, step, seed) of every set."""
    from hepsimkernels import eloss, materials, world as W
    crit = json.loads((STEP / "criteria.json").read_text())["stop_depth"]
    pdg = json.loads((HERE.parent / "tables" / "pdg_muon.json").read_text())["materials"]
    out = []
    for name in crit["materials"]:
        mat = materials.BY_NAME[name]
        for Tk in crit["T_MeV"]:
            Rt = float(np.interp(Tk, pdg[name]["T_MeV"], pdg[name]["csda_g_cm2"])) / mat.rho * 10.0
            ps = _slabs(W, (mat, -1.6 * Rt - 1.0, 0.0))
            lo = np.array([-1e5, -1.6 * Rt - 10.0, -1e5])
            p = np.sqrt((Tk + eloss.MMU) ** 2 - eloss.MMU ** 2)
            out.append((f"stop/{name}/{Tk:g}", ps, {name: mat}, *_vertical(2000, p), lo, float(max(Rt / 20.0, 5.0)), 1))
    for name, frac in (("G4_Al", 0.02), ("G4_Cu", 0.1), ("G4_Pb", 0.2)):
        mat = materials.BY_NAME[name]
        L = frac * eloss.radiation_length_mm(mat)
        ps = _slabs(W, (mat, -1000.0 - L, -1000.0))
        lo = np.array([-1e5, -1000.0 - L - 100.0, -1e5])
        out.append((f"highland/{name}", ps, {name: mat}, *_vertical(6000, 5000.0), lo, L + 50.0, 2))
    rng = np.random.default_rng(3)
    n = 20000
    o = np.c_[rng.uniform(-2000, 2000, n), np.zeros(n), rng.uniform(-2000, 2000, n)]
    ct, ph = rng.uniform(0.6, 1.0, n), rng.uniform(0, 2 * np.pi, n)
    d = np.c_[np.sqrt(1 - ct ** 2) * np.cos(ph), -ct, np.sqrt(1 - ct ** 2) * np.sin(ph)]
    p = rng.uniform(150.0, 3000.0, n)
    cu, al = materials.BY_NAME["G4_Cu"], materials.BY_NAME["G4_Al"]
    ps = _slabs(W, (al, -1800.0, -1000.0), (cu, -2600.0, -2400.0))
    out.append(("layered", ps, {al.name: al, cu.name: cu}, o, d, p, np.array([-1e4, -4000.0, -1e4]), 300.0, 4))
    return out


def digest(res) -> str:
    seg, rest = res[0], res[1:4]
    h = hashlib.sha256()
    for a in list(seg) + list(rest):
        a = np.ascontiguousarray(np.asarray(a))
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def hash_tree(out: Path, rev: str | None = None) -> None:
    import jax
    from hepsimkernels import precision, transport as T, transport_jax as TJ
    if precision.FLOAT == np.float64:
        jax.config.update("jax_enable_x64", True)
    dt = np.dtype(precision.FLOAT).name
    # main's transport has no dE/dx corrections; the branch hashes with them off (amendment 2), so the check measures
    # what the field option changes on the straight path
    off = {"corrections": False} if "corrections" in inspect.signature(T.step_transport).parameters else {}
    rec = {"device_float": dt, "corrections_off": bool(off), "rev": rev, "sets": {}}
    for name, ps, mats, o, d, p, lo, step, seed in track_sets():
        col = (lambda ps_: lambda o_, d_, t_: ps_.column(o_, d_, t_, moments=True))(ps)
        rn = T.step_transport(np.random.default_rng(seed), col, mats, o, d, p, lo, HI, step=step, **off)
        rj = TJ.StepTransport(ps, mats, lo, HI, step=step, batch_size=2048, **off).run(o, d, p, seed)
        rec["sets"][name] = {"numpy": digest(rn), f"device_{dt}": digest(rj)}
        print(name, rec["sets"][name], flush=True)
    out.write_text(json.dumps(rec, indent=1) + "\n")


def compare(a: Path, b: Path, out: Path) -> int:
    ra, rb = json.loads(a.read_text()), json.loads(b.read_text())
    if ra["device_float"] != rb["device_float"]:
        raise SystemExit("hashes of different device floats")
    dt = ra["device_float"]
    kernels = ["device_" + dt] + (["numpy"] if dt == "float64" else [])
    checks = {}
    for k in kernels:
        diff = sorted(s for s in ra["sets"] if ra["sets"][s][k] != rb["sets"].get(s, {}).get(k))
        tag = "numpy_float64" if k == "numpy" else k
        checks[f"parity/{tag}"] = {"sets": len(ra["sets"]), "different": diff, "main_rev": ra.get("rev"),
                                   "branch_rev": rb.get("rev"), "branch_corrections_off": rb.get("corrections_off"),
                                   "pass": not diff and set(ra["sets"]) == set(rb["sets"])}
    crit = (HERE / "criteria.json").read_bytes()
    out.write_text(json.dumps({"criteria_sha256": hashlib.sha256(crit).hexdigest(), "checks": checks}, indent=1) + "\n")
    print(json.dumps(checks, indent=1))
    return 0 if all(v["pass"] for v in checks.values()) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hash", type=Path)
    ap.add_argument("--compare", type=Path, nargs=2)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--rev", help="with --hash: the commit of the tree on PYTHONPATH, recorded")
    a = ap.parse_args(argv)
    if a.hash:
        hash_tree(a.hash, a.rev)
        return 0
    return compare(*a.compare, a.output)


if __name__ == "__main__":
    raise SystemExit(main())
