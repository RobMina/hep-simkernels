"""The muon pair-production rate that Geant4's lambda table gives near the model's 0.85 GeV threshold.

G4VEnergyLossProcess builds the muPairProd lambda table from MinPrimaryEnergy (lowestKinEnergy, 0.85 GeV), with the
first node set to zero ("start from null"), at 7 bins per decade up to 100 TeV, and interpolates it with a cubic
spline in energy (G4PhysicsVector, not-a-knot end conditions). The first bin, 0.85-1.19 GeV, spans the steep rise of
the cross section from its threshold, so the table differs there from the model's cross section, which the kernel
evaluates at the muon's energy.

Geant4 selects a pair interaction from that table (pairs above the e+ production cut) and then samples its energy
from the model's sampling tables, which the kernel reproduces. So Geant4's rate of vertices with a lepton of at least
80 MeV/c is the table rate above the production cut times the sampled fraction of such vertices, and the kernel's is
its exact rate above 79.5 MeV (the lepton's kinetic energy at 80 MeV/c) times the sampled fraction above that cut.

This script evaluates the kernel's rates at the table's nodes, interpolates them as the table does (linear and
spline), samples both fractions on a grid of muon energies and folds everything with the muon path of each muon case
of a campaign run. The predicted kernel / Geant4 ratio of pair vertices is the path-weighted kernel rate over the
path-weighted Geant4 rate.

With XS_DIR (the output of `musec mode=xs`: Geant4's own muPairProd table and model cross sections per material) it
also folds Geant4's table itself, and compares the kernel's rate with Geant4's model.

    python validation/g4musec/pair_threshold.py RUN_DIR [XS_DIR]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import kernel_material                                         # noqa: E402

from hepsimkernels import musecondaries as S                                # noqa: E402
from hepsimkernels.eloss import ME                                          # noqa: E402

# the model's cross section (pair_rate_per_mm is Geant4's table by default from 6343381 on)
MODEL = getattr(S, "pair_model_rate_per_mm", S.pair_rate_per_mm)


def table_nodes(emin=S.PAIR_TK_MIN, emin_all=1e-4, emax=1e8, per_decade=7):
    """The node energies of G4EmTableUtil::BuildLambdaTable for an energy-loss process (MeV)."""
    scale = per_decade * round(np.log10(emax / emin_all)) / np.log(emax / emin_all)
    nbin = max(int(round(scale * np.log(emax / emin))), 5)
    return emin * (emax / emin) ** (np.arange(nbin + 1) / nbin)


PMIN = 80.0


def hard_fraction(rng, mat, t, cut, n):
    """Fraction of sampled pairs above cut with a lepton of at least PMIN."""
    d = S.sample_pair(rng, mat, np.full(n, t), cut)
    p = lambda ke: np.sqrt(ke * (ke + 2 * ME))
    return float(np.mean((p(d["ke_minus"]) >= PMIN) | (p(d["ke_plus"]) >= PMIN)))


def g4_xs(xs_dir, material):
    """(T, table, model) per mm for muPairProd from musec mode=xs."""
    rows = [r.split(",") for r in (xs_dir / f"xs_{material}_xs.csv").read_text().split("\n")[1:] if r]
    a = np.array([[float(r[0]), float(r[2]), float(r[3])] for r in rows if r[1] == "muPairProd"])
    return a[:, 0], a[:, 1], a[:, 2]


def main(run: Path, xs_dir: Path | None = None, n_draw=400_000):
    rng = np.random.default_rng(20261204)
    kcut = float(np.sqrt(PMIN ** 2 + ME ** 2) - ME)
    camp = json.loads((run / "campaign.json").read_text())
    nodes = table_nodes()
    out = {"nodes_MeV": nodes[:4].round(1).tolist(), "cases": {}}
    for case in camp["cases"]:
        if case["mode"] != "muon":
            continue
        shards = sorted(run.glob(f"{case['case']}_[0-9][0-9][0-9].json"))
        metas = [json.loads(p.read_text()) for p in shards]
        m0 = metas[0]
        mat = kernel_material(m0)
        cut = m0["energy_cuts_MeV"]["e+"]
        ph = m0["path_hist"]
        mm = np.sum([m["path_hist"]["mm"] for m in metas], axis=0)
        edges = np.linspace(ph["T_lo_MeV"], ph["T_hi_MeV"], mm.size + 1)
        t = 0.5 * (edges[1:] + edges[:-1])
        keep = (mm > 0) & (t > S.PAIR_TK_MIN)
        t, mm = t[keep], mm[keep]
        y = np.array([MODEL(mat, np.array([e]), cut)[0] if e > S.PAIR_TK_MIN else 0.0 for e in nodes])
        exact = MODEL(mat, t, cut)
        lin = np.interp(t, nodes, y)
        spl = CubicSpline(nodes, y, bc_type="not-a-knot")(t)
        w = lambda r: float(np.sum(r * mm))
        res = {"path_mean_T_MeV": float(np.sum(t * mm) / np.sum(mm)),
               "exact_over_spline": w(exact) / w(spl), "exact_over_linear": w(exact) / w(lin)}
        if case["T_MeV"] <= 5000:
            cdf = np.cumsum(mm) / np.sum(mm)
            grid = t[np.minimum(np.searchsorted(cdf, [0.0, 0.25, 0.5, 0.75, 1.0]), t.size - 1)]
            fk = np.interp(t, grid, [hard_fraction(rng, mat, g, kcut, n_draw) for g in grid])
            fg = np.interp(t, grid, [hard_fraction(rng, mat, g, cut, n_draw) for g in grid])
            kern = MODEL(mat, t, kcut) * fk
            res["predicted_kernel_over_g4_spline"] = w(kern) / w(spl * fg)
            res["predicted_kernel_over_g4_linear"] = w(kern) / w(lin * fg)
            res["predicted_kernel_over_g4_exact_table"] = w(kern) / w(exact * fg)
            if xs_dir is not None:
                gt, gtab, gmod = g4_xs(xs_dir, m0["material"]["name"])
                ok = gmod > 0
                g4tab = exact * np.exp(np.interp(np.log(t), np.log(gt[ok]), np.log(gtab[ok] / gmod[ok])))
                res["predicted_kernel_over_g4_with_g4_table"] = w(kern) / w(g4tab * fg)
                sel = gt > 1.05 * S.PAIR_TK_MIN
                kr = MODEL(mat, gt[sel], cut) / gmod[sel]
                res["kernel_over_g4_model_min_max"] = [float(kr.min()), float(kr.max())]
        out["cases"][case["case"]] = res
        print(case["case"], json.dumps(res), flush=True)
    print(json.dumps(out))
    for e in (870.0, 900.0, 950.0, 1000.0, 1100.0, 1187.0, 1500.0, 2000.0, 5000.0):
        mat = kernel_material(json.loads(sorted(run.glob("muon_cu_mu-_1000_[0-9][0-9][0-9].json"))[0].read_text()))
        y = np.array([MODEL(mat, np.array([x]), 1.32)[0] if x > S.PAIR_TK_MIN else 0.0 for x in nodes])
        ex = MODEL(mat, np.array([e]), 1.32)[0]
        sp = CubicSpline(nodes, y, bc_type="not-a-knot")(e)
        print(f"Cu T = {e:.0f} MeV: exact / spline {ex / sp:.4f}, exact / linear {ex / np.interp(e, nodes, y):.4f}")
    return out


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
