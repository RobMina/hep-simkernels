"""Dry run of compare.py without Geant4: a fake "Geant4" sample made by estep itself, in the g4estep output format,
so the estep arm should pass. It checks the harness and the pass rule's false-failure rate.

  python compare.py commands RUN --events N            # geometry and primaries (as for Geant4)
  python dry_run.py RUN [--seed 0]                     # RUN/g4/<case>_{A,B}.csv/.json from estep
  python compare.py draw RUN --n M --seed S
  python compare.py compare RUN
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))
from hepsimkernels import estep, materials as M  # noqa: E402
import compare as C  # noqa: E402

# production thresholds of the order Geant4 gives these materials at 0.7 mm (only their consistency matters here)
THR = {"G4_POLYSTYRENE": (0.00563, 0.351), "G4_Al": (0.00694, 0.598), "G4_AIR": (0.00099, 0.00099)}   # (gamma, e-)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run = Path(a.run)
    mats = {"G4_POLYSTYRENE": M.POLYSTYRENE, "G4_Al": M.ALUMINIUM, "G4_AIR": M.AIR}
    thr = {m: {"gamma": g, "e-": e, "e+": e} for m, (g, e) in THR.items()}
    for k, case in enumerate(C.CASES):
        geo = C.CASES[case][0]
        world = C.piece_world(geo)
        _, wh = C.boxes(geo)
        nb = len(C.boxes(geo)[0])
        for h, half in enumerate("AB"):
            prim = [ln.split() for ln in (run / "inputs" / f"{case}_{half}.prim").read_text().splitlines()]
            pdg = np.array([int(p[0]) for p in prim])
            x = np.array([[float(v) for v in p[1:4]] for p in prim])
            u = np.array([[float(v) for v in p[4:7]] for p in prim])
            T0 = np.array([float(p[7]) for p in prim])
            rng = np.random.default_rng(500 + 10 * k + h + 1000 * a.seed)
            r = estep.transport(rng, world, mats, x, u, T0, {m: v["e-"] for m, v in thr.items()},
                                {m: v["gamma"] for m, v in thr.items()}, -np.array(wh), np.array(wh), positron=pdg < 0,
                                max_step=C.CRIT["max_step_mm"], air=M.AIR)
            n = len(T0)
            ed = np.zeros((n, nb))
            for p, dep in r.edep.items():
                ed[:, p] = dep
            cnt = lambda s: (np.bincount(s.track, minlength=n), np.bincount(s.track, s.energy, minlength=n))
            (n_b, E_b), (n_a, E_a), (n_d, E_d) = cnt(r.photons), cnt(r.annihilation), cnt(r.deltas)
            b = run / "g4" / f"{case}_{half}"
            esc = r.escaped
            with open(f"{b}.csv", "w") as f:
                f.write("event,pdg,T0,fate,T,x,y,z,ux,uy,uz,path,n_brem,E_brem,n_anni,E_anni,n_delta,E_delta,edep_air"
                        + "".join(f",edep_{i}" for i in range(nb)) + "\n")
                for i in range(n):
                    xi = r.position[i] if esc[i] else np.zeros(3)
                    ui = r.direction[i] if esc[i] else np.zeros(3)
                    f.write(",".join(str(v) for v in (i, pdg[i], T0[i], int(esc[i]), r.T[i] if esc[i] else 0.0, *xi,
                                                      *ui, r.path[i], n_b[i], E_b[i], n_a[i], E_a[i], n_d[i], E_d[i],
                                                      r.air[i], *ed[i])) + "\n")
            Path(f"{b}.json").write_text(json.dumps({"geant4": "fake (estep)", "thresholds_MeV": thr, "rows": n}))
        print(f"fake {case}")


if __name__ == "__main__":
    main()
