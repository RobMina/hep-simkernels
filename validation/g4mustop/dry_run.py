"""Dry run of compare.py without Geant4: a fake "Geant4" sample drawn from mustop itself, in the g4mustop output
format, so every arm should pass. It checks the harness and the pass rule's false-failure rate.

  python dry_run.py RUN [--n 50000] [--seed 0]     # writes RUN/g4/<case>_{A,B}.csv/.json
  python compare.py draw RUN --arm numpy --n 100000 --seed S
  HEPSIMK_DEVICE_FLOAT=float64 python compare.py draw RUN --arm jax --n 100000 --seed S
  HEPSIMK_DEVICE_FLOAT=float32 python compare.py draw RUN --arm jax --n 100000 --seed S
  python compare.py compare RUN

Run with seeds 0, 1 and 2 on 2026-12-16 (5 x 10^4 per half, 10^5 draws): every arm passed under the current rule;
under the first rule (the null's failures + 2 sqrt of them) seed 0 failed two arms, which is why it was replaced."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))
from hepsimkernels import materials as M, mustop as S  # noqa: E402
import compare as C  # noqa: E402

MATS = {"G4_Al": M.ALUMINIUM, "G4_C": M.Material("G4_C", 2.0, 81.0, {"C": 1.0}), "G4_POLYSTYRENE": M.POLYSTYRENE,
        "G4_MYLAR": M.MYLAR}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--n", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run = Path(a.run)
    (run / "g4").mkdir(parents=True, exist_ok=True)
    for k, (mat, sign) in enumerate(C.CASES):
        m = MATS[mat]
        for h, half in enumerate("AB"):
            rng = np.random.default_rng(100 * k + h + 10000 * a.seed)
            r = S.at_rest(rng, np.full(a.n, 1 if sign == "mu+" else -1), m)
            b = run / "g4" / f"{C.tag(mat, sign)}_{half}"
            with open(f"{b}.csv", "w") as f:
                f.write("event,process,Z,A,decayed,dt_ns,T_MeV,ux,uy,uz\n")
                for i in range(a.n):
                    u = r.direction[i]
                    f.write(f"{i},fake,{r.Z[i]},{r.A[i]},{int(r.electron[i])},{r.time[i]:.10g},{r.T[i]:.10g},"
                            f"{u[0]:.10g},{u[1]:.10g},{u[2]:.10g}\n")
            els = [{"symbol": s, "Z": M.ELEMENTS[s][0], "A_g_mole": M.ELEMENTS[s][1], "mass_fraction": w,
                    "isotopes": []} for s, w in m.fractions.items()]
            Path(f"{b}.json").write_text(json.dumps({"geant4": "fake (mustop)", "material": {"name": mat,
                                                     "elements": els}, "processes": {}, "no_at_rest": 0,
                                                     "decay_without_electron": 0}))
    print(f"fake Geant4 sample -> {run / 'g4'}")


if __name__ == "__main__":
    main()
