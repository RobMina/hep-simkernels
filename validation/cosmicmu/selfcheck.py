"""Check S1 of validation/cosmicmu/README.md: cosmicmu's phi-limited half-sphere (V6 with phi in [0, pi]) against its
own full-phi V6 sample restricted to phi in [0, pi], in float64 and float32.

    python validation/cosmicmu/selfcheck.py --n 10000000 --out record_s1.json
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare as C                                          # noqa: E402

PI = math.pi


def arm(gen, n, seed, dtype, restrict, edges_gen, chunk=1 << 20):
    import jax.numpy as jnp
    from hepsimkernels import cosmicmu as CM
    h = C.Hists("V6", edges_gen)
    f = gen.sampler(dtype=dtype)
    inside = 0
    for s in range(0, n, chunk):
        m = f(jnp.asarray(CM.particle_keys(seed, np.arange(s, s + chunk))))
        k = min(chunk, n - s)
        get = lambda a: np.asarray(a, dtype=np.float64)[:k]                     # noqa: E731
        p, th, ph, pos, q = get(m.p), get(m.theta), get(m.phi), get(m.position), get(m.charge)
        sel = (ph >= 0) & (ph < PI) if restrict else np.ones(k, bool)
        inside += int(sel.sum())
        h.fill(p[sel], th[sel], ph[sel], pos[sel], q[sel])
    return h, inside


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10_000_000)
    ap.add_argument("--seed", type=int, default=6060)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from hepsimkernels import cosmicmu as CM
    base = dict(C.CONFIGS["V6"][1])
    lim = CM.Generator(CM.HalfSphere(5.0), **base)                                 # phi in [0, pi]
    full = CM.Generator(CM.HalfSphere(5.0), **{**base, "phi_range": (0.0, 2 * PI)})
    out = {"n": a.n, "rate_limited": lim.rate(), "rate_full": full.rate(),
           "rate_ratio_minus_half": lim.rate() / full.rate() - 0.5, "dtypes": {}}
    for dtype in ("float64", "float32"):
        hl, _ = arm(lim, a.n, a.seed, dtype, False, lim)
        hf, inside = arm(full, a.n, a.seed + 1, dtype, True, lim)
        frac = inside / a.n
        tests = {}
        for k in hl.counts:
            if k == "charge":
                fa, fb = hl.counts[k][1] / hl.n, hf.counts[k][1] / hf.n
                f = (hl.counts[k][1] + hf.counts[k][1]) / (hl.n + hf.n)
                z = (fa - fb) / math.sqrt(f * (1 - f) * (1 / hl.n + 1 / hf.n))
                tests[k] = {"z": z, "p": float(2 * stats.norm.sf(abs(z)))}
            else:
                chi2, dof, p = C.chi2_two_sample(hl.counts[k], hf.counts[k])
                tests[k] = {"chi2": chi2, "dof": dof, "p": p}
        out["dtypes"][dtype] = {"inside_fraction": frac, "inside_pull": (frac - 0.5) / math.sqrt(0.25 / a.n),
                                "tests": tests}
        print(dtype, f"inside {frac:.6f}", min(t["p"] for t in tests.values()), flush=True)
    M = sum(len(d["tests"]) for d in out["dtypes"].values())
    ok = (abs(out["rate_ratio_minus_half"]) < 1e-9
          and all(abs(d["inside_pull"]) < 5 for d in out["dtypes"].values())
          and all(t["p"] > 1e-3 / M for d in out["dtypes"].values() for t in d["tests"].values()))
    out["M"], out["pass"] = M, ok
    print("S1", "PASS" if ok else "FAIL", f"M = {M}", f"rate ratio - 1/2 = {out['rate_ratio_minus_half']:.2e}")
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
