"""Verdict over the compare.py records of both dtypes (the family of README.md's plan): every p > 0.001 / M, rate
within 0.2 %.

    python validation/cosmicmu/summarise.py record_float64.json record_float32.json
"""
import json
import math
import sys


def main(paths):
    recs = [json.load(open(p)) for p in paths]
    tests = [(r["dtype"], cid, k, t) for r in recs for cid, c in r["configs"].items() for k, t in c["tests"].items()]
    M = len(tests)
    alpha = 1e-3 / M
    fails = [(d, c, k, t["p"]) for d, c, k, t in tests if not t["p"] > alpha]
    print(f"tests M = {M}, threshold p > {alpha:.3g}; smallest p = {min(t['p'] for *_, t in tests):.3g}")
    for d, c, k, p in fails:
        print("FAIL shape", d, c, k, f"p = {p:.3g}")
    rate_fail = []
    for r in recs:
        for cid, c in r["configs"].items():
            if c["rate_reference"]:
                rel = c["rate_cosmicmu"] / c["rate_reference"] - 1
                sig = math.hypot(c.get("rate_reference_sigma", 0.0), c.get("rate_cosmicmu_sigma", 0.0)) / c["rate_reference"]
                ok = abs(rel) <= 2e-3 + 3 * sig
                print(r["dtype"], cid, f"rate cosmicmu {c['rate_cosmicmu']:.6g} reference {c['rate_reference']:.6g}",
                      f"rel {rel:+.2e} (reference sigma {sig:.1e})", "ok" if ok else "FAIL")
                if not ok:
                    rate_fail.append((r["dtype"], cid, rel))
            if c["not_accepted"]:
                print("not accepted within max_attempts:", r["dtype"], cid, c["not_accepted"])
    print("PASS" if not fails and not rate_fail else "FAIL")
    return 0 if not fails and not rate_fail else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
