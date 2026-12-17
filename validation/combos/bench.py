"""combos / combos_jax / coincidence_jax benchmark: the layered combination search on the device against the NumPy
reference (same decisions checked), and the windowed k-of-N kernel per group and sample.

  python validation/combos/bench.py [--groups 20000,200000] [--nmax 4,6] [--hits 2,4] [--samples 64]
Prints one line per case: the median wall of each in ms on the default JAX device, and whether the decisions agree."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

from hepsimkernels import precision  # noqa: F401  (x64 on)
from hepsimkernels import coincidence_jax as CJ
from hepsimkernels import combos, combos_jax

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from test_combos import _hits  # noqa: E402


def wall(f, reps=5):
    jax.block_until_ready(f())
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        jax.block_until_ready(f())
        ts.append(time.perf_counter() - t)
    return 1e3 * float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="20000,200000")
    ap.add_argument("--nmax", default="4,6")
    ap.add_argument("--hits", default="2,4")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--numpy-max", type=int, default=50000, help="skip the NumPy timing above this many groups")
    a = ap.parse_args()
    print(f"device {jax.devices()[0].device_kind}")
    for ng in map(int, a.groups.split(",")):
        for nmax in map(int, a.nmax.split(",")):
            for mh in map(int, a.hits.split(",")):
                h = _hits(ng + nmax + mh, ng=ng, nmax=nmax, max_per=mh)
                gid, lay, x, y, lo, hi, msd, m, ng_, nmax_ = h
                r = len(gid)
                f = combos_jax._jitted(ng_, nmax_, combos.MAX_HITS, combos.CHUNK)
                args = [jnp.asarray(v) for v in (gid, lay, x, y)] + [jnp.ones(r, bool)] + \
                    [jnp.asarray(v) for v in (lo, hi, msd, m)]
                t_d = wall(lambda: f(*args))
                got = np.asarray(f(*args))
                if ng <= a.numpy_max:
                    t0 = time.perf_counter()
                    want = combos.combination_ok(*h)
                    t_h = 1e3 * (time.perf_counter() - t0)
                    same = bool((got == want).all())
                else:
                    t_h, same = float("nan"), None
                print(f"combos  groups {ng:>7} nmax {nmax} hits/layer <= {mh}  rows {r:>8}  numpy {t_h:9.1f} ms  "
                      f"device {t_d:8.2f} ms  pass {got.mean():.3f}  same {same}")
    rng = np.random.default_rng(1)
    for ng in map(int, a.groups.split(",")):
        nmax, K, S = 4, 8, a.samples
        ch = min(ng, CJ.window_chunk(S, 1 << nmax, K))
        ts = jnp.asarray(rng.normal(0, 4, (ch, S, K)))
        lay = jnp.asarray(rng.integers(0, nmax, (ch, K)))
        valid = jnp.ones((ch, K), bool)
        W = jnp.full(ch, 5.0)
        k = jnp.full(ch, 3, jnp.int32)
        pb = CJ.pattern_probs(jnp.asarray(rng.uniform(0.5, 1.0, (ch, nmax))), nmax)
        t_w = wall(lambda: CJ.window_q_jit(ts, lay, valid, W, k, pb, nmax))
        print(f"window  groups/call {ch:>6} samples {S} candidates {K} layers {nmax}  device {t_w:8.2f} ms  "
              f"{1e6 * t_w / ch:8.3f} ns/group")


if __name__ == "__main__":
    main()
