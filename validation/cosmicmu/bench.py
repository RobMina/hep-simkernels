"""cosmicmu throughput, as validation/cosmicmu/README.md declares:

- `gen`: muons per second per shape over the default ranges (median of warm calls, block_until_ready);
- `box`: cost per muon crossing a target box: cosmicmu from a half-sphere enclosing the box plus the line-box test,
  against cryjax (CRY 1.7 on device: raw + projection_device.select, muon rows, min_ke_mev 50) when it is installed
  and CRYDATAPATH is set. The crossing rate (Hz) of each is also given, a physics cross-check of the two models.

    python validation/cosmicmu/bench.py float32 --out record_<device>_float32.json [--batch 1000000] [--reps 11]

One CPU thread: XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" on one core.
"""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BOXES = {"small": (4.0, 4.0, 4.0), "large": (12.0, 6.0, 25.0)}      # metres, x, y (horizontal), z (up)
P_MIN = math.sqrt((50.0 + 105.6583755) ** 2 - 105.6583755 ** 2) / 1000.0   # GeV/c at a kinetic energy of 50 MeV


def _timed(fn, reps):
    import jax
    jax.block_until_ready(fn())                                     # compile and warm
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        jax.block_until_ready(fn())
        ts.append(time.perf_counter() - t)
    return statistics.median(ts), min(ts)


def bench_gen(dtype, batch, reps, first_rounds=(None,)):
    """Muons per second per shape and device schedule (first_round; None: the backend default), keys made in the jit
    from the muon indices (a production loop's case) and, for the default schedule, keys passed in."""
    import jax
    import jax.numpy as jnp
    from hepsimkernels import cosmicmu as CM
    out = {}
    shapes = {"plane": CM.Plane((10.0, 10.0)), "cylinder": CM.Cylinder(5.0, 10.0), "hsphere": CM.HalfSphere(5.0)}
    for name, shape in shapes.items():
        g = CM.Generator(shape)
        res = {"batch": batch, "efficiency": g.efficiency}
        for k1 in first_rounds:
            run = jax.jit(lambda start, k1=k1: g.sample(CM.particle_keys(1, start + jnp.arange(batch, dtype=jnp.int64),
                                                                         jnp), dtype=dtype, xp=jnp, first_round=k1))
            med, best = _timed(lambda: run(0), reps)
            res[f"iota_k{k1}"] = {"median_s": med, "best_s": best, "muons_per_s": batch / med}
            print("gen", name, dtype, f"first_round={k1}", f"{batch / med:.4g} muons/s", flush=True)
        f = g.sampler(dtype=dtype)
        keys = jnp.asarray(CM.particle_keys(1, np.arange(batch)))
        med, best = _timed(lambda: f(keys), reps)
        res["keys_in"] = {"median_s": med, "best_s": best, "muons_per_s": batch / med}
        res["muons_per_s"] = max(v["muons_per_s"] for v in res.values() if isinstance(v, dict))
        print("gen", name, dtype, "keys in", f"{batch / med:.4g} muons/s", flush=True)
        out[name] = res
    return out


def box_hits(pos, mom, lo, hi, xp):
    """Rays pos + s (mom / |mom|), s >= 0, that cross the box [lo, hi] (slab test)."""
    d = mom / xp.linalg.norm(mom, axis=1, keepdims=True)
    inv = 1.0 / xp.where(d == 0, 1e-30, d)
    t0, t1 = (lo - pos) * inv, (hi - pos) * inv
    tin = xp.max(xp.minimum(t0, t1), axis=1)
    tout = xp.min(xp.maximum(t0, t1), axis=1)
    return (tout > xp.maximum(tin, 0.0))


def bench_box_cosmicmu(dtype, batch, reps):
    import jax
    import jax.numpy as jnp
    from hepsimkernels import cosmicmu as CM
    out = {}
    for name, (lx, ly, lz) in BOXES.items():
        R = math.sqrt((lx / 2) ** 2 + (ly / 2) ** 2 + lz ** 2) * 1.0001
        gen = CM.Generator(CM.HalfSphere(R), p_range=(P_MIN, 1000.0))
        lo = jnp.asarray([-lx / 2, -ly / 2, 0.0], dtype)
        hi = jnp.asarray([lx / 2, ly / 2, lz], dtype)
        keys = jnp.asarray(CM.particle_keys(2, np.arange(batch)))

        @jax.jit
        def run(k):
            m = gen.sample(k, dtype=dtype, xp=jnp)
            return jnp.sum(box_hits(m.position, m.momentum, lo, hi, jnp))

        hits = int(run(keys))
        med, best = _timed(lambda: run(keys), reps)
        rate = gen.rate(horizontal_rate=None) * hits / batch
        out[name] = {"batch": batch, "hits": hits, "median_s": med, "s_per_crossing_muon": med / max(hits, 1),
                     "crossing_rate_hz": rate, "generated_rate_hz": gen.rate()}
        print("box cosmicmu", name, dtype, f"{med / max(hits, 1):.3g} s/muon", f"{rate:.4g} Hz", flush=True)
    return out


def bench_box_cryjax(dtype, showers, reps):
    import jax
    import jax.numpy as jnp
    from cryjax import device as CD, projection as CP, projection_device as PD
    tables, meta = CD.device_tables(dtype=dtype)
    out = {"tables": {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in meta.items()}}
    cap = 4 * showers
    for name, (lx, ly, lz) in BOXES.items():
        top = lz * 1000.0
        cfg = PD.device_config(CP.Projection(
            reference_mm=(0.0, 0.0, top + 1.0), target_min_mm=(-lx * 500, -ly * 500, 0.0),
            target_max_mm=(lx * 500, ly * 500, top), world_min_mm=(-lx * 500 - 1000, -ly * 500 - 1000, -1000.0),
            world_max_mm=(lx * 500 + 1000, ly * 500 + 1000, top + 1000.0), min_ke_mev=50.0))
        selcap = max(4096, showers // 8)
        pending = jnp.zeros((selcap, 9), dtype)
        key = CD.make_key(3)

        @jax.jit
        def run(k):
            r = CD.raw(tables, k, 0.0, showers=showers, capacity=cap, dtype=dtype)
            s = PD.select(r, cfg, k, pending, 0, showers=showers, selected_capacity=selcap, axes=(0, 1, 2),
                          dtype=dtype)
            rows = s["rows"]
            valid = jnp.arange(selcap) < s["row_count"]
            mu = jnp.sum(valid & (jnp.abs(rows[:, 0]) == 13))
            return mu, r["clocks"][-1], s["overflow"] | r["overflow"]

        mu, live, over = (np.asarray(v) for v in run(key))
        med, best = _timed(lambda: run(key), reps)
        out[name] = {"showers": showers, "muon_rows": int(mu), "live_s": float(live), "overflow": bool(over),
                     "median_s": med, "s_per_crossing_muon": med / max(int(mu), 1),
                     "crossing_rate_hz": int(mu) / float(live)}
        print("box cryjax", name, dtype, f"{med / max(int(mu), 1):.3g} s/muon", f"{int(mu) / float(live):.4g} Hz",
              flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dtype", choices=("float32", "float64"))
    ap.add_argument("--batch", type=int, default=1_000_000)
    ap.add_argument("--reps", type=int, default=11)
    ap.add_argument("--showers", type=int, default=200_000)
    ap.add_argument("--skip-cryjax", action="store_true")
    ap.add_argument("--only-cryjax", action="store_true")
    ap.add_argument("--first-rounds", default="default", help="comma list of first_round values, or default")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import jax
    from hepsimkernels.device import rng
    rng._jax()
    rec = {"dtype": a.dtype, "device": str(jax.devices()[0]), "backend": jax.default_backend(),
           "jax": jax.__version__, "xla_flags": os.environ.get("XLA_FLAGS", "")}
    if not a.only_cryjax:
        k1s = tuple(None if v == "default" else int(v) for v in a.first_rounds.split(","))
        rec["gen"] = bench_gen(a.dtype, a.batch, a.reps, k1s)
        rec["box_cosmicmu"] = bench_box_cosmicmu(a.dtype, a.batch, a.reps)
    if not a.skip_cryjax and os.environ.get("CRYDATAPATH"):
        rec["box_cryjax"] = bench_box_cryjax(a.dtype, a.showers, a.reps)
    Path(a.out).write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
