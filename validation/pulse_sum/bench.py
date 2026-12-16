"""Benchmark of device.pulses.pulse_sum: the Pallas (Triton) kernel against the XLA form on synthetic lanes, for
agreement and time. usage: bench.py DTYPE [--lanes N] [--reps R] [--out record.json]

Lanes carry a geometric number of pulses (mean MEAN, at most CAP slots, start times sorted), each from one of ROWS
templates (a shaped unipolar pulse with a rise and decay that vary by row), and query either explicit times or a
lattice of bins. Each case is timed warm, the median of `reps` calls of each compiled form; agreement is the largest
absolute difference over the largest lane value, and the fraction of lane values that are identical."""
import argparse
import json
import platform
import statistics
import time

import numpy as np

CASES = {   # name: mean pulses, slots, queries, lattice stride (None: explicit query times), first slot used
    "sparse_explicit": (8.0, 64, 16, None, False),
    "dense_explicit": (32.0, 128, 16, None, False),
    "sparse_lattice": (8.0, 64, 8, 5, True),
}
ROWS, BINS, RATE, LOOKBACK, SPAN = 24, 4096, 1.0, 20.0, 1500.0


def templates():
    x = (np.arange(BINS) - BINS / 2) / RATE
    rise = np.linspace(2.0, 6.0, ROWS)[:, None]
    fall = np.linspace(15.0, 60.0, ROWS)[:, None]
    p = np.where(x > 0, (1 - np.exp(-np.maximum(x, 0) / rise)) * np.exp(-np.maximum(x, 0) / fall), 0.0)
    return (p / p.max(axis=1, keepdims=True)).astype(np.float32)


def lanes(rng, n, mean, cap, nq, lattice, first):
    m = np.minimum(rng.geometric(1 / mean, n), cap)
    valid = np.arange(cap)[None, :] < m[:, None]
    t = np.where(valid, np.sort(rng.uniform(0, SPAN, (n, cap)), axis=1), 1e9)
    d = rng.uniform(5.0, 40.0, (n, cap))
    k = rng.integers(0, ROWS - 1, (n, cap)).astype(np.int32)
    a, b, s = (rng.uniform(0, 1, (n, cap)).astype(np.float32) for _ in range(3))
    if lattice is None:
        q = np.sort(rng.uniform(0, SPAN + 100, (n, nq)), axis=1)
    else:
        q = rng.uniform(0, SPAN, n)[:, None] + lattice / RATE * np.arange(nq)[None, :]
    scale = rng.uniform(0.5, 2.0, n)
    f = rng.integers(0, 3, n).astype(np.int32) if first else None
    return t, d, k, a, b, s, valid, q, scale, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dtype", choices=("float32", "float64"))
    ap.add_argument("--lanes", type=int, default=65536)
    ap.add_argument("--reps", type=int, default=21)
    ap.add_argument("--out")
    o = ap.parse_args()

    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from hepsimkernels.device import pulses

    dt = jnp.dtype(o.dtype)
    table = jnp.asarray(templates())
    dev = jax.devices()[0]
    rec = {"dtype": o.dtype, "lanes": o.lanes, "reps": o.reps, "device": dev.device_kind, "platform": dev.platform,
           "jax": jax.__version__, "python": platform.python_version(), "pallas_available": pulses.pallas_available(),
           "cases": {}}
    rng = np.random.default_rng(20261212)
    for name, (mean, cap, nq, lattice, first) in CASES.items():
        t, d, k, a, b, s, valid, q, scale, f = lanes(rng, o.lanes, mean, cap, nq, lattice, first)
        args = [jnp.asarray(t, dt), jnp.asarray(d, dt), jnp.asarray(k), jnp.asarray(a), jnp.asarray(b),
                jnp.asarray(s), jnp.asarray(valid), jnp.asarray(q, dt), jnp.asarray(scale, dt), table]
        fj = None if f is None else jnp.asarray(f)
        kw = dict(rate=RATE, bins=BINS, lookback=LOOKBACK, lattice=lattice)
        out, ms = {}, {}
        for impl in ("xla", "pallas"):
            fn = jax.jit(lambda *x, first, impl=impl: pulses.pulse_sum(*x, first=first, impl=impl, **kw))
            t0 = time.perf_counter()
            out[impl] = np.asarray(fn(*args, first=fj).block_until_ready())
            compile_s = time.perf_counter() - t0
            times = []
            for _ in range(o.reps):
                t0 = time.perf_counter()
                fn(*args, first=fj).block_until_ready()
                times.append(time.perf_counter() - t0)
            ms[impl] = {"median_ms": 1e3 * statistics.median(times), "min_ms": 1e3 * min(times),
                        "first_call_s": compile_s}
        x, y = out["xla"], out["pallas"]
        peak = float(np.max(np.abs(x))) or 1.0
        rec["cases"][name] = {
            "mean_pulses": mean, "slots": cap, "queries": nq, "lattice": lattice, "first": first,
            "live_pulses_per_lane": float(valid.sum(1).mean()),
            "xla": ms["xla"], "pallas": ms["pallas"], "speedup": ms["xla"]["median_ms"] / ms["pallas"]["median_ms"],
            "max_abs_diff_over_peak": float(np.max(np.abs(x - y))) / peak,
            "identical_fraction": float(np.mean(x == y))}
        print(name, json.dumps(rec["cases"][name]), flush=True)
    if o.out:
        with open(o.out, "w") as fh:
            json.dump(rec, fh, indent=1)


if __name__ == "__main__":
    main()
