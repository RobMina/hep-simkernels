"""Benchmark the device field transport (field_jax, ehelix_jax, msc_jax) against the NumPy references, in an analytic
solenoid-like field (no external data): bank twin, RK4 convergence and parity, propagation to a plane, the Highland
and tail-threshold kernels, and throughput.

    HEPSIMK_DEVICE_FLOAT=float64 python validation/field_transport/compare.py --out record_float64.json
    HEPSIMK_DEVICE_FLOAT=float32 python validation/field_transport/compare.py --out record_float32.json
    python validation/field_transport/compare.py --report record_float64.json record_float32.json   # Markdown

Criteria: criteria.json, declared before the first comparison. Throughput has no criterion (the record names the host
and the device).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def solenoid(lo, d, n, seed):
    """B_z = 2 T - z/4 m (clipped to [1, 2] T), B_r = -r/2 dB_z/dz, plus 1 mT noise, on a grid."""
    lo, d, n = np.asarray(lo, float), np.asarray(d, float), np.asarray(n)
    ax = [lo[k] + d[k] * np.arange(n[k]) for k in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    grad = np.where((Z > 0) & (Z < 4000), -2.5e-4, 0.0)
    bz = np.clip(2.0 - 2.5e-4 * Z, 1.0, 2.0)
    g = np.stack([-grad * X / 2, -grad * Y / 2, bz], -1)
    return g + 1e-3 * np.random.default_rng(seed).normal(size=g.shape)


MAPS = [  # (lo, spacing, n, reflect_y)
    ([-400.0, 0.0, -500.0], [10.0, 10.0, 10.0], [81, 41, 451], True),
    ([-800.0, -800.0, -1000.0], [25.0, 25.0, 25.0], [65, 65, 241], False),
    ([-2000.0, -2000.0, -3000.0], [100.0, 100.0, 100.0], [41, 41, 101], False),
]


def maps():
    return [(lo, d, n, solenoid(lo, d, n, i), r) for i, (lo, d, n, r) in enumerate(MAPS)]


def tracks(n, seed=1):
    rng = np.random.default_rng(seed)
    ct = rng.uniform(0.3, 0.9, n)
    ph = rng.uniform(0, 2 * np.pi, n)
    u = np.c_[np.sqrt(1 - ct ** 2) * np.cos(ph), np.sqrt(1 - ct ** 2) * np.sin(ph), ct]
    x = np.c_[rng.normal(0, 30, n), rng.normal(0, 30, n), rng.uniform(-100, 100, n)]
    p = rng.uniform(50, 150, n)
    q = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    return x, u, p, q


def _q99(a):
    return float(np.quantile(a, 0.99))


def run(out: Path) -> int:
    import jax
    import jax.numpy as jnp
    from hepsimkernels import ehelix as H, eloss, field as F, precision, transport as T
    from hepsimkernels import ehelix_jax as HJ, msc_jax as MJ
    crit_bytes = (HERE / "criteria.json").read_bytes()
    crit = json.loads(crit_bytes)
    dt = precision.FLOAT
    name = dt.name
    rec = {"dtype": name, "criteria_sha256": hashlib.sha256(crit_bytes).hexdigest(),
           "host": platform.processor() or platform.machine(),
           "device": f"{jax.devices()[0]} ({jax.devices()[0].device_kind})", "checks": {}, "throughput": {}}
    ok = True

    def check(key, passed, **vals):
        nonlocal ok
        rec["checks"][key] = {**vals, "pass": bool(passed)}
        ok &= bool(passed)

    bank = F.FieldBank(maps())
    dev = bank.device(dt)

    # 1. bank twin
    rng = np.random.default_rng(2)
    x = rng.uniform([-2200, -2200, -3200], [2200, 2200, 7200], (1_000_000, 3))
    x = np.asarray(x, dt).astype(float)      # the points the device sees (float32 rounding cannot switch maps)
    b, cov = bank.evaluate(x)
    bj, covj = jax.jit(dev.evaluate)(jnp.asarray(x, dt))
    d = float(np.abs(np.asarray(bj, float) - b).max())
    check("bank_twin", np.array_equal(np.asarray(covj), cov) and d <= crit["bank_twin"]["max_abs_T"][name],
          max_abs_T=d, covered_fraction=float(cov.mean()), coverage_identical=bool(np.array_equal(np.asarray(covj), cov)))

    # 2-3. RK4: convergence against fine NumPy steps, and parity with NumPy at the same step
    n, h, steps = 10000, 10.0, 200
    x0, u0, p, q = tracks(n)
    kq = H.K * q / p

    @jax.jit
    def device_rk4(x, u, kq):
        hh = jnp.full(x.shape[0], h, x.dtype)

        def body(_, c):
            xx, uu = c
            xn, un, _ = HJ.rk4(dev, xx, uu, kq, hh)
            return xn, un
        return jax.lax.fori_loop(0, steps, body, (x, u))

    args = (jnp.asarray(x0, dt), jnp.asarray(u0, dt), jnp.asarray(kq, dt))
    xd, _ = device_rk4(*args)
    xd = np.asarray(xd, float)
    t0 = time.perf_counter()
    jax.block_until_ready(device_rk4(*args))
    t_dev = time.perf_counter() - t0
    xs, us = x0.copy(), u0.copy()
    t0 = time.perf_counter()
    for _ in range(steps):
        xs, us = H.rk4(xs, us, p, q, bank, h)
    t_np = time.perf_counter() - t0
    xf, uf = x0.copy(), u0.copy()
    for _ in range(steps * 16):
        xf, uf = H.rk4(xf, uf, p, q, bank, h / 16)
    conv = np.linalg.norm(xd - xf, axis=1)
    par = np.linalg.norm(xd - xs, axis=1)
    check("rk4_convergence", _q99(conv) <= crit["rk4_convergence"]["q99_mm"][name], q99_mm=_q99(conv),
          max_mm=float(conv.max()), numpy_q99_mm=_q99(np.linalg.norm(xs - xf, axis=1)))
    check("rk4_vs_numpy", float(par.max()) <= crit["rk4_vs_numpy"]["max_mm"][name], max_mm=float(par.max()),
          q99_mm=_q99(par))
    rec["throughput"]["rk4_steps_per_s"] = {"device": n * steps / t_dev, "numpy_one_core": n * steps / t_np}

    # 4. propagate to a plane
    zs, smax = 1500.0, 6000.0
    xn_, un_, sn_, rn_ = np.zeros_like(x0), np.zeros_like(u0), np.zeros(n), np.zeros(n, bool)
    for sign in np.unique(q):            # the NumPy reference takes one charge per call
        m = q == sign
        xn_[m], un_[m], sn_[m], rn_[m] = H.propagate(x0[m], u0[m], p[m], float(sign), bank, h, zs, smax)
    prop = jax.jit(lambda x, u, p, q: HJ.propagate(dev, x, u, p, q, h, zs, smax))
    pargs = (jnp.asarray(x0, dt), jnp.asarray(u0, dt), jnp.asarray(p, dt), jnp.asarray(q, dt))
    xj, uj, sj, rj = prop(*pargs)
    t0 = time.perf_counter()
    jax.block_until_ready(prop(*pargs))
    t_prop = time.perf_counter() - t0
    rj = np.asarray(rj)
    agree = float((rj == rn_).mean())
    both = rj & rn_
    dx = np.linalg.norm(np.asarray(xj, float)[both] - xn_[both], axis=1)
    check("propagate", agree >= crit["propagate"]["reached_agreement"][name] and _q99(dx) <= crit["propagate"]["q99_mm"][name],
          reached_agreement=agree, reached_fraction=float(rn_.mean()), q99_mm=_q99(dx), max_mm=float(dx.max()))
    rec["throughput"]["propagate_tracks_per_s"] = {"device": n / t_prop}

    # 5. msc kernels
    rng = np.random.default_rng(3)
    pp = 10 ** rng.uniform(1, np.log10(5000), 100000)
    xx = 10 ** rng.uniform(-6, 1, 100000)
    th = eloss.highland_theta0(pp, xx)
    r1 = np.abs(np.asarray(MJ.highland_theta0(jnp.asarray(pp, dt), jnp.asarray(xx, dt)), float) / th - 1).max()
    chi = th ** 2 * 10 ** rng.uniform(-4, 0, 100000)
    r2 = np.abs(np.asarray(MJ.tail_threshold(jnp.asarray(chi, dt), jnp.asarray(th, dt)), float)
                / T.tail_threshold(chi, th) - 1).max()
    worst = float(max(r1, r2))
    check("msc", worst <= crit["msc"]["max_rel"][name], highland_max_rel=float(r1), tail_threshold_max_rel=float(r2))

    rec["pass"] = bool(ok)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))
    return 0 if ok else 1


def report(paths):
    recs = [json.loads(Path(p).read_text()) for p in paths]
    rows = ["| Check | " + " | ".join(r["dtype"] for r in recs) + " |", "|---|" + "---|" * len(recs)]
    for key in recs[0]["checks"]:
        cells = []
        for r in recs:
            c = r["checks"][key]
            vals = ", ".join(f"{k} {v:.3g}" for k, v in c.items() if isinstance(v, float))
            cells.append(("pass" if c["pass"] else "**fail**") + (f": {vals}" if vals else ""))
        rows.append(f"| `{key}` | " + " | ".join(cells) + " |")
    for key in recs[0]["throughput"]:
        rows.append(f"| {key} | " + " | ".join(", ".join(f"{k} {v:.3g}" for k, v in r["throughput"][key].items())
                                              for r in recs) + " |")
    print("\n".join(rows))
    print("\nDevice: " + recs[0]["device"] + "; host: " + recs[0]["host"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--report", nargs="+")
    a = ap.parse_args()
    if a.report:
        report(a.report)
    else:
        raise SystemExit(run(a.out or HERE / "record.json"))
