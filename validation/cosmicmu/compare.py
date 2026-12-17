"""cosmicmu against a reference sample, as validation/cosmicmu/README.md declares: two-sample chi2 per histogram,
the charge fraction, the rate; one JSON record per dtype.

The reference directory holds, per configuration V1-V7, `V<i>.bin` (float64 records p, theta, phi, x, y, z, charge,
in the reference's conventions) and `V<i>.json` (its rate). `--mapping` gives the conventions found by the probe:
theta_flip (the reference's theta is pi minus the zenith of the direction the muon comes from), phi_shift (added to
the reference's phi), z_offset per shape (added to the reference's z), length_unit_m (metres per reference length
unit), p_min_default.

    python validation/cosmicmu/compare.py --reference DIR --dtype float64 --n 10000000 --out record_float64.json
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PI = math.pi
CONFIGS = {   # shape, ranges (None: default), custom flux
    "V1": ("plane", {}, False),
    "V2": ("cylinder", {}, False),
    "V3": ("hsphere", {}, False),
    "V4": ("plane", {"p_range": (5.0, 200.0), "theta_range": (0.1, 1.0), "phi_range": (0.5, 2.5)}, False),
    "V5": ("cylinder", {"p_range": (1.0, 100.0), "theta_range": (1.0, PI / 2)}, False),
    "V6": ("hsphere", {"p_range": (0.5, 50.0), "theta_range": (0.0, 1.2), "phi_range": (0.0, PI)}, False),
    "V7": ("plane", {"p_range": (2.0, 200.0)}, True),
}
RECORD = 7


def gaisser(p, theta, xp):
    """The paper's example code 7 (a Gaisser-like J)."""
    c = xp.cos(theta)
    return 0.14 * xp.power(p, -2.7) * (1.0 / (1.0 + 1.1 * p * c / 115.0) + 0.054 / (1.0 + 1.1 * p * c / 850.0))


def generator(cid, mapping):
    from hepsimkernels import cosmicmu as CM
    shape, ranges, custom = CONFIGS[cid]
    geo = {"plane": CM.Plane((10.0, 10.0)), "cylinder": CM.Cylinder(5.0, 10.0),
           "hsphere": CM.HalfSphere(5.0)}[shape]
    kw = dict(ranges)
    if "phi_range" in kw:                                   # the reference's phi limits, in its phi convention
        kw["phi_range"] = tuple(v + mapping.get("phi_shift", 0.0) for v in kw["phi_range"])
    for cid_, rng in mapping.get("phi_range_override", {}).items():
        if cid_ == cid:
            kw["phi_range"] = tuple(rng)
    kw.setdefault("p_range", (mapping.get("p_min_default", CM.P_RANGE[0]), CM.P_RANGE[1]))
    return CM.Generator(geo, flux=gaisser if custom else None, unit=mapping.get("length_unit_m", 1.0), **kw)


def wrap(a):
    return (a + PI) % (2 * PI) - PI


class Hists:
    """Histograms of one arm for one configuration, filled chunk by chunk."""

    def __init__(self, cid, gen):
        shape = CONFIGS[cid][0]
        lp = np.log(gen.p_range)
        self.edges = {"lnp": np.linspace(lp[0], lp[1], 61), "theta": np.linspace(*gen.theta_range, 46),
                      "phi": np.linspace(*gen.phi_range, 37), "charge": np.array([-2.0, 0.0, 2.0])}
        if shape == "plane":
            self.edges |= {"x": np.linspace(-5, 5, 21), "y": np.linspace(-5, 5, 21)}
        elif shape == "cylinder":
            self.edges |= {"psi": np.linspace(-PI, PI, 37), "z": np.linspace(-5, 5, 21)}
        else:
            self.edges |= {"cos_theta0": np.linspace(0, 1, 26), "dphi0": np.linspace(-PI, PI, 37)}
        self.shape = shape
        self.e2 = (np.linspace(lp[0], lp[1], 21), np.linspace(*gen.theta_range, 16))
        self.counts = {k: np.zeros(len(e) - 1) for k, e in self.edges.items()}
        self.counts["lnp_theta"] = np.zeros(20 * 15)
        self.n = 0

    def fill(self, p, theta, phi, pos, q, radius=5.0):
        v = {"lnp": np.log(p), "theta": theta, "phi": phi, "charge": q}
        if self.shape == "plane":
            v |= {"x": pos[:, 0], "y": pos[:, 1]}
        elif self.shape == "cylinder":
            v |= {"psi": wrap(phi - np.arctan2(pos[:, 1], pos[:, 0])), "z": pos[:, 2]}
        else:
            v |= {"cos_theta0": pos[:, 2] / radius, "dphi0": wrap(np.arctan2(pos[:, 1], pos[:, 0]) - phi)}
        for k, e in self.edges.items():
            self.counts[k] += np.histogram(v[k], e)[0]
        self.counts["lnp_theta"] += np.histogram2d(np.log(p), theta, self.e2)[0].reshape(-1)
        self.n += len(p)


def chi2_two_sample(a, b):
    na, nb = a.sum(), b.sum()
    keep = (a + b) >= 20
    a2 = np.append(a[keep], a[~keep].sum())
    b2 = np.append(b[keep], b[~keep].sum())
    nz = (a2 + b2) > 0
    a2, b2 = a2[nz], b2[nz]
    chi2 = float(np.sum((math.sqrt(nb / na) * a2 - math.sqrt(na / nb) * b2) ** 2 / (a2 + b2)))
    dof = int(len(a2) - 1)
    return chi2, dof, float(stats.chi2.sf(chi2, dof))


def reference_arm(path, cid, gen, mapping, chunk=1 << 20):
    rec = np.memmap(path, dtype=np.float64, mode="r").reshape(-1, RECORD)
    h = Hists(cid, gen)
    shape = CONFIGS[cid][0]
    for s in range(0, len(rec), chunk):
        r = np.array(rec[s:s + chunk])
        theta = PI - r[:, 1] if mapping.get("theta_flip") else r[:, 1]
        phi = r[:, 2] + mapping.get("phi_shift", 0.0)
        lo = gen.phi_range[0]
        phi = lo + (phi - lo) % (2 * PI)
        pos = r[:, 3:6].copy()
        pos[:, 2] += mapping.get("z_offset", {}).get(shape, 0.0)
        h.fill(r[:, 0], theta, phi, pos, r[:, 6])
    return h


def cosmicmu_arm(cid, gen, n, seed, dtype, chunk=1 << 20):
    import jax.numpy as jnp
    from hepsimkernels import cosmicmu as CM
    h = Hists(cid, gen)
    f = gen.sampler(dtype=dtype)
    bad = 0
    for s in range(0, n, chunk):
        keys = CM.particle_keys(seed, np.arange(s, s + chunk))
        m = f(jnp.asarray(keys))
        k = min(chunk, n - s)
        get = lambda a: np.asarray(a, dtype=np.float64)[:k]                     # noqa: E731
        bad += int(k - np.asarray(m.ok)[:k].sum())
        h.fill(get(m.p), get(m.theta), get(m.phi), get(m.position), np.asarray(m.charge)[:k].astype(np.float64))
    return h, bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True)
    ap.add_argument("--dtype", choices=("float32", "float64"), required=True)
    ap.add_argument("--n", type=int, default=10_000_000)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--mapping", default="{}")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    mapping = json.loads(a.mapping)
    ref = Path(a.reference)
    out = {"dtype": a.dtype, "n": a.n, "seed": a.seed, "mapping": mapping, "configs": {}}
    for cid in a.configs.split(","):
        t0 = time.time()
        gen = generator(cid, mapping)
        hr = reference_arm(ref / f"{cid}.bin", cid, gen, mapping)
        hc, bad = cosmicmu_arm(cid, gen, a.n, a.seed + int(cid[1:]), a.dtype)
        tests = {}
        for k in hr.counts:
            if k == "charge":
                fa, fb = hc.counts[k][1] / hc.n, hr.counts[k][1] / hr.n
                f = (hc.counts[k][1] + hr.counts[k][1]) / (hc.n + hr.n)
                z = (fa - fb) / math.sqrt(f * (1 - f) * (1 / hc.n + 1 / hr.n))
                tests[k] = {"cosmicmu_plus_fraction": fa, "reference_plus_fraction": fb, "z": z,
                            "p": float(2 * stats.norm.sf(abs(z)))}
            else:
                chi2, dof, p = chi2_two_sample(hc.counts[k], hr.counts[k])
                tests[k] = {"chi2": chi2, "dof": dof, "p": p}
        custom = CONFIGS[cid][2]
        ours = gen.rate() if custom else gen.rate(horizontal_rate=129.0)
        rr = [json.loads(line) for line in (ref / f"{cid}_rates.jsonl").read_text().splitlines() if line.strip()]
        rates = np.array([r["rate_hz"] for r in rr])
        out["configs"][cid] = {"tests": tests, "n_reference": hr.n, "n_cosmicmu": hc.n, "not_accepted": bad,
                               "rate_cosmicmu": ours, "rate_reference": float(rates.mean()),
                               "rate_reference_sigma": float(rates.std(ddof=1) / math.sqrt(len(rates))),
                               "rate_reference_seeds": len(rates),
                               "efficiency": gen.efficiency, "seconds": time.time() - t0}
        print(cid, f"{time.time() - t0:.0f}s", min(t["p"] for t in tests.values()), flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
