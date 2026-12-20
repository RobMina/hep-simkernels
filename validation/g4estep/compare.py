"""estep against Geant4 11.3.2 (g4estep outputs): e+- through a stack of boxes, with the criteria of criteria.json.

  python compare.py commands RUN [--events 250000]   # geometry and primaries files, RUN/commands.txt (stdlib only:
                                                     # it runs in the Geant4 image)
  python compare.py draw RUN [--n N] [--seed S]      # estep (NumPy float64) on the same sources, RUN/arms/*.npz
                    [--workers W] [--chunk J]        #   W processes; or only batch J (one grid job) into arms/parts
  python compare.py merge RUN [--n N]                # join the --chunk batches into RUN/arms/*.npz (same arrays)
  python compare.py compare RUN                      # tests, RUN/summary.json and a markdown table on stdout

Geometry (generic, public): a stack of four 20 mm polystyrene counters and one 19.05 mm aluminium plate with air gaps
of 2.7 and 1.35 mm, 400 x 400 mm, in a G4_AIR world 60 mm larger on every side; and the same stack turned (each box
and its centre rotated by Rz(20) Ry(15) Rx(30) about the origin), so no face is on an axis. Cases (CASES): Michel e+
and e- born uniformly in the aluminium, isotropic (the decay electrons of muons stopped there); and 40 MeV e- entering
the stack at 30 degrees from the normal. Each case runs in Geant4 as halves A and B (independent seeds); the null
compares A with B, the estep arm is compared with A + B. estep takes Geant4's production thresholds per material
(from the run's JSON) as its delta, photon and e+ (GS positron correction) cuts."""
import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CRIT = json.loads((HERE / "criteria.json").read_text())
MMU, ME = 105.6583755, 0.51099895
EMAX = MMU / 2 - ME
HALF_XY = 200.0
MARGIN = 60.0
# (material, thickness) from the -z face, with air gaps between
LAYERS = [("G4_POLYSTYRENE", 20.0), (None, 2.7), ("G4_POLYSTYRENE", 20.0), (None, 1.35), ("G4_Al", 19.05),
          (None, 1.35), ("G4_POLYSTYRENE", 20.0), (None, 2.7), ("G4_POLYSTYRENE", 20.0)]
TURN = (30.0, 15.0, 20.0)                     # rx, ry, rz [deg] of the turned stack
CASES = {"stack_eplus_michel": ("stack", -11, "michel"), "stack_eminus_michel": ("stack", 11, "michel"),
         "stack_eminus_40_30deg": ("stack", 11, "pencil"), "turned_eplus_michel": ("turned", -11, "michel")}
SEEDS = {"A": 101, "B": 202}


# ---------------------------------------------------------------- geometry (stdlib)

def rot(r):
    """Active R = Rz Ry Rx (degrees), as CLHEP rotateX, rotateY, rotateZ in that order."""
    ax, ay, az = (math.radians(v) for v in r)
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    Rx = [[1, 0, 0], [0, cx, -sx], [0, sx, cx]]
    Ry = [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]
    Rz = [[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]
    mul = lambda A, B: [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return mul(Rz, mul(Ry, Rx))


def apply(R, v):
    return [sum(R[i][k] * v[k] for k in range(3)) for i in range(3)]


def boxes(geo):
    """[(material, centre, half, rotation degrees)] and the world half-sizes."""
    total = sum(t for _, t in LAYERS)
    z = -total / 2
    out = []
    for mat, t in LAYERS:
        if mat:
            out.append((mat, [0.0, 0.0, z + t / 2], [HALF_XY, HALF_XY, t / 2], [0.0, 0.0, 0.0]))
        z += t
    if geo == "turned":
        R = rot(TURN)
        out = [(m, apply(R, c), h, list(TURN)) for m, c, h, _ in out]
        r = math.sqrt(2 * HALF_XY ** 2 + (total / 2) ** 2)        # bounding sphere of the stack
        world = [r + MARGIN] * 3
    else:
        world = [HALF_XY + MARGIN, HALF_XY + MARGIN, total / 2 + MARGIN]
    return out, world


def plate(geo):
    return next(i for i, b in enumerate(boxes(geo)[0]) if b[0] == "G4_Al")


def write_geometry(path, geo):
    bx, world = boxes(geo)
    lines = [f"world G4_AIR {world[0]:.6f} {world[1]:.6f} {world[2]:.6f}"]
    lines += [f"box {m} {c[0]:.9f} {c[1]:.9f} {c[2]:.9f} {h[0]} {h[1]} {h[2]} {r[0]} {r[1]} {r[2]}"
              for m, c, h, r in bx]
    Path(path).write_text("\n".join(lines) + "\n")


def michel(rng):
    while True:
        e = rng.random()
        if rng.random() <= e * e * (3 - 2 * e):
            return e * EMAX


def isotropic(rng):
    c = 2 * rng.random() - 1
    p = 2 * math.pi * rng.random()
    s = math.sqrt(max(0.0, 1 - c * c))
    return [s * math.cos(p), s * math.sin(p), c]


def primaries(case, n, seed):
    """[(pdg, x[3], u[3], T)] of one case."""
    geo, pdg, kind = CASES[case]
    rng = random.Random(seed)
    bx, world = boxes(geo)
    m, c, h, r = bx[plate(geo)]
    R = rot(r)
    total = sum(t for _, t in LAYERS)
    out = []
    for _ in range(n):
        if kind == "michel":
            loc = [(2 * rng.random() - 1) * h[k] for k in range(3)]
            x = [c[k] + v for k, v in enumerate(apply(R, loc))]
            out.append((pdg, x, isotropic(rng), michel(rng)))
        else:                                   # pencil: 40 MeV at 30 deg to +z, aimed at a point spread over 10 cm
            th = math.radians(30.0)
            u = [math.sin(th), 0.0, math.cos(th)]
            tx, ty = (rng.random() - 0.5) * 100, (rng.random() - 0.5) * 100
            d = (total / 2 + 30.0) / math.cos(th)
            x = [tx - u[0] * d, ty - u[1] * d, -u[2] * d]
            out.append((pdg, x, u, 40.0))
    return out


def cmd_commands(a):
    run = Path(a.run)
    (run / "g4").mkdir(parents=True, exist_ok=True)
    (run / "inputs").mkdir(exist_ok=True)
    for geo in ("stack", "turned"):
        write_geometry(run / "inputs" / f"{geo}.geo", geo)
    lines = []
    for k, case in enumerate(CASES):
        for half, seed in SEEDS.items():
            s = seed + 10 * k
            p = run / "inputs" / f"{case}_{half}.prim"
            with open(p, "w") as f:
                for pdg, x, u, T in primaries(case, a.events, s):
                    f.write(f"{pdg} {x[0]:.9f} {x[1]:.9f} {x[2]:.9f} {u[0]:.12f} {u[1]:.12f} {u[2]:.12f} {T:.9f}\n")
            lines.append(f"geometry={run / 'inputs' / (CASES[case][0] + '.geo')} primaries={p} seed={s} "
                         f"out={case}_{half}")
    (run / "commands.txt").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} shards -> {run / 'commands.txt'}")


# ---------------------------------------------------------------- estep arm

def piece_world(geo):
    import numpy as np
    from hepsimkernels import estep
    pieces = []
    for m, c, h, r in boxes(geo)[0]:
        R = np.array(rot(r))
        c = np.array(c)
        planes = []
        for k in range(3):
            n = R[:, k]
            planes += [(*n, n @ c + h[k]), (*(-n), -(n @ c) + h[k])]
        corners = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        pts = corners @ R.T + c
        pieces.append((m, np.array(planes), pts.min(0), pts.max(0)))
    return estep.PieceWorld(pieces)


def _draw_chunk(job):
    """One kernel batch of one case: (case index, case, run, n, seed, start) -> dict of per-primary arrays. The
    random stream depends on (case, seed, start) only, so the result does not depend on the number of workers."""
    import numpy as np
    sys.path.insert(0, str(HERE.parent.parent))
    from hepsimkernels import estep, materials as M
    k, case, run, n, seed, i = job
    mats = {"G4_POLYSTYRENE": M.POLYSTYRENE, "G4_Al": M.ALUMINIUM, "G4_AIR": M.AIR}
    geo = CASES[case][0]
    thr = json.loads((Path(run) / "g4" / f"{case}_A.json").read_text())["thresholds_MeV"]
    tcut = {m: thr[m]["e-"] for m in thr}
    kcut = {m: thr[m]["gamma"] for m in thr}
    pcut = {m: thr[m]["e+"] for m in thr}
    world = piece_world(geo)
    _, wh = boxes(geo)
    nb = len(boxes(geo)[0])
    chunk = primaries(case, n, 9000 + k + 100 * seed)[i:i + CRIT["kernel_batch"]]
    rng = np.random.default_rng([7000 + k + 100 * seed, i])
    pdg = np.array([p[0] for p in chunk])
    x = np.array([p[1] for p in chunk])
    u = np.array([p[2] for p in chunk])
    T0 = np.array([p[3] for p in chunk])
    r = estep.transport(rng, world, mats, x, u, T0, tcut, kcut, -np.array(wh), np.array(wh), positron=pdg < 0,
                        max_step=CRIT["max_step_mm"], air=M.AIR, pcut=pcut)
    m = len(chunk)
    ed = np.zeros((m, nb))
    for p, dep in r.edep.items():
        ed[:, p] = dep
    cnt = lambda s: (np.bincount(s.track, minlength=m), np.bincount(s.track, s.energy, minlength=m))
    (n_b, E_b), (n_a, E_a), (n_d, E_d) = cnt(r.photons), cnt(r.annihilation), cnt(r.deltas)
    return dict(T0=T0, fate=r.escaped.astype(int), T=np.where(r.escaped, r.T, 0.0), x=r.position, u=r.direction,
                path=r.path, n_brem=n_b, E_brem=E_b, n_anni=n_a, E_anni=E_a, n_delta=n_d, E_delta=E_d, edep=ed,
                edep_air=r.air)


def cmd_draw(a):
    import time
    import numpy as np
    run = Path(a.run)
    (run / "arms").mkdir(exist_ok=True)
    jobs = [(k, case, str(run), a.n, a.seed, i) for k, case in enumerate(CASES)
            for i in range(0, a.n, CRIT["kernel_batch"])]
    if a.chunk is not None:
        # one batch only (one grid job): arms/parts/<case>_<start>.npz; `merge` joins them in start order
        k, case, _, _, _, start = jobs[a.chunk]
        (run / "arms" / "parts").mkdir(exist_ok=True)
        t0 = time.time()
        out = _draw_chunk(jobs[a.chunk])
        np.savez_compressed(run / "arms" / "parts" / f"{case}_{start:07d}.npz", **out)
        print(f"chunk {a.chunk}/{len(jobs)}: {case} start {start}, {len(out['T0'])} primaries, "
              f"wall {time.time() - t0:.1f} s")
        return
    t0 = time.time()
    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(a.workers) as pool:
            parts = pool.map(_draw_chunk, jobs, chunksize=1)
    else:
        parts = [_draw_chunk(j) for j in jobs]
    wall = time.time() - t0
    for case in CASES:
        mine = [p for p, j in zip(parts, jobs) if j[1] == case]
        out = {kk: np.concatenate([p[kk] for p in mine]) for kk in mine[0]}
        np.savez_compressed(run / "arms" / f"estep_float64_{case}.npz", **out)
        print(f"estep {case}: {a.n} primaries, escaped {out['fate'].mean():.4f}")
    print(f"draw: {len(CASES) * a.n} primaries, {a.workers} workers, wall {wall:.1f} s, "
          f"{1e3 * wall * a.workers / (len(CASES) * a.n):.2f} core-ms per primary")


def cmd_merge(a):
    """Join the batches of `draw --chunk` (arms/parts) into the per-case arms, as one `draw` run writes them."""
    import numpy as np
    run = Path(a.run)
    for case in CASES:
        parts = []
        for start in range(0, a.n, CRIT["kernel_batch"]):
            f = run / "arms" / "parts" / f"{case}_{start:07d}.npz"
            if not f.exists():
                raise SystemExit(f"merge: missing {f}")
            parts.append(dict(np.load(f)))
        out = {kk: np.concatenate([p[kk] for p in parts]) for kk in parts[0]}
        np.savez_compressed(run / "arms" / f"estep_float64_{case}.npz", **out)
        print(f"estep {case}: {len(out['T0'])} primaries from {len(parts)} batches, escaped {out['fate'].mean():.4f}")


# ---------------------------------------------------------------- tests

def load_g4(run, case, half):
    import numpy as np
    import pandas as pd
    df = pd.read_csv(Path(run) / "g4" / f"{case}_{half}.csv")
    ed = df[[c for c in df.columns if c.startswith("edep_") and c != "edep_air"]].to_numpy()
    d = {c: df[c].to_numpy() for c in ("T0", "fate", "T", "path", "n_brem", "E_brem", "n_anni", "E_anni", "n_delta",
                                        "E_delta", "edep_air")}
    d["x"] = df[["x", "y", "z"]].to_numpy()
    d["u"] = df[["ux", "uy", "uz"]].to_numpy()
    d["edep"] = ed
    return d


def concat(a, b):
    import numpy as np
    return {k: np.concatenate([a[k], b[k]]) for k in a}


def exit_face(x, wh):
    """0..5: -x, +x, -y, +y, -z, +z face of the world box (by the coordinate nearest its face)."""
    import numpy as np
    rel = np.abs(x) / np.array(wh)
    k = rel.argmax(1)
    return 2 * k + (x[np.arange(len(x)), k] > 0)


def tests(ref, arm, geo):
    import numpy as np
    from scipy import stats
    out = []
    zc, pc = CRIT["z_max"], CRIT["p_min"]
    az = float(2 * stats.norm.sf(zc))

    def z(tier, name, val):
        out.append((tier, name, float(val), float(2 * stats.norm.sf(abs(val))), abs(val) < zc, az))

    def p(tier, name, val, pv):
        out.append((tier, name, float(val), float(pv), pv > pc, pc))

    def prop(k1, n1, k2, n2):
        p1, p2 = k1 / n1, k2 / n2
        s = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
        return (p1 - p2) / s if s > 0 else 0.0

    def mean(x1, x2):
        s = math.sqrt(x1.var() / x1.size + x2.var() / x2.size)
        return (x1.mean() - x2.mean()) / s if s > 0 else 0.0

    def chi2(x1, x2, edges):
        h1 = np.histogram(x1, edges)[0].astype(float)
        h2 = np.histogram(x2, edges)[0].astype(float)
        m1, m2, a1, a2 = [], [], 0.0, 0.0
        for u_, v_ in zip(h1, h2):
            a1, a2 = a1 + u_, a2 + v_
            if a1 + a2 >= CRIT["min_bin_count"]:
                m1.append(a1); m2.append(a2); a1 = a2 = 0.0
        if a1 + a2 and m1:
            m1[-1] += a1; m2[-1] += a2
        m1, m2 = np.array(m1), np.array(m2)
        if m1.size < 2:
            return 0.0, 1.0
        N1, N2 = m1.sum(), m2.sum()
        c = (((math.sqrt(N2 / N1) * m1 - math.sqrt(N1 / N2) * m2) ** 2) / (m1 + m2)).sum()
        return c, float(stats.chi2.sf(c, m1.size - 1))

    n1, n2 = ref["fate"].size, arm["fate"].size
    e1, e2 = ref["fate"] == 1, arm["fate"] == 1
    z("E", "E1 escape fraction", prop(e1.sum(), n1, e2.sum(), n2))
    p("E", "E2 exit T", *chi2(ref["T"][e1], arm["T"][e2], np.linspace(0, CRIT["T_max_MeV"], CRIT["T_bins"] + 1)))
    _, wh = boxes(geo)
    f1, f2 = exit_face(ref["x"][e1], wh), exit_face(arm["x"][e2], wh)
    p("E", "E5 exit face", *chi2(f1, f2, np.arange(7) - 0.5))
    for k in range(ref["edep"].shape[1]):
        d1, d2 = ref["edep"][:, k], arm["edep"][:, k]
        z("E", f"E3 mean edep box {k}", mean(d1, d2))
        z("E", f"E3 fraction edep>0 box {k}", prop((d1 > 0).sum(), n1, (d2 > 0).sum(), n2))
        hi = np.quantile(d1[d1 > 0], 0.995) if (d1 > 0).sum() > 100 else 1.0
        p("E", f"E3 edep spectrum box {k}", *chi2(d1[d1 > 0], d2[d2 > 0], np.linspace(0, hi, CRIT["edep_bins"] + 1)))
    z("E", "E4 brem photons per primary", mean(ref["n_brem"], arm["n_brem"]))
    z("E", "E4 brem energy per primary", mean(ref["E_brem"], arm["E_brem"]))
    z("E", "E4 deltas per primary", mean(ref["n_delta"], arm["n_delta"]))
    z("E", "E4 delta energy per primary", mean(ref["E_delta"], arm["E_delta"]))
    if (ref["n_anni"] > 0).any():
        z("E", "E4 annihilations per primary", mean(ref["n_anni"] / 2, arm["n_anni"] / 2))
    z("E", "E6 air loss per primary", mean(ref["edep_air"], arm["edep_air"]))
    # A: angles and positions where the primary leaves the world (eslab's multiple scattering differs from option 4's
    # by percent-level shape: validation/g4slab), on the main exit faces
    for face in (4, 5):
        s1, s2 = e1.copy(), e2.copy()
        s1[e1] = f1 == face
        s2[e2] = f2 == face
        if s1.sum() < CRIT["min_class"] or s2.sum() < CRIT["min_class"]:
            continue
        nrm = np.zeros(3)
        nrm[2] = 1.0 if face == 5 else -1.0
        c1, c2 = ref["u"][s1] @ nrm, arm["u"][s2] @ nrm
        p("A", f"A1 exit cos to normal face {face}", *chi2(c1, c2, np.linspace(0, 1, CRIT["angle_bins"] + 1)))
        r1, r2 = np.hypot(ref["x"][s1, 0], ref["x"][s1, 1]), np.hypot(arm["x"][s2, 0], arm["x"][s2, 1])
        p("A", f"A2 exit radius face {face}", *chi2(r1, r2, np.linspace(0, np.quantile(r1, 0.99), 31)))
        for q in CRIT["envelope_quantiles"]:
            a1, a2 = np.degrees(np.arccos(np.clip(np.quantile(c1, 1 - q), -1, 1))), \
                np.degrees(np.arccos(np.clip(np.quantile(c2, 1 - q), -1, 1)))
            rel = (a2 - a1) / a1 if a1 > 0 else 0.0
            out.append(("A-envelope", f"A1 angle q{int(q * 100)} face {face}", rel, float("nan"),
                        abs(rel) <= CRIT["envelope_rel"][str(q)], 0.0))
    return out


def cmd_compare(a):
    from scipy import stats
    run = Path(a.run)
    import numpy as np
    res = {"null": [], "estep_float64": []}
    info = {}
    for case, (geo, _, _) in CASES.items():
        A, B = load_g4(run, case, "A"), load_g4(run, case, "B")
        info[case] = json.loads((run / "g4" / f"{case}_A.json").read_text())
        d = dict(np.load(run / "arms" / f"estep_float64_{case}.npz"))
        # the declared sample sizes (a pilot's outputs left in the RUN directory would otherwise pass unseen)
        sizes = {"Geant4 A": len(A["T0"]), "Geant4 B": len(B["T0"]), "estep": len(d["T0"])}
        want = {"Geant4 A": CRIT["events_per_half"], "Geant4 B": CRIT["events_per_half"],
                "estep": CRIT["kernel_primaries"]}
        bad = {k: (sizes[k], want[k]) for k in sizes if sizes[k] != want[k]}
        if bad:
            raise SystemExit(f"compare: {case}: sample sizes differ from criteria.json (got, declared): {bad}")
        res["null"] += [(case,) + t for t in tests(A, B, geo)]
        res["estep_float64"] += [(case,) + t for t in tests(concat(A, B), d, geo)]
    summary = {"criteria": CRIT, "g4": info, "arms": {}}
    print("| arm | tier | tests | failures | expected | allowed | min p | pass |")
    print("|---|---|---:|---:|---:|---:|---:|---|")
    for arm, rows in res.items():
        summary["arms"][arm] = {}
        for tier in ("E", "A", "A-envelope"):
            tr = [r for r in rows if r[1] == tier]
            if not tr:
                continue
            nf = sum(not r[-2] for r in tr)
            if tier == "A-envelope":
                ok, expected, allowed, pmin = nf == 0, 0.0, 0, float("nan")
            else:
                expected = sum(r[-1] for r in tr)
                allowed = int(stats.poisson.ppf(CRIT["count_quantile"], expected))
                pmin = min(r[4] for r in tr)
                ok = nf <= allowed and pmin >= CRIT["p_floor"]
            summary["arms"][arm][tier] = {"tests": len(tr), "failures": nf, "expected": expected, "allowed": allowed,
                                          "min_p": pmin, "pass": bool(ok),
                                          "failed": [(r[0], r[2], r[3], r[4]) for r in tr if not r[-2]], "rows": tr}
            # tier A strict is reported without a pass line (criteria.json tier_A_mode_decided); A-envelope decides
            verdict = "report only" if tier == "A" else ("yes" if ok else "NO")
            if tier == "A":
                summary["arms"][arm][tier]["pass"] = None
            print(f"| {arm} | {tier} | {len(tr)} | {nf} | {expected:.1f} | {allowed} | {pmin:.2g} | {verdict} |")
        tiers = summary["arms"][arm]
        summary["arms"][arm]["pass"] = all(tiers[t]["pass"] for t in ("E", "A-envelope") if t in tiers)
    print()
    for arm in res:
        print(f"{arm}: {'PASS' if summary['arms'][arm]['pass'] else 'FAIL'} (tier E and tier A envelope)")
    (run / "summary.json").write_text(json.dumps(summary, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("commands"); c.add_argument("run"); c.add_argument("--events", type=int, default=250_000)
    d = sp.add_parser("draw"); d.add_argument("run"); d.add_argument("--n", type=int, default=100_000)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--workers", type=int, default=1)
    d.add_argument("--chunk", type=int, default=None,
                   help="run only batch CHUNK of the 4 x ceil(n / kernel_batch) batches (one grid job), into arms/parts")
    g = sp.add_parser("merge"); g.add_argument("run"); g.add_argument("--n", type=int, default=100_000)
    m = sp.add_parser("compare"); m.add_argument("run")
    a = ap.parse_args()
    {"commands": cmd_commands, "draw": cmd_draw, "merge": cmd_merge, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    main()
