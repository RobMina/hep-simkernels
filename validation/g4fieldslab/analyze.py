"""Compare hep-simkernels' step_transport in a magnetic field with the Geant4 captures of campaign.py (fieldslab.cc).

    python validation/g4fieldslab/analyze.py RUN_DIR --arms null,numpy --cases B3 --output rec_B3_np.json
    HEPSIMK_DEVICE_FLOAT=float32 python validation/g4fieldslab/analyze.py RUN_DIR --arms device --output rec_d32.json
    python validation/g4fieldslab/analyze.py --vacuum --output vac_float64.json      # check (ii), in the device float
    python validation/g4fieldslab/analyze.py --combine WORK/*.json --output-dir DIR  # -> record_float{64,32}.json

Per case it reads the Geant4 records of halves A and B (OUT.bin: fieldslab.NFIELD doubles per primary; OUT.json) and
builds the arms of criteria.json: Geant4 B vs A (null), transport.step_transport (NumPy, float64) and
transport_jax.StepTransport (device, in the float of HEPSIMK_DEVICE_FLOAT) against Geant4 A+B, with the observables
and tests that criteria.json declares. Every arm also keeps the summary numbers of the device-vs-NumPy check and of
the descriptive range comparison. --combine merges the partial records (cases, arms, checks) into one record per
device float and gives the verdicts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import campaign as C  # noqa: E402

NFIELD = 17
MIN_REF = 400              # = 10 x bins: the least reference entries of a chi2 or a subset fraction
TOL_FACE = 1e-2            # mm: a kernel track that left within this of the back face left through it
TOL_PLANE = 0.1            # mm: an arc that ends within this past a plane ends on it (kernel_last_plane, amendment 6)


# -- Geant4 -----------------------------------------------------------------------------------------------------------

def read_half(run: Path, case: dict, half: str) -> dict:
    rows, meta = [], []
    for f in sorted(run.glob(f"{case['case']}_{half}_*.bin")):
        r = np.fromfile(f, "<f8")
        if r.size % NFIELD:
            raise ValueError(f"{f.name}: not a whole number of records")
        rows.append(r.reshape(-1, NFIELD))
        meta.append(json.loads(f.with_suffix(".json").read_text()))
    if not rows:
        raise FileNotFoundError(f"no Geant4 records for {case['case']} {half}")
    r = np.concatenate(rows)
    if sum(m["config"]["events"] for m in meta) != len(r):
        raise ValueError(f"{case['case']} {half}: {len(r)} records for {sum(m['config']['events'] for m in meta)} events")
    disp = {bool(m["config"].get("muhad_lateral_displacement", False)) for m in meta}
    if len(disp) != 1:
        raise ValueError(f"{case['case']} {half}: shards with and without muon lateral displacement")
    mstep = {float(m["config"].get("max_step_mm", 0.0)) for m in meta}
    if len(mstep) != 1:
        raise ValueError(f"{case['case']} {half}: shards with different step limits in iron")
    et = r[:, 1].astype(int)
    keep = et != 4                                    # the sample rule: decays in flight out
    r, et = r[keep], et[keep]
    mom = r[:, 5:8]
    lm = r[:, 14:17]
    out = {"n": len(r), "n_removed": int((~keep).sum()), "cls": np.select([et == 0, et == 1], [0, 1], 2),
           "q": r[:, 0], "end": r[:, 2:5], "p": np.linalg.norm(mom, axis=1), "thx": np.arctan2(mom[:, 0], mom[:, 2]),
           "thy": np.arctan2(mom[:, 1], mom[:, 2]), "layers": r[:, 10].astype(int) + 1, "last": r[:, 11:14],
           "last_thx": np.arctan2(lm[:, 0], lm[:, 2]), "last_thy": np.arctan2(lm[:, 1], lm[:, 2]),
           "cpu_s": sum(m["cpu_s"] for m in meta), "events": sum(m["config"]["events"] for m in meta),
           "materials": meta[0]["materials"], "geant4": meta[0]["geant4"],
           "energy_cuts_MeV": meta[0].get("energy_cuts_MeV", {}), "muhad_lateral_displacement": disp.pop(),
           "max_step_mm": mstep.pop()}
    return out


def check_reference(camp: dict, ref: dict, case: dict) -> None:
    """The Geant4 shards are the declared reference: lateral displacement and the step limit in iron as campaign.json
    says, and the kernels' delta cuts (campaign.json kernel_delta_cut_MeV) equal to the shards' e- production
    thresholds."""
    want = bool(camp.get("muhad_lateral_displacement", False))
    if ref["muhad_lateral_displacement"] != want:
        raise SystemExit(f"{case['case']}: Geant4 shards have muhad lateral displacement "
                         f"{ref['muhad_lateral_displacement']}, campaign.json declares {want}")
    step = float(camp.get("max_step_mm", 0.0))
    if ref["max_step_mm"] != step:
        raise SystemExit(f"{case['case']}: Geant4 shards have a {ref['max_step_mm']} mm step limit in iron, "
                         f"campaign.json declares {step}")
    for m, cut in camp.get("kernel_delta_cut_MeV", {}).items():
        g4 = ref["energy_cuts_MeV"].get(m, {}).get("e-")
        if g4 is not None and abs(g4 - cut) > 1e-9 * cut:
            raise SystemExit(f"{case['case']}: kernel delta cut of {m} {cut} MeV is not Geant4's {g4} MeV")


def merge(a: dict, b: dict) -> dict:
    out = {k: np.concatenate([a[k], b[k]]) for k, v in a.items() if isinstance(v, np.ndarray)}
    out.update(n=a["n"] + b["n"], n_removed=a["n_removed"] + b["n_removed"])
    return out


# -- the kernels' world -------------------------------------------------------------------------------------------------

class ZLayers:
    """The case's box as z layers covering [front, z_end] (air before z = 0 and in the gaps, iron, vinyltoluene):
    the column of step_transport (NumPy) and a StepTransport navigator (names, column_moments) in one."""

    def __init__(self, camp: dict, case: dict):
        env = camp["materials"]["envelope"]
        solid = C.layers(camp, case)
        edges, mats = [float(camp["front_mm"])], []
        for name, z0, z1 in solid:
            if z0 > edges[-1]:
                edges.append(z0)
                mats.append(env)
            edges.append(z1)
            mats.append(name)
        ze = C.z_end(camp, case)
        if ze > edges[-1]:
            edges.append(ze)
            mats.append(env)
        self.edges = np.asarray(edges)
        self.names = sorted(set(mats))
        self.index = np.array([self.names.index(m) for m in mats])
        self.k = int(np.ceil(float(camp.get("kernel_substep_mm", 10.0)) / np.diff(self.edges).min())) + 2

    def _moments(self, xp, o, d, t):
        za, dz = o[:, 2], d[:, 2]
        zb = za + dz * t
        zlo, zhi = xp.minimum(za, zb), xp.maximum(za, zb)
        e = xp.asarray(self.edges, dtype=o.dtype)
        idx = xp.asarray(self.index)
        nl = len(self.index)
        flat = xp.abs(dz) < 1e-12
        sdz = xp.where(flat, 1.0, dz)
        i0 = xp.searchsorted(e, zlo, side="right") - 1
        M = len(self.names)
        L = m1 = m2 = xp.zeros((o.shape[0], M), o.dtype)
        cols = xp.arange(M)
        for k in range(self.k):
            j = i0 + k
            valid = (j >= 0) & (j < nl)
            jj = xp.clip(j, 0, nl - 1)
            a, b = xp.maximum(zlo, e[jj]), xp.minimum(zhi, e[jj + 1])
            inside_flat = (e[jj] <= za) & (za < e[jj + 1])
            sa = xp.where(flat, 0.0, (a - za) / sdz)
            sb = xp.where(flat, t, (b - za) / sdz)
            s0, s1 = xp.minimum(sa, sb), xp.maximum(sa, sb)
            ln = xp.where(flat, xp.where(inside_flat, t, 0.0), xp.maximum(b - a, 0.0) / xp.abs(sdz))
            use = valid & (ln > 0)
            ln = xp.where(use, ln, 0.0)
            f1 = xp.where(use, (s1 ** 2 - s0 ** 2) / 2, 0.0)
            f2 = xp.where(use, (s1 ** 3 - s0 ** 3) / 3, 0.0)
            oh = (idx[jj][:, None] == cols[None, :]).astype(o.dtype)
            L, m1, m2 = L + ln[:, None] * oh, m1 + f1[:, None] * oh, m2 + f2[:, None] * oh
        return L, m1, m2

    def column(self, o, d, t):
        L, m1, m2 = self._moments(np, np.asarray(o, float), np.asarray(d, float), np.asarray(t, float))
        return {m: (L[:, i], m1[:, i], m2[:, i]) for i, m in enumerate(self.names)}

    def column_moments(self, o, d, length):
        import jax.numpy as jnp
        return self._moments(jnp, o, d, length)


def field_of(camp, case):
    from hepsimkernels import field as F
    return F.UniformRegions(*C.regions(camp, case))


def expected_sign(camp, case):
    """sign(-q B_y) at the gun: the bend direction in x of the charge in the field it starts in."""
    b = field_of(camp, case).evaluate(np.array([[case["x0_mm"], 0.0, camp["gun_z_mm"]]]))[0][0]
    return float(np.sign(-C.charge(case) * b[1]))


def gun(camp, case, n):
    o = np.tile([case["x0_mm"], 0.0, camp["gun_z_mm"]], (n, 1))
    return o, np.tile([0.0, 0.0, 1.0], (n, 1)), np.full(n, float(case["p_MeV"]))


def kernel_mats(zl):
    from hepsimkernels import materials as M
    return {m: M.BY_NAME[m] for m in zl.names}


def observe(camp, case, zl, fld, seg, pc, stopped, end, dend):
    """The Geant4 record's observables from a kernel's output (float64 numbers; criteria.json kernel_last_plane)."""
    from hepsimkernels import ehelix, transport as T
    n = len(pc)
    q = C.charge(case)
    ze = C.z_end(camp, case)
    pc, end, dend = np.asarray(pc, float), np.asarray(end, float), np.asarray(dend, float)
    stopped = np.asarray(stopped, bool)
    back = ~stopped & (end[:, 2] >= ze - TOL_FACE)
    out = {"n": n, "n_removed": 0, "cls": np.select([stopped, back], [0, 1], 2), "q": np.full(n, q), "end": end,
           "p": pc, "thx": np.arctan2(dend[:, 0], dend[:, 2]), "thy": np.arctan2(dend[:, 1], dend[:, 2]),
           "layers": np.zeros(n, int), "last": np.full((n, 3), np.nan), "last_thx": np.full(n, np.nan),
           "last_thy": np.full(n, np.nan)}
    planes = np.asarray(C.scint_planes(camp, case))
    if not len(planes) or not len(seg[0]):
        return out
    tr = np.asarray(seg[0])
    x0, cd, L, pin = (np.asarray(seg[j], float) for j in (1, 2, 3, 4))
    za, zb = x0[:, 2], x0[:, 2] + cd[:, 2] * L
    zmax = end[:, 2].copy()
    np.maximum.at(zmax, tr, np.maximum(za, zb))
    deep = np.searchsorted(planes, zmax, side="right") - 1
    out["layers"] = deep + 1
    zk = np.where(deep[tr] >= 0, planes[np.clip(deep[tr], 0, None)], np.inf)
    cross = (za < zk) & (zb >= zk)
    past = za >= zk
    first = {}
    for sel in (cross, past):                          # the crossing arc, else the first arc past the plane
        idx = np.flatnonzero(sel)
        t_u, i_u = np.unique(tr[idx], return_index=True)
        for t, i in zip(t_u, idx[i_u]):
            first.setdefault(t, i)
    if not first:
        return out
    tk = np.fromiter(first.keys(), int)
    si = np.fromiter(first.values(), int)
    nxt = np.r_[tr[1:] == tr[:-1], False]
    pout = np.where(nxt, np.r_[pin[1:], 0.0], pc[tr])
    stoparc = ~nxt & stopped[tr]
    peff = np.where(stoparc, T._log_mean(pin, T.STOP_P_FRACTION * pin), T._log_mean(pin, np.maximum(pout, 1e-3)))
    s_c = np.where(cross[si], (zk[si] - za[si]) / np.where(cd[si, 2] != 0, cd[si, 2], 1.0), 0.0)
    pos = x0[si] + cd[si] * s_c[:, None]
    B = ehelix.field_at(fld, x0[si] + cd[si] * (L[si] / 2)[:, None])
    bn = np.linalg.norm(B, axis=1)
    nb = B / np.where(bn > 0, bn, 1.0)[:, None]
    ang = -ehelix.K * q * bn / peff[si] * (s_c - L[si] / 2)
    v = cd[si]
    c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
    tan = v * c + np.cross(nb, v) * s + nb * np.sum(nb * v, axis=1)[:, None] * (1 - c)
    # an arc that ends on the plane (boundary-aligned arcs end on every material boundary) is read after its kick:
    # the next arc's start tangent, its start moved along it to the plane; the track's last arc, its end state
    on = cross[si] & (zb[si] - zk[si] <= TOL_PLANE) & ~stoparc[si]
    j = np.flatnonzero(on & nxt[si])
    if len(j):
        k = si[j] + 1
        Bk = ehelix.field_at(fld, x0[k] + cd[k] * (L[k] / 2)[:, None])
        bk = np.linalg.norm(Bk, axis=1)
        nk = Bk / np.where(bk > 0, bk, 1.0)[:, None]
        ak = ehelix.K * q * bk / peff[k] * (L[k] / 2)
        ck, sk, vk = np.cos(ak)[:, None], np.sin(ak)[:, None], cd[k]
        tk2 = vk * ck + np.cross(nk, vk) * sk + nk * np.sum(nk * vk, axis=1)[:, None] * (1 - ck)
        tan[j] = tk2
        pos[j] = x0[k] + tk2 * ((zk[si[j]] - x0[k, 2]) / np.where(tk2[:, 2] != 0, tk2[:, 2], 1.0))[:, None]
    e = np.flatnonzero(on & ~nxt[si])
    if len(e):
        pos[e], tan[e] = end[tk[e]], dend[tk[e]]
    out["last"][tk] = pos
    out["last_thx"][tk] = np.arctan2(tan[:, 0], tan[:, 2])
    out["last_thy"][tk] = np.arctan2(tan[:, 1], tan[:, 2])
    # a track whose last scattering kick (after its last arc) carried it past the plane has no arc that reaches it:
    # its end state is the state at the plane
    miss = np.flatnonzero((out["layers"] >= 1) & np.isnan(out["last_thx"]))
    out["last"][miss] = end[miss]
    out["last_thx"][miss] = np.arctan2(dend[miss, 0], dend[miss, 2])
    out["last_thy"][miss] = np.arctan2(dend[miss, 1], dend[miss, 2])
    return out


def cat_obs(parts):
    out = {k: np.concatenate([p[k] for p in parts]) for k, v in parts[0].items() if isinstance(v, np.ndarray)}
    out.update(n=sum(p["n"] for p in parts), n_removed=0)
    return out


def kernel_cuts(camp):
    """The kernels' delta cuts {material: MeV} (campaign.json kernel_delta_cut_MeV; None = the library default)."""
    cuts = camp.get("kernel_delta_cut_MeV")
    return None if cuts is None else {k: float(v) for k, v in cuts.items()}


def numpy_arm(camp, case, n, seed, chunk=10000):
    from hepsimkernels import transport as T
    zl, fld = ZLayers(camp, case), field_of(camp, case)
    lo, hi = C.box(camp, case)
    rng = np.random.default_rng(seed)
    mats = kernel_mats(zl)
    parts = []
    for s in range(0, n, chunk):
        o, d, p = gun(camp, case, min(chunk, n - s))
        seg, dist, pc, stopped, end, dend = T.step_transport(rng, zl.column, mats, o, d, p, lo, hi, step=500.0,
                                                             field=fld, charge=C.charge(case), substep=10.0,
                                                             return_end=True, delta_cut=kernel_cuts(camp),
                                                             corrections=True)
        parts.append(observe(camp, case, zl, fld, seg, pc, stopped, end, dend))
    return cat_obs(parts)


def device_arm(camp, case, n, seed, batch=4096, per_chunk=4):
    from hepsimkernels import transport_jax as TJ
    zl, fld = ZLayers(camp, case), field_of(camp, case)
    lo, hi = C.box(camp, case)
    st = TJ.StepTransport(None, kernel_mats(zl), lo, hi, step=500.0, batch_size=batch, navigator=zl, field=fld,
                          substep=10.0, seg_cap=2400 if case["layout"] == "stack" else 64,
                          delta_cut=kernel_cuts(camp), corrections=True)
    parts, chunk = [], batch * per_chunk
    for s in range(0, n, chunk):
        o, d, p = gun(camp, case, min(chunk, n - s))
        seg, dist, pc, stopped, end, dend = st.run(o, d, p, seed, first_batch=s // batch, charge=C.charge(case),
                                                   return_end=True)
        parts.append(observe(camp, case, zl, fld, seg, pc, stopped, end, dend))
    return cat_obs(parts)


# -- tests --------------------------------------------------------------------------------------------------------------

def edges_from(x, nbins):
    """Equal-probability edges of the reference, moved off values it takes (as validation/g4slab)."""
    x = x[np.isfinite(x)]
    e = np.unique(np.quantile(x, np.linspace(0, 1, nbins + 1)))
    u = np.unique(x)
    out = []
    for v in e:
        i = int(np.searchsorted(u, v))
        if i < u.size and u[i] == v:
            v = 0.5 * (u[i - 1] + u[i]) if i > 0 else u[0] - 1e-9 * max(abs(u[0]), 1.0)
        out.append(v)
    out[-1] = max(out[-1], x.max()) * (1 + 1e-12) + 1e-300     # values past the last edge are clipped into it
    return np.unique(np.array(out))


def chi2_test(a, b, edges):
    """Two-sample chi2 (samples of any size) on shared bins; None when fewer than 2 bins are filled."""
    ha = np.histogram(np.clip(a, edges[0], edges[-1]), edges)[0].astype(float)
    hb = np.histogram(np.clip(b, edges[0], edges[-1]), edges)[0].astype(float)
    na, nb = ha.sum(), hb.sum()
    m = (ha + hb) > 0
    if na == 0 or nb == 0 or m.sum() < 2:
        return None
    c2 = float((((np.sqrt(nb / na) * ha - np.sqrt(na / nb) * hb) ** 2)[m] / (ha + hb)[m]).sum())
    ndf = int(m.sum()) - 1
    return {"chi2": c2, "ndf": ndf, "p": float(stats.chi2.sf(c2, ndf)), "n": [int(na), int(nb)],
            "mean": [float(np.mean(a)), float(np.mean(b))], "std": [float(np.std(a)), float(np.std(b))]}


def z_test(ka, na, kb, nb):
    pa, pb = ka / na, kb / nb
    pp = (ka + kb) / (na + nb)
    se = np.sqrt(max(pp * (1 - pp), 1e-300) * (1 / na + 1 / nb))
    z = (pb - pa) / se if se > 0 else 0.0
    return {"ref": float(pa), "arm": float(pb), "n": [int(na), int(nb)], "z": float(z),
            "p": float(2 * stats.norm.sf(abs(z)))}


def compare(ref: dict, arm: dict, sign: float, stack: bool, nbins: int) -> dict:
    out = {}
    for k, c in (("frac_stopped", [0]), ("frac_back", [1]), ("frac_front_or_side", [2])):
        out[k] = z_test(np.isin(ref["cls"], c).sum(), ref["n"], np.isin(arm["cls"], c).sum(), arm["n"])
    rb, ab = ref["cls"] == 1, arm["cls"] == 1
    if rb.sum() >= MIN_REF and ab.sum() > 0:
        out["frac_correct_sign"] = z_test((np.sign(ref["thx"][rb]) == sign).sum(), rb.sum(),
                                          (np.sign(arm["thx"][ab]) == sign).sum(), ab.sum())
    dists = {"stop_z": (ref["end"][ref["cls"] == 0, 2], arm["end"][arm["cls"] == 0, 2])}
    for k, j in (("exit_x", 0), ("exit_y", 1)):
        dists[k] = (ref["end"][rb, j], arm["end"][ab, j])
    for k in ("p", "thx", "thy"):
        dists[f"exit_{k}"] = (ref[k][rb], arm[k][ab])
    if stack:
        dists["layers"] = (ref["layers"], arm["layers"])
        rl, al = ref["layers"] >= 1, arm["layers"] >= 1
        dists["last_x"] = (ref["last"][rl, 0], arm["last"][al, 0])
        dists["last_y"] = (ref["last"][rl, 1], arm["last"][al, 1])
        for k in ("thx", "thy"):
            dists[f"last_{k}"] = (ref[f"last_{k}"][rl], arm[f"last_{k}"][al])
    for k, (r, a) in dists.items():
        if r.size >= MIN_REF and a.size == 0:        # the reference has the observable, the kernel none: a failure
            out[k] = {"chi2": None, "ndf": None, "p": 0.0, "n": [int(r.size), 0], "note": "no kernel entries"}
        elif r.size >= MIN_REF:
            t = chi2_test(r, a, edges_from(r, nbins))
            if t is not None:
                out[k] = t
    return out


def summary(obs: dict, sign: float, stack: bool, camp: dict, case: dict) -> dict:
    """The numbers of the device-vs-NumPy check and of the descriptive range comparison."""
    st = obs["cls"] == 0
    if stack:
        sel = obs["layers"] >= 1
        th = obs["last_thx"][sel]
    else:
        th = obs["thx"][obs["cls"] == 1]
    out = {"n": int(obs["n"]), "n_removed": int(obs["n_removed"]), "stopped": int(st.sum()),
           "mean_stop_z": float(obs["end"][st, 2].mean()) if st.any() else None,
           "n_deflection": int(th.size), "mean_signed_thx": float((sign * th).mean()) if th.size else None,
           "mean_abs_thx": float(np.abs(th).mean()) if th.size else None}
    if st.sum() >= MIN_REF:
        fe = iron_before(camp, case, obs["end"][st, 2])
        out["iron_to_stop_mm"] = {"mean": float(fe.mean()), "rms_over_mean": float(fe.std() / fe.mean())}
    return out


def iron_before(camp, case, z):
    fe = np.zeros_like(z)
    for name, z0, z1 in C.layers(camp, case):
        if name == camp["materials"]["plate"]:
            fe += np.clip(z, z0, z1) - z0
    return fe


# -- check (ii): vacuum ---------------------------------------------------------------------------------------------------

def vacuum_check(crit, dtype_name, numpy_too):
    from hepsimkernels import ehelix, field as F, transport as T, transport_jax as TJ
    c = crit["deterministic_checks"]["vacuum"]
    n, z_end = 20000, 2400.0
    rng = np.random.default_rng(11)
    th, ph = 0.3 * np.sqrt(rng.random(n)), rng.uniform(0, 2 * np.pi, n)
    o = np.tile([900.0, 0.0, -1.0], (n, 1))
    d = np.c_[np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]
    p = rng.uniform(1500.0, 3000.0, n)
    q = np.where(np.arange(n) % 2 == 0, -1.0, 1.0)
    lo, hi = np.array([-5000.0, -5000.0, -2.0]), np.array([5000.0, 5000.0, z_end])
    big = 1e5
    fields = {"uniform": F.UniformRegions([[-big] * 3], [[big] * 3], [[0, 1.0, 0]]),
              "tms3": F.UniformRegions([[-1000.0, -big, -big], [-big] * 3], [[1000.0, big, big], [big] * 3],
                                       [[0, 1.0, 0], [0, -1.0, 0]])}
    out = {}
    for name, fld in fields.items():
        ref, reached = np.zeros_like(o), np.zeros(n, bool)
        for ch in (-1.0, 1.0):
            m = q == ch
            xx, _, _, rr = ehelix.propagate(o[m], d[m], p[m], ch, fld, 10.0, z_end, 4 * z_end)
            ref[m], reached[m] = xx, rr
        runs = {}
        if numpy_too:
            runs["numpy_float64"] = ("float64", T.step_transport(np.random.default_rng(12), lambda *a: {}, {}, o, d,
                                                                 p, lo, hi, field=fld, charge=q, ambient=None,
                                                                 return_end=True)[4])
        st = TJ.StepTransport(None, {}, lo, hi, batch_size=4096, field=fld, ambient=None)
        runs[f"device_{dtype_name}"] = (dtype_name, np.asarray(st.run(o, d, p, 13, charge=q, return_end=True)[4],
                                                               float))
        for tag, (dt, end) in runs.items():
            tol = 1e-6 if dt == "float64" else 1e-2
            got = np.abs(end[:, 2] - z_end) <= tol
            both = got & reached
            dist = np.linalg.norm(end[both] - ref[both], axis=1)
            q99 = float(np.quantile(dist, 0.99)) if dist.size else float("inf")
            agree = float(np.mean(got == reached))
            out[f"{name}/{tag}"] = {"q99_mm": q99, "max_mm": float(dist.max()) if dist.size else None,
                                    "reached_agreement": agree, "reached_reference": float(reached.mean()),
                                    "pass": q99 <= c["q99_mm"][dt] and agree >= c["reached_agreement"][dt]}
    return out


# -- verdicts -----------------------------------------------------------------------------------------------------------

def arm_verdicts(cases: dict) -> dict:
    pvals = {}
    for c in cases.values():
        for arm, tests in c["arms"].items():
            pvals.setdefault(arm, []).extend((t["p"], k, c["case"]) for k, t in tests.items())
    out = {}
    for arm, ps in pvals.items():
        p, k, case = min(ps)
        bmin = min(1.0, p * len(ps))
        out[arm] = {"n_tests": len(ps), "bonferroni_min_p": bmin, "worst": f"{case}/{k}", "pass": bmin >= 0.001}
    return out


def device_vs_numpy(cases: dict, dev: str, crit: dict) -> dict:
    c = crit["deterministic_checks"]["device_vs_numpy"]
    rows, ok = {}, True
    for name, cs in cases.items():
        a, b = cs["summary"].get("numpy"), cs["summary"].get(dev)
        if a is None or b is None:
            continue
        fa, fb = a["stopped"] / a["n"], b["stopped"] / b["n"]
        pp = (a["stopped"] + b["stopped"]) / (a["n"] + b["n"])
        sig = np.sqrt(pp * (1 - pp) * (1 / a["n"] + 1 / b["n"]))
        r = {"stopped": [fa, fb], "sigma": float(sig), "pass_stopped": bool(abs(fa - fb) <= c["stopped_fraction_sigma"] * sig)}
        if a["stopped"] >= MIN_REF and b["stopped"] >= MIN_REF:
            rel = b["mean_stop_z"] / a["mean_stop_z"] - 1
            r.update(stop_z_rel=float(rel), pass_stop_z=bool(abs(rel) <= c["mean_stop_depth_rel"]))
        if a["n_deflection"] >= MIN_REF and b["n_deflection"] >= MIN_REF:
            dd = (b["mean_signed_thx"] - a["mean_signed_thx"]) / a["mean_abs_thx"]
            r.update(deflection_rel=float(dd), pass_deflection=bool(abs(dd) <= c["mean_deflection_rel"]))
        r["pass"] = all(v for k, v in r.items() if k.startswith("pass_"))
        ok &= r["pass"]
        rows[name] = r
    return {"cases": rows, "pass": bool(ok and rows)}


PARITY_MAIN = "3a70890"     # criteria.json deterministic_checks.parity: field=None against main at this commit


def check_complete(camp: dict, cases: dict, checks: dict, crit: dict) -> None:
    """Refuse a record set that is not the whole campaign: every case with the null, NumPy and both device arms, each
    kernel arm on min(criteria events, Geant4 A+B) muons, the parity sets of NumPy and both device floats, and the
    vacuum runs of NumPy and both device floats in both fields."""
    if not camp:
        raise SystemExit("no campaign in the records")
    ev = crit["kernels"]["events"]
    missing = []
    for c in camp["cases"]:
        name = c["case"]
        got = cases.get(name, {"arms": {}, "summary": {}})
        for arm in ("null", "numpy", "device_float64", "device_float32"):
            if arm not in got["arms"]:
                missing.append(f"{name}/{arm}")
            elif arm != "null":
                n = got["summary"].get(arm, {}).get("n")
                want = min(ev["numpy" if arm == "numpy" else "device"], got["summary"]["geant4"]["n"])
                if n != want:
                    raise SystemExit(f"{name}/{arm}: {n} kernel muons, the criteria need {want}")
    need = ["parity/numpy_float64", "parity/device_float64", "parity/device_float32"]
    need += [f"vacuum/{f}/{k}" for f in ("uniform", "tms3") for k in ("numpy_float64", "device_float64",
                                                                       "device_float32")]
    missing += [k for k in need if k not in checks]
    if missing:
        raise SystemExit("incomplete records: missing " + ", ".join(missing))


def combine(paths, crit_bytes, out_dir: Path) -> int:
    crit = json.loads(crit_bytes)
    sha = hashlib.sha256(crit_bytes).hexdigest()
    cases, checks, timing, camp, meta = {}, {}, {}, None, {}
    recs = [(p, json.loads(Path(p).read_text())) for p in paths]
    # an amendment may reuse records made under the criteria it amends (reuse_records: their sha256 and which
    # records); here: every record without a stack case's device arm (amendment 7 changes only that arm's buffer).
    # A later amendment that changes the kernels withdraws the reuse (revokes_reuse: the sha256s; amendment 9)
    amd = crit.get("amendments", [])
    reuse = ({a["reuse_records"]["criteria_sha256"] for a in amd if "reuse_records" in a}
             - {h for a in amd for h in a.get("revokes_reuse", [])})
    camp0 = next((r["campaign"] for _, r in recs if r.get("campaign")), {})
    stack = {c["case"] for c in camp0.get("cases", []) if c.get("layout") == "stack"}
    if reuse and not stack:
        raise SystemExit("reused records need the campaign's case layouts")
    reused = set()
    for p, r in recs:
        if r["criteria_sha256"] != sha:
            dev_stack = any(n in stack and any(k.startswith("device_") for k in c.get("arms", {}))
                            for n, c in r.get("cases", {}).items())
            if r["criteria_sha256"] not in reuse or dev_stack:
                raise SystemExit(f"{p}: made with other criteria")
            reused.add(r["criteria_sha256"])
        camp = camp or r.get("campaign")
        timing.update(r.get("timing_s", {}))
        dupc = set(checks) & set(r.get("checks", {}))
        if dupc:
            raise SystemExit(f"{p}: checks {sorted(dupc)} already given by another record")
        checks.update(r.get("checks", {}))
        meta.update(r.get("meta", {}))
        for name, c in r.get("cases", {}).items():
            m = cases.setdefault(name, {k: v for k, v in c.items() if k not in ("arms", "summary")}
                                 | {"arms": {}, "summary": {}})
            dup = set(m["arms"]) & set(c["arms"])
            if dup:
                raise SystemExit(f"{p}: {name} {sorted(dup)} already given by another record")
            m["arms"].update(c["arms"])
            m["summary"].update(c["summary"])
    check_complete(camp, cases, checks, crit)
    for k, v in checks.items():                      # parity is declared against one main commit, corrections off
        if k.startswith("parity/"):
            v["pass"] = bool(v["pass"] and str(v.get("main_rev", "")).startswith(PARITY_MAIN)
                             and v.get("branch_corrections_off") is True)
    rc = 0
    for dt in ("float64", "float32"):
        dev = f"device_{dt}"
        keep = {"null", dev} | ({"numpy"} if dt == "float64" else set())
        cs = {n: {**c, "arms": {k: v for k, v in c["arms"].items() if k in keep},
                  "summary": {k: v for k, v in c["summary"].items() if k in keep | {"geant4"}}}
              for n, c in cases.items()}
        verdict = arm_verdicts(cs)
        dvn = device_vs_numpy(cases, dev, crit)
        par = {k: v for k, v in checks.items() if k.startswith("parity/") and k.endswith(dt)}
        vac = {k: v for k, v in checks.items() if k.startswith("vacuum/") and (k.endswith(dt) or
                                                                               (dt == "float64" and "numpy" in k))}
        det = {"parity": {"runs": par, "pass": bool(par) and all(v["pass"] for v in par.values())},
               "vacuum": {"runs": vac, "pass": bool(vac) and all(v["pass"] for v in vac.values())},
               "device_vs_numpy": dvn}
        null_ok = verdict.get("null", {}).get("pass", False)
        rec = {"criteria_sha256": sha, "reused_records_criteria_sha256": sorted(reused), "device_float": dt,
               "campaign": camp, "meta": meta, "cases": cs,
               "verdict": {"arms": verdict, "deterministic": {k: v["pass"] for k, v in det.items()},
                           "campaign_void": not null_ok},
               "deterministic_checks": det,
               "timing_s": {k: v for k, v in timing.items() if "device" not in k or k.endswith(dt)}}
        arms_ok = all(v["pass"] for k, v in verdict.items() if k != "null")
        rec["verdict"]["pass"] = bool(null_ok and arms_ok and all(v["pass"] for v in det.values()))
        (out_dir / f"record_{dt}.json").write_text(json.dumps(rec, indent=1) + "\n")
        print(dt, json.dumps(rec["verdict"], indent=1))
        rc |= 0 if rec["verdict"]["pass"] else 1
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", type=Path, nargs="?")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--criteria", type=Path, default=HERE / "criteria.json")
    ap.add_argument("--cases")
    ap.add_argument("--arms", default="null,numpy", help="null,numpy and/or device (in HEPSIMK_DEVICE_FLOAT)")
    ap.add_argument("--events", type=int, help="cap the kernel events per arm (pilot)")
    ap.add_argument("--vacuum", action="store_true", help="check (ii) in the device float (and NumPy in float64)")
    ap.add_argument("--combine", type=Path, nargs="+")
    a = ap.parse_args(argv)
    crit_bytes = a.criteria.read_bytes()
    crit = json.loads(crit_bytes)
    sha = hashlib.sha256(crit_bytes).hexdigest()
    if a.combine:
        return combine(a.combine, crit_bytes, a.output_dir or Path("."))
    arms = set(a.arms.split(","))
    dt_name = "float64"
    if "device" in arms or a.vacuum:
        import jax
        from hepsimkernels import precision
        if precision.FLOAT == np.float64:
            jax.config.update("jax_enable_x64", True)
        dt_name = np.dtype(precision.FLOAT).name
    if a.vacuum:
        res = vacuum_check(crit, dt_name, numpy_too=dt_name == "float64")
        rec = {"criteria_sha256": sha, "checks": {f"vacuum/{k}": v for k, v in res.items()}}
        a.output.write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps(res, indent=1))
        return 0
    camp = json.loads((a.run / "campaign.json").read_text())
    nbins = int(crit["bins"])
    wanted = set(a.cases.split(",")) if a.cases else None
    rec = {"criteria_sha256": sha, "campaign": camp, "cases": {}, "timing_s": {},
           "meta": {"host": platform.processor() or platform.machine()}}
    for ci, case in enumerate(camp["cases"]):
        name = case["case"]
        if wanted and name not in wanted:
            continue
        A, B = read_half(a.run, case, "A"), read_half(a.run, case, "B")
        check_reference(camp, A, case)
        check_reference(camp, B, case)
        G = merge(A, B)
        sign, stack = expected_sign(camp, case), case["layout"] == "stack"
        c = {"case": name, "events_g4": [A["events"], B["events"]], "removed_g4": [A["n_removed"], B["n_removed"]],
             "geant4_ms_per_muon": 1e3 * (A["cpu_s"] + B["cpu_s"]) / (A["events"] + B["events"]),
             "pdg_csda_iron_mm": pdg_range(case["p_MeV"]), "arms": {},
             "summary": {"geant4": summary(G, sign, stack, camp, case)}}
        rec["meta"]["geant4"] = A["geant4"]
        rec["meta"]["geant4_materials"] = A["materials"]
        if "null" in arms:
            c["arms"]["null"] = compare(A, B, sign, stack, nbins)
        kernels = []
        if "numpy" in arms:
            kernels.append(("numpy", lambda n: numpy_arm(camp, case, n, 7919 + ci),
                            int(crit["kernels"]["events"]["numpy"])))
        if "device" in arms:
            kernels.append((f"device_{dt_name}",
                            lambda n: device_arm(camp, case, n, 104729 + ci + (0 if dt_name == "float64" else 50)),
                            int(crit["kernels"]["events"]["device"])))
        for arm, fn, nmax in kernels:
            n = min(G["n"], nmax, a.events or nmax)
            t0 = time.perf_counter()
            obs = fn(n)
            dt = time.perf_counter() - t0
            rec["timing_s"][f"{name}/{arm}"] = dt
            c["arms"][arm] = compare(G, obs, sign, stack, nbins)
            c["summary"][arm] = summary(obs, sign, stack, camp, case) | {"muons_per_s": n / dt}
        rec["cases"][name] = c
        worst = {k: min((t["p"] for t in v.values()), default=1.0) for k, v in c["arms"].items()}
        print(f"{name}: G4 {A['n']}+{B['n']} (removed {A['n_removed']}+{B['n_removed']}), "
              f"{c['geant4_ms_per_muon']:.3g} ms/muon; min p " + ", ".join(f"{k} {v:.2g}" for k, v in worst.items()),
              flush=True)
    a.output.write_text(json.dumps(rec, indent=1) + "\n")
    return 0


def pdg_range(p_mev):
    t = json.loads((HERE / "pdg_iron.json").read_text())["materials"]["G4_Fe"]
    return float(np.interp(p_mev, t["p_MeV"], t["csda_g_cm2"])) / t["density_g_cm3"] * 10.0


if __name__ == "__main__":
    raise SystemExit(main())
