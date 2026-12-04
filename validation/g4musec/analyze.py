"""Compare hep-simkernels' musecondaries and gammasec with the Geant4 captures of campaign.py (musec.cc).

    python validation/g4musec/analyze.py RUN_DIR --output rec.json [--cases a,b] [--arms null,numpy|device]
    python validation/g4musec/analyze.py --combine rec_*.json --output record.json

Per case it reads every shard (RUN_DIR/<case>_<shard>.csv / .json; even shards are half A, odd half B) and builds
the arms of criteria.json: Geant4 B vs A (null), the NumPy reference (float64) and the JAX twin in the device float
of HEPSIMK_DEVICE_FLOAT (float64 or float32; run once per float). The kernels use the material as Geant4 built it
(the shards' "material" block: density, mean excitation energy, mass fractions).

muon cases: per process (muIoni deltas, muBrems photons, muPairProd leptons), the number of direct children of the
muon with p >= pmin against the kernel's expectation, the integral of its rate above the cut along the muon's own
path in the slab (Geant4's path length binned in the muon's kinetic energy) times the kernel's fraction of children
above pmin; the kinetic-energy and angle spectra (angle to the muon's direction just before the interaction); the
element shares of the brems and pair vertices (stainless steel). gamma cases: first conversions and Compton scatters
in a slab against N (1 - exp(-mu L)) mu_i / mu, the conversion electron's energy share and both lepton angles, the
Compton electron energy and the photon and electron angles. decay cases (forced decay in vacuum, shortened lifetime):
the decay electron's energy and angle at the muon's energy, the fraction above pmin, and the fraction of muons that
decay inside the slab against the exponential the kernel's proper_time_before uses.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats

ME = 0.51099895
HERE = Path(__file__).resolve().parent


# --- reading ----------------------------------------------------------------------------------------------------------

def read_case(run: Path, case: dict) -> dict:
    """Both halves of a case: {"A": half, "B": half, "meta": first shard's json}."""
    halves = {"A": [], "B": []}
    meta = None
    for js in sorted(run.glob(f"{case['case']}_[0-9][0-9][0-9].json")):
        shard = int(js.stem.rsplit("_", 1)[1])
        m = json.loads(js.read_text())
        meta = meta or m
        halves["A" if shard % 2 == 0 else "B"].append((m, read_rows(js.with_suffix(".csv"))))
    if not halves["A"] or not halves["B"]:
        raise FileNotFoundError(f"{case['case']}: needs shards in both halves")
    return {"A": merge_shards(halves["A"]), "B": merge_shards(halves["B"]), "meta": meta}


COLS = {"event": int, "vertex": int, "creator": str, "pdg": int, "T_MeV": float, "p_MeV": float, "cos_parent": float,
        "cos_z": float, "parent_T_MeV": float, "Z": int}


def read_rows(path: Path) -> dict:
    """Columns of one shard's csv as arrays."""
    try:
        import pandas as pd
        df = pd.read_csv(path, dtype=COLS)
        return {k: df[k].to_numpy() for k in COLS}
    except ImportError:
        rows = list(csv.DictReader(path.open()))
        return {k: np.array([f(r[k]) for r in rows], dtype=object if f is str else f) for k, f in COLS.items()}


def merge_shards(parts) -> dict:
    n = sum(m["config"]["events"] for m, _ in parts)
    hist = np.sum([np.asarray(m["path_hist"]["mm"]) for m, _ in parts], axis=0)
    below = sum(m["path_hist"]["below_mm"] for m, _ in parts)
    below_t = sum(m["path_hist"]["below_mm"] * m["path_hist"]["below_mean_T_MeV"] for m, _ in parts)
    if parts[0][0]["config"]["mode"] == "muon":
        for m, _ in parts:
            binned = sum(m["path_hist"]["mm"]) + m["path_hist"]["below_mm"]
            if abs(binned / m["path_total_mm"] - 1) > 1e-6:
                raise ValueError(f"{m['config']}: binned path {binned} mm != total {m['path_total_mm']} mm")
    sizes = [rr["event"].size for _, rr in parts]
    col = lambda k: np.concatenate([rr[k] for _, rr in parts])
    shard = np.repeat(np.arange(len(parts)), sizes)
    out = {"n": n, "hist": hist, "below_mm": below, "below_T": below_t / below if below > 0 else 0.0,
           "path_total": sum(m["path_total_mm"] for m, _ in parts),
           "decays_inside": sum(m.get("decays_inside", 0) for m, _ in parts),
           "cpu_s": sum(m["cpu_s"] for m, _ in parts), "lo": parts[0][0]["path_hist"]["T_lo_MeV"],
           "hi": parts[0][0]["path_hist"]["T_hi_MeV"]}
    big = np.int64(1) << 40
    out.update(ev=col("event").astype(np.int64) + big * shard, vx=col("vertex").astype(np.int64) + big * shard,
               creator=col("creator").astype(str), pdg=col("pdg").astype(int), T=col("T_MeV").astype(float),
               p=col("p_MeV").astype(float), cpar=col("cos_parent").astype(float), cz=col("cos_z").astype(float),
               tpar=col("parent_T_MeV").astype(float), Z=col("Z").astype(int))
    return out


def kernel_material(meta: dict):
    """The hep-simkernels Material with Geant4's density, I and mass fractions (registered under Geant4's name)."""
    from hepsimkernels import materials
    m = meta["material"]
    frac = {e["symbol"]: e["mass_fraction"] for e in m["elements"]}
    try:
        k = materials.get(m["name"])
    except KeyError:
        k = materials.Material(m["name"], m["density_g_cm3"], m["I_eV"], frac)
        materials.register(k)
    if abs(k.rho / m["density_g_cm3"] - 1) > 1e-3 or any(abs(k.fractions.get(s, 0) - w) > 1e-4 for s, w in frac.items()):
        raise ValueError(f"{m['name']}: kernel material differs from Geant4's")
    return k


# --- statistics (as validation/g4slab) ----------------------------------------------------------------------------

def edges_from(x, nbins):
    x = x[np.isfinite(x)]
    e = np.unique(np.quantile(x, np.linspace(0, 1, nbins + 1)))
    e[-1] = e[-1] * (1 + 1e-12) + 1e-300
    return e


def chi2_test(a, b, edges, wb=1.0):
    ha = np.histogram(np.clip(a, edges[0], edges[-1]), edges)[0].astype(float)
    hb = np.histogram(np.clip(b, edges[0], edges[-1]), edges)[0].astype(float)
    na, nb = ha.sum(), hb.sum()
    m = (ha + hb) > 0
    if na == 0 or nb == 0 or m.sum() < 2:
        return {"chi2": None, "ndf": 0, "p": 1.0, "n": [int(na), int(nb)], "max_dev": 0.0}
    c2 = float((((np.sqrt(nb / na) * ha - np.sqrt(na / nb) * hb) ** 2)[m] / (ha + hb)[m]).sum())
    ndf = int(m.sum()) - 1
    fa, fb = ha / na, hb / nb
    dev = np.where(fa > 0, fb / np.where(fa > 0, fa, 1) - 1, 0.0)
    return {"chi2": c2, "ndf": ndf, "p": float(stats.chi2.sf(c2, ndf)), "n": [int(na), int(nb)],
            "max_dev": float(dev[np.argmax(np.abs(dev))])}


def ks_test(a, b):
    if a.size < 2 or b.size < 2:
        return {"D": None, "p": 1.0}
    r = stats.ks_2samp(a, b)
    return {"D": float(r.statistic), "p": float(r.pvalue)}


def ratio_test(k_ref, mu_arm, mu_err=0.0):
    """Reference count k_ref (Poisson) against an expectation mu_arm (with its own MC error): arm / ref, its stat
    error, z and two-sided p."""
    if k_ref == 0 and mu_arm == 0:
        return {"ref": 0, "arm": 0.0, "ratio": None, "err": None, "z": 0.0, "p": 1.0}
    se = np.sqrt(max(mu_arm, 1e-300) + mu_err ** 2)
    z = (k_ref - mu_arm) / se
    ratio = mu_arm / k_ref if k_ref > 0 else np.inf
    err = ratio * np.sqrt(1 / max(k_ref, 1) + (mu_err / mu_arm) ** 2 if mu_arm > 0 else 0.0)
    return {"ref": int(k_ref), "arm": float(mu_arm), "ratio": float(ratio), "err": float(err), "z": float(z),
            "p": float(2 * stats.norm.sf(abs(z)))}


def two_count_test(ka, na, kb, nb):
    """B / A of two Poisson counts per primary (the null)."""
    ra, rb = ka / na, kb / nb
    se = np.sqrt(max(ka, 1) / na ** 2 + max(kb, 1) / nb ** 2)
    z = (rb - ra) / se
    return {"ref": int(ka), "arm": float(kb * na / nb), "ratio": float(rb / ra) if ka else None,
            "err": float(rb / ra * np.sqrt(1 / max(ka, 1) + 1 / max(kb, 1))) if ka else None, "z": float(z),
            "p": float(2 * stats.norm.sf(abs(z)))}


def share_test(za, zb, zs):
    """Two-sample chi2 of the element shares (integer Z)."""
    ha = np.array([(za == z).sum() for z in zs], float)
    hb = np.array([(zb == z).sum() for z in zs], float)
    na, nb = ha.sum(), hb.sum()
    m = (ha + hb) > 0
    if na == 0 or nb == 0 or m.sum() < 2:
        return {"p": 1.0, "shares_ref": [], "shares_arm": []}
    c2 = float((((np.sqrt(nb / na) * ha - np.sqrt(na / nb) * hb) ** 2)[m] / (ha + hb)[m]).sum())
    return {"chi2": c2, "ndf": int(m.sum()) - 1, "p": float(stats.chi2.sf(c2, int(m.sum()) - 1)), "Z": list(zs),
            "shares_ref": (ha / na).tolist(), "shares_arm": (hb / nb).tolist()}


def theta(c):
    return np.arccos(np.clip(c, -1.0, 1.0))


def theta_omc(omc):
    """Polar angle from 1 - cos (exact at small angles)."""
    return 2.0 * np.arcsin(np.sqrt(np.clip(np.asarray(omc, float), 0.0, 2.0) / 2.0))


def has_omc(fn):
    """The kernel can return 1 - cos of its angles (with_omc), which keeps small angles in float32."""
    import inspect
    return "with_omc" in inspect.signature(fn).parameters


def theta_dir(d):
    """Polar angle of unit vectors [n, 3] to +z (atan2: exact at small angles)."""
    return np.arctan2(np.hypot(d[:, 0], d[:, 1]), d[:, 2])


# --- observables --------------------------------------------------------------------------------------------------

def muon_obs(h: dict, pmin: float) -> dict:
    """Per process: children above pmin (energies, angles) and the vertex Z."""
    out = {}
    keep = h["p"] >= pmin
    for proc, pdgs in (("muIoni", (11,)), ("muBrems", (22,)), ("muPairProd", (11, -11))):
        s = keep & (h["creator"] == proc) & np.isin(h["pdg"], pdgs)
        vx, first = np.unique(h["vx"][s], return_index=True)
        # the count tested is of vertices (one Poisson count; a pair's two leptons are correlated)
        out[proc] = {"T": h["T"][s], "theta": theta(h["cpar"][s]), "Z": h["Z"][s][first], "n": int(vx.size),
                     "leptons": int(s.sum())}
        if proc == "muPairProd":
            for tag, q in (("minus", 11), ("plus", -11)):
                m = s & (h["pdg"] == q)
                out[proc][f"T_{tag}"], out[proc][f"theta_{tag}"] = h["T"][m], theta(h["cpar"][m])
    return out


def gamma_obs(h: dict, E: float) -> dict:
    out = {}
    conv_v = np.unique(h["vx"][h["creator"] == "conv"])
    em = (h["creator"] == "conv") & (h["pdg"] == 11)
    ep = (h["creator"] == "conv") & (h["pdg"] == -11)
    out["conv"] = {"n": int(conv_v.size), "x_minus": (h["T"][em] + ME) / E, "theta_minus": theta(h["cpar"][em]),
                   "theta_plus": theta(h["cpar"][ep])}
    ce = (h["creator"] == "compt") & (h["pdg"] == 11)
    cg = h["creator"] == "compt_gamma"
    out["compt"] = {"n": int(np.unique(h["vx"][h["creator"] == "compt"]).size), "T_e": h["T"][ce],
                    "theta_e": theta(h["cpar"][ce]), "E_gamma": h["T"][cg], "theta_gamma": theta(h["cpar"][cg])}
    return out


def decay_obs(h: dict, pmin: float) -> dict:
    s = h["creator"] == "Decay"
    return {"T": h["T"][s], "theta": theta(h["cz"][s]), "n": int(s.sum()), "above": int((s & (h["p"] >= pmin)).sum()),
            "tpar": h["tpar"][s]}


# --- kernel arms --------------------------------------------------------------------------------------------------

CUT = float(np.sqrt(80.0 ** 2 + ME ** 2) - ME)     # the kernels' energy cut: a delta with p = 80 MeV/c


def path_nodes(h: dict):
    """(T [MeV], path [mm]) of the muon's path histogram: bin centres (non-empty) and the path below it."""
    w = (h["hi"] - h["lo"]) / h["hist"].size
    t = h["lo"] + (np.arange(h["hist"].size) + 0.5) * w
    m = h["hist"] > 0
    T, L = t[m], h["hist"][m]
    if h["below_mm"] > 0:
        T, L = np.append(T, h["below_T"]), np.append(L, h["below_mm"])
    return T, L, w


def draw_T(rng, T, weights, w, n):
    """n kinetic energies drawn along the path with the weights (rate x length per node), uniform within a bin."""
    p = weights / weights.sum()
    i = rng.choice(T.size, size=n, p=p)
    return np.clip(T[i] + (rng.random(n) - 0.5) * w, 1.0, None)


def muon_kernel(h, mat, pmin, bias, n_draw, seed, device_dtype=None):
    """Kernel expectation (count of children above pmin along Geant4's path) and samples per process."""
    from hepsimkernels import musecondaries as S
    rng = np.random.default_rng(seed)
    T, L, w = path_nodes(h)
    if device_dtype is None:
        r = {"muIoni": S.delta_rate_per_mm(mat, T, CUT), "muBrems": S.brems_rate_per_mm(mat, T, CUT),
             "muPairProd": S.pair_rate_per_mm(mat, T, CUT)}
    else:
        import jax
        import jax.numpy as jnp
        from hepsimkernels import musecondaries_jax as SJ
        tab = SJ.table([mat], CUT)
        rr = np.asarray(SJ.rates(tab, jnp.asarray(T, device_dtype), jnp.zeros(T.size, jnp.int32)), float)
        r = {"muIoni": rr[:, 0], "muBrems": rr[:, 1], "muPairProd": rr[:, 2]}
        key = jax.random.key(seed)
    out = {}
    for k, proc in enumerate(("muIoni", "muBrems", "muPairProd")):
        mu = float(np.sum(r[proc] * L)) * bias.get(proc, 1.0)
        if mu <= 0:
            out[proc] = {"mu": 0.0, "mu_err": 0.0, "T": np.zeros(0), "theta": np.zeros(0), "Z": np.zeros(0)}
            continue
        t = draw_T(rng, T, r[proc] * L, w, n_draw)
        if device_dtype is None:
            omc = has_omc(S.sample_delta)
            if proc == "muIoni":
                r_ = S.sample_delta(rng, t, CUT, with_omc=True) if omc else S.sample_delta(rng, t, CUT)
                e = r_[0]
                Ts, th, Zv, pv = e, theta_omc(r_[2]) if omc else theta(r_[1]), np.zeros(0), np.sqrt(e * (e + 2 * ME))
            elif proc == "muBrems":
                r_ = S.sample_brems(rng, mat, t, CUT, with_omc=True) if omc else S.sample_brems(rng, mat, t, CUT)
                e, z = r_[0], r_[2]
                Ts, th, Zv, pv = e, theta_omc(r_[3]) if omc else theta(r_[1]), z, e
            else:
                d = S.sample_pair(rng, mat, t, CUT)
        else:
            kk = jax.random.fold_in(key, k)
            tj = jnp.asarray(t, device_dtype)
            mj = jnp.zeros(t.size, jnp.int32)
            omc = has_omc(SJ.sample_delta)
            kw = {"with_omc": True} if omc else {}
            if proc == "muIoni":
                r_ = [np.asarray(a, float) for a in SJ.sample_delta(kk, tj, CUT, **kw)]
                e = r_[0]
                Ts, th, Zv, pv = e, theta_omc(r_[2]) if omc else theta(r_[1]), np.zeros(0), np.sqrt(e * (e + 2 * ME))
            elif proc == "muBrems":
                r_ = [np.asarray(a, float) for a in SJ.sample_brems(kk, tab, tj, mj, **kw)]
                e, z = r_[0], r_[2]
                Ts, th, Zv, pv = e, theta_omc(r_[3]) if omc else theta(r_[1]), z, e
            else:
                d = {a: np.asarray(b, float) for a, b in SJ.sample_pair(kk, tab, tj, mj).items()}
        if proc == "muPairProd":
            tm, tp = d["ke_minus"], d["ke_plus"]
            pm, pp = np.sqrt(tm * (tm + 2 * ME)), np.sqrt(tp * (tp + 2 * ME))
            km, kp = pm >= pmin, pp >= pmin
            ang = {q: theta_omc(d[f"omc_{q}"]) if f"omc_{q}" in d else theta(d[f"cos_{q}"]) for q in ("minus", "plus")}
            Ts = np.concatenate([tm[km], tp[kp]])
            th = np.concatenate([ang["minus"][km], ang["plus"][kp]])
            Zv = d["Z"][km | kp]
            frac = (km | kp).sum() / n_draw              # vertices with a lepton above pmin
            extra = {"T_minus": tm[km], "theta_minus": ang["minus"][km], "T_plus": tp[kp], "theta_plus": ang["plus"][kp]}
        else:
            extra = {}
            keep = pv >= pmin
            frac = keep.sum() / n_draw
            Ts, th = Ts[keep], th[keep]
            Zv = Zv[keep] if Zv.size else Zv
        # MC error of the expectation from the finite draw (binomial on the fraction; pairs: Poisson-like)
        mu_sel = mu * frac
        mu_err = mu * np.sqrt(frac * (1 - frac) / n_draw)
        out[proc] = {"mu": mu_sel, "mu_err": float(mu_err), "mu_cut": mu, "frac_pmin": float(frac), "T": Ts, "theta": th, "Z": np.round(Zv).astype(int),
                     "theta_zero_frac": float((th == 0).mean()) if th.size else 0.0, **extra}
    return out


def gamma_kernel(E, L, n, mat, n_draw, seed, device_dtype=None):
    from hepsimkernels import gammasec as G
    if device_dtype is None:
        rng = np.random.default_rng(seed)
        mc, mk = float(G.conv_rate_per_mm(mat, np.array([E]))[0]), float(G.compton_rate_per_mm(mat, np.array([E]))[0])
        c = G.sample_conv(rng, mat, np.full(n_draw, E))
        k = G.sample_compton(rng, np.full(n_draw, E))
        conv = {a: np.asarray(b, float) for a, b in c.items()}
        comp = {a: np.asarray(b, float) for a, b in k.items()}
    else:
        import jax
        import jax.numpy as jnp
        from hepsimkernels import gammasec_jax as GJ
        tab = GJ.table([mat])
        e = jnp.full(n_draw, E, device_dtype)
        mj = jnp.zeros(n_draw, jnp.int32)
        rr = np.asarray(GJ.rates(tab, e[:1], mj[:1]), float)[0]
        mc, mk = float(rr[0]), float(rr[1])
        key = jax.random.key(seed)
        conv = {a: np.asarray(b, float) for a, b in GJ.sample_conv(jax.random.fold_in(key, 1), tab, e, mj).items()}
        comp = {a: np.asarray(b, float) for a, b in GJ.sample_compton(jax.random.fold_in(key, 2), e).items()}
    mu = mc + mk
    p_int = -np.expm1(-mu * L)
    tm, tp, tg = theta_dir(conv["dir_minus"]), theta_dir(conv["dir_plus"]), theta_dir(comp["dir_gamma"])
    return {"conv": {"mu": n * p_int * mc / mu, "x_minus": (conv["ke_minus"] + ME) / E, "theta_minus": tm,
                     "theta_plus": tp, "theta_zero_frac": float(np.concatenate([tm, tp]).__eq__(0).mean())},
            "compt": {"mu": n * p_int * mk / mu, "T_e": comp["ke_e"], "theta_e": theta_dir(comp["dir_e"]),
                      "E_gamma": comp["e_gamma"], "theta_gamma": tg, "theta_zero_frac": float((tg == 0).mean())},
            "rates_per_mm": {"conv": mc, "compt": mk}}


def decay_kernel(T0, pmin, n_draw, seed, device_dtype=None):
    from hepsimkernels.eloss import MMU
    p = np.sqrt(T0 * (T0 + 2 * MMU))
    pm = np.zeros((n_draw, 3))
    pm[:, 2] = p
    if device_dtype is None:
        from hepsimkernels import musecondaries as S
        ke, pl = S.sample_decay(np.random.default_rng(seed), pm)
    else:
        import jax
        import jax.numpy as jnp
        from hepsimkernels import musecondaries_jax as SJ
        ke, pl = (np.asarray(a, float) for a in SJ.sample_decay(jax.random.key(seed), jnp.asarray(pm, device_dtype)))
    pn = np.linalg.norm(pl, axis=1)
    return {"T": ke, "theta": theta_dir(pl / np.where(pn > 0, pn, 1.0)[:, None]), "frac_above": float((pn >= pmin).mean())}


# --- comparisons --------------------------------------------------------------------------------------------------

def compare_spectra(ref, arm, keys, nbins, out, prefix=""):
    for k in keys:
        a, b = ref[k], arm[k]
        if a.size >= 5 * nbins:
            out[f"{prefix}{k}_chi2"] = chi2_test(a, b, edges_from(a, nbins))
            out[f"{prefix}{k}_ks"] = ks_test(a, b)


def compare_muon(case, ref, arm, nbins, null=False):
    out = {}
    for proc in ("muIoni", "muBrems", "muPairProd"):
        r, a = ref["obs"][proc], arm["obs"][proc]
        if null:
            out[f"{proc}_rate"] = two_count_test(r["n"], ref["n"], a["n"], arm["n"])
        else:
            out[f"{proc}_rate"] = ratio_test(r["n"], a["mu"], a["mu_err"]) | {
                "mu_cut": a.get("mu_cut"), "frac_pmin": a.get("frac_pmin")}
        keys = ("T_minus", "theta_minus", "T_plus", "theta_plus") if proc == "muPairProd" else ("T", "theta")
        compare_spectra(r, a, keys, nbins, out, f"{proc}_")
        if not null:
            out[f"{proc}_rate"]["theta_zero_frac"] = a.get("theta_zero_frac")
        if case["material"] not in ("G4_Al", "G4_Cu") and proc != "muIoni" and r["Z"].size >= 50:
            zs = sorted(set(r["Z"].tolist()) | set(a["Z"].tolist()))
            out[f"{proc}_element_share"] = share_test(r["Z"], a["Z"], zs)
    return out


def compare_gamma(case, ref, arm, nbins, null=False):
    out = {}
    for proc, keys in (("conv", ("x_minus", "theta_minus", "theta_plus")),
                       ("compt", ("T_e", "theta_e", "E_gamma", "theta_gamma"))):
        r, a = ref["obs"][proc], arm["obs"][proc]
        if null:
            out[f"{proc}_rate"] = two_count_test(r["n"], ref["n"], a["n"], arm["n"])
        else:
            out[f"{proc}_rate"] = ratio_test(r["n"], a["mu"]) | {"theta_zero_frac": a.get("theta_zero_frac")}
        compare_spectra(r, a, keys, nbins, out, f"{proc}_")
    return out


def compare_decay(case, ref, arm, nbins, null=False):
    out = {}
    r, a = ref["obs"], arm["obs"]
    compare_spectra(r, a, ("T", "theta"), nbins, out, "decay_")
    if null:
        out["decay_above_pmin"] = two_count_test(r["above"], r["n"], a["above"], a["n"])
        out["decay_inside"] = two_count_test(ref["decays_inside"], ref["n"], arm["decays_inside"], arm["n"])
    else:
        out["decay_above_pmin"] = ratio_test(r["above"], a["frac_above"] * r["n"])
        out["decay_inside"] = ratio_test(ref["decays_inside"], arm["p_inside"] * ref["n"])
    return out


def build_ref(h, case, meta):
    E = case["T_MeV"]
    pmin = meta["config"]["pmin_MeV"]
    obs = {"muon": lambda: muon_obs(h, pmin), "gamma": lambda: gamma_obs(h, E),
           "decay": lambda: decay_obs(h, case.get("pmin_cmp", 80.0))}[case["mode"]]()
    return {"n": h["n"], "obs": obs, "decays_inside": h["decays_inside"]}


def build_arm(G, case, meta, n_draw, seed, device_dtype=None):
    E = case["T_MeV"]
    if case["mode"] == "muon":
        bias = {}
        for item in filter(None, meta["config"]["bias"].split(",")):
            p, f = item.split(":")
            bias[p] = float(f)
        mat = kernel_material(meta)
        return {"obs": muon_kernel(G, mat, meta["config"]["pmin_MeV"], bias, n_draw, seed, device_dtype)}
    if case["mode"] == "gamma":
        mat = kernel_material(meta)
        return {"obs": gamma_kernel(E, case["thickness_mm"], G["n"], mat, n_draw, seed, device_dtype)}
    from hepsimkernels.eloss import MMU
    from hepsimkernels import musecondaries as S
    gb = np.sqrt(E * (E + 2 * MMU)) / MMU
    window = case["thickness_mm"] / (gb * 299.792458)                 # proper time to cross the slab [ns]
    p_inside = float(-np.expm1(-window / case["lifetime_ns"]))
    _, prob = S.proper_time_before(np.random.default_rng(seed), 1, window, case["lifetime_ns"])
    assert abs(prob - p_inside) < 1e-12
    return {"obs": decay_kernel(E, case.get("pmin_cmp", 80.0), n_draw, seed, device_dtype), "p_inside": float(prob)}


COMPARE = {"muon": compare_muon, "gamma": compare_gamma, "decay": compare_decay}


def verdicts(rec: dict, crit: dict) -> dict:
    pvals = {}
    for name, c in rec["cases"].items():
        for arm_name, tests in c["arms"].items():
            pvals.setdefault(arm_name, []).extend(t["p"] for t in tests.values() if "p" in t)
    out = {}
    for arm_name, ps in pvals.items():
        bmin = min(1.0, min(ps) * len(ps))
        out[arm_name] = {"n_tests": len(ps), "bonferroni_min_p": bmin, "pass": bmin >= crit["pass_min_p"]}
    return out


def summary(rec: dict) -> list:
    """One row per case and arm: rate ratios (arm / Geant4) with stat errors, the smallest spectrum p, the largest
    bin deviation of the normalised spectra."""
    rows = []
    for name, c in rec["cases"].items():
        for arm_name, tests in c["arms"].items():
            rates = {k[:-5]: (t["ratio"], t["err"]) for k, t in tests.items() if k.endswith("_rate")
                     or k in ("decay_above_pmin", "decay_inside")}
            sp = [t["p"] for k, t in tests.items() if k.endswith("_chi2") or k.endswith("_ks")]
            dev = [t["max_dev"] for k, t in tests.items() if k.endswith("_chi2")]
            el = [t["p"] for k, t in tests.items() if k.endswith("_element_share")]
            rows.append({"case": name, "arm": arm_name, "rates": rates,
                         "min_spectrum_p": min(sp) if sp else None,
                         "max_bin_dev": max(dev, key=abs) if dev else None,
                         "element_share_p": min(el) if el else None})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", type=Path, nargs="?")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--criteria", type=Path, default=HERE / "criteria.json")
    ap.add_argument("--cases")
    ap.add_argument("--arms", default="null,numpy")
    ap.add_argument("--combine", type=Path, nargs="+")
    ap.add_argument("--arm-suffix", default="", help="appended to the arm names (e.g. _fix for another kernel tree)")
    a = ap.parse_args(argv)
    crit_bytes = a.criteria.read_bytes()
    crit = json.loads(crit_bytes)
    sha = hashlib.sha256(crit_bytes).hexdigest()
    if a.combine:
        recs = [json.loads(p.read_text()) for p in a.combine]
        merged = {"criteria_sha256": sha, "campaign": recs[0]["campaign"], "cases": {}, "timing_s": {}}
        for r in recs:
            if r["criteria_sha256"] != sha:
                raise SystemExit("partial records were made with other criteria")
            merged["timing_s"].update(r["timing_s"])
            for name, c in r["cases"].items():
                m = merged["cases"].setdefault(name, {k: v for k, v in c.items() if k != "arms"} | {"arms": {}})
                m["arms"].update(c["arms"])
        merged["verdict"] = verdicts(merged, crit)
        merged["summary"] = summary(merged)
        a.output.write_text(json.dumps(merged, indent=1))
        print(json.dumps(merged["verdict"], indent=1))
        return 0
    arms = set(a.arms.split(","))
    dt = None
    if "device" in arms:
        from hepsimkernels import precision
        dt = precision.FLOAT
    camp = json.loads((a.run / "campaign.json").read_text())
    nbins, n_draw = int(crit["bins"]), int(crit["kernel_draws"])
    wanted = set(a.cases.split(",")) if a.cases else None
    rec = {"criteria_sha256": sha, "campaign": camp, "cases": {}, "timing_s": {}}
    for ci, case in enumerate(camp["cases"]):
        name = case["case"]
        if wanted and name not in wanted:
            continue
        d = read_case(a.run, case)
        meta = d["meta"]
        A, B = d["A"], d["B"]
        G = merge_shards_halves(A, B)
        refs = {h: build_ref(x, case, meta) for h, x in (("A", A), ("B", B), ("G", G))}
        cmp_ = COMPARE[case["mode"]]
        c = {"events_g4": [A["n"], B["n"]], "g4_cpu_s": A["cpu_s"] + B["cpu_s"], "geant4": meta["geant4"],
             "energy_cuts_MeV": meta["energy_cuts_MeV"], "arms": {}}
        if "null" in arms:
            c["arms"]["null"] = cmp_(case, refs["A"], refs["B"], nbins, null=True)
        for arm_name, dtype in (("numpy", None), (f"device_{np.dtype(dt).name}" if dt else None, dt)):
            if arm_name is None or (arm_name == "numpy" and "numpy" not in arms) or \
                    (arm_name != "numpy" and "device" not in arms):
                continue
            t0 = time.time()
            arm = build_arm(G, case, meta, n_draw, 7919 + 101 * ci + (0 if dtype is None else 13), dtype)
            c["arms"][arm_name + a.arm_suffix] = cmp_(case, refs["G"], arm, nbins)
            rec["timing_s"][f"{name}/{arm_name}{a.arm_suffix}"] = time.time() - t0
        rec["cases"][name] = c
        worst = {k: min(t["p"] for t in v.values()) for k, v in c["arms"].items()}
        print(f"{name}: G4 {A['n']}+{B['n']}, min p per arm " + ", ".join(f"{k} {v:.2g}" for k, v in worst.items()),
              flush=True)
    rec["verdict"] = verdicts(rec, crit)
    rec["summary"] = summary(rec)
    a.output.write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps(rec["verdict"], indent=1))
    return 0


def merge_shards_halves(A: dict, B: dict) -> dict:
    out = {k: A[k] for k in ("lo", "hi")}
    out["n"] = A["n"] + B["n"]
    out["hist"] = A["hist"] + B["hist"]
    out["below_mm"] = A["below_mm"] + B["below_mm"]
    out["below_T"] = ((A["below_mm"] * A["below_T"] + B["below_mm"] * B["below_T"]) / out["below_mm"]
                      if out["below_mm"] > 0 else 0.0)
    for k in ("path_total", "decays_inside", "cpu_s"):
        out[k] = A[k] + B[k]
    off = np.int64(1) << 50
    for k in ("creator", "pdg", "T", "p", "cpar", "cz", "tpar", "Z"):
        out[k] = np.concatenate([A[k], B[k]])
    out["vx"] = np.concatenate([A["vx"], B["vx"] + off])
    out["ev"] = np.concatenate([A["ev"], B["ev"] + off])
    return out


if __name__ == "__main__":
    raise SystemExit(main())
