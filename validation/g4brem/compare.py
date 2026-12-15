"""Compare hepsimkernels ebrem_rel / ebrem_rel_jax with Geant4's G4eBremsstrahlungRelModel (run_g4.sbatch output).

  python3 compare.py WORK --criteria criteria.json --out record.json

WORK holds one directory per configuration of criteria.json (summary.json and <material>_<T>.bin from g4brem).
Writes a record of summary statistics only (deviations, p-values, verdicts), never the samples or histograms.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats as sst

from hepsimkernels import ebrem as B
from hepsimkernels import ebrem_rel as R
from hepsimkernels import materials as M
from hepsimkernels.eloss import ME, radiation_length_mm

Z_SYMBOL = {z: s for s, (z, _) in M.ELEMENTS.items()}
I_EV = {"G4_lAr": 188.0, "G4_Fe": 286.0, "G4_W": 727.0}       # not used by bremsstrahlung


def material(name, g):
    fr = {Z_SYMBOL[int(round(z))]: w for z, _, w in g["elements"]}
    return M.Material(name, g["density_g_cm3"], I_EV.get(name, 100.0), fr)


def angle_of(summary):
    gen = summary["angular_generator"].lower()
    return "2bs" if "2bs" in gen else "tsai" if "tsai" in gen else gen


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.where(b != 0, a / np.where(b != 0, b, 1) - 1, np.where(a == 0, 0.0, np.inf))


def chi2_two(a, b, edges):
    """Two-sample chi2 on the bins (Geant4 sample a, kernel b): (statistic, p)."""
    na, nb = np.histogram(a, edges)[0], np.histogram(b, edges)[0]
    Na, Nb = na.sum(), nb.sum()
    m = (na + nb) > 0
    c = np.sum((np.sqrt(Nb / Na) * na[m] - np.sqrt(Na / Nb) * nb[m]) ** 2 / (na[m] + nb[m]))
    return float(c), float(sst.chi2.sf(c, m.sum() - 1))


def sample_tests(ref, arm, bins):
    """chi2 (equal-probability bins of ref) and KS p-values of ln values."""
    lr, la = np.log(ref), np.log(arm)
    edges = np.quantile(lr, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    return dict(chi2_p=chi2_two(lr, la, edges)[1], ks_p=float(sst.ks_2samp(lr, la).pvalue))


def kernel_draws(arm, mat, tab, T, n, lpm, angle, kcut, seed):
    if arm == "numpy":
        rng = np.random.default_rng(seed)
        k, z = R.sample_k(rng, mat, np.full(n, T), kcut, lpm=lpm, return_z=True)
        return k, R.photon_angle(rng, np.full(n, T), k, z, angle)[1], 0
    import jax
    import jax.numpy as jnp
    from hepsimkernels import ebrem_rel_jax as RJ
    dt = jnp.float64 if arm == "device_float64" else jnp.float32
    out = RJ.interact(jax.random.key(seed), tab, jnp.zeros(n, jnp.int32), jnp.full(n, T, dt),
                      jnp.tile(jnp.asarray([0.0, 0.0, 1.0], dt), (n, 1)), angle)
    return (np.asarray(out["k"], float), np.asarray(out["omc_gamma"], float), int(np.sum(np.asarray(out["open"]))))


def grid_arm(arm, mat, tab, T, kg, lpm):
    Ts = np.full(kg.size, T)
    if arm == "numpy":
        return (R.xsec_per_mm(mat, Ts, kg, lpm=lpm), R.dedx_restricted(mat, Ts, kg, lpm=lpm),
                R.dedx_restricted(mat, np.array([T]), 1e30, lpm=lpm)[0])
    import jax.numpy as jnp
    from hepsimkernels import ebrem_rel_jax as RJ
    dt = jnp.float64 if arm == "device_float64" else jnp.float32
    z = jnp.zeros(kg.size, jnp.int32)
    xs = RJ.xsec_per_mm(tab, z, jnp.asarray(Ts, dt), kcut=jnp.asarray(kg, dt))
    dx = RJ.dedx_restricted(tab, z, jnp.asarray(Ts, dt), kcut=jnp.asarray(kg, dt))
    tot = RJ.dedx_restricted(tab, jnp.zeros(1, jnp.int32), jnp.asarray([T], dt), kcut=1e30)
    return np.asarray(xs, float), np.asarray(dx, float), float(np.asarray(tot, float)[0])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--criteria", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    crit_bytes = Path(a.criteria).read_bytes()
    crit = json.loads(crit_bytes)
    gc, sc, pc = crit["grid"], crit["samples"], crit["process"]
    arms = ["numpy", "device_float64", "device_float32"]
    rec = dict(criteria_sha256=hashlib.sha256(crit_bytes).hexdigest(), configs={})
    pmins = {arm: [] for arm in ["null"] + arms}
    grid_ok = {arm: True for arm in arms}
    proc_ok = True
    seed = 100
    for cname in crit["configs"]:
        S = json.loads((Path(a.work) / cname / "summary.json").read_text())
        lpm, angle, kcut, n = bool(S["lpm"]), angle_of(S), S["kcut_MeV"], S["nsample"]
        crec = dict(geant4=S["geant4"], physics_list=S["physics_list"], lpm=lpm, angle=angle, materials={})
        for mname, g in S["materials"].items():
            mat = material(mname, g)
            from hepsimkernels import ebrem_rel_jax as RJ
            tab = RJ.table([mat], kcut, lpm=lpm)
            mrec = dict(radlen_ratio_kernel_g4=radiation_length_mm(mat) / g["radlen_mm"],
                        ne_ratio_kernel_g4=mat.electron_density_per_mm3 / g["electron_density_per_mm3"],
                        gamma_cut_MeV=g["gamma_cut_MeV"], cases=[])
            for case in g["energies"]:
                T = case["T_MeV"]
                kg = np.asarray(case["k_MeV"])
                xs_g4 = np.asarray(case["model_xs_above_k_per_mm"])
                dx_g4 = np.asarray(case["model_dedx_below_k_MeV_per_mm"])
                bin_g4 = xs_g4[:-1] - xs_g4[1:]
                share = bin_g4 / xs_g4[0]
                use = share > gc["binned_min_share"]
                c = dict(T_MeV=T, arms={})
                for arm in arms:
                    xs, dx, tot = grid_arm(arm, mat, tab, T, kg, lpm)
                    lim = gc["max_rel_xs_dedx"] + (gc["float32_extra"] if arm == "device_float32" else 0)
                    limb = gc["max_rel_binned"] + (gc["float32_extra"] if arm == "device_float32" else 0)
                    r_xs = float(np.max(np.abs(rel(xs, xs_g4))))
                    r_dx = float(np.max(np.abs(rel(dx, dx_g4))))
                    r_bin = float(np.max(np.abs(rel(xs[:-1] - xs[1:], bin_g4)[use]))) if use.any() else 0.0
                    r_tot = float(rel(tot, case["model_dedx_total_MeV_per_mm"]))
                    ok = r_xs <= lim and r_dx <= lim and r_bin <= limb and abs(r_tot) <= lim
                    grid_ok[arm] &= ok
                    c["arms"][arm] = dict(grid_max_rel_xs=r_xs, grid_max_rel_dedx=r_dx, grid_max_rel_binned=r_bin,
                                          total_dedx_rel=r_tot, grid_pass=ok)
                # process level (NumPy reference)
                gcut = g["gamma_cut_MeV"]
                p_xs = float(rel(B.xsec_per_mm(mat, T, gcut, lpm=lpm)[0], case["table_xs_gamma_cut_per_mm"]))
                p_dx = float(rel(B.dedx_restricted(mat, T, gcut, lpm=lpm)[0],
                                 case["calc_compute_dedx_gamma_cut_MeV_per_mm"]))
                p_cx = float(rel(R.xsec_per_mm(mat, T, gcut, lpm=lpm)[0], case["calc_compute_xs_gamma_cut_per_mm"]))
                pok = abs(p_xs) <= pc["table_xs_max_rel"] and abs(p_dx) <= pc["calc_dedx_max_rel"]
                proc_ok &= pok
                c["process"] = dict(table_xs_rel=p_xs, calc_dedx_rel=p_dx, calc_xs_vs_model_rel=p_cx, **{"pass": pok})
                # samples
                f = Path(a.work) / cname / f"{mname}_{int(T)}.bin"
                if n > 0 and f.exists():
                    raw = np.fromfile(f, np.float64)
                    k_g4, omc_g4 = raw[:n], raw[n:]
                    test_angle = T <= 1e6
                    h = n // 2
                    nul = sample_tests(k_g4[:h], k_g4[h:], sc["bins"])
                    tests = [nul["chi2_p"], nul["ks_p"]]
                    if test_angle:
                        na = sample_tests(omc_g4[:h], omc_g4[h:], sc["bins"])
                        tests += [na["chi2_p"], na["ks_p"]]
                    pmins["null"] += tests
                    c["null_min_p"] = float(min(tests))
                    for arm in arms:
                        seed += 1
                        k, omc, nopen = kernel_draws(arm, mat, tab, T, crit["kernel_draws"], lpm, angle, kcut, seed)
                        tk = sample_tests(k_g4, k, sc["bins"])
                        tests = [tk["chi2_p"], tk["ks_p"]]
                        if test_angle:
                            ta = sample_tests(omc_g4, omc, sc["bins"])
                            tests += [ta["chi2_p"], ta["ks_p"]]
                        pmins[arm] += tests
                        se = np.hypot(k.std() / np.sqrt(k.size), k_g4.std() / np.sqrt(k_g4.size)) / k_g4.mean()
                        c["arms"][arm].update(sample_min_p=float(min(tests)), k_mean_ratio=float(k.mean() / k_g4.mean()),
                                              k_mean_ratio_err=float(se), open_lanes=nopen)
                mrec["cases"].append(c)
                print(cname, mname, T, json.dumps({arm: {kk: round(v, 6) if isinstance(v, float) else v
                                                         for kk, v in c["arms"][arm].items()} for arm in arms}),
                      flush=True)
            crec["materials"][mname] = mrec
        rec["configs"][cname] = crec
    verdict = {}
    for arm, ps in pmins.items():
        bonf = min(1.0, min(ps) * len(ps)) if ps else None
        verdict[arm] = dict(sample_tests=len(ps), bonferroni_min_p=bonf,
                            samples_pass=bool(bonf is not None and bonf >= sc["pass_min_p"]))
        if arm in grid_ok:
            verdict[arm]["grid_pass"] = bool(grid_ok[arm])
    verdict["process_pass"] = bool(proc_ok)
    rec["verdict"] = verdict
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()
