"""Electron and positron slabs: the fast slab (eslab) against a reference sample such as a Geant4 slab run. NumPy only.

Two-sample helpers: per-bin and total chi2 of two samples of any sizes, sum (sqrt(m/n) a - sqrt(n/m) b)^2 / (a + b)
over bins with entries (about chi2-distributed with nbins - 1 degrees of freedom when both samples come from the same
distribution: the reports give chi2 and the number of bins with entries), equal-probability bin edges and a summary of
a sample. A comparison with no entries on one side gives nan.

Case comparison (reader-agnostic; an experiment reads its own Geant4 output into a Sample): a case is a dict with
material, thickness_mm, T_MeV, pdg (11 or -11) and seed (optional: case, msc). A Sample holds, per primary, n, T (exit
kinetic energy, 0 if it ended inside), the fate masks trans, refl, stop, annih, theta (polar angle to +z at exit) and r
(lateral displacement on the exit face), and sec: name -> (track, energy, polar angle) for the primary's direct
photons, deltas and annihilation photons. cuts_from_log reads the production thresholds of a material from a Geant4
couple table, run_fast makes the fast Sample of a case, compare_samples and compare_case the report, loss_pair the
loss of transmitted primaries in two cases of the same slab, table a markdown summary of reports.
"""
import re

import numpy as np

ME = 0.51099895
UNIT = {"eV": 1e-6, "keV": 1e-3, "MeV": 1.0, "GeV": 1e3}


def chi2_bins(a, b, edges):
    """Per-bin two-sample chi2 terms (0 for empty bins), bin mask with entries, and the ratio b/a scaled to equal
    sample sizes (nan where a is empty)."""
    ha, hb = np.histogram(a, edges)[0].astype(float), np.histogram(b, edges)[0].astype(float)
    na, nb = ha.sum(), hb.sum()
    m = (ha + hb) > 0
    if na == 0 or nb == 0:
        return np.full(ha.shape, np.nan), m, np.full(ha.shape, np.nan)
    num = (np.sqrt(nb / na) * ha - np.sqrt(na / nb) * hb) ** 2
    terms = np.where(m, num / np.where(m, ha + hb, 1.0), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (hb / nb) / (ha / na)
    return terms, m, ratio


def chi2(a, b, edges):
    """Two-sample chi2 and number of bins with entries for samples a, b of any sizes."""
    terms, m, _ = chi2_bins(a, b, edges)
    return [float(terms.sum()), int(m.sum())]


def quantile_edges(x, nbins, lo=None, hi=None):
    """Bin edges at equal-probability quantiles of x, widened to [lo, hi]."""
    e = np.unique(np.quantile(x, np.linspace(0, 1, nbins + 1)))
    if lo is not None:
        e[0] = min(e[0], lo)
    if hi is not None:
        e[-1] = max(e[-1], hi)
    return e


def summary(x):
    if x.size == 0:
        return dict(n=0)
    q = np.quantile(x, [0.1, 0.5, 0.9, 0.99])
    return dict(n=int(x.size), mean=float(x.mean()), err=float(x.std() / np.sqrt(x.size)),
                rms=float(np.sqrt((x * x).mean())),
                q10=float(q[0]), q50=float(q[1]), q90=float(q[2]), q99=float(q[3]))


def cuts_from_log(text, material):
    """(gamma cut, e- cut) [MeV] of the couple of `material` in a Geant4 /run/verbose 2 couple table."""
    for block in text.split("Index :")[1:]:
        if re.search(rf"Material\s*:\s*{re.escape(material)}\b", block):
            m = re.search(r"Energy thresholds\s*:\s*gamma\s+([\d.eE+-]+)\s*(\w+)\s+e-\s+([\d.eE+-]+)\s*(\w+)", block)
            if m:
                return float(m[1]) * UNIT[m[2]], float(m[3]) * UNIT[m[4]]
    raise ValueError(f"no couple for {material}")


def positron_cut_from_log(text, material):
    """e+ production threshold [MeV] of the couple of `material` in a Geant4 /run/verbose 2 couple table (it sets the
    GS scattering-power correction of positrons, emsc pcut)."""
    for block in text.split("Index :")[1:]:
        if re.search(rf"Material\s*:\s*{re.escape(material)}\b", block):
            m = re.search(r"Energy thresholds\s*:.*?e\+\s+([\d.eE+-]+)\s*(\w+)", block, re.S)
            if m:
                return float(m[1]) * UNIT[m[2]]
    raise ValueError(f"no couple for {material}")


class Sample(dict):
    """Per-primary arrays (fate, T_exit, theta, r) and per-secondary arrays (track, energy, angle to +z) of one arm."""


def theta(d):
    """Polar angle to +z of directions d [n, 3], accurate at small angles."""
    return np.arctan2(np.hypot(d[:, 0], d[:, 1]), d[:, 2])


def run_fast(case, n, tcut, kcut, msc, annihilation, seed=None, **kw):
    """The fast slab (eslab.electron_slab) with the case's material, thickness, energy and particle for n primaries at
    normal incidence; seed None takes the case's. Extra keywords go to electron_slab (e.g. max_step, hard_per_step)."""
    from . import eslab, materials
    if case["pdg"] not in (11, -11):
        raise ValueError(f"case pdg {case['pdg']}: the fast slab takes electrons (11) and positrons (-11)")
    mat = materials.get(case["material"])
    T0, L, pos = case["T_MeV"], case["thickness_mm"], case["pdg"] == -11
    rng = np.random.default_rng(case["seed"] if seed is None else seed)
    r = eslab.electron_slab(rng, mat, np.full(n, T0), np.tile([0.0, 0.0, 1.0], (n, 1)), L, tcut, kcut, pos,
                            msc=msc, annihilation=annihilation, **kw)
    stop = r.stopped & ~r.annihilated
    trans = ~r.stopped & ~r.reflected
    out = Sample(n=n, T=r.T, trans=trans, refl=r.reflected, stop=stop, annih=r.annihilated,
                 theta=theta(r.direction), r=np.hypot(r.position[:, 0], r.position[:, 1]))
    out["sec"] = {name: (s.track, s.energy, theta(s.direction)) for name, s in
                  (("photons", r.photons), ("deltas", r.deltas), ("annihilation", r.annihilation))}
    return out


def compare_samples(case, g, f, tcut, kcut):
    """Report of reference Sample g against fast Sample f: fate fractions, loss of transmitted primaries, reflected
    exit energy and angle, exit angle and displacement (chi2 on 50 equal-probability bins of g; theta split in core
    and tail), and per secondary kind the yield per primary and the energy and angle chi2."""
    T0 = case["T_MeV"]
    out = dict(case=case.get("case"), events=[g["n"], f["n"]], material=case["material"],
               thickness_mm=case["thickness_mm"], T_MeV=T0, positron=case["pdg"] == -11, kcut_MeV=kcut,
               tcut_MeV=tcut)
    for k in ("trans", "refl", "stop", "annih"):
        a, b = g[k].sum(), f[k].sum()
        out[f"frac_{k}"] = [float(a / g["n"]), float(b / f["n"])]
        out[f"frac_{k}_err"] = [float(np.sqrt(max(a, 1)) / g["n"]), float(np.sqrt(max(b, 1)) / f["n"])]
    gl, fl = T0 - g["T"][g["trans"]], T0 - f["T"][f["trans"]]
    out["loss_g4"], out["loss_fast"] = summary(gl), summary(fl)
    le = np.concatenate([[0.0], np.geomspace(1e-3, T0, 41)])
    out["loss_chi2_ndf"] = chi2(gl, fl, le)
    out["loss_chi2_ndf_quantile"] = chi2(gl, fl, quantile_edges(gl, 50, 0.0, T0)) if gl.size else [float("nan"), 0]
    # reflected primaries: exit energy and polar angle to the entry normal
    gr, fr = g["T"][g["refl"]], f["T"][f["refl"]]
    out["refl_T_g4"], out["refl_T_fast"] = summary(gr), summary(fr)
    below = lambda s, t: float((s["refl"] & (s["T"] < t)).mean())
    out["refl_frac_T_below"] = {str(t): [below(g, t), below(f, t)] for t in (0.1, 1.0, 3.0, 10.0, 30.0)}
    out["refl_theta_g4"] = summary(np.pi - g["theta"][g["refl"]])
    out["refl_theta_fast"] = summary(np.pi - f["theta"][f["refl"]])
    for lab, thr in (("gt1", 1.0), ("gt5", 5.0), ("gt20", 20.0)):
        out[f"frac_loss_{lab}"] = [float((s > thr).mean()) if s.size else float("nan") for s in (gl, fl)]
    # transmitted primaries leaving with little energy, per generated primary
    low = lambda s, t: float((s["trans"] & (s["T"] < t)).mean())
    out["frac_trans_T_below"] = {str(t): [low(g, t), low(f, t)] for t in (0.1, 0.3, 1.0, 3.0, 10.0)}
    for k in ("theta", "r"):
        a, b = g[k][g["trans"]], f[k][f["trans"]]
        out[f"{k}_g4"], out[f"{k}_fast"] = summary(a), summary(b)
        if not (a.size and b.size):                             # nothing transmitted on one side (thick or low T)
            out[f"{k}_chi2_ndf"] = [float("nan"), 0]
            if k == "theta":
                out["theta_chi2_core_tail"] = [[float("nan"), 0], [float("nan"), 0]]
                out["theta_ratio_fast_g4"], out["theta_tail_fracs"] = [], {}
            continue
        out[f"{k}_chi2_ndf"] = chi2(a, b, quantile_edges(a, 50, 0.0, max(a.max(), b.max()) * 1.0001))
        if k == "theta":
            # 50 equal-probability G4 bins: core = the first 45 (below the G4 90 % quantile), tail = the rest (fewer
            # bins when quantile_edges merges tied quantiles, e.g. a sample with repeated values)
            terms, m, ratio = chi2_bins(a, b, quantile_edges(a, 50, 0.0, max(a.max(), b.max()) * 1.0001))
            out["theta_chi2_core_tail"] = [[float(terms[:45].sum()), int(m[:45].sum())],
                                           [float(terms[45:].sum()), int(m[45:].sum())]]
            out["theta_ratio_fast_g4"] = [round(float(v), 4) for v in ratio]
            q = np.quantile(a, [0.5, 0.9, 0.99])
            out["theta_tail_fracs"] = {f"gt_g4q{int(100 * p)}": [float((a > v).mean()), float((b > v).mean())]
                                       for p, v in zip((0.5, 0.9, 0.99), q)}
    for name, lo, hi in (("photons", kcut, T0), ("deltas", tcut, T0 if case["pdg"] == -11 else T0 / 2),
                         ("annihilation", 1e-3, T0 + 2 * ME)):
        ga, fa = g["sec"][name], f["sec"][name]
        th = np.concatenate([[0.0], np.geomspace(1e-4, np.pi, 30)])
        out[name] = dict(per_event=[ga[0].size / g["n"], fa[0].size / f["n"]],
                         per_event_err=[np.sqrt(ga[0].size) / g["n"], np.sqrt(fa[0].size) / f["n"]],
                         # no energy range above the cut (cut >= the kinematic limit): no energy comparison
                         energy_chi2_ndf=chi2(ga[1], fa[1], np.geomspace(lo, hi, 31)) if 0 < lo < hi
                         else [float("nan"), 0],
                         theta_chi2_ndf=chi2(ga[2], fa[2], th))
    return out


def compare_case(case, g, tcut, kcut, msc=True, annihilation=True, events=None, seed=None, **kw):
    """Fast arm of a case (as many primaries as the reference Sample g unless `events`) and its report against g."""
    f = run_fast(case, events or g["n"], tcut, kcut, msc, annihilation, seed, **kw)
    out = compare_samples(case, g, f, tcut, kcut)
    out["fast_msc"], out["fast_annihilation"], out["g4_msc"] = msc, annihilation, case.get("msc", True)
    out["fast_options"] = {k: v for k, v in kw.items() if v is not None}
    return out


def loss_pair(side_a, side_b, msc=True, events=None, seed=None):
    """Loss of transmitted primaries in two cases of the same slab (e.g. two energies); side = (case, reference
    Sample, tcut, kcut). Reference a vs b, fast a vs b and reference vs fast per case, two-sample chi2 on the same log
    bins (losses scaled to the case energy are not used: the thin-layer loss barely depends on the energy), with
    per-bin pulls (b - a, scaled to equal sizes). Both fast arms start from the same seed (`seed`, else each case's
    own): common random numbers, which make "fast a vs b" sensitive to the model's energy dependence but leave its
    chi2 smaller than a chi2 of independent samples."""
    sides = []
    for case, g, tcut, kcut in (side_a, side_b):
        f = run_fast(case, events or g["n"], tcut, kcut, msc, True, seed)
        sides.append((case, case["T_MeV"] - g["T"][g["trans"]], case["T_MeV"] - f["T"][f["trans"]]))
    (ca, ga, fa), (cb, gb, fb) = sides
    T0 = min(ca["T_MeV"], cb["T_MeV"])
    le = np.concatenate([[0.0], np.geomspace(1e-3, T0, 41)])

    def pull(a, b):
        terms, m, ratio = chi2_bins(a, b, le)
        sign = np.sign(np.nan_to_num(ratio, nan=1.0) - 1)
        return dict(chi2=[float(terms.sum()), int(m.sum())], pulls=[round(float(v), 2) for v in sign * np.sqrt(terms)])
    return dict(cases=[ca.get("case"), cb.get("case")], edges=[float(v) for v in le],
                g4_a_vs_b=pull(ga, gb), fast_a_vs_b=pull(fa, fb), a_g4_vs_fast=pull(ga, fa), b_g4_vs_fast=pull(gb, fb),
                summaries={k: summary(v) for k, v in (("g4_a", ga), ("g4_b", gb), ("fast_a", fa), ("fast_b", fb))})


def table(reports):
    """Markdown rows: fates, loss of transmitted primaries, exit angle and lateral displacement, secondaries."""
    f = lambda c: f"{c[0] / max(c[1], 1):.1f}"
    rows = ["| case | trans G4/fast | refl G4/fast | stop G4/fast | annih G4/fast | loss mean G4/fast | loss chi2/ndf "
            "| theta rms G4/fast [mrad] | theta chi2/ndf | r mean G4/fast [um] | r chi2/ndf | photons/ev G4/fast | "
            "k chi2/ndf | photon theta chi2/ndf | deltas/ev G4/fast | w chi2/ndf | delta theta chi2/ndf |",
            "|" + "---|" * 17]
    for r in reports:
        fr = lambda k: f"{r[k][0]:.4g} / {r[k][1]:.4g}"
        sm = lambda k, q, s=1.0: f"{s * r[k][q]:.4g}" if q in r[k] else "-"   # summary of an empty sample: n only
        ph, de = r["photons"], r["deltas"]
        rows.append(
            f"| {r['case']} | {fr('frac_trans')} | {fr('frac_refl')} | {fr('frac_stop')} | {fr('frac_annih')} | "
            f"{sm('loss_g4', 'mean')} / {sm('loss_fast', 'mean')} (+-{sm('loss_g4', 'err')}) | "
            f"{f(r['loss_chi2_ndf'])} | {sm('theta_g4', 'rms', 1e3)} / {sm('theta_fast', 'rms', 1e3)} | "
            f"{f(r['theta_chi2_ndf'])} | {sm('r_g4', 'mean', 1e3)} / {sm('r_fast', 'mean', 1e3)} | "
            f"{f(r['r_chi2_ndf'])} | {ph['per_event'][0]:.4f} / {ph['per_event'][1]:.4f} | "
            f"{f(ph['energy_chi2_ndf'])} | "
            f"{f(ph['theta_chi2_ndf'])} | {de['per_event'][0]:.4f} / {de['per_event'][1]:.4f} | "
            f"{f(de['energy_chi2_ndf'])} | {f(de['theta_chi2_ndf'])} |")
    return "\n".join(rows)
