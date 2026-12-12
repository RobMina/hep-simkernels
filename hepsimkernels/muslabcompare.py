"""Muons through one slab against Geant4: the fast arms and the observables of a muon slab comparison. NumPy only.

The muon counterpart of slabcompare (electrons): mu- at normal incidence through one slab, split into `nbands` equal
height bands as the bands of a real world column. Muons travel along -y (transport's convention: entry face at y = 0,
exit face at y = -thick); an experiment rotates its Geant4 end states into that frame and reads them itself.

World arm (fast): transport.world_loss for the sliced energy loss and the band inputs, then transport.msc_to_plane for
the correlated scattering, with or without the per-band |p| and the single-scattering tail (VARIANTS: the arms
compared by default). Observables (summarise): survival, exit |p| quantiles, exit space angle (q50, q90, q99),
lateral displacement on the exit face (q50, q90) and its correlation with the angle in one transverse plane.

Interior arm (interior_row): any one-segment kink model, slab_group(rng, mat, length_mm, p, tail=..., tail_k=...) ->
(ok, p_exit, projected angles [n, 2], ...; only the first three are used), against the Geant4 projected exit angles: width (half the 16-84 % range of
both projections pooled), q90 and q99 of |angle|, and their ratios.
"""
import numpy as np

from . import eloss, materials
from . import transport as tr

# a Geant4 slab study with NIST materials only: G4_CONCRETE (G4NistMaterialBuilder mass fractions)
G4_CONCRETE = materials.Material("G4_CONCRETE", 2.3, 135.2, {"H": 0.01, "C": 0.001, "O": 0.529107, "Na": 0.016, "Mg": 0.002,
                                                       "Al": 0.033872, "Si": 0.337021, "K": 0.013, "Ca": 0.044, "Fe": 0.014})
# (name, per-band |p|, single-scattering tail, tail threshold in theta0 (None = where tail and Gaussian cross), core width factor):
# the arms of one concrete-slab study, kept as a default set of comparisons; the k / c values are that study's scan
# points, not tuned constants of the library
VARIANTS = (("fast", True, True, None, 1.0), ("fast_noslice", False, True, None, 1.0), ("fast_notail", True, False, None, 1.0),
            ("k2", True, True, 2.0, 1.0), ("k2_c96", True, True, 2.0, 0.96), ("k2_c94", True, True, 2.0, 0.94),
            ("k1.7_c94", True, True, 1.7, 0.94), ("k1.7_c92", True, True, 1.7, 0.92))


WIDTH_REL_ERR = 0.9638   # sqrt(0.929): relative error of half the 16-84 % range of N Gaussian samples, x sqrt(N)


def slab_world(thick_mm, material="G4_CONCRETE", half_xz=2.0e5):
    """One box of `material` spanning y in [-thick, 0], as world.load pieces (material, planes [nx, ny, nz, d], lo, hi)."""
    P = np.array([[1, 0, 0, half_xz], [-1, 0, 0, half_xz], [0, 0, 1, half_xz], [0, 0, -1, half_xz],
                  [0, 1, 0, 0.0], [0, -1, 0, thick_mm]], float)
    return [(material, P, np.array([-half_xz, -thick_mm, -half_xz]), np.array([half_xz, 0.0, half_xz]))]


def fast(rng, p_mev, thick_mm, n, nbands=4, sliced=True, tail=True, tail_k=None, core_scale=1.0, material=G4_CONCRETE):
    """Exit state of n muons: alive, |p|, direction [n,3], position on the exit face y = -thick [n,3]. `material`
    is registered by name (materials.register: ValueError if another material of that name is registered)."""
    materials.register(material)
    o = np.tile([0.0, 1e-3, 0.0], (n, 1))
    d = np.tile([0.0, -1.0, 0.0], (n, 1))
    p = np.full(n, float(p_mev))
    edges = np.linspace(0.0, -thick_mm, nbands + 1)
    edges[0] = 1e-3
    res = tr.world_loss(rng, o, d, p, slab_world(thick_mm, material.name), edges, return_band_p=True, return_tail=tail)
    pw, xx0, ok, bxx0, bh, bp = res[:6]
    chic2, thn = (res[6], res[7]) if tail else (None, None)
    # as a world column ending on a plane: only muons that survive the column are scattered
    s = np.flatnonzero(ok)
    p_msc = np.maximum(np.sqrt(p[s] * np.maximum(pw[s], 1.0)), 1.0)
    on, dn = o.copy(), d.copy()
    on[s], dn[s], _ = tr.msc_to_plane(rng, o[s], d[s], p_msc, -thick_mm, eloss.radiation_length_mm(materials.AIR), xx0[s],
                                      bxx0[s], bh[s], band_p=bp[s] if sliced else None,
                                      band_chic2=chic2[s] if tail else None, band_thn=thn[s] if tail else None,
                                      tail_k=tail_k, core_scale=core_scale)
    return ok, pw, dn, on


def project(pos, d, thick_mm):
    """Point where each track crosses the exit face y = -thick (Geant4 end points can lie beyond it, in vacuum)."""
    s = (-thick_mm - pos[:, 1]) / np.where(d[:, 1] == 0, -1e-30, d[:, 1])
    return pos + s[:, None] * d


def summarise(alive, p, d, pos):
    """Observables of one arm; the keys starting with _ hold the per-muon |p|, angle [mrad] and displacement [mm]."""
    a = alive & (p > 0)
    ang = np.arccos(np.clip(-d[a, 1], -1, 1)) * 1000.0                         # mrad from the -y axis
    lat = np.hypot(pos[a, 0], pos[a, 2])
    tx = np.arctan2(d[a, 0], -d[a, 1])
    rho = float(np.corrcoef(pos[a, 0], tx)[0, 1]) if a.sum() > 10 else float("nan")
    return {"survival": float(a.mean()), "n_alive": int(a.sum()),
            "p_q10_q50_q90": [float(x) for x in np.quantile(p[a], [0.1, 0.5, 0.9])] if a.any() else [],
            "angle_mrad_q50_q90_q99": [float(x) for x in np.quantile(ang, [0.5, 0.9, 0.99])] if a.any() else [],
            "lateral_mm_q50_q90": [float(x) for x in np.quantile(lat, [0.5, 0.9])] if a.any() else [],
            "rho_x_thetax": rho, "_p": p[a], "_ang": ang, "_lat": lat}


def projected_width(th):
    """Width (half the 16-84 % range of both projections pooled) and q90, q99 of |projected angle| [mrad]."""
    a = np.asarray(th, float).ravel() * 1000.0
    q16, q84 = np.quantile(a, [0.16, 0.84])
    q90, q99 = np.quantile(np.abs(a), [0.9, 0.99])
    return [float(0.5 * (q84 - q16)), float(q90), float(q99)]


def interior_row(slab_group, name, mat, g_cm2, p_mev, g4_angles, n_g4, rng, nmu, tail_k=None, min_exit=1000):
    """One (material, thickness, |p|) point of the interior arm: (row, None), or (None, reason) when the point has no
    width to compare ("g4_stops": fewer than min_exit Geant4 muons leave the slab; "fast_stops": the same for the fast
    arm). g4_angles: projected exit angles [n, 2] (rad) of the Geant4 muons that left through the exit face, of n_g4
    generated. slab_group(rng, mat, length_mm, p, tail=True, tail_k=tail_k) -> (ok, p_exit, angles, ...)."""
    L = g_cm2 / mat.rho * 10.0
    xx0 = L / eloss.radiation_length_mm(mat)
    n_exit = len(g4_angles)
    if n_exit < min_exit:
        return None, "g4_stops"
    row = {"material": name, "g_cm2": g_cm2, "xx0": float(xx0), "p_MeV": p_mev, "n_g4": n_g4,
           "surv_g4": n_exit / max(n_g4, 1)}
    row["g4"] = projected_width(g4_angles)
    ok, pk, dth = slab_group(rng, mat, L, np.full(int(nmu), float(p_mev)), tail=True, tail_k=tail_k)[:3]
    if ok.sum() < min_exit:
        return None, "fast_stops"
    row["fast"] = projected_width(dth[ok])
    row["fast_surv"] = float(ok.mean())
    row["p_exit_frac"] = float(np.median(pk[ok]) / p_mev)
    div = lambda a, b: a / b if b != 0 else float("nan")
    row["fast_over_g4"] = [div(f, g) for f, g in zip(row["fast"], row["g4"])]
    row["ratio"] = [div(g, f) for g, f in zip(row["g4"], row["fast"])]
    # width error: half the 16-84 % range of N Gaussian samples has a relative variance 0.929 / N (asymptotic variance
    # of two sample quantiles and their covariance); N = 2 per exiting muon (both projections pooled), both arms
    n_fast = int(ok.sum())
    row["ratio_err"] = float(row["ratio"][0] * WIDTH_REL_ERR * np.sqrt(1.0 / (2 * n_exit) + 1.0 / (2 * n_fast)))
    return row, None
