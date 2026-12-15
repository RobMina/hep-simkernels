"""Electron and positron bremsstrahlung above 1 GeV with the LPM effect, matched to Geant4 11.3.2
G4eBremsstrahlungRelModel.

In Geant4's G4eBremsstrahlung process (EM option 0 and option 4 alike) G4SeltzerBergerModel covers kinetic energies
up to 1 GeV and G4eBremsstrahlungRelModel the energies above (ebrem.T_MAX). Option 4 gives both models the
G4Generator2BS photon angle, option 0 the model's default G4ModifiedTsai. The model, per atom of charge Z:

* the DCS k dsigma/dk = 16 alpha r_e^2 Z^2 / 3 * f(y), y = k / E (E the total energy, the same for e- and e+):
  - without LPM, f = (1 - y + 3/4 y^2) [(Fel - fc) + Finel / Z] + (1 - y)(1 + 1/Z) / 12 for Z < 5 (complete
    screening), otherwise the Tsai screening functions phi1, phi1 - phi2, psi1, psi1 - psi2 of the screening
    variables gamma = 100 m_e y / (Z^1/3 (E - k)) and epsilon = 100 m_e y / (Z^2/3 (E - k));
  - with LPM (once E > sqrt(k_p^2 / E^2) E_LPM, i.e. the model's fIsLPMActive), the complete-screening form with
    Migdal's xi(s), G(s), phi(s) (Stanev et al. parametrisation, G and phi tabulated in steps of 0.01 below s = 2);
* the Ter-Mikaelian (dielectric) suppression 1 / (1 + k_p^2 / k^2), k_p^2 = 4 pi r_e lambda_e^2 n_e E^2;
* the restricted loss and the cross section by Gauss-Legendre integration (8 points, int(20 k_max / E) + 3 or
  int(0.45 ln(T / k_cut)) + 4 sub-intervals), as the model does;
* the photon energy by the model's rejection: k^2 + k_p^2 log-uniform, accepted with f(y) / f_max,
  f_max = (Fel - fc) + Finel / Z + (1 + 1/Z) / 12;
* the target element with probability N_i sigma_i (SelectTargetAtom, here from the exact cross sections rather than
  Geant4's interpolated element-selector tables).
Photon angles: G4Generator2BS (ebrem.sample_cos_theta's algorithm, here with 1 - cos returned as well) or
G4ModifiedTsai (gammasec.tsai_angle, on the primary's kinetic energy). The parent leaves along p d - k d_gamma.

Process level (ebrem.dedx_restricted, ebrem.xsec_per_mm with T above T_MAX, and dedx_process / xsec_process here):
Geant4 fills one table per process from both models and scales the upper model by (1 + delta / T) with
delta = (lower(T_MAX) / upper(T_MAX) - 1) T_MAX, so the process is continuous at 1 GeV (G4EmModelManager). The
model-level functions here leave that factor out; `smooth=True` applies it.

Not ported: scattering off atomic electrons through a triplet model (Geant4 uses it only when a triplet model is set,
which no reference physics list does) and complete screening forced on (fIsUseCompleteScreening, off in Geant4).
The material's radiation length is eloss.radiation_length_mm (Geant4's Tsai formula up to its constant's last digits).

Units: MeV, mm. Array functions: NumPy in, NumPy out; `rng` a numpy Generator.
"""
from functools import lru_cache

import numpy as np

from .eloss import ME, radiation_length_mm
from .gammasec import coulomb_factor, LPM_CONSTANT
from .materials import ELEMENTS, N_A

ALPHA = 1 / 137.035999
RE_MM = 2.8179403262e-12            # classical electron radius
LAMBDAE_MM = 3.8615926796e-10       # reduced electron Compton wavelength
BREM_FACTOR = 16.0 * ALPHA * RE_MM * RE_MM / 3.0     # gBremFactor [mm2]
MIGDAL = 4.0 * np.pi * RE_MM * LAMBDAE_MM ** 2        # gMigdalConstant [mm3]
T_LOW = 1.0                         # fLowestKinEnergy: the model's own low-energy limit (1 MeV)
T_SWITCH = 1.0e3                    # the process hands over from G4SeltzerBergerModel at 1 GeV (ebrem.T_MAX)
LPM_S_DELTA = 100.0                 # LPMFuncs fISDelta
LPM_S_LIMIT = 2.0                   # LPMFuncs fSLimit

_XGL = np.array([1.98550718e-02, 1.01666761e-01, 2.37233795e-01, 4.08282679e-01,
                 5.91717321e-01, 7.62766205e-01, 8.98333239e-01, 9.80144928e-01])
_WGL = np.array([5.06142681e-02, 1.11190517e-01, 1.56853323e-01, 1.81341892e-01,
                 1.81341892e-01, 1.56853323e-01, 1.11190517e-01, 5.06142681e-02])
_FEL_LOW = (0.0, 5.3104, 4.7935, 4.7402, 4.7112)
_FINEL_LOW = (0.0, 5.9173, 5.6125, 5.5377, 5.4728)
ELPAR = ("zf1", "zf2", "fz", "logz", "inv_z", "gamma_f", "eps_f", "s1", "ils1", "ils1c")


# --- element and material constants --------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def element_data(Z):
    """InitialiseElementData for integer Z: dict of the model's per-element constants (ELPAR)."""
    Z = int(Z)
    logz = np.log(Z)
    fc = coulomb_factor(Z)
    if Z < 5:
        fel, finel = _FEL_LOW[Z], _FINEL_LOW[Z]
    else:
        fel, finel = np.log(184.15) - logz / 3.0, np.log(1194.0) - 2.0 * logz / 3.0
    z13 = Z ** (1.0 / 3.0)
    z23 = z13 * z13
    s1 = z23 / (184.15 * 184.15)
    return dict(zf1=(fel - fc) + finel / Z, zf2=(1.0 + 1.0 / Z) / 12.0, fz=logz / 3.0 + fc, logz=logz, inv_z=1.0 / Z,
                gamma_f=100.0 * ME / z13, eps_f=100.0 * ME / z23, s1=s1, ils1=1.0 / np.log(s1),
                ils1c=1.0 / np.log(np.sqrt(2.0) * s1), complete=Z < 5)


def atoms(mat):
    """[(Z, atoms per mm3)] of the material's elements."""
    return [(ELEMENTS[e][0], mat.rho * N_A * w / ELEMENTS[e][1] * 1e-3) for e, w in mat.fractions.items()]


def material_consts(mat, lpm=True):
    """(density factor k_p^2 / E^2, LPM energy [MeV], LPM threshold on the total energy [MeV]) of SetupForMaterial;
    lpm=False is G4EmParameters::SetLPM(false) (threshold at infinity)."""
    dens = MIGDAL * mat.electron_density_per_mm3
    e_lpm = LPM_CONSTANT * radiation_length_mm(mat)
    return dens, e_lpm, (np.sqrt(dens) * e_lpm if lpm else np.inf)


# --- LPM functions -------------------------------------------------------------------------------------------------

def _lpm_gs_phis_exact(s):
    """ComputeLPMGsPhis (initialisation time, this model's constants), scalar s -> (G, phi)."""
    if s < 0.01:
        phis = 6.0 * s * (1.0 - np.pi * s)
        return 12.0 * s - 2.0 * phis, phis
    s2, s3 = s * s, s * s * s
    s4 = s2 * s2
    tanh_g = np.tanh(-0.160723 + 3.755030 * s - 1.798138 * s2 + 0.672827 * s3 - 0.120772 * s4)
    if s < 1.55:
        phis = 1.0 - np.exp(-6.0 * s * (1.0 + s * (3.0 - np.pi)) + s3 / (0.623 + 0.796 * s + 0.658 * s2))
        if s < 0.415827:
            psis = 1.0 - np.exp(-4.0 * s - 8.0 * s2 / (1.0 + 3.936 * s + 4.97 * s2 - 0.05 * s3 + 7.5 * s4))
            return 3.0 * psis - 2.0 * phis, phis
        return tanh_g, phis
    phis = 1.0 - 0.011905 / s4
    return (tanh_g if s < 1.9156 else 1.0 - 0.023065 / s4), phis


@lru_cache(maxsize=1)
def lpm_table():
    """InitLPMFunctions: (G, phi) at s = i / 100, i = 0..200."""
    n = int(LPM_S_LIMIT * LPM_S_DELTA) + 1
    g, p = np.array([_lpm_gs_phis_exact(i / LPM_S_DELTA) for i in range(n)]).T
    return g, p


def lpm_gs_phis(s):
    """GetLPMFunctions: G(s), phi(s) interpolated linearly in the table below s = 2, asymptotic above."""
    s = np.asarray(s, float)
    g, p = lpm_table()
    v = np.clip(s, 0.0, LPM_S_LIMIT) * LPM_S_DELTA
    i = np.minimum(v.astype(int), g.size - 2)
    f = v - i
    s4 = np.maximum(s, 1e-300) ** 4
    inside = s < LPM_S_LIMIT
    gs = np.where(inside, (g[i + 1] - g[i]) * f + g[i], 1.0 - 0.0230655 / s4)
    ps = np.where(inside, (p[i + 1] - p[i]) * f + p[i], 1.0 - 0.01190476 / s4)
    return gs, ps


def lpm_functions(Z, k, etot, e_lpm, dcorr):
    """ComputeLPMfunctions: xi(s), G(s), phi(s) for photon energy k, total energy etot, material LPM energy e_lpm and
    density correction dcorr = k_p^2."""
    d = element_data(Z)
    y = k / etot
    sp = np.sqrt(0.125 * y * e_lpm / ((1.0 - y) * etot))
    h = np.log(np.maximum(sp, 1e-300)) * d["ils1c"]
    xisp = np.where(sp > 1.0, 1.0,
                    np.where(sp > np.sqrt(2.0) * d["s1"], 1.0 + h - 0.08 * (1.0 - h) * h * (2.0 - h) * d["ils1c"], 2.0))
    shat = sp / np.sqrt(xisp) * (1.0 + dcorr / (k * k))
    xis = np.where(shat > 1.0, 1.0, np.where(shat > d["s1"], 1.0 + np.log(np.maximum(shat, 1e-300)) * d["ils1"], 2.0))
    gs, ps = lpm_gs_phis(shat)
    xis = np.where((xis * ps > 1.0) | (shat > 0.57), 1.0 / ps, xis)
    return xis, gs, ps


# --- differential cross section ------------------------------------------------------------------------------------

def screening(gam, eps):
    """ComputeScreeningFunctions: phi1, phi1 - phi2, psi1, psi1 - psi2."""
    g2, e2 = gam * gam, eps * eps
    phi1 = 16.863 - 2.0 * np.log(1.0 + 0.311877 * g2) + 2.4 * np.exp(-0.9 * gam) + 1.6 * np.exp(-1.5 * gam)
    phi1m2 = 2.0 / (3.0 + 19.5 * gam + 18.0 * g2)
    psi1 = 24.34 - 2.0 * np.log(1.0 + 13.111641 * e2) + 2.8 * np.exp(-8.0 * eps) + 1.2 * np.exp(-29.2 * eps)
    psi1m2 = 2.0 / (3.0 + 120.0 * eps + 1200.0 * e2)
    return phi1, phi1m2, psi1, psi1m2


def dxs_no_lpm(Z, k, etot):
    """ComputeDXSectionPerAtom: f(y) without LPM (k dsigma/dk / (BREM_FACTOR Z^2))."""
    d = element_data(Z)
    k, etot = np.broadcast_arrays(np.asarray(k, float), np.asarray(etot, float))
    y = k / etot
    onemy = 1.0 - y
    dum0 = onemy + 0.75 * y * y
    if d["complete"]:
        return np.maximum(dum0 * d["zf1"] + onemy * d["zf2"], 0.0)
    dum1 = y / (etot - k)
    phi1, phi1m2, psi1, psi1m2 = screening(dum1 * d["gamma_f"], dum1 * d["eps_f"])
    v = dum0 * ((0.25 * phi1 - d["fz"]) + (0.25 * psi1 - 2.0 * d["logz"] / 3.0) * d["inv_z"])
    v = v + 0.125 * onemy * (phi1m2 + psi1m2 * d["inv_z"])
    return np.where(k < 0, 0.0, np.maximum(v, 0.0))


def dxs_lpm(Z, k, etot, e_lpm, dcorr):
    """ComputeRelDXSectionPerAtom: f(y) with the LPM suppression."""
    d = element_data(Z)
    k, etot, dcorr = np.broadcast_arrays(np.asarray(k, float), np.asarray(etot, float), np.asarray(dcorr, float))
    y = k / etot
    onemy = 1.0 - y
    dum0 = 0.25 * y * y
    xis, gs, ps = lpm_functions(Z, k, etot, e_lpm, dcorr)
    v = xis * (dum0 * gs + (onemy + 2.0 * dum0) * ps) * d["zf1"] + onemy * d["zf2"]
    return np.where(k < 0, 0.0, np.maximum(v, 0.0))


def dxs(Z, k, T, mat, lpm=True):
    """f(y) as the model evaluates it for kinetic energies T in mat: with LPM where the total energy is above the
    material's LPM threshold (fIsLPMActive), else without. k dsigma/dk per atom [mm2] = BREM_FACTOR Z^2 dxs; the
    Ter-Mikaelian factor is not included (see kdsdk)."""
    dens, e_lpm, thr = material_consts(mat, lpm)
    k, T = np.broadcast_arrays(np.asarray(k, float), np.asarray(T, float))
    etot = T + ME
    on = etot > thr
    return np.where(on, dxs_lpm(Z, k, etot, e_lpm, dens * etot * etot), dxs_no_lpm(Z, k, etot))


def kdsdk(mat, k, T, lpm=True, per_element=False):
    """k dsigma/dk of the material [mm-1]: sum_i N_i BREM_FACTOR Z_i^2 f_i(y) / (1 + k_p^2 / k^2). per_element:
    the rows per element instead of their sum."""
    dens = MIGDAL * mat.electron_density_per_mm3
    k, T = np.broadcast_arrays(np.asarray(k, float), np.asarray(T, float))
    tm = 1.0 / (1.0 + dens * (T + ME) ** 2 / (k * k))
    rows = np.array([n * BREM_FACTOR * Z * Z * dxs(Z, k, T, mat, lpm) * tm for Z, n in atoms(mat)])
    return rows if per_element else rows.sum(axis=0)


# --- restricted loss and cross sections ----------------------------------------------------------------------------

def _f_lanes(Z, k, etot, dcorr, on, e_lpm):
    return np.where(on, dxs_lpm(Z, k, etot, e_lpm, dcorr), dxs_no_lpm(Z, k, etot))


def dedx_restricted(mat, T, kcut, lpm=True, smooth=False, positron=False):
    """ComputeDEDXPerVolume: radiative loss [MeV/mm] to photons below kcut (kcut >= T: the total), zero below T_LOW.
    smooth: the process-table factor at the 1 GeV switch (module docstring); positron matters only there (the
    Seltzer-Berger side has the positron factor, this model none)."""
    T = np.atleast_1d(np.asarray(T, float))
    dens, e_lpm, thr = material_consts(mat, lpm)
    etot = T + ME
    dcorr = dens * etot * etot
    on = etot > thr
    tmax = np.minimum(kcut, T)
    amax = tmax / etot
    nsub = (20 * amax).astype(int) + 3
    delta = amax / nsub
    out = np.zeros_like(T)
    live = (T >= T_LOW) & (tmax > 0)
    for Z, n in atoms(mat):
        acc = np.zeros_like(T)
        for sub in range(int(nsub[live].max(initial=0))):
            m = live & (sub < nsub)
            if not m.any():
                continue
            for x, w in zip(_XGL, _WGL):
                k = (sub + x) * delta[m] * etot[m]
                acc[m] += w * _f_lanes(Z, k, etot[m], dcorr[m], on[m], e_lpm) / (1.0 + dcorr[m] / (k * k))
        out += Z * Z * n * np.maximum(acc * delta * etot, 0.0)
    out = np.maximum(out * BREM_FACTOR, 0.0)
    return out * _smooth_factor(mat, T, kcut, "dedx", lpm, positron) if smooth else out


def _xsec_from(Z, T, tmin, e_lpm, dens, on):
    """ComputeXSectionPerAtom(tmin) / Z^2 without BREM_FACTOR: integral of f / (1 + k_p^2/k^2) d ln k, tmin to T."""
    etot = T + ME
    dcorr = dens * etot * etot
    amin = np.log(tmin / etot)
    amax = np.log(T / tmin)
    nsub = np.maximum(0.45 * amax, 0).astype(int) + 4
    delta = amax / nsub
    out = np.zeros_like(T)
    for sub in range(int(nsub.max(initial=0))):
        m = sub < nsub
        for x, w in zip(_XGL, _WGL):
            k = np.exp(amin[m] + (sub + x) * delta[m]) * etot[m]
            out[m] += w * _f_lanes(Z, k, etot[m], dcorr[m], on[m], e_lpm) / (1.0 + dcorr[m] / (k * k))
    return np.maximum(out * delta, 0.0)


def xsec_atom(Z, mat, T, kcut, kmax=np.inf, lpm=True):
    """ComputeCrossSectionPerAtom for photons in [kcut, min(kmax, T)] [mm2] in material mat (whose k_p and LPM
    energy enter, as SetupForMaterial sets them before the call); zero below T_LOW."""
    T = np.atleast_1d(np.asarray(T, float))
    dens, e_lpm, thr = material_consts(mat, lpm)
    out = np.zeros_like(T)
    tmin = np.minimum(kcut, T)
    tmax = np.minimum(kmax, T)
    live = (T >= T_LOW) & (tmin < tmax)
    if live.any():
        Tl = T[live]
        on = Tl + ME > thr
        v = _xsec_from(Z, Tl, tmin[live], e_lpm, dens, on)
        part = tmax[live] < Tl
        if part.any():
            v[part] -= _xsec_from(Z, Tl[part], tmax[live][part], e_lpm, dens, on[part])
        out[live] = np.maximum(v * Z * Z * BREM_FACTOR, 0.0)
    return out


def partial_xsec(mat, T, kcut, kmax=np.inf, lpm=True):
    """N_i sigma_i [mm-1] per element (rows)."""
    return np.array([n * xsec_atom(Z, mat, T, kcut, kmax, lpm) for Z, n in atoms(mat)])


def xsec_per_mm(mat, T, kcut, kmax=np.inf, lpm=True, smooth=False, positron=False):
    """CrossSectionPerVolume [mm-1] for photons in [kcut, min(kmax, T)]. smooth: the process-table factor (positron
    as in dedx_restricted)."""
    out = partial_xsec(mat, T, kcut, kmax, lpm).sum(axis=0)
    return out * _smooth_factor(mat, T, kcut, "xsec", lpm, positron) if smooth else out


def _smooth_factor(mat, T, kcut, what, lpm, positron=False):
    """G4EmModelManager's (1 + delta / T), delta = (SB(T_SWITCH) / Rel(T_SWITCH) - 1) T_SWITCH, at the cut kcut."""
    from . import ebrem
    T = np.atleast_1d(np.asarray(T, float))
    ts = np.array([T_SWITCH])
    if what == "dedx":
        lo, hi = ebrem.dedx_restricted(mat, ts, kcut, positron), dedx_restricted(mat, ts, kcut, lpm)
    else:
        lo = ebrem.xsec_per_mm(mat, ts, kcut, positron) if kcut < T_SWITCH else np.zeros(1)
        hi = xsec_per_mm(mat, ts, kcut, lpm=lpm)
    delta = (lo[0] / hi[0] - 1.0) * T_SWITCH if hi[0] > 0 else 0.0
    return 1.0 + delta / T


def dedx_process(mat, T, kcut, positron=False, lpm=True):
    """The eBrem process's restricted loss [MeV/mm] (G4SeltzerBergerModel to 1 GeV, this model with the table factor
    above)."""
    from . import ebrem
    return ebrem.dedx_restricted(mat, T, kcut, positron, lpm=lpm)


def xsec_process(mat, T, kcut, positron=False, lpm=True):
    """The eBrem process's cross section [mm-1] above kcut (both models, table factor above 1 GeV)."""
    from . import ebrem
    return ebrem.xsec_per_mm(mat, T, kcut, positron, lpm=lpm)


# --- final state ---------------------------------------------------------------------------------------------------

def select_element(rng, mat, T, kcut, lpm=True):
    """SelectTargetAtom: element index per track with probability N_i sigma_i(T, kcut)."""
    T = np.atleast_1d(np.asarray(T, float))
    if len(mat.fractions) == 1:
        return np.zeros(T.size, int)
    cum = np.cumsum(partial_xsec(mat, T, kcut, lpm=lpm), axis=0)
    u = rng.random(T.size) * cum[-1]
    return np.minimum((u[None, :] > cum).sum(axis=0), cum.shape[0] - 1)


def sample_k_element(rng, mat, T, kcut, Z, lpm=True):
    """The model's photon-energy rejection for tracks of kinetic energy T on elements Z (array): photon energies
    [MeV] in [kcut, T]. k^2 = kcut^2 + (kcut^2 + k_p^2) expm1(r ln((T^2 + k_p^2) / (kcut^2 + k_p^2))): the model's
    sqrt(exp(xmin + r xrange) - k_p^2) without the cancellation."""
    T = np.atleast_1d(np.asarray(T, float))
    Z = np.broadcast_to(np.asarray(Z, int), T.shape)
    dens, e_lpm, thr = material_consts(mat, lpm)
    etot = T + ME
    dcorr = dens * etot * etot
    on = etot > thr
    a = kcut * kcut + dcorr
    xrange = np.log((T * T + dcorr) / a)
    fmax = np.zeros(T.shape)
    for zz in np.unique(Z):
        fmax[Z == zz] = element_data(zz)["zf1"] + element_data(zz)["zf2"]
    k = np.empty_like(T)
    todo = np.ones(T.size, bool)
    while todo.any():
        idx = np.flatnonzero(todo)
        r0, r1 = rng.random(idx.size), rng.random(idx.size)
        g = np.sqrt(kcut * kcut + a[idx] * np.expm1(r0 * xrange[idx]))
        v = np.empty(idx.size)
        for zz in np.unique(Z[idx]):
            m = Z[idx] == zz
            ii = idx[m]
            v[m] = _f_lanes(zz, g[m], etot[ii], dcorr[ii], on[ii], e_lpm)
        k[idx] = g
        acc = v >= fmax[idx] * r1
        todo[idx[acc]] = False
    return k


def sample_k(rng, mat, T, kcut, lpm=True, return_z=False):
    """Photon energies [MeV] above kcut for tracks of kinetic energy T > kcut (SelectTargetAtom +
    SampleSecondaries' energy loop)."""
    T = np.atleast_1d(np.asarray(T, float))
    if np.any(T <= kcut):
        raise ValueError("sample_k needs T > kcut")
    zs = np.array([z for z, _ in atoms(mat)])
    z = zs[select_element(rng, mat, T, kcut, lpm)]
    k = sample_k_element(rng, mat, T, kcut, z, lpm)
    return (k, z) if return_z else k


def angle_2bs(rng, T, k, z):
    """G4Generator2BS photon polar angle: (cos, 1 - cos), 1 - cos = 2 y / ymax kept at small angles."""
    T, k, z = (np.atleast_1d(np.asarray(a, float)) for a in (T, k, z))
    energy = T + ME
    ratio = (energy - k) / energy
    ratio1 = (1 + ratio) ** 2
    ratio2 = 1 + ratio * ratio
    gam = energy / ME
    beta = np.sqrt((gam - 1) * (gam + 1)) / gam
    fz = 0.00008116224 * np.cbrt(z) * np.cbrt(z + 1)
    ymax = 2 * beta * (1 + beta) * gam * gam

    def rej(y, m):
        y2 = (1 + y) ** 2
        x = 4 * y * ratio[m] / y2
        return 4 * x - ratio1[m] - (ratio2[m] - x) * np.log(fz[m] / y2)

    allm = np.ones(T.size, bool)
    gmax = np.maximum(rej(np.zeros(T.size), allm), rej(ymax, allm))
    y = np.empty_like(T)
    todo = np.ones(T.size, bool)
    while todo.any():
        idx = np.flatnonzero(todo)
        q = rng.random(idx.size)
        yy = q * ymax[idx] / (1 + ymax[idx] * (1 - q))
        acc = (rng.random(idx.size) * gmax[idx] <= rej(yy, idx)) & (yy <= ymax[idx])
        y[idx[acc]] = yy[acc]
        todo[idx[acc]] = False
    omc = 2 * y / ymax
    return 1 - omc, omc


def photon_angle(rng, T, k, z, angle="2bs"):
    """(cos, 1 - cos) of the photon relative to the parent: "2bs" (option 4) or "tsai" (G4ModifiedTsai, option 0)."""
    if angle == "2bs":
        return angle_2bs(rng, T, k, z)
    if angle == "tsai":
        from .gammasec import tsai_angle
        return tsai_angle(rng, np.atleast_1d(np.asarray(T, float)))
    raise ValueError(f"angle must be '2bs' or 'tsai', not {angle!r}")


def emit(rng, T, d, k, z, angle="2bs"):
    """One emission per row: photon directions and the parent's new direction (p d - k d_gamma, normalised)."""
    from .ebrem import rotate_uz
    T = np.atleast_1d(np.asarray(T, float))
    cost, omc = photon_angle(rng, T, k, z, angle)
    sint = np.sqrt(omc * (2.0 - omc))
    phi = 2 * np.pi * rng.random(T.size)
    dg = rotate_uz(d, np.stack([sint * np.cos(phi), sint * np.sin(phi), cost], axis=1))
    p = np.sqrt(T * (T + 2 * ME))
    de = p[:, None] * np.asarray(d, float) - np.asarray(k, float)[:, None] * dg
    return dg, de / np.linalg.norm(de, axis=1, keepdims=True)
