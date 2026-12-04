"""High-energy photon interactions as Geant4 11.3.2 standard EM (option 0) makes them: conversion and Compton.

The reference (NumPy, float64) for carrying the photons of musecondaries (bremsstrahlung, decays) on to the electrons
a fast simulation scores. Above a few tens of MeV only two processes matter: e+e- conversion and Compton scattering
(photoelectric absorption and Rayleigh scattering are below 1e-3 of the total there). Each follows the model
G4EmStandardPhysics (option 0, the ShieldingM default outside a tracker region with option 4) gives its process:

* **conv** (G4GammaConversion -> G4PairProductionRelModel over the whole range): the per-atom cross section from
  Urban's parametrisation below 30 GeV, above it the 2 x 8-point Gauss-Legendre integral of the Bethe-Heitler DCS with
  Coulomb correction, and with the LPM suppression above 100 GeV; the element chosen by its share of the macroscopic
  cross section; the energy fraction by the model's Butcher-Messel rejection (uniform below 2 MeV; Coulomb correction
  above 50 MeV; the LPM functions above 100 GeV), the charges assigned at random; both lepton directions from
  G4ModifiedTsai::SamplePairDirections (one azimuth, opposite).
* **compt** (G4ComptonScattering -> G4KleinNishinaCompton): Storm-Israel's empirical per-atom cross section; the
  scattered-photon energy fraction by Butcher-Messel; the electron along the momentum balance.

* **conv, option 4** (`sample_conv(..., model="option4")`; G4EmStandardPhysics_option4 and G4EmModelActivator give
  G4GammaConversion the G4BetheHeitler5DModel, which ShieldingM with useEmOption4InTracker uses in the tracker
  region): the model derives from G4PairProductionRelModel, so the cross sections and the element choice are those
  above; the final state is drawn from the 5D Bethe-Heitler DCS in the Born approximation (Bernard's formula with a
  screening form factor, no Coulomb correction): energy sharing, both lepton directions and the recoil (the nucleus,
  or for a triplet, with probability 1/(Z+1) above 4 m_e, the atomic electron) in one rejection loop. The leptons'
  angles differ from Tsai's (test_gammasec_option4 measures by how much).

Units: MeV, mm. Array functions: NumPy in, NumPy out; `rng` a numpy Generator. Photon energies are total energies.
"""
from functools import lru_cache

import numpy as np

from .eloss import ME, radiation_length_mm
from . import musecondaries as S
from . import muradiative as R

BARN_MM2 = 1e-22
HBARC_MEV_MM = 197.3269804e-12          # MeV mm
ALPHA = R.ALPHA
RE_MM = R.RE_MM

# G4PairProductionRelModel
CONV_PARAM_EMAX = 30.0e3                # fParametrizedXSectionThreshold
CONV_COULOMB_EMIN = 50.0                # fCoulombCorrectionThreshold
CONV_LPM_EMIN = 100.0e3                 # gEgLPMActivation
CONV_EG_SMALL = 2.0                     # below: eps uniform
CONV_XSEC_FACTOR = 4.0 * ALPHA * RE_MM * RE_MM
LPM_CONSTANT = ALPHA * ME * ME / (4.0 * np.pi * HBARC_MEV_MM)   # MeV / mm: E_LPM = X0 * this
_GL_X = S._PR_X                         # the same 8-point Gauss-Legendre abscissas and weights on [0, 1]
_GL_W = S._PR_W
_FEL_LOW = (0.0, 5.3104, 4.7935, 4.7402, 4.7112)
_FINEL_LOW = (0.0, 5.9173, 5.6125, 5.5377, 5.4728)
_LPM_S_DELTA = 100.0                    # LPMFuncs fISDelta
_LPM_S_LIMIT = 2.0                      # LPMFuncs fSLimit

# G4ModifiedTsai
TSAI_A1 = 1.6
TSAI_BORDER = 0.25


def _atoms(mat):
    return S._atoms(mat)


# --- element data (G4PairProductionRelModel::InitialiseElementData, G4Element::ComputeCoulombFactor) ------------------

def coulomb_factor(Z):
    """G4Element fCoulomb: the Davies-Bethe-Maximon Coulomb correction f(alpha Z)."""
    az2 = (ALPHA * Z) ** 2
    az4 = az2 * az2
    return (0.0083 * az4 + 0.20206 + 1.0 / (1.0 + az2)) * az2 - (0.0020 * az4 + 0.0369) * az4


@lru_cache(maxsize=None)
def element_data(Z):
    """dict of the model's per-element constants for integer Z."""
    Z = int(Z)
    logz13 = np.log(Z) / 3.0
    z13 = Z ** (1.0 / 3.0)
    fc = coulomb_factor(Z)
    if Z < 5:
        fel, finel = _FEL_LOW[Z], _FINEL_LOW[Z]
    else:
        fel, finel = np.log(184.0) - logz13, np.log(1194.0) - 2.0 * logz13
    s1 = np.sqrt(2.0) * z13 * z13 / (184.0 * 184.0)
    return dict(logz13=logz13, fc=fc, lrad_el=fel, delta_factor=136.0 / z13,
                delta_max_low=np.exp((42.038 - 8.0 * logz13) / 8.29) - 0.958,
                delta_max_high=np.exp((42.038 - 8.0 * (logz13 + fc)) / 8.29) - 0.958,
                eta=finel / (fel - fc), lpm_s1=s1, lpm_ils1=1.0 / np.log(s1))


# --- screening and LPM functions ---------------------------------------------------------------------------------------

def phi12(delta):
    """ComputePhi12."""
    big = delta > 1.4
    p1 = np.where(big, 21.0190 - 4.145 * np.log(delta + 0.958), 20.806 - delta * (3.190 - 0.5710 * delta))
    p2 = np.where(big, p1, 20.234 - delta * (2.126 - 0.0903 * delta))
    return p1, p2


def screen12(delta):
    """ScreenFunction1 and ScreenFunction2."""
    big = delta > 1.4
    f = 42.038 - 8.29 * np.log(np.where(big, delta, 1.0) + 0.958)
    f1 = np.where(big, f, 42.184 - delta * (7.444 - 1.623 * delta))
    f2 = np.where(big, f, 41.326 - delta * (5.848 - 0.902 * delta))
    return f1, f2


def _lpm_gs_phis_exact(s):
    """ComputeLPMGsPhis (initialisation-time), scalar s."""
    if s < 0.01:
        phis = 6.0 * s * (1.0 - np.pi * s)
        return 12.0 * s - 2.0 * phis, phis
    s2, s3 = s * s, s * s * s
    s4 = s2 * s2
    tanh_g = np.tanh(-0.16072300849123999 + 3.7550300067531581 * s - 1.7981383069010097 * s2
                     + 0.67282686077812381 * s3 - 0.1207722909879257 * s4)
    if s < 1.55:
        phis = 1.0 - np.exp(-6.0 * s * (1.0 + s * (3.0 - np.pi)) + s3 / (0.623 + 0.796 * s + 0.658 * s2))
        if s < 0.415827397755:
            psis = 1.0 - np.exp(-4.0 * s - 8.0 * s2 / (1.0 + 3.936 * s + 4.97 * s2 - 0.05 * s3 + 7.5 * s4))
            return 3.0 * psis - 2.0 * phis, phis
        return tanh_g, phis
    phis = 1.0 - 0.01190476 / s4
    return (tanh_g if s < 1.9156 else 1.0 - 0.0230655 / s4), phis


@lru_cache(maxsize=1)
def _lpm_table():
    n = int(_LPM_S_LIMIT * _LPM_S_DELTA) + 1
    g, p = np.array([_lpm_gs_phis_exact(i / _LPM_S_DELTA) for i in range(n)]).T
    return g, p


def lpm_gs_phis(s):
    """GetLPMFunctions: G(s), phi(s) linearly interpolated in the 0.01-step table below s = 2, asymptotic above."""
    s = np.asarray(s, float)
    g, p = _lpm_table()
    v = np.clip(s, 0.0, _LPM_S_LIMIT - 1e-12) * _LPM_S_DELTA
    i = v.astype(int)
    f = v - i
    s4 = np.maximum(s, 1e-300) ** 4
    inside = s < _LPM_S_LIMIT
    gs = np.where(inside, g[i] + (g[np.minimum(i + 1, g.size - 1)] - g[i]) * f, 1.0 - 0.0230655 / s4)
    ps = np.where(inside, p[i] + (p[np.minimum(i + 1, p.size - 1)] - p[i]) * f, 1.0 - 0.01190476 / s4)
    return gs, ps


def lpm_functions(eps, egamma, Z, e_lpm):
    """ComputeLPMfunctions: xi(s), G(s), phi(s) for energy fraction eps, photon energy egamma, material E_LPM."""
    d = element_data(Z)
    sp = np.sqrt(0.125 * e_lpm / (eps * egamma * (1.0 - eps)))
    h = np.log(np.maximum(sp, 1e-300)) * d["lpm_ils1"]
    xi = np.where(sp > 1.0, 1.0, np.where(sp > d["lpm_s1"], 1.0 + h - 0.08 * (1.0 - h) * h * (2.0 - h) * d["lpm_ils1"],
                                          2.0))
    shat = sp / np.sqrt(xi)
    gs, ps = lpm_gs_phis(shat)
    xi = np.where((xi * ps > 1.0) | (shat > 0.57), 1.0 / ps, xi)
    return xi, gs, ps


# --- conversion cross section ------------------------------------------------------------------------------------------

def conv_xs_param(eg, Z):
    """ComputeParametrizedXSectionPerAtom [mm2] (Urban's fit to Hubbell-Gimm-Overbo, 1.5 MeV - 100 GeV)."""
    ub = 1e-6 * BARN_MM2
    a = np.array([8.7842e+2, -1.9625e+3, 1.2949e+3, -2.0028e+2, 1.2575e+1, -2.8333e-1]) * ub
    b = np.array([-1.0342e+1, 1.7692e+1, -8.2381, 1.3063, -9.0815e-2, 2.3586e-3]) * ub
    c = np.array([-4.5263e+2, 1.1161e+3, -8.6749e+2, 2.1773e+2, -2.0467e+1, 6.5372e-1]) * ub
    eg = np.asarray(eg, float)
    e = np.maximum(eg, 1.5)
    x = np.log(e / ME)
    xp = x[..., None] ** np.arange(6)
    f1, f2, f3 = xp @ a, xp @ b, xp @ c
    xs = (Z + 1.0) * (f1 * Z + f2 * Z * Z + f3)
    low = eg < 1.5
    dum = (eg - 2 * ME) / (1.5 - 2 * ME)
    xs = np.where(low, xs * dum * dum, xs)
    return np.where((eg <= 2 * ME) | (Z < 0.9), 0.0, np.maximum(xs, 0.0))


def conv_dxs(et, eg, Z, e_lpm=None):
    """ComputeDXSectionPerAtom (e_lpm None) or ComputeRelDXSectionPerAtom: the non-constant part, per unit et."""
    d = element_data(Z)
    eps = et / eg
    epsm = 1.0 - eps
    dum = eps * epsm
    p1, p2 = phi12(d["delta_factor"] * (ME / eg) / dum)
    a1 = 0.25 * p1 - d["logz13"] - d["fc"]
    a2 = 0.25 * p2 - d["logz13"] - d["fc"]
    if e_lpm is None:
        xs = (eps * eps + epsm * epsm) * a1 + 2.0 * dum * a2 / 3.0
    else:
        xi, gs, ps = lpm_functions(eps, eg, Z, e_lpm)
        xs = xi * ((eps * eps + epsm * epsm) * (2.0 * ps + gs) * a1 / 3.0 + 2.0 * dum * gs * a2 / 3.0)
    return np.maximum(xs, 0.0) / eg


def conv_xs_integrated(eg, Z, e_lpm=None):
    """ComputeXSectionPerAtom times 4 alpha r0^2 Z(Z+eta) [mm2]: 2 x 8-point GL of the DCS over [eps_min, 0.5]."""
    d = element_data(Z)
    eg = np.asarray(eg, float)
    eps0 = ME / eg
    dmin = 4.0 * eps0 * d["delta_factor"]
    eps1 = 0.5 - 0.5 * np.sqrt(np.clip(1.0 - dmin / d["delta_max_high"], 0.0, None))
    emin = np.maximum(eps0, eps1)
    dint = (0.5 - emin) * eg / 2.0
    tot = 0.0
    for i in range(2):
        lo = emin * eg + i * dint
        for x, w in zip(_GL_X, _GL_W):
            tot = tot + w * conv_dxs(lo + x * dint, eg, Z, e_lpm)
    return np.maximum(2.0 * tot * dint, 0.0) * CONV_XSEC_FACTOR * Z * (Z + d["eta"])


def conv_xs_atom(eg, Z, e_lpm=np.inf):
    """ComputeCrossSectionPerAtom [mm2]; e_lpm (material X0 * LPM_CONSTANT) matters above 100 GeV only."""
    eg = np.asarray(eg, float)
    out = conv_xs_param(eg, Z)
    hi = eg >= CONV_PARAM_EMAX
    if hi.any():
        e = eg[hi]
        lpm = e > CONV_LPM_EMIN
        v = np.empty(e.size)
        if (~lpm).any():
            v[~lpm] = conv_xs_integrated(e[~lpm], Z)
        if lpm.any():
            v[lpm] = conv_xs_integrated(e[lpm], Z, e_lpm)
        out = np.array(out, float)
        out[hi] = v
    return out


def e_lpm(mat):
    """The material's LPM energy fLPMEnergy = X0 * gLPMconstant [MeV]."""
    return radiation_length_mm(mat) * LPM_CONSTANT


def conv_rate_per_mm(mat, eg):
    """Conversions per mm of the material."""
    el = e_lpm(mat)
    return sum(n * conv_xs_atom(eg, Z, el) for Z, A, n in _atoms(mat))


# --- conversion final state --------------------------------------------------------------------------------------------

def tsai_cost(rng, tkin):
    """G4ModifiedTsai::SampleCosTheta for kinetic energies tkin."""
    return tsai_angle(rng, tkin)[0]


def tsai_angle(rng, tkin):
    """G4ModifiedTsai::SampleCosTheta: (cos, 1 - cos = 2 u^2 / umax^2) for kinetic energies tkin."""
    tkin = np.asarray(tkin, float)
    umax = 2.0 * (1.0 + tkin / ME)

    def prop(k):
        uu = -np.log(rng.random(k.size) * rng.random(k.size))
        return (np.where(TSAI_BORDER > rng.random(k.size), uu * TSAI_A1, uu * TSAI_A1 / 3.0),)

    u, = S._reject(rng, tkin.size, prop, lambda k, c: c[0] <= umax[k])
    omc = 2.0 * u * u / (umax * umax)
    return 1.0 - omc, omc


def sample_conv_eps(rng, eg, Z, e_lpm=np.inf):
    """The energy fraction eps in [eps_min, 0.5] of one lepton (Butcher-Messel rejection of SampleSecondaries)."""
    eg = np.asarray(eg, float)
    n = eg.size
    d = element_data(Z)
    eps0 = ME / eg
    small = eg < CONV_EG_SMALL
    coul = eg > CONV_COULOMB_EMIN
    lpm = eg > CONV_LPM_EMIN
    dfac = d["delta_factor"] * eps0
    dmin = 4.0 * dfac
    dmax = np.where(coul, d["delta_max_high"], d["delta_max_low"])
    fz = 8.0 * d["logz13"] + np.where(coul, 8.0 * d["fc"], 0.0)
    epsp = 0.5 - 0.5 * np.sqrt(np.clip(1.0 - dmin / dmax, 0.0, None))
    emin = np.maximum(eps0, epsp)
    rng_ = 0.5 - emin
    f10, f20 = screen12(dmin)
    f10 = f10 - fz
    f20 = f20 - fz
    n1 = np.maximum(f10 * rng_ * rng_, 0.0)
    n2 = np.maximum(1.5 * f20, 0.0)
    cond = n1 / (n1 + n2)

    def prop(k):
        r0, r1, r2 = rng.random(k.size), rng.random(k.size), rng.random(k.size)
        first = cond[k] > r0
        eps = np.where(first, 0.5 - rng_[k] * np.cbrt(r1), emin[k] + rng_[k] * r1)
        return eps, first.astype(np.int8), r2

    def acc(k, c):
        eps, first, r2 = c
        first = first.astype(bool)
        delta = dfac[k] / (eps * (1.0 - eps))
        s1, s2 = screen12(delta)
        g = np.where(first, (s1 - fz[k]) / f10[k], (s2 - fz[k]) / f20[k])
        lk = lpm[k]
        if lk.any():
            xi, gs, ps = lpm_functions(eps[lk], eg[k][lk], Z, e_lpm)
            p1, p2 = phi12(delta[lk])
            fzl = fz[k][lk]
            g1 = xi * ((2.0 * ps + gs) * p1 - gs * p2 - ps * fzl) / f10[k][lk]
            g2 = xi * ((ps + 0.5 * gs) * p1 + 0.5 * gs * p2 - 0.5 * (gs + ps) * fzl) / f20[k][lk]
            g[lk] = np.where(first[lk], g1, g2)
        return (g >= r2) | small[k]

    eps, _, _ = S._reject(rng, n, prop, acc)
    return np.where(small, eps0 + (0.5 - eps0) * rng.random(n), eps)


def _choose(rng, mat, eg, xs_fn):
    atoms = _atoms(mat)
    partial = np.array([nn * xs_fn(eg, Z) for Z, A, nn in atoms])
    return np.array([Z for Z, A, nn in atoms], float), S._choose_element(rng, mat, partial)


def _sample_conv_option0(rng, mat, eg, u):
    n = eg.size
    el = e_lpm(mat)
    zs, iz = _choose(rng, mat, eg, lambda e, Z: conv_xs_atom(e, Z, el))
    eps = np.empty(n)
    for j, Z in enumerate(zs):
        m = iz == j
        if m.any():
            eps[m] = sample_conv_eps(rng, eg[m], Z, el)
    swap = rng.random(n) > 0.5                      # electron takes 1 - eps
    e_minus = np.where(swap, 1.0 - eps, eps) * eg
    e_plus = eg - e_minus
    ke_m = np.maximum(e_minus - ME, 0.0)
    ke_p = np.maximum(e_plus - ME, 0.0)
    phi = 2.0 * np.pi * rng.random(n)
    (cm, wm), (cp, wp) = tsai_angle(rng, ke_m), tsai_angle(rng, ke_p)
    dm = S.direction(cm, phi, u, wm)
    dp = S.direction(cp, phi + np.pi, u, wp)
    return dict(ke_minus=ke_m, ke_plus=ke_p, dir_minus=dm, dir_plus=dp, omc_minus=wm, omc_plus=wp, Z=zs[iz])


def sample_conv(rng, mat, eg, u=None, model="option0", conversion_type=0, explowlim_cut=True):
    """Conversion final state of photons of energy eg [n] (directions u [n, 3], default +z): dict of ke_minus,
    ke_plus, dir_minus, dir_plus, omc_minus, omc_plus (1 - cos of each lepton's angle) and Z.

    model "option0": G4PairProductionRelModel with G4ModifiedTsai angles (EM option 0). model "option4":
    G4BetheHeitler5DModel (EM option 4, the tracker region of ShieldingM with useEmOption4InTracker): the same cross
    sections and element choice, the final state from the 5D Bethe-Heitler DCS (sample_bh5d); the dict also holds
    ke_recoil, dir_recoil (the nucleus, or the atomic electron of a triplet) and triplet. conversion_type is
    G4EmParameters::SetConversionType for option 4: 0 (default) triplets with probability 1/(Z+1), 1 nuclear only,
    2 triplets only. explowlim_cut: Geant4 11.3's cut of the 5D proposal (BH5D_EXPLOWLIM); False as Geant4 11.2."""
    eg = np.asarray(eg, float)
    n = eg.size
    u = np.tile([0.0, 0.0, 1.0], (n, 1)) if u is None else np.asarray(u, float)
    if model == "option0":
        return _sample_conv_option0(rng, mat, eg, u)
    if model != "option4":
        raise ValueError(f"model must be 'option0' or 'option4', not {model!r}")
    el = e_lpm(mat)
    zs, iz = _choose(rng, mat, eg, lambda e, Z: conv_xs_atom(e, Z, el))
    masses = np.array([target_mass(Z, A) for Z, A, nn in _atoms(mat)])
    out = None
    for j, Z in enumerate(zs):
        m = iz == j
        if m.any():
            d = sample_bh5d(rng, eg[m], Z, masses[j], u[m], conversion_type, explowlim_cut)
            if out is None:
                out = {k: np.empty((n,) + v.shape[1:], v.dtype) for k, v in d.items()}
            for k, v in d.items():
                out[k][m] = v
    out["Z"] = zs[iz]
    return out


# --- option 4: G4BetheHeitler5DModel ----------------------------------------------------------------------------------
#
# SampleSecondaries for e+e- pairs and an unpolarised photon (fConvMode kEPair, GammaPolarizationMag 0, iraw false: the
# G4EmParameters defaults). One rejection loop proposes the whole final state from six uniforms (the recoil angle in
# the centre-of-mass frame on a log scale, the pair mass, the lepton direction in the pair frame, the recoil azimuth)
# and accepts it with the 5D Bethe-Heitler DCS (with the model's screening form factor) over 1.5 times the model's fit
# of its maximum. The pdf can exceed that bound in a small part of phase space; Geant4 then clips it, and so does
# this port. The target mass is the element's mean atomic mass less Z electrons (Geant4 picks an isotope and takes
# G4NucleiProperties' nuclear mass; the recoil mass changes the leptons at the 1e-5 level).
#
# BH5D_EXPLOWLIM: Geant4 11.3 (emstand-V11-02-06, "checks on arguments of G4Exp ... to avoid FPE problems") sets the
# pdf to zero when the proposed z1 = ln(x0) is below expLowLim = -20, x1 = (1 + cos Theta_cms)/2 being the recoil
# angle variable. z1 is proposed down to -16 - 2.95 ln(E_avail / MeV), and for E above about 100 MeV a large part of
# the DCS sits below -20 (recoil transverse momenta below about 1e-4 E, where screening acts): Geant4 11.3.2 drops it
# (about 35 % of the pdf integral at 1 GeV, 80 % at 10 GeV) and so samples recoils and leptons from what is left.
# The port follows Geant4 11.3.2 (explowlim_cut=True); explowlim_cut=False samples the model as Geant4 11.2 did.

AMU_C2 = 931.49410242                   # MeV
BH5D_NU = (0.0227436, 0.0582046, 3.0322675, 2.8275065, -0.0034004, 1.1212766, 1.8989468, 68.3492750, 0.0211186, 14.4)
BH5D_TR = (0.0332350, 4.3942537, 2.8515925, 2.6351695, -0.0031510, 1.5737305, 1.8104647, 20.6434021, -0.0272586, 28.9)
BH5D_XU1 = (11.0, -1.17, -2.0)          # para[kEPair][.][0]: upper bound of z1 = ln(x0)
BH5D_XL1 = (-16.0, -2.95, -0.5)         # para[kEPair][.][1]: lower bound
BH5D_CORR_INDEX = 1.4
BH5D_FACTOR = ALPHA * (RE_MM * RE_MM * 1.0e25) / (4.0 * np.pi * np.pi)     # alpha0 r02 / (twoPi twoPi)
BH5D_FACTOR1 = 2.66134007899 / (8.0 * ALPHA * ME)
BH5D_TR_THRESHOLD = 4.0 * ME            # 2 (m^2/m_e + m)
BH5D_EXPLOWLIM = -20.0                  # expLowLim


def target_mass(Z, A):
    """Nuclear mass [MeV] of an element of atomic number Z and molar mass A [g/mol]."""
    return A * AMU_C2 - Z * ME


def bh5d_max_dcs(eg, Z, M, triplet):
    """ymax = 1.5 MaxDiffCrossSection: the rejection bound of the 5D sampler [lane arrays]."""
    thr = np.where(triplet, BH5D_TR_THRESHOLD, 2.0 * (ME * ME / M + ME))
    e = eg - thr
    le = np.log(e)
    p = [np.where(triplet, t, v) for t, v in zip(BH5D_TR, BH5D_NU)]
    q = e / p[9]
    mx = (p[0] * np.exp((p[2] + le * p[4]) * le) / (p[1] + np.exp(p[3] * le) + np.exp(p[5] * le))
          * (1.0 + p[7] * np.exp(p[8] * np.log(Z)) * q / (1.0 + q)))
    return 1.5 * mx


def bh5d_bounds(eg, M, triplet):
    """(xl1, xu1): the range of z1 = ln(x0) the recoil angle is proposed on."""
    thr = np.where(triplet, BH5D_TR_THRESHOLD, 2.0 * (ME * ME / M + ME))
    le = np.log(eg - thr)
    xu1 = np.where(le > BH5D_XU1[2], BH5D_XU1[0] + BH5D_XU1[1] * le, BH5D_XU1[0] + BH5D_XU1[2] * BH5D_XU1[1])
    xl1 = np.where(le > BH5D_XL1[2], BH5D_XL1[0] + BH5D_XL1[1] * le, BH5D_XL1[0] + BH5D_XL1[2] * BH5D_XL1[1])
    return xl1, xu1


def _boost(v, b):
    """HepLorentzVector::boost: v = (x, y, z, t) arrays, b = (bx, by, bz)."""
    x, y, z, t = v
    bx, by, bz = b
    b2 = bx * bx + by * by + bz * bz
    g = 1.0 / np.sqrt(1.0 - b2)
    bp = bx * x + by * y + bz * z
    g2 = np.where(b2 > 0, (g - 1.0) / np.where(b2 > 0, b2, 1.0), 0.0)
    return x + g2 * bp * bx + g * bx * t, y + g2 * bp * by + g * by * t, z + g2 * bp * bz + g * bz * t, g * (t + bp)


def _boost_z(v, bz):
    """HepLorentzVector::boostZ."""
    x, y, z, t = v
    g = np.sqrt(1.0 / (1.0 - bz * bz))
    return x, y, g * (z + bz * t), g * (t + bz * z)


def _polar(v):
    """E, |p|, cos theta, sin theta, cos phi, sin phi of a 4-vector as SampleSecondaries computes them."""
    x, y, z, t = v
    p = np.sqrt(x * x + y * y + z * z)
    c = z / p
    inside = (c < 1.0) & (c > -1.0)
    s = np.where(inside, np.sqrt(np.clip((1.0 - c) * (1.0 + c), 0.0, None)), 0.0)
    ps = np.where(inside, p * s, 1.0)
    return t, p, c, s, np.where(inside, x / ps, np.nan), np.where(inside, y / ps, np.nan), inside


def bh5d_dcs(eg, Z, triplet, lp, lm, rec):
    """The DCS factor of the 5D pdf, betheheitler * FormFactor (Geant4's expression, term for term), from the lab
    4-vectors (photon along +z) of e+, e- and the recoil."""
    Ep, Pp, cp, sp, cfp, sfp, inp = _polar(lp)
    Em, Pm, cm, sm, cfm, sfm, inm = _polar(lm)
    cfp, sfp = np.where(inp, cfp, 0.0), np.where(inp, sfp, 1.0)      # Geant4's defaults off the axis
    cfm, sfm = np.where(inm, cfm, 1.0), np.where(inm, sfm, 0.0)
    m2 = ME * ME
    dp = ((ME * cp) ** 2 + (Ep * sp) ** 2) / (Ep + Pp * cp)
    dm = ((ME * cm) ** 2 + (Em * sm) ** 2) / (Em + Pm * cm)
    cosdphi = cfp * cfm + sfp * sfm
    prec = np.sqrt(rec[0] ** 2 + rec[1] ** 2 + rec[2] ** 2)
    q2 = prec * prec
    eg2 = eg * eg
    bigphi = -m2 / (eg * eg2 * q2 * q2)
    iz13 = Z ** (-1.0 / 3.0)
    nun = BH5D_FACTOR1 * iz13 * iz13 * prec
    ff_t = np.where(nun < 1.0, np.where(nun < 0.01, (13.8 - 55.4 * np.sqrt(nun)) * nun,
                                        np.sqrt(np.clip(1.0 - (nun - 1.0) ** 2, 0.0, None))), 1.0)
    aff = 1.0 / (1.0 + (217.0 * prec * iz13) ** 2)
    ff = np.where(triplet, ff_t, (1.0 - aff) * (1.0 - aff))
    pps, pms = Pp * sp, Pm * sm
    a, b = pps / dp, pms / dm
    dunpol = bigphi * (a * a * (4.0 * Em * Em - q2) + b * b * (4.0 * Ep * Ep - q2)
                       + 2.0 * a * b * cosdphi * (4.0 * Ep * Em + q2 - 2.0 * eg2)
                       - 2.0 * eg2 * (pps * pps + pms * pms) / (dm * dp))
    return dunpol * BH5D_FACTOR * ff


def bh5d_trial(r, eg, Z, M, triplet, explowlim_cut=True):
    """One pass of SampleSecondaries' loop from the uniforms r [6, n]: dict of the lab 4-vectors lp, lm, rec (tuples
    x, y, z, t; photon along +z, x the polarisation axis), the pdf and the bound ymax. Lane arrays eg, M, triplet.
    explowlim_cut: Geant4 11.3's guard z1 > expLowLim = -20 (see BH5D_EXPLOWLIM); False samples as Geant4 11.2."""
    m = ME
    rm = np.where(triplet, ME, M)
    s_cms = 2.0 * rm * eg + rm * rm
    s_p = s_cms + rm * rm
    sqrts = np.sqrt(s_cms)
    isq2 = 1.0 / (2.0 * sqrts)
    wmin = 2.0 * m
    lnr = np.log((sqrts - rm) / wmin)
    beta = eg / (eg + rm)
    ymax = bh5d_max_dcs(eg, Z, M, triplet)
    xl1, xu1 = bh5d_bounds(eg, M, triplet)
    corr = 1.0 / (BH5D_CORR_INDEX + 1.0)
    explow = BH5D_EXPLOWLIM
    loglow = np.exp(explow / corr)
    big0 = r[0] > loglow
    z0 = np.where(big0, np.log(np.where(big0, r[0], 1.0)) * corr, explow)
    X1 = np.where(z0 > explow, np.exp(z0), 0.0)
    z1 = xl1 + (xu1 - xl1) * r[1]
    big1 = (z1 > explow) if explowlim_cut else np.ones(np.shape(z1), bool)
    x0 = np.where(big1, np.exp(z1), 0.0)
    dum0 = np.where(big1, 1.0 / (1.0 + x0), 1.0)
    x1 = dum0 * x0
    cost = np.where(big1, -1.0 + 2.0 * x1, -1.0)
    sint = np.where(big1, 2.0 * np.sqrt(x1 * (1.0 - x1)), 0.0)
    z2 = X1 * X1 * lnr
    w = wmin * np.where(z2 > 1e-3, np.exp(z2), 1.0 + z2 + 0.5 * z2 * z2)
    ctl = np.cos(np.pi * r[2])
    stl = np.sqrt((1.0 - ctl) * (1.0 + ctl))
    cpl = np.cos(2.0 * np.pi * r[3] - np.pi)
    spl = np.copysign(np.sqrt((1.0 - cpl) * (1.0 + cpl)), r[3] - 0.5)
    cph = np.cos(2.0 * np.pi * r[4] - np.pi)
    sph = np.copysign(np.sqrt((1.0 - cph) * (1.0 + cph)), r[4] - 0.5)
    erec = (s_p - w * w) * isq2
    le2 = 0.5 * w
    abp = np.maximum((2.0 * eg * rm - w * w + 2.0 * w * rm) * (2.0 * eg * rm - w * w - 2.0 * w * rm), 0.0)
    prec_cms = np.sqrt(abp) * isq2
    rec = (prec_cms * sint * cph, prec_cms * sint * sph, prec_cms * cost, erec)
    pl = np.sqrt((le2 - m) * (le2 + m))
    lp = (pl * stl * cpl, pl * stl * spl, pl * ctl, le2)
    lm = (-lp[0], -lp[1], -lp[2], le2)
    norme = np.sqrt(rec[0] ** 2 + rec[1] ** 2 + rec[2] ** 2) * np.sqrt(lp[0] ** 2 + lp[1] ** 2 + lp[2] ** 2)
    e_pair = sqrts - erec
    b = (-rec[0] / e_pair, -rec[1] / e_pair, -rec[2] / e_pair)
    lp, lm = _boost(lp, b), _boost(lm, b)
    rec, lp, lm = _boost_z(rec, beta), _boost_z(lp, beta), _boost_z(lm, beta)
    jac0 = x0 * dum0 * dum0
    jac1 = 2.0 * X1 * lnr * w
    jac2 = np.abs(stl)
    cross = norme * jac0 * jac1 * jac2 * bh5d_dcs(eg, Z, triplet, lp, lm, rec) * rm / sqrts
    pos = X1 > 0
    pdf = np.where(pos, cross * (xu1 - xl1) / np.exp(BH5D_CORR_INDEX * np.log(np.where(pos, X1, 1.0))), 0.0)
    return dict(lp=lp, lm=lm, rec=rec, pdf=pdf, ymax=ymax)


def bh5d_choose_triplet(rng, eg, Z, conversion_type=0):
    """The triplet flag per lane: above 4 m_e with probability 1/(Z+1) (conversion_type 0), never (1), always (2;
    Geant4 then leaves photons at or below 4 m_e unconverted, here an error)."""
    if conversion_type == 1:
        return np.zeros(np.shape(eg), bool)
    if conversion_type == 2:
        if (np.asarray(eg) <= BH5D_TR_THRESHOLD).any():
            raise ValueError("conversion_type 2 (triplet only) needs photons above 4 m_e")
        return np.ones(np.shape(eg), bool)
    if conversion_type != 0:
        raise ValueError("conversion_type must be 0, 1 or 2")
    return (eg > BH5D_TR_THRESHOLD) & (rng.random(np.shape(eg)) * (Z + 1.0) < 1.0)


def orthogonal(u):
    """CLHEP Hep3Vector::orthogonal for [n, 3] arrays."""
    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    ax, ay, az = np.abs(x), np.abs(y), np.abs(z)
    zero = np.zeros_like(x)
    a = np.stack([zero, z, -y], -1)
    b = np.stack([y, -x, zero], -1)
    c = np.stack([-z, zero, x], -1)
    return np.where((ax < ay)[:, None], np.where((ax < az)[:, None], a, b), np.where((ay < az)[:, None], c, b))


def _to_world(v3, u):
    """G4RotationMatrix(pol, dir x pol, dir) applied to v3 [n, 3], pol = dir.orthogonal().unit()."""
    pol = orthogonal(u)
    pol = pol / np.linalg.norm(pol, axis=1)[:, None]
    yv = np.cross(u, pol)
    return v3[:, :1] * pol + v3[:, 1:2] * yv + v3[:, 2:] * u


BH5D_MAX_PROPOSALS = 10 ** 9           # per call, before an error (acceptance is 1e-4 at 100 GeV and above 3e-3 to 1 GeV)


def _reject_batched(rng, n, propose, accept, batch=200_000):
    """Rejection for a loop of low acceptance: each round proposes about `batch` candidates over the open lanes
    (several per lane) and keeps each lane's first accepted one. The same distribution as one proposal per round."""
    out = None
    todo = np.arange(n)
    spent = 0
    while todo.size:
        reps = max(1, batch // todo.size)
        k = np.repeat(todo, reps)
        cand = propose(k)
        ok = accept(k, cand)
        if out is None:
            out = tuple(np.empty(n, c.dtype) for c in cand)
        lane, first = np.unique(k[ok], return_index=True)
        sel = np.flatnonzero(ok)[first]
        for o, c in zip(out, cand):
            o[lane] = c[sel]
        todo = np.setdiff1d(todo, lane, assume_unique=True)
        spent += k.size
        if spent > BH5D_MAX_PROPOSALS:
            raise RuntimeError("rejection sampling did not converge")
    return out


def sample_bh5d(rng, eg, Z, M, u=None, conversion_type=0, explowlim_cut=True):
    """G4BetheHeitler5DModel::SampleSecondaries for photons eg [n] on an element (Z, nuclear mass M [MeV]): dict of
    ke_minus, ke_plus, dir_minus, dir_plus, omc_minus, omc_plus (1 - cos to the photon), ke_recoil, dir_recoil and
    triplet."""
    eg = np.asarray(eg, float)
    n = eg.size
    if (eg <= 2.0 * (ME * ME / M + ME)).any():
        raise ValueError("photon energy at or below the nuclear conversion threshold")
    u = np.tile([0.0, 0.0, 1.0], (n, 1)) if u is None else np.asarray(u, float)
    trip = bh5d_choose_triplet(rng, eg, Z, conversion_type)
    Mn = np.full(n, float(M))

    def prop(k):
        t = bh5d_trial(rng.random((6, k.size)), eg[k], Z, Mn[k], trip[k], explowlim_cut)
        return (*t["lp"], *t["lm"], *t["rec"], t["pdf"], t["ymax"] * rng.random(k.size))

    c = _reject_batched(rng, n, prop, lambda k, c: ~(c[12] < c[13]))
    out = dict(triplet=trip)
    for name, i, mass in (("plus", 0, ME), ("minus", 4, ME), ("recoil", 8, None)):
        p3 = np.stack(c[i:i + 3], -1)
        pm = np.linalg.norm(p3, axis=1)
        mass = np.where(trip, ME, M) if mass is None else mass
        out["ke_" + name] = np.maximum(c[i + 3] - mass, 0.0)
        out["dir_" + name] = _to_world(p3 / np.where(pm > 0, pm, 1.0)[:, None], u)
        if name != "recoil":
            out["omc_" + name] = omc_of(p3)
    return out


def omc_of(p):
    """1 - cos of the angle of the momenta p [n, 3] to +z, without the cancellation: p_perp^2 / (|p| (|p| + p_z))
    forward, (|p| - p_z) / |p| backward."""
    pt2 = p[..., 0] ** 2 + p[..., 1] ** 2
    pm = np.sqrt(pt2 + p[..., 2] ** 2)
    fwd = p[..., 2] >= 0
    den = np.where(fwd, pm * (pm + p[..., 2]), pm)
    return np.where(fwd, pt2, pm - p[..., 2]) / np.where(den > 0, den, 1.0)


# --- Compton ------------------------------------------------------------------------------------------------------------

def compton_xs_atom(eg, Z):
    """G4KleinNishinaCompton::ComputeCrossSectionPerAtom [mm2]."""
    a, b, c = 20.0, 230.0, 440.0
    d1, d2, d3, d4 = 2.7965e-1, -1.8300e-1, 6.7527, -1.9798e+1
    e1, e2, e3, e4 = 1.9756e-5, -1.0205e-2, -7.3913e-2, 2.7079e-2
    f1, f2, f3, f4 = -3.9178e-7, 6.8241e-5, 6.0480e-5, 3.0274e-4
    p1 = Z * (d1 + e1 * Z + f1 * Z * Z)
    p2 = Z * (d2 + e2 * Z + f2 * Z * Z)
    p3 = Z * (d3 + e3 * Z + f3 * Z * Z)
    p4 = Z * (d4 + e4 * Z + f4 * Z * Z)
    t0 = 40e-3 if Z < 1.5 else 15e-3
    eg = np.asarray(eg, float)

    def sig(x):
        return p1 * np.log(1.0 + 2.0 * x) / x + (p2 + p3 * x + p4 * x * x) / (1.0 + a * x + b * x * x + c * x ** 3)

    xs = sig(np.maximum(eg, t0) / ME)
    low = eg < t0
    if low.any():
        s1 = sig((t0 + 1e-3) / ME)
        c1 = -t0 * (s1 - xs) / (xs * 1e-3)
        c2 = 0.150 if Z < 1.5 else 0.375 - 0.0556 * np.log(Z)
        y = np.log(np.maximum(eg, 1e-300) / t0)
        xs = np.where(low, xs * np.exp(-y * (c1 + c2 * y)), xs)
    return xs * BARN_MM2


def compton_rate_per_mm(mat, eg):
    """Compton scatters per mm of the material."""
    return sum(n * compton_xs_atom(eg, Z) for Z, A, n in _atoms(mat))


def sample_compton(rng, eg, u=None):
    """Compton final state of photons eg [n] (directions u [n, 3], default +z): dict of e_gamma (scattered photon
    energy), dir_gamma, ke_e (electron kinetic energy), dir_e."""
    eg = np.asarray(eg, float)
    n = eg.size
    e0m = eg / ME
    eps0 = 1.0 / (1.0 + 2.0 * e0m)
    eps0sq = eps0 * eps0
    al1 = -np.log(eps0)
    al2 = al1 + 0.5 * (1.0 - eps0sq)

    def prop(k):
        r0, r1, r2 = rng.random(k.size), rng.random(k.size), rng.random(k.size)
        first = al1[k] > al2[k] * r0
        eps = np.where(first, np.exp(-al1[k] * r1), np.sqrt(eps0sq[k] + (1.0 - eps0sq[k]) * r1))
        return eps, r2

    def acc(k, c):
        eps, r2 = c
        onecost = (1.0 - eps) / (eps * e0m[k])
        sint2 = onecost * (2.0 - onecost)
        return 1.0 - eps * sint2 / (1.0 + eps * eps) >= r2

    eps, _ = S._reject(rng, n, prop, acc)
    omc = (1.0 - eps) / (eps * e0m)
    cost = 1.0 - omc
    u = np.tile([0.0, 0.0, 1.0], (n, 1)) if u is None else np.asarray(u, float)
    dg = S.direction(cost, 2.0 * np.pi * rng.random(n), u, omc)
    e1 = eps * eg
    pe = eg[:, None] * u - e1[:, None] * dg
    de = pe / np.linalg.norm(pe, axis=1)[:, None]
    return dict(e_gamma=e1, dir_gamma=dg, ke_e=eg - e1, dir_e=de)
