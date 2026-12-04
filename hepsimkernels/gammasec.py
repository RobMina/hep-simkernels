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

Option 4 (the tracker region of ShieldingM with useEmOption4InTracker) uses G4BetheHeitler5D for conversion, whose
energy sharing is the same Bethe-Heitler DCS and whose lepton angles differ from Tsai's at the 1/E level; it is not
here (a choice for the caller, recorded as an approximation of the fast simulation).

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


def sample_conv(rng, mat, eg, u=None):
    """Conversion final state of photons of energy eg [n] (directions u [n, 3], default +z): dict of ke_minus,
    ke_plus, dir_minus, dir_plus, omc_minus, omc_plus (1 - cos of each lepton's angle) and Z."""
    eg = np.asarray(eg, float)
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
    u = np.tile([0.0, 0.0, 1.0], (n, 1)) if u is None else np.asarray(u, float)
    phi = 2.0 * np.pi * rng.random(n)
    (cm, wm), (cp, wp) = tsai_angle(rng, ke_m), tsai_angle(rng, ke_p)
    dm = S.direction(cm, phi, u, wm)
    dp = S.direction(cp, phi + np.pi, u, wp)
    return dict(ke_minus=ke_m, ke_plus=ke_p, dir_minus=dm, dir_plus=dp, omc_minus=wm, omc_plus=wp, Z=zs[iz])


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
