"""Muon stopping-power corrections of Geant4's G4MuBetheBlochModel (11.3.2), the muIoni model above 200 keV.

G4MuBetheBlochModel::ComputeDEDXPerVolume adds to eloss.dedx_restricted's Bethe bracket (Sternheimer density effect
included there)

  * the shell correction, -2 G4EmCorrections::ShellCorrection (K and L shells from Khandelwal's tables, M, N and outer
    shells scaled from the L-shell function; per element, weighted by atom fraction / Z): shell(mat, p);
  * the high-order corrections, G4EmCorrections::HighOrderCorrections: 2 (Barkas + Bloch) + Mott, with Barkas (Ashley,
    Ritchie, Brandt; Z^3, odd in the charge) barkas(mat, p), Bloch -y^2 sum 1/(j (j^2 + y^2)) with y = alpha q / beta,
    and Mott pi alpha beta q (odd in the charge);
  * Kokoulin's radiative correction for kinetic energies above 250 MeV and cuts above 100 keV: alpha / (2 pi) x the
    8-point Gauss integral over ln(T') from 100 keV to the cut of (1 - beta^2 T'/Tmax + T'^2 / (2 E^2)) a1 (a3 - a1),
    a1 = ln(1 + 2 T'/m_e), a3 = ln(4 E (E - T') / M^2): kokoulin(p, cut).

The delta-ray cross section and spectrum above the cut carry the same radiative factor (1 + alpha / (2 pi) a1 (a3 -
a1)) for T' above 100 keV (ComputeCrossSectionPerElectron, SampleSecondaries): delta_rate_correction and
delta_weight.

The shell and Barkas terms depend on the material and on beta only: table(mat) tabulates them once per material on
TABLE_POINTS points uniform in ln(beta gamma) (TABLE_LBG), and bracket() interpolates linearly (the K- and L-shell
functions are themselves bilinear interpolations, so the table adds nothing above 1e-6 of the Bethe bracket); outside
the range the end values hold, the shell term falling as 1 / (beta gamma)^2 above it. bracket(mat, p, cut, charge) is
the whole correction in units of the Bethe bracket (multiply by 2 pi r_e^2 m_e c^2 n_e / beta^2 for MeV/mm); charge
None leaves out the charge-odd terms (Barkas, Mott): the mean of mu+ and mu-.

shell_exact and barkas_exact evaluate Geant4's functions directly (per element) for the tests. Tables:
g4emcorr_data. Units: MeV, mm; p in MeV/c.
"""
from functools import lru_cache

import numpy as np

from . import g4emcorr_data as D
from .eloss import ME, MMU, ALPHA
from .materials import ELEMENTS

ALPHA2 = ALPHA * ALPHA
ALPHA_PRIME = ALPHA / (2 * np.pi)
RAD_LIMIT_T = 250.0           # MeV: Kokoulin correction above this muon kinetic energy (limitRadCorrection)
RAD_LIMIT_CUT = 0.1           # MeV: and for energy transfers above this (limitKinEnergy)
XGI = np.array([0.0199, 0.1017, 0.2372, 0.4083, 0.5917, 0.7628, 0.8983, 0.9801])
WGI = np.array([0.0506, 0.1112, 0.1569, 0.1813, 0.1813, 0.1569, 0.1112, 0.0506])

TABLE_LBG = (np.log(0.03), np.log(3.0e4))   # ln(beta gamma) range of the shell and Barkas tables
TABLE_POINTS = 1201

THE_K = np.array([0.64, 0.65, 0.66, 0.68, 0.70, 0.72, 0.74, 0.75, 0.76, 0.78,
                  0.80, 0.82, 0.84, 0.85, 0.86, 0.88, 0.90, 0.92, 0.94, 0.95])
THE_L = np.array([0.24, 0.26, 0.28, 0.30, 0.32, 0.34, 0.35, 0.36, 0.38, 0.40,
                  0.42, 0.44, 0.45, 0.46, 0.48, 0.50, 0.52, 0.54, 0.55, 0.56,
                  0.58, 0.60, 0.62, 0.64, 0.65, 0.66])
HM = np.array([12.0, 12.0, 12.0, 12.0, 11.9, 11.7, 11.5, 11.2, 10.8, 10.4,
               10.0, 9.51, 8.97, 8.52, 8.03, 7.46, 6.95, 6.53, 6.18, 5.87,
               5.61, 5.39, 5.19, 5.01, 4.86, 4.72, 4.62, 4.53, 4.44, 4.38,
               4.32, 4.26, 4.20, 4.15, 4.1, 4.04, 4.00, 3.95, 3.93, 3.91,
               3.90, 3.89, 3.89, 3.88, 3.88, 3.88, 3.88, 3.88, 3.89, 3.89,
               3.90, 3.92, 3.93])
HN = np.array([75.5, 61.9, 52.2, 45.1, 39.6, 35.4, 31.9, 29.1, 27.2, 25.8,
               24.5, 23.6, 22.7, 22.0, 21.4, 20.9, 20.5, 20.2, 19.9, 19.7,
               19.5, 19.3, 19.2, 19.1, 18.4, 18.8, 18.7, 18.6, 18.5, 18.4,
               18.2])
ETA = np.array(D.Eta)
N_ETA_K, N_ETA_L = 29, 28
UK, VK, UL = np.array(D.UK), np.array(D.VK), np.array(D.UL)
ZD = np.array(D.ZD)
BARKAS_W, BARKAS_V = np.array(D.fTable)[:, 0], np.array(D.fTable)[:, 1]
BARKAS_WMAX = 10.0


def _tables():
    """CK [20, 29], CL [26, 28], ZK [20], VL [26] as G4EmCorrections::Initialise builds them."""
    bk1, bk2 = np.array(D.bk1), np.array(D.bk2)
    bls = [np.array(D.bls1), np.array(D.bls2), np.array(D.bls3)]
    bll = [np.array(D.bll1), np.array(D.bll2), np.array(D.bll3)]
    SK, TK, SL, TL = (np.array(v) for v in (D.SK, D.TK, D.SL, D.TL))
    CK, CL = np.zeros((20, N_ETA_K)), np.zeros((26, N_ETA_L))
    ZK, VL = np.zeros(20), np.zeros(26)
    for i in range(N_ETA_K):
        et = ETA[i]
        lg = np.log(et)
        for j in range(20):
            b = bk2[i][10 - j] if j < 10 else bk1[i][20 - j]
            CK[j, i] = SK[j] * lg + TK[j] - b
            if i == N_ETA_K - 1:
                ZK[j] = et * (et * et * CK[j, i] - et * UK[j] - VK[j])
        if i < N_ETA_L:
            for j in range(26):
                if j < 8:
                    bs, b = bls[2][i][8 - j], bll[2][i][8 - j]
                elif j < 17:
                    bs, b = bls[1][i][17 - j], bll[1][i][17 - j]
                else:
                    bs, b = bls[0][i][26 - j], bll[0][i][26 - j]
                CL[j, i] = SL[j] * lg + TL[j] - bs - 3.0 * b
                if i == N_ETA_L - 1:
                    VL[j] = et * (et * CL[j, i] - UL[j])
    return CK, CL, ZK, VL


CK, CL, ZK, VL = _tables()


def _index(x, y, n):
    """G4EmCorrections::Index: the largest i <= n - 2 with y[i] <= x (0 below y[0]); x an array."""
    return np.clip(np.searchsorted(y[:n], x, side="right") - 1, 0, n - 2)


def _lin(x, x1, x2, y1, y2):
    return y1 + (y2 - y1) * (x - x1) / (x2 - x1)


def _shell_fn(tet, eta, the, C, n_eta, asym):
    """G4EmCorrections::KShell / LShell for one theta and an array of eta."""
    eta = np.asarray(eta, float)
    n = len(the)
    if tet < the[0]:
        x, it = the[0], 0
    elif tet > the[-1]:
        x, it = the[-1], n - 2
    else:
        x, it = tet, int(_index(np.array([tet]), the, n)[0])
    t1, t2 = the[it], the[it + 1]
    out = np.empty_like(eta)
    big = eta >= ETA[n_eta - 1]
    if big.any():
        e = eta[big]
        out[big] = asym(x, t1, t2, it, e)
    small = ~big
    if small.any():
        y = np.maximum(eta[small], ETA[0])
        ie = _index(y, ETA, n_eta)
        y1, y2 = ETA[ie], ETA[ie + 1]
        z11, z21, z12, z22 = C[it, ie], C[it + 1, ie], C[it, ie + 1], C[it + 1, ie + 1]
        out[small] = (z11 * (t2 - x) * (y2 - y) + z22 * (x - t1) * (y - y1) + z12 * (t2 - x) * (y - y1)
                      + z21 * (x - t1) * (y2 - y)) / ((t2 - t1) * (y2 - y1))
    return out


def k_shell(tet, eta):
    def asym(x, t1, t2, it, e):
        return (_lin(x, t1, t2, UK[it], UK[it + 1]) + _lin(x, t1, t2, VK[it], VK[it + 1]) / e
                + _lin(x, t1, t2, ZK[it], ZK[it + 1]) / (e * e)) / e
    return _shell_fn(tet, eta, THE_K, CK, N_ETA_K, asym)


def l_shell(tet, eta):
    def asym(x, t1, t2, it, e):
        return (_lin(x, t1, t2, UL[it], UL[it + 1]) + _lin(x, t1, t2, VL[it], VL[it + 1]) / e) / e
    return _shell_fn(tet, eta, THE_L, CL, N_ETA_L, asym)


def _electrons(iz, shell):
    return D.SHELL_ELECTRONS[D.SHELL_INDEX[iz] + shell]


def _atoms(mat):
    """(Z, iz, atom fraction) per element of mat (mass fractions -> atom fractions with the element A)."""
    zs, ns = [], []
    for e, w in mat.fractions.items():
        z, a = ELEMENTS[e][0], ELEMENTS[e][1]
        zs.append(float(z))
        ns.append(w / a)
    ns = np.array(ns) / np.sum(ns)
    return [(z, int(round(z)), n) for z, n in zip(zs, ns)]


def _beta2(p, mass=MMU):
    p = np.asarray(p, float)
    return p * p / (p * p + mass * mass)


def shell_exact(mat, p, mass=MMU):
    """G4EmCorrections::ShellCorrection of mat at |p| (array): sum over elements of atom fraction x (K + L + outer
    shell terms) / Z."""
    ba2 = _beta2(p, mass) / ALPHA2
    term = np.zeros_like(ba2)
    for Z, iz, frac in _atoms(mat):
        Z2, f = (Z - 0.3) ** 2, 1.0
        if iz == 1:
            f, Z2 = 0.5, 1.0
        eta = ba2 / Z2
        tet = np.interp(Z, D.xzk, D.yzk) if iz > 11 else Z2 * (1.0 + Z2 * 0.25 * ALPHA2)
        res = f * k_shell(tet, eta)
        if iz > 2:
            zeff = Z - (ZD[iz] if iz < 10 else ZD[10])
            Z2 = zeff * zeff
            eta = ba2 / Z2
            tet = np.interp(Z, D.xzl, D.yzl)
            f = 0.125
            ntot = D.NSHELLS[iz]
            nmax = min(4, ntot)
            norm = eshell = 0.0
            for j in range(1, nmax):
                ne = _electrons(iz, j)
                if iz <= 15:
                    tet = 0.25 * Z2 * (1.0 + 5 * Z2 * ALPHA2 / 16.) if j < 3 else 0.25 * Z2 * (1.0 + Z2 * ALPHA2 / 16.)
                norm += ne
                eshell += tet * ne
                res = res + f * ne * l_shell(tet, eta)
            if ntot > nmax:
                eshell /= norm if norm > 0 else 1.0
                if iz < 28:
                    res = res + f * (iz - 10) * l_shell(eshell, HM[iz - 11] * eta)
                elif iz < 63:
                    res = res + f * 18 * l_shell(eshell, HM[iz - 11] * eta)
                else:
                    res = res + f * 18 * l_shell(eshell, HM[52] * eta)
                if iz > 32:
                    if iz < 60:
                        res = res + f * (iz - 28) * l_shell(eshell, HN[iz - 33] * eta)
                    elif iz < 63:
                        res = res + 4 * l_shell(eshell, HN[iz - 33] * eta)
                    else:
                        res = res + 4 * l_shell(eshell, HN[30] * eta)
                    if iz > 60:
                        res = res + f * (iz - 60) * l_shell(eshell, 150 * eta)
        term = term + res * frac / Z
    return term


def barkas_exact(mat, p, mass=MMU):
    """G4EmCorrections::BarkasCorrection of mat at |p| (array) for unit positive charge (odd in the charge)."""
    b2 = _beta2(p, mass)
    beta = np.sqrt(b2)
    ba2 = b2 / ALPHA2
    term = np.zeros_like(ba2)
    for Z, iz, frac in _atoms(mat):
        if iz == 47:
            term = term + frac * 0.006812 * beta ** -0.9
        elif iz >= 64:
            term = term + frac * 0.002833 * beta ** -1.2
        else:
            X = ba2 / Z
            if iz == 1:
                b = 0.6 if mat.name == "G4_lH2" else 1.8
            elif iz == 2:
                b = 0.6
            elif iz <= 10:
                b = 1.8
            elif iz <= 17:
                b = 1.4
            elif iz == 18:
                b = 1.8
            elif iz <= 25:
                b = 1.4
            elif iz <= 50:
                b = 1.35
            else:
                b = 1.3
            W = b / np.sqrt(X)
            val = np.interp(W, BARKAS_W, BARKAS_V)
            val = np.where(W > BARKAS_WMAX, val * BARKAS_WMAX / W, val)
            term = term + val * frac / (np.sqrt(Z * X) * X)
    return 1.29 * term


def bloch(p, charge2=1.0, mass=MMU):
    """G4EmCorrections::BlochCorrection: -y^2 (1 / (1 + y^2) + sum_{j>=2} 1 / (j (j^2 + y^2))), y^2 = q^2 alpha^2 /
    beta^2, summed until a term is below 1 % of the sum (included)."""
    y2 = charge2 * ALPHA2 / _beta2(p, mass)
    term = 1.0 / (1.0 + y2)
    go = np.ones_like(y2, bool)
    for j in range(2, 200):
        if not go.any():
            break
        d = 1.0 / (j * (j * j + y2))
        term = np.where(go, term + d, term)
        go = go & (d > 0.01 * term)
    return -y2 * term


def mott(p, mass=MMU):
    """G4EmCorrections::MottCorrection for unit positive charge: pi alpha beta (odd in the charge)."""
    return np.pi * ALPHA * np.sqrt(_beta2(p, mass))


def kokoulin(p, cut, mass=MMU):
    """Kokoulin's radiative correction to the restricted dE/dx below `cut` [MeV] (already min(cut, Tmax)), in units
    of the Bethe bracket; zero for kinetic energies up to RAD_LIMIT_T or cuts up to RAD_LIMIT_CUT."""
    p = np.asarray(p, float)
    e = np.sqrt(p * p + mass * mass)
    t = e - mass
    b2 = p * p / (e * e)
    ratio = ME / mass
    bg2 = (p / mass) ** 2
    tmax = 2 * ME * bg2 / (1 + 2 * (e / mass) * ratio + ratio * ratio)
    cut = np.broadcast_to(np.asarray(cut, float), p.shape)
    on = (cut > RAD_LIMIT_CUT) & (t > RAD_LIMIT_T)
    lstep = np.log(np.where(on, cut, 2 * RAD_LIMIT_CUT)) - np.log(RAD_LIMIT_CUT)
    ftot2 = 0.5 / (e * e)
    dl = np.zeros_like(p)
    for x, w in zip(XGI, WGI):
        ep = np.exp(np.log(RAD_LIMIT_CUT) + x * lstep)
        a1 = np.log(1.0 + 2.0 * ep / ME)
        a3 = np.log(4.0 * e * (e - ep) / (mass * mass))
        dl = dl + w * (1.0 - b2 * ep / tmax + ep * ep * ftot2) * a1 * (a3 - a1)
    return np.where(on, dl * lstep * ALPHA_PRIME, 0.0)


@lru_cache(maxsize=None)
def _table(key):
    mat = _TABLE_MATS[key]
    lbg = np.linspace(TABLE_LBG[0], TABLE_LBG[1], TABLE_POINTS)
    p = np.exp(lbg) * MMU
    return lbg, -2.0 * shell_exact(mat, p), 2.0 * barkas_exact(mat, p)


_TABLE_MATS = {}


def table(mat):
    """(ln(beta gamma) grid, -2 x shell correction, 2 x Barkas correction for unit charge) of mat on TABLE_POINTS
    points over TABLE_LBG (cached per material constants)."""
    key = (mat.name, mat.rho, mat.I_eV, tuple(sorted(mat.fractions.items())))
    _TABLE_MATS[key] = mat
    return _table(key)


def _interp(lbg, grid, values, fall):
    v = np.interp(lbg, grid, values)
    if fall:   # the shell term above the grid: 1 / (beta gamma)^2
        v = np.where(lbg > grid[-1], values[-1] * np.exp(2 * (grid[-1] - lbg)), v)
    return v


def bracket(mat, p, cut, charge=None, mass=MMU):
    """The G4MuBetheBlochModel corrections in units of the Bethe bracket at |p| (array) with the delta cut `cut`
    [MeV] (min(cut, Tmax) is taken here): -2 shell + 2 Bloch + Kokoulin, plus charge x (2 Barkas + Mott) when charge
    (scalar or array, units of e) is given."""
    p = np.maximum(np.asarray(p, float), 1e-3)
    lbg = np.log(p / mass)
    grid, sh, bk = table(mat)
    e = np.sqrt(p * p + mass * mass)
    ratio = ME / mass
    tmax = 2 * ME * (p / mass) ** 2 / (1 + 2 * (e / mass) * ratio + ratio * ratio)
    out = _interp(lbg, grid, sh, True) + 2.0 * bloch(p, 1.0, mass) + kokoulin(p, np.minimum(cut, tmax), mass)
    if charge is not None:
        out = out + np.asarray(charge, float) * (_interp(lbg, grid, bk, False) + mott(p, mass))
    return out


def delta_rate_correction(p, tcut, mass=MMU):
    """Kokoulin's correction to the delta-ray rate integral above tcut (the bracket of eloss.delta_rate_per_mm, units
    1/MeV): alpha / (2 pi) x the 8-point Gauss integral over ln(T') from max(tcut, 100 keV) to Tmax of (1/T' -
    beta^2/Tmax + T'/(2 E^2)) a1 (a3 - a1); zero up to RAD_LIMIT_T or where Tmax <= 100 keV."""
    p = np.asarray(p, float)
    e = np.sqrt(p * p + mass * mass)
    t = e - mass
    b2 = p * p / (e * e)
    ratio = ME / mass
    tmax = 2 * ME * (p / mass) ** 2 / (1 + 2 * (e / mass) * ratio + ratio * ratio)
    tcut = np.broadcast_to(np.asarray(tcut, float), p.shape)
    on = (tmax > RAD_LIMIT_CUT) & (t > RAD_LIMIT_T) & (tcut < tmax)
    lmin = np.log(np.maximum(tcut, RAD_LIMIT_CUT))
    lstep = np.where(on, np.log(np.where(on, tmax, 1.0)) - lmin, 0.0)
    dc = np.zeros_like(p)
    for x, w in zip(XGI, WGI):
        ep = np.exp(lmin + x * lstep)
        a1 = np.log(1.0 + 2.0 * ep / ME)
        a3 = np.log(np.maximum(4.0 * e * (e - ep) / (mass * mass), 1e-300))
        dc = dc + w * (1.0 / ep - b2 / tmax + 0.5 * ep / (e * e)) * a1 * (a3 - a1)
    return np.where(on, dc * lstep * ALPHA_PRIME, 0.0)


def delta_weight(T, e, tmax, mass=MMU):
    """(radiative factor of the delta spectrum at transfer T, majorant): (1 + alpha / (2 pi) a1 (a3 - a1)) for T
    above 100 keV when the muon is above RAD_LIMIT_T and Tmax above 100 keV, else 1; the majorant 1 + alpha / (2 pi)
    ln(2 E / M)^2 (G4MuBetheBlochModel::SampleSecondaries)."""
    on = (tmax > RAD_LIMIT_CUT) & (e - mass > RAD_LIMIT_T)
    a1 = np.log(1.0 + 2.0 * T / ME)
    a3 = np.log(np.maximum(4.0 * e * (e - T) / (mass * mass), 1e-300))
    f = np.where(on & (T > RAD_LIMIT_CUT), 1.0 + ALPHA_PRIME * a1 * (a3 - a1), 1.0)
    g = np.where(on, 1.0 + ALPHA_PRIME * np.log(2.0 * e / mass) ** 2, 1.0)
    return f, g
