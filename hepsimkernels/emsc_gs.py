"""Geant4 11.3.2's Goudsmit-Saunderson msc step of EM option 4 below MSC_ENERGY_LIMIT, for the slab stepper (eslab).

Option 4 runs G4GoudsmitSaundersonMscModel with error-free stepping (fUseSafetyPlus, skin 3, range factor 0.08) and
the accurate energy-loss correction and displacement (gIsUseAccurate). This module follows ComputeTruePathLengthLimit
and SampleMSC step by step:

* params: GetTransportMeanFreePath at T (screening A, elastic mean free path lambda_0, the screened-Rutherford first
  transport coefficient G1 and lambda_1 = lambda_0 / G1, the Mott factors mcToQ1 and mcToG2PerG1 of the material);
* step_limit: the step mode of a track at the pre-step point, from its isotropic safety (distance to the nearer face,
  0 on a face) and the true step of the other processes (phys):
    - trapped (gIsOptimizationOn): range (1.20 - Z_eff (1.62e-2 - 9.22e-5 Z_eff)) below the safety: the track cannot
      leave, msc does not limit the step, the angle is sampled after it and there is no displacement;
    - single scattering: within skin = 3 lambda_0 of a face (or phys shorter than the skin): an elastic collision
      after an exponential path of mean lambda_0, if that is shorter than phys; the step is straight;
    - msc: t = min(phys, 0.08 range, safety, lambda_1 / 2), everything sampled at the step limit (sample_msc), so
      the step ends inside the safety sphere;
* sample_msc: SampleMSC, the angles of two half steps at the effective energy and step length of the accurate
  energy-loss correction and Kawrakow's position formula; the result in the frame of the direction (Geant4 rotates
  it to the post-step direction);
* geom_length: ComputeGeomPathLength (the trapped steps' straight distance);
* true_length: ComputeTrueStepLength, the true length of a step that a face cut short;
* scatters: G4VMultipleScattering::AlongStepDoIt samples no scattering on a step of at most GEOM_MIN or one that
  reaches the range (the last step).

The angles of a half step are those of Geant4's GS tables only in distribution: Geant4 samples the exact GS
distribution of the Mott-corrected screened Rutherford cross section over 0.5 lambda_n collisions; here the same
transport is sampled with the class-II scheme of emsc on that cross section (hard collisions above u_c one by one,
at least HARD_PER_HALF_STEP per half step on average, so that a half step of few collisions is sampled collision by
collision, and the soft rest in one exponential deflection). Trapped tracks, which cannot leave, take the soft
sampler alone (u_c = 2). Energies in MeV, lengths in mm.
"""
from typing import NamedTuple

import numpy as np

from . import ebrem, emsc
from .eloss import ME

SKIN = 3.0                    # option 4 MscSkin: single scattering within SKIN lambda_0 of a boundary
RANGE_FACTOR = 0.08           # option 4 MscRangeFactor (e+-)
LAMBDA1_FRACTION = 0.5        # fUseSafetyPlus: t <= lambda_1 / 2
ISOTROPIC_HALF_QN1 = 7.0      # SampleMSC: isotropic half-step angles above 0.5 Qn1 = 7
LAMBDAN_MIN = 1e-12           # SampleMSC: no scattering at or below lambda_n = 1e-12
HARD_PER_HALF_STEP = 4.0      # class-II half step: hard collisions every min(C1 lambda_1, s / HARD_PER_HALF_STEP)
U_ZERO = 1e-12                # a half step with no hard collision and a soft u at most this did not scatter
EF_ENERGY_MIN = 1e-5          # MeV: GetTransportMeanFreePath floor of 10 eV
DTRL = 0.05                   # G4VMscModel dtrl
TLIMIT_MIN2 = 1e-6            # mm: tlimitminfix2 (1 nm)
TAUSMALL = 1e-16
TAULIM = 1e-6
GEOM_MIN = 0.05e-6            # mm: G4VMultipleScattering geomMin

MODE_TRAPPED, MODE_SINGLE, MODE_MSC = 0, 1, 2


class Params(NamedTuple):
    A: np.ndarray        # screening parameter (in (1 - cos) / 2)
    lam0: np.ndarray     # elastic mean free path [mm]
    G1: np.ndarray       # first transport coefficient of the screened Rutherford DCS
    lam1: np.ndarray     # lambda_0 / G1 [mm]
    q1: np.ndarray       # mcToQ1
    g2: np.ndarray       # mcToG2PerG1


def params(mat, T, tcut, positron=False, pcut=None):
    """GetTransportMeanFreePath at kinetic energies T (Mott correction on): Params per T."""
    T = np.maximum(np.atleast_1d(np.asarray(T, float)), EF_ENERGY_MIN)
    A, s0, i, w = emsc.gs_params(mat, T, tcut, positron, pcut)
    _, q1, g2 = emsc.gs_mott_factors(mat, positron)
    j = np.minimum(i + 1, emsc.GS_NUM_EKIN - 1)
    G1 = 2.0 * A * ((1.0 + A) * np.log1p(1.0 / A) - 1.0)
    lam0 = 1.0 / s0
    return Params(A, lam0, G1, lam0 / G1, q1[i] + w * (q1[j] - q1[i]), g2[i] + w * (g2[j] - g2[i]))


def distance_factor(mat):
    """The optimisation's range factor 1.20 - Z_eff (1.62e-2 - 9.22e-5 Z_eff) (Z_eff atom-weighted)."""
    z = emsc.moliere(mat)[2]
    return 1.20 - z * (1.62e-2 - 9.22e-5 * z)


class Step(NamedTuple):
    mode: np.ndarray     # MODE_TRAPPED, MODE_SINGLE or MODE_MSC
    t: np.ndarray        # the true step msc proposes (phys where msc does not limit it)
    single: np.ndarray   # a single elastic collision at the step end (single-scattering mode, sslimit < phys)
    lam1: np.ndarray     # lambda_1 at the pre-step energy


def step_limit(rng, mat, T, phys, rng_mm, safety, tcut, positron=False, pcut=None):
    """ComputeTruePathLengthLimit (fUseSafetyPlus with the optimisation) for tracks at kinetic energies T with the
    true step phys of the other processes, range rng_mm and isotropic pre-step safety (0 on a face). Draws one
    exponential per track."""
    T = np.atleast_1d(np.asarray(T, float))
    p = params(mat, T, tcut, positron, pcut)
    trapped = rng_mm * distance_factor(mat) < safety
    skin = SKIN * p.lam0
    ss = ~trapped & ((safety < skin) | (phys < skin))
    sslimit = rng.exponential(1.0, T.size) * p.lam0
    single = ss & (sslimit < phys)
    tmsc = np.minimum(np.minimum(phys, RANGE_FACTOR * rng_mm), np.minimum(safety, LAMBDA1_FRACTION * p.lam1))
    mode = np.where(trapped, MODE_TRAPPED, np.where(ss, MODE_SINGLE, MODE_MSC))
    t = np.where(single, sslimit, np.where(mode == MODE_MSC, tmsc, phys))
    return Step(mode, t, single, p.lam1)


def sample_single(rng, mat, T, tcut, positron=False, pcut=None):
    """u = 1 - cos(theta) of one elastic collision at T (G4GoudsmitSaundersonTable::SingleScattering: screened
    Rutherford with the Mott rejection, redrawn until accepted)."""
    T = np.atleast_1d(np.asarray(T, float))
    u = np.zeros(T.size)
    todo = np.arange(T.size)
    for _ in range(1000):
        if todo.size == 0:
            break
        ut, acc = emsc.sample_hard(rng, mat, T[todo], 0.0, tcut, positron, pcut)
        u[todo] = ut                  # Geant4 keeps the last draw after the 1000th rejection
        todo = todo[~acc]
    return u


def _u_of(d):
    """1 - cos(theta) of unit vectors d about +z without cancellation."""
    s2 = d[:, 0] ** 2 + d[:, 1] ** 2
    return np.where(d[:, 2] > 0, s2 / (1.0 + np.abs(d[:, 2])), 1.0 - d[:, 2])


def sample_half_step(rng, mat, T, s, tcut, positron=False, pcut=None, soft_only=None):
    """u = 1 - cos(theta) after a path s [mm] at fixed T, class II on the GS cross section: hard collisions every
    min(C1 lambda_1, s / HARD_PER_HALF_STEP) on average, one by one (Mott rejection), the soft rest one exponential
    deflection. soft_only (bool per track): u_c = 2, the soft sampler alone."""
    T = np.atleast_1d(np.asarray(T, float))
    s = np.broadcast_to(np.asarray(s, float), T.shape)
    with np.errstate(divide="ignore"):
        hp = np.where(s > 0, s / HARD_PER_HALF_STEP, np.inf)
    uc = emsc.u_cut(mat, T, tcut, positron, hp, pcut)
    if soft_only is not None:
        uc = np.where(soft_only, emsc.U_MAX, uc)
    u = emsc.sample_soft(rng, mat, T, s, uc, tcut, positron, pcut)
    d = np.tile([0.0, 0.0, 1.0], (T.size, 1))
    d = emsc.deflect(rng, d, u)
    rate = np.where(uc < emsc.U_MAX, emsc.hard_xsec(mat, T, uc, tcut, positron, pcut), 0.0)
    k = rng.poisson(rate * s)
    nacc = np.zeros(T.size, int)
    for j in range(int(k.max()) if k.size else 0):
        sel = np.flatnonzero(k > j)
        uh, acc = emsc.sample_hard(rng, mat, T[sel], uc[sel], tcut, positron, pcut)
        hit = sel[acc]
        if hit.size:
            d[hit] = emsc.deflect(rng, d[hit], uh[acc])
            nacc[hit] += 1
    return np.where((nacc == 0) & (u <= U_ZERO), 0.0, _u_of(d))


class Msc(NamedTuple):
    direction: np.ndarray     # (n, 3) new direction in the frame of the old one
    displacement: np.ndarray  # (n, 3) lateral displacement (x, y, z - zpath) in that frame
    zpath: np.ndarray         # straight transport distance along the old direction


def sample_msc(rng, mat, T, t, rng_mm, energy_of, tcut, positron=False, pcut=None, displace=None):
    """SampleMSC (gIsUseAccurate) for steps of true length t from kinetic energies T with range rng_mm; energy_of
    is the inverse of the range table. displace (bool per track, default all): the accurate displacement and
    zpath = min(|r|, t); elsewhere (trapped tracks) no displacement, zpath = geom_length, and the soft sampler alone."""
    T = np.atleast_1d(np.asarray(T, float))
    n = T.size
    t = np.broadcast_to(np.asarray(t, float), (n,)).copy()
    disp_on = np.ones(n, bool) if displace is None else np.asarray(displace, bool)
    e1 = np.where(t < rng_mm, energy_of(np.maximum(rng_mm - t, 0.0)), 0.0)
    eloss = np.maximum(T - e1, 0.0)
    Tm = T - 0.5 * eloss
    tau = Tm / ME
    tau2 = tau * tau
    eps0 = eloss / T
    epsm = eloss / Tm
    efe = Tm * (1.0 - epsm * epsm * (6.0 + 10.0 * tau + 5.0 * tau2) / (24.0 * tau2 + 48.0 * tau + 72.0))
    f = epsm / ((tau + 1.0) * (tau + 2.0))
    efs = t * (1.0 - 0.166666 * (4.0 + tau * (6.0 + tau * (7.0 + tau * (4.0 + tau)))) * f * f)
    p = params(mat, efe, tcut, positron, pcut)
    lamn = np.where(p.lam0 > 0, efs / p.lam0, 0.0)
    scat = lamn > LAMBDAN_MIN
    qn1 = lamn * p.G1
    iso = 0.5 * qn1 > ISOTROPIC_HALF_QN1
    u1 = np.zeros(n)
    u2 = np.zeros(n)
    m = np.flatnonzero(scat & ~iso)
    if m.size:
        so = ~disp_on[m]
        u1[m] = sample_half_step(rng, mat, efe[m], 0.5 * efs[m], tcut, positron, pcut, so)
        u2[m] = sample_half_step(rng, mat, efe[m], 0.5 * efs[m], tcut, positron, pcut, so)
    m = np.flatnonzero(scat & iso)
    if m.size:
        u1[m] = 2.0 * rng.random(m.size)
        u2[m] = 2.0 * rng.random(m.size)
    scat &= (u1 > 0) | (u2 > 0)                       # cosTheta1 + cosTheta2 == 2: no scattering
    c1, c2 = 1.0 - u1, 1.0 - u2
    s1 = np.sqrt(np.clip(u1 * (2.0 - u1), 0.0, None))
    s2 = np.sqrt(np.clip(u2 * (2.0 - u2), 0.0, None))
    ph1 = 2 * np.pi * rng.random(n)
    ph2 = 2 * np.pi * rng.random(n)
    cp1, sp1, cp2, sp2 = np.cos(ph1), np.sin(ph1), np.cos(ph2), np.sin(ph2)
    us2, vs2 = s2 * cp2, s2 * sp2
    u2p = c1 * us2 + s1 * c2
    uss = u2p * cp1 - vs2 * sp1
    vss = u2p * sp1 + vs2 * cp1
    wss = c1 * c2 - s1 * us2
    direction = np.stack([uss, vss, wss], axis=1)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    # accurate displacement (Kawrakow)
    q = qn1 * p.q1
    par = np.where(q < 0.7, 1.0, np.where(q < 7.0, -0.031376 * q + 1.01356, 0.79))
    A = p.A
    loga = np.log1p(1.0 / A)
    gamma = 6.0 * A * (1.0 + A) * (loga * (1.0 + 2.0 * A) - 2.0) / p.G1 * p.g2
    eta = np.sqrt(rng.random(n))
    eta1 = 0.5 * (1.0 - eta)
    delta = 0.9082483 - (0.1020621 - 0.0263747 * gamma) * q
    temp1 = 2.0 + tau
    temp = (2.0 + tau * temp1) / ((tau + 1.0) * temp1) - (tau + 1.0) / ((tau + 2.0) * (loga * (1.0 + A) - 1.0))
    temp = temp * epsm
    temp1 = 1.0 - temp
    delta = delta + 0.40824829 * (eps0 * (tau + 1.0) / ((tau + 2.0) * (loga * (1.0 + A) - 1.0)
                                                         * (loga * (1.0 + 2.0 * A) - 2.0)) - 0.25 * temp * temp)
    b = eta * delta
    c = eta * (1.0 - delta)
    w1v2 = c1 * vs2
    ut = b * s1 * cp1 + c * (cp1 * us2 - sp1 * w1v2) + eta1 * uss * temp1
    vt = b * s1 * sp1 + c * (sp1 * us2 + cp1 * w1v2) + eta1 * vss * temp1
    wt = eta1 * (1.0 + temp) + b * c1 + c * c2 + eta1 * wss * temp1
    xyz = np.stack([ut, vt, wt], axis=1) * (par * t)[:, None]
    zpath = np.minimum(np.linalg.norm(xyz, axis=1), t)
    disp = xyz - np.stack([np.zeros(n), np.zeros(n), zpath], axis=1)
    on = scat & disp_on
    zpath = np.where(on, zpath, t)
    disp = np.where(on[:, None], disp, 0.0)
    direction = np.where(scat[:, None], direction, np.array([0.0, 0.0, 1.0]))
    return Msc(direction, disp, zpath)


def geom_length(mat, T, t, rng_mm, lam1, energy_of, tcut, positron=False, pcut=None, return_par=False):
    """ComputeGeomPathLength: the straight distance of a true step t from T (range rng_mm, lambda_1 at T). With
    return_par also Geant4's par1 (-1 where the exponential form is used), for true_length."""
    T = np.atleast_1d(np.asarray(T, float))
    t = np.minimum(t, rng_mm)
    tau = t / lam1
    z = np.where(tau < TAULIM, t * (1.0 - 0.5 * tau), lam1 * -np.expm1(-tau))
    z = np.where(tau <= TAUSMALL, np.minimum(t, lam1), z)
    far = (t >= rng_mm * DTRL) & (tau > TAUSMALL)
    whole = far & ((T < ME) | (t >= rng_mm))
    rfin = np.maximum(rng_mm - t, 0.01 * rng_mm)
    lam1f = params(mat, energy_of(rfin), tcut, positron, pcut).lam1
    with np.errstate(divide="ignore", invalid="ignore"):
        par1 = np.where(whole, 1.0 / rng_mm, (lam1 - lam1f) / (lam1 * t))
        par3 = 1.0 + 1.0 / (par1 * lam1)
        zf = np.where(t < rng_mm, (1.0 - np.power(np.clip(1.0 - par1 * t, 0.0, None), par3)), 1.0) / (par1 * par3)
    good = far & np.isfinite(zf) & (par1 > 0)
    z = np.where(good, zf, z)
    z = np.where(t < TLIMIT_MIN2, t, z)
    z = np.minimum(z, lam1)
    if return_par:
        return z, np.where(good & (t >= TLIMIT_MIN2), par1, -1.0)
    return z


def true_length(geo, t, lam1, par1, rng_mm):
    """ComputeTrueStepLength for a step that a face cut to the straight distance geo: the true length from the mean
    z(t) of the step (par1 < 0: -lambda_1 ln(1 - geo / lambda_1); otherwise the par1 / par3 form of
    ComputeGeomPathLength, the range past its end), kept between geo and the planned true step t."""
    geo = np.asarray(geo, float)
    par1 = np.broadcast_to(np.asarray(par1, float), geo.shape)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        tl_log = -lam1 * np.log1p(-geo / lam1)
        p1 = np.where(par1 > 0, par1, 1.0)
        par3 = 1.0 + 1.0 / (p1 * lam1)
        x = p1 * par3 * geo
        tl_pow = np.where(x < 1.0, -np.expm1(np.log1p(-np.minimum(x, 1.0)) / par3) / p1, rng_mm)
    tl = np.where(par1 < 0, tl_log, tl_pow)
    tl = np.where(np.isfinite(tl) & (tl >= geo) & (tl <= t), tl, geo)
    return np.where((geo < TLIMIT_MIN2) | (geo <= lam1 * TAUSMALL), geo, tl)


def scatters(t, rng_mm):
    """Whether AlongStepDoIt samples the scattering of a true step t (not on a tiny or the last step)."""
    return (t > GEOM_MIN) & (t < rng_mm)


def to_frame(d, local):
    """Local vectors (n, 3) in the frame whose z axis is d (CLHEP rotateUz)."""
    return ebrem.rotate_uz(d, local)
