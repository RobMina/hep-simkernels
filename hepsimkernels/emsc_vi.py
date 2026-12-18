"""e+- multiple and single Coulomb scattering of Geant4 11.3.2's EM option 4 above MSC_ENERGY_LIMIT = 100 MeV:
G4WentzelVIModel (combined with single scattering) and G4eCoulombScatteringModel, for the slab stepper (eslab).

Unlike the GS regime (emsc), where option 4's error-free stepping makes the transport near-exact and a class-II
scheme reproduces it, WentzelVI is a condensed-history algorithm whose step structure shapes the angles: one msc step
per Geant4 step (a thin slab is crossed in one), the soft collisions below theta_min of the step (1 - cos theta_min =
1.25 t / lambda_eff) folded into one or two exponential deflections, the harder ones (up to theta_max of the nucleus
size) sampled one by one inside the step, the displacement capped by the safety after the step. This module follows
the Geant4 code step by step:

* step_limit: ComputeTruePathLengthLimit (fUseSafety for WentzelVI; range factor 0.08 of option 4, rlimit, 50 X0 /
  geomFactor) and ComputeGeomPathLength (true -> geometric length);
* true_length: ComputeTrueStepLength (geometric -> true length after the transport, theta_min, the soft transport
  cross section and the single-scattering rate xtsec for the step);
* sample_scattering: SampleScattering (soft deflections, single scatterings, lateral displacement), the result in the
  frame of the post-step direction as in Geant4;
* coulomb_xsec / sample_coulomb: the discrete single Coulomb scattering above theta_max (G4CoulombScattering, active
  from 100 MeV), with the nuclear recoil.

Cross sections are those of G4WentzelOKandVIxSection (light particles, exponential nuclear form factor, Mott
correction of G4ScreeningMottCrossSection with the electron coefficients for both charges, fMottFactor
1 + 2e-4 Z^2 for e- only). Energies in MeV, lengths in mm.
"""
import numpy as np

from . import ebrem, emsc
from .eloss import ME

FACTOR_A2 = 0.5 * 197.3269804 ** 2      # 0.5 (hbar c / fm)^2 [MeV2] (FactorForAngleLimit 1)
SS_FACTOR = 1.25                        # G4WentzelVIModel constructor: SetSingleScatteringFactor(1.25)
INV_SS_FACTOR = 1.0 / (SS_FACTOR - 0.05)
RANGE_FACTOR = 0.08                     # option 4 MscRangeFactor (e+-)
GEOM_FACTOR = 2.5                       # G4VMscModel facgeom
TLIMIT_MIN = 1e-6                       # mm, tlimitminfix
NUMLIMIT = 0.1
MIN_N_COLLISIONS = 10
GEOM_MIN = 0.05e-6                      # mm, G4VMultipleScattering geomMin
SAFETY_FACTOR = 0.99                    # sFact of the displacement cap
AMU = 931.494                           # MeV
INV_SQRT12 = float(1.0 / np.sqrt(12.0))   # Python float: keeps float32 lanes in float32


def material(mat):
    """Per-element constants of a material: (Z, atoms per mm3, A, form-factor constant [MeV-2], target mass [MeV]) and
    InvA23 (atom-weighted A^(-2/3), G4IonisParamMat)."""
    z, n, a = emsc.elements(mat)
    w = n / n.sum()
    return z, n, a, emsc.form_factor_const(z, a), np.where(z == 1, 938.272, a * AMU), float((w * a ** (-2.0 / 3.0)).sum())


def _f_tr(x, fb):
    """G4WentzelOKandVIxSection transport integrand: ln(1 + x) - x / (1 + x) - fb (x + x / (1 + x) - 2 ln(1 + x)), its
    series below NUMLIMIT as in Geant4."""
    x = np.asarray(x, float)
    small = x < NUMLIMIT
    xs = np.where(small, x, 0.0)
    x2 = 0.5 * xs * xs
    ser = x2 * ((1.0 - 1.3333333 * xs + 3 * x2) - fb * xs * (0.6666667 - xs))
    xl = np.where(small, 1.0, x)
    x1 = xl / (1 + xl)
    lg = np.log1p(xl)
    full = lg - x1 - fb * (xl + x1 - 2 * lg)
    return np.maximum(np.where(small, ser, full), 0.0)


class Kin:
    """Kinematic and per-element quantities at kinetic energies T (tracks), as SetupKinematic / SetupTarget:
    u_nuc (1 - cos theta_max of the nucleus, per track), u_el (1 - cosTetMaxElec, per track), s (screening, per element
    and track), kin (kinFactor), ffa (form factor times p^2), mott (fMottFactor, per element), fb (spin factor)."""

    def __init__(self, mat, T, tcut, positron=False):
        T = np.atleast_1d(np.asarray(T, float))
        z, n, a, ff, mass, inva23 = material(mat)
        mom2, invb2, _ = emsc.kinematics(T)
        self.T, self.mom2, self.invb2, self.z, self.n, self.mass = T, mom2, invb2, z, n, mass
        self.tcut, self.positron, self.inva23, self.ff = float(tcut), bool(positron), inva23, ff
        self.u_nuc = np.minimum(FACTOR_A2 * inva23 / mom2, 2.0)
        self.u_el = emsc.u_electron(T, tcut, positron)
        self.s = emsc.screening(z, T)                          # (nel, n)
        self.kin = emsc.COEFF * z[:, None] * invb2 / mom2      # (nel, n)
        self.ffa = ff[:, None] * mom2
        self.mott = (1.0 + 2e-4 * z * z) if not positron else np.ones_like(z)
        self.fb = self.s * 0.5 / invb2
        self.beta = np.sqrt(1.0 / invb2)

    def take(self, m):
        """The quantities of the tracks m (index or mask)."""
        k = object.__new__(Kin)
        for name in ("z", "n", "mass", "mott", "tcut", "positron", "inva23", "ff"):
            setattr(k, name, getattr(self, name))
        for name in ("T", "mom2", "invb2", "u_nuc", "u_el", "beta"):
            setattr(k, name, getattr(self, name)[m])
        for name in ("s", "kin", "ffa", "fb"):
            setattr(k, name, getattr(self, name)[:, m])
        return k


def transport_xsec(k, u_max, electrons=True):
    """Sum_i n_i sigma_tr,i(cos theta = 1 - u_max) [mm-1] (ComputeTransportCrossSectionPerAtom): electrons up to
    min(u_max, u_el) (left out with electrons=False, a production cut of 0), the nucleus times Z up to u_max; zero
    where u_max <= 0."""
    u_max = np.asarray(u_max, float)
    xs = k.z[:, None] * _f_tr(u_max / k.s, k.fb)
    if electrons:
        xs = xs + _f_tr(np.minimum(u_max, k.u_el) / k.s, k.fb)
    return np.where(u_max > 0, (k.n[:, None] * k.kin * xs).sum(axis=0), 0.0)


def lambda_eff(k):
    """Transport mean free path [mm] of the msc model: 1 / transport_xsec at theta_max of the nucleus, without the
    atomic electrons. Geant4 reads it from the msc table, which G4VEmModel::Value fills with CrossSectionPerVolume at
    a cut of 0, so cosTetMaxElec = 1 there; only the per-step cross section of the soft part (true_length) uses the
    production cut."""
    return 1.0 / transport_xsec(k, k.u_nuc, electrons=False)


def single_rates(k, u1):
    """Per-element cumulative single-scattering rate between u1 and u_nuc (nuclear + electron parts with fMottFactor)
    and the electron fraction per element: (xsecn (nel, n) cumulative [mm-1], prob (nel, n)), as
    ComputeTransportXSectionPerVolume; zero where u1 >= u_nuc."""
    u1 = np.asarray(u1, float)
    u2 = k.u_nuc
    s = k.s
    nuc = k.z[:, None] * k.kin * (u2 - u1) / ((u1 + s) * (u2 + s))
    e1, e2 = np.minimum(u1, k.u_el), np.minimum(u2, k.u_el)
    el = np.where(e2 > e1, k.kin * (e2 - e1) / ((e1 + s) * (e2 + s)), 0.0)
    tot = (nuc + el) * k.mott[:, None]
    on = u1 < u2
    prob = np.where(on & (tot > 0), el * k.mott[:, None] / np.where(tot > 0, tot, 1.0), 0.0)
    rate = np.where(on, k.n[:, None] * tot, 0.0)
    return np.cumsum(rate, axis=0), prob


def coulomb_xsec(k):
    """Rate [mm-1] of single Coulomb scattering above theta_max (G4eCoulombScatteringModel, cosThetaMax = -1):
    per-element cumulative (nel, n) and electron fraction, as single_rates between u_nuc and 2."""
    u1 = k.u_nuc
    s = k.s
    nuc = k.z[:, None] * k.kin * (2.0 - u1) / ((u1 + s) * (2.0 + s))
    e1, e2 = np.minimum(u1, k.u_el), np.minimum(2.0, k.u_el)
    el = np.where(e2 > e1, k.kin * (e2 - e1) / ((e1 + s) * (e2 + s)), 0.0)
    tot = (nuc + el) * k.mott[:, None]
    on = u1 < 2.0
    prob = np.where(on & (tot > 0), el * k.mott[:, None] / np.where(tot > 0, tot, 1.0), 0.0)
    return np.cumsum(np.where(on, k.n[:, None] * tot, 0.0), axis=0), prob


def _pick(rng, cum):
    """Element index per track from cumulative rates cum (nel, n) (first with cum >= r cum[-1])."""
    q = rng.random(cum.shape[1]) * cum[-1]
    return np.minimum((cum < q[None, :]).sum(axis=0), cum.shape[0] - 1)


def sample_single(rng, k, el, u1, u2, prob):
    """SampleSingleScattering for the tracks of k on elements el between u1 and u2 (u = 1 - cos theta) with electron
    fraction prob: u of the scattering, 0 where it is rejected (no deflection). Electrons are picked with probability
    prob (no form factor, limits capped at u_el); u from the screened Rutherford inverse CDF; accepted with
    R_Mott(sqrt(u)) fm / fMottFactor."""
    nt = k.T.size
    cols = np.arange(nt)
    s = k.s[el, cols]
    formf = k.ffa[el, cols]
    elec = rng.random(nt) <= prob
    formf = np.where(elec, 0.0, formf)
    a1 = np.where(elec, np.minimum(u1, k.u_el), u1)
    a2 = np.where(elec, np.minimum(u2, k.u_el), u2)
    w3 = rng.random(nt) * (a2 - a1)
    z1 = ((a2 - w3) * s + a1 * a2) / (s + a1 + w3)
    fm = 1.0 / (1.0 + formf * z1) ** 2
    zz = k.z[el]
    grej = emsc.mott_ratio_table(np.minimum(zz, 92).astype(int), z1, k.beta) * fm
    acc = (a1 < a2) & (k.mott[el] * rng.random(nt) <= grej)
    return np.where(acc, np.clip(z1, 0.0, 2.0), 0.0)


def _rotate(rng, d, u):
    """Directions after polar u = 1 - cos theta with a uniform azimuth about d (rows; d unchanged where u = 0)."""
    sint = np.sqrt(np.clip(u * (2.0 - u), 0.0, None))
    phi = 2 * np.pi * rng.random(u.size)
    out = ebrem.rotate_uz(d, np.stack([sint * np.cos(phi), sint * np.sin(phi), 1.0 - u], axis=1))
    return out / np.linalg.norm(out, axis=1, keepdims=True)


class Step:
    """State of one WentzelVI msc step per track (G4WentzelVIModel members): t (true length), z (geometric), lam
    (lambda_eff), u_min (1 - cosThetaMin), xtsec / xsecn / prob (single-scattering rates), single (single-scattering
    mode), kin (Kin at the energy of the current lambda_eff)."""


def step_limit(k, phys, rng_mm, presafety, radlen, energy_of):
    """ComputeTruePathLengthLimit and ComputeGeomPathLength for tracks with Kin k: phys the true step of the other
    processes (currentMinimalStep), rng_mm the range, presafety the isotropic safety at the pre-step point, radlen X0
    [mm], energy_of the inverse of the range table (a callable of a range). Returns a Step with
    t (the true step limit, which the msc process proposes) and z (its geometric length)."""
    st = Step()
    tl = np.minimum(phys, rng_mm)
    lam0 = lambda_eff(k)
    rlimit = np.maximum(RANGE_FACTOR * rng_mm, k.u_nuc * lam0 * INV_SS_FACTOR)
    lim = np.minimum(np.maximum(np.minimum(tl, rlimit), TLIMIT_MIN), 50 * radlen / GEOM_FACTOR)
    free = (tl < TLIMIT_MIN) | (rng_mm < presafety)
    st.t = np.where(free, tl, lim)
    st.kin, st.lam, st.T0, st.range = k, lam0, k.T, rng_mm
    _geom_length(st, energy_of)
    return st


def _geom_length(st, energy_of):
    """ComputeGeomPathLength(t) in place: z, single, lam, kin (effective energy above NUMLIMIT lambda)."""
    k, t = st.kin, st.t
    st.u_min = np.zeros_like(t)
    cum, _ = single_rates(k, st.u_min)
    xt = cum[-1]
    st.single = (~(st.lam > 0)) | ((t * xt).astype(np.int64) < MIN_N_COLLISIONS)
    st.xtsec = xt
    tau = t / st.lam
    z = t * (1.0 - 0.5 * tau + tau * tau / 6.0)
    big = (~st.single) & (t >= NUMLIMIT * st.lam)
    if big.any():
        st.kin, st.lam = _effective(st, big, t, energy_of)
        lam = st.lam
        zb = np.where(t * NUMLIMIT < lam, lam * -np.expm1(-t / lam), lam)
        z = np.where(big, zb, z)
    st.z = np.where(st.single, t, z)
    st.lam = np.where(st.single, np.inf, st.lam)


def _effective(st, m, t, energy_of):
    """Kin and lambda_eff at the mean of the pre-step energy and the energy after t (tracks m), elsewhere unchanged
    (a lane's effective energy from step_limit stays, whatever the other lanes do)."""
    e1 = np.where(st.range > t, energy_of(np.maximum(st.range - t, 0.0)), 0.0)
    teff = np.where(m, 0.5 * (e1 + st.T0), st.kin.T)                 # elsewhere the energy of the current kin
    kin = _kin_like(st.kin, teff)
    lam = np.where(m, lambda_eff(kin), st.lam)
    return kin, lam


def _kin_like(k0, T):
    """Kin at energies T (per track) with the material, cut and charge of k0."""
    k = object.__new__(Kin)
    for name in ("z", "n", "mass", "mott", "tcut", "positron", "inva23", "ff"):
        setattr(k, name, getattr(k0, name))
    mom2, invb2, _ = emsc.kinematics(T)
    k.T, k.mom2, k.invb2 = T, mom2, invb2
    k.u_nuc = np.minimum(FACTOR_A2 * k.inva23 / mom2, 2.0)
    k.u_el = emsc.u_electron(T, k.tcut, k.positron)
    k.s = emsc.screening(k.z, T)
    k.kin = emsc.COEFF * k.z[:, None] * invb2 / mom2
    k.ffa = k.ff[:, None] * mom2
    k.fb = k.s * 0.5 / invb2
    k.beta = np.sqrt(1.0 / invb2)
    return k


def true_length(st, g, phys, energy_of):
    """ComputeTrueStepLength(g) in place for the geometric step g taken (g <= z), then theta_min, the soft lambda and the
    single-scattering rates of the step, t capped at the range and at phys (G4VMultipleScattering::AlongStepDoIt)."""
    single = st.single.copy()
    t, z = st.t.copy(), st.z.copy()
    short = (~single) & (g < z)
    to_single = short & ((g * st.xtsec).astype(np.int64) < MIN_N_COLLISIONS)
    single |= to_single
    lam = np.where(to_single, np.inf, st.lam)
    ms = short & ~to_single
    small = ms & (g < NUMLIMIT * lam)
    tau = g / np.where(np.isfinite(lam), lam, 1.0)
    t = np.where(small, g * (1.0 + 0.5 * tau + tau * tau / 3.0), t)
    medium = ms & ~small
    if medium.any():
        tm = t * g / np.where(z > 0, z, 1.0)
        st.kin, lam2 = _effective(st, medium, tm, energy_of)
        lam = np.where(medium, lam2, lam)
        tau = g / lam
        tmed = np.where(tau < 0.999999, -lam * np.log1p(-np.minimum(tau, 0.999999)), st.range)
        t = np.where(medium, tmed, t)
    t = np.where(single | short, np.where(single, g, t), t)
    z = np.where(single | short, g, z)
    k = st.kin
    u_min = np.where(single, 0.0, SS_FACTOR * t / np.where(np.isfinite(lam), lam, 1.0))
    xtsec = st.xtsec.copy()
    cum, prob = single_rates(k, np.zeros_like(t))
    ms = ~single
    upd = ms & (u_min < k.u_nuc)
    cross = transport_xsec(k, u_min)
    cum2, prob2 = single_rates(k, u_min)
    xts = cum2[-1]
    xtsec = np.where(ms, np.where(upd, xts, 0.0), xtsec)
    to_ss = upd & (cross <= 0)
    single |= to_ss
    lam = np.where(to_ss, np.inf, lam)
    t = np.where(to_ss, z, t)
    u_min = np.where(to_ss, 0.0, u_min)
    soft = upd & ~to_ss & (xts > 0)
    lam = np.where(soft, 1.0 / np.where(cross > 0, cross, 1.0), lam)
    tau = z * np.where(soft, cross, 0.0)
    tsoft = np.where(tau < NUMLIMIT, z * (1.0 + 0.5 * tau + tau * tau / 3.0),
                     np.where(tau < 0.999999, -np.where(soft, lam, 1.0) * np.log1p(-np.minimum(tau, 0.999999)),
                              st.range))
    t = np.where(soft, tsoft, t)
    st.t = np.minimum(np.minimum(t, st.range), phys)
    st.z, st.lam, st.single, st.u_min, st.xtsec = z, lam, single, u_min, xtsec
    st.xsecn = np.where(ms[None, :], cum2, cum)
    st.prob = np.where(ms[None, :], prob2, prob)
    # elements of single-mode tracks: rates over the full range from u = 0 (xtsec of ComputeGeomPathLength)
    return st


def sample_scattering(rng, st, d_post):
    """SampleScattering for the tracks of st: (new directions, displacements in the global frame), the post-step
    direction d_post (n, 3) being Geant4's oldDirection. Tracks with t <= GEOM_MIN or t >= range are not scattered."""
    k = st.kin
    nt = st.t.size
    t, z = st.t, st.z
    active = (t > GEOM_MIN) & (t < st.range)
    single = st.single
    invl = np.where(np.isfinite(st.lam) & (st.lam > 0), 0.5 / np.where(np.isfinite(st.lam), st.lam, 1.0), 0.0)
    x0 = t.copy()
    z0 = x0 * invl
    two = (~single) & (z0 > 0.05) & (z0 < 30.0)
    x0 = np.where(two, 0.5 * x0, x0)
    z0 = np.where(two, 0.5 * z0, z0)
    z0 = np.where(two, z0 + np.exp(-1.0 / np.where(two, z0, 1.0)), z0)
    nmsc = np.where(single, 0, np.where(two, 2, 1))
    xt = st.xtsec
    x1 = np.where(xt > 0, rng.exponential(1.0, nt) / np.where(xt > 0, xt, 1.0), 2 * t)
    active &= ~(single & (x1 > t))
    dirl = np.tile([0.0, 0.0, 1.0], (nt, 1))
    disp = np.zeros((nt, 3))
    disp[:, 2] = -z
    mscfac = np.where(t > 0, z / np.where(t > 0, t, 1.0), 1.0)
    x2 = x0.copy()
    run = active.copy()
    for _ in range(100000):
        if not run.any():
            break
        endss = run & single & (x1 > x2)
        disp[endss] += (x2 * mscfac)[endss, None] * dirl[endss]
        run &= ~endss
        ss = run & (x1 <= x2)
        ms = run & ~ss
        step = np.where(ss, x1, x2)
        disp[run] += (step * mscfac)[run, None] * dirl[run]
        i = np.flatnonzero(ss)
        if i.size:
            ki = k.take(i)
            el = _pick(rng, st.xsecn[:, i])
            u = sample_single(rng, ki, el, st.u_min[i], ki.u_nuc, st.prob[el, i])
            dirl[i] = _rotate(rng, dirl[i], u)
            x2[i] -= step[i]
            x1[i] = rng.exponential(1.0, i.size) / xt[i]
        j = np.flatnonzero(ms)
        if j.size:
            nmsc[j] -= 1
            x1[j] -= step[j]
            x2[j] = x0[j]
            # z ~ z0 Exp truncated to z < 1 (Geant4 redraws above 1), by the inverse of the truncated CDF
            zj = z0[j]
            zz = -zj * np.log1p(-rng.random(j.size) * -np.expm1(-1.0 / np.where(zj > 0, zj, 1.0)))
            uu = np.clip(2.0 * zz, 0.0, 2.0)
            sint = np.sqrt(uu * (2.0 - uu))
            phi = 2 * np.pi * rng.random(j.size)
            vx, vy = sint * np.cos(phi), sint * np.sin(phi)
            rms = np.where(z0[j] > 0, INV_SQRT12 * np.sqrt(2 * np.maximum(z0[j], 0.0)), 0.0)
            r = x0[j] * mscfac[j]
            dx = r * (0.5 * vx + rms * rng.standard_normal(j.size))
            dy = r * (0.5 * vy + rms * rng.standard_normal(j.size))
            rho2 = dx * dx + dy * dy
            dd = r * r - rho2
            ok = dd >= 0.0
            tmp = np.stack([dx, dy, -rho2 / (np.sqrt(np.maximum(dd, 0.0)) + r + 1e-300)], axis=1)
            add = ebrem.rotate_uz(dirl[j], tmp)
            disp[j[ok]] += add[ok]
            nd = ebrem.rotate_uz(dirl[j], np.stack([vx, vy, 1.0 - uu], axis=1))
            dirl[j] = nd / np.linalg.norm(nd, axis=1, keepdims=True)
            run[j] &= nmsc[j] > 0
    dnew = ebrem.rotate_uz(d_post, dirl)
    dnew /= np.linalg.norm(dnew, axis=1, keepdims=True)
    dispg = ebrem.rotate_uz(d_post, disp)
    dnew = np.where(active[:, None], dnew, d_post)
    dispg = np.where(active[:, None], dispg, 0.0)
    return dnew, dispg


def cap_displacement(disp, safety):
    """G4VMultipleScattering::AlongStepDoIt: the displacement is applied in full within 0.99 of the post-step safety,
    scaled to it when that is above GEOM_MIN, otherwise dropped."""
    r = np.linalg.norm(disp, axis=1)
    ps = SAFETY_FACTOR * safety
    full = (ps > 0) & (r <= ps)
    scale = np.where(full, 1.0, np.where(ps > GEOM_MIN, ps / np.where(r > 0, r, 1.0), 0.0))
    return disp * scale[:, None]


def sample_coulomb(rng, k, d):
    """One single Coulomb scattering above theta_max per track (G4eCoulombScatteringModel::SampleSecondaries): (new
    directions, nuclear recoil energy [MeV], deposited locally)."""
    cum, prob = coulomb_xsec(k)
    el = _pick(rng, cum)
    cols = np.arange(k.T.size)
    u = sample_single(rng, k, el, k.u_nuc, np.full(k.T.size, 2.0), prob[el, cols])
    mass = k.mass[el]
    trec = np.minimum(k.mom2 * u / (mass + (ME + k.T) * u), k.T)
    return _rotate(rng, d, u), trec
