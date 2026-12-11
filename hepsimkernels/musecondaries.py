"""Hard secondaries of a muon, as Geant4 11.3.2 makes them: delta rays, bremsstrahlung photons, e+e- pairs, decay.

The reference (NumPy, float64) of what a fast simulation needs to start a high-energy electron from a muon: the rate of
each process above a secondary-energy cut, and the secondary's energy and direction. Each follows its Geant4 model:

* **muIoni** (G4MuBetheBlochModel, the only muon ionisation model above 0.2 MeV): cross section per electron with
  R. Kokoulin's radiative correction (muon kinetic energy above 250 MeV, transfer above 100 keV); the delta energy
  from the 1/T^2 proposal with the spin-1/2 and radiative rejection; the kinematic emission angle (the model's default:
  no angular generator).
* **muBrems** (G4MuBremsstrahlungModel, muon kinetic energy above 0.1 GeV): the per-atom cross section with Geant4's
  own Gauss quadrature (6 points on up to 8 intervals in ln v) of muradiative.brems_dxs; the element chosen by its
  share of the macroscopic cross section; the photon energy from the log-uniform proposal with the eps dsigma/deps
  rejection; the photon angle from G4ModifiedMephi.
* **muPairProd** (G4MuPairProductionModel, muon kinetic energy above max(0.85 GeV, 8 m_mu)): the per-atom cross
  section with Geant4's quadrature (one 8-point interval in ln eps: the model's interval count
  min(max(n, 8), 1) is always 1) of muradiative.pair_dxs; the pair energy from Geant4's sampling tables (cumulative
  cross sections on Z = 1, 4, 13, 29, 92, 1001 scaled-energy bins and 4 kinetic-energy bins per decade from 0.85 GeV
  to 100 TeV, linearly interpolated in ln Z between the tables that bracket the element, with the model's table
  choice: Z = 1, Z = 2-3 and Z > 92 take the Z = 92 table); the pair asymmetry uniform within the model's rmax; both
  lepton angles from G4ModifiedMephi::SamplePairDirections (one azimuth, opposite). The rate is by default the one
  Geant4 tracks with, its lambda table (7 nodes per decade from 0.85 GeV, the first zero, spline), which lies below
  the model's cross section between 0.85 and 1.2 GeV; xs="model" gives the model's (pair_rate_per_mm).
* **Decay** (G4MuonDecayChannel, V-A without spin, the default muon decay table): the electron energy fraction and
  the electron-antineutrino fraction by the model's two rejection loops, an isotropic direction in the rest frame,
  then the boost to the muon's frame. `proper_time_before` gives the decay proper time conditioned to fall before a
  window (a forced decay in flight) and the probability of that.

Not here: photonuclear secondaries (G4MuonVDNuclearModel; hadrons), the muon's own energy loss (eloss, muradiative)
and the muon's recoil direction (left to the caller; the change of a GeV muon's direction is below 1e-4 rad for a
100 MeV secondary). The muon's loss must exclude what the secondaries carry: a transport that emits secondaries above
a cut must use the restricted loss below it (eloss.dedx_restricted with that tcut for deltas; for brems and pairs the
discrete transfers above the cut of muradiative are the secondaries of this module).

Units: MeV, mm, ns. Array functions: NumPy in, NumPy out; `rng` a numpy Generator. Kinetic energies, not momenta.
"""
import numpy as np

from .eloss import ME, MMU
from .materials import ELEMENTS
from . import muradiative as R

TAU_MU_NS = 2196.98                     # muon lifetime of G4MuonMinus / G4MuonPlus [ns]
ALPHAPRIME = R.ALPHA / (2.0 * np.pi)    # fine_structure_const / twopi
TWOPI_MC2_RCL2 = 2.0 * np.pi * ME * R.RE_MM ** 2   # MeV mm2
SQRTE = R.SQRTE

# G4MuBetheBlochModel
DELTA_RAD_TKIN = 250.0                  # limitRadCorrection: radiative correction above this muon kinetic energy
DELTA_RAD_TMIN = 0.1                    # limitKinEnergy: and for transfers above 100 keV
_BB_X = np.array([0.0199, 0.1017, 0.2372, 0.4083, 0.5917, 0.7628, 0.8983, 0.9801])
_BB_W = np.array([0.0506, 0.1112, 0.1569, 0.1813, 0.1813, 0.1569, 0.1112, 0.0506])

# G4MuBremsstrahlungModel
BREMS_TK_MIN = 100.0                    # lowestKinEnergy
BREMS_MIN_THRESHOLD = 0.9e-3            # minThreshold
_BR_X = np.array([0.03377, 0.16940, 0.38069, 0.61931, 0.83060, 0.96623])
_BR_W = np.array([0.08566, 0.18038, 0.23396, 0.23396, 0.18038, 0.08566])

# G4MuPairProductionModel
PAIR_TK_MIN = max(850.0, 8.0 * MMU)     # lowestKinEnergy for muons
PAIR_MIN_ENERGY = 4.0 * ME              # minPairEnergy
PAIR_EMAX = 1.0e8                       # the model's high-energy limit: G4EmParameters MaxKinEnergy, 100 TeV
PAIR_Z = (1, 4, 13, 29, 92)             # ZDATPAIR
PAIR_NBINY = 1000
PAIR_BINS_PER_DECADE = 4
# the muPairProd lambda table of G4VEnergyLossProcess (G4EmTableUtil::BuildLambdaTable): a G4PhysicsLogVector from
# MinPrimaryEnergy (PAIR_TK_MIN) to G4EmParameters MaxKinEnergy, its first node set to zero ("start from null"),
# lrint(n ln(emax / emin)) bins with n = 7 lrint(log10(MaxKinEnergy / MinKinEnergy)) / ln(MaxKinEnergy /
# MinKinEnergy) (7 per decade), spline (G4PhysicsVector::FillSecondDerivatives, G4SplineType::Base)
EM_MIN_KIN, EM_MAX_KIN = 1.0e-4, 1.0e8  # G4EmParameters MinKinEnergy (100 eV), MaxKinEnergy (100 TeV) [MeV]
EM_LAMBDA_BINS_PER_DECADE = 7
PAIR_XS = ("table", "model")            # pair_rate_per_mm: Geant4's lambda table (default) or the model's cross section
_PR_X = np.array([0.0198550717512320, 0.1016667612931865, 0.2372337950418355, 0.4082826787521750,
                  0.5917173212478250, 0.7627662049581645, 0.8983332387068135, 0.9801449282487680])
_PR_W = np.array([0.0506142681451880, 0.1111905172266870, 0.1568533229389435, 0.1813418916891810,
                  0.1813418916891810, 0.1568533229389435, 0.1111905172266870, 0.0506142681451880])

MAX_TRIES = 1000                        # rejection rounds before an error (acceptance is above 0.1 in every loop)


def _atoms(mat):
    """[(Z, A, atoms per mm3)] of a Material."""
    return [(ELEMENTS[e][0], ELEMENTS[e][1], n) for e, n in R.atoms_per_mm3(mat).items()]


def _reject(rng, n, propose, accept):
    """Vectorised rejection: propose(k) -> candidate tuple for the k open lanes, accept(k, cand) -> bool mask."""
    out = None
    todo = np.arange(n)
    for _ in range(MAX_TRIES):
        if todo.size == 0:
            return out
        cand = propose(todo)
        ok = accept(todo, cand)
        if out is None:
            out = tuple(np.empty(n, c.dtype) for c in cand)
        for o, c in zip(out, cand):
            o[todo[ok]] = c[ok]
        todo = todo[~ok]
    raise RuntimeError("rejection sampling did not converge")


# --- shared kinematics ------------------------------------------------------------------------------------------------

def _mephi_theta(u, tkin, e_sec, mass):
    gam = 1.0 + tkin / mass
    rmax = gam * 0.5 * np.pi * np.minimum(1.0, gam * mass / e_sec - 1.0)
    rmax2 = rmax * rmax
    x = u * rmax2 / (1.0 + rmax2)
    return np.sqrt(x / (1.0 - x)) / gam


def mephi_cost(u, tkin, e_sec, mass=MMU):
    """G4ModifiedMephi::SampleCosTheta: cos of the emission angle for a primary of kinetic energy tkin making a
    secondary (or pair) of energy e_sec, from one uniform u."""
    return np.cos(_mephi_theta(u, tkin, e_sec, mass))


def mephi_omc(u, tkin, e_sec, mass=MMU):
    """1 - cos of the same angle (same u), as 2 sin^2(theta / 2)."""
    return 2.0 * np.sin(0.5 * _mephi_theta(u, tkin, e_sec, mass)) ** 2


def rotate_uz(u, local):
    """CLHEP Hep3Vector::rotateUz: `local` [n, 3], given in the frame whose z axis is the unit vector u [n, 3]."""
    u = np.asarray(u, float)
    local = np.asarray(local, float)
    u1, u2, u3 = u[:, 0], u[:, 1], u[:, 2]
    x, y, z = local[:, 0], local[:, 1], local[:, 2]
    up = u1 * u1 + u2 * u2
    big = up > 0
    sup = np.sqrt(np.where(big, up, 1.0))
    flip = u3 < 0                                   # u along -z: phi = 0, theta = pi
    rx = np.where(big, (u1 * u3 * x - u2 * y) / sup + u1 * z, np.where(flip, -x, x))
    ry = np.where(big, (u2 * u3 * x + u1 * y) / sup + u2 * z, y)
    rz = np.where(big, -sup * x + u3 * z, np.where(flip, -z, z))
    return np.stack([rx, ry, rz], axis=-1)


def direction(cost, phi, u, omc=None):
    """Unit vectors at polar angle acos(cost) and azimuth phi about the unit vectors u [n, 3]; with omc (1 - cos of
    the angle) the sine and cosine come from it."""
    if omc is None:
        sint = np.sqrt(np.clip((1.0 - cost) * (1.0 + cost), 0.0, None))
    else:
        omc = np.asarray(omc, float)
        sint = np.sqrt(np.clip(omc * (2.0 - omc), 0.0, None))
        cost = 1.0 - omc
    return rotate_uz(u, np.stack([sint * np.cos(phi), sint * np.sin(phi), cost], axis=-1))


# --- muIoni: delta rays ---------------------------------------------------------------------------------------------

def delta_tmax(tkin, mass=MMU):
    """G4MuBetheBlochModel::MaxSecondaryEnergy [MeV]."""
    tau = np.asarray(tkin, float) / mass
    ratio = ME / mass
    return 2.0 * ME * tau * (tau + 2.0) / (1.0 + 2.0 * (tau + 1.0) * ratio + ratio * ratio)


def delta_xs_per_electron(tkin, cut, mass=MMU, emax=np.inf):
    """G4MuBetheBlochModel::ComputeCrossSectionPerElectron [mm2] for deltas from cut to min(Tmax, emax) [MeV]."""
    tkin, cut = np.broadcast_arrays(np.asarray(tkin, float), np.asarray(cut, float))
    tmax = delta_tmax(tkin, mass)
    maxe = np.minimum(tmax, emax)
    ok = cut < maxe
    cut_ = np.where(ok, cut, 1.0)
    maxe_ = np.where(ok, maxe, 2.0)
    tmax_ = np.where(ok, tmax, 2.0)
    tot = tkin + mass
    e2 = tot * tot
    beta2 = np.where(ok, tkin * (tkin + 2.0 * mass) / e2, 1.0)
    cross = 1.0 / cut_ - 1.0 / maxe_ - beta2 * np.log(maxe_ / cut_) / tmax_ + 0.5 * (maxe_ - cut_) / e2
    rad = ok & (maxe > DELTA_RAD_TMIN) & (tkin > DELTA_RAD_TKIN)
    logtmax = np.log(maxe_)
    logtmin = np.log(np.maximum(cut_, DELTA_RAD_TMIN))
    step = logtmax - logtmin
    d = np.zeros_like(cross)
    for x, w in zip(_BB_X, _BB_W):
        ep = np.exp(logtmin + x * step)
        a1 = np.log(1.0 + 2.0 * ep / ME)
        a3 = np.log(np.maximum(4.0 * tot * (tot - ep) / (mass * mass), 1e-300))
        d = d + w * (1.0 / ep - beta2 / tmax_ + 0.5 * ep / e2) * a1 * (a3 - a1)
    cross = cross + np.where(rad, d * step * ALPHAPRIME, 0.0)
    return np.where(ok, cross * TWOPI_MC2_RCL2 / beta2, 0.0)


def delta_rate_per_mm(mat, tkin, cut, mass=MMU):
    """Deltas above cut per mm of the material."""
    return mat.electron_density_per_mm3 * delta_xs_per_electron(tkin, cut, mass)


def delta_omc(t, tkin, mass=MMU):
    """1 - cos of the kinematic delta angle without the cancellation (musecondaries_jax.delta_omc)."""
    t, tkin = np.asarray(t, float), np.asarray(tkin, float)
    tot = tkin + mass
    p2 = tkin * (tkin + 2.0 * mass)
    a = np.sqrt(t * (t + 2.0 * ME)) * np.sqrt(p2)
    b = t * (tot + ME)
    num = t * (2.0 * ME * (p2 - t * tot) - t * (mass * mass + ME * ME))
    den = a * (a + b)
    return np.clip(num / np.where(den > 0, den, 1.0), 0.0, 2.0)


def sample_delta(rng, tkin, cut, mass=MMU, with_omc=False):
    """G4MuBetheBlochModel::SampleSecondaries for deltas above cut: (kinetic energy [MeV], cos of the angle to the
    muon), and with with_omc 1 - cos of it. Lanes with no kinematically allowed delta (cut >= Tmax) return 0, 1
    (and 0)."""
    tkin, cut = np.broadcast_arrays(np.asarray(tkin, float), np.asarray(cut, float))
    tkin, cut = tkin.ravel(), cut.ravel()
    n = tkin.size
    tmax = delta_tmax(tkin, mass)
    live = cut < tmax
    tot = tkin + mass
    etot2 = tot * tot
    beta2 = tkin * (tkin + 2.0 * mass) / etot2
    radc = (tmax > DELTA_RAD_TMIN) & (tkin > DELTA_RAD_TKIN)
    grej = 1.0 + np.where(radc, ALPHAPRIME * np.log(2.0 * tot / mass) ** 2, 0.0)
    lo = np.where(live, cut, 1.0)
    hi = np.where(live, tmax, 2.0)

    def propose(k):
        q = rng.random(k.size)
        return (lo[k] * hi[k] / (lo[k] * (1.0 - q) + hi[k] * q),)

    def accept(k, cand):
        t = cand[0]
        f = 1.0 - beta2[k] * t / tmax[k] + 0.5 * t * t / etot2[k]
        a1 = np.log(1.0 + 2.0 * t / ME)
        a3 = np.log(np.maximum(4.0 * tot[k] * (tot[k] - t) / (mass * mass), 1e-300))
        f = np.where(radc[k] & (t > DELTA_RAD_TMIN), f * (1.0 + ALPHAPRIME * a1 * (a3 - a1)), f)
        return (grej[k] * rng.random(k.size) <= f) | ~live[k]

    (t,) = _reject(rng, n, propose, accept)
    pmu = np.sqrt(tkin * (tkin + 2.0 * mass))
    pd = np.sqrt(t * (t + 2.0 * ME))
    cost = np.minimum(t * (tot + ME) / np.where(live, pd * pmu, 1.0), 1.0)
    if not with_omc:
        return np.where(live, t, 0.0), np.where(live, cost, 1.0)
    return np.where(live, t, 0.0), np.where(live, cost, 1.0), np.where(live, delta_omc(t, tkin, mass), 0.0)


# --- muBrems: photons -----------------------------------------------------------------------------------------------

def brems_xs_atom(tkin, Z, A, cut, mass=MMU):
    """G4MuBremsstrahlungModel::ComputeCrossSectionPerAtom [mm2] for photons above cut [MeV] (Geant4's quadrature)."""
    tkin, cut = np.broadcast_arrays(np.asarray(tkin, float), np.asarray(cut, float))
    cut = np.maximum(cut, BREMS_MIN_THRESHOLD)
    tot = tkin + mass
    ok = (tkin > BREMS_TK_MIN) & (cut < tkin)
    aaa = np.log(np.where(ok, cut / tot, 0.5))
    bbb = np.log(np.where(ok, tkin / tot, 0.75))
    kkk = np.clip(((bbb - aaa) / 2.3).astype(np.int64) + 4, 1, 8)
    h = (bbb - aaa) / kkk
    cross = np.zeros_like(tkin)
    for l in range(8):
        on = l < kkk
        aa = aaa + l * h
        for x, w in zip(_BR_X, _BR_W):
            ep = np.exp(aa + x * h) * tot
            cross = cross + np.where(on, ep * w * R.brems_dxs(tot, ep, Z, A, mass), 0.0)
    return np.where(ok, cross * h, 0.0)


def brems_rate_per_mm(mat, tkin, cut, mass=MMU):
    """Bremsstrahlung photons above cut per mm of the material."""
    return sum(n * brems_xs_atom(tkin, Z, A, cut, mass) for Z, A, n in _atoms(mat))


def _choose_element(rng, mat, partial):
    """Index into _atoms(mat) of the element of each lane, from the per-element macroscopic rates `partial` [k, n]."""
    partial = np.asarray(partial, float)
    c = np.cumsum(partial, axis=0)
    tot = c[-1]
    u = rng.random(partial.shape[1]) * tot
    return np.minimum((u[None, :] > c).sum(axis=0), partial.shape[0] - 1)


def sample_brems(rng, mat, tkin, cut, mass=MMU, with_omc=False):
    """G4MuBremsstrahlungModel::SampleSecondaries for photons above cut: (photon energy [MeV], cos of its angle to the
    muon, Z of the element). Lanes below the model's threshold or with cut >= tkin return 0, 1, 0. With with_omc, also 1 - cos of
    the angle (fourth element)."""
    tkin, cut = np.broadcast_arrays(np.asarray(tkin, float), np.asarray(cut, float))
    tkin, cut = tkin.ravel(), cut.ravel()
    atoms = _atoms(mat)
    partial = np.stack([n * brems_xs_atom(tkin, Z, A, cut, mass) for Z, A, n in atoms])
    live = partial.sum(axis=0) > 0
    iel = _choose_element(rng, mat, partial)
    Zs = np.array([a[0] for a in atoms], float)[iel]
    As = np.array([a[1] for a in atoms], float)[iel]
    tot = tkin + mass
    tmin = np.maximum(np.minimum(tkin, cut), BREMS_MIN_THRESHOLD)
    tmin = np.where(live, tmin, 1.0)
    tmx = np.where(live, tkin, 2.0)
    totv = np.where(live, tot, 2.0 + mass)
    by_z = {}
    for z, a in {(a[0], a[1]) for a in atoms}:
        by_z[z] = a

    def dxs(k, eps):
        out = np.zeros(k.size)
        for z, a in by_z.items():
            m = Zs[k] == z
            if m.any():
                out[m] = R.brems_dxs(totv[k][m], eps[m], z, a, mass)
        return out

    f1 = np.zeros(tkin.size)
    idx = np.arange(tkin.size)
    f1[:] = tmin * dxs(idx, tmin)

    def propose(k):
        return (tmin[k] * np.exp(rng.random(k.size) * np.log(tmx[k] / tmin[k])),)

    def accept(k, cand):
        g = cand[0]
        return (g * dxs(k, g) >= f1[k] * rng.random(k.size)) | ~live[k]

    (g,) = _reject(rng, tkin.size, propose, accept)
    ua = rng.random(tkin.size)
    cost = mephi_cost(ua, tkin, np.where(live, g, 1.0), mass)
    out = (np.where(live, g, 0.0), np.where(live, cost, 1.0), np.where(live, Zs, 0.0))
    return out + (np.where(live, mephi_omc(ua, tkin, np.where(live, g, 1.0), mass), 0.0),) if with_omc else out


# --- muPairProd: e+e- pairs -----------------------------------------------------------------------------------------

def pair_max_energy(tkin, Z, mass=MMU):
    """G4MuPairProductionModel::MaxSecondaryEnergyForElement [MeV]."""
    return np.asarray(tkin, float) + mass * (1.0 - 0.75 * SQRTE * float(round(Z)) ** (1.0 / 3.0))


def pair_xs_atom(tkin, Z, cut, mass=MMU):
    """G4MuPairProductionModel::ComputeCrossSectionPerAtom [mm2] for pair energies above cut [MeV] (Geant4's one
    8-point Gauss interval in ln eps)."""
    tkin, cut = np.broadcast_arrays(np.asarray(tkin, float), np.asarray(cut, float))
    tmax = pair_max_energy(tkin, Z, mass)
    cut = np.maximum(cut, PAIR_MIN_ENERGY)
    ok = (tkin > PAIR_TK_MIN) & (tmax > cut)
    aaa = np.log(np.where(ok, cut, 1.0))
    h = np.log(np.where(ok, tmax, np.e)) - aaa
    tot = tkin + mass
    cross = np.zeros_like(tkin)
    for x, w in zip(_PR_X, _PR_W):
        ep = np.exp(aaa + x * h)
        cross = cross + ep * w * R.pair_dxs(tot, ep, Z, mass)
    return np.where(ok, np.maximum(cross * h, 0.0), 0.0)


def pair_model_rate_per_mm(mat, tkin, cut, mass=MMU):
    """Pairs with energy above cut per mm of the material, from the model's cross section at tkin."""
    return sum(n * pair_xs_atom(tkin, Z, cut, mass) for Z, A, n in _atoms(mat))


def g4_log_vector_nodes(emin, emax=EM_MAX_KIN, per_decade=EM_LAMBDA_BINS_PER_DECADE):
    """Node energies [MeV] of the G4PhysicsLogVector of an energy-loss process's lambda table from emin."""
    scale = per_decade * round(np.log10(EM_MAX_KIN / EM_MIN_KIN)) / np.log(EM_MAX_KIN / EM_MIN_KIN)
    nbin = max(int(np.rint(scale * np.log(emax / emin))), 5)
    e = np.exp(np.log(emin) + np.arange(nbin + 1) * (np.log(emax / emin) / nbin))
    e[0], e[-1] = emin, emax
    return e


def g4_spline_second_derivatives(x, y):
    """G4PhysicsVector::ComputeSecDerivative1 (the "not-a-knot" end conditions after Kvasov), line for line."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = x.size - 1
    d = np.zeros(n + 1)
    u = np.zeros(n)
    u[1] = (y[2] - y[1]) / (x[2] - x[1]) - (y[1] - y[0]) / (x[1] - x[0])
    u[1] = 6.0 * u[1] * (x[2] - x[1]) / ((x[2] - x[0]) * (x[2] - x[0]))
    d[1] = (2.0 * x[1] - x[0] - x[2]) / (2.0 * x[2] - x[0] - x[1])
    for i in range(2, n - 1):
        sig = (x[i] - x[i - 1]) / (x[i + 1] - x[i - 1])
        p = sig * d[i - 1] + 2.0
        d[i] = (sig - 1.0) / p
        u[i] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]) - (y[i] - y[i - 1]) / (x[i] - x[i - 1])
        u[i] = 6.0 * u[i] / (x[i + 1] - x[i - 1]) - sig * u[i - 1] / p
    sig = (x[n - 1] - x[n - 2]) / (x[n] - x[n - 2])
    p = sig * d[n - 3] + 2.0
    u[n - 1] = (y[n] - y[n - 1]) / (x[n] - x[n - 1]) - (y[n - 1] - y[n - 2]) / (x[n - 1] - x[n - 2])
    u[n - 1] = 6.0 * sig * u[n - 1] / (x[n] - x[n - 2]) - (2.0 * sig - 1.0) * u[n - 2] / p
    p = (1.0 + sig) + (2.0 * sig - 1.0) * d[n - 2]
    d[n - 1] = u[n - 1] / p
    for k in range(n - 2, 1, -1):
        d[k] *= d[k + 1] - u[k] * (x[k + 1] - x[k - 1]) / (x[k + 1] - x[k])
    d[n] = (d[n - 1] - (1.0 - sig) * d[n - 2]) / sig
    sig = 1.0 - (x[2] - x[1]) / (x[2] - x[0])
    d[1] *= d[2] - u[1] / (1.0 - sig)
    d[0] = (d[1] - sig * d[2]) / (1.0 - sig)
    return d


def g4_log_vector_value(x, y, d, e):
    """G4PhysicsVector::LogVectorValue with spline (Interpolation), clamped to the end values outside the nodes."""
    e = np.asarray(e, float)
    idx = np.clip(((np.log(np.clip(e, x[0], x[-1])) - np.log(x[0])) * ((x.size - 1) / np.log(x[-1] / x[0]))).astype(int),
                  0, x.size - 2)
    # the bin search of G4PhysicsVector::GetBin can land one off at a node; take the bin that holds e
    idx = np.where((idx > 0) & (e < x[idx]), idx - 1, idx)
    idx = np.where((idx < x.size - 2) & (e >= x[idx + 1]), idx + 1, idx)
    x1, dl = x[idx], x[idx + 1] - x[idx]
    b = (e - x1) / dl
    res = y[idx] + b * (y[idx + 1] - y[idx])
    res = res + b * (b - 1.0) * ((2.0 - b) * d[idx] + (1.0 + b) * d[idx + 1]) * (dl * dl / 6.0)
    return np.where(e <= x[0], y[0], np.where(e >= x[-1], y[-1], res))


def pair_lambda_table(mat, cut=PAIR_MIN_ENERGY, mass=MMU):
    """(nodes, values, second derivatives) of Geant4's muPairProd lambda table [1/mm] for Geant4's e+ production
    cut [MeV] (the model raises it to 4 m_e)."""
    x = g4_log_vector_nodes(max(850.0, 8.0 * mass))
    y = pair_model_rate_per_mm(mat, x, cut, mass)
    y[0] = 0.0                                                   # start from null
    return x, y, g4_spline_second_derivatives(x, y)


_LAMBDA_TABLES = {}


def _lambda_table(mat, cut, mass):
    """pair_lambda_table, built once per material (by content), cut and mass."""
    key = (mat.name, mat.rho, mat.I_eV, tuple(sorted(mat.fractions.items())), mat.sternheimer, mat.state,
           float(cut), float(mass))
    if key not in _LAMBDA_TABLES:
        tables = pair_lambda_table(mat, cut, mass)
        for a in tables:
            a.flags.writeable = False             # shared by every caller: read only
        _LAMBDA_TABLES[key] = tables
    return _LAMBDA_TABLES[key]


def pair_table_factor(mat, tkin, table_cut=PAIR_MIN_ENERGY, mass=MMU):
    """Geant4's lambda table over the model's cross section at tkin, for pairs above table_cut (Geant4's e+
    production cut; below 4 m_e the model takes 4 m_e, so any lower cut gives the same factor)."""
    tkin = np.asarray(tkin, float)
    x, y, d = _lambda_table(mat, table_cut, mass)
    tab = np.maximum(g4_log_vector_value(x, y, d, tkin), 0.0)
    mod = pair_model_rate_per_mm(mat, tkin, table_cut, mass)
    return np.where(mod > 0, tab / np.where(mod > 0, mod, 1.0), 0.0)


def pair_rate_per_mm(mat, tkin, cut, mass=MMU, xs="table", table_cut=PAIR_MIN_ENERGY):
    """Pairs with energy above cut per mm of the material.

    xs="table" (default), as Geant4 tracks: Geant4 selects a pair from the process's lambda table above its
    production cut (pair_lambda_table: nodes at 7 per decade from the model's 0.85 GeV threshold, the first set to
    zero, spline in energy) and samples the pair energy from the model; so the rate above cut is the model's times
    pair_table_factor at table_cut, Geant4's e+ production cut in the material (it matters only above 4 m_e =
    2.04 MeV; at the default the factor is the same for every cut below that). In the first bin (0.85-1.19 GeV) the
    factor is below 1 (0.63 at 0.99 GeV, 0.95 at 1.15 GeV); above 1.2 GeV it is within 1.1 % of 1.
    xs="model": the model's cross section at tkin."""
    if xs not in PAIR_XS:
        raise ValueError(f"xs must be one of {PAIR_XS}")
    rate = pair_model_rate_per_mm(mat, tkin, cut, mass)
    return rate if xs == "model" else rate * pair_table_factor(mat, tkin, table_cut, mass)


class PairTables:
    """G4MuPairProductionModel::MakeSamplingTables for one particle mass: per ZDATPAIR a G4Physics2DVector of the
    cumulative eps dsigma/deps in the scaled energy x (rows: ln kinetic energy) and its sampling
    (FindScaledEnergy, Value, FindLinearX)."""

    def __init__(self, mass=MMU):
        self.mass = mass
        emin, emax = PAIR_TK_MIN, max(PAIR_EMAX, 2 * PAIR_TK_MIN)
        nbine = max(int(PAIR_BINS_PER_DECADE * np.log10(emax / emin)), 3)
        self.ymin = np.log(PAIR_MIN_ENERGY / emin)
        dy = -self.ymin / PAIR_NBINY
        factore = np.exp(np.log(emax / emin) / nbine)
        x = self.ymin + dy * np.arange(PAIR_NBINY + 1)
        x[PAIR_NBINY] = 0.0
        self.x = x
        ke = np.empty(nbine + 1)
        k = emin
        for it in range(nbine + 1):
            ke[it] = k
            k *= factore
            if it + 1 == nbine:
                k = emax
        self.ylog = np.log(ke)
        self.v = np.zeros((len(PAIR_Z), nbine + 1, PAIR_NBINY + 1))     # [iz, energy row, x node]
        i = np.arange(PAIR_NBINY)
        xc = self.ymin + dy * i                    # the model's running x (accumulated there: same to 1e-15)
        for iz, Z in enumerate(PAIR_Z):
            for it, kin in enumerate(ke):
                maxp = pair_max_energy(kin, Z, mass)
                coef = np.log(PAIR_MIN_ENERGY / kin) / self.ymin
                ymax = np.log(maxp / kin) / coef
                fac = (ymax - self.ymin) / dy
                imax = int(fac)
                fac -= imax
                half = np.where(i < imax, 0.5 * dy, fac * dy * 0.5)
                ep = kin * np.exp(coef * (xc + half))
                term = ep * R.pair_dxs(np.full(i.size, kin + mass), ep, Z, mass)
                term = np.where(i < imax, term, np.where(i == imax, fac * term, 0.0))
                self.v[iz, it, 1:] = np.cumsum(term)

    @staticmethod
    def table_pair(Z):
        """(iz1, iz2) of the model's table choice for an element (its loop over ZDATPAIR, quirks included)."""
        Z = int(round(Z))
        iz1 = iz2 = 0
        for iz, zd in enumerate(PAIR_Z):
            if Z == zd:
                iz1 = iz2 = iz
                break
            if Z < zd:
                iz2 = iz
                iz1 = iz - 1 if iz > 0 else iz2
                break
        if iz1 == 0:
            iz1 = iz2 = len(PAIR_Z) - 1
        return iz1, iz2

    def _bin(self, z, nodes):
        """G4Physics2DVector::FindBin."""
        return np.clip(np.searchsorted(nodes, z, side="left") - 1, 0, len(nodes) - 2)

    def value(self, iz, xx, yy):
        """G4Physics2DVector::Value (bilinear, clamped to the table)."""
        x = np.clip(xx, self.x[0], self.x[-1])
        y = np.clip(yy, self.ylog[0], self.ylog[-1])
        ix, iy = self._bin(x, self.x), self._bin(y, self.ylog)
        x1, x2, y1, y2 = self.x[ix], self.x[ix + 1], self.ylog[iy], self.ylog[iy + 1]
        v = self.v[iz]
        return ((y2 - y) * (v[iy, ix] * (x2 - x) + v[iy, ix + 1] * (x - x1))
                + (y - y1) * (v[iy + 1, ix] * (x2 - x) + v[iy + 1, ix + 1] * (x - x1))) / ((x2 - x1) * (y2 - y1))

    def _interp_x(self, iz, iy, rand):
        """G4Physics2DVector::InterpolateLinearX on the rows iy [n] of table iz for fractions rand [n]."""
        res = np.empty(rand.size)
        for r in np.unique(iy):
            m = iy == r
            row = self.v[iz, r]
            y = rand[m] * row[-1]
            n3 = np.clip(np.searchsorted(row, y, side="left"), 1, row.size - 1)
            n1 = n3 - 1
            v1, v3 = row[n1], row[n3]
            d = v3 - v1
            res[m] = self.x[n1] + np.where(d > 0, (y - v1) * (self.x[n3] - self.x[n1]) / np.where(d > 0, d, 1.0), 0.0)
        return res

    def find_linear_x(self, iz, rand, yy):
        """G4Physics2DVector::FindLinearX."""
        y = np.clip(yy, self.ylog[0], self.ylog[-1])
        iy = self._bin(y, self.ylog)
        rand = np.asarray(rand, float)
        x1 = self._interp_x(iz, iy, rand)
        x2 = self._interp_x(iz, iy + 1, rand)
        d = self.ylog[iy + 1] - self.ylog[iy]
        return x1 + np.where(d != 0, (x2 - x1) * (y - self.ylog[iy]) / np.where(d != 0, d, 1.0), 0.0)

    def find_scaled_energy(self, iz, rand, logt, yymin, yymax):
        """G4MuPairProductionModel::FindScaledEnergy."""
        pmin = self.value(iz, yymin, logt)
        pmax = self.value(iz, yymax, logt)
        p0 = self.value(iz, 0.0, logt)
        return self.find_linear_x(iz, (pmin + rand * (pmax - pmin)) / p0, logt)


_PAIR_TABLES = {}


def pair_tables(mass=MMU):
    """Cached PairTables of a particle mass."""
    k = float(mass)
    if k not in _PAIR_TABLES:
        _PAIR_TABLES[k] = PairTables(mass)
    return _PAIR_TABLES[k]


def sample_pair_energy(rng, tkin, Z, cut, mass=MMU, tables=None):
    """The pair energy [MeV] of G4MuPairProductionModel::SampleSecondaries on element Z, for pairs above cut (the
    model's loop: at most 10 draws, the last kept)."""
    t = pair_tables(mass) if tables is None else tables
    tkin, cut = np.broadcast_arrays(np.asarray(tkin, float), np.asarray(cut, float))
    tkin, cut = tkin.ravel(), cut.ravel()
    maxe = pair_max_energy(tkin, Z, mass)
    mine = np.maximum(cut, PAIR_MIN_ENERGY)
    live = (mine < maxe) & (tkin > PAIR_TK_MIN)
    tk = np.where(live, tkin, 2 * PAIR_TK_MIN)
    mine_ = np.where(live, mine, 1.0)
    maxe_ = np.where(live, maxe, 2.0)
    coeff = np.log(PAIR_MIN_ENERGY / tk) / t.ymin
    yymin = np.log(mine_ / tk) / coeff
    yymax = np.log(maxe_ / tk) / coeff
    logt = np.log(tk)
    iz1, iz2 = t.table_pair(Z)
    out = np.zeros(tkin.size)
    todo = np.arange(tkin.size)
    for _ in range(10):
        if todo.size == 0:
            break
        r = rng.random(todo.size)
        x = t.find_scaled_energy(iz1, r, logt[todo], yymin[todo], yymax[todo])
        if iz1 != iz2:
            x2 = t.find_scaled_energy(iz2, r, logt[todo], yymin[todo], yymax[todo])
            lz1, lz2, lz = np.log(PAIR_Z[iz1]), np.log(PAIR_Z[iz2]), np.log(float(round(Z)))
            x = x + (x2 - x) * (lz - lz1) / (lz2 - lz1)
        e = tk[todo] * np.exp(x * coeff[todo])
        out[todo] = e
        bad = (e < mine_[todo]) | (e > maxe_[todo])
        todo = todo[bad]
    return np.where(live, out, 0.0)


def sample_pair(rng, mat, tkin, cut, mass=MMU):
    """G4MuPairProductionModel::SampleSecondaries for pairs above cut: dict of the e- and e+ kinetic energies
    [MeV] (ke_minus, ke_plus), the cosines of their angles to the muon (cos_minus, cos_plus), the azimuth of the
    electron (phi; the positron's is phi + pi) and Z. Lanes with no pair allowed have zero energies."""
    tkin, cut = np.broadcast_arrays(np.asarray(tkin, float), np.asarray(cut, float))
    tkin, cut = tkin.ravel(), cut.ravel()
    atoms = _atoms(mat)
    partial = np.stack([n * pair_xs_atom(tkin, Z, cut, mass) for Z, A, n in atoms])
    live = partial.sum(axis=0) > 0
    iel = _choose_element(rng, mat, partial)
    eps = np.zeros(tkin.size)
    Zs = np.zeros(tkin.size)
    for i, (Z, A, n) in enumerate(atoms):
        m = live & (iel == i)
        if m.any():
            eps[m] = sample_pair_energy(rng, tkin[m], Z, cut[m], mass)
            Zs[m] = Z
    live &= eps > 0
    tot = tkin + mass
    eps_ = np.where(live, eps, 2 * PAIR_MIN_ENERGY)
    rmax = (1.0 - 6.0 * mass * mass / (tot * np.maximum(tot - eps_, 1e-300))) * np.sqrt(1.0 - PAIR_MIN_ENERGY / eps_)
    r = rmax * (2.0 * rng.random(tkin.size) - 1.0)
    e_minus = (1.0 - r) * eps_ * 0.5
    e_plus = eps_ - e_minus
    phi = 2.0 * np.pi * rng.random(tkin.size)
    tk_ = np.where(live, tkin, 2 * PAIR_TK_MIN)
    u1 = rng.random(tkin.size)
    u2 = rng.random(tkin.size)
    c_minus, c_plus = mephi_cost(u1, tk_, eps_, mass), mephi_cost(u2, tk_, eps_, mass)
    z = lambda a, fill=0.0: np.where(live, a, fill)
    return dict(ke_minus=z(np.maximum(e_minus - ME, 0.0)), ke_plus=z(np.maximum(e_plus - ME, 0.0)),
                cos_minus=z(c_minus, 1.0), cos_plus=z(c_plus, 1.0), omc_minus=z(mephi_omc(u1, tk_, eps_, mass)),
                omc_plus=z(mephi_omc(u2, tk_, eps_, mass)), phi=phi, Z=z(Zs))


# --- decay in flight ------------------------------------------------------------------------------------------------

def michel_rest(rng, n, mass=MMU):
    """G4MuonDecayChannel::DecayIt, electron only: (kinetic energy [MeV], unit direction [n, 3]) in the muon rest
    frame. Ee is uniform, the antineutrino fraction x from x(1 - x) on [0, 1 + me^2/m^2], kept when x >= 1 - Ee."""
    xmax = 1.0 + ME * ME / (mass * mass)
    emax = mass / 2.0 - ME
    ee = np.empty(n)
    todo = np.arange(n)
    for _ in range(MAX_TRIES):
        if todo.size == 0:
            break
        e = rng.random(todo.size)
        x = np.empty(todo.size)
        inner = np.arange(todo.size)
        for _ in range(MAX_TRIES):
            if inner.size == 0:
                break
            xx = xmax * rng.random(inner.size)
            ok = rng.random(inner.size) <= xx * (1.0 - xx)
            x[inner[ok]] = xx[ok]
            inner = inner[~ok]
        ok = x >= 1.0 - e
        ee[todo[ok]] = e[ok]
        todo = todo[~ok]
    if todo.size:
        raise RuntimeError("Michel sampling did not converge")
    cost = 2.0 * rng.random(n) - 1.0
    phi = 2.0 * np.pi * rng.random(n)
    sint = np.sqrt(1.0 - cost * cost)
    return ee * emax, np.stack([sint * np.cos(phi), sint * np.sin(phi), cost], axis=-1)


def boost(e, p3, beta3):
    """Lorentz boost of (e, p3 [n, 3]) by the velocity beta3 [n, 3] (G4DecayProducts::Boost): returns (e', p3')."""
    b2 = np.sum(beta3 * beta3, axis=-1)
    gam = 1.0 / np.sqrt(1.0 - b2)
    bp = np.sum(beta3 * p3, axis=-1)
    g2 = np.where(b2 > 0, (gam - 1.0) / np.where(b2 > 0, b2, 1.0), 0.0)
    p_new = p3 + (g2 * bp + gam * e)[:, None] * beta3
    return gam * (e + bp), p_new


def sample_decay(rng, p_mu, mass=MMU):
    """Electron (or positron) of a muon decay in flight: muon momenta p_mu [n, 3] (MeV/c) -> (kinetic energy [MeV],
    momentum [n, 3]) in the lab."""
    p_mu = np.asarray(p_mu, float).reshape(-1, 3)
    n = p_mu.shape[0]
    ke, u = michel_rest(rng, n, mass)
    pe = np.sqrt(ke * (ke + 2.0 * ME))
    emu = np.sqrt(np.sum(p_mu * p_mu, axis=-1) + mass * mass)
    e_lab, p_lab = boost(ke + ME, pe[:, None] * u, p_mu / emu[:, None])
    return e_lab - ME, p_lab


def proper_time_before(rng, n, window, tau=TAU_MU_NS):
    """Decay proper time [ns] conditioned on a decay before `window` [ns] (inverse CDF of the truncated exponential)
    and that probability, 1 - exp(-window / tau)."""
    prob = -np.expm1(-window / tau)
    return -tau * np.log1p(-rng.random(n) * prob), prob
