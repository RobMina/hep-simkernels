"""Muons at rest as in Geant4 11.3.2: mu+ decay at rest and mu- stopping (atomic capture, bound decay or capture).

mu+ (G4Decay at rest with G4MuonDecayChannel, the default decay table of G4MuonPlus): the decay time is exponential
with the G4MuonPlus lifetime (2196.98 ns); the positron's kinetic energy is Ee * EMax (EMax = m_mu / 2 - m_e) with Ee
drawn by G4MuonDecayChannel::DecayIt's nested loops (Ee uniform, the anti-neutrino fraction from x(1 - x) on
[0, xmax], kept when it is at least 1 - Ee: the pure V-A Michel spectrum Ee^2 (3 - 2 Ee), no polarisation, no
radiative corrections); its direction is isotropic (the decay plane is turned by a random rotation).

mu- (G4MuonMinusCapture, a G4HadronStoppingProcess, whose at-rest step length is 0, so it always wins over decay):
1. the nucleus: G4ElementSelector, the Fermi-Teller Z law (weight Z n_i per element, 0.66 Z n_i for the halogens,
   0.56 Z n_i for oxygen), then an isotope by natural abundance (``ISOTOPES``, Geant4's NIST abundances);
2. the K-shell binding energy K: G4EmCaptureCascade's sum of the cascade transitions, which telescopes to its K-level
   energy of Z (``k_level_energy``, the 28-point table interpolated in E / Z^2). The cascade emits that energy
   exactly once per stop, at the stop time, as X-rays and Auger electrons (0.45 MeV in Al; 10.4 MeV in Pb, whose
   2p -> 1s X-ray alone is about 5.7 MeV);
3. G4MuonMinusBoundDecay: capture rate lambda_c (Suzuki, Measday, Roalsvig 1987 table by (Z, A), else the
   Goulard-Primakoff formula with the Ford-Wills Zeff) and bound decay rate lambda_d (Huff factor: von Baeyer-Leiter
   for Z < 14, the empirical fit above); time exponential in lambda_c + lambda_d; capture with probability
   lambda_c / (lambda_c + lambda_d), else decay;
4. the decay electron: x uniform on [2 m_e / m_mu, 1 + m_e^2 / m_mu^2], kept with probability (3 - 2x) x^2, energy
   x m_mu / 2 in the rest frame of a muon moving with kinetic energy K in a random direction, isotropic there, boosted,
   kinetic energy E - m_e - 2K; repeated (muon direction, x and electron direction all redrawn, so the same
   distribution) while that energy or the neutrino pair's mass squared is negative. The 2K deficit is Geant4's and
   balances the stop: the neutrino pair takes E_mu - E_b = m_mu - T - m_e - K, so m_mu = K (cascade) + T + m_e +
   neutrinos; G4MuonMinusBoundDecay deposits nothing locally and ignores the nuclear recoil.

Not produced (the caller decides what they are worth): the cascade's X-rays and Auger electrons (each below about
0.5 MeV in Al), the neutrinos, and the nuclear-capture products (Bertini in Geant4's G4MuonMinusCapture). The
nuclear mass in the Z < 14 Huff term is A atomic mass units, not G4NucleiProperties' mass: the term it enters moves
lambda_d by less than 1e-6. Isotope abundances are G4NistElementBuilder's (Geant4 11.3.2) for every element of
materials.ELEMENTS; a material with an element outside ``ISOTOPES`` is refused. Energies in MeV, times in ns. Draws
use numpy Generators, so they differ from Geant4's; the distributions do not."""
from typing import NamedTuple

import numpy as np

from .eloss import ALPHA, ME, MMU
from .materials import ELEMENTS

__all__ = ["MU_PLUS_LIFETIME_NS", "FREE_DECAY_RATE", "CAPTURE_RATES", "ISOTOPES", "capture_rate", "bound_decay_rate",
           "muon_zeff", "k_level_energy", "nucleus_weights", "select_nucleus", "michel_fraction", "mu_plus_decay",
           "bound_electron", "MuMinusAtRest", "mu_minus_at_rest", "AtRest", "at_rest"]

MU_PLUS_LIFETIME_NS = 2196.98            # G4MuonPlus (and G4MuonMinus) lifetime
FREE_DECAY_RATE = 0.45517005e-3          # 1/ns, G4MuonMinusBoundDecay's free muon decay rate (PDG 2012)
AMU = 931.49410242                        # MeV, nuclear mass in the Z < 14 Huff term (see the module docstring)
EMAX = MMU / 2 - ME                       # G4MuonDecayChannel's EMax
XMAX = 1.0 + ME * ME / (MMU * MMU)        # G4MuonDecayChannel and G4MuonMinusBoundDecay xmax
XMIN_BOUND = 2.0 * ME / MMU               # G4MuonMinusBoundDecay xmin
MAX_LOOP = 1000                           # G4MuonDecayChannel's loop caps

# (Z, A) -> capture rate [1/us]: G4MuonMinusBoundDecay::GetMuonCaptureRate's table (Suzuki, Measday, Roalsvig,
# Phys. Rev. C 35 (1987) 2212; H from PRL 99 (2007) 032002; He from Measday, Phys. Rep. 354 (2001) 243)
CAPTURE_RATES = {
    (1, 1): 0.000725, (2, 3): 0.002149, (2, 4): 0.000356, (3, 6): 0.004647, (3, 7): 0.002229, (4, 9): 0.006107,
    (5, 10): 0.02757, (5, 11): 0.02188, (6, 12): 0.03807, (6, 13): 0.03474, (7, 14): 0.06885, (8, 16): 0.10242,
    (8, 18): 0.0880, (9, 19): 0.22905, (10, 20): 0.2288, (11, 23): 0.3773, (12, 24): 0.4823, (13, 27): 0.6985,
    (14, 28): 0.8656, (15, 31): 1.1681, (16, 32): 1.3510, (17, 35): 1.800, (17, 37): 1.250, (18, 40): 1.2727,
    (19, 39): 1.8492, (20, 40): 2.5359, (21, 45): 2.711, (22, 48): 2.5908, (23, 51): 3.073, (24, 50): 3.825,
    (24, 52): 3.465, (24, 53): 3.297, (24, 54): 3.057, (25, 55): 3.900, (26, 56): 4.408, (27, 59): 4.945,
    (28, 58): 6.11, (28, 60): 5.56, (28, 62): 4.72, (29, 63): 5.691, (30, 66): 5.806, (31, 69): 5.700,
    (32, 72): 5.561, (33, 75): 6.094, (34, 80): 5.687, (35, 79): 7.223, (35, 81): 7.547, (37, 85): 6.89,
    (38, 88): 6.93, (39, 89): 7.89, (40, 91): 8.620, (41, 93): 10.38, (42, 96): 9.298, (45, 103): 10.010,
    (46, 106): 10.000, (47, 107): 10.869, (48, 112): 10.624, (49, 115): 11.38, (50, 119): 10.60, (51, 121): 10.40,
    (52, 128): 9.174, (53, 127): 11.276, (55, 133): 10.98, (56, 138): 10.112, (57, 139): 10.71, (58, 140): 11.501,
    (59, 141): 13.45, (60, 144): 12.35, (62, 150): 12.22, (64, 157): 12.00, (65, 159): 12.73, (66, 163): 12.29,
    (67, 165): 12.95, (68, 167): 13.04, (72, 178): 13.03, (73, 181): 12.86, (74, 184): 12.76, (79, 197): 13.35,
    (80, 201): 12.74, (81, 205): 13.85, (82, 207): 13.295, (83, 209): 13.238, (90, 232): 12.555, (92, 238): 12.592,
    (92, 233): 14.27, (92, 235): 13.470, (92, 236): 13.90, (93, 237): 13.58, (94, 239): 13.90, (94, 242): 12.86}

# Zeff of the muonic 1s orbit, Z = 0..100 (G4MuonMinusBoundDecay::GetMuonZeff: Suzuki et al., else Ford and Wills)
_ZEFF = (
    0.,
    1.00, 1.98, 2.94, 3.89, 4.81, 5.72, 6.61, 7.49, 8.32, 9.14,
    9.95, 10.69, 11.48, 12.22, 12.90, 13.64, 14.24, 14.89, 15.53, 16.15,
    16.77, 17.38, 18.04, 18.49, 19.06, 19.59, 20.13, 20.66, 21.12, 21.61,
    22.02, 22.43, 22.84, 23.24, 23.65, 24.06, 24.47, 24.85, 25.23, 25.61,
    25.99, 26.37, 26.69, 27.00, 27.32, 27.63, 27.95, 28.20, 28.42, 28.64,
    28.79, 29.03, 29.27, 29.51, 29.75, 29.99, 30.22, 30.36, 30.53, 30.69,
    30.85, 31.01, 31.18, 31.34, 31.48, 31.62, 31.76, 31.90, 32.05, 32.19,
    32.33, 32.47, 32.61, 32.76, 32.94, 33.11, 33.29, 33.46, 33.64, 33.81,
    34.21, 34.18, 34.00, 34.10, 34.21, 34.31, 34.42, 34.52, 34.63, 34.73,
    34.84, 34.94, 35.05, 35.16, 35.25, 35.36, 35.46, 35.57, 35.67, 35.78)

# G4EmCaptureCascade: K-level energies [MeV] at these Z, interpolated in E / Z^2 between them
_K_Z = (1, 2, 4, 6, 8, 11, 14, 17, 18, 21, 24, 26, 29, 32, 38, 40, 41, 44, 49, 53, 55, 60, 65, 70, 75, 81, 85, 92)
_K_E = (0.00275, 0.011, 0.043, 0.098, 0.173, 0.326, 0.524, 0.765, 0.853, 1.146, 1.472, 1.708, 2.081, 2.475, 3.323,
        3.627, 3.779, 4.237, 5.016, 5.647, 5.966, 6.793, 7.602, 8.421, 9.249, 10.222, 10.923, 11.984)


def _k_levels():
    e = np.zeros(93)
    e[1] = _K_E[0]
    for (z1, e1), (z2, e2) in zip(zip(_K_Z, _K_E), zip(_K_Z[1:], _K_E[1:])):
        y1, y2 = e1 / z1 ** 2, e2 / z2 ** 2
        for z in range(z1 + 1, z2):
            e[z] = (y1 + (y2 - y1) * (z - z1) / (z2 - z1)) * z * z
        e[z2] = e2
    return e


_K_LEVEL = _k_levels()

# Natural isotopic abundances as Geant4 11.3.2 builds its NIST elements (G4NistElementBuilder: the isotopes with a
# nonzero abundance, in percent, normalised to their sum at use), for every element of materials.ELEMENTS:
# Z -> ((A, abundance %), ...)
ISOTOPES = {
    1: ((1, 99.9885), (2, 0.0115)), 5: ((10, 19.9), (11, 80.1)), 6: ((12, 98.93), (13, 1.07)), 7: ((14, 99.632),
    (15, 0.368)), 8: ((16, 99.757), (17, 0.038), (18, 0.205)), 9: ((19, 100),), 11: ((23, 100),), 12: ((24, 78.99),
    (25, 10), (26, 11.01)), 13: ((27, 100),), 14: ((28, 92.2297), (29, 4.6832), (30, 3.0872)), 15: ((31, 100),), 16:
    ((32, 94.93), (33, 0.76), (34, 4.29), (36, 0.02)), 17: ((35, 75.78), (37, 24.22)), 18: ((36, 0.3365), (38,
    0.0632), (40, 99.6003)), 19: ((39, 93.2581), (40, 0.0117), (41, 6.7302)), 20: ((40, 96.941), (42, 0.647), (43,
    0.135), (44, 2.086), (46, 0.004), (48, 0.187)), 22: ((46, 8.25), (47, 7.44), (48, 73.72), (49, 5.41), (50,
    5.18)), 23: ((50, 0.25), (51, 99.75)), 24: ((50, 4.345), (52, 83.789), (53, 9.501), (54, 2.365)), 25: ((55,
    100),), 26: ((54, 5.845), (56, 91.754), (57, 2.119), (58, 0.282)), 28: ((58, 68.0769), (60, 26.2231), (61,
    1.1399), (62, 3.6345), (64, 0.9256)), 29: ((63, 69.17), (65, 30.83)), 30: ((64, 48.63), (66, 27.9), (67, 4.1),
    (68, 18.75), (70, 0.62)), 39: ((89, 100),), 41: ((93, 100),), 42: ((92, 14.84), (94, 9.25), (95, 15.92), (96,
    16.68), (97, 9.55), (98, 24.13), (100, 9.63)), 47: ((107, 51.839), (109, 48.161)), 50: ((112, 0.97), (114,
    0.66), (115, 0.34), (116, 14.54), (117, 7.68), (118, 24.22), (119, 8.59), (120, 32.58), (122, 4.63), (124,
    5.79)), 51: ((121, 57.21), (123, 42.79)), 53: ((127, 100),), 55: ((133, 100),), 58: ((136, 0.185), (138, 0.251),
    (140, 88.45), (142, 11.114)), 71: ((175, 97.41), (176, 2.59)), 74: ((180, 0.12), (182, 26.5), (183, 14.31),
    (184, 30.64), (186, 28.43)), 79: ((197, 100),), 82: ((204, 1.4), (206, 24.1), (207, 22.1), (208, 52.4))}


def muon_zeff(Z):
    """Zeff of the muonic 1s orbit (Z clipped to 1..100)."""
    return np.asarray(_ZEFF)[np.clip(np.asarray(Z), 1, 100)]


def k_level_energy(Z):
    """K-shell binding energy of the muonic atom [MeV], G4EmCaptureCascade (Z above 92 takes Z = 92)."""
    return _K_LEVEL[np.minimum(np.asarray(Z), 92)]


def _goulard_primakoff(Z, A):
    zeff2 = muon_zeff(Z) ** 2
    xmu = zeff2 * 2.663e-5
    a2ze = 0.5 * A / Z
    r2 = 1.0 - xmu
    return 875.e-9 * zeff2 * zeff2 * r2 * r2 * (1.0 - (1.0 - xmu) * .75704) * (
        a2ze * -0.03 + 1.0 - (a2ze - 1.0) * -0.25 - (2 * (A - Z) + np.abs(a2ze - 1.)) * 3.24 / (A * 4))


def capture_rate(Z, A):
    """Nuclear capture rate of a mu- in the 1s orbit of (Z, A) [1/ns]: the table (1/us) where it has (Z, A), else
    Goulard-Primakoff, whose constant 875e-9 makes the formula's value a rate in Geant4's internal 1/ns."""
    Z, A = np.broadcast_arrays(np.asarray(Z, int), np.asarray(A, int))
    pairs, inv = np.unique(np.stack([Z.ravel(), A.ravel()], axis=1), axis=0, return_inverse=True)
    rates = np.empty(len(pairs))
    for k, (z, a) in enumerate(pairs):
        rate = CAPTURE_RATES.get((int(z), int(a)))
        rates[k] = rate * 1e-3 if rate is not None else float(_goulard_primakoff(int(z), float(a)))
    return rates[np.ravel(inv)].reshape(Z.shape)


def bound_decay_rate(Z, A):
    """Decay rate of a mu- in the 1s orbit [1/ns], G4MuonMinusBoundDecay::GetMuonDecayRate (Z = 0: free)."""
    Z, A = np.broadcast_arrays(np.asarray(Z, float), np.asarray(A, float))
    x = Z * ALPHA
    low = 1.0 - x * x * (0.5 + 0.06 * MMU / np.maximum(A * AMU, 1.0))
    high = 1.0 - x * x * (0.868699 - x * 0.708985)
    return FREE_DECAY_RATE * np.where(Z < 14, low, high)


def nucleus_weights(mat):
    """(Z, A, cumulative probability) of every isotope of a material's elements under G4ElementSelector. The elements'
    Z and molar mass come from the material's own ``elements`` table when it has one, else materials.ELEMENTS."""
    za = getattr(mat, "elements", None) or ELEMENTS
    zs, As, ps = [], [], []
    for sym, w in mat.fractions.items():
        z, amass = za[sym]
        z = int(round(z))
        n = w / amass                                     # atoms per unit mass, up to a constant
        f = 0.66 if z in (9, 17, 35, 53, 85) else 0.56 if z == 8 else 1.0
        if z not in ISOTOPES:
            raise KeyError(f"material {getattr(mat, 'name', mat)!r}: element {sym} (Z = {z}) has no isotopes in "
                           "mustop.ISOTOPES (add Geant4's G4NistElementBuilder abundances)")
        isos = ISOTOPES[z]
        tot = sum(ab for _, ab in isos)
        for a, ab in isos:
            zs.append(z)
            As.append(a)
            ps.append(f * z * n * ab / tot)
    p = np.cumsum(ps)
    return np.array(zs), np.array(As), p / p[-1]


def select_nucleus(rng, mat, n):
    """(Z, A) of n mu- captured in material mat (G4ElementSelector with natural isotopes)."""
    zs, As, cum = nucleus_weights(mat)
    i = np.minimum(np.searchsorted(cum, rng.random(n)), cum.size - 1)
    return zs[i], As[i]


def _isotropic(rng, n):
    cost = 2.0 * rng.random(n) - 1.0
    phi = 2.0 * np.pi * rng.random(n)
    sint = np.sqrt((1 - cost) * (1 + cost))
    return np.stack([sint * np.cos(phi), sint * np.sin(phi), cost], axis=1)


def michel_fraction(rng, n):
    """Positron energy fraction Ee of G4MuonDecayChannel::DecayIt (kinetic energy Ee * EMAX)."""
    ee = np.empty(n)
    todo = np.arange(n)
    for _ in range(MAX_LOOP):
        if not todo.size:
            break
        k = todo.size
        e = rng.random(k)
        x = np.full(k, XMAX)
        pend = np.arange(k)
        for _ in range(MAX_LOOP):                         # inner loop: x from x(1 - x) on [0, xmax]
            if not pend.size:
                break
            xc = XMAX * rng.random(pend.size)
            ok = rng.random(pend.size) <= xc * (1.0 - xc)
            x[pend[ok]] = xc[ok]
            pend = pend[~ok]
        keep = x >= 1.0 - e
        ee[todo] = e                                      # after MAX_LOOP Geant4 keeps the last Ee (not reached)
        todo = todo[~keep]
    return ee


def mu_plus_decay(rng, n):
    """(time [ns], positron kinetic energy [MeV], direction (n, 3)) of n mu+ decaying at rest."""
    t = -np.log(1.0 - rng.random(n)) * MU_PLUS_LIFETIME_NS
    return t, michel_fraction(rng, n) * EMAX, _isotropic(rng, n)


def _boost(E, p, beta):
    """Boost four-vectors (E, p) by velocity beta (n, 3), as CLHEP HepLorentzVector::boost."""
    b2 = (beta * beta).sum(1)
    gamma = 1.0 / np.sqrt(1.0 - b2)
    bp = (beta * p).sum(1)
    gamma2 = np.where(b2 > 0, (gamma - 1.0) / np.where(b2 > 0, b2, 1.0), 0.0)
    pn = p + (gamma2 * bp + gamma * E)[:, None] * beta
    return gamma * (E + bp), pn


def bound_electron(rng, K):
    """Decay electron of a mu- bound with energy K [MeV] (per lane): (kinetic energy, direction), as
    G4MuonMinusBoundDecay::ApplyYourself."""
    K = np.asarray(K, float)
    n = K.size
    Tout = np.empty(n)
    dout = np.empty((n, 3))
    todo = np.arange(n)
    while todo.size:
        k = todo.size
        Kt = K[todo]
        pmu = np.sqrt(Kt * (Kt + 2.0 * MMU))
        emu = Kt + MMU
        mdir = _isotropic(rng, k)
        beta = mdir * (pmu / emu)[:, None]
        x = np.empty(k)
        pend = np.arange(k)
        while pend.size:                                  # x on [xmin, xmax] with weight (3 - 2x) x^2
            xc = XMIN_BOUND + (XMAX - XMIN_BOUND) * rng.random(pend.size)
            ok = rng.random(pend.size) <= (3.0 - 2.0 * xc) * xc * xc
            x[pend[ok]] = xc[ok]
            pend = pend[~ok]
        Ee = x * MMU * 0.5
        low = Ee <= ME
        Pe = np.where(low, 0.0, np.sqrt(np.maximum(Ee * Ee - ME * ME, 0.0)))
        Ee = np.where(low, ME, Ee)
        edir = _isotropic(rng, k)
        Eb, pb = _boost(Ee, edir * Pe[:, None], beta)
        T = Eb - ME - 2.0 * Kt
        nn_e = emu - Eb
        nn_p = mdir * pmu[:, None] - pb
        ecm = nn_e * nn_e - (nn_p * nn_p).sum(1)
        ok = (T >= 0.0) & (ecm >= 0.0)
        Tout[todo[ok]] = T[ok]
        pn = np.linalg.norm(pb[ok], axis=1, keepdims=True)
        dout[todo[ok]] = pb[ok] / np.where(pn > 0, pn, 1.0)
        todo = todo[~ok]
    return Tout, dout


class MuMinusAtRest(NamedTuple):
    Z: np.ndarray
    A: np.ndarray
    time: np.ndarray        # ns after the stop: decay or capture time
    decayed: np.ndarray     # bound decay (else nuclear capture)
    T: np.ndarray           # decay electron kinetic energy [MeV] (0 where captured)
    direction: np.ndarray   # (n, 3) decay electron direction (0 where captured)


def mu_minus_at_rest(rng, mat, n=None, Z=None, A=None):
    """n mu- stopping in material mat (or on given nuclei Z, A): nucleus, time, decay or capture, decay electron."""
    if Z is None:
        Z, A = select_nucleus(rng, mat, n)
    Z, A = np.broadcast_arrays(np.atleast_1d(np.asarray(Z, int)), np.atleast_1d(np.asarray(A, int)))
    if n is not None and Z.size == 1 and n > 1:
        Z, A = np.full(n, Z[0]), np.full(n, A[0])
    lc = capture_rate(Z, A)
    ld = bound_decay_rate(Z, A)
    lam = lc + ld
    t = -np.log(1.0 - rng.random(Z.size)) / lam
    decayed = rng.random(Z.size) * lam >= lc
    T = np.zeros(Z.size)
    d = np.zeros((Z.size, 3))
    if decayed.any():
        T[decayed], d[decayed] = bound_electron(rng, k_level_energy(Z[decayed]))
    return MuMinusAtRest(Z, A, t, decayed, T, d)


class AtRest(NamedTuple):
    time: np.ndarray        # ns after the stop
    electron: np.ndarray    # an e+ (mu+) or e- (mu- bound decay) was made
    pdg: np.ndarray         # -11 (e+), 11 (e-), 0 (captured)
    T: np.ndarray
    direction: np.ndarray
    Z: np.ndarray           # capturing nucleus (0 for mu+)
    A: np.ndarray


def at_rest(rng, charge, mat):
    """Muons stopped in material mat with charges +1 / -1 (array): decay or capture as Geant4 11.3.2."""
    charge = np.atleast_1d(np.asarray(charge))
    if np.any((charge != 1) & (charge != -1)):
        raise ValueError("at_rest: charges must be +1 or -1")
    n = charge.size
    out = AtRest(np.zeros(n), np.zeros(n, bool), np.zeros(n, int), np.zeros(n), np.zeros((n, 3)),
                 np.zeros(n, int), np.zeros(n, int))
    plus = charge > 0
    if plus.any():
        t, T, d = mu_plus_decay(rng, int(plus.sum()))
        out.time[plus], out.T[plus], out.direction[plus] = t, T, d
        out.electron[plus], out.pdg[plus] = True, -11
    minus = ~plus
    if minus.any():
        r = mu_minus_at_rest(rng, mat, int(minus.sum()))
        out.time[minus], out.T[minus], out.direction[minus] = r.time, r.T, r.direction
        out.electron[minus] = r.decayed
        out.pdg[minus] = np.where(r.decayed, 11, 0)
        out.Z[minus], out.A[minus] = r.Z, r.A
    return out
