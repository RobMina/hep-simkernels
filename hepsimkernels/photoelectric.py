"""Photoelectric absorption as Geant4 11.3.2 standard EM (option 0) makes it: G4PhotoElectricEffect with
G4LivermorePhotoElectricModel and that model's default angular generator, G4SauterGavrilaAngularDistribution.

The reference (NumPy, float64); the JAX twin is photoelectric_jax. Units: MeV, mm; cross sections per atom in mm2.
Photon energies are total energies.

What is transcribed, from G4LivermorePhotoElectricModel.cc (11.3.2; the physics is the same in 11.4.0, which changes
only initialisation and memory handling) and the classes it uses:
* ReadData: the five files of an element (formats below), read in the order and with the units of the model;
  `load` keeps them per element (`Element`).
* ComputeCrossSectionPerAtom (`xs_per_atom`): below the last shell's binding energy the energy is raised to it;
  at and above the high-energy threshold (first number of pe-high) the fit sigma = sum_k a_k / E^k (k = 1..6) of the
  last row of pe-high; from the low-energy threshold (first number of pe-low) the same fit from pe-low; below that the
  tabulated sigma E^3 divided by E^3, from pe-cs at and above the K-shell binding energy and from pe-le-cs below it.
  The tables are G4PhysicsFreeVector::Value (linear, or cubic spline where enabled, G4PhysicsVector::Interpolation and
  ComputeSecDerivative1); the bin of an energy on a repeated node (an absorption edge listed twice) is the one below,
  as Geant4's bin search gives (std::lower_bound in BinaryBin, the first matching bin in LogBin).
* SampleSecondaries, shell selection (`select_shell`): in the two fit ranges a uniform times the last row's fit, and
  the first shell open to the photon (E > binding energy) whose cumulative fit row reaches it (the last shell used if
  none does); in the tabulated range a uniform times the total, from which the open shells' tabulated pe-ss-cs values
  are subtracted in file order until it is not positive (or the last component). `shell_probabilities` gives the
  probabilities this rule implies.
* SampleSecondaries, final state (`final_state`): the photon is absorbed; if its energy is below the chosen shell's
  binding energy (pe-high) it is deposited locally and nothing is emitted, else an electron of kinetic energy
  E - binding is emitted and the binding energy is deposited locally.
* G4SauterGavrilaAngularDistribution::SampleDirection (`sauter_gavrila_omc`): the Penelope 2014 sampling of
  1 - cos theta with the rejection loop as written; Geant4 calls it with the photon (the kinetic energy argument is
  unused), so the distribution's energy is the photon energy (at least 1 eV), and above 100 MeV the electron goes
  along the photon. The azimuth is uniform; the direction is turned onto the photon's with CLHEP's rotateUz.
* G4VEmModel::SelectRandomAtom (`select_element`): in a mixture the element is drawn by its share of
  n_atoms * sigma, the first element whose cumulative share reaches a uniform times the total (element 0 otherwise).

Option-0 defaults this follows: fluorescence, Auger and PIXE are off (G4EmLowEParameters::Initialise sets
fluo = false), so the model makes no de-excitation secondaries and the whole binding energy of the shell is deposited
locally; the polarised angular generator is used only with EnablePolarisation (off by default).

Not transcribed: the G4_WATER special case below 13.6 eV (Sandia parametrisation, full absorption); the process-level
tabulation of the cross section above 200 keV (G4PhotoElectricEffect sets SetMinKinEnergyPrim(200 keV), so
G4VEmProcess interpolates a table of the model's values there; the functions here evaluate the model itself).

Data: a Livermore photoelectric directory (`data_directory`: the argument, else $G4LEDATA/livermore/phot_epics2014,
e.g. G4EMLOW 8.8). File formats, from the reader code (ReadData, G4PhysicsVector::Retrieve):
* pe-cs-Z.dat, pe-le-cs-Z.dat: "Emin Emax n", "n", then n pairs "E value": E in MeV, value sigma E^3 in barn MeV^3
  (pe-le-cs only for elements with more than one shell);
* pe-high-Z.dat, pe-low-Z.dat: "n_shells n_used E_threshold", then n_shells rows of 7: the shell's binding energy
  [MeV] and a_1..a_6 [barn MeV^k] of the fit of the cross section summed over shells 0..row;
* pe-ss-cs-Z.dat (only for n_used > 1): n_used blocks "Emin Emax n shell_id", then n pairs "E value" (one shell's
  sigma E^3 in barn MeV^3, no spline).
Which directory Geant4 reads: G4LivermorePhotoElectricModel::FindDirectoryPath takes livermore/phot_epics2014 when
G4EmParameters::LivermoreDataDir() is "livermore" and epics2017/phot otherwise; the default in 11.3.2 and 11.4.0 is
"epics_2017" (G4EmLowEParameters::Initialise). The reader and file names are the same for both; the model enables the
cubic spline on pe-cs only with "livermore". `load(..., spline=None)` follows that rule from the directory name
(spline for a directory named phot_epics2014, linear otherwise).

Uniforms are in [0, 1) (Geant4's G4UniformRand excludes 0; a 0 here can only matter on a measure-zero set).
"""
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .eloss import ME
from . import musecondaries as S

BARN_MM2 = 1e-22                 # 1 barn in mm2 (as gammasec)
ZMAXPE = 101                     # G4LivermorePhotoElectricModel::ZMAXPE: Z from 1 to 100
N_SHELL_LIMIT = 100              # nShellLimit (default; SetLimitNumberOfShells is not called in option 0)
SG_EMIN = 1.0e-6                 # G4SauterGavrilaAngularDistribution: emin = 1 eV
SG_EMAX = 100.0                  # emax = 100 MeV: above, the electron goes along the photon
SG_ROUNDS = 64                   # default rejection rounds of the explicit-uniform sampler (see sauter_gavrila_omc)
DEFAULT_SUBDIR = ("livermore", "phot_epics2014")


class Vector(NamedTuple):
    """G4PhysicsFreeVector: nodes x [MeV], values y, second derivatives d2 (None: linear interpolation)."""
    x: np.ndarray
    y: np.ndarray
    d2: object


class Element(NamedTuple):
    """One element's data as ReadData keeps it. high and low are fParamHigh and fParamLow: [threshold, then n_shells
    rows of (binding energy, a_1..a_6)], energies in MeV, a_k in barn MeV^k; cs and cs_le are the pe-cs and pe-le-cs
    vectors (sigma E^3 in barn MeV^3; cs_le None for a one-shell element); shells the pe-ss-cs vectors in file order
    and shell_ids their shell indices (empty for n_used == 1)."""
    Z: int
    n_shells: int                # fNShells
    n_used: int                  # fNShellsUsed
    high: np.ndarray
    low: np.ndarray
    cs: Vector
    cs_le: object
    shell_ids: np.ndarray
    shells: tuple


# --- reading ---------------------------------------------------------------------------------------------------------

def data_directory(directory=None):
    """The photoelectric data directory: `directory`, else $G4LEDATA/livermore/phot_epics2014."""
    if directory is None:
        root = os.environ.get("G4LEDATA")
        if not root:
            raise FileNotFoundError("no photoelectric data directory: pass one, or set G4LEDATA (the directory "
                                    "holding livermore/phot_epics2014)")
        directory = Path(root).joinpath(*DEFAULT_SUBDIR)
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"photoelectric data directory {directory} does not exist")
    return directory


class _Tokens:
    """Whitespace-separated tokens of a file, read like a C++ ifstream >>."""

    def __init__(self, path):
        self.path = path
        self.tok = Path(path).read_text().split()
        self.i = 0

    def next(self, kind=float):
        if self.i >= len(self.tok):
            raise ValueError(f"{self.path}: file ends early")
        t = self.tok[self.i]
        self.i += 1
        try:
            return kind(t)
        except ValueError:
            raise ValueError(f"{self.path}: cannot read {t!r} as {kind.__name__}") from None


def _retrieve(path):
    """G4PhysicsVector::Retrieve (ascii): "Emin Emax n", "n", n pairs; (x, y) as read."""
    t = _Tokens(path)
    t.next(), t.next()
    n = t.next(int)
    siz = t.next(int)
    if n < 2 or siz != n:
        raise ValueError(f"{path}: bad vector header (n = {n}, size = {siz})")
    xy = np.array([t.next() for _ in range(2 * n)]).reshape(n, 2)
    return xy[:, 0].copy(), xy[:, 1].copy()


def _read_fit(path):
    """pe-high / pe-low: (n_shells, n_used, [threshold, 7 per shell])."""
    t = _Tokens(path)
    n1 = t.next(int)
    n2 = t.next(int)
    n1 = n1 if n1 >= 0 else 0
    n2 = n2 if n2 >= 0 else 0
    par = [t.next()] + [t.next() for _ in range(7 * n1)]
    return n1, n2, np.array(par)


def _read_shells(path, n_used):
    """pe-ss-cs: n_used blocks "Emin Emax n id" + n pairs; (ids, vectors), no spline."""
    t = _Tokens(path)
    ids, vecs = [], []
    for _ in range(n_used):
        t.next(), t.next()
        n3 = t.next(int)
        n4 = t.next(int)
        if n3 < 2:
            raise ValueError(f"{path}: a shell vector needs at least 2 nodes (got {n3})")
        xy = np.array([t.next() for _ in range(2 * n3)]).reshape(n3, 2)
        ids.append(n4)
        vecs.append(Vector(xy[:, 0].copy(), xy[:, 1].copy(), None))
    return np.array(ids, dtype=np.int64), tuple(vecs)


def sec_derivative_base(x, y):
    """G4PhysicsVector::ComputeSecDerivative1 ("not-a-knot", G4SplineType::Base), as written (line for line,
    including its use of secDerivative[n - 3] in the last decomposition step)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = x.size - 1
    d2 = np.zeros(x.size)
    u = np.zeros(n)
    u[1] = (y[2] - y[1]) / (x[2] - x[1]) - (y[1] - y[0]) / (x[1] - x[0])
    u[1] = 6.0 * u[1] * (x[2] - x[1]) / ((x[2] - x[0]) * (x[2] - x[0]))
    d2[1] = (2.0 * x[1] - x[0] - x[2]) / (2.0 * x[2] - x[0] - x[1])
    for i in range(2, n - 1):
        sig = (x[i] - x[i - 1]) / (x[i + 1] - x[i - 1])
        p = sig * d2[i - 1] + 2.0
        d2[i] = (sig - 1.0) / p
        u[i] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]) - (y[i] - y[i - 1]) / (x[i] - x[i - 1])
        u[i] = 6.0 * u[i] / (x[i + 1] - x[i - 1]) - sig * u[i - 1] / p
    sig = (x[n - 1] - x[n - 2]) / (x[n] - x[n - 2])
    p = sig * d2[n - 3] + 2.0
    u[n - 1] = (y[n] - y[n - 1]) / (x[n] - x[n - 1]) - (y[n - 1] - y[n - 2]) / (x[n - 1] - x[n - 2])
    u[n - 1] = 6.0 * sig * u[n - 1] / (x[n] - x[n - 2]) - (2.0 * sig - 1.0) * u[n - 2] / p
    p = (1.0 + sig) + (2.0 * sig - 1.0) * d2[n - 2]
    d2[n - 1] = u[n - 1] / p
    for k in range(n - 2, 1, -1):
        d2[k] *= d2[k + 1] - u[k] * (x[k + 1] - x[k - 1]) / (x[k + 1] - x[k])
    d2[n] = (d2[n - 1] - (1.0 - sig) * d2[n - 2]) / sig
    sig = 1.0 - (x[2] - x[1]) / (x[2] - x[0])
    d2[1] *= d2[2] - u[1] / (1.0 - sig)
    d2[0] = (d2[1] - sig * d2[2]) / (1.0 - sig)
    return d2


def _spline_vector(x, y, spline):
    """G4PhysicsFreeVector(spline) + FillSecondDerivatives(): the spline needs at least 5 nodes and strictly
    increasing energies, else it is disabled."""
    if spline and x.size >= 5 and np.all(np.diff(x) > 0):
        return Vector(x, y, sec_derivative_base(x, y))
    return Vector(x, y, None)


def _files(directory, Z):
    return {k: directory / f"{k}-{Z}.dat" for k in ("pe-cs", "pe-high", "pe-low", "pe-ss-cs", "pe-le-cs")}


def read_element(directory, Z, spline):
    """Element Z from `directory` (ReadData)."""
    Z = int(Z)
    if not 0 < Z < ZMAXPE:
        raise ValueError(f"Z must be in 1..{ZMAXPE - 1}, not {Z}")
    f = _files(directory, Z)

    def need(*keys):
        missing = [f[k].name for k in keys if not f[k].is_file()]
        if missing:
            raise FileNotFoundError(f"no photoelectric data for Z={Z} in {directory}: missing {', '.join(missing)}")

    need("pe-cs", "pe-high", "pe-low")
    cs = _spline_vector(*_retrieve(f["pe-cs"]), spline)
    n1, n2, high = _read_fit(f["pe-high"])
    n1_low, _, low = _read_fit(f["pe-low"])
    if n1 != n1_low:
        # Geant4 keeps n_shells from pe-low (read last) and indexes pe-high with it: refuse such data
        raise ValueError(f"Z={Z}: pe-high has {n1} shells, pe-low {n1_low}")
    if n1 < 1:
        raise ValueError(f"Z={Z}: no shells in {f['pe-high'].name}")
    n2 = min(n2, N_SHELL_LIMIT)
    ids, shells = np.zeros(0, np.int64), ()
    if n2 > 1:
        need("pe-ss-cs")
        ids, shells = _read_shells(f["pe-ss-cs"], n2)
        if np.any(ids < 0) or np.any(ids >= n1):
            raise ValueError(f"Z={Z}: shell ids {ids.tolist()} outside 0..{n1 - 1}")
    cs_le = None
    if n1 > 1:
        need("pe-le-cs")
        cs_le = Vector(*_retrieve(f["pe-le-cs"]), None)
    return Element(Z, n1, n2, high, low, cs, cs_le, ids, shells)


def load(zs, directory=None, spline=None):
    """{Z: Element} for the atomic numbers zs from the photoelectric data directory (data_directory). spline: cubic
    spline on pe-cs (None: as Geant4 couples it to the directory, i.e. for a directory named phot_epics2014). A Z
    whose files are missing raises FileNotFoundError naming them."""
    d = data_directory(directory)
    if spline is None:
        spline = d.name == DEFAULT_SUBDIR[-1]
    return {int(Z): read_element(d, Z, bool(spline)) for Z in dict.fromkeys(int(z) for z in np.atleast_1d(zs))}


def binding_energies(el):
    """Binding energy [MeV] of each shell row (fParamHigh[7 i + 1])."""
    return el.high[1::7][:el.n_shells].copy()


# --- evaluation ------------------------------------------------------------------------------------------------------

def vector_value(v, e):
    """G4PhysicsVector::Value(e): the end values outside (Emin, Emax), else Interpolation in the bin found by
    std::lower_bound (an energy on a repeated node takes the bin below)."""
    e = np.asarray(e, float)
    x, y = v.x, v.y
    i = np.clip(np.searchsorted(x, e, side="left") - 1, 0, x.size - 2)
    x1 = x[i]
    dl = x[i + 1] - x1
    y1 = y[i]
    dy = y[i + 1] - y1
    with np.errstate(divide="ignore", invalid="ignore"):
        b = (e - x1) / dl
        res = y1 + b * dy
        if v.d2 is not None:
            c0 = (2.0 - b) * v.d2[i]
            c1 = (1.0 + b) * v.d2[i + 1]
            res = res + (b * (b - 1.0)) * (c0 + c1) * (dl * dl * (1.0 / 6.0))
    return np.where(e <= x[0], y[0], np.where(e >= x[-1], y[-1], res))


def _fit_xs(p, idx, x1, x2, x3, x4, x5):
    """sum of the six fit terms (without the overall 1/E) of the row whose a_1 is p[idx], as Geant4 writes it."""
    return (p[idx] + x1 * p[idx + 1] + x2 * p[idx + 2] + x3 * p[idx + 3] + x4 * p[idx + 4] + x5 * p[idx + 5])


def xs_per_atom(el, e):
    """ComputeCrossSectionPerAtom [mm2] of element el at photon energies e [MeV]."""
    e = np.asarray(e, float)
    idx = el.n_shells * 7 - 5
    hi, lo = el.high, el.low
    e = np.maximum(e, hi[idx - 1])
    x1 = 1.0 / e
    x2 = x1 * x1
    x3 = x2 * x1
    x4 = x2 * x2
    x5 = x4 * x1
    f_hi = x1 * _fit_xs(hi, idx, x1, x2, x3, x4, x5)
    f_lo = x1 * _fit_xs(lo, idx, x1, x2, x3, x4, x5)
    t_hi = x3 * vector_value(el.cs, e)
    t_lo = x3 * vector_value(el.cs_le, e) if el.cs_le is not None else t_hi
    cs = np.where(e >= hi[0], f_hi, np.where(e >= lo[0], f_lo, np.where(e >= hi[1], t_hi, t_lo)))
    return cs * BARN_MM2


def _sampling_powers(e):
    x1 = 1.0 / e                 # the shell sampling forms the powers as x_{k+1} = x_k * x1
    x2 = x1 * x1
    x3 = x2 * x1
    x4 = x3 * x1
    x5 = x4 * x1
    return x1, x2, x3, x4, x5


def _branches(el, e):
    hi_br = e >= el.high[0]
    lo_br = ~hi_br & (e >= el.low[0])
    return hi_br, lo_br, ~(hi_br | lo_br)


def select_shell(el, e, u):
    """Shell index (row of pe-high) per lane for photon energies e and uniforms u (SampleSecondaries)."""
    e = np.asarray(e, float)
    u = np.asarray(u, float)
    nn = el.n_used
    shell = np.full(e.shape, max(nn - 1, 0), dtype=np.int64)
    if nn <= 1:
        return np.zeros(e.shape, dtype=np.int64)
    hi_br, lo_br, tab_br = _branches(el, e)
    xs = _sampling_powers(e)
    for p, br in ((el.high, hi_br), (el.low, lo_br)):
        cs0 = u * _fit_xs(p, nn * 7 - 5, *xs)
        found = np.zeros(e.shape, bool)
        for s in range(nn):
            idx = s * 7 + 2
            cs = _fit_xs(p, idx, *xs)
            hit = ~found & (e > p[idx - 1]) & (cs >= cs0)
            shell = np.where(br & hit, s, shell)
            found |= hit
    cs = u * np.where(e >= el.high[1], vector_value(el.cs, e),
                      vector_value(el.cs_le, e) if el.cs_le is not None else 0.0)
    done = np.zeros(e.shape, bool)
    for j in range(nn):
        sid = int(el.shell_ids[j])
        cs = np.where(~done & (e > el.low[7 * sid + 1]), cs - vector_value(el.shells[j], e), cs)
        stop = ~done & ((cs <= 0.0) | (j + 1 == nn))
        shell = np.where(tab_br & stop, sid, shell)
        done |= stop
    return shell


def shell_probabilities(el, e):
    """[len(e), n_shells] probability of each shell row under select_shell's rule with a uniform draw."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return _shell_probabilities(el, np.atleast_1d(np.asarray(e, float)))


def _shell_probabilities(el, e):
    nn = el.n_used
    out = np.zeros((e.size, el.n_shells))
    if nn <= 1:
        out[:, 0] = 1.0
        return out
    hi_br, lo_br, tab_br = _branches(el, e)
    xs = _sampling_powers(e)
    for p, br in ((el.high, hi_br), (el.low, lo_br)):
        tot = _fit_xs(p, nn * 7 - 5, *xs)
        m = np.zeros(e.size)                 # largest reach of the earlier open shells, as a fraction of tot
        for s in range(nn):
            idx = s * 7 + 2
            c = np.minimum(_fit_xs(p, idx, *xs) / tot, 1.0)
            ok = e > p[idx - 1]
            out[:, s] += np.where(br & ok, np.maximum(c - m, 0.0), 0.0)
            m = np.where(ok, np.maximum(m, c), m)
        out[:, nn - 1] += np.where(br, 1.0 - m, 0.0)
    tot = np.where(e >= el.high[1], vector_value(el.cs, e),
                   vector_value(el.cs_le, e) if el.cs_le is not None else 0.0)
    prefix = np.zeros(e.size)
    m = np.zeros(e.size)
    for j in range(nn):
        sid = int(el.shell_ids[j])
        ok = e > el.low[7 * sid + 1]
        prefix = np.where(ok, prefix + vector_value(el.shells[j], e), prefix)
        c = np.minimum(prefix / tot, 1.0)
        out[:, sid] += np.where(tab_br, np.maximum(c - m, 0.0), 0.0)
        m = np.maximum(m, c)
    out[:, int(el.shell_ids[nn - 1])] += np.where(tab_br, 1.0 - m, 0.0)
    return out


def sauter_gavrila_omc(e_gamma, u):
    """G4SauterGavrilaAngularDistribution::SampleDirection's 1 - cos theta (tsam) for photon energies e_gamma, with the
    uniforms of the rejection loop u [R, 2, n] (round r: u[r, 0] the proposal, u[r, 1] the test). Returns (tsam,
    round): the accepted round (R where all R rounds were rejected; tsam is then the last proposal), and 0 with
    tsam = 0 above 100 MeV. The acceptance per round is about 1/3 in the non-relativistic limit and at gamma = 2 and
    tends to 1 at high energy, so R = SG_ROUNDS leaves a lane open with probability below 1e-11."""
    e = np.asarray(e_gamma, float)
    u = np.asarray(u, float)
    energy = np.maximum(e, SG_EMIN)
    tau = energy / ME
    gamma = 1.0 + tau
    beta = np.sqrt(tau * (tau + 2.0)) / gamma
    ac = (1.0 - beta) / beta
    a1 = 0.5 * beta * gamma * tau * (gamma - 2.0)
    a2 = ac + 2.0
    gtmax = 2.0 * (a1 + 1.0 / ac)
    R = u.shape[0]
    tsam = np.zeros(e.shape)
    rnd = np.full(e.shape, R, dtype=np.int64)
    done = np.zeros(e.shape, bool)
    for r in range(R):
        rand = u[r, 0]
        t = 2.0 * ac * (2.0 * rand + a2 * np.sqrt(rand)) / (a2 * a2 - 4.0 * rand)
        gtr = (2.0 - t) * (a1 + 1.0 / (ac + t))
        ok = ~done & ~(u[r, 1] * gtmax > gtr)
        tsam = np.where(done, tsam, t)
        rnd = np.where(ok, r, rnd)
        done |= ok
    above = energy > SG_EMAX
    return np.where(above, 0.0, tsam), np.where(above, 0, rnd)


def sauter_gavrila_omc_rng(rng, e_gamma):
    """sauter_gavrila_omc with the rejection loop run to acceptance, uniforms from the numpy Generator rng."""
    e = np.asarray(e_gamma, float)
    tsam = np.zeros(e.shape)
    todo = np.flatnonzero(np.maximum(e, SG_EMIN) <= SG_EMAX)
    while todo.size:
        t, rnd = sauter_gavrila_omc(e[todo], rng.random((1, 2, todo.size)))
        ok = rnd == 0
        tsam[todo[ok]] = t[ok]
        todo = todo[~ok]
    return tsam


def final_state(tables, Z, e, u_shell, omc, u_phi, direction=None):
    """SampleSecondaries for lanes of photon energies e on elements Z (a {Z: Element} from load) given the shell
    uniforms u_shell, the photoelectron's 1 - cos theta to the photon omc (sauter_gavrila_omc) and the azimuth
    uniforms u_phi; direction [n, 3] the photons' unit directions (default +z). dict of shell, emitted (an electron
    leaves: E >= binding energy), ke_e (0 where none), dir_e (unit, about the photon; meaningful where emitted),
    omc_e (as given), edep (energy deposited locally: the binding energy, or E where nothing is emitted)."""
    e = np.asarray(e, float)
    Z = np.broadcast_to(np.asarray(Z, np.int64), e.shape)
    u_shell = np.asarray(u_shell, float)
    shell = np.zeros(e.shape, np.int64)
    b = np.zeros(e.shape)
    for z in np.unique(Z):
        el = tables[int(z)]
        m = Z == z
        shell[m] = select_shell(el, e[m], u_shell[m])
        b[m] = el.high[shell[m] * 7 + 1]
    emitted = e >= b
    ke = np.where(emitted, e - b, 0.0)
    edep = np.where(emitted, b, e)
    n = e.shape[0]
    u = np.tile([0.0, 0.0, 1.0], (n, 1)) if direction is None else np.asarray(direction, float)
    omc = np.asarray(omc, float)
    d = S.direction(None, 2.0 * np.pi * np.asarray(u_phi, float), u, omc)
    return dict(shell=shell, emitted=emitted, ke_e=ke, dir_e=d, omc_e=omc, edep=edep)


def sample_from_uniforms(tables, Z, e, u_shell, u_sg, u_phi, direction=None):
    """final_state with the Sauter-Gavrila draws u_sg [R, 2, n] (sauter_gavrila_omc); adds sg_round and open (an
    emitted electron whose R rejection rounds all failed). The JAX twin's sample_from_uniforms takes the same draws."""
    omc, rnd = sauter_gavrila_omc(e, u_sg)
    out = final_state(tables, Z, e, u_shell, omc, u_phi, direction)
    out["sg_round"] = rnd
    out["open"] = out["emitted"] & (rnd >= np.asarray(u_sg).shape[0])
    return out


def sample(rng, tables, Z, e, direction=None):
    """final_state with every draw from the numpy Generator rng (the angular rejection loop runs to acceptance)."""
    e = np.asarray(e, float)
    u_shell = rng.random(e.shape)
    omc = sauter_gavrila_omc_rng(rng, e)
    return final_state(tables, Z, e, u_shell, omc, rng.random(e.shape), direction)


# --- mixtures --------------------------------------------------------------------------------------------------------

def xs_per_volume(tables, e, zs, n_atoms):
    """Macroscopic cross section [1/mm] sum_i n_atoms[i] sigma_i(e) (G4VEmModel::CrossSectionPerVolume) for elements
    zs with atom densities n_atoms [1/mm3] ([k] or [n, k])."""
    e = np.asarray(e, float)
    na = np.broadcast_to(np.asarray(n_atoms, float), e.shape + (len(zs),))
    return sum(na[..., i] * xs_per_atom(tables[int(z)], e) for i, z in enumerate(zs))


def select_element(tables, u, e, zs, n_atoms):
    """G4VEmModel::SelectRandomAtom: index into zs per lane, the first element whose cumulative n_atoms * sigma
    reaches u times the total (0 if none does)."""
    e = np.asarray(e, float)
    na = np.broadcast_to(np.asarray(n_atoms, float), e.shape + (len(zs),))
    cum = np.cumsum(np.stack([na[..., i] * xs_per_atom(tables[int(z)], e) for i, z in enumerate(zs)], -1), -1)
    x = np.asarray(u, float) * cum[..., -1]
    hit = x[..., None] <= cum
    return np.where(hit.any(-1), np.argmax(hit, -1), 0)
