"""Electromagnetic secondaries of muon photonuclear interactions (muonNuclear), as Geant4 11.3.2 ShieldingM makes them.

The process is G4MuonNuclearProcess with G4MuonVDNuclearModel and the cross section G4KokoulinMuonNuclearXS
(G4EmExtraPhysics, on in ShieldingM). One interaction has two vertices:

* **EM vertex** (ported here exactly): the muon transfers eps (0.2 GeV < eps < E - m_p / 2). eps is drawn from the
  model's own table: the cumulative Kokoulin spectrum on 800 bins of y = ln x, x = ln(eps / 0.2 GeV) / ln(eps_max /
  0.2 GeV), at the nearest of 73 kinetic-energy nodes (1, 2, ..., 9 x 10^k MeV, k = 3..10; nearest in ln T, no
  interpolation), with y drawn uniformly between the centres of the selected bin and the next (the model's half-bin
  shift). Then the four-momentum transfer t by the model's rejection loop, the muon's polar angle from t, a uniform
  azimuth; the muon keeps kinetic energy T - eps. The transfer q = p_in - p_out is space-like: Geant4 hands the
  hadronic models a **real photon of energy eps along q** (G4DynamicParticle sets the dynamical mass to 0).
* **Hadronic vertex** (a library, not ported): that photon on the target nucleus, Bertini below 10 GeV, FTFP (the
  photon replaced by a pi0) above. It depends only on (nucleus, eps), not on the muon. Its e+, e- and gamma, direct
  or from the decay of short-lived states at the vertex (pi0 including Dalitz, eta, eta', omega, Sigma0, ...: c tau
  below 1 um), come from a pool of whole Geant4 interactions per muon sign, element and bin of ln eps, built by
  `python3 -m hepsimkernels.munuclear build` from the munucl runs of validation/g4munucl. The full library (every
  element of materials.ELEMENTS) is a release asset resolved through data/munuclear_registry.json (sha256 pinned,
  downloaded once into a cache); a small copy (Al, Fe, Cu, Pb) ships in git for the tests (`library(CI_NAME)`).
  A draw picks one recorded interaction close in eps (`select`), rotates it by a uniform azimuth about q, scales
  its momenta by eps / eps_recorded and places it along q in the lab.

Rate: G4KokoulinMuonNuclearXS per element (Z above 92 as 92, the NIST mean atomic mass): an 8-point Gauss
integration (the model's 4-digit nodes) on max(1, int(ln(eps_max / eps_min) / 6.9 + 1)) intervals in ln eps,
tabulated on a G4PhysicsLogVector of 61 nodes from 1 GeV to 1 PeV and interpolated linearly in T; below 1 GeV the
first node's value (the vector's clamp), so muons below 1 GeV still "interact", and below T = 0.2 GeV + m_p / 2 - m_mu
(563.5 MeV) such an interaction changes nothing (ApplyYourself returns the muon unchanged): `nuclear_rate_per_mm`
returns Geant4's rate, `sample_nuclear` returns no transfer and no secondaries for those lanes. The element is chosen
by its share of the macroscopic cross section, as G4HadronicProcess does.

Approximations, each a keyword switch with its measured cost (validation/g4munucl/README.md):
  * `library` (default True): the hadronic vertex from the pooled Geant4 library; False makes no secondaries (the
    muon's transfer only, as muradiative's photonuclear loss);
  * `select` (default "nearest"): the record of a draw is chosen uniformly among the `neighbours` (32) records of
    its element and muon sign nearest in ln eps, on the draw's side of the 10 GeV Bertini / FTFP boundary; "bin"
    chooses it uniformly in the draw's ln eps bin;
  * `bins_per_decade` (default 10, select "bin"): the ln eps binning of the pool; 5, 2 or 1 merge 2, 5 or 10 bins
    (the 10 GeV Bertini / FTFP boundary stays an edge);
  * `scale` (default True): momenta scaled by eps / eps_recorded; False uses the recorded momenta as they are;
  * every element has pools of its own, for mu- and for mu+: an element without them is refused (`library_row`).

The muon's own loss: a transport that uses this module for the photonuclear interaction must leave "nuclear" out of
muradiative's processes, or the transfer is counted twice. mu+ and mu- are the same model (the mu- mass is used).

Units: MeV, MeV/c, mm. NumPy in, NumPy out; `rng` a numpy Generator. Kinetic energies, not momenta.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .eloss import ME, MMU
from .materials import ELEMENTS
from . import muradiative as R
from . import musecondaries as S

MP = R.MP
CUT_FIXED = 200.0                          # MeV: G4KokoulinMuonNuclearXS / G4MuonVDNuclearModel CutFixed
XS_T_LO, XS_T_HI, XS_BINS = 1.0e3, 1.0e9, 60   # the cross-section log vector [MeV]
XS_ABOVE = XS_BINS - 2                     # the node Geant4 returns above the vector's last node (measured)
_XS_X = np.array([0.0199, 0.1017, 0.2372, 0.4083, 0.5917, 0.7628, 0.8983, 0.9801])
_XS_W = np.array([0.0506, 0.1112, 0.1569, 0.1813, 0.1813, 0.1569, 0.1112, 0.0506])
ZDAT = (1, 4, 13, 29, 92)                  # G4MuonVDNuclearModel sampling-table elements
TDAT = np.array([m * 10.0 ** k for k in range(3, 11) for m in range(1, 10)] + [1.0e11])   # 73 nodes [MeV]
NBIN = 800
Y_MIN = -5.0
T_TRIES = 10000                            # the model's loop limit (it warns and keeps the last t)
BERTINI_MAX = 1.0e4                        # MeV: Bertini below, FTFP (pi0 projectile) above
T_ACTIVE = CUT_FIXED + 0.5 * MP - MMU      # below this kinetic energy an interaction changes nothing
CUT = 80.0                                 # MeV/c: default momentum cut on the returned e+-/gamma
PDG = np.array([22, 11, -11])              # product codes 0, 1, 2
DATA_DIR = Path(__file__).resolve().parent / "data"
LIB_NAME = "core.munuclear.shieldingm1132"          # the full library: a release asset, through the registry
CI_NAME = "core.munuclear.shieldingm1132ci"         # Al, Fe, Cu, Pb, both signs, 50 per bin: shipped in git
REGISTRY = DATA_DIR / "munuclear_registry.json"
SHIPPED = {CI_NAME: DATA_DIR / "munuclear_ShieldingM_11.3.2_ci.npz"}
CACHE_ENV = "HEPSIMK_LIBRARY_CACHE"
BINS_PER_DECADE = (10, 5, 2, 1)
SELECT = ("nearest", "bin")                # how a draw picks its record (the binning-interpolation switch)
NEIGHBOURS = 32                            # nearest: records in ln eps the draw chooses among


# --- rate --------------------------------------------------------------------------------------------------------

def _xs_micro(tkin, A, mass=MMU):
    """G4KokoulinMuonNuclearXS::ComputeMicroscopicCrossSection [mm2] at kinetic energies tkin (array)."""
    tkin = np.atleast_1d(np.asarray(tkin, float))
    out = np.zeros(tkin.size)
    for i, t in enumerate(tkin):
        if t <= CUT_FIXED:
            continue
        epmax = t + mass - 0.5 * MP
        if epmax <= CUT_FIXED:
            continue
        aaa, bbb = np.log(CUT_FIXED), np.log(epmax)
        kkk = max(1, int((bbb - aaa) / 6.9 + 1.0))
        hhh = (bbb - aaa) / kkk
        x = aaa + hhh * np.arange(kkk)[:, None] + _XS_X[None, :] * hhh
        ep = np.exp(x)
        out[i] = max(hhh * np.sum(ep * _XS_W[None, :] * R.nuclear_dxs(t + mass, ep, A, mass)), 0.0)
    return out


_XS = {}
# G4NistManager::GetAtomicMassAmu (isotope-weighted), the A of G4KokoulinMuonNuclearXS, for the elements of
# materials.ELEMENTS (munucl xs, Geant4 11.3.2); another Z uses its ELEMENTS mass
G4_ATOMIC_MASS = {1: 1.00794075267, 5: 10.8110164, 6: 12.01073638, 7: 14.00676896, 8: 15.999390411, 9: 18.9984,
                  11: 22.9898, 12: 24.30501576, 13: 26.9815, 14: 28.0853614555, 17: 35.4525734, 18: 39.9476933511,
                  19: 39.0982931613, 20: 40.078031641, 22: 47.86671733, 24: 51.996130137, 25: 54.938,
                  26: 55.845110798, 28: 58.6933251009, 29: 63.54564506, 30: 65.39552329, 39: 88.9058, 47: 107.86822,
                  50: 118.7101218, 51: 121.7598, 53: 126.904, 55: 132.905, 58: 140.11531077, 71: 174.9669518,
                  74: 183.84161, 79: 196.967, 82: 207.217,
                  15: 30.9738, 16: 32.06611426, 23: 50.941508, 41: 92.9064, 42: 95.93128646}


def xs_table(Z, mass=MMU):
    """(nodes [MeV], sigma [mm2]) of the element's G4PhysicsLogVector (Z above 92 as 92)."""
    z = min(int(round(Z)), 92)
    if z not in _XS:
        nodes = XS_T_LO * (XS_T_HI / XS_T_LO) ** (np.arange(XS_BINS + 1) / XS_BINS)
        nodes[-1] = XS_T_HI
        A = G4_ATOMIC_MASS.get(z) or next((a for zz, a in ELEMENTS.values() if zz == z), float(z) * 2.5)
        _XS[z] = (nodes, _xs_micro(nodes, A, mass))
    return _XS[z]


def nuclear_xs_atom(tkin, Z, mass=MMU):
    """Geant4's muonNuclear cross section per atom [mm2]: the log vector, linear in T; below its first node the first
    node's value; above its last node (1 PeV) the value of node XS_ABOVE (= 58 of 0..60), as Geant4 11.3.2 returns
    it (munucl xs: every element, 1.1 PeV to 50 PeV, to the precision of the interpolated points)."""
    nodes, val = xs_table(Z, mass)
    t = np.asarray(tkin, float)
    i = np.clip(np.searchsorted(nodes, t, side="right") - 1, 0, XS_BINS - 1)
    f = (t - nodes[i]) / (nodes[i + 1] - nodes[i])
    v = val[i] + (val[i + 1] - val[i]) * f
    return np.where(t <= nodes[0], val[0], np.where(t > nodes[-1], val[XS_ABOVE], v))


def _atoms(mat):
    return S._atoms(mat)


def nuclear_rate_per_mm(mat, tkin, mass=MMU):
    """muonNuclear interactions per mm of the material (Geant4's rate, including the no-op ones below T_ACTIVE)."""
    return sum(n * nuclear_xs_atom(tkin, Z, mass) for Z, A, n in _atoms(mat))


# --- EM vertex -----------------------------------------------------------------------------------------------------

def _sampling_table(mass=MMU):
    """G4MuonVDNuclearModel::MakeSamplingTable: (cum [73, 800], X [801]). The table is the same for every element
    (A enters only as a factor that the normalisation removes), so one table serves the five ZDAT entries."""
    dy = (0.0 - Y_MIN) / NBIN
    yc = Y_MIN + (np.arange(NBIN) + 0.5) * dy           # bin centres = the stored X
    yl = Y_MIN + np.arange(NBIN) * dy                    # left edges (yy)
    xc = np.exp(yc)
    dx = np.exp(yl + dy) - np.exp(yl)
    cum = np.zeros((TDAT.size, NBIN))
    for it, t in enumerate(TDAT):
        tot = t + mass
        maxep = tot - 0.5 * MP
        c = np.log(maxep / CUT_FIXED)
        ep = CUT_FIXED * np.exp(c * xc)
        cs = np.cumsum(ep * dx * R.nuclear_dxs(tot, ep, 1.0, mass))
        cum[it] = cs / cs[-1]
    X = np.concatenate([yc, [0.0]])
    return cum, X


_TAB = {}


def sampling_table(mass=MMU):
    k = float(mass)
    if k not in _TAB:
        _TAB[k] = _sampling_table(mass)
    return _TAB[k]


def tdat_node(tkin):
    """Index of the nearest TDAT node in ln T (the model's choice; the first wins a tie)."""
    d = np.abs(np.log(np.asarray(tkin, float))[..., None] - np.log(TDAT))
    return np.argmin(d, axis=-1)


def sample_eps(rng, tkin, mass=MMU):
    """Energy transfer [MeV] for muons of kinetic energy tkin (all above T_ACTIVE): CalculateEMVertex's table draw."""
    tkin = np.asarray(tkin, float)
    cum, X = sampling_table(mass)
    it = tdat_node(tkin)
    r = rng.random(tkin.shape)
    iy = np.minimum((cum[it] < r[..., None]).sum(axis=-1), NBIN - 1)
    y = X[iy] + rng.random(tkin.shape) * (X[iy + 1] - X[iy])
    epmax = tkin + mass - 0.5 * MP
    return CUT_FIXED * np.exp(np.exp(y) * np.log(epmax / CUT_FIXED))


def sample_t(rng, tkin, eps, mass=MMU):
    """Four-momentum transfer squared t [MeV^2] by the model's rejection loop (its arithmetic as written)."""
    tkin, eps = np.broadcast_arrays(np.asarray(tkin, float), np.asarray(eps, float))
    tot = tkin + mass
    yy = eps / tot
    tmin = mass * mass * yy * yy / (1.0 - yy)
    tmax = 2.0 * MP * eps
    lo = CUT_FIXED < eps
    t1 = np.where(lo, CUT_FIXED ** 2, eps * eps)
    t2 = np.where(lo, eps * eps, CUT_FIXED ** 2)
    w1, w2 = tmax * t1, tmax + t1
    w3 = tmax * (tmin + t1) / (tmin * w2)
    y1, y2 = 1.0 - yy, 0.5 * yy * yy
    y3 = y1 + y2
    out = np.empty(tkin.shape)
    todo = np.arange(tkin.size)
    flat = [a.ravel() for a in (w1, w2, w3, tmax, tmin, t2, y1, y2, y3)]
    o = out.ravel()
    for _ in range(T_TRIES):
        if todo.size == 0:
            break
        W1, W2, W3, TM, Tm, T2, Y1, Y2, Y3 = (a[todo] for a in flat)
        t = W1 / (W2 * np.exp(rng.random(todo.size) * np.log(W3)) - TM)
        rej = (1.0 - t / TM) * (Y1 * (1.0 - Tm / t) + Y2) / (Y3 * (1.0 - t / T2))
        o[todo] = t
        todo = todo[~(rng.random(todo.size) <= rej)]
    return out


def em_vertex(rng, tkin, u=None, mass=MMU):
    """CalculateEMVertex for muons above T_ACTIVE along unit vectors u [n, 3] (default +z):
    (eps [n], muon kinetic energy after [n], muon direction after [n, 3], q [n, 3] = p_in - p_out)."""
    tkin = np.atleast_1d(np.asarray(tkin, float))
    n = tkin.size
    u = np.tile([0.0, 0.0, 1.0], (n, 1)) if u is None else np.broadcast_to(np.asarray(u, float), (n, 3))
    eps = sample_eps(rng, tkin, mass)
    t = sample_t(rng, tkin, eps, mass)
    tot = tkin + mass
    yy = eps / tot
    tmin = mass * mass * yy * yy / (1.0 - yy)
    sinth2 = 0.5 * (t - tmin) / (2.0 * (tot * (tot - eps) - mass * mass) - tmin)
    cost = 1.0 - 2.0 * sinth2
    phi = 2.0 * np.pi * rng.random(n)
    d = S.direction(cost, phi, u)
    tout = tkin - eps
    pin = np.sqrt(tkin * (tot + mass))
    pout = np.sqrt(tout * (tout + 2.0 * mass))
    q = pin[:, None] * u - pout[:, None] * d
    return eps, tout, d, q


# --- hadronic vertex: the library -------------------------------------------------------------------------------

class NuclearLibrary(NamedTuple):
    species: np.ndarray      # [ns] muon PDG codes of the pools (13 mu-, -13 mu+)
    z: np.ndarray            # [nel] library elements
    a: np.ndarray            # [nel] their mass numbers (g/mol)
    edges: np.ndarray        # [nb + 1] ln eps edges of the fine bins
    cell_start: np.ndarray   # [ns * nel * nb] first record of the cell (row-major species, element, bin)
    cell_count: np.ndarray   # [ns * nel * nb]
    rec_eps: np.ndarray      # [nrec] recorded eps [MeV]
    rec_start: np.ndarray    # [nrec] first product
    rec_count: np.ndarray    # [nrec]
    prod_code: np.ndarray    # [nprod] 0 gamma, 1 e-, 2 e+
    prod_p: np.ndarray       # [nprod, 3] momentum in the q frame (z along q) [MeV/c]
    pmin: float              # stored momentum threshold [MeV/c]
    manifest: dict


_LIB = {}


def library_path(spec=None, download=True):
    """Path of a library: None (the full library), CI_NAME (shipped), a file, or a registry identifier
    (data/munuclear_registry.json: downloaded into $HEPSIMK_LIBRARY_CACHE, else hep-simlib's cache, and checked
    against the registered sha256 on every resolution)."""
    from hepsimlib.library.registry import Registry, default_cache
    reg = Registry.read(REGISTRY, named={k: str(v) for k, v in SHIPPED.items()},
                        cache=default_cache(CACHE_ENV, "hep-simkernels"))
    return Path(reg.resolve(LIB_NAME if spec is None else spec, download=download))


def library(spec=None):
    """The checked library (hepsimlib.library store), cached by path: spec as library_path."""
    from hepsimlib.library import store as LS
    p = library_path(spec)
    k = str(p)
    if k not in _LIB:
        expect = dict(name=LIB_NAME) if spec is None else (dict(name=CI_NAME) if spec == CI_NAME else None)
        lib = LS.load(p, expect=expect)
        a = lib.arrays
        _LIB[k] = NuclearLibrary(np.asarray(a["species"]), np.asarray(a["z"]), np.asarray(a["a"]),
                                 np.asarray(a["ln_eps_edges"]),
                                 np.asarray(a["cell_start"]), np.asarray(a["cell_count"]), np.asarray(a["rec_eps"]),
                                 np.asarray(a["rec_start"]), np.asarray(a["rec_count"]), np.asarray(a["prod_code"]),
                                 np.asarray(a["prod_p"], float), float(a["pmin"]), lib.manifest)
    return _LIB[k]


def library_row(lib, Z, mu_pdg=13):
    """Pool row (species index * elements + element index) of element Z for the muon mu_pdg (13 mu-, -13 mu+).
    Every element has its own pools: an element without one is refused (no substitute)."""
    hz = np.nonzero(lib.z == int(round(Z)))[0]
    hs = np.nonzero(lib.species == int(mu_pdg))[0]
    if not hz.size or not hs.size:
        raise KeyError(f"munuclear library {lib.manifest['name']}: no pool for Z = {Z}, muon {mu_pdg}")
    return int(hs[0]) * lib.z.size + int(hz[0])


def merged_cells(lib, bins_per_decade=10):
    """The pool at bins_per_decade: (fine bin -> merged bin [nb], first record [rows, nc], records [rows, nc]),
    rows = species x elements (library_row). Merged groups of 10 / bins_per_decade fine bins are aligned on the
    10 GeV edge; the records of one row's fine bins are stored contiguously in bin order, so a merged bin is one
    contiguous range. An empty bin takes the nearest filled bin of its row (the declared fallback)."""
    if bins_per_decade not in BINS_PER_DECADE:
        raise ValueError(f"bins_per_decade must be one of {BINS_PER_DECADE}")
    m = 10 // bins_per_decade
    nb = lib.edges.size - 1
    k = np.rint((lib.edges[:-1] - np.log(BERTINI_MAX)) / (np.log(10.0) / 10)).astype(int)   # 0 at 10 GeV
    _, inv = np.unique(np.floor_divide(k, m), return_inverse=True)
    nc = int(inv.max()) + 1
    nel = lib.z.size * lib.species.size
    fs = lib.cell_start.reshape(nel, nb)
    fc = lib.cell_count.reshape(nel, nb)
    start = np.zeros((nel, nc), np.int64)
    count = np.zeros((nel, nc), np.int64)
    for c in range(nc):
        f = np.nonzero(inv == c)[0]
        start[:, c] = fs[:, f[0]]
        count[:, c] = fc[:, f].sum(axis=1)
        if np.any(fs[:, f[1:]] != fs[:, f[:-1]] + fc[:, f[:-1]]):
            raise RuntimeError("library records of a merged bin are not contiguous")
    for e in range(nel):                       # declared fallback: an empty bin takes the nearest filled one
        full = np.nonzero(count[e] > 0)[0]
        if full.size == 0:
            raise RuntimeError(f"library row {e} has no records")
        for c in np.nonzero(count[e] == 0)[0]:
            f = full[np.argmin(np.abs(full - c))]
            start[e, c], count[e, c] = start[e, f], count[e, f]
    return inv, start, count


def _pick_records(rng, lib, iel, ib, bins_per_decade):
    """One record per lane, uniform in the pool of (row iel, the bin of fine bin ib at bins_per_decade)."""
    inv, start, count = merged_cells(lib, bins_per_decade)
    c = inv[ib]
    cnt = count[iel, c]
    if np.any(cnt == 0):
        raise RuntimeError("empty library cell")
    return start[iel, c] + np.minimum((rng.random(ib.size) * cnt).astype(np.int64), cnt - 1)


_SEG = {}


def segments(lib):
    """Record ranges of the nearest selection: (s0, s1) [rows, 2], the records of a row below the 10 GeV edge
    (Bertini, side 0) and at or above it (FTFP, side 1), and key [nrec] = ln eps_recorded + 64 * (2 * row + side)
    (ascending: build stores a row's records in ascending eps). An empty side takes the row's other side."""
    k = id(lib)
    if k not in _SEG:
        nb = lib.edges.size - 1
        nrow = lib.species.size * lib.z.size
        fs = lib.cell_start.reshape(nrow, nb)
        fc = lib.cell_count.reshape(nrow, nb)
        if np.any(fs[:, 1:] != fs[:, :-1] + fc[:, :-1]):
            raise RuntimeError("library rows are not contiguous")
        jb = int(np.argmin(np.abs(lib.edges[:-1] - np.log(BERTINI_MAX))))
        lo, mid, hi = fs[:, 0], fs[:, jb], fs[:, -1] + fc[:, -1]
        s0 = np.stack([lo, mid], 1)
        s1 = np.stack([mid, hi], 1)
        key = np.full(lib.rec_eps.size, np.inf)
        seg = np.zeros((nrow, 2), np.int64)
        for r in range(nrow):
            for side in (0, 1):
                key[s0[r, side]:s1[r, side]] = np.log(lib.rec_eps[s0[r, side]:s1[r, side]]) + 64.0 * (2 * r + side)
                seg[r, side] = 2 * r + side
            if s1[r, 0] == s0[r, 0] and s1[r, 1] == s0[r, 1]:
                raise RuntimeError(f"library row {r} has no records")
            for side in (0, 1):
                if s1[r, side] == s0[r, side]:
                    s0[r, side], s1[r, side], seg[r, side] = s0[r, 1 - side], s1[r, 1 - side], 2 * r + 1 - side
        if np.any(np.diff(key[np.isfinite(key)]) < 0):
            raise RuntimeError("library records are not in ascending eps within a row (rebuild the library)")
        _SEG[k] = (s0, s1, key, seg)
    return _SEG[k]


def _pick_nearest(rng, lib, row, eps, k=NEIGHBOURS):
    """One record per lane, uniform among the k records of (row, the lane's side of 10 GeV) nearest in ln eps."""
    s0, s1, key, seg = segments(lib)
    side = (eps >= BERTINI_MAX).astype(np.int64)
    a, b = s0[row, side], s1[row, side]
    pos = np.searchsorted(key, np.log(eps) + 64.0 * seg[row, side])
    w = np.minimum(k, b - a)
    lo = np.clip(pos - k // 2, a, b - w)
    return lo + np.minimum((rng.random(eps.size) * w).astype(np.int64), w - 1)


def eps_bin(lib, eps):
    """Fine bin of ln eps, clipped to the end bins (the policy the manifest declares)."""
    return np.clip(np.searchsorted(lib.edges, np.log(eps), side="right") - 1, 0, lib.edges.size - 2)


class NuclearSample(NamedTuple):
    eps: np.ndarray          # [n] energy transfer [MeV] (0: no interaction effect)
    tkin_out: np.ndarray     # [n] muon kinetic energy after
    mu_dir: np.ndarray       # [n, 3] muon direction after
    q_dir: np.ndarray        # [n, 3] direction of q (the photon handed to the hadronic model)
    z: np.ndarray            # [n] target element
    lane: np.ndarray         # [m] lane of each secondary
    pdg: np.ndarray          # [m] 22, 11, -11
    p: np.ndarray            # [m, 3] momentum [MeV/c], lab frame
    energy: np.ndarray       # [m] total energy [MeV]
    cos_mu: np.ndarray       # [m] cos of the angle to the incoming muon
    rec: np.ndarray          # [n] library record of each lane (-1: none)


def sample_nuclear(rng, mat, tkin, u=None, cut=CUT, library=True, bins_per_decade=10, scale=True, lib=None,
                   mu_pdg=13, mass=MMU, select="nearest", neighbours=NEIGHBOURS):
    """One muonNuclear interaction per lane in `mat` for muons (mu_pdg: 13 mu-, -13 mu+; scalar or per lane) of
    kinetic energy tkin along u (default +z): the muon's transfer and the e+-/gamma above |p| > cut [MeV/c]
    (cut >= the library's stored threshold, 20 MeV/c). The EM vertex is the same for both signs (the model uses the
    mu- mass); the hadronic vertex comes from the pools of the muon's own sign."""
    tkin = np.atleast_1d(np.asarray(tkin, float))
    n = tkin.size
    u = np.tile([0.0, 0.0, 1.0], (n, 1)) if u is None else np.ascontiguousarray(np.broadcast_to(
        np.asarray(u, float), (n, 3)))
    atoms = _atoms(mat)
    partial = np.stack([nn * nuclear_xs_atom(tkin, Z, mass) for Z, A, nn in atoms])
    iel = S._choose_element(rng, mat, partial)
    zs = np.array([a[0] for a in atoms])[iel]
    act = tkin > T_ACTIVE
    eps = np.zeros(n)
    tout = tkin.copy()
    mud = u.copy()
    qd = u.copy()
    empty = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros(0), np.zeros(0))
    if act.any():
        e, to, d, q = em_vertex(rng, tkin[act], u[act], mass)
        eps[act], tout[act], mud[act] = e, to, d
        qd[act] = q / np.linalg.norm(q, axis=1)[:, None]
    if not library or not act.any():
        return NuclearSample(eps, tout, mud, qd, zs, *empty, np.full(n, -1, np.int64))
    lib = _default_lib() if lib is None else lib
    if cut < lib.pmin:
        raise ValueError(f"cut {cut} MeV/c is below the library's stored threshold {lib.pmin} MeV/c")
    idx = np.nonzero(act)[0]
    sp = np.broadcast_to(np.asarray(mu_pdg, np.int64), (n,))[idx]
    rows = {(int(a), int(b)): library_row(lib, a, b) for a, b in set(zip(zs[idx].tolist(), sp.tolist()))}
    le = np.array([rows[(int(a), int(b))] for a, b in zip(zs[idx], sp)], np.int64)
    if select == "nearest":
        rec = _pick_nearest(rng, lib, le, eps[idx], neighbours)
    elif select == "bin":
        rec = _pick_records(rng, lib, le, eps_bin(lib, eps[idx]), bins_per_decade)
    else:
        raise ValueError(f"select must be one of {SELECT}")
    phi = 2.0 * np.pi * rng.random(idx.size)
    cnt = lib.rec_count[rec]
    lane = np.repeat(idx, cnt)
    j = np.repeat(np.arange(idx.size), cnt)
    pi = np.repeat(lib.rec_start[rec], cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    loc = lib.prod_p[pi] * (np.repeat(eps[idx] / lib.rec_eps[rec], cnt)[:, None] if scale else 1.0)
    c, s = np.cos(phi[j]), np.sin(phi[j])
    loc = np.stack([c * loc[:, 0] - s * loc[:, 1], s * loc[:, 0] + c * loc[:, 1], loc[:, 2]], axis=-1)
    p = S.rotate_uz(qd[lane], loc)
    pm = np.linalg.norm(p, axis=1)
    keep = pm > cut
    code = lib.prod_code[pi][keep]
    p, pm, lane = p[keep], pm[keep], lane[keep]
    m = np.where(code == 0, 0.0, ME)
    energy = np.sqrt(pm * pm + m * m)
    cos_mu = np.sum(p * u[lane], axis=1) / pm
    recs = np.full(n, -1, np.int64)
    recs[idx] = rec
    return NuclearSample(eps, tout, mud, qd, zs, lane, PDG[code], p, energy, cos_mu, recs)


def _default_lib():
    return library()


# --- library build -----------------------------------------------------------------------------------------------

def read_shard(path):
    """Events of one munucl vertex output: list of dicts (z, a, tin, tout, u[3], counts, products [k, 4])."""
    events = []
    cur = None
    with open(path) as f:
        for line in f:
            if line.startswith("E "):
                v = line.split()
                cur = dict(event=int(v[1]), z=int(v[2]), a=int(v[3]), tin=float(v[4]), tout=float(v[5]),
                           u=np.array([float(v[6]), float(v[7]), float(v[8])]), n_rec=int(v[9]),
                           n_below=int(v[10]), e_below=float(v[11]), n_pich=int(v[12]), n_p=int(v[13]),
                           n_n=int(v[14]), n_other=int(v[15]), ke_had=float(v[16]), prods=[])
                events.append(cur)
            elif line.startswith("P "):
                v = line.split()
                cur["prods"].append((int(v[1]), int(v[2]), int(v[3]), float(v[4]), float(v[5]), float(v[6])))
    for e in events:
        if len(e["prods"]) != e["n_rec"]:
            raise ValueError(f"{path}: event {e['event']} lists {len(e['prods'])} of {e['n_rec']} products")
    return events


def to_q_frame(tin, tout, u, p, mass=MMU):
    """(eps, unit q, products in the q frame) of one recorded interaction (muon in along +z)."""
    pin = np.sqrt(tin * (tin + 2 * mass))
    pout = np.sqrt(tout * (tout + 2 * mass))
    q = np.array([0.0, 0.0, pin]) - pout * np.asarray(u)
    qh = q / np.linalg.norm(q)
    e1 = S.rotate_uz(qh[None], np.array([[1.0, 0.0, 0.0]]))[0]
    e2 = S.rotate_uz(qh[None], np.array([[0.0, 1.0, 0.0]]))[0]
    p = np.asarray(p, float).reshape(-1, 3)
    return tin - tout, qh, np.stack([p @ e1, p @ e2, p @ qh], axis=-1)


def fine_edges(lo=CUT_FIXED, hi=1.0e7):
    """ln eps edges, 10 per decade, one of them at 10 GeV, covering [lo, hi]."""
    k0 = int(np.floor(10 * np.log10(lo / BERTINI_MAX)))
    k1 = int(np.ceil(10 * np.log10(hi / BERTINI_MAX)))
    return np.log(BERTINI_MAX) + np.arange(k0, k1 + 1) * np.log(10.0) / 10


def build(shards, out, pool=1000, seed=1, pmin=20.0, release=None, sources=None, campaign=None, elements=None,
          name=LIB_NAME, pool_low=None, version=1):
    """Write the library from training shards (munucl vertex outputs): per element and fine ln eps bin, up to `pool`
    interactions (`pool_low` in the bins below 10 GeV, default `pool`) drawn at random (seed) from those recorded;
    products above pmin [MeV/c] in the q frame."""
    pool_low = pool if pool_low is None else pool_low
    from hepsimlib.library import store as LS
    paths = {}                                       # (muon pdg, Z) -> shards, read one group at a time
    for path in shards:
        with open(path) as f:
            head = f.readline().split()
        z = int(head[head.index("Z") + 1])
        if elements is not None and z not in elements:
            continue
        sp = {"mu-": 13, "mu+": -13}[head[head.index("particle") + 1]] if "particle" in head else 13
        paths.setdefault((sp, z), []).append(path)
    species = np.array(sorted({k[0] for k in paths}, reverse=True), np.int64)    # 13 first, then -13
    zs = np.array(sorted({k[1] for k in paths}), np.int64)
    missing = [(sp, int(z)) for sp in species for z in zs if (sp, int(z)) not in paths]
    if missing:
        raise ValueError(f"no training interactions for (muon, Z) {missing}")
    edges = fine_edges()
    nb = edges.size - 1
    rng = np.random.default_rng(seed)
    nrow = species.size * zs.size
    cell_start = np.zeros(nrow * nb, np.int64)
    cell_count = np.zeros(nrow * nb, np.int64)
    rec_eps, rec_start, rec_count, rec_tmu, rec_a, codes, moms = [], [], [], [], [], [], []
    code_of = {22: 0, 11: 1, -11: 2}
    nprod = 0
    nev = {}
    for isp, sp in enumerate(species):
        for iz, z in enumerate(zs):
            row = isp * zs.size + iz
            evs = [e for path in sorted(paths[(int(sp), int(z))], key=str) for e in read_shard(path)]
            nev[(int(sp), int(z))] = len(evs)
            evs = [e for e in evs if e["z"] != 0 and e["tin"] - e["tout"] > 0]
            if not evs:
                raise ValueError(f"no training interactions for (muon, Z) {(int(sp), int(z))}")
            eps = np.array([e["tin"] - e["tout"] for e in evs])
            b = np.clip(np.searchsorted(edges, np.log(eps), side="right") - 1, 0, nb - 1)
            for ib in range(nb):
                sel = np.nonzero(b == ib)[0]
                cap = pool_low if edges[ib] < np.log(BERTINI_MAX) - 1e-9 else pool
                if sel.size > cap:
                    sel = rng.choice(sel, cap, replace=False)
                sel = sel[np.argsort(eps[sel], kind="stable")]       # ascending eps: a row is sorted in eps
                cell_start[row * nb + ib] = len(rec_eps)
                cell_count[row * nb + ib] = sel.size
                for k in sel:
                    e = evs[k]
                    pr = [x for x in e["prods"] if np.hypot(np.hypot(x[3], x[4]), x[5]) > pmin]
                    ee, _, loc = to_q_frame(e["tin"], e["tout"], e["u"], [x[3:] for x in pr] or np.zeros((0, 3)))
                    rec_eps.append(ee)
                    rec_start.append(nprod)
                    rec_count.append(len(pr))
                    rec_tmu.append(e["tin"])
                    rec_a.append(e["a"])
                    codes.extend(code_of[x[0]] for x in pr)
                    moms.extend(loc.tolist())
                    nprod += len(pr)
    arrays = dict(species=species, z=zs, a=np.array([next(a for zz, a in ELEMENTS.values() if zz == z) for z in zs]),
                  ln_eps_edges=edges, cell_start=cell_start, cell_count=cell_count,
                  rec_eps=np.array(rec_eps), rec_start=np.array(rec_start, np.int64),
                  rec_count=np.array(rec_count, np.int32), rec_tmu=np.array(rec_tmu, np.float32),
                  rec_a=np.array(rec_a, np.int16), prod_code=np.array(codes, np.int8),
                  prod_p=np.array(moms, np.float32).reshape(-1, 3), pmin=np.array(float(pmin)))
    return LS.save(out, arrays, manifest_fields(arrays, nev, pool, seed, release, sources, campaign, name, pool_low,
                                                version))


def manifest_fields(arrays, nev, pool, seed, release, sources, campaign, name=LIB_NAME, pool_low=None, version=1):
    """Manifest fields of the library (hepsimlib.library.manifest)."""
    from hepsimlib.library.axes import Axis
    edges = arrays["ln_eps_edges"]
    zs = [int(z) for z in arrays["z"]]
    camp = campaign or {}
    return dict(
        name=name, subsystem="core", version=int(version), kind="pool",
        description=("Electromagnetic final state (e+, e-, gamma with |p| above pmin, direct or from vertex decays "
                     "with c tau < 1 um) of the hadronic vertex of Geant4 11.3.2 muonNuclear (G4MuonVDNuclearModel, "
                     "ShieldingM): whole recorded interactions pooled per muon sign, element and bin of ln eps "
                     "(eps = muon energy transfer = energy of the photon handed to Bertini / FTFP), momenta in the "
                     "frame with z along q = p_in - p_out."),
        axes=[Axis("ln_eps", "ln(MeV)", edges, frame="ln of the muon energy transfer", scale="linear",
                   policy="clip", array="ln_eps_edges",
                   description="uniform in ln eps: 10 bins per decade, an edge at 10 GeV "
                               "(Bertini below, FTFP above)").describe()],
        outputs=[dict(name="prod_p", unit="MeV/c", dtype="float32",
                      description="momenta of the record's e+-/gamma in the q frame (none: an empty record)"),
                 dict(name="prod_code", unit="1", dtype="int8", description="0 gamma, 1 e-, 2 e+")],
        source=dict(description="munucl vertex runs (validation/g4munucl), training set only",
                    samples=[dict(muon=int(k[0]), z=int(k[1]), events=int(v)) for k, v in sorted(nev.items())],
                    files=sources or []),
        generator=dict(name="Geant4", release="11.3.2", physics_list="ShieldingM",
                       configuration="munucl.cc vertex mode: the muon's only processes Transportation + muonNuclear; "
                                     "short-lived vertex states decayed by Geant4"),
        release=release or dict(repository="RobMina/hep-simkernels", commit=None,
                                entry_point="python3 -m hepsimkernels.munuclear build"),
        seeds=dict(geant4=dict(base=camp.get("seed_base"), rule="campaign.py"), pool=int(seed)),
        geometry=dict(tag="one element, infinite medium", hash=None),
        config_hash=None,
        split=dict(training="campaign.json train", held_out="campaign.json heldout (other muon energies, seeds)",
                   rule="disjoint seeds and muon energies"),
        dtype=dict(storage={"prod_p": "float32", "rec_eps": "float64"}, compute=["float32", "float64"],
                   notes="host in float64; munuclear_jax casts at device-table build"),
        rng=dict(host="numpy Generator", device="jax.random key", draws_per_row="fixed per lane"),
        domain=dict(coverage=f"elements Z {zs}; eps 0.2 GeV - 10 TeV (clipped above with momentum scaling)",
                    fallbacks=[dict(name="nearest filled eps bin", levels=["own", "nearest"])]),
        validation=dict(status="tested, not closed", record="validation/g4munucl/record.json"),
        unrecorded={"config_hash": "no build configuration beyond the arguments recorded in seeds, source and notes"},
        assumptions=[dict(name="factorisation", tested=True,
                          description="the hadronic vertex depends on (nucleus, eps) only, not on the muon energy "
                                      "(Geant4 hands Bertini/FTFP a real photon of energy eps along q); checked on "
                                      "the training runs: the e+-/gamma multiplicity and energy fraction at fixed "
                                      "eps agree across muon energies (validation record, factorisation)")],
        interpolation=dict(method="nearest", axes=["ln_eps"]),
        notes=f"up to {int(pool if pool_low is None else pool_low)} interactions per (muon sign, element, fine eps "
              f"bin) below 10 GeV and {int(pool)} above, drawn with the pool seed and "
              "stored in ascending eps within a row (the kernel's default draw takes one of the 32 records nearest "
              "in ln eps on its side of 10 GeV; select='bin' draws within the bin); "
              "geometry hash null: no geometry (one element, infinite medium)")


def main(argv=None):
    ap = argparse.ArgumentParser(description="muonNuclear e+-/gamma library")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build the library from munucl vertex training shards")
    b.add_argument("out", type=Path)
    b.add_argument("shards", nargs="+", type=Path)
    b.add_argument("--pool", type=int, default=1000)
    b.add_argument("--pool-low", type=int, default=None, help="cap of the bins below 10 GeV (default --pool)")
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--pmin", type=float, default=20.0)
    b.add_argument("--commit", default=None)
    b.add_argument("--campaign", type=Path, default=None)
    b.add_argument("--elements", default=None, help="comma-separated Z to keep (default: all in the shards)")
    b.add_argument("--name", default=LIB_NAME)
    b.add_argument("--version", type=int, default=1, help="library version (a new version: a new file name too)")
    r = sub.add_parser("register", help="write the registry entry of a built library (a GitHub release asset)")
    r.add_argument("library", type=Path)
    r.add_argument("--repository", default="RobMina/hep-simkernels")
    a = ap.parse_args(argv)
    if a.cmd == "register":
        from hepsimlib.library.registry import Registry, release_tag
        reg = Registry.read(REGISTRY)
        e = reg.entry(a.library)
        tag = release_tag(e["name"], e["version"])
        e["url"] = f"https://github.com/{a.repository}/releases/download/{tag}/{a.library.name}"
        reg.entries.pop(f"{e['name']}@{e['version']}", None)
        reg.add(f"{e['name']}@{e['version']}", e)
        print(reg.write(REGISTRY), tag)
        return
    camp = json.loads(a.campaign.read_text()) if a.campaign else None
    rel = dict(repository="RobMina/hep-simkernels", commit=a.commit,
               entry_point="python3 -m hepsimkernels.munuclear build")
    el = None if a.elements is None else {int(x) for x in a.elements.split(",")}
    src = [f"{len(a.shards)} munucl vertex shards (campaign.py names)"]
    build([str(s) for s in a.shards], a.out, a.pool, a.seed, a.pmin, rel, src, camp, el, a.name, a.pool_low, a.version)


if __name__ == "__main__":
    main()
