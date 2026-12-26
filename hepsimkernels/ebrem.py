"""Electron and positron bremsstrahlung, matched to Geant4 11.3.2 G4eBremsstrahlung: G4SeltzerBergerModel (EM option 4)
up to 1 GeV, here, and G4eBremsstrahlungRelModel with the LPM effect above (ebrem_rel).

Geant4's EM option-4 lists (e.g. ShieldingM_EMZ, which Mu2e uses for its stopped-muon products) have an eBrem that is
G4SeltzerBergerModel up to 1 GeV with the G4Generator2BS photon angles. The model reads the Seltzer-Berger scaled
cross section chi(Z, kappa, ln T) = (beta^2 / Z^2) k dsigma/dk [mb] from G4EMLOW brem_SB/br<Z>, with kappa = k / T
the photon energy over the kinetic energy, interpolated bilinearly (G4Physics2DVector). This module uses the same
tables, Ter-Mikaelian (dielectric) suppression 1 / (1 + k_p^2 / k^2), the positron factor, Geant4's Gauss-Legendre
integration of the restricted loss and cross section, its rejection sampler for the photon energy and the 2BS photon
angle. Array functions: numpy in, numpy out; energies in MeV, lengths in mm.

The tables are a compact copy of G4EMLOW 8.6.1 (data/brem_sb_G4EMLOW8.6.1.npz, the elements of materials.ELEMENTS);
`python3 -m hepsimkernels.ebrem convert <G4EMLOW>/brem_SB OUT.npz` rebuilds it and records each file's SHA-256.
The table is a library of hep-simlib's core (hepsimlib.library): convert() embeds its manifest,
the frozen bundled file has the sidecar data/brem_sb_G4EMLOW8.6.1.manifest.json, and tables() checks it on load.

Above T_MAX: dedx_restricted, xsec_per_mm, sample_k and sample_along hand those tracks to ebrem_rel (the process's
second model: no positron factor, LPM on unless lpm=False, and the process tables' continuity factor at 1 GeV on the
loss and the cross section). Tracks at or below T_MAX are computed, and drawn, exactly as before.
"""
import argparse
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from hepsimlib.library import store as LS
from .materials import ELEMENTS, N_A

ME = 0.51099895                     # MeV
RE_MM = 2.8179403262e-12            # classical electron radius
LAMBDAE_MM = 3.8615926796e-10       # reduced electron Compton wavelength (CLHEP electron_Compton_length)
MB_MM2 = 1e-25                      # millibarn
ALPHA = 1 / 137.035999
MIGDAL = 4 * np.pi * RE_MM * LAMBDAE_MM ** 2      # mm3: k_p^2 = MIGDAL n_e E_tot^2
T_MIN = 1e-3                        # G4SeltzerBergerModel fLowestKinEnergy
T_MAX = 1e3                         # its high-energy limit; G4eBremsstrahlungRelModel (ebrem_rel) takes over above
DATA = Path(__file__).resolve().parent / "data" / "brem_sb_G4EMLOW8.6.1.npz"

_XGL = np.array([1.98550718e-02, 1.01666761e-01, 2.37233795e-01, 4.08282679e-01,
                 5.91717321e-01, 7.62766205e-01, 8.98333239e-01, 9.80144928e-01])
_WGL = np.array([5.06142681e-02, 1.11190517e-01, 1.56853323e-01, 1.81341892e-01,
                 1.81341892e-01, 1.56853323e-01, 1.11190517e-01, 5.06142681e-02])
_NCOUNT_MAX = 100                   # SampleEnergyTransfer: accept the last trial after this many


def read_g4emlow(path):
    """One brem_SB/br<Z> file (G4Physics2DVector::Retrieve) -> (kappa nodes, ln T nodes, chi[lnT, kappa])."""
    tok = Path(path).read_text().split()
    nx, ny = int(tok[1]), int(tok[2])
    v = np.array(tok[3:], float)
    return v[:nx], v[nx:nx + ny], v[nx + ny:].reshape(ny, nx)


def convert(src_dir, out, zs=None):
    """Write the npz for elements zs (default: those of materials.ELEMENTS) from a G4EMLOW brem_SB directory."""
    zs = sorted({z for z, _ in ELEMENTS.values()}) if zs is None else sorted(zs)
    grids, chis, shas = None, [], []
    for z in zs:
        f = Path(src_dir) / f"br{z}"
        x, y, c = read_g4emlow(f)
        if grids is None:
            grids = (x, y)
        elif not (np.array_equal(grids[0], x) and np.array_equal(grids[1], y)):
            raise ValueError(f"{f}: grid differs from br{zs[0]}")
        chis.append(c)
        shas.append(hashlib.sha256(f.read_bytes()).hexdigest())
    arrays = dict(z=np.array(zs), kappa=grids[0], lnT=grids[1], chi=np.array(chis), sha256=np.array(shas),
                  source=np.array("G4EMLOW8.6.1/brem_SB"))
    return LS.save(out, arrays, manifest_fields(arrays))


LIBRARY = "core.ebrem.g4emlow861"


def manifest_fields(arrays):
    """Manifest fields of a Seltzer-Berger table (hepsimlib.library.manifest), from its arrays."""
    from hepsimlib.library.axes import Axis
    files = [dict(file=f"br{int(z)}", sha256=str(h)) for z, h in zip(arrays["z"], arrays["sha256"])]
    return dict(
        name=LIBRARY, subsystem="core", version=1, kind="interpolation",
        description="Seltzer-Berger scaled bremsstrahlung cross section chi(Z, kappa, ln T) [mb] of G4EMLOW 8.6.1 "
                    "brem_SB, for the elements of materials.ELEMENTS (array z), interpolated bilinearly and clamped "
                    "to the nodes as G4Physics2DVector::Value.",
        axes=[Axis("kappa", "1", arrays["kappa"], frame="k / T", array="kappa", policy="clip",
                   description="photon energy over kinetic energy (interpolation nodes)").describe(),
              Axis("lnT", "ln(MeV)", arrays["lnT"], frame="ln of the kinetic energy", array="lnT", policy="clip",
                   description="interpolation nodes; T above T_MAX (1 GeV) is refused by the callers").describe()],
        outputs=[dict(name="chi", unit="mb", dtype="float64", description="(beta^2 / Z^2) k dsigma/dk")],
        source=dict(description="G4EMLOW 8.6.1 brem_SB data files, values unchanged", samples=[], files=files),
        generator=dict(name="Geant4 data set G4EMLOW", release="8.6.1 (Geant4 11.3.2)", physics_list=None,
                       configuration="brem_SB/br<Z>"),
        release=dict(repository="RobMina/hep-simkernels", commit="0ecba79",
                     entry_point="python3 -m hepsimkernels.ebrem convert",
                     note="built by this converter at this commit with the default materials.ELEMENTS "
                          "(37 elements)"),
        seeds={}, geometry=dict(tag="none (element data)", hash=None), config_hash=None,
        split=dict(training=None, held_out=None, rule="not trained: Geant4 data converted unchanged"),
        dtype=dict(storage={"chi": "float64", "nodes": "float64"}, compute=["float32", "float64"],
                   notes="host interpolation in float64; device tables (eslab_jax) are built from it in the "
                         "compute dtype"),
        rng=dict(host="none", device="none"),
        domain=dict(coverage="T from T_MIN (1 keV) to T_MAX (1 GeV); kappa and ln T clamped to the nodes",
                    fallbacks=[]),
        validation=dict(status="tested, not closed",
                        record="core/docs/validation.md (electron slabs against Geant4 option 4)"),
        unrecorded=dict(config_hash="no build configuration beyond the data files"),
        legacy=dict(schema=0, format="npz without a manifest"),
    )


def write_shipped_manifest(path=DATA):
    """(Re)write the sidecar manifest of the frozen bundled table; the .npz is not touched. The bundled .npz also
    embeds its manifest and the checked load requires the two to be equal: rewrite its __manifest__ member to match."""
    return LS.write_sidecar(path, manifest_fields(LS.load_arrays(path)))


@lru_cache(maxsize=None)
def tables(path=DATA):
    """(z -> row, kappa nodes, ln T nodes, chi[row, lnT, kappa]) from the bundled npz (checked load)."""
    d = LS.load(path, expect={"name": LIBRARY}).arrays
    return {int(z): i for i, z in enumerate(d["z"])}, d["kappa"], d["lnT"], d["chi"]


def _bin(nodes, v):
    """G4Physics2DVector bin: lower node index in [0, n - 2], v already clamped to the node range."""
    return np.clip(np.searchsorted(nodes, v, side="right") - 1, 0, nodes.size - 2)


def chi(z, kappa, lnT):
    """Bilinear chi [mb] of element z, clamped to the table as G4Physics2DVector::Value (no bicubic)."""
    row, xs, ys, c = tables()
    t = c[row[int(z)]]
    x = np.clip(np.asarray(kappa, float), xs[0], xs[-1])
    y = np.clip(np.asarray(lnT, float), ys[0], ys[-1])
    i, j = _bin(xs, x), _bin(ys, y)
    x1, x2, y1, y2 = xs[i], xs[i + 1], ys[j], ys[j + 1]
    return ((y2 - y) * (t[j, i] * (x2 - x) + t[j, i + 1] * (x - x1))
            + (y - y1) * (t[j + 1, i] * (x2 - x) + t[j + 1, i + 1] * (x - x1))) / ((x2 - x1) * (y2 - y1))


def _chi_many(zs, kappa, lnT):
    """chi [mb] of the elements zs at once: shape (len(zs),) + the broadcast shape of kappa and lnT. The same bilinear
    arithmetic as chi, in the same order, so every value equals chi(z, kappa, lnT) bit for bit."""
    row, xs, ys, c = tables()
    t = c[[row[int(z)] for z in zs]]
    x, y = np.broadcast_arrays(np.clip(np.asarray(kappa, float), xs[0], xs[-1]),
                               np.clip(np.asarray(lnT, float), ys[0], ys[-1]))
    i, j = _bin(xs, x), _bin(ys, y)
    x1, x2, y1, y2 = xs[i], xs[i + 1], ys[j], ys[j + 1]
    return ((y2 - y) * (t[:, j, i] * (x2 - x) + t[:, j, i + 1] * (x - x1))
            + (y - y1) * (t[:, j + 1, i] * (x2 - x) + t[:, j + 1, i + 1] * (x - x1))) / ((x2 - x1) * (y2 - y1))


def atom_densities(mat):
    """[(Z, atoms per mm3)] of the material's elements."""
    return [(ELEMENTS[e][0], mat.rho * N_A * w / ELEMENTS[e][1] * 1e-3) for e, w in mat.fractions.items()]


def _high(T):
    """Boolean mask of the tracks above T_MAX, or None when there are none (the Seltzer-Berger path unchanged)."""
    hi = T > T_MAX
    return hi if hi.any() else None


def _kdsdk(z, k, T, positron):
    """k dsigma/dk per atom [mm2] without the Ter-Mikaelian factor (ComputeDXSectionPerAtom times the constant)."""
    lnT = np.log(T)
    pt2 = T * (T + 2 * ME)
    invb2 = (T + ME) ** 2 / pt2
    v = z * z * chi(z, k / T, lnT) * invb2 * MB_MM2
    if positron:
        e2 = T - k
        invbeta1 = np.sqrt(invb2)
        invbeta2 = (e2 + ME) / np.sqrt(np.where(e2 > 0, e2 * (e2 + 2 * ME), 1.0))
        dum0 = 2 * np.pi * ALPHA * z * (invbeta1 - invbeta2)
        v = np.where((e2 > 0) & (dum0 >= -12.0), v * np.exp(np.maximum(dum0, -12.0)), 0.0)
    return v


def _kdsdk_many(zs, k, T, positron):
    """_kdsdk of the elements zs at once: shape (len(zs),) + the broadcast shape of k and T, each row equal to
    _kdsdk(z, k, T, positron) bit for bit (same operations in the same order)."""
    zz = np.asarray(zs, float).reshape((-1,) + (1,) * np.ndim(k * T))
    lnT = np.log(T)
    pt2 = T * (T + 2 * ME)
    invb2 = (T + ME) ** 2 / pt2
    v = zz * zz * _chi_many(zs, k / T, lnT) * invb2 * MB_MM2
    if positron:
        e2 = T - k
        invbeta1 = np.sqrt(invb2)
        invbeta2 = (e2 + ME) / np.sqrt(np.where(e2 > 0, e2 * (e2 + 2 * ME), 1.0))
        dum0 = 2 * np.pi * ALPHA * zz * (invbeta1 - invbeta2)
        # lanes with k >= T (left out by the callers) get a finite exponent; the others are unchanged
        v = np.where((e2 > 0) & (dum0 >= -12.0), v * np.exp(np.maximum(np.where(e2 > 0, dum0, -12.0), -12.0)), 0.0)
    return v


def _kdsdk_material(mat, k, T, positron):
    """sum_i N_i k dsigma_i/dk / (1 + k_p^2 / k^2) [mm-1]."""
    kp2 = MIGDAL * mat.electron_density_per_mm3 * (T + ME) ** 2
    atoms = atom_densities(mat)
    per = _kdsdk_many([z for z, _ in atoms], k, T, positron)
    s = 0
    for row, (_, n) in enumerate(atoms):    # the order of the former sum(): equal results
        s = s + n * per[row]
    return s / (1 + kp2 / (k * k))


_CHUNK = 1 << 22    # elements x quadrature points x tracks evaluated at once (bounds the batched arrays)


def _chunks(n, per_track):
    step = max(1, _CHUNK // max(1, per_track))
    return [slice(a, min(n, a + step)) for a in range(0, n, step)]


def dedx_restricted(mat, T, kcut, positron=False, lpm=True):
    """Radiative energy loss [MeV/mm] to photons below kcut (ComputeDEDXPerVolume; kcut >= T gives the total). Above
    T_MAX: ebrem_rel with the process-table factor (lpm=False: no LPM suppression there)."""
    T = np.atleast_1d(np.asarray(T, float))
    hi = _high(T)
    if hi is not None:
        from . import ebrem_rel
        out = np.empty_like(T)
        out[hi] = ebrem_rel.dedx_restricted(mat, T[hi], kcut, lpm=lpm, smooth=True, positron=positron)
        out[~hi] = dedx_restricted(mat, T[~hi], kcut, positron)
        return out
    etot = T + ME
    tmax = np.minimum(kcut, T)
    amax = tmax / etot
    nsub = (20 * amax).astype(int) + 3
    delta = amax / nsub
    out = np.zeros_like(T)
    live = np.flatnonzero(T > T_MIN)
    nmax = int(nsub[live].max(initial=0))
    ne = len(mat.fractions)
    for c in _chunks(live.size, ne * nmax * _XGL.size):
        # Every (sub-interval, Gauss point) of the tracks in one call; lanes past a track's nsub are evaluated at a
        # valid k and left out of the sum below, which adds the terms in the former order (equal results).
        idx = live[c]
        dl, el, Tl, ns = delta[idx], etot[idx], T[idx], nsub[idx]
        sx = (np.arange(nmax)[:, None] + _XGL[None, :]).reshape(-1, 1)
        f = _kdsdk_material(mat, sx * dl * el, Tl, positron).reshape(nmax, _XGL.size, idx.size)
        acc = np.zeros(idx.size)
        for sub in range(nmax):
            on = sub < ns
            for g, w in enumerate(_WGL):
                acc = np.where(on, acc + w * f[sub, g], acc)
        out[idx] = acc
    return np.maximum(out * delta * etot, 0.0)


def _xsec_atoms(zs, T, kmin, positron, kp2):
    """ComputeXSectionPerAtom(kmin) times the constant for the elements zs (rows): integral of dsigma/dk per atom
    from kmin to T [mm2], with the Ter-Mikaelian factor of the material (kp2). All (sub-interval, Gauss point) lanes
    are evaluated in one call; lanes past a track's nsub are left out of the sum, which adds the terms in the
    former per-point order (results equal to the former loop)."""
    etot = T + ME
    amin, amax = np.log(kmin / etot), np.log(T / etot)
    nsub = (0.45 * (amax - amin)).astype(int) + 4
    delta = (amax - amin) / nsub
    out = np.zeros((len(zs), T.size))
    nmax = int(nsub.max(initial=0))
    for c in _chunks(T.size, len(zs) * nmax * _XGL.size):
        sx = (np.arange(nmax)[:, None] + _XGL[None, :]).reshape(-1, 1)
        k = np.exp(amin[c] + sx * delta[c]) * etot[c]
        f = (_kdsdk_many(zs, k, T[c], positron)).reshape(len(zs), nmax, _XGL.size, -1)
        tm = (1 + kp2[c] / (k * k)).reshape(nmax, _XGL.size, -1)
        ns = nsub[c]
        acc = np.zeros((len(zs), ns.size))
        for sub in range(nmax):
            on = sub < ns
            for g, w in enumerate(_WGL):
                acc = np.where(on, acc + w * f[:, sub, g] / tm[sub, g], acc)
        out[:, c] = acc
    return np.maximum(out * delta, 0.0)


def _xsec_atom(z, T, kmin, positron, kp2):
    """ComputeXSectionPerAtom(kmin) times the constant: integral of dsigma/dk per atom from kmin to T [mm2], with
    the Ter-Mikaelian factor of the material (kp2)."""
    return _xsec_atoms([z], T, kmin, positron, kp2)[0]


def _partial_xsec(mat, T, kcut, positron):
    """N_i sigma_i [mm-1] per element (rows) for T > kcut."""
    kp2 = MIGDAL * mat.electron_density_per_mm3 * (T + ME) ** 2
    kmin = np.full(T.shape, float(kcut))
    atoms = atom_densities(mat)
    per = _xsec_atoms([z for z, _ in atoms], T, kmin, positron, kp2)
    return np.array([n * per[row] for row, (_, n) in enumerate(atoms)])


def xsec_per_mm(mat, T, kcut, positron=False, lpm=True):
    """Macroscopic cross section [mm-1] for a photon above kcut (ComputeCrossSectionPerAtom, kmax = T). Above T_MAX:
    ebrem_rel with the process-table factor."""
    T = np.atleast_1d(np.asarray(T, float))
    hi = _high(T)
    if hi is not None:
        from . import ebrem_rel
        out = np.empty_like(T)
        out[hi] = ebrem_rel.xsec_per_mm(mat, T[hi], kcut, lpm=lpm, smooth=True, positron=positron)
        out[~hi] = xsec_per_mm(mat, T[~hi], kcut, positron)
        return out
    out = np.zeros_like(T)
    on = (T > T_MIN) & (T > kcut)
    if on.any():
        out[on] = _partial_xsec(mat, T[on], kcut, positron).sum(axis=0)
    return out


def _select_element(rng, mat, T, kcut, positron):
    """SelectTargetAtom: element index per track with probability N_i sigma_i(T, kcut)."""
    if len(mat.fractions) == 1:
        return np.zeros(T.size, int)
    cum = np.cumsum(_partial_xsec(mat, T, kcut, positron), axis=0)
    u = rng.random(T.size) * cum[-1]
    return np.minimum((u[None, :] > cum).sum(axis=0), cum.shape[0] - 1)


def sample_k(rng, mat, T, kcut, positron=False, return_z=False, lpm=True):
    """Photon energies [MeV] above kcut for tracks of kinetic energy T (SelectTargetAtom + SampleEnergyTransfer).
    Tracks above T_MAX: ebrem_rel.sample_k (drawn after the others)."""
    T = np.atleast_1d(np.asarray(T, float))
    if np.any(T <= kcut):
        raise ValueError("sample_k needs T > kcut")
    hi = _high(T)
    if hi is not None:
        from . import ebrem_rel
        k, z = np.empty_like(T), np.empty(T.size, int)
        if (~hi).any():
            k[~hi], z[~hi] = sample_k(rng, mat, T[~hi], kcut, positron, return_z=True)
        k[hi], z[hi] = ebrem_rel.sample_k(rng, mat, T[hi], kcut, lpm=lpm, return_z=True)
        return (k, z) if return_z else k
    zs = np.array([z for z, _ in atom_densities(mat)])
    z = zs[_select_element(rng, mat, T, kcut, positron)]
    lnT = np.log(T)
    kp2 = MIGDAL * mat.electron_density_per_mm3 * (T + ME) ** 2
    xmin = np.log(kcut * kcut + kp2)
    xrange = np.log(T * T + kp2) - xmin
    x0 = kcut / T
    vmax = np.empty_like(T)
    for zz in np.unique(z):
        m = z == zz
        vmax[m] = chi(zz, x0[m], lnT[m]) * 1.02
        lim = (not positron) & (x0[m] < 0.97) & ((T[m] > 300.0) | (T[m] < 0.02))
        if lim.any():
            ylim = np.minimum(chi(zz, 0.97, 4 * np.log(10.0)), 1.1 * chi(zz, 0.97, lnT[m]))
            vmax[m] = np.where(lim, np.maximum(vmax[m], ylim), vmax[m])
    vmax = np.where(x0 < 0.05, vmax * 1.2, vmax)
    if positron:
        e1 = T - kcut
        invbeta1 = (e1 + ME) / np.sqrt(e1 * (e1 + 2 * ME))
    k = np.empty_like(T)
    todo = np.ones(T.size, bool)
    for _ in range(_NCOUNT_MAX):
        idx = np.flatnonzero(todo)
        if idx.size == 0:
            break
        r0, r1 = rng.random(idx.size), rng.random(idx.size)
        g = np.sqrt(np.maximum(np.exp(xmin[idx] + r0 * xrange[idx]) - kp2[idx], 0.0))
        v = np.empty(idx.size)
        for zz in np.unique(z[idx]):
            m = z[idx] == zz
            v[m] = chi(zz, g[m] / T[idx][m], lnT[idx][m])
        if positron:
            e2 = T[idx] - g
            invbeta2 = (e2 + ME) / np.sqrt(np.where(e2 > 0, e2 * (e2 + 2 * ME), 1.0))
            dum0 = 2 * np.pi * ALPHA * z[idx] * (invbeta1[idx] - invbeta2)
            v = np.where((e2 > 0) & (dum0 >= -12.0), v * np.exp(np.maximum(dum0, -12.0)), 0.0)
        k[idx] = g
        acc = v >= vmax[idx] * r1
        todo[idx[acc]] = False
    return (k, z) if return_z else k


def sample_cos_theta(rng, T, k, z):
    """G4Generator2BS: photon polar angle cosine relative to the parent direction (Koch-Motz 2BS, PIRS-0203)."""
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
    return 1 - 2 * y / ymax


def rotate_uz(d, local):
    """CLHEP Hep3Vector::rotateUz: local directions (n, 3) in the frame whose z axis is the unit vector d (n, 3)."""
    d = np.asarray(d, float)
    u1, u2, u3 = d[:, 0], d[:, 1], d[:, 2]
    up = u1 * u1 + u2 * u2
    x, y, zl = local[:, 0], local[:, 1], local[:, 2]
    s = np.sqrt(np.where(up > 0, up, 1.0))
    out = np.empty_like(local)
    out[:, 0] = np.where(up > 0, (u1 * u3 * x - u2 * y) / s + u1 * zl, np.where(u3 > 0, x, -x))
    out[:, 1] = np.where(up > 0, (u2 * u3 * x + u1 * y) / s + u2 * zl, np.where(u3 > 0, y, -y))
    out[:, 2] = np.where(up > 0, -s * x + u3 * zl, np.where(u3 > 0, zl, -zl))
    return out


def emit(rng, T, d, k, z):
    """One emission per row: photon directions (2BS) and the parent's new direction (p d - k d_gamma, normalised)."""
    T = np.asarray(T, float)
    cost = sample_cos_theta(rng, T, k, z)
    sint = np.sqrt((1 - cost) * (1 + cost))
    phi = 2 * np.pi * rng.random(T.size)
    dg = rotate_uz(d, np.stack([sint * np.cos(phi), sint * np.sin(phi), cost], axis=1))
    p = np.sqrt(T * (T + 2 * ME))
    de = p[:, None] * d - np.asarray(k, float)[:, None] * dg
    return dg, de / np.linalg.norm(de, axis=1, keepdims=True)


def sample_along(rng, mat, T, length, kcut, positron=False, lpm=True):
    """Discrete photons above kcut along `length` [mm] with no other loss: each free path from sigma at the current
    energy, the energy reduced after each photon. Returns (track index, distance from the start [mm], k [MeV],
    element Z) of every photon and the kinetic energy at the end."""
    T = np.array(np.atleast_1d(T), float)
    full = np.broadcast_to(np.asarray(length, float), T.shape)
    done = np.zeros_like(T)
    out = []
    live = np.flatnonzero((T > kcut) & (full > 0))
    while live.size:
        sig = xsec_per_mm(mat, T[live], kcut, positron, lpm=lpm)
        s = done[live] + np.where(sig > 0, rng.exponential(1.0, live.size) / np.where(sig > 0, sig, 1.0), np.inf)
        hit = s < full[live]
        idx = live[hit]
        if idx.size:
            k, z = sample_k(rng, mat, T[idx], kcut, positron, return_z=True, lpm=lpm)
            out.append((idx, s[hit], k, z))
            T[idx] -= k
            done[idx] = s[hit]
        live = idx[T[idx] > kcut]
    if not out:
        e = np.empty(0)
        return e.astype(int), e, e, e.astype(int), T
    idx, s, k, z = (np.concatenate(c) for c in zip(*out))
    return idx, s, k, z, T


def _main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m hepsimkernels.ebrem")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="rebuild the bundled npz from a G4EMLOW brem_SB directory")
    c.add_argument("src")
    c.add_argument("out")
    args = ap.parse_args(argv)
    if args.cmd == "convert":
        convert(args.src, args.out)


if __name__ == "__main__":
    _main()
