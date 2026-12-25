"""Electron and positron multiple scattering of Geant4 11.3.2's EM option 4 (FTFP_BERT_EMZ) for the slab stepper.

Option 4 scatters e+- with G4GoudsmitSaundersonMscModel (GS) below MSC_ENERGY_LIMIT = 100 MeV and with
G4WentzelVIModel plus single Coulomb scattering above it. This module holds the GS part and the per-element Wentzel
pieces; emsc_vi holds the WentzelVI step physics, which eslab applies to steps that start above the limit.

GS cross section, with option 4's Mott correction (G4EmParameters::UseMottCorrection), for a whole material:

* Moliere's b_c and chi_c^2 with Z(Z+1) weights (G4GoudsmitSaundersonTable::InitMoliereMSCParams, Z capped at 98);
* the screening parameter A = chi_c^2 / (4 p^2 b_c) kappa(T), kappa the material's Mott-corrected screening factor of
  G4GSMottCorrection::InitMCDataMaterial, from the per-element factors of G4EMLOW 8.6.1 msc_GS/MottCor (bundled as
  data/gsmott_G4EMLOW8.6.1.npz), linear in beta^2 (ln T below 100 keV) between its 31 energies;
* the elastic mean free path lambda_0 = beta^2 (1 + A) kappa / (b_c xi), xi the scattering-power correction of
  G4GoudsmitSaundersonTable::InitSCPCorrection (Kawrakow 1996: the electron share above the production threshold is
  delta production, not elastic scattering; e+ use the e+ threshold, pcut);
* angles u = 1 - cos(theta) from the screened Rutherford density p(u) = 2A(1+A) / (u + 2A)^2 on [0, 2], accepted with
  the material's Mott rejection function R(sin(theta/2)) (the delta = 0 table of G4GSMottCorrection: elements
  weighted by n Z(Z+1), maximum 1; linear in sin(theta/2) on 32 nodes, a cubic in the last bin). The accepted density
  is p R / N, N = int_0^2 p R du, at the rate 1 / lambda_0 (a rejected angle is redrawn: the rate does not change).
  Geant4 picks one of the two neighbouring energy nodes of R at random; here R is their linear blend (the same
  weights): the accepted densities differ only by the ratio of the two nodes' N, and above 50 MeV (beta^2 > 0.9999)
  both use the last node.

Option 4 runs GS with error-free stepping (MscStepLimitType fUseSafetyPlus, skin 3, range factor 0.08); emsc_gs
follows that step. Its half-step angles are sampled here with a mixed (class II) scheme on the cross section above, as
PENELOPE: collisions with u > u_c are hard and sampled one by one; u_c is chosen so that the hard mean free path is
C1 times the first transport mean free path lambda_1 (or shorter, max_hard_path). The soft collisions of a path of
length L add up to one deflection with <u> = 1 - exp(-L Sigma_1,soft), u drawn from an exponential (a
two-dimensional Gaussian in the small-angle limit). The integrals of p R are closed forms per bin of R.

Wentzel pieces (G4WentzelOKandVIxSection, light-particle branch): the per-element screening s of SetupTarget (in u),
the largest angle of scattering on atomic electrons (ComputeMaxElectronScattering), the electron Mott/Rutherford fit
of G4ScreeningMottCrossSection (G4MottData coefficients, data/mott_G4MottData_11.3.2.npz). Energies in MeV, lengths
in mm.

The mixed model this module held before option 4 (the class II scheme on the Wentzel cross section itself) stays
selectable, unchanged, as emsc_mixed.
"""
import argparse
import hashlib
import re
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import ebrem
from .eloss import ME
from hepsimlib.library import store as LS
from .materials import ELEMENTS

ALPHA = 1 / 137.035999
FINE2 = 5.325135453e-5                           # alpha^2 as written in G4GoudsmitSaundersonTable / G4GSMottCorrection
COEFF = 2 * np.pi * (ME * ebrem.RE_MM) ** 2      # MeV2 mm2
SCREEN_A0 = 0.5 * ALPHA ** 2 * (ME / 0.88534) ** 2   # ScreenRSquareElec / Z^(2/3) [MeV2]
FORM_FACTOR = 6.937e-6                           # MeV-2, times A^0.54 (G4WentzelOKandVIxSection::InitialiseA)
FORM_FACTOR_H = 3.097e-6                         # MeV-2, hydrogen (FormFactor[1])
MSC_ENERGY_LIMIT = 100.0   # MeV: GS below, WentzelVI + single Coulomb scattering above (G4EmParameters::MscEnergyLimit)
C1 = 0.05                                        # hard mean free path / lambda_1
U_MAX = 2.0
MOTT_DATA = Path(__file__).resolve().parent / "data" / "mott_G4MottData_11.3.2.npz"
MOTT_BETA_SHIFT = 0.7181228                       # G4ScreeningMottCrossSection::RatioMottRutherfordCosT
GS_MOTT_DATA = Path(__file__).resolve().parent / "data" / "gsmott_G4EMLOW8.6.1.npz"
GS_LOW_LIMIT = 1e-4        # MeV: GS model low-energy limit (G4VEmModel default), lower end of the SCP table
_TGRID = np.geomspace(1e-3, 1e3, 241)
_LNRATE = np.linspace(-12.0, 20.0, 257)          # ln(hard collisions per mm) grid of the u_c table
_LNU = np.linspace(np.log(1e-18), np.log(U_MAX), 1201)   # ln u grid on which the u_c table is inverted

# G4GSMottCorrection grids
GS_NUM_EKIN, GS_NUM_BETA2, GS_NUM_DELTA, GS_NUM_ANGLE, GS_MAX_Z = 31, 16, 28, 32, 98
GS_MIN_EKIN, GS_MID_EKIN, GS_MAX_BETA2 = 1e-3, 0.1, 0.9999
_GS_LOG_MIN = np.log(GS_MIN_EKIN)
_GS_INV_LOG_DEL = (GS_NUM_EKIN - GS_NUM_BETA2) / np.log(GS_MID_EKIN / GS_MIN_EKIN)
_GS_MIN_BETA2 = GS_MID_EKIN * (GS_MID_EKIN + 2 * ME) / (GS_MID_EKIN * (GS_MID_EKIN + 2 * ME) + ME * ME)
_GS_INV_DEL_BETA2 = (GS_NUM_BETA2 - 1.0) / (GS_MAX_BETA2 - _GS_MIN_BETA2)
GS_SYMBOLS = ("H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K",
              "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb",
              "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs",
              "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf",
              "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac",
              "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf")
_A_NODES = np.arange(GS_NUM_ANGLE) / (GS_NUM_ANGLE - 1.0)       # sin(theta/2) nodes of the rejection function
_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)


_CACHE = {}


def _cached(key, build):
    if key not in _CACHE:
        _CACHE[key] = build()
    return _CACHE[key]


def elements(mat):
    """(Z, atoms per mm3, A) arrays of the material's elements."""
    return _cached(("elements", mat.name), lambda: _elements(mat))


def _elements(mat):
    rows = [(ELEMENTS[e][0], mat.rho * 6.02214076e23 * w / ELEMENTS[e][1] * 1e-3, ELEMENTS[e][1])
            for e, w in mat.fractions.items()]
    z, n, a = (np.array(c, float) for c in zip(*rows))
    return z, n, a


def kinematics(T):
    """(p^2 [MeV2], 1/beta^2, tau) of e+- with kinetic energy T."""
    T = np.asarray(T, float)
    mom2 = T * (T + 2 * ME)
    return mom2, (T + ME) ** 2 / mom2, T / ME


# --- per-element Wentzel pieces (G4WentzelOKandVIxSection) ----------------------------------------------------------

def screening(z, T):
    """Screening s (in u = 1 - cos theta) per element (rows) and energy (columns), light-particle branch of
    G4WentzelOKandVIxSection::SetupTarget (hydrogen: ScreenRSquare[1] / p^2, without the 1.13 factor)."""
    mom2, invb2, tau = kinematics(T)
    z = np.asarray(z, float)[:, None]
    z23 = z ** (2.0 / 3.0)
    f = np.minimum(1.13 * z, 1.13 + 3.76 * z * z * invb2 * ALPHA ** 2 * np.sqrt(tau / (tau + z23)))
    f = np.where(z == 1, 1.0, f)
    return f * SCREEN_A0 * z23 / mom2


def u_electron(T, tcut, positron=False):
    """Largest u of scattering on atomic electrons: the angle at which the transfer reaches min(tcut, tmax)
    (ComputeMaxElectronScattering, light particles)."""
    T = np.asarray(T, float)
    mom2 = T * (T + 2 * ME)
    t = np.minimum(tcut, T if positron else 0.5 * T)
    mom21 = t * (t + 2 * ME)
    t1 = T - t
    mom22 = t1 * (t1 + 2 * ME)
    ctm = (mom2 + mom22 - mom21) * 0.5 / np.sqrt(np.maximum(mom2 * mom22, 1e-300))
    ctm = np.where(ctm < 1.0, ctm, 1.0)
    if not positron:
        ctm = np.maximum(ctm, 0.0)
    return np.clip(1.0 - ctm, 0.0, U_MAX)


def _g(x):
    """integral_0^x v / (1 + v)^2 dv = ln(1 + x) - x / (1 + x)."""
    x = np.asarray(x, float)
    small = x < 1e-3
    xs = np.where(small, x, 0.0)
    return np.where(small, xs * xs * (0.5 - xs * (2.0 / 3.0 - 0.75 * xs)), np.log1p(x) - x / (1 + x))


def form_factor_const(z, a):
    """Exponential nuclear form-factor constant [MeV-2] per element (G4WentzelOKandVIxSection::FormFactor)."""
    z = np.asarray(z, float)
    return np.where(z == 1, FORM_FACTOR_H, FORM_FACTOR * np.asarray(a, float) ** 0.54)


# --- the electron Mott fit of G4ScreeningMottCrossSection ------------------------------------------------------------

def convert_mott(header, out):
    """Write the npz of the electron Mott/Rutherford fit coefficients fMottCoef[93][5][6] from a Geant4
    G4MottData.hh (values unchanged; SHA-256 of the header inside)."""
    text = Path(header).read_text()
    block = text[text.index("fMottCoef[93][5][6]"):]
    block = block[block.index("{"):block.index("};") + 1]
    vals = np.array([float(v) for v in re.findall(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", block)])
    if vals.size != 93 * 5 * 6:
        raise ValueError(f"{header}: {vals.size} numbers in fMottCoef, expected {93 * 5 * 6}")
    arrays = dict(coef=vals.reshape(93, 5, 6), sha256=np.array(hashlib.sha256(text.encode()).hexdigest()),
                  source=np.array("Geant4 11.3.2 G4MottData.hh fMottCoef"))
    return LS.save(out, arrays, mott_manifest_fields(arrays))


MOTT_LIBRARY = "core.mott.g4_11_3_2"


def mott_manifest_fields(arrays):
    """Manifest fields of the Mott coefficient table (hepsimlib.library.manifest), from its arrays."""
    return dict(
        name=MOTT_LIBRARY, subsystem="core", version=1, kind="parametric",
        description="Electron Mott/Rutherford ratio fit coefficients fMottCoef[Z][j][k] (Z = 0..92) of Geant4 "
                    "11.3.2 G4MottData.hh, values unchanged (G4ScreeningMottCrossSection::RatioMottRutherfordCosT).",
        axes=[],
        outputs=[dict(name="coef", unit="1", dtype="float64", description="a[Z, j, k] of the ratio polynomial")],
        source=dict(description="Geant4 11.3.2 G4MottData.hh, fMottCoef block", samples=[],
                    files=[dict(file="G4MottData.hh", sha256=str(arrays["sha256"]))]),
        generator=dict(name="Geant4", release="11.3.2", physics_list=None, configuration="G4MottData.hh"),
        release=dict(repository="RobMina/hep-simkernels", commit="0f5cbf5",
                     entry_point="python3 -m hepsimkernels.emsc convert-mott",
                     note="the shipped table was built by this converter before it moved to hep-simkernels "
                          "(RobMina/mu2e-fastsim 2dde6c6); the parsing is unchanged, so it gives the same arrays "
                          "(the converter now also embeds the manifest; the shipped file keeps it in this sidecar)"),
        seeds={}, geometry=dict(tag="none (element data)", hash=None), config_hash=None,
        split=dict(training=None, held_out=None, rule="not trained: Geant4 constants converted unchanged"),
        dtype=dict(storage={"coef": "float64"}, compute=["float32", "float64"],
                   notes="host in float64; device tables (eslab_jax) are built from it in the compute dtype"),
        rng=dict(host="none", device="none"),
        domain=dict(coverage="Z 0..92 (an index outside raises IndexError)", fallbacks=[]),
        validation=dict(status="tested, not closed",
                        record="core/docs/validation.md (electron slabs against Geant4 option 4)"),
        unrecorded=dict(config_hash="no build configuration beyond the header"),
        legacy=dict(schema=0, format="npz without a manifest"),
    )


def write_shipped_mott_manifest(path=MOTT_DATA):
    """(Re)write the sidecar manifest of the frozen bundled table; the .npz is not touched."""
    return LS.write_sidecar(path, mott_manifest_fields(LS.load_arrays(path)))


@lru_cache(maxsize=None)
def mott_coefficients(path=MOTT_DATA):
    """fMottCoef[Z][j][k] (Z = 0..92) of the bundled npz (checked load)."""
    return LS.load(path, expect={"name": MOTT_LIBRARY}).arrays["coef"]


def mott_ratio_table(z, u, beta):
    """Mott/Rutherford ratio of electrons, sum_j sqrt(u)^j sum_k a[Z, j, k] (beta - 0.7181228)^k
    (G4ScreeningMottCrossSection::RatioMottRutherfordCosT, Boschini et al. / Lijian et al. fit; Z capped at 92)."""
    a = mott_coefficients()[np.minimum(np.asarray(z, int), 92)]  # (..., 5, 6)
    b0 = np.asarray(beta, float) - MOTT_BETA_SHIFT
    bk = np.stack([b0 ** k for k in range(6)], axis=-1)        # (..., 6)
    aj = (a * bk[..., None, :]).sum(axis=-1)                   # (..., 5)
    su = np.sqrt(np.asarray(u, float))
    return sum(aj[..., j] * su ** j for j in range(5))


# --- the GS Mott-correction data (G4EMLOW msc_GS/MottCor) -------------------------------------------------------------

GS_MOTT_LIBRARY = "core.gsmott.g4emlow_8_6_1"


def convert_gs_mott(directory, out):
    """Write the npz of G4GSMottCorrection's per-element data from a G4EMLOW 8.6.1 msc_GS/MottCor directory (el/ and
    pos/, files rej_<symbol>.z): for Z = 1..98 and e- (0), e+ (1) on the 31 energies, the three correction factors
    (screening, first moment, G2/G1) and the delta = 0 (single scattering) rejection function on 32 sin(theta/2)
    nodes with the cubic of its last bin, values unchanged (the delta > 0 tables are not kept: the class-II scheme
    needs only the single-scattering cross section). Each source file's SHA-256 is kept."""
    directory = Path(directory)
    nz, ne, na = GS_MAX_Z + 1, GS_NUM_EKIN, GS_NUM_ANGLE
    per = 3 + GS_NUM_DELTA * (na + 4)
    fac = np.zeros((2, nz, ne, 3))
    rej = np.zeros((2, nz, ne, na))
    spl = np.zeros((2, nz, ne, 4))
    sha = np.full((2, nz), "", dtype="<U64")
    for p, sub in enumerate(("el", "pos")):
        for z in range(1, nz):
            raw = (directory / sub / f"rej_{GS_SYMBOLS[z - 1]}.z").read_bytes()
            vals = np.array(zlib.decompress(raw).split(), float)
            if vals.size != ne * per:
                raise ValueError(f"{sub}/rej_{GS_SYMBOLS[z - 1]}.z: {vals.size} numbers, expected {ne * per}")
            v = vals.reshape(ne, per)
            fac[p, z] = v[:, :3]
            rej[p, z] = v[:, 3:3 + na]
            spl[p, z] = v[:, 3 + na:3 + na + 4]
            sha[p, z] = hashlib.sha256(raw).hexdigest()
    arrays = dict(factors=fac, rej=rej, spline=spl, sha256=sha,
                  source=np.array("G4EMLOW 8.6.1 msc_GS/MottCor el/ and pos/ rej_<symbol>.z (Geant4 11.3.2)"))
    return LS.save(out, arrays, gs_mott_manifest_fields(arrays))


def gs_mott_manifest_fields(arrays):
    """Manifest fields of the GS Mott-correction table, from its arrays."""
    files = [dict(file=f"msc_GS/MottCor/{sub}/rej_{GS_SYMBOLS[z - 1]}.z", sha256=str(arrays["sha256"][p, z]))
             for p, sub in enumerate(("el", "pos")) for z in range(1, GS_MAX_Z + 1)]
    return dict(
        name=GS_MOTT_LIBRARY, subsystem="core", version=1, kind="parametric",
        description="Per-element data of G4GSMottCorrection (Goudsmit-Saunderson msc with Mott correction, EM option "
                    "4) from G4EMLOW 8.6.1 msc_GS/MottCor, values unchanged: factors[p, Z, iek, (screening, first "
                    "moment, G2/G1)] and the delta = 0 rejection function rej[p, Z, iek, 32] with the cubic of its "
                    "last bin spline[p, Z, iek, 4]; p = 0 e-, 1 e+; Z = 1..98; 31 energies (1 keV-100 keV in ln E, "
                    "then beta^2 to 0.9999).",
        axes=[],
        outputs=[dict(name="factors", unit="1", dtype="float64", description="correction factors per energy"),
                 dict(name="rej", unit="1", dtype="float64", description="Mott/Rutherford rejection function, delta 0"),
                 dict(name="spline", unit="1", dtype="float64", description="a + b x + c x^2 + d x^3, last bin")],
        source=dict(description="G4EMLOW 8.6.1 msc_GS/MottCor (shipped with Geant4 11.3.2)", samples=[], files=files),
        generator=dict(name="Geant4", release="11.3.2", physics_list="FTFP_BERT_EMZ",
                       configuration="G4EMLOW 8.6.1 msc_GS/MottCor"),
        release=dict(repository="RobMina/hep-simkernels", commit="b67415b",
                     entry_point="hepsimkernels.emsc.convert_gs_mott"),
        seeds={}, geometry=dict(tag="none (element data)", hash=None), config_hash=None,
        split=dict(training=None, held_out=None, rule="not trained: Geant4 data converted unchanged"),
        dtype=dict(storage={"factors": "float64", "rej": "float64", "spline": "float64"},
                   compute=["float32", "float64"],
                   notes="host in float64; device tables (eslab_jax, emsc_jax) are built from it in the compute dtype"),
        rng=dict(host="none", device="none"),
        domain=dict(coverage="Z 1..98 (Geant4 caps Z at 98)", fallbacks=[]),
        validation=dict(status="tested, not closed", record="validation/g4slab (electron slabs against Geant4 option 4)"),
        unrecorded=dict(config_hash="no build configuration beyond the data files"),
    )


@lru_cache(maxsize=None)
def gs_mott_data(path=GS_MOTT_DATA):
    """(factors, rej, spline) of the bundled GS Mott-correction table (checked load)."""
    a = LS.load(path, expect={"name": GS_MOTT_LIBRARY}).arrays
    return a["factors"], a["rej"], a["spline"]


# --- the GS cross section of a material ------------------------------------------------------------------------------

def moliere(mat):
    """(b_c [mm-1], chi_c^2 [MeV2 / mm], Z_eff) of a material: G4GoudsmitSaundersonTable::InitMoliereMSCParams with
    Z(Z+1) weights (xi = 1) and Z capped at 98; Z_eff the atom-weighted Z of G4IonisParamMat."""
    return _cached(("moliere", mat.name), lambda: _moliere(mat))


def _moliere(mat):
    z, n, a = elements(mat)
    zc = np.minimum(z, GS_MAX_Z)
    ipz = n / n.sum()
    dum = ipz * zc * (zc + 1.0)
    zs = dum.sum()
    ze = (dum * (-2.0 / 3.0) * np.log(zc)).sum()
    zx = (dum * np.log(1.0 + 3.34 * FINE2 * zc * zc)).sum()
    sa = (ipz * a).sum()
    bc = 7821.6 * mat.rho * zs / sa * np.exp(ze / zs) / np.exp(zx / zs) / 10.0
    xc2 = 0.1569 * mat.rho * zs / sa / 10.0
    return float(bc), float(xc2), float((ipz * z).sum())


def gs_material(mat, positron=False):
    """Material Mott-correction data of G4GSMottCorrection::InitMCDataMaterial on its 31 energies: (kappa (31,) the
    screening factor relative to Moliere's, rej (31, 32) the delta = 0 rejection function with maximum 1, spline
    (31, 4) its last-bin cubic, both scaled by that maximum)."""
    return _cached(("gsmat", mat.name, bool(positron)), lambda: _gs_material(mat, bool(positron)))


def _gs_material(mat, positron):
    fac, rej, spl = gs_mott_data()
    p = int(positron)
    z, n, _ = elements(mat)
    zc = np.minimum(z, GS_MAX_Z)
    iz = np.rint(zc).astype(int)
    w = n / n.sum() * zc * (zc + 1.0)                        # n_i Z_i (Z_i + 1) / n
    zs = w.sum()
    bc, xc2, _ = moliere(mat)
    const = (ME * ALPHA / 0.88534) ** 2
    lnscr = (w[:, None] * np.log(zc[:, None] ** (2.0 / 3.0) * fac[p, iz, :, 0])).sum(axis=0)
    kappa = const * np.exp(lnscr / zs) * bc / xc2
    r = (w[:, None, None] * rej[p, iz]).sum(axis=0)
    s = (w[:, None, None] * spl[p, iz]).sum(axis=0)
    mx = r.max(axis=1, keepdims=True)
    return kappa, r / mx, s / mx


def gs_node_energies():
    """Kinetic energies [MeV] of G4GSMottCorrection's 31 nodes (InitMCDataMaterial): ln-spaced from 1 keV to 100
    keV, then beta^2-spaced to 0.9999."""
    iek = np.arange(GS_NUM_EKIN)
    ek = np.exp(_GS_LOG_MIN + iek / _GS_INV_LOG_DEL)
    b2 = _GS_MIN_BETA2 + (iek - (GS_NUM_EKIN - GS_NUM_BETA2)) / _GS_INV_DEL_BETA2
    hi = ek > GS_MID_EKIN
    return np.where(hi, ME * (1.0 / np.sqrt(1.0 - np.where(hi, b2, 0.0)) - 1.0), ek)


def gs_mott_factors(mat, positron=False):
    """The material's three Mott-correction factors of G4GSMottCorrection::InitMCDataMaterial on its 31 energies,
    (31,) each: the screening factor (gs_material's kappa), the first-moment factor mcToQ1 and the second-moment
    factor mcToG2PerG1 (elements weighted by n Z(Z+1), each divided by its screened-Rutherford value at the
    corrected screening)."""
    return _cached(("gsfac", mat.name, bool(positron)), lambda: _gs_mott_factors(mat, bool(positron)))


def _gs_mott_factors(mat, positron):
    fac, _, _ = gs_mott_data()
    p = int(positron)
    z, n, _ = elements(mat)
    zc = np.minimum(z, GS_MAX_Z)
    iz = np.rint(zc).astype(int)
    w = (n / n.sum() * zc * (zc + 1.0))[:, None]
    zs = w.sum()
    const = (ME * ALPHA / 0.88534) ** 2
    ek = gs_node_energies()
    pt2 = ek * (ek + 2 * ME)
    z23 = (zc ** (2.0 / 3.0))[:, None]
    f = fac[p, iz]                                            # (nel, 31, 3)
    scr_i = const * z23 * f[:, :, 0] / (4.0 * pt2)
    q1 = (w * (np.log1p(1.0 / scr_i) - 1.0 / (1.0 + scr_i)) * f[:, :, 1]).sum(axis=0)
    g2 = (w * f[:, :, 2]).sum(axis=0)
    dum = np.exp((w * np.log(z23 * f[:, :, 0])).sum(axis=0) / zs)
    bc, xc2, _ = moliere(mat)
    s = const * dum / (4.0 * pt2)
    d0 = np.log1p(1.0 / s)
    q1 = q1 / (zs * (d0 - 1.0 / (1.0 + s)))
    g2 = g2 / (zs * 3.0 * (1.0 + s) * ((1.0 + 2.0 * s) * d0 - 2.0) / ((1.0 + s) * d0 - 1.0))
    return const * dum * bc / xc2, q1, g2


def gs_node(T):
    """(index, weight) of kinetic energies T on the 31 energies of G4GSMottCorrection: linear in beta^2 above
    100 keV, in ln T below, the last node at beta^2 >= 0.9999, the first below 1 keV (GetMottCorrectionFactors)."""
    T = np.asarray(T, float)
    pt2 = T * (T + 2 * ME)
    b2 = pt2 / (pt2 + ME * ME)
    lt = np.log(np.maximum(T, 1e-300))
    rb = np.clip((b2 - _GS_MIN_BETA2) * _GS_INV_DEL_BETA2, 0.0, None)
    rl = np.clip((lt - _GS_LOG_MIN) * _GS_INV_LOG_DEL, 0.0, None)
    hi = b2 >= GS_MAX_BETA2
    mid = ~hi & (b2 >= _GS_MIN_BETA2)
    r = np.where(mid, rb, rl)
    i = np.floor(r).astype(int)
    w = r - i
    i = np.where(mid, i + (GS_NUM_EKIN - GS_NUM_BETA2), i)
    i = np.where(hi, GS_NUM_EKIN - 1, np.minimum(i, GS_NUM_EKIN - 2))
    w = np.where(hi, 0.0, np.where(i == GS_NUM_EKIN - 2, np.minimum(w, 1.0), w))
    return i, w


def scp_table(mat, ecut, positron=False):
    """Scattering-power correction table of G4GoudsmitSaundersonTable::InitSCPCorrection: (use, prcut, ln Tmin,
    1 / d ln T, values) for the production threshold ecut [MeV] of the particle (e-: 2 ecut, e+: ecut, upward)."""
    return _cached(("scp", mat.name, float(ecut), bool(positron)), lambda: _scp_table(mat, float(ecut), bool(positron)))


def _scp_table(mat, ecut, positron):
    bc, xc2, z0 = moliere(mat)
    limit = ecut if positron else 2.0 * ecut
    lo, hi = max(limit, GS_LOW_LIMIT), MSC_ENERGY_LIMIT
    if lo >= hi:
        return False, lo, 0.0, 0.0, np.ones(1)
    nb = max(3 * int(np.rint(np.log10(hi / lo))), 3)
    lmin, ldel = np.log(lo), np.log(hi / lo) / (nb - 1.0)
    T = np.exp(lmin + np.arange(nb) * ldel)
    tau, tauc = T / ME, ecut / ME
    a = xc2 / (4.0 * tau * (tau + 2.0) * bc)          # as written in Geant4 (MeV^2 units: A times m_e^2)
    gr = (1.0 + 2.0 * a) * np.log(1.0 + 1.0 / a) - 2.0
    d0 = (tau + 2.0) / (tau + 1.0)
    d1 = tau + 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        gm = (np.log(0.5 * tau / tauc) + (1.0 + d0 * d0) * np.log(2.0 * (tau - tauc + 2.0) / (tau + 4.0))
              - 0.25 * (tau + 2.0) * (tau + 2.0 + 2.0 * (2.0 * tau + 1.0) / (d1 * d1))
              * np.log((tau + 4.0) * (tau - tauc) / tau / (tau - tauc + 2.0))
              + 0.5 * (tau - 2 * tauc) * (tau + 2.0) * (1.0 / (tau - tauc) - 1.0 / (d1 * d1)))
    gm = np.where(gm < gr, gm / gr, 1.0)
    vals = 1.0 - gm * z0 / (z0 * (z0 + 1.0))
    vals[0] = 1.0
    return True, lo, lmin, 1.0 / ldel, vals


def scp_correction(mat, T, ecut, positron=False):
    """Scattering-power correction factor xi at T (ComputeScatteringPowerCorrection: linear in ln T, 1 at and below
    the table start, the last value above its end)."""
    use, prcut, lmin, ildel, vals = scp_table(mat, ecut, positron)
    T = np.asarray(T, float)
    if not use:
        return np.ones_like(T)
    r = (np.log(np.maximum(T, 1e-300)) - lmin) * ildel
    imax = vals.size - 1
    i = np.clip(np.floor(r).astype(int), 0, imax)
    f = r - i
    v = np.where(i >= imax, vals[imax], vals[np.minimum(i, imax - 1)]
                 + f * (vals[np.minimum(i + 1, imax)] - vals[np.minimum(i, imax - 1)]))
    return np.where(T <= prcut, 1.0, v)


def _ecut(tcut, pcut, positron):
    return float(pcut) if (positron and pcut is not None) else float(tcut)


def gs_params(mat, T, tcut, positron=False, pcut=None):
    """(A, Sigma_0 [mm-1], i, w) at T: GS screening parameter A (in (1 - cos) / 2), the elastic rate 1 / lambda_0 and the
    Mott-correction energy node (index, weight)."""
    T = np.asarray(T, float)
    bc, xc2, _ = moliere(mat)
    kappa, _, _ = gs_material(mat, positron)
    te = np.maximum(T, 1e-5)                            # efEnergy floor of 10 eV
    pt2 = te * (te + 2 * ME)
    b2 = pt2 / (pt2 + ME * ME)
    i, w = gs_node(T)
    k = kappa[i] + w * (kappa[np.minimum(i + 1, GS_NUM_EKIN - 1)] - kappa[i])
    A = xc2 / (4.0 * pt2 * bc) * k
    lam0 = b2 * (1.0 + A) * k / bc / scp_correction(mat, te, _ecut(tcut, pcut, positron), positron)
    return A, 1.0 / lam0, i, w


def _rej_coeffs(mat, positron, i, w):
    """Blended rejection nodes (n, 32) and last-bin cubic (n, 4) at energy nodes (i, w)."""
    _, rej, spl = gs_material(mat, positron)
    j = np.minimum(i + 1, GS_NUM_EKIN - 1)
    w = np.asarray(w, float)[..., None]
    return rej[i] + w * (rej[j] - rej[i]), spl[i] + w * (spl[j] - spl[i])


def _rej_eval(r, s, a):
    """Rejection function at sin(theta/2) = a from nodes r (n, 32) and cubic s (n, 4) (GetMottRejectionValue)."""
    a = np.clip(np.asarray(a, float), 0.0, 1.0)
    x = a * (GS_NUM_ANGLE - 1)
    k = np.minimum(np.floor(x).astype(int), GS_NUM_ANGLE - 1)
    rows = np.arange(r.shape[0])
    kk = np.minimum(k, GS_NUM_ANGLE - 2)
    lin = r[rows, kk] + (x - kk) * (r[rows, kk + 1] - r[rows, kk])
    d = a - 1.0 + 1.0 / (GS_NUM_ANGLE - 1)
    last = s[:, 0] + d * (s[:, 1] + d * (s[:, 2] + d * s[:, 3]))
    return np.where(k < GS_NUM_ANGLE - 2, lin, last)


def gs_rejection(mat, T, u, positron=False):
    """Mott rejection function R(T, u) of the material (maximum 1)."""
    T = np.atleast_1d(np.asarray(T, float))
    i, w = gs_node(T)
    r, s = _rej_coeffs(mat, positron, i, w)
    return _rej_eval(r, s, np.sqrt(0.5 * np.broadcast_to(np.asarray(u, float), T.shape)))


def _atan_diff(x2, x1):
    """atan(x2) - atan(x1) for x2 >= x1 >= 0 without cancellation."""
    return np.arctan((x2 - x1) / (1.0 + x1 * x2))


_SERIES_X = 0.1          # below x = a / sqrt(A) the moments come from their power series (closed forms cancel)
_SERIES_N = 9


def _moments_series(x1, x2, m):
    """int_x1^x2 t^m / (1 + t^2)^2 dt for 0 <= x1 <= x2 <= _SERIES_X: sum_n (n+1) (-1)^n t^(m+2n+1) / (m+2n+1)
    (truncation x^(2 _SERIES_N) relative, < 1e-18)."""
    out = np.zeros(np.broadcast(x1, x2).shape)
    for n in range(_SERIES_N):
        e = m + 2 * n + 1
        out += (n + 1) * (-1) ** n * (x2 ** e - x1 ** e) / e
    return out


def _moments_lin(a1, a2, A):
    """int_a1^a2 a^m / (a^2 + A)^2 da for m = 1, 2, 3, 4: closed forms, and the power series in a / sqrt(A) where
    a2 << sqrt(A), where the closed forms of m = 2, 3, 4 lose everything to cancellation (m3 there is a difference
    of two terms ~ a^2 / 2A whose sum is ~ a^4 / 4A^2)."""
    sa = np.sqrt(A)
    q1, q2 = a1 * a1 + A, a2 * a2 + A
    at = _atan_diff(a2 / sa, a1 / sa)
    m1 = 0.5 * (a2 * a2 - a1 * a1) / (q1 * q2)
    m2 = 0.5 * at / sa - 0.5 * (a2 / q2 - a1 / q1)
    m3 = 0.5 * np.log(q2 / q1) + 0.5 * A * (1.0 / q2 - 1.0 / q1)
    m4 = (a2 - a1) - 1.5 * sa * at + 0.5 * A * (a2 / q2 - a1 / q1)
    x1, x2 = a1 / sa, a2 / sa
    small = x2 < _SERIES_X
    if np.any(small):
        xs1, xs2 = np.where(small, x1, 0.0), np.where(small, x2, 0.0)
        m2 = np.where(small, _moments_series(xs1, xs2, 2) / sa, m2)
        m3 = np.where(small, _moments_series(xs1, xs2, 3), m3)
        m4 = np.where(small, _moments_series(xs1, xs2, 4) * sa, m4)
    return m1, m2, m3, m4


def _bin_integrals(r, s, A, alo, ahi):
    """(int p R du, int u p R du) over sin(theta/2) in [alo, ahi] per bin and row: r (n, 32), s (n, 4), A (n,),
    alo/ahi (n, 31) inside each bin (alo = ahi for an empty bin)."""
    nb = GS_NUM_ANGLE - 1
    k = np.arange(nb)
    A2 = A[:, None]
    c1 = (r[:, 1:] - r[:, :-1]) * nb                        # slope in a
    c0 = r[:, :-1] - c1 * k / nb
    m1, m2, m3, m4 = _moments_lin(alo, ahi, A2)
    f0 = c0 * m1 + c1 * m2
    f1 = c0 * m3 + c1 * m4
    # last bin (k = nb - 1): the cubic in d = a - 1 + 1 / nb, by 8-point Gauss-Legendre (a >= 30/31: smooth)
    lo, hi = alo[:, -1], ahi[:, -1]
    half, mid = 0.5 * (hi - lo), 0.5 * (hi + lo)
    a = mid[:, None] + half[:, None] * _GL_X[None, :]
    d = a - 1.0 + 1.0 / nb
    rv = s[:, :1] + d * (s[:, 1:2] + d * (s[:, 2:3] + d * s[:, 3:4]))
    wv = a / (a * a + A2) ** 2
    f0[:, -1] = half * (_GL_W * rv * wv).sum(axis=1)
    f1[:, -1] = half * (_GL_W * rv * wv * a * a).sum(axis=1)
    fac = 2.0 * A * (1.0 + A)
    return fac[:, None] * f0, 2.0 * fac[:, None] * f1


def _gs_integrals(mat, T, uc, positron):
    """(A, i, w, int_0^uc p R, int_0^uc u p R, int_uc^2 p R, N = int_0^2 p R, int_0^2 u p R) per T."""
    T = np.atleast_1d(np.asarray(T, float))
    uc = np.minimum(np.broadcast_to(np.asarray(uc, float), T.shape), U_MAX)
    bc, xc2, _ = moliere(mat)
    kappa, _, _ = gs_material(mat, positron)
    te = np.maximum(T, 1e-5)
    pt2 = te * (te + 2 * ME)
    i, w = gs_node(T)
    k = kappa[i] + w * (kappa[np.minimum(i + 1, GS_NUM_EKIN - 1)] - kappa[i])
    A = xc2 / (4.0 * pt2 * bc) * k
    r, s = _rej_coeffs(mat, positron, i, w)
    ac = np.sqrt(0.5 * uc)[:, None]
    lo, hi = _A_NODES[None, :-1], _A_NODES[None, 1:]
    b0, b1 = _bin_integrals(r, s, A, np.broadcast_to(lo, (T.size, lo.size)), np.minimum(np.maximum(ac, lo), hi))
    a0, _ = _bin_integrals(r, s, A, np.minimum(np.maximum(ac, lo), hi), np.broadcast_to(hi, (T.size, hi.size)))
    f0, f1, above = b0.sum(axis=1), b1.sum(axis=1), a0.sum(axis=1)
    return A, i, w, f0, f1, above, f0 + above


def transport_xsec(mat, T, uc, tcut, positron=False, pcut=None):
    """Sigma_1 [mm-1] of the collisions with u < uc (uc >= 2: the first transport cross section), GS with the Mott
    correction."""
    T = np.atleast_1d(np.asarray(T, float))
    A, s0, _, _ = gs_params(mat, T, tcut, positron, pcut)
    _, _, _, f0, f1, above, norm = _gs_integrals(mat, T, uc, positron)
    return s0 * f1 / norm


soft_transport_xsec = transport_xsec


def hard_rate(mat, T, uc, tcut, positron=False, pcut=None):
    """Rate [mm-1] of (accepted) collisions with u > uc."""
    T = np.atleast_1d(np.asarray(T, float))
    _, s0, _, _ = gs_params(mat, T, tcut, positron, pcut)
    _, _, _, _, _, above, norm = _gs_integrals(mat, T, uc, positron)
    return s0 * above / norm


def hard_xsec(mat, T, uc, tcut, positron=False, pcut=None):
    """Trial rate [mm-1] of hard collisions above uc: screened Rutherford above uc over N; sample_hard accepts a trial
    with R(u), so accepted collisions occur at hard_rate."""
    T = np.atleast_1d(np.asarray(T, float))
    A, s0, _, _ = gs_params(mat, T, tcut, positron, pcut)
    uc = np.minimum(np.broadcast_to(np.asarray(uc, float), T.shape), U_MAX)
    *_, norm = _gs_integrals(mat, T, uc, positron)
    return s0 * A * (U_MAX - uc) / (uc + 2.0 * A) / norm


def _uc_table(mat, ecut, positron):
    return _cached(("uc", mat.name, ecut, positron), lambda: _build_uc_table(mat, ecut, positron))


def _build_uc_table(mat, ecut, positron):
    """ln(u_c) on (_LNRATE, _TGRID): the u_c at which the accepted rate of collisions above it is exp(lnrate) per mm
    (bounded by the _LNU grid), and ln Sigma_1 on _TGRID. The rate is evaluated on the _LNU grid per T and inverted
    by linear interpolation in (ln u, ln rate)."""
    T = _TGRID
    lnr = np.empty((T.size, _LNU.size))
    for j, t in enumerate(T):
        tt = np.full(_LNU.size, t)
        h = hard_rate(mat, tt, np.exp(_LNU), ecut, positron)
        lnr[j] = np.log(np.maximum(h, 1e-300))
    out = np.empty((_LNRATE.size, T.size))
    for j in range(T.size):
        y = lnr[j][::-1]                                  # increasing in rate as u decreases
        x = _LNU[::-1]
        y = np.maximum.accumulate(y)
        out[:, j] = np.interp(_LNRATE, y, x, left=_LNU[-1], right=_LNU[0])
    lsig1 = np.log(transport_xsec(mat, T, U_MAX, ecut, positron))
    return out, lsig1


def u_cut(mat, T, tcut, positron=False, max_hard_path=np.inf, pcut=None):
    """Soft/hard boundary u_c at kinetic energy T: hard collisions every C1 lambda_1, or every max_hard_path [mm]
    if that is shorter (bilinear in ln T and ln rate)."""
    tab, lsig1 = _uc_table(mat, _ecut(tcut, pcut, positron), bool(positron))
    lt = np.log(np.clip(np.atleast_1d(np.asarray(T, float)), _TGRID[0], _TGRID[-1]))
    lgrid = np.log(_TGRID)
    lr = np.maximum(np.interp(lt, lgrid, lsig1) - np.log(C1), -np.log(max_hard_path))
    lr = np.clip(lr, _LNRATE[0], _LNRATE[-1])
    fi = (lt - lgrid[0]) / (lgrid[1] - lgrid[0])
    fj = (lr - _LNRATE[0]) / (_LNRATE[1] - _LNRATE[0])
    i = np.clip(fi.astype(int), 0, lgrid.size - 2)
    j = np.clip(fj.astype(int), 0, _LNRATE.size - 2)
    x, y = fi - i, fj - j
    v = ((1 - y) * ((1 - x) * tab[j, i] + x * tab[j, i + 1]) + y * ((1 - x) * tab[j + 1, i] + x * tab[j + 1, i + 1]))
    return np.exp(v)


def lambda1(mat, T, tcut, positron=False, pcut=None):
    """First transport mean free path [mm] (GS with the Mott correction)."""
    return 1.0 / transport_xsec(mat, T, U_MAX, tcut, positron, pcut)


def sample_soft(rng, mat, T, length, uc, tcut, positron=False, pcut=None):
    """u = 1 - cos(theta) of the summed soft collisions over `length` (exponential with mean 1 - exp(-L Sigma_1s))."""
    T = np.atleast_1d(np.asarray(T, float))
    m1 = -np.expm1(-np.asarray(length, float) * soft_transport_xsec(mat, T, uc, tcut, positron, pcut))
    return np.minimum(rng.exponential(1.0, T.size) * m1, U_MAX)


def sample_hard(rng, mat, T, uc, tcut, positron=False, pcut=None):
    """One hard-collision trial per track at energy T with boundary uc: (u, accepted). u from the screened Rutherford
    density above uc, accepted with the Mott rejection function R(T, u)."""
    T = np.atleast_1d(np.asarray(T, float))
    uc = np.minimum(np.broadcast_to(np.asarray(uc, float), T.shape), U_MAX)
    A, _, i, w = gs_params(mat, T, tcut, positron, pcut)
    s = 2.0 * A
    w1, w2 = 1 / (uc + s), 1 / (U_MAX + s)
    u = np.clip(1 / (w1 - rng.random(T.size) * (w1 - w2)) - s, uc, U_MAX)
    r, sp = _rej_coeffs(mat, positron, i, w)
    acc = rng.random(T.size) <= _rej_eval(r, sp, np.sqrt(0.5 * u))
    return u, acc


def deflect(rng, d, u):
    """New unit directions after polar deflection u = 1 - cos(theta) with a uniform azimuth."""
    u = np.asarray(u, float)
    sint = np.sqrt(np.clip(u * (2.0 - u), 0.0, None))
    phi = 2 * np.pi * rng.random(np.shape(u)[0])
    out = ebrem.rotate_uz(d, np.stack([sint * np.cos(phi), sint * np.sin(phi), 1.0 - u], axis=1))
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def _main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m hepsimkernels.emsc")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert-mott", help="rebuild the bundled Mott npz from a Geant4 G4MottData.hh")
    c.add_argument("header")
    c.add_argument("out")
    g = sub.add_parser("convert-gs-mott", help="rebuild the bundled GS Mott-correction npz from G4EMLOW msc_GS/MottCor")
    g.add_argument("directory")
    g.add_argument("out")
    a = ap.parse_args(argv)
    if a.cmd == "convert-mott":
        convert_mott(a.header, a.out)
    elif a.cmd == "convert-gs-mott":
        convert_gs_mott(a.directory, a.out)


if __name__ == "__main__":
    _main()
