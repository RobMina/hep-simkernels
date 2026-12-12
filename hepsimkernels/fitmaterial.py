"""Deterministic material effects for track fits: the BTrk MatEnv / DetMaterial model (as used by KinKal fits).

A track fit needs, for a path length through a material, the expected momentum loss, its variance, the variance of
the projected scattering angle and the radiation fraction; not a random draw. This module reproduces the MatEnv
material database (ElmPropObj, MtrPropObj, MatDBInfo / RecoMatFactory) and DetMaterial:

- ionization loss: most probable value (Landau MPV with density and shell corrections) or the Moyal mean
  (`elossmode` 0 or 1; KinKal's Bethe mean, `bethemean` / mode 2, is not implemented: det_material raises on it),
  plus the electron's radiative loss for a bremsstrahlung fraction cut `ebrems` (an electron is any mass within
  1 keV of ME), in KinKal v3.10.0's form or the earlier one (`erad_model`);
- loss variance: the Moyal RMS squared (pi / sqrt 2 xi) plus the radiative variance for electrons;
- scattering angle variance: Lynch-Dahl / Highland-type Gaussian width with the core fraction `scatterfrac`
  (`solid`, or `gas` for a gas below 0.01 g/cm3);
- radiation fraction: path / X0.

Units: MeV, MeV/c, mm; densities in g/mm^3 inside a DetMaterial (as DetMaterial keeps them).

Inputs: MatEnv-style text lists (`ElementsList.data`, `MaterialsList.data`) read by `MatEnv`; the experiment chooses
the files and the fit parameters (elossmode, scatter fractions, ebrems), nothing is bundled. Host code (database and
derived constants) is plain Python `math`, so its constants equal the C++ doubles. The NumPy functions below are the
reference of the JAX twin `fitmaterial_jax`; they convert their inputs to float64 and compute in float64 (the JAX
twin computes in the dtype of its inputs).
"""
import math
import os

import numpy as np

DBL_MAX = float(np.finfo(np.float64).max)
ME = 5.10998910E-01                      # DetMaterial::e_mass_ (MeV)
DGEV = 0.153536e2                        # DetMaterial: 2 pi N_A r_e^2 m_e c^2 in its units
TWOLN10 = 2.0 * math.log(10.)
MOYAL_MEAN = 0.57721566490153286 + math.log(2)   # Euler's constant + ln 2
ELOSS_MODES = {"mpv": 0, "moyalmean": 1, "bethemean": 2}
# Electron radiative loss fraction per radiation length up to the brems fraction cut y (DetMaterial::_erad); the
# variance eradvar = 2y^2/3 - 4y^3/9 + y^4/4 is the same in both. Both follow from the approximate spectrum
# k dsigma/dk ~ 4/3 - 4/3 y + y^2: "kinkal_v3_10" integrates y times it (KinKal v3.10.0 and later,
# DetMaterial.cc, 2026-11-17); "legacy" is the earlier 4y - 2y^2 + y^3, 3x larger (KinKal before v3.10.0, e.g.
# v03_09_00).
ERAD_MODELS = {"kinkal_v3_10": lambda y: 4.0 * y / 3.0 - 2.0 * _sq(y) / 3.0 + math.pow(y, 3) / 3.0,
               "legacy": lambda y: 4.0 * y - 2.0 * _sq(y) + math.pow(y, 3)}


class Units:
    """CLHEP units and constants (the values MatEnv was built with)."""
    pi = 3.14159265358979323846
    twopi = 2 * pi
    millimeter = 1.
    centimeter = 10. * millimeter
    cm3 = centimeter * centimeter * centimeter
    meter = 1000. * millimeter
    m = meter
    m2 = meter * meter
    nanosecond = 1.
    second = 1.e+9 * nanosecond
    s = second
    eplus = 1.
    e_SI = 1.602176487e-19
    coulomb = eplus / e_SI
    megaelectronvolt = 1.
    electronvolt = 1.e-6 * megaelectronvolt
    kiloelectronvolt = 1.e-3 * megaelectronvolt
    joule = electronvolt / e_SI
    MeV, eV, keV = megaelectronvolt, electronvolt, kiloelectronvolt
    kilogram = joule * second * second / (meter * meter)
    gram = 1.e-3 * kilogram
    g = gram
    ampere = coulomb / second
    megavolt = megaelectronvolt / eplus
    volt = 1.e-6 * megavolt
    weber = volt * second
    henry = weber / ampere
    newton = joule / meter
    hep_pascal = newton / m2
    atmosphere = 101325 * hep_pascal
    kelvin = 1.
    mole = 1.
    Avogadro = 6.02214179e+23 / mole
    c_light = 2.99792458e+8 * m / s
    c_squared = c_light * c_light
    h_Planck = 6.62606896e-34 * joule * s
    hbar_Planck = h_Planck / twopi
    hbarc = hbar_Planck * c_light
    hbarc_squared = hbarc * hbarc
    e_squared = eplus * eplus
    electron_mass_c2 = 0.510998910 * MeV
    proton_mass_c2 = 938.272013 * MeV
    mu0 = 4 * pi * 1.e-7 * henry / m
    epsilon0 = 1. / (c_squared * mu0)
    elm_coupling = e_squared / (4 * pi * epsilon0)
    fine_structure_const = elm_coupling / hbarc
    classic_electr_radius = elm_coupling / electron_mass_c2
    alpha_rcl2 = fine_structure_const * classic_electr_radius * classic_electr_radius
    twopi_mc2_rcl2 = twopi * electron_mass_c2 * classic_electr_radius * classic_electr_radius
    STP_Temperature = 273.15 * kelvin
    STP_Pressure = 1. * atmosphere
    universe_mean_density = 1.e-25 * g / cm3


def _hround(x):
    """C++ round(): half away from zero."""
    a = abs(x)
    r = math.floor(a)
    if a - r >= 0.5:
        r += 1.0
    return math.copysign(r, x)


def _sq(x):
    return x * x


class Element:
    """MatEnv ElmPropObj: Tsai radiation constant, mean excitation energy 16 Z^0.9 eV, shell-correction terms."""

    def __init__(self, z, a):
        U = Units
        self.Z, self.A = float(z), float(a)
        k1, k2, k3, k4 = 0.0083, 0.20206, 0.0020, 0.0369
        az2 = (U.fine_structure_const * self.Z) * (U.fine_structure_const * self.Z)
        az4 = az2 * az2
        coulomb = (k1 * az4 + k2 + 1. / (1. + az2)) * az2 - (k3 * az4 + k4) * az4
        logZ3 = math.log(self.Z) / 3.
        iz = int(_hround(self.Z)) - 1
        if iz <= 3:
            Lrad, Lprad = [5.31, 4.79, 4.74, 4.71][iz], [6.144, 5.621, 5.805, 5.924][iz]
        else:
            Lrad, Lprad = math.log(184.15) - logZ3, math.log(1194.) - 2 * logZ3
        self.radTsai = 4 * U.alpha_rcl2 * self.Z * (self.Z * (Lrad - coulomb) + Lprad)
        self.meanExciEnergy = 16. * math.pow(self.Z, 0.9) * U.eV
        self.taul = 2. * U.MeV / U.proton_mass_c2
        rate = self.meanExciEnergy / U.electron_mass_c2
        rate2 = rate * rate
        self.shell = [(1.10289e5 + 5.14781e8 * rate) * rate2, (7.93805e3 - 2.22565e7 * rate) * rate2,
                      (-9.92256e1 + 2.10823e5 * rate) * rate2]


def _read_tagged(path, tag):
    """The lines after the first line containing tag."""
    with open(path) as fh:
        lines = fh.read().split("\n")
    for i, line in enumerate(lines):
        if tag in line:
            return lines[i + 1:]
    raise ValueError(f"{tag} not found in {path}")


class MatEnv:
    """MatEnv MatDBInfo / RecoMatFactory over an element list and a material list (MatEnv text formats).

    Element list, after the line holding `Elements_list`: per element `name symbol Z A niso [iso fraction]*niso`.
    Material list, after the line holding `Materials_list`, one material per line (a line whose first token holds
    '#' is a comment): `name density zeff aeff ncomp [weight component flag]*|ncomp| radlen intlen refindex
    temperature pressure state [tcut] [elossmode]`. ncomp > 0: weights are mass fractions; ncomp < 0: atom counts;
    flag 0 for an element component, else a material component (its elements at its fractions). radlen < 0: from
    the Tsai constants. temperature in C (relative to STP), pressure in atm, state solid / liquid / gas.
    """

    def __init__(self, elements_path, materials_path):
        self.elements = {}
        toks = " ".join(_read_tagged(elements_path, "Elements_list")).split()
        i = 0
        while i < len(toks):
            name, z, a, niso = toks[i], int(toks[i + 2]), float(toks[i + 3]), int(toks[i + 4])
            i += 5 + 2 * niso
            self.elements[name] = (z, a)
        self.materials = {}
        for line in _read_tagged(materials_path, "Materials_list"):
            parts = line.split()
            if not parts or "#" in parts[0]:
                continue
            name, dens, nc = parts[0], float(parts[1]), int(parts[4])
            k = 5
            comps = []
            for _ in range(abs(nc)):
                comps.append((float(parts[k]), parts[k + 1], int(parts[k + 2])))
                k += 3
            radlen, temp, press, state = float(parts[k]), float(parts[k + 3]), float(parts[k + 4]), parts[k + 5]
            emode = -1
            for t in parts[k + 6:]:
                try:
                    float(t)
                except ValueError:
                    if t.lower() not in ELOSS_MODES:
                        raise ValueError(f"{materials_path}: material {name}: unknown token {t!r} (energy loss "
                                         f"mode {sorted(ELOSS_MODES)} expected)") from None
                    emode = ELOSS_MODES[t.lower()]
            self.materials[name] = dict(density=dens, ncomp=nc, comps=comps, radlen=radlen, temp=temp, press=press,
                                        state=state, elossmode=emode)
        self._elm, self._mtr = {}, {}

    @classmethod
    def from_dir(cls, data_dir, elements="ElementsList.data", materials="MaterialsList.data"):
        """The two lists by their MatEnv file names in one directory."""
        return cls(os.path.join(data_dir, elements), os.path.join(data_dir, materials))

    def element(self, name):
        if name not in self._elm:
            self._elm[name] = Element(*self.elements[name])
        return self._elm[name]

    def material(self, name):
        if name not in self._mtr:
            self._mtr[name] = MaterialProps(self, name)
        return self._mtr[name]


class MaterialProps:
    """MatEnv MtrPropObj (ComputeDerivedQuantities): composition, electron density, X0, mean excitation energy,
    shell terms and the Sternheimer density-effect parameters."""

    def __init__(self, db, name):
        U = Units
        m = db.materials[name]
        self.name = name
        self.density = m["density"]
        self.radLength = m["radlen"]
        self.elossMode = m["elossmode"]
        self.temp = m["temp"] + U.STP_Temperature
        self.pressure = m["press"] * U.atmosphere
        self.state = m["state"]
        if self.density * U.g / U.cm3 < U.universe_mean_density:
            self.density = U.universe_mean_density / (U.g / U.cm3)
        nc = m["ncomp"]
        if nc == 0 or self.state == "undefined":
            raise ValueError(f"material {name}: no components or undefined state")
        self.maxn = abs(nc)
        self.elements, self.fractions, self.atoms = [], [], None
        self.ncomp = 0
        for (w, cname, iflg) in m["comps"]:
            if iflg == 0:
                if nc > 0:
                    self._add_element(db.element(cname), w)
                else:
                    self._add_atoms(db.element(cname), int(w))
            else:
                self._add_material(db.material(cname), w)

    def _add_element(self, e, frac):
        if e in self.elements:
            self.fractions[self.elements.index(e)] += frac
        else:
            self.elements.append(e)
            self.fractions.append(frac)
        self.ncomp += 1
        if self.ncomp == self.maxn:
            self._derive()

    def _add_material(self, mat, frac):
        for e, f2 in zip(mat.elements, mat.fractions):
            if e in self.elements:
                self.fractions[self.elements.index(e)] += frac * f2
            else:
                self.elements.append(e)
                self.fractions.append(frac * f2)
        self.ncomp += 1
        if self.ncomp == self.maxn:
            self._derive()

    def _add_atoms(self, e, n):
        if self.atoms is None:
            self.atoms = []
        self.elements.append(e)
        self.atoms.append(n)
        self.ncomp += 1
        if len(self.elements) == self.maxn:
            Amol = 0.
            for k, el in enumerate(self.elements):
                Amol += self.atoms[k] * el.A
            self.fractions = [self.atoms[k] * el.A / Amol for k, el in enumerate(self.elements)]
            self._derive()

    def _derive(self):
        U = Units
        density = self.density * U.g / U.cm3
        self.nAtoms = []
        self.totAtoms = self.totElect = 0.
        for k, el in enumerate(self.elements):
            n = U.Avogadro * density * self.fractions[k] / (el.A * (U.g / U.mole))
            self.nAtoms.append(n)
            self.totAtoms += n
            self.totElect += n * el.Z
        self.dEdxFactor = 10 * (U.twopi_mc2_rcl2 * self.totElect) / self.density
        if self.radLength < 0:
            radinv = 0.0
            for k, el in enumerate(self.elements):
                radinv += self.nAtoms[k] * el.radTsai
            self.radLength = (DBL_MAX if radinv <= 0.0 else 1. / radinv)
            self.radLength *= self.density / 10.
        self.taul = self.elements[0].taul
        lme = 0.
        for k, el in enumerate(self.elements):
            lme += self.nAtoms[k] * el.Z * math.log(el.meanExciEnergy)
        lme /= self.totElect
        self.meanExciEnergy = math.exp(lme)
        self.shell = []
        for j in range(3):
            v = 0.
            for k, el in enumerate(self.elements):
                v += self.nAtoms[k] * el.shell[j]
            self.shell.append(v / self.totElect)
        Cd2 = 4 * U.pi * U.hbarc_squared * U.classic_electr_radius
        self.cdensity = 1. + math.log(self.meanExciEnergy * self.meanExciEnergy / (Cd2 * self.totElect))
        if self.state in ("solid", "liquid"):
            icase = 0 if self.meanExciEnergy < 100. * U.keV else 1
            self.x0 = 0.2 if self.cdensity < [3.681, 5.215][icase] else 0.326 * self.cdensity - [1.0, 1.5][icase]
            self.x1 = [2.0, 3.0][icase]
            self.mdens = 3.0
            if len(self.elements) == 1 and self.getZ() == 1:
                self.x0, self.x1, self.mdens = 0.425, 2.0, 5.949
        if self.state == "gas":
            ClimiG = [10., 10.5, 11., 11.5, 12.25, 13.804]
            icase = 5
            self.x0, self.x1, self.mdens = 0.326 * self.cdensity - 2.5, 5.0, 3.
            while icase > 0 and self.cdensity < ClimiG[icase]:
                icase -= 1
            self.x0, self.x1 = [1.6, 1.7, 1.8, 1.9, 2.0, 2.0][icase], [4.0, 4.0, 4.0, 4.0, 4.0, 5.0][icase]
            if len(self.elements) == 1 and self.getZ() in (1., 2.):
                raise ValueError("H / He gas: the MatEnv special case is not provided")
            DensitySTP = self.density * U.STP_Pressure * self.temp / (self.pressure * U.STP_Temperature)
            ParCorr = math.log(self.density / DensitySTP)
            self.cdensity -= ParCorr
            self.x0 -= ParCorr / TWOLN10
            self.x1 -= ParCorr / TWOLN10
        Xa = self.cdensity / TWOLN10
        self.adens = TWOLN10 * (Xa - self.x0) / math.pow((self.x1 - self.x0), self.mdens)

    def getZ(self):
        if len(self.elements) > 1:
            z = 0.0
            for k, el in enumerate(self.elements):
                z += self.nAtoms[k] / self.totAtoms * el.Z
            return z
        return self.elements[0].Z

    def getA(self):
        if len(self.elements) > 1:
            a = 0.0
            for k, el in enumerate(self.elements):
                a += self.nAtoms[k] / self.totAtoms * el.A
            return a
        return self.elements[0].A


def det_material(mp, *, elossmode, solid, gas, ebrems, erad_model="kinkal_v3_10"):
    """DetMaterial's constants (host floats) for one material: the dict the loss and scattering functions read.

    elossmode: the fit's default ionization mode (0 MPV, 1 Moyal mean) where the material list gives none; solid /
    gas: core fractions of the scattering width (`gas` for a gas below 0.01 g/cm3); ebrems: the electron
    bremsstrahlung fraction cut ymax of the radiative loss and its variance; erad_model: the electron radiative
    loss of KinKal v3.10.0 and later ("kinkal_v3_10", the default) or of earlier KinKal ("legacy", 3x larger), see
    ERAD_MODELS. A fit emulating a stock release passes the model of that release's KinKal.
    """
    if elossmode not in (0, 1):
        raise ValueError(f"elossmode must be 0 (mpv) or 1 (moyalmean), not {elossmode!r}")
    if erad_model not in ERAD_MODELS:
        raise ValueError(f"erad_model must be one of {sorted(ERAD_MODELS)}, not {erad_model!r}")
    cm = 10.0
    d = {"elossmode": mp.elossMode if mp.elossMode >= 0 else elossmode, "za": mp.getZ() / mp.getA(),
         "zeff": mp.getZ(), "aeff": mp.getA(), "radthick": mp.radLength / cm / cm, "eexc": mp.meanExciEnergy,
         "x0": mp.x0, "x1": mp.x1, "delta0": mp.dEdxFactor, "afactor": mp.adens, "mpower": mp.mdens,
         "bigc": mp.cdensity, "density": mp.density / cm / cm / cm, "taul": mp.taul, "shell": list(mp.shell)}
    if d["elossmode"] not in (0, 1):
        raise ValueError(f"material {mp.name}: energy loss mode {d['elossmode']} (bethemean) is not implemented")
    alpha = 1.0 / 137.036
    d["chic2"] = 1.57e1 * d["zeff"] * (d["zeff"] + 1) / d["aeff"]
    d["chia2_1"] = 2.007e-5 * math.pow(d["zeff"], 2.0 / 3.0)
    d["chia2_2"] = 3.34 * _sq(d["zeff"] * alpha)
    d["scatterfrac"] = gas if (mp.state == "gas" and mp.density < 0.01) else solid
    ymax = ebrems
    d["erad"] = (d["density"] / d["radthick"]) * ERAD_MODELS[erad_model](ymax)
    d["eradvar"] = _sq(d["density"] / d["radthick"]) * (2.0 * _sq(ymax) / 3.0 - 4.0 * math.pow(ymax, 3) / 9.0 +
                                                        math.pow(ymax, 4) / 4.0)
    return d


# ---------------------------------------------------------------------------------- NumPy reference (vectorised)
def beta(mom, mass):
    mom = np.asarray(mom, np.float64)
    return mom / np.sqrt(mom * mom + mass * mass)


def gamma(mom, mass):
    mom = np.asarray(mom, np.float64)
    return np.sqrt(mom * mom + mass * mass) / mass


def xi(M, b, pathlen):
    """Landau width parameter xi of a path (MeV)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return DGEV * M["za"] * M["density"] * np.abs(pathlen) / (b * b)


def density_correction(M, bg2):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        x = np.log(bg2) / TWOLN10
        lowx = M["delta0"] * np.power(10.0, 2 * (x - M["x0"])) if M["delta0"] > 0 else np.zeros_like(x)
        delta = TWOLN10 * x - M["bigc"]
        delta = np.where(x < M["x1"], delta + M["afactor"] * np.power(M["x1"] - x, M["mpower"]), delta)
    return np.where(x < M["x0"], lowx, delta)


def shell_correction(M, bg2, tau):
    bg2lim, taulim = 0.0169, 8.4146e-3
    sh_hi = np.zeros_like(bg2)
    x = np.ones_like(bg2)
    with np.errstate(divide="ignore", invalid="ignore"):
        for k in range(3):
            x = x * bg2
            sh_hi = sh_hi + M["shell"][k] / x
    sh_lo = 0.0
    xl = 1.0
    for k in range(2):
        xl *= bg2lim
        sh_lo += M["shell"][k] / xl
    with np.errstate(invalid="ignore", divide="ignore"):
        sh_lo = sh_lo * (np.log(tau / M["taul"]) / math.log(taulim / M["taul"]))
    return np.where(bg2 > bg2lim, sh_hi, sh_lo)


def mpv(M, mom, pathlen, mass):
    """Most probable ionization momentum change (negative: a loss) over |pathlen|."""
    mom = np.asarray(mom, np.float64)
    pathlen = np.abs(pathlen)
    b = beta(mom, mass)
    gm = gamma(mom, mass)
    tau = gm - 1
    beta2 = b * b
    bg2 = beta2 * (gm * gm)
    x = xi(M, b, pathlen)
    with np.errstate(invalid="ignore", divide="ignore"):
        deltap = np.log(2. * ME * bg2 / M["eexc"]) + np.log(x / M["eexc"])
    deltap = deltap - beta2
    deltap = deltap + 0.200
    deltap = deltap - (density_correction(M, bg2) + shell_correction(M, bg2, tau))
    with np.errstate(invalid="ignore"):
        return deltap * -x


def _is_electron(mass):
    return np.abs(np.asarray(mass, np.float64) - ME) < 1e-3


def energy_loss(M, mom, pathlen, mass):
    """DetMaterial::energyLoss: ionization (MPV or Moyal mean, 0 for mom <= 0) plus, for electrons, the radiative
    loss -mom * pathlen * erad. Negative values are losses (MeV/c)."""
    mom = np.asarray(mom, np.float64)
    pathlen = np.asarray(pathlen, np.float64)
    b = beta(mom, mass)
    x = xi(M, b, pathlen)
    dp = mpv(M, mom, pathlen, mass)
    with np.errstate(invalid="ignore"):
        ion = -1.0 * (np.abs(dp) + x * MOYAL_MEAN) if M["elossmode"] == 1 else dp
    r = np.where(mom > 0.0, ion, 0.0)
    return np.where(_is_electron(mass), r + (-mom * pathlen) * M["erad"], r)


def energy_loss_var(M, mom, pathlen, mass):
    """DetMaterial::energyLossVar: (Moyal RMS)^2 = (pi / sqrt 2 xi)^2 (0 for mom <= 0) plus, for electrons, the
    radiative variance (mom * pathlen)^2 eradvar."""
    mom = np.asarray(mom, np.float64)
    pathlen = np.asarray(pathlen, np.float64)
    pisqrt2 = math.pi / math.sqrt(2.0)
    el = pisqrt2 * xi(M, beta(mom, mass), np.abs(pathlen))
    with np.errstate(over="ignore", invalid="ignore"):
        r = np.where(mom > 0.0, el * el, 0.0)
    mp = mom * pathlen
    return np.where(_is_electron(mass), r + (mp * mp) * M["eradvar"], r)


def scatter_angle_var(M, mom, pathlen, mass):
    """DetMaterial::scatterAngleVar: variance of the projected scattering angle (1 for mom <= 0)."""
    mom = np.asarray(mom, np.float64)
    b = beta(mom, mass)
    with np.errstate(invalid="ignore", divide="ignore"):
        invmom2 = 1.0 / (mom * mom)
        invb2 = 1.0 / (b * b)
        path = np.abs(pathlen) * M["density"]
        chic2 = M["chic2"] * path * invb2 * invmom2
        chia2 = M["chia2_1"] * (1.0 + M["chia2_2"] * invb2) * invmom2
        omega = chic2 / chia2
        v = (0.5 / (1 - M["scatterfrac"])) * omega
        sig2factor = 1.0 / (1 + M["scatterfrac"] * M["scatterfrac"])
        sig2 = sig2factor * chic2 * (((1 + v) * np.log(1 + v)) / v - 1)
    sig2 = np.where(0.0 < sig2, sig2, 0.0)           # std::max(0.0, sig2): NaN (pathlen 0: 0/0) gives 0
    return np.where(mom > 0.0, sig2, 1.0)


def radiation_fraction(M, pathlen):
    """Path length in radiation lengths."""
    return M["density"] * np.asarray(pathlen, np.float64) / M["radthick"]
