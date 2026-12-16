"""Ionisation constants of a material as Geant4 computes them (G4IonisParamMat, Geant4 11.4.0): the mean excitation
energy I and the Sternheimer density-effect parameters (C, X0, X1, a, m, delta0), for a material defined without an I
and for one given an I (a GDML MEE, G4IonisParamMat::SetMeanExcitationEnergy). `gdml.gdml_materials`, `csg` and
`materials.Material` (when no `sternheimer` is given) use them.

Mean excitation energy at construction: a material named like an entry of G4DensityEffectData (``NAME_DATA``,
g4ionis_names) starts from that entry's I; otherwise (no chemical formula that Geant4 recognises) ln I = sum_i n_i Z_i
ln I_i / sum_i n_i Z_i, with I_i the element's NIST value (G4NistManager::GetMeanIonisationEnergy) and n_i its atoms per
volume.

Density effect, in Geant4's order:

* a material named like an entry of G4DensityEffectData (``NAME_DATA``; the GDML reader strips a 0x... suffix first):
  the entry as it is, whatever the density (no correction) or composition;
* one element (or one with more than 90 % of the atoms) whose G4DensityEffectData entry exists and whose nominal
  density rho_0 is within a factor e of the material's (|ln(rho_0 / rho)| <= 1): the entry (Sternheimer, Berger &
  Seltzer 1984), shifted by corr = ln(rho_0 / rho): C + corr, X0 + corr / (2 ln 10), X1 + corr / (2 ln 10). Liquid
  hydrogen takes no entry;
* otherwise Sternheimer & Peierls 1971 from I and the plasma energy (C = 1 + 2 ln(I / E_p); solids and liquids: X0 =
  0.2 or 0.326 C - (1.0, 1.5) below/above C = (3.681, 5.215) for I below/above 100 eV, X1 = 2 or 3, m = 3; gases: X1 =
  4, m = 3, X0 from C in steps; hydrogen and helium have their own X0, X1, m);
* a gas at temperature T and pressure P: C - p, X0 - p / (2 ln 10), X1 - p / (2 ln 10) with p = ln((P / 1 atm)
  (293.15 K / T)) (Geant4's default T and P give p = 0), after either case above;
* then, when delta0 is 0 (non-conductors and every computed case), a = 2 ln 10 (C / (2 ln 10) - X0) / (X1 - X0)^m, so
  that the density correction joins its high-energy form at X1.

A given I (MEE) replaces the construction I_0 afterwards and shifts the parameters (SetMeanExcitationEnergy): C + d,
X0 + d / (2 ln 10), X1 + d / (2 ln 10) with d = 2 ln(I / I_0); a, m and delta0 are kept. So a material with an MEE takes
the element or name entries too, and a computed case keeps the X0, X1 branch of its I_0. Geant4 ignores an I <= 0.

A density below 1e-25 g/cm3 is raised to it, as G4Material does. Geant4's chemical-formula table of I values is not
needed: its GDML reader sets no formula. Not ported: the base-material case (G4Material built on another, not made by
the GDML reader).

ELEMENT_DATA: Z -> (I [eV], nominal density [g/cm3], G4DensityEffectData entry (C, X0, X1, a, m, delta0) or None),
printed by Geant4 11.4.0 (G4NistManager, G4DensityEffectData) for Z = 1..98. `tests/test_g4ionis.py` checks this module
against materials Geant4 11.4.0 built (off-nominal densities, dominant elements, gases, liquid hydrogen, compounds).
"""
import numpy as np

from .g4ionis_names import NAME_DATA

TWOLN10 = 2.0 * np.log(10.0)
CORR_MAX = 1.0           # largest |ln(rho_0 / rho)| for which an element entry is used
ATOM_FRAC_MAX = 0.9      # a compound takes the entry of an element with more than this fraction of the atoms
UNIVERSE_DENSITY = 1e-25     # g/cm3: G4Material's floor (universe_mean_density)
NTP_TEMPERATURE = 293.15     # K: G4Material's default temperature; the gas correction's reference
HBARC_MM = 197.3269804e-12   # MeV mm
RE_MM = 2.8179403262e-12     # mm
N_A = 6.02214076e23

ELEMENT_DATA = {
    1: (19.2, 8.3748e-05, (9.5835, 1.8639, 3.2718, 0.14092, 5.7273, 0.0)),
    2: (41.8, 0.000166322, (11.1393, 2.2017, 3.6122, 0.13443, 5.8347, 0.0)),
    3: (40.0, 0.534, (3.1221, 0.1304, 1.6397, 0.95136, 2.4993, 0.14)),
    4: (63.7, 1.848, (2.7847, 0.0392, 1.6922, 0.80392, 2.4339, 0.14)),
    5: (76.0, 2.37, (2.8477, 0.0305, 1.9688, 0.56224, 2.4512, 0.14)),
    6: (81.0, 2.0, (2.9925, -0.0351, 2.486, 0.2024, 3.0036, 0.1)),
    7: (82.0, 0.0011652, (10.54, 1.7378, 4.1323, 0.15349, 3.2125, 0.0)),
    8: (95.0, 0.00133151, (10.7004, 1.7541, 4.3213, 0.11778, 3.2913, 0.0)),
    9: (115.0, 0.00158029, (10.9653, 1.8433, 4.4096, 0.11083, 3.2962, 0.0)),
    10: (137.0, 0.000838505, (11.9041, 2.0735, 4.6421, 0.08064, 3.5771, 0.0)),
    11: (149.0, 0.971, (5.0526, 0.288, 3.1962, 0.07772, 3.6452, 0.08)),
    12: (156.0, 1.74, (4.5297, 0.1499, 3.0668, 0.08163, 3.6166, 0.08)),
    13: (166.0, 2.699, (4.2395, 0.1708, 3.0127, 0.08024, 3.6345, 0.12)),
    14: (173.0, 2.33, (4.4351, 0.2014, 2.8715, 0.14921, 3.2546, 0.14)),
    15: (173.0, 2.2, (4.5214, 0.1696, 2.7815, 0.2361, 2.9158, 0.14)),
    16: (180.0, 2.0, (4.6659, 0.158, 2.7159, 0.33992, 2.6456, 0.14)),
    17: (174.0, 0.00299473, (11.1421, 1.5555, 4.2994, 0.19849, 2.9702, 0.0)),
    18: (188.0, 0.00166201, (11.948, 1.7635, 4.4855, 0.19714, 2.9618, 0.0)),
    19: (190.0, 0.862, (5.6423, 0.3851, 3.1724, 0.19827, 2.9233, 0.1)),
    20: (191.0, 1.55, (5.0396, 0.3228, 3.1191, 0.15643, 3.0745, 0.14)),
    21: (216.0, 2.989, (4.6949, 0.164, 3.0593, 0.15754, 3.0517, 0.1)),
    22: (233.0, 4.54, (4.445, 0.0957, 3.0386, 0.15662, 3.0302, 0.12)),
    23: (245.0, 6.11, (4.2659, 0.0691, 3.0322, 0.15436, 3.0163, 0.14)),
    24: (257.0, 7.18, (4.1781, 0.034, 3.0451, 0.15419, 2.9896, 0.14)),
    25: (272.0, 7.44, (4.2702, 0.0447, 3.1074, 0.14973, 2.9796, 0.14)),
    26: (286.0, 7.874, (4.2911, -0.0012, 3.1531, 0.1468, 2.9632, 0.12)),
    27: (297.0, 8.9, (4.2601, -0.0187, 3.179, 0.14474, 2.9502, 0.12)),
    28: (311.0, 8.902, (4.3115, -0.0566, 3.1851, 0.16496, 2.843, 0.1)),
    29: (322.0, 8.96, (4.419, -0.0254, 3.2792, 0.14339, 2.9044, 0.08)),
    30: (330.0, 7.133, (4.6906, 0.0049, 3.3668, 0.14714, 2.8652, 0.08)),
    31: (334.0, 5.904, (4.9353, 0.2267, 3.5434, 0.0944, 3.1314, 0.14)),
    32: (350.0, 5.323, (5.1411, 0.3376, 3.6096, 0.07188, 3.3306, 0.14)),
    33: (347.0, 5.73, (5.051, 0.1767, 3.5702, 0.06633, 3.4176, 0.0)),
    34: (348.0, 4.5, (5.321, 0.2258, 3.6264, 0.06568, 3.4317, 0.1)),
    35: (343.0, 0.0070721, (11.7307, 1.5262, 4.9899, 0.06335, 3.467, 0.0)),
    36: (352.0, 0.00347832, (12.5115, 1.7158, 5.0748, 0.07446, 3.4051, 0.0)),
    37: (363.0, 1.532, (6.4776, 0.5737, 3.7995, 0.07261, 3.4177, 0.14)),
    38: (366.0, 2.54, (5.9867, 0.4585, 3.6778, 0.07165, 3.4435, 0.14)),
    39: (379.0, 4.469, (5.4801, 0.3608, 3.5542, 0.07138, 3.4585, 0.14)),
    40: (393.0, 6.506, (5.1774, 0.2957, 3.489, 0.07177, 3.4533, 0.14)),
    41: (417.0, 8.57, (5.0141, 0.1785, 3.2201, 0.13883, 3.093, 0.14)),
    42: (424.0, 10.22, (4.8793, 0.2267, 3.2784, 0.10525, 3.2549, 0.14)),
    43: (428.0, 11.5, (4.7769, 0.0949, 3.1253, 0.16572, 2.9738, 0.14)),
    44: (441.0, 12.41, (4.7694, 0.0599, 3.0834, 0.19342, 2.8707, 0.14)),
    45: (449.0, 12.41, (4.8008, 0.0576, 3.1069, 0.19205, 2.8633, 0.14)),
    46: (470.0, 12.02, (4.9358, 0.0563, 3.0555, 0.24178, 2.7239, 0.14)),
    47: (470.0, 10.5, (5.063, 0.0657, 3.1074, 0.24585, 2.6899, 0.14)),
    48: (469.0, 8.65, (5.2727, 0.1281, 3.1667, 0.24609, 2.6772, 0.14)),
    49: (488.0, 7.31, (5.5211, 0.2406, 3.2032, 0.23879, 2.7144, 0.14)),
    50: (488.0, 7.31, (5.534, 0.2879, 3.2959, 0.18689, 2.8576, 0.14)),
    51: (487.0, 6.691, (5.6241, 0.3189, 3.3489, 0.16652, 2.9319, 0.14)),
    52: (485.0, 6.24, (5.7131, 0.3296, 3.4418, 0.13815, 3.0354, 0.14)),
    53: (491.0, 4.93, (5.9488, 0.0549, 3.2596, 0.23766, 2.7276, 0.0)),
    54: (482.0, 0.00548536, (12.7281, 1.563, 4.7371, 0.23314, 2.7414, 0.0)),
    55: (488.0, 1.873, (6.9135, 0.5473, 3.5914, 0.18233, 2.8866, 0.14)),
    56: (491.0, 3.5, (6.3153, 0.419, 3.4547, 0.18268, 2.8906, 0.14)),
    57: (501.0, 6.154, (5.785, 0.3161, 3.3293, 0.18591, 2.8828, 0.14)),
    58: (523.0, 6.657, (5.7837, 0.2713, 3.3432, 0.18885, 2.8592, 0.14)),
    59: (535.0, 6.71, (5.8096, 0.2333, 3.2773, 0.23265, 2.7331, 0.14)),
    60: (546.0, 6.9, (5.829, 0.1984, 3.3063, 0.2353, 2.705, 0.14)),
    61: (560.0, 7.22, (5.8224, 0.1627, 3.3199, 0.2428, 2.6674, 0.14)),
    62: (574.0, 7.46, (5.8597, 0.152, 3.346, 0.24698, 2.6403, 0.14)),
    63: (580.0, 5.243, (6.2278, 0.1888, 3.4633, 0.24448, 2.6245, 0.14)),
    64: (591.0, 7.9004, (5.8738, 0.1058, 3.3932, 0.25109, 2.5977, 0.14)),
    65: (614.0, 8.229, (5.9045, 0.0947, 3.4224, 0.24453, 2.6056, 0.14)),
    66: (628.0, 8.55, (5.9183, 0.0822, 3.4474, 0.24665, 2.5849, 0.14)),
    67: (650.0, 8.795, (5.9587, 0.0761, 3.4782, 0.24638, 2.5726, 0.14)),
    68: (658.0, 9.066, (5.9521, 0.0648, 3.4922, 0.24823, 2.5573, 0.14)),
    69: (674.0, 9.321, (5.9677, 0.0812, 3.5085, 0.24889, 2.5469, 0.14)),
    70: (684.0, 6.73, (6.3325, 0.1199, 3.6246, 0.25295, 2.5141, 0.14)),
    71: (694.0, 9.84, (5.9785, 0.156, 3.5218, 0.24033, 2.5643, 0.14)),
    72: (705.0, 13.31, (5.7139, 0.1965, 3.4337, 0.22918, 2.6155, 0.14)),
    73: (718.0, 16.654, (5.5262, 0.2117, 3.4805, 0.17798, 2.7623, 0.14)),
    74: (727.0, 19.3, (5.4059, 0.2167, 3.496, 0.15509, 2.8447, 0.14)),
    75: (736.0, 21.02, (5.3445, 0.0559, 3.4845, 0.15184, 2.8627, 0.08)),
    76: (746.0, 22.57, (5.3083, 0.0891, 3.5414, 0.12751, 2.9608, 0.1)),
    77: (757.0, 22.42, (5.3418, 0.0819, 3.548, 0.1269, 2.9658, 0.1)),
    78: (790.0, 21.45, (5.4732, 0.1484, 3.6212, 0.11128, 3.0417, 0.12)),
    79: (790.0, 19.32, (5.5747, 0.2021, 3.6979, 0.09756, 3.1101, 0.14)),
    80: (800.0, 13.546, (5.9605, 0.2756, 3.7275, 0.11014, 3.0519, 0.14)),
    81: (810.0, 11.72, (6.1365, 0.3491, 3.8044, 0.09455, 3.145, 0.14)),
    82: (823.0, 11.35, (6.2018, 0.3776, 3.8073, 0.09359, 3.1608, 0.14)),
    83: (823.0, 9.747, (6.3505, 0.4152, 3.8248, 0.0941, 3.1671, 0.14)),
    84: (830.0, 9.32, (6.4003, 0.4267, 3.8293, 0.09282, 3.183, 0.14)),
    85: (825.0, 9.32, None),
    86: (794.0, 0.00900662, (13.2839, 1.5368, 4.9889, 0.20798, 2.7409, 0.0)),
    87: (827.0, 1.0, None),
    88: (826.0, 5.0, (7.0452, 0.5991, 3.9428, 0.08804, 3.2454, 0.14)),
    89: (841.0, 10.07, (6.3742, 0.4559, 3.7966, 0.08567, 3.2683, 0.14)),
    90: (847.0, 11.72, (6.2473, 0.4202, 3.7681, 0.08655, 3.261, 0.14)),
    91: (878.0, 15.37, (6.0327, 0.3144, 3.5079, 0.1477, 2.9845, 0.14)),
    92: (890.0, 18.95, (5.8694, 0.226, 3.3721, 0.19677, 2.8171, 0.14)),
    93: (902.0, 20.25, (5.8149, 0.1869, 3.369, 0.19741, 2.8082, 0.14)),
    94: (921.0, 19.84, (5.8748, 0.1557, 3.3981, 0.20419, 2.7679, 0.14)),
    95: (934.0, 13.67, (6.2813, 0.2274, 3.5021, 0.20308, 2.7615, 0.14)),
    96: (939.0, 13.51, (6.3097, 0.2484, 3.516, 0.20257, 2.7579, 0.14)),
    97: (952.0, 14.0, (6.2912, 0.2378, 3.5186, 0.20192, 2.756, 0.14)),
    98: (966.0, 10.0, None),
}


def _atoms(fractions, elements):
    """[(Z, atoms per mm3 per g/cm3)] of mass fractions {symbol: w} with elements {symbol: (Z, A)} (Z as given: a
    fractional Z counts its electrons as Geant4 does; the element's I and entry are those of the nearest integer)."""
    out = []
    for s, w in fractions.items():
        z = float(elements[s][0])
        if int(round(z)) not in ELEMENT_DATA:
            raise ValueError(f"element {s!r}: Z = {z:g} has no Geant4 NIST I here (Z = 1..98)")
        out.append((z, N_A * w / elements[s][1] * 1e-3))
    return out


def mean_excitation_eV(fractions, elements=None, name=None):
    """Geant4's construction I [eV] of a material of mass fractions {symbol: w} (elements: {symbol: (Z, A)}, default
    hepsimkernels.materials.ELEMENTS): the I of its G4DensityEffectData entry when ``name`` has one, else the
    electron-weighted log average of the elements' NIST I."""
    if name in NAME_DATA:
        return NAME_DATA[name][0]
    if elements is None:
        from .materials import ELEMENTS as elements
    at = _atoms(fractions, elements)
    ne = sum(z * n for z, n in at)
    return float(np.exp(sum(z * n * np.log(ELEMENT_DATA[int(round(z))][0]) for z, n in at) / ne))


def density_effect(rho, fractions, I_eV, state="solid", elements=None, temperature_K=NTP_TEMPERATURE,
                   pressure_atm=1.0, name=None):
    """Geant4's (C, X0, X1, a, m, delta0) of a material at construction: density rho [g/cm3], mass fractions
    {symbol: w}, construction mean excitation energy I_eV (mean_excitation_eV), state "solid", "liquid" or "gas", for a
    gas its temperature and pressure, and its name for the by-name entries (elements as mean_excitation_eV)."""
    if elements is None:
        from .materials import ELEMENTS as elements
    rho = max(float(rho), UNIVERSE_DENSITY)
    at = [(int(round(z)), n, z) for z, n in _atoms(fractions, elements)]
    entry, corr = None, 0.0
    if name in NAME_DATA:
        entry = NAME_DATA[name][1]
    elif len(at) == 1:
        z0 = at[0][0]
        if not (z0 == 1 and state == "liquid"):
            entry, corr = _entry(z0, rho)
    else:
        tot = sum(n for _, n, _ in at)
        for z, n, _ in at:
            if n / tot > ATOM_FRAC_MAX:
                entry, corr = _entry(z, rho)
                if entry is not None:
                    break
    if entry is not None:
        c, x0, x1, a, m, d0 = entry
        c, x0, x1 = c + corr, x0 + corr / TWOLN10, x1 + corr / TWOLN10
    else:
        ne = rho * sum(zf * n for _, n, zf in at)                              # electrons per mm3
        e_plasma = np.sqrt(4 * np.pi * HBARC_MM ** 2 * RE_MM * ne)              # MeV
        c = 1.0 + 2.0 * np.log(I_eV * 1e-6 / e_plasma)
        z0 = at[0][0] if len(at) == 1 else 0
        d0, m = 0.0, 3.0
        if state in ("solid", "liquid"):
            icase = 0 if I_eV < 100.0 else 1
            x0 = 0.2 if c < (3.681, 5.215)[icase] else 0.326 * c - (1.0, 1.5)[icase]
            x1 = (2.0, 3.0)[icase]
            if z0 == 1:
                x0, x1, m = 0.425, 2.0, 5.949
        else:
            x1 = 4.0
            for c_hi, x0 in ((10.0, 1.6), (10.5, 1.7), (11.0, 1.8), (11.5, 1.9), (12.25, 2.0)):
                if c <= c_hi:
                    break
            else:
                x0, x1 = (2.0, 5.0) if c <= 13.804 else (0.326 * c - 2.5, 5.0)
            if z0 == 1:
                x0, x1, m = 1.837, 3.0, 4.754
            elif z0 == 2:
                x0, x1, m = 2.191, 3.0, 3.297
        a = 0.0
    if state == "gas":
        p = float(np.log(pressure_atm * NTP_TEMPERATURE / temperature_K))
        c, x0, x1 = c - p, x0 - p / TWOLN10, x1 - p / TWOLN10
    if d0 == 0.0:
        a = TWOLN10 * (c / TWOLN10 - x0) / (x1 - x0) ** m
    return (float(c), float(x0), float(x1), float(a), float(m), float(d0))


def _entry(z, rho):
    """(entry, corr) of element z at density rho, or (None, 0) where Geant4 takes no entry."""
    _, rho0, entry = ELEMENT_DATA.get(z, (0.0, 0.0, None))
    if entry is None or rho0 <= 0.0:
        return None, 0.0
    corr = float(np.log(rho0 / rho))
    if abs(corr) > CORR_MAX:
        return None, 0.0
    return entry, corr


def set_mean_excitation(params, I0_eV, I_eV):
    """Parameters after G4IonisParamMat::SetMeanExcitationEnergy(I_eV) on a material built with I0_eV: C, X0, X1
    shifted by d = 2 ln(I / I0) (X0, X1 by d / (2 ln 10)); unchanged for I <= 0 or I == I0."""
    if I_eV is None or I_eV <= 0.0 or I_eV == I0_eV:
        return tuple(float(v) for v in params)
    c, x0, x1, a, m, d0 = params
    d = 2.0 * float(np.log(I_eV / I0_eV))
    return (float(c + d), float(x0 + d / TWOLN10), float(x1 + d / TWOLN10), float(a), float(m), float(d0))


def parameters(name, rho, fractions, mee_eV=None, state="solid", elements=None, temperature_K=NTP_TEMPERATURE,
               pressure_atm=1.0):
    """(I [eV], (C, X0, X1, a, m, delta0)) Geant4 gives a material: built (mean_excitation_eV, density_effect), then
    given its MEE ``mee_eV`` if any (set_mean_excitation)."""
    I0 = mean_excitation_eV(fractions, elements, name=name)
    params = density_effect(rho, fractions, I0, state, elements, temperature_K, pressure_atm, name=name)
    if mee_eV is None or mee_eV <= 0.0:
        return float(I0), params
    return float(mee_eV), set_mean_excitation(params, I0, mee_eV)


def material(name, rho, fractions, state="solid", elements=None, temperature_K=NTP_TEMPERATURE, pressure_atm=1.0,
             mee_eV=None):
    """hepsimkernels Material with Geant4's I and density-effect parameters (``parameters``; state "liquid" is kept as
    "solid" in the Material: the two differ only for hydrogen, which density_effect has already handled)."""
    from .materials import Material
    rho = max(float(rho), UNIVERSE_DENSITY)
    I, stern = parameters(name, rho, fractions, mee_eV, state, elements, temperature_K, pressure_atm)
    return Material(name, rho, I, dict(fractions), sternheimer=stern, state="gas" if state == "gas" else "solid")
