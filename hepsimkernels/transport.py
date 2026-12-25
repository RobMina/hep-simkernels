"""Detector-independent pieces of the straight-line muon transport (first written for mu2e-crv-fastsim, f451d7b).

* msc_to_plane: carry tracks to a horizontal plane through a uniform slab, or through height bands of material,
  with correlated (displacement, angle) Highland multiple scattering in two transverse planes (PDG eq. 34.20);
* slab_loss: energy loss through a thick layer integrated in slices so dE/dx follows the slowing muon;
* world_loss: material column of the GDML world between a track origin and a horizontal plane, in height bands
  (energy loss per material, x/X0 and lever arm per band for msc_to_plane);
* scattering pieces for detector packages: highland_var_increment (Highland per layer of a stack),
  lynch_dahl_elements / lynch_dahl_cumulants / lynch_dahl_theta0_sq (the Lynch-Dahl width summed along a path),
  chi_c2, theta_nuclear, tail_threshold and single_scatter_tail (the Rutherford tail above the Gaussian core).

Detector packages own the geometry-specific parts (which plane, which footprint, which world bands).
"""
import numpy as np

from . import ehelix, eloss, materials, settings
from . import world as world_mod


def msc_to_plane(rng, o, d, p, y_plane, x0_mm, x_over_x0=None, band_xx0=None, band_h=None, band_p=None,
                 band_chic2=None, band_thn=None, tail_k=None, band_len=None, core_scale=1.0):
    """Move each track from o to the plane y = y_plane through a uniform slab, with PDG (eq. 34.20) correlated MSC.

    Two independent transverse planes per track: y_plane displacement and angle from (z1, z2) unit Gaussians,
    theta_plane = z2 * theta0, y_plane = z1 * L * theta0 / sqrt(12) + z2 * L * theta0 / 2. Returns new (origin,
    direction, path length L). Tracks are assumed downward (d_y < 0).

    band_p [N, nbands] (sliced scattering): the muon |p| in each band (world_loss returns it). Each band then
    scatters with its own 1/(beta p)^2: theta0^2 = sum_k (13.6/(beta_k p_k))^2 x_k (1 + 0.038 ln(X/beta^2))^2, the
    Highland log term on the total x/X0 (Lynch-Dahl / PDG 34.16 summed over layers), so soft muons that lose most of
    their energy in the concrete scatter most near the plane. Without band_p one |p| (`p`) is used for the column.

    band_chic2, band_thn [N, nbands] (world_loss return_tail=True): add the single-scattering tail
    (single_scatter_tail) above the column's Gaussian core, each tail scatter at its band's lever arm. tail_k: the
    tail threshold in units of the column theta0 (None = where the tail density crosses the Gaussian, tail_threshold).

    band_len [N, nbands] (opt-in, world_loss return_band_len=True): path length of each band; each band's scattering is
    then spread uniformly along it (adds w_k len_k^2 / 12 to the displacement variance) instead of sitting at its centre.

    core_scale (opt-in, default 1): factor on the Gaussian core width (angle and displacement). Highland fits the central
    98 % of the full distribution, so with a single-scattering tail added on top the core is counted twice; the slab test
    against Geant4 (trkfastsim slabcheck) fixes the factor.
    """
    L = (o[:, 1] - y_plane) / -d[:, 1]
    th0 = eloss.highland_theta0(p, L / x0_mm if x_over_x0 is None else x_over_x0) * core_scale
    if band_xx0 is not None:
        # scattering spread over path bands at distance band_h from the plane: exact Gaussian covariance
        if band_p is not None:
            xt = np.maximum(band_xx0.sum(1), 1e-12)
            bp = np.maximum(band_p, 1.0)
            beta2 = bp ** 2 / (bp ** 2 + eloss.MMU ** 2)
            # per-band variance with that band's momentum; the log term uses the column's total x/X0 and a
            # variance-weighted beta (beta ~ 1 except for the softest muons)
            v_k = (13.6 / (np.sqrt(beta2) * bp)) ** 2 * band_xx0
            beta2_eff = (v_k * beta2).sum(1) / np.maximum(v_k.sum(1), 1e-30)
            corr = (1 + 0.038 * np.log(xt / np.maximum(beta2_eff, 1e-6))) ** 2
            v_k = v_k * corr[:, None]
            w = v_k / np.maximum(v_k.sum(1, keepdims=True), 1e-30)
            th0 = np.sqrt(v_k.sum(1)) * core_scale
        else:
            w = band_xx0 / np.maximum(band_xx0.sum(1, keepdims=True), 1e-30)
        s_tt = th0 ** 2
        s_yt = s_tt * (w * band_h).sum(1)
        s_yy = s_tt * (w * band_h ** 2).sum(1)
        if band_len is not None:   # within-band spread of the scattering points (uniform along the band path)
            s_yy = s_yy + s_tt * (w * band_len ** 2).sum(1) / 12.0
        a = np.sqrt(s_tt)
        b = np.sqrt(np.clip(s_yy - s_yt ** 2 / np.maximum(s_tt, 1e-30), 0, None))
        z_t = rng.standard_normal((len(p), 2))
        z_y = rng.standard_normal((len(p), 2))
        dth = z_t * a[:, None]
        dy = z_t * (s_yt / np.maximum(a, 1e-30))[:, None] + z_y * b[:, None]
        if band_chic2 is not None:
            th_min = tail_threshold(band_chic2.sum(1), th0, tail_k)
            for k in range(band_chic2.shape[1]):
                tt = single_scatter_tail(rng, band_chic2[:, k], th_min, band_thn[:, k])
                dth += tt
                dy += tt * band_h[:, [k]]
        return _apply_msc(o, d, L, dth, dy, y_plane)
    z1 = rng.standard_normal((len(p), 2))
    z2 = rng.standard_normal((len(p), 2))
    dy = z1 * (L * th0 / np.sqrt(12))[:, None] + z2 * (L * th0 / 2)[:, None]
    dth = z2 * th0[:, None]
    return _apply_msc(o, d, L, dth, dy, y_plane)


def _apply_msc(o, d, L, dth, dy, y_plane):
    """Displace and turn each track at the end of its path L (two transverse planes), then put it on y = y_plane."""
    ref = np.where(np.abs(d[:, [0]]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 0, 1.0]]))
    u = np.cross(d, ref)
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(d, u)
    end = o + d * L[:, None] + u * dy[:, [0]] + v * dy[:, [1]]
    dn = d + u * np.tan(dth[:, [0]]) + v * np.tan(dth[:, [1]])
    dn /= np.linalg.norm(dn, axis=1)[:, None]
    # the transverse shift has a y component: slide back along the new direction onto the plane, so no track starts
    # inside or below the topmost bars
    back = (end[:, 1] - y_plane) / dn[:, 1]
    end = end - dn * back[:, None]
    return end, dn, L - back


HBARC_MEV_FM = 197.3269804
R_NUCLEUS_FM = 1.2           # nuclear radius R = 1.2 fm A^(1/3) (form factor of single scattering)
THETA_TAIL_MAX = 1.0         # rad: cap of the single-scattering tail (the 1/theta^3 form is a small-angle approximation)


ME_OVER_MMU = eloss.ME / eloss.MMU     # rad: largest muon deflection on a free electron


def _zz_over_a(mat, electrons):
    from .materials import ELEMENTS
    return sum(w * ELEMENTS[e][0] * (ELEMENTS[e][0] + (1 if electrons else 0)) / ELEMENTS[e][1]
               for e, w in mat.fractions.items())


def chi_c2(mat, length_mm, p, mass=eloss.MMU, electrons=True):
    """Single-scattering scale chi_c^2 [rad^2] of a unit-charge particle through `length_mm` of `mat`.

    chi_c^2 = 0.157 sum_i w_i Z_i (Z_i + 1) / A_i  rho t / (p beta)^2, t in cm, p beta in MeV (Moliere / Lynch-Dahl
    NIM B58 (1991) 6; Z+1 counts scattering on atomic electrons). The mean number of single scatters with space angle
    above theta (theta_core << theta << theta_nuclear) is chi_c^2 / theta^2. electrons=False: Z^2 only, the nuclear
    part, for the tail (a muon is deflected by at most m_e / m_mu = 4.8 mrad on an electron, ME_OVER_MMU).
    """
    p = np.maximum(np.asarray(p, float), 1e-3)
    pb = p * p / np.sqrt(p * p + mass * mass)
    return 0.157 * _zz_over_a(mat, electrons) * mat.rho * 0.1 * np.asarray(length_mm, float) / pb ** 2


def chi_c2_electron(mat, length_mm, p, mass=eloss.MMU):
    """Electron part of chi_c^2 [rad^2]: 0.157 sum_i w_i Z_i / A_i rho t / (p beta)^2 (the Z of Z(Z+1)). A muon is
    deflected by at most ME_OVER_MMU on an electron, so this part ends there (single_scatter_tail theta_max)."""
    return chi_c2(mat, length_mm, p, mass) - chi_c2(mat, length_mm, p, mass, electrons=False)


def theta_nuclear(mat, p):
    """Form-factor angle [rad] of single scattering: theta_n = sqrt(20) hbar c / (p R), R = 1.2 fm A_eff^(1/3).

    The nucleus is an exponential charge distribution with the rms radius of a uniform sphere of radius R (rms^2 =
    3/5 R^2 = 12 a^2), form factor F(q) = (1 + q^2 R^2 / 20)^-2, so F^2 = (1 + theta^2 / theta_n^2)^-4 with q = p theta.
    A_eff^(1/3) is the mass-weighted A^(1/3) of the material."""
    from .materials import ELEMENTS
    a13 = sum(w * ELEMENTS[e][1] ** (1 / 3) for e, w in mat.fractions.items())
    return np.sqrt(20.0) * HBARC_MEV_FM / (np.maximum(np.asarray(p, float), 1e-3) * R_NUCLEUS_FM * a13)


def highland_var_increment(p, x_prev, x_new, mass=eloss.MMU):
    """Plane-projected variance [rad^2] that a layer adds when the traversed x/X0 grows from x_prev to x_new.

    Highland with the log term on the cumulative thickness (Lynch-Dahl): (13.6/(beta p))^2 [g(x_new) - g(x_prev)],
    g(x) = x (1 + 0.038 ln(x / beta^2))^2, so a stack of thin layers sums to the Highland width of the stack instead of
    the (too small) quadrature sum of thin-layer widths. g is increasing for x / beta^2 > 4e-12."""
    p = np.maximum(np.asarray(p, float), 1e-3)
    beta2 = p * p / (p * p + mass * mass)

    def g(x):
        x = np.maximum(np.asarray(x, float), 0.0)
        return np.where(x > 0, x * (1 + 0.038 * np.log(np.maximum(x, 1e-30) / beta2)) ** 2, 0.0)

    return (13.6 ** 2 / (beta2 * p * p)) * np.maximum(g(x_new) - g(x_prev), 0.0)


LD_F = 0.98              # Lynch-Dahl: fraction of the single-scattering distribution the Gaussian width fits
LD_CHIA2 = 2.007e-5      # Lynch-Dahl screening angle:
LD_COULOMB = 3.34        # chi_a^2 = LD_CHIA2 Z^(2/3) (1 + LD_COULOMB (Z alpha / beta)^2) / p^2
ALPHA_FS = eloss.ALPHA


def lynch_dahl_elements(mats):
    """Per-element constants of the Lynch-Dahl width for the materials `mats` ({name: Material}, or a list).

    Returns (Z [E], k {name: [E]}, a [E], b [E]) over the elements of all the materials: k the per-mm chi_c^2
    scale of each element in each material (chi_c^2 = k length / (p beta)^2, 0.157 w Z (Z + 1) / A rho, as chi_c2),
    a = ln(LD_CHIA2 Z^(2/3)) and b = LD_COULOMB (Z alpha)^2, so ln chi_a^2 = a + ln(1 + b / beta^2) - 2 ln p."""
    from .materials import ELEMENTS
    items = list(mats.items()) if isinstance(mats, dict) else [(m.name, m) for m in mats]
    syms = sorted({e for _, m in items for e in m.fractions}, key=lambda e: (ELEMENTS[e][0], e))
    z = np.array([float(ELEMENTS[e][0]) for e in syms])
    k = {}
    for name, m in items:
        k[name] = np.array([0.157 * m.fractions.get(e, 0.0) * ELEMENTS[e][0] * (ELEMENTS[e][0] + 1) / ELEMENTS[e][1]
                            * m.rho * 0.1 for e in syms])
    return z, k, np.log(LD_CHIA2 * z ** (2 / 3)), LD_COULOMB * (z * ALPHA_FS) ** 2


def lynch_dahl_cumulants(ke, a, b, p, mass=eloss.MMU):
    """(chi_c^2 [rad^2], sum of chi_c^2 ln chi_a^2) of a layer at momentum p: ke [N, E] the per-element
    length-weighted k (lynch_dahl_elements' k times the length through each material, summed), a, b [E] as there.
    Both add over layers, so a stack (or a track whose momentum falls along it) is the sum of its layers' values at
    each layer's momentum (Lynch-Dahl's rule for mixtures and compounds, applied along the path)."""
    p = np.maximum(np.asarray(p, float), 1e-3)
    beta2 = p * p / (p * p + mass * mass)
    pb2 = (p * p) ** 2 / (p * p + mass * mass)
    ce = np.asarray(ke, float) / pb2[:, None]
    lnchia2 = a[None, :] + np.log1p(b[None, :] / beta2[:, None]) - 2 * np.log(p)[:, None]
    return ce.sum(axis=1), (ce * lnchia2).sum(axis=1)


def lynch_dahl_theta0_sq(chic2, lsum, f=LD_F):
    """Plane-projected Gaussian width^2 [rad^2] of Lynch and Dahl (NIM B58 (1991) 6, eq. 7; PDG eq. 34.16's
    alternative): theta0^2 = chi_c^2 / (1 + F^2) [(1 + v) / v ln(1 + v) - 1], v = Omega / (2 (1 - F)),
    Omega = chi_c^2 / chi_a^2, with chi_a^2 = exp(lsum / chi_c^2) the chi_c^2-weighted screening angle
    (lynch_dahl_cumulants). Zero where chi_c^2 is zero."""
    c = np.asarray(chic2, float)
    cs = np.where(c > 0, c, 1.0)
    lnv = np.log(cs) - np.asarray(lsum, float) / cs + np.log(0.5 / (1 - f))
    v = np.exp(np.minimum(lnv, 80.0))
    big = lnv > -6.9
    vs = np.where(big, v, 1.0)
    fv = np.where(big, (1 + 1 / vs) * np.log1p(vs) - 1, v / 2 - v * v / 6)
    return np.where(c > 0, c / (1 + f * f) * fv, 0.0)


def lynch_dahl_theta0(mat, length_mm, p, mass=eloss.MMU):
    """Lynch-Dahl plane width [rad] of a unit-charge particle through `length_mm` of `mat` at fixed momentum p."""
    z, k, a, b = lynch_dahl_elements([mat])
    p = np.atleast_1d(np.asarray(p, float))
    ke = np.broadcast_to(np.asarray(length_mm, float), p.shape)[:, None] * k[mat.name][None, :]
    return np.sqrt(lynch_dahl_theta0_sq(*lynch_dahl_cumulants(ke, a, b, p, mass)))


MIXED_TAIL_N = 1.0   # mixed scheme: mean nuclear single scatters per arc above the cut angle (chi_n / theta_c^2)
WVI_A0 = eloss.ME / 0.88534          # MeV: Thomas-Fermi screening scale of G4WentzelOKandVIxSection (m_e / 0.88534)
WVI_FORMFACTOR = 6.937e-6            # MeV^-2: exponential nuclear form factor, formfactA = 6.937e-6 A^0.54 p^2
WVI_FACTB1 = 0.5 * np.pi * eloss.ALPHA
AMU_MEV = 931.49410242


def wentzel_elements(mats):
    """Per-element constants of the single-scattering law of Geant4's G4WentzelOKandVIxSection (the muon msc and
    Coulomb scattering of QGSP_BERT) for the materials `mats` ({name: Material}, or a list).

    Returns a dict over the elements of all the materials: z [E]; kn, ke {name: [E]} the per-mm nuclear and electron
    chi_c^2 scales (0.157 w Z^2 / A rho and 0.157 w Z / A rho; chi_c^2 = k length / (p beta)^2, as chi_c2); lns [E]
    = ln(alpha^2 a0^2 S_Z) with S_Z = (1 + exp(-0.001 Z^2)) Z^(2/3) (Thomas-Fermi radii; 1 for hydrogen), so the
    screening angle is chi_a^2 = 2 screenZ = exp(lns) c_Z / p^2 with c_Z = min(1.13 Z, 1.13 + 3.76 (Z alpha / beta)^2)
    (1 for hydrogen); ff [E] = 6.937e-6 A^0.54 (formfactA / p^2); mass [E] the nucleus mass [MeV]."""
    from .materials import ELEMENTS
    items = list(mats.items()) if isinstance(mats, dict) else [(m.name, m) for m in mats]
    syms = sorted({e for _, m in items for e in m.fractions}, key=lambda e: (ELEMENTS[e][0], e))
    z = np.array([float(ELEMENTS[e][0]) for e in syms])
    a = np.array([float(ELEMENTS[e][1]) for e in syms])
    kn, ke = {}, {}
    for name, m in items:
        w = np.array([m.fractions.get(e, 0.0) for e in syms])
        kn[name] = 0.157 * w * z * z / a * m.rho * 0.1
        ke[name] = 0.157 * w * z / a * m.rho * 0.1
    sz = np.where(z > 1, (1 + np.exp(-0.001 * z * z)) * z ** (2 / 3), 1.0)
    return dict(z=z, kn=kn, ke=ke, lns=np.log(eloss.ALPHA ** 2 * WVI_A0 ** 2 * sz), ff=WVI_FORMFACTOR * a ** 0.54,
                mass=a * AMU_MEV)


def wentzel_ln_chia2(z, lns, p, mass=eloss.MMU):
    """ln chi_a^2 [N, E] of the elements at momentum p [N] (wentzel_elements)."""
    p = np.maximum(np.asarray(p, float), 1e-3)
    ib2 = 1 + mass * mass / (p * p)
    c = np.where(z[None, :] > 1, np.minimum(1.13 * z[None, :], 1.13 + 3.76 * (z[None, :] * eloss.ALPHA) ** 2
                                            * ib2[:, None]), 1.0)
    return lns[None, :] + np.log(c) - 2 * np.log(p)[:, None]


def _ff2_log(x):
    """int_0^x [(1 + u)^-2 - 1] / u du: the change of the screened-Rutherford log by the exponential form factor."""
    x = np.asarray(x, float)
    return -np.log1p(x) + 1 / (1 + x) - 1


def mixed_core_var(chin, chie, lnchia2, ffp2, n_tail=None):
    """(plane variance [rad^2] of the Gaussian core, cut angle theta_c [rad]) of an arc in the mixed scheme.

    chin, chie [N, E]: the arc's nuclear and electron chi_c^2 per element; lnchia2 [N, E] (wentzel_ln_chia2); ffp2
    [N, E] formfactA = ff p^2. The collisions below theta_c (sum chin / theta_c^2 = n_tail, MIXED_TAIL_N) make the core,
    those above it the single scatters (wentzel_tail from theta_c). Core variance of the screened Rutherford law dN /
    dtheta^2 = chi_c^2 / (theta^2 + chi_a^2)^2 with the form factor (1 + formfactA theta^2 / 2)^-2: per element chin
    [ln(1 + s / chi_a^2) - s / (s + chi_a^2) + _ff2_log(formfactA s / 2)], s = theta_c^2, plus chie [same, s =
    ME_OVER_MMU^2, no form factor] (every electron scatter is in the core), halved for one plane. The law's spin and
    Mott terms are ~1 below theta_c (Geant4 clips the weight at 1). The core and the tail add over arcs, so the sum
    over any division of a path is the same law (no state carried along the track)."""
    n_tail = MIXED_TAIL_N if n_tail is None else n_tail
    chin, chie = np.asarray(chin, float), np.asarray(chie, float)
    a = np.exp(np.asarray(lnchia2, float))
    s = (chin.sum(axis=1) / n_tail)[:, None]
    core_n = np.log1p(s / a) - s / (s + a) + _ff2_log(np.asarray(ffp2, float) * s / 2)
    se = ME_OVER_MMU ** 2
    core_e = np.log1p(se / a) - se / (se + a)
    return 0.5 * (chin * core_n + chie * core_e).sum(axis=1), np.sqrt(s[:, 0])


def wentzel_weight(z1, z, ffp2, p, mtarget, mass=eloss.MMU):
    """Acceptance of a single scatter of 1 - cos theta = z1 on a nucleus Z relative to the screened Rutherford law,
    as G4WentzelOKandVIxSection::SampleSingleScattering for a muon: min(1, (1 - z1 fB + pi alpha / 2 Z sqrt(z1 fB)
    (2 - z1)) (1 + formfactA z1)^-2 / (1 + z1 p / M)), fB = beta^2 / 2 (spin 1/2)."""
    fb = 0.5 * p * p / (p * p + mass * mass)
    g = (1 - z1 * fb + WVI_FACTB1 * z * np.sqrt(z1 * fb) * (2 - z1)) / (1 + ffp2 * z1) ** 2 / (1 + z1 * p / mtarget)
    return np.minimum(g, 1.0)


def wentzel_tail(rng, chin, theta_min, z, ffp2, p, mtarget, theta_max=THETA_TAIL_MAX):
    """Projected angles [N, 2] of the nuclear single scatters above space angle theta_min [N]: Poisson(sum_e chin
    (1/theta_min^2 - 1/theta_max^2)) proposals from 2 chi_c^2 / theta^3, each on element e with probability chin_e /
    sum chin and kept with wentzel_weight (exact thinning of a Poisson process); uniform azimuth; the kept scatters add.
    chin, ffp2 [N, E]; z, mtarget [E]; p [N]."""
    chin = np.asarray(chin, float)
    n = len(chin)
    out = np.zeros((n, 2))
    tot = chin.sum(axis=1)
    a = 1.0 / np.maximum(theta_min, 1e-12) ** 2
    b = 1.0 / theta_max ** 2
    lam = np.clip(tot * (a - b), 0, None)
    k = rng.poisson(lam)
    if not k.any():
        return out
    idx = np.repeat(np.arange(n), k)
    th = 1.0 / np.sqrt(a[idx] - rng.random(len(idx)) * (a[idx] - b))
    cw = np.cumsum(chin[idx], axis=1)
    e = np.minimum((rng.random(len(idx))[:, None] * cw[:, -1:] > cw).sum(axis=1), chin.shape[1] - 1)
    z1 = 1 - np.cos(th)
    keep = rng.random(len(idx)) < wentzel_weight(z1, z[e], ffp2[idx, e], p[idx], mtarget[e])
    idx, th = idx[keep], th[keep]
    ph = rng.random(len(idx)) * 2 * np.pi
    np.add.at(out, idx, np.c_[th * np.cos(ph), th * np.sin(ph)])
    return out


RANGE_STEP = (0.2, 0.1)   # (dRoverRange, finalRange [mm]): arc limit near the end of the range, Geant4's muon default
BOUNDARY_ARCS = True      # field transport: end each arc on the first material boundary along its chord
BOUNDARY_EPS = 1e-2       # mm: boundaries closer than this to a chord's ends are not cut at (the helix cut lands
                          # within microns of the boundary; a sliver below this joins the arc instead of a micro-arc)
BOUNDARY_ITER = 4         # cut passes per arc (a pass after an exact cut is not needed)


def first_boundary(lengths, m1s, m2s, cl, eps=BOUNDARY_EPS):
    """(b, exact) [N]: the chord distance of the first material boundary in (eps, cl - eps) (eps scalar or [N]), inf
    where there is none,
    from a column's moments per material (lengths, m1s, m2s [N, M]: the length, the first and second moments of the
    path parameter in each material, from the chord start; a contiguous stretch [s0, s1] has m1 / length = (s0 + s1) /
    2 and m2 / length - (m1 / length)^2 = length^2 / 12). exact is False where a material of the chord is not one
    contiguous stretch (its moments then place its ends inside its true span: a cut there needs another pass)."""
    ln, m1, m2 = (np.asarray(v, float) for v in (lengths, m1s, m2s))
    cl = np.asarray(cl, float)[:, None]
    eps = np.asarray(eps, float)
    eps = eps[:, None] if eps.ndim else eps
    has = ln > 0
    lns = np.where(has, ln, 1.0)
    c = m1 / lns
    st, en = c - ln / 2, c + ln / 2
    var = m2 / lns - c * c
    contig = np.abs(var - ln * ln / 12) <= 1e-3 * ln * ln + 1e-12 * (cl * cl + 1)
    inner = lambda v: has & (v > eps) & (v < cl - eps)       # noqa: E731
    cand = np.minimum(np.where(inner(st), st, np.inf), np.where(inner(en), en, np.inf))
    return cand.min(axis=1), (~has | contig).all(axis=1)


def start_range(lengths, m1s, rng, eps, exact, xp=np):
    """(r, start) [N], [N, M]: the residual range [mm] in the material where a chord starts, for the RANGE_STEP arc
    limit (Geant4 limits a step by the range in the step's own volume), from the chord's column (lengths, m1s [N, M],
    as first_boundary's), each material's range rng [N, M], first_boundary's tolerance eps [N] and its exact flag
    [N] for the column. Materials of at most eps on the chord are left out (the slivers a chord ended or started on a
    boundary keeps from rounding and from the arc's curvature). start marks the material whose stretch, taken as one,
    starts within eps of the chord start; r is its range (several: the shortest). Where none does, the chord starts in
    the ambient when its materials are single stretches (exact): no limit (inf); otherwise (a material in more than
    one stretch) the shortest range of the chord's materials. An arc ended on the first boundary (BOUNDARY_ARCS) holds
    one material."""
    has = lengths > eps[:, None]
    c = m1s / xp.where(has, lengths, 1.0)
    start = has & (c - lengths / 2 <= eps[:, None])
    pick = xp.where(start.any(axis=1)[:, None], start, has & ~exact[:, None])
    return xp.where(pick, rng, xp.inf).min(axis=1), start


def _set_column(col, sub, idx, n):
    """col (a column of n chords, material -> (length, m1, m2)) with the chords idx replaced by sub's."""
    col = {m: tuple(np.array(v, float) for v in col[m]) for m in col}
    for m in set(col) | set(sub):
        if m not in col:
            col[m] = tuple(np.zeros(n) for _ in range(3))
        for j in range(3):
            col[m][j][idx] = sub[m][j] if m in sub else 0.0
    return col


def range_step_arcs(h):
    """Upper bound on the extra arcs a track takes under RANGE_STEP below arcs of length h [mm] (each limited arc
    takes at least the fraction dRoverRange a of the residual range, from range h / a down to the final range f, plus
    4 for the straggled loss): for segment buffers."""
    if RANGE_STEP is None or h <= RANGE_STEP[1]:
        return 0
    al, f = RANGE_STEP
    return int(np.ceil(np.log(h / (al * f)) / -np.log1p(-al))) + 4


def range_step_limit(r, frac_final=None):
    """Arc-length limit [mm] for a residual range r [mm]: Geant4's step function r a + f (1 - a) (2 - f / r) above the
    final range f (G4VEnergyLossProcess, dRoverRange a), f below it (Geant4 takes r there and ranges out; f keeps
    the arc from shrinking to nothing, and a track within f ranges out in it); inf when RANGE_STEP is None."""
    af = RANGE_STEP if frac_final is None else frac_final
    r = np.asarray(r, float)
    if af is None:
        return np.full(r.shape, np.inf)
    al, f = af
    return np.where(r > f, r * al + f * (1 - al) * (2 - f / np.maximum(r, 1e-300)), f)


MSC_WIDTHS = ("lynch_dahl", "highland", "mixed")


def _msc_width(msc_width):
    w = "mixed" if msc_width is None else msc_width
    if w not in MSC_WIDTHS:
        raise ValueError(f"msc_width must be one of {MSC_WIDTHS}")
    return w


def _step_momenta(pvec):
    pvec = np.asarray(pvec, dtype=float)
    if pvec.ndim != 2 or pvec.shape[1] != 3 or not np.all(np.isfinite(pvec)):
        raise ValueError("pvec must be finite with shape (N, 3)")
    return pvec


def _step_lanes(value, n, name):
    try:
        value = np.broadcast_to(np.asarray(value, dtype=float), (n,))
    except ValueError as exc:
        raise ValueError(f"{name} must be scalar or shape (N,)") from exc
    if not np.all(np.isfinite(value)) or np.any(value < 0):
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def material_step(rng, mat, pvec, mass, length_mm, thickness_x0_before=0, tk_stop=0.2, tcut=1e9, corrections=False,
                  charge=None):
    """One thin material step of particles with per-lane masses -> (pvec_after, fraction_travelled, stopped).

    mat is a positive-density materials.Material; pvec has shape (N, 3) [MeV/c] (computed in float64). mass [MeV/c^2],
    length_mm and the accumulated thickness_x0_before are scalar or (N,). Outputs have shapes (N, 3), (N,), (N,);
    stopped is boolean. Inputs are not mutated.

    Restricted dE/dx and Urban fluctuations (eloss) with per-lane masses and the delta cut tcut [MeV] (default 1e9:
    effectively unrestricted). An unphysical sampled loss >= kinetic energy is replaced by the mean, as in slab_loss.
    The loss rate is frozen at entry: the caller must limit the expected loss to a small fraction (e.g. 5%) of the
    kinetic energy and check step convergence; this is not a thick-slab/range integrator, especially near a Bragg peak.

    Tracks at/below tk_stop [MeV] stop immediately with fraction zero. A step that reaches this threshold stops at
    fraction (T - tk_stop)/loss, linearly estimated with the frozen rate; the remaining kinetic energy is discarded.
    Stops return zero momentum. Zero-length moving tracks remain unchanged.

    Survivors get a normalized Gaussian transverse-direction kick with the cumulative Highland variance
    (highland_var_increment) at ENTRY momentum (small-angle model, no displacement or Rutherford tails). Add
    length_mm * fraction / X0 to the thickness history externally; X0 = mat.x0_mm or eloss.radiation_length_mm(mat).
    Random draws, in order: eloss.sample_loss for the active lanes, then one standard normal (N_moving, 3).
    corrections (default False: off): True, or a boolean per lane (lanes of other species keep the plain Bethe loss),
    adds the G4MuBetheBlochModel corrections (eloss corrections=) to the mean of the corrected lanes; charge (None,
    scalar or per lane, units of e) for their charge-odd terms; the losses are then eloss.sample_loss's fluctuation
    draws around each lane's mean."""
    pvec = _step_momenta(pvec)
    n = len(pvec)
    try:
        mass = np.broadcast_to(np.asarray(mass, dtype=float), (n,))
    except ValueError:
        raise ValueError(f"mass must be scalar or shape ({n},)") from None
    if not np.all(np.isfinite(mass) & (mass > 0)):
        raise ValueError("mass must be finite and positive [MeV/c^2]")
    if not (np.isfinite(tk_stop) and tk_stop >= 0):
        raise ValueError("tk_stop must be finite and non-negative [MeV]")
    if not tcut > 0:
        raise ValueError("tcut must be positive [MeV]")
    length = _step_lanes(length_mm, n, "length_mm")
    previous = _step_lanes(thickness_x0_before, n, "thickness_x0_before")
    if not isinstance(mat, materials.Material) or not np.isfinite(mat.rho) or mat.rho <= 0:
        raise ValueError("mat must be a positive-density hepsimkernels.materials.Material")
    p = np.linalg.norm(pvec, axis=1)
    energy = np.hypot(p, mass)
    kinetic = p * (p / (energy + mass))
    stopped = kinetic <= tk_stop
    fraction = np.where(stopped, 0.0, 1.0)
    after = pvec.copy()
    after[stopped] = 0.0
    active = (length > 0) & ~stopped
    if not np.any(active):
        return after, fraction, stopped

    pa, ma, tk, step = p[active], mass[active], kinetic[active], length[active]
    corr = np.broadcast_to(np.asarray(corrections, bool), (n,))[active]
    if not np.any(corr):
        mean = eloss.dedx_restricted(mat, pa, tcut, mass=ma) * step
        loss = eloss.sample_loss(rng, mat, pa, step, tcut, mass=ma)
    else:
        q = None if charge is None else np.broadcast_to(np.asarray(charge, float), (n,))[active][corr]
        dedx = eloss.dedx_restricted(mat, pa, tcut, mass=ma)
        dedx[corr] = eloss.dedx_restricted(mat, pa[corr], tcut, mass=ma[corr], corrections=True, charge=q)
        mean = dedx * step
        _, beta2, _, gam, tmax = eloss.kinematics(pa, ma)    # eloss.sample_loss with this mean
        loss = eloss.fluctuate(rng, mat, mean, step, np.minimum(tcut, tmax), tmax, beta2, gam)
    loss = np.maximum(np.where(loss >= tk, mean, loss), 0.0)
    remaining = np.maximum(tk - loss, 0.0)
    stop = remaining <= tk_stop
    frac = np.ones_like(tk)
    np.divide(tk - tk_stop, loss, out=frac, where=stop & (loss > 0))
    fraction[active] = np.clip(frac, 0.0, 1.0)
    stopped[active] = stop
    new_p = np.sqrt(remaining * (remaining + 2 * ma))
    after[active] = pvec[active] * (new_p / pa)[:, None]
    after[stopped] = 0.0

    moving = active & ~stopped
    if np.any(moving):
        direction = pvec[moving] / p[moving, None]
        x0 = mat.x0_mm if hasattr(mat, "x0_mm") else eloss.radiation_length_mm(mat)
        variance = highland_var_increment(
            p[moving], previous[moving], previous[moving] + length[moving] / x0, mass=mass[moving])
        kick = rng.standard_normal(direction.shape)
        kick -= np.sum(kick * direction, axis=1)[:, None] * direction
        direction = direction + np.sqrt(variance)[:, None] * kick
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        after[moving] = direction * np.linalg.norm(after[moving], axis=1)[:, None]
    return after, fraction, stopped


TAIL_LHS_MAX = float(4 * np.log(2.0) - 2.0)   # max of 4 ln u - u^2 / 2 (at u = 2): tail_threshold's no-crossing bound


def tail_threshold(chic2, theta0, k=None):
    """Space angle [rad] above which single scatters are added to a Gaussian core of plane width theta0.

    k given: k * theta0. k None: the larger angle where the single-scattering density 2 chi_c^2 / theta^3 equals the
    Gaussian space-angle density theta / theta0^2 exp(-theta^2 / (2 theta0^2)), i.e. u^4 exp(-u^2/2) = 2 chi_c^2 /
    theta0^2 with u = theta / theta0 (Newton from u = 6; at least u = 2, the maximum of the left side). Where the
    right side exceeds that maximum (2 chi_c^2 / theta0^2 > 16 e^-2, no crossing): max(2 theta0, chi_c), so the
    expected number of single scatters above it (~ chi_c^2 / theta_min^2) stays at most 1 even where theta0 is tiny
    (chi_c < 2 theta0 wherever there is a crossing, so the threshold is continuous there)."""
    th0 = np.maximum(np.asarray(theta0, float), 1e-12)
    if k is not None:
        return k * th0
    r = np.maximum(np.asarray(chic2, float) / th0 ** 2, 1e-300)
    lr = np.log(2 * r)
    u = np.full(np.shape(r), 6.0)
    for _ in range(30):
        h = 4 * np.log(u) - 0.5 * u * u - lr
        d = 4 / u - u                                     # 0 at u = 2: no step there (it would be h / 0)
        u = np.maximum(u - np.divide(h, d, out=np.zeros_like(u), where=d < 0), 2.0)
    chi_c = np.sqrt(np.maximum(np.asarray(chic2, float), 0.0))
    return np.where(lr >= TAIL_LHS_MAX, np.maximum(2.0 * th0, chi_c), u * th0)


def single_scatter_tail(rng, chic2, theta_min, theta_n=None, theta_max=THETA_TAIL_MAX):
    """Projected angles [N, 2] of the single scatters above space angle theta_min (screened Rutherford tail).

    Rate per track dN/dtheta = 2 chi_c^2 / theta^3 F^2(theta), F^2 = (1 + theta^2 / theta_n^2)^-4 (theta_nuclear;
    None = no form factor, as for electrons), up to theta_max (scalar or [N]; ME_OVER_MMU for the electron part).
    Sampled by thinning: Poisson(chi_c^2 (1/theta_min^2 - 1/theta_max^2)) proposals from the bare 1/theta^3 spectrum,
    each kept with probability F^2 (exact for a Poisson process); uniform azimuth; the kept scatters of a track add.
    Zero where theta_min >= theta_max."""
    chic2 = np.asarray(chic2, float)
    n = len(chic2)
    out = np.zeros((n, 2))
    a = 1.0 / np.maximum(theta_min, 1e-12) ** 2
    b = np.broadcast_to(1.0 / np.asarray(theta_max, float) ** 2, (n,))
    lam = np.clip(chic2 * (a - b), 0, None)
    k = rng.poisson(lam)
    if not k.any():
        return out
    idx = np.repeat(np.arange(n), k)
    th = 1.0 / np.sqrt(a[idx] - rng.random(len(idx)) * (a[idx] - b[idx]))
    if theta_n is None:
        keep = np.ones(len(idx), bool)
    else:
        tn = np.broadcast_to(np.asarray(theta_n, float), (n,))[idx]
        keep = rng.random(len(idx)) < (1 + (th / tn) ** 2) ** -4
    idx, th = idx[keep], th[keep]
    ph = rng.random(len(idx)) * 2 * np.pi
    np.add.at(out, idx, np.c_[th * np.cos(ph), th * np.sin(ph)])
    return out


N_SLICES_MAX = 200
SLICE_FRAC = 0.05   # max fractional kinetic-energy loss per slice
TK_STOP = 1.0       # MeV: kinetic energy below which a muon is stopped (the remainder is deposited)
MAX_SLICES_PER_SLAB = 4   # slices for a muon with > 3x the energy the remaining slab takes (flat dE/dx regime)
LIN_LOSS_LIMIT = 0.01   # Geant4's linLossLimit: a slice losing more of T on dE/dx takes its mean from the range table


def mean_loss_rule(mat, p, step, dedx, corrections=False, charge=None):
    """Mean energy loss [MeV] over `step` [mm] by the continuous-loss rule of G4VEnergyLossProcess::AlongStepDoIt:
    dE/dx x step (dedx [MeV/mm] at the step's start, the full mean) while that is at most LIN_LOSS_LIMIT of the kinetic
    energy T, otherwise T - T(R(T) - step) from the CSDA table (range_table) of the muon's charge, the whole T when
    the step reaches the range. Geant4 applies the switch and the range inversion to the restricted loss and range
    and adds the deltas separately; here they apply to the full mean (slab_loss takes the deltas above the cut out at
    the slice-start rate), which gives the same total and differs in the split only at second order. dE/dx x step
    alone misses how dE/dx changes along the step: too little loss below minimum ionisation, where it rises as the
    muon slows, too much above. A charge of 0 takes the charge-even table (step_transport accepts only nonzero
    charges)."""
    p = np.asarray(p, float)
    step = np.asarray(step, float) * np.ones_like(p)
    tk = np.sqrt(p ** 2 + eloss.MMU ** 2) - eloss.MMU
    out = np.asarray(dedx, float) * step
    lng = out > LIN_LOSS_LIMIT * tk
    if lng.any():
        qs = np.zeros_like(p) if charge is None else np.sign(np.broadcast_to(np.asarray(charge, float), p.shape))
        for s in np.unique(qs[lng]):
            k = lng & (qs == s)
            tg, rg = range_table(mat, corrections, None if s == 0 else float(s))
            r = np.interp(tk[k], tg, rg) - step[k]
            out[k] = tk[k] - np.where(r > 0, np.interp(np.maximum(r, 0.0), rg, tg), 0.0)
    return out


def slab_loss(rng, mat, p, length, radiative=True, tcut=1e9, corrections=False, charge=None, range_mean=False):
    """Energy loss [MeV] through `length` [mm] of `mat`, integrated in slices so dE/dx follows the slowing muon.

    tcut [MeV] (default 1e9: no cut, the Urban sampler over the whole delta spectrum, the original behaviour and
    draws): the delta-electron cut. Below it each slice samples the restricted Urban loss; above it the delta rays of
    the slice are sampled one by one (eloss.sample_deltas: Poisson count, spin-1/2 spectrum up to T_max) and their
    energy leaves the muon, as Geant4 muIoni with a production cut. The slices are sized on the full mean dE/dx.

    radiative (default True, as Geant4): bremsstrahlung, pair production and photonuclear losses
    (muradiative.sample_loss) at the slab-entry energy, drawn after the ionisation slices; none below 1 GeV kinetic.
    radiative=False gives the ionisation-only loss (what the device slab samplers compute).

    corrections (default False here; step_transport turns them on, CORRECTIONS): the G4MuBetheBlochModel corrections
    of the mean dE/dx and the delta spectrum (eloss corrections=, mucorr); charge (None, scalar or per lane, units of
    e) for their charge-odd terms (None: left out).

    range_mean (default False, the original rule; the field transport turns it on, the straight one on request):
    each slice's mean loss by Geant4's continuous-loss rule on the full mean (mean_loss_rule: from the range table of
    the muon's charge, the charge-even one when charge is None, when dE/dx x slice exceeds LIN_LOSS_LIMIT of T),
    the delta rays above the cut at the slice-start rate and the
    restricted Urban loss around the rest of that mean (eloss.sample_loss mean=), so the slice's total mean is the
    rule's. Without it each slice's mean is dE/dx at the slice start x the slice.

    Each slice loses at most ~SLICE_FRAC of the current kinetic energy (mean); fluctuations are sampled per slice.
    Range-out follows the mean range (CSDA), not a single fluctuation: if a slice's sampled loss would exceed the
    remaining kinetic energy, that slice takes its mean loss instead (the large-loss tail of a slice is delta-ray
    energy that leaves the muon, not a reason to stop it); the muon stops only when its kinetic energy falls below
    TK_STOP. At SLICE_FRAC = 5 % a muon needs about 60-90 slices to range out, inside N_SLICES_MAX; beyond the cap the
    remainder is one mean step, limited to the remaining kinetic energy.
    """
    if not tcut > 0:
        raise ValueError("tcut must be positive [MeV]")
    cut = tcut < 1e9
    p = np.asarray(p, float).copy()
    q = None if charge is None else np.broadcast_to(np.asarray(charge, float), p.shape)
    tk0 = np.sqrt(p ** 2 + eloss.MMU ** 2) - eloss.MMU
    left = np.asarray(length, float).copy()
    lost = np.zeros_like(p)
    for _ in range(N_SLICES_MAX):
        go = (left > 0) & (tk0 - lost > TK_STOP)
        if not go.any():
            break
        tk = tk0[go] - lost[go]
        pg = np.sqrt(np.clip((tk + eloss.MMU) ** 2 - eloss.MMU ** 2, 1e-6, None))
        kw = dict(corrections=corrections, charge=None if q is None else q[go])
        dedx = eloss.dedx_restricted(mat, pg, 1e9, **kw)
        dedx_r = dedx if not cut else eloss.dedx_restricted(mat, pg, tcut, **kw)
        # slice by energy: SLICE_FRAC of the kinetic energy, but never finer than needed to cross what is left of the
        # slab in MAX_SLICES_PER_SLAB pieces when the muon has energy to spare (dE/dx is flat above ~1 GeV/c, so a
        # fast muon needs few slices; slow muons are still sliced at SLICE_FRAC down to the stop)
        need = dedx * left[go]
        coarse = tk > 3.0 * need
        step = np.where(coarse, left[go] / MAX_SLICES_PER_SLAB, SLICE_FRAC * tk / dedx)
        step = np.minimum(left[go], np.maximum(step, SLICE_FRAC * tk / dedx))
        last = np.flatnonzero(go)
        step = np.where(left[go] <= step * 1.0001, left[go], step)
        if range_mean:                                    # the rule's mean; the deltas above the cut keep theirs
            mean_r = (mean_loss_rule(mat, pg, step, dedx, corrections, None if q is None else q[go])
                      - (dedx - dedx_r) * step)
            dl = eloss.sample_loss(rng, mat, pg, step, tcut if cut else 1e9, mean=mean_r)
        else:
            mean_r = dedx_r * step
            dl = eloss.sample_loss(rng, mat, pg, step, tcut if cut else 1e9, **kw)
        dl = np.where(dl >= tk, mean_r, dl)               # tail sample beyond the remaining energy: mean instead
        if cut:                                           # delta rays above the cut, one by one
            idx, td = eloss.sample_deltas(rng, mat, pg, step, tcut, corrections=corrections)
            dl = dl + np.bincount(idx, td, minlength=len(pg))
        lost[last] += dl
        left[last] -= step
    rest = (left > 0) & (tk0 - lost > TK_STOP)   # still inside after N_SLICES_MAX: finish with one mean step
    if rest.any():
        tk = tk0[rest] - lost[rest]
        pg = np.sqrt(np.clip((tk + eloss.MMU) ** 2 - eloss.MMU ** 2, 1e-6, None))
        lost[rest] += eloss.dedx_restricted(mat, pg, 1e9, corrections=corrections,
                                            charge=None if q is None else q[rest]) * left[rest]
    if radiative:
        from . import muradiative
        lost = lost + np.where(tk0 - lost > TK_STOP, muradiative.sample_loss(rng, mat, p, length), 0.0)
    stopped = tk0 - lost <= TK_STOP
    return np.where(stopped, tk0, np.minimum(lost, tk0))


def piece_material(name):
    """The material of a world piece: the registered material of that name, else the one named by
    settings.FALLBACK_MATERIAL (an experiment's choice for materials it has no constants for, e.g. its concrete).
    With no fallback set, an unregistered name is an error."""
    mat = materials.BY_NAME.get(name)
    if mat is not None:
        return mat
    if settings.FALLBACK_MATERIAL is None:
        raise KeyError(f"material {name!r} is not registered (hepsimkernels.materials.register) and "
                       "hepsimkernels.settings.FALLBACK_MATERIAL is not set")
    return materials.BY_NAME[settings.FALLBACK_MATERIAL]


def world_loss(rng, o, d, p, world, band_edges_y, return_band_p=False, return_tail=False, return_band_len=False):
    """Material between o and the plane y = band_edges_y[-1] (tracks going down).

    band_edges_y: decreasing heights [mm]; the last is the plane. Returns (|p| at the plane, total x/X0, survived?,
    x/X0 per band, path distance from each band's centre to the plane); with return_band_p=True also the mean of the
    entry and exit |p| of each band [N, nbands] (for sliced scattering in msc_to_plane). Loss per material is integrated in slices
    (slab_loss); a material without constants takes settings.FALLBACK_MATERIAL (piece_material). The band lever arms let msc_to_plane place the
    scattering where it happens (material close above the plane scatters with a short arm, distant air with a long one).
    return_tail=True appends the single-scattering inputs per band: nuclear chi_c^2 [N, nbands] at the band's mean |p| and the
    chi_c^2-weighted form-factor angle theta_nuclear (msc_to_plane band_chic2, band_thn).
    return_band_len=True appends the path length in each band [N, nbands] (msc_to_plane band_len), after the tail outputs.
    Draw order: the materials of a band draw their slab losses in the order of the column's dict (sorted names for a
    PieceSet or BandedWorld band, first appearance for a plain piece list), unless the world carries mat_order: one list
    of material names per band (len(mat_order) == number of bands, else ValueError; None = the default). Named materials
    draw first, in that order, a repeated name once; materials of the band not named draw after them in the column's
    order; a material whose column is zero for every track draws nothing. first_appearance_order(pieces, band_edges_y)
    gives the piece-list order, so a BandedWorld carrying it draws as the plain piece list does for a seed.
    """
    edges = np.asarray(band_edges_y, float)
    y_plane = edges[-1]
    L = (o[:, 1] - y_plane) / -d[:, 1]
    nb = len(edges) - 1
    band_xx0 = np.zeros((len(p), nb))
    band_h = np.zeros((len(p), nb))
    loss = np.zeros(len(p))
    band_p = np.zeros((len(p), nb))
    band_chic2 = np.zeros((len(p), nb))
    band_thw = np.zeros((len(p), nb))
    band_len = np.zeros((len(p), nb))
    x0_air = eloss.radiation_length_mm(materials.AIR)
    mat_order = getattr(world, "mat_order", None)
    if mat_order is not None and len(mat_order) != nb:
        raise ValueError(f"world.mat_order has {len(mat_order)} bands, band_edges_y gives {nb}")
    for k in range(nb):
        y_top, y_bot = edges[k], edges[k + 1]
        loss_in = loss.copy()
        s_top = np.clip((o[:, 1] - y_top) / -d[:, 1], 0, L)
        s_bot = np.clip((o[:, 1] - y_bot) / -d[:, 1], 0, L)
        seg = s_bot - s_top
        if not (seg > 0).any():
            continue
        band_pieces = world.band(k) if hasattr(world, "band") else [q for q in world if q[3][1] >= y_bot and q[2][1] <= y_top]
        act = np.flatnonzero(seg > 0)
        col = {} if not len(band_pieces) else {
            m: np.bincount(act, weights=v, minlength=len(p))
            for m, v in world_mod.column(band_pieces, (o + d * s_top[:, None])[act], d[act], seg[act]).items()}
        solid = np.zeros(len(p))
        cols = []
        order = list(col)
        if mat_order is not None:
            named = list(dict.fromkeys(m for m in mat_order[k] if m in col))
            order = named + [m for m in col if m not in named]
        for name, c in ((m, col[m]) for m in order):
            if not c.any():
                continue
            mat = piece_material(name)
            hit = np.flatnonzero(c > 0)
            loss[hit] += slab_loss(rng, mat, _p_after(p[hit], loss[hit]), c[hit])
            band_xx0[:, k] += c / eloss.radiation_length_mm(mat)
            solid += c
            cols.append((mat, c))
        air = np.clip(seg - solid, 0, None)
        loss += eloss.dedx_restricted(materials.AIR, np.maximum(_p_after(p, loss), 1.0), 1e9) * air
        band_xx0[:, k] += air / x0_air
        band_h[:, k] = L - 0.5 * (s_top + s_bot)
        band_len[:, k] = seg
        band_p[:, k] = 0.5 * (_p_after(p, loss_in) + _p_after(p, loss))
        if return_tail:
            pm = np.maximum(band_p[:, k], 1.0)
            for mat, c in cols + [(materials.AIR, air)]:
                x2 = chi_c2(mat, c, pm, electrons=False)
                band_chic2[:, k] += x2
                band_thw[:, k] += x2 * theta_nuclear(mat, pm)
    tk = np.sqrt(p ** 2 + eloss.MMU ** 2) - eloss.MMU - loss
    p_plane = _p_after(p, loss)
    out = (p_plane, band_xx0.sum(1), tk > 0.5, band_xx0, band_h)
    if return_band_p:
        out += (band_p,)
    if return_tail:
        out += (band_chic2, np.where(band_chic2 > 0, band_thw / np.maximum(band_chic2, 1e-300), 1.0))
    if return_band_len:
        out += (band_len,)
    return out


def _p_after(p, loss):
    """|p| after losing kinetic energy `loss` (MeV), floored at 0."""
    tk = np.sqrt(p ** 2 + eloss.MMU ** 2) - eloss.MMU - loss
    return np.sqrt(np.clip((np.maximum(tk, 0) + eloss.MMU) ** 2 - eloss.MMU ** 2, 0, None))


def first_appearance_order(pieces, band_edges_y):
    """Per band of world_loss (band_edges_y decreasing), the band's material names in order of first appearance in the
    piece list: the draw order of world_loss on the plain list, to set as BandedWorld.mat_order for the same draws."""
    edges = np.asarray(band_edges_y, float)
    return [list(dict.fromkeys(q[0] for q in pieces if q[3][1] >= edges[k + 1] and q[2][1] <= edges[k]))
            for k in range(len(edges) - 1)]


class BandedWorld:
    """World pieces pre-split into the height bands of world_loss, each band packed as a world.PieceSet.

    A band draws its materials in sorted-name order in world_loss; set mat_order = first_appearance_order(pieces,
    band_edges_y) to draw as the plain piece list does (same output for a seed).
    """

    def __init__(self, pieces, band_edges_y, cell=500.0):
        self._pieces, self._cell = pieces, cell
        self.edges = np.asarray(band_edges_y, float)
        self.bands = [world_mod.PieceSet([q for q in pieces if q[3][1] >= self.edges[k + 1] and q[2][1] <= self.edges[k]])
                      .build_grid(cell) for k in range(len(self.edges) - 1)]

    def band(self, k):
        return self.bands[k]

    def pieces(self):
        """All pieces as one PieceSet (for whole-column queries outside the band loop)."""
        if not hasattr(self, "_all"):
            self._all = world_mod.PieceSet(self._pieces).build_grid(self._cell)
        return self._all


# ---------------------------------------------------------------------------------------------------------------------
# Stepping transport through a world of materials (first written for the mu2e-fastsim CRV design figures of merit,
# crvfastsim.design.below.transport_replicas): fixed path steps, straggled loss per material, range-out with a
# straggled CSDA range, and Highland scattering of each step's material applied at its x/X0 centroid.

RANGE_STRAGGLE = 0.033   # muon range straggling sigma_R / R (Bohr: ~1.1 % for protons x sqrt(m_p / m_mu))
RANGE_NEAR = 0.3         # mean loss above this fraction of the kinetic energy: straggle the range, not the energy
_RANGE_TABLES = {}


def range_table(mat, corrections=False, charge=None):
    """(T [MeV], CSDA range [mm]) of a muon in `mat` from the full mean restricted dE/dx (cached per material name,
    corrections and charge; with corrections the G4MuBetheBlochModel corrections, mucorr: charge None the charge-even
    terms only, a table that serves both charges; charge -1 or +1 with the charge-odd terms of that sign, as Geant4's
    tables per particle).

    Bethe is not valid below ~1 MeV (it turns negative near 1 MeV/c): the table starts at 15 MeV/c with the residual
    range there T0 / (2 dE/dx(T0)) (dE/dx keeps rising below), and R is linear to 0 at T = 0."""
    q = None if charge is None or not corrections else float(np.sign(charge))
    key = (getattr(mat, "name", id(mat)), bool(corrections), q)
    if key not in _RANGE_TABLES:
        pg = np.geomspace(15.0, 1e6, 4000)
        tg = np.sqrt(pg ** 2 + eloss.MMU ** 2) - eloss.MMU
        inv = 1.0 / eloss.dedx_restricted(mat, pg, 1e9, corrections=bool(corrections), charge=q)
        rg = 0.5 * tg[0] * inv[0] + np.r_[0.0, np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(tg))]
        _RANGE_TABLES[key] = (np.r_[0.0, tg], np.r_[0.0, rg])
    return _RANGE_TABLES[key]


def csda_range(mat, p, corrections=False):
    """CSDA range [mm] in `mat` of a muon of momentum p [MeV/c] (corrections: as range_table)."""
    tg, rg = range_table(mat, corrections)
    return np.interp(np.sqrt(np.asarray(p, float) ** 2 + eloss.MMU ** 2) - eloss.MMU, tg, rg)


def range_loss(mat, p, length, g=None, corrections=False):
    """Mean kinetic-energy loss [MeV] over `length` [mm] from the CSDA range: T(R(T) - length), the whole kinetic
    energy when the muon ranges out inside. With g (standard normals) the range is straggled, R (1 + RANGE_STRAGGLE g).
    corrections: as range_table."""
    tg, rg = range_table(mat, corrections)
    tin = np.sqrt(np.asarray(p, float) ** 2 + eloss.MMU ** 2) - eloss.MMU
    r0 = np.interp(tin, tg, rg)
    if g is not None:
        r0 = r0 * np.maximum(1 + RANGE_STRAGGLE * g, 0.0)
    rout = r0 - np.asarray(length, float)
    return tin - np.where(rout > 0, np.interp(rout, rg, tg), 0.0)


def msc_sample(rng, var, e1, e2):
    """Correlated (angle, displacement) [n, 2] in two transverse planes for scattering of variance var [rad^2] spread
    along a segment with E[lever] = e1 and E[lever^2] = e2 (lever = distance from the scattering point to the segment
    end): theta ~ N(0, var), y = theta e1 + N(0, var (e2 - e1^2)) (the PDG slab case is e1 = L/2, e2 = L^2/3)."""
    z_t = rng.standard_normal((len(var), 2))
    z_y = rng.standard_normal((len(var), 2))
    a = np.sqrt(np.maximum(var, 0.0))
    dth = z_t * a[:, None]
    dy = dth * e1[:, None] + z_y * (a * np.sqrt(np.maximum(e2 - e1 ** 2, 0.0)))[:, None]
    return dth, dy


def kick(pos, d, dth, dy):
    """Turn direction d by the plane angles dth and displace pos by dy, in two planes perpendicular to d."""
    ref = np.where(np.abs(d[:, [0]]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 0, 1.0]]))
    u = np.cross(d, ref)
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(d, u)
    dn = d + u * np.tan(dth[:, [0]]) + v * np.tan(dth[:, [1]])
    return pos + u * dy[:, [0]] + v * dy[:, [1]], dn / np.linalg.norm(dn, axis=1)[:, None]


def box_exit(o, d, lo, hi):
    """Path parameter where each line leaves the box [lo, hi] (0 when it starts outside going away)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ta, tb = (lo - o) / d, (hi - o) / d
    t = np.nan_to_num(np.maximum(ta, tb), nan=np.inf, posinf=np.inf, neginf=-np.inf).min(1)
    return np.clip(t, 0.0, None)


def line_material(column, mats, o, d, p, t):
    """Material met along o + s d, s in [0, t]: (sum of path / CSDA range at |p|, plane-projected Highland angle,
    Highland lateral displacement [mm] at s = t). column(o, d, t) -> {name: (L, int s ds, int s^2 ds)} (a
    world.PieceSet's column(..., moments=True)); mats: {name: Material}. The column is taken along the reversed line
    from the end point, so its second moment is the lever term int (t - s)^2 ds directly (expanding it about the start,
    t^2 L - 2 t m1 + m2, cancels catastrophically in float32 for material near the end of a long line)."""
    o, d, t = np.asarray(o, float), np.asarray(d, float), np.asarray(t, float)
    col = column(o + d * t[:, None], -d, t)
    n = len(np.asarray(p))
    f, X, lev2 = np.zeros(n), np.zeros(n), np.zeros(n)
    for m, (L, _, m2) in col.items():
        x0 = eloss.radiation_length_mm(mats[m])
        f += L / csda_range(mats[m], p)
        X += L / x0
        lev2 += m2 / x0
    var = highland_var_increment(p, 0.0, X)
    return f, np.sqrt(var), np.sqrt(var * np.where(X > 0, np.maximum(lev2, 0.0) / np.maximum(X, 1e-30), 0.0))


SUBSTEP = 10.0           # mm: default substep (helix arc) of step_transport in a field
EXIT_BISECTIONS = 40     # bisections of a substep's box exit (the substep / 2^40: ~1e-11 mm at 10 mm)
STOP_P_FRACTION = 0.25   # a substep that ends in a range-out bends with the log mean of p_in and this x p_in
DELTA_CUT = 1.0          # MeV: default delta-electron cut of step_transport in a field (Geant4's 0.7 mm range cut is
                         # 0.95 MeV in iron, 0.28 MeV in plastic scintillator; the sum of the restricted loss and the
                         # deltas does not depend on the cut)
CORRECTIONS = True       # step_transport / StepTransport default: the G4MuBetheBlochModel dE/dx corrections (mucorr)


def delta_cuts(delta_cut, names):
    """{material name: delta cut [MeV]} from step_transport's delta_cut: None (DELTA_CUT for every material), a
    number (every material; inf or >= 1e9 = no cut, the Urban sampler over the whole spectrum) or a dict
    {name: MeV} (DELTA_CUT for a name it lacks)."""
    if delta_cut is None:
        cuts = {m: DELTA_CUT for m in names}
    elif isinstance(delta_cut, dict):
        cuts = {m: float(delta_cut.get(m, DELTA_CUT)) for m in names}
    else:
        cuts = {m: float(delta_cut) for m in names}
    for m, c in cuts.items():
        if not c > 0:
            raise ValueError(f"delta cut of {m} must be positive [MeV]")
    return {m: min(c, 1e9) for m, c in cuts.items()}


def tail_constants(mat):
    """(K, C) of the nuclear single-scattering tail of `mat`: chi_c^2 = K length / (p beta)^2 (chi_c2 with
    electrons=False) and theta_n = C / p (theta_nuclear)."""
    return float(chi_c2(mat, 1.0, 1e9, electrons=False)) * 1e18, float(theta_nuclear(mat, 1.0))


def step_transport(rng, column, mats, o, d, p, lo, hi, step=500.0, max_iter=400, radiative=True, field=None,
                   charge=None, substep=SUBSTEP, ambient=materials.AIR, return_end=False, delta_cut=None, tail=None,
                   displacement=None, corrections=None, msc_width=None, range_mean=None, unfinished="raise"):
    """Transport of tracks from o along d with |p| p through the material of `column` until they leave the box
    [lo, hi] or range out; straight lines (field=None) or helices in a magnetic field.

    field=None: the material-only straight-line transport (_step_transport_straight, the code path and output of
    hep-simkernels before the field option; `charge`, `substep` and `ambient` do not apply there and must keep their
    defaults). field (a constant B vector [T], a callable B(x) or a field object such as field.FieldBank or
    field.UniformRegions): _step_transport_field, which needs `charge` (scalar or (N,), units of e) and steps in helix
    arcs of at most `substep` mm with the loss, scattering and radiative loss of each arc's material applied at the
    arc's momentum; `ambient` is the material of the path not in `column` (default air, None = vacuum).
    delta_cut (delta_cuts: a number or {material: MeV}): restricted Urban loss below the cut and single delta rays
    above it (slab_loss tcut). None is DELTA_CUT in a field; on straight lines None keeps the Urban sampler over the
    whole delta spectrum (the straight transport's output for a seed unchanged) and a cut is an option. tail (field only; None = True): the nuclear
    single-scattering tail above the Gaussian core of each arc (single_scatter_tail). displacement (field only; None =
    True): the lateral displacement of each arc's scattering (msc_sample's dy and the tail's lever), as Geant4 with
    G4EmParameters::SetMuHadLateralDisplacement(true) (as Mu2e Offline's Mu2eG4 prolog.fcl sets it); False keeps the
    end point on the helix and applies the angle only, as Geant4's default muon EM physics (QGSP_BERT, FTFP_BERT:
    displacement off). msc_width (field only; None = "mixed"): the scattering of each arc, "mixed" (a Gaussian core
    and single scatters split per arc, under the screened Rutherford law with the screening, exponential nuclear form
    factor, spin, Mott and recoil terms of Geant4's G4WentzelOKandVIxSection: mixed_core_var, wentzel_tail; tail=False
    keeps only the core), "lynch_dahl" (Lynch-Dahl on the chi_c^2 and screening angle summed along the track:
    lynch_dahl_theta0_sq) or "highland" (Highland with the log term on the cumulative x/X0;
    highland_var_increment). In a field every arc ends on the first material boundary along its chord
    (BOUNDARY_ARCS), as Geant4's steps end on volume boundaries, and is then at most range_step_limit of the residual
    range in the material where it starts (start_range; RANGE_STEP, Geant4's muon step function), so the state at a
    material boundary near the end of the range is resolved.
    corrections (both paths; None = CORRECTIONS, on): the G4MuBetheBlochModel corrections of muIoni (shell, Barkas,
    Bloch, Mott, the Kokoulin radiative correction; mucorr) in every material's dE/dx, delta spectrum, range table and
    the air / ambient loss, also in the straight transport (field=None), whose default output therefore differs from
    the transport before the corrections; in a field with each track's charge (charge-odd Barkas and Mott terms),
    including the range table of each slice's mean (mean_loss_rule), while the arc range limit and the range-out stop
    point use the charge-even table. False gives the loss model before the corrections (the same output for a seed
    as before them).
    range_mean (None = on in a field, off on straight lines): each slice of slab_loss takes its mean loss by Geant4's
    continuous-loss rule (mean_loss_rule; slab_loss range_mean). The field transport always uses it (False is an
    error there); on straight lines (field=None) True turns it on, with the charge-even range table of the
    corrections setting, and the default keeps the straight transport's output for a seed unchanged. On straight lines
    the rule is not validated: field-free Geant4 (validation/g4straightslab) fails with it as without it.

    unfinished: what happens to tracks still inside the box after max_iter steps (max_iter x ceil(step / substep)
    arcs in a field). "raise" (default): RuntimeError, nothing returned. "return": they stop where they are (not
    stopped, their last segment ends there) and a last output, unfinished [N] bool, marks them; the caller decides
    (for example drops and counts them), so one track cannot abort a batch. The device twin
    (transport_jax.StepTransport) raises in either case.

    Returns segments (track [s], start [s, 3], direction [s, 3], length [s], |p| at start [s], path offset [s]) in
    order per track, and per track: path length travelled, |p| at the end, stopped (ranged out inside the box); with
    return_end=True also the end position [N, 3] and unit direction [N, 3] of each track (the stop point, the point
    where it left the box, or where an unfinished track was left); with unfinished="return" then unfinished [N]."""
    if unfinished not in ("raise", "return"):
        raise ValueError(f"step_transport: unfinished must be 'raise' or 'return', not {unfinished!r}")
    corr = CORRECTIONS if corrections is None else bool(corrections)
    if field is None:
        if (charge is not None or substep != SUBSTEP or ambient is not materials.AIR
                or tail is not None or displacement is not None or msc_width is not None):
            raise ValueError("step_transport: charge, substep, ambient, tail, displacement and msc_width apply only "
                             "with a field")
        out = _step_transport_straight(rng, column, mats, o, d, p, lo, hi, step, max_iter, radiative, corr,
                                       bool(range_mean), None if delta_cut is None else delta_cuts(delta_cut, mats))
        out, unf = out[:4], out[4]
        if return_end:
            out = out + _segment_ends(out[0], len(o), o, d)
        if unf.any() and unfinished == "raise":
            raise RuntimeError(f"step_transport: tracks still inside the box after {max_iter} steps")
        return out + (unf,) if unfinished == "return" else out
    if range_mean is not None and not range_mean:
        raise ValueError("step_transport: the field transport always takes each slice's mean by Geant4's rule "
                         "(range_mean)")
    out = _step_transport_field(rng, column, mats, o, d, p, lo, hi, step, max_iter, radiative, field, charge,
                                substep, ambient, return_end, delta_cuts(delta_cut, mats),
                                True if tail is None else bool(tail),
                                True if displacement is None else bool(displacement), corr, _msc_width(msc_width))
    out, unf = out[:-1], out[-1]
    if unf.any() and unfinished == "raise":
        raise RuntimeError(f"step_transport: tracks still inside the box after {max_iter} steps")
    return out + (unf,) if unfinished == "return" else out


def _segment_ends(seg, n, o, d):
    """(end position, unit direction) of each track from its last straight segment (start + direction x length);
    a track without segments keeps its start."""
    end, dirn = np.array(o, float), np.array(d, float)
    if len(seg[0]):
        last = np.r_[seg[0][1:] != seg[0][:-1], True]
        k = seg[0][last]
        end[k] = seg[1][last] + seg[2][last] * seg[3][last][:, None]
        dirn[k] = seg[2][last]
    return end, dirn


def _step_transport_straight(rng, column, mats, o, d, p, lo, hi, step=500.0, max_iter=400, radiative=True,
                             corrections=False, range_mean=False, cuts=None):
    """Material-only transport of tracks from o along d with |p| p until they leave the box [lo, hi] or range out.

    column(o, d, t) -> {name: (L, int s ds, int s^2 ds)} gives the material of each segment o + s d, s in [0, t]
    (world.PieceSet.column(..., moments=True), or any world with that interface); mats: {name: Material}. Per step of
    at most `step` mm: straggled loss per material (slab_loss, materials in name order); near the end of the range
    (mean loss above RANGE_NEAR of the kinetic energy) the CSDA range straggled by RANGE_STRAGGLE instead; a muon
    whose loss reaches its kinetic energy stops at the straggled range past the material's entry (exact for one
    interval per step). Highland scattering of the step's material (cumulative x/X0 for the log term,
    highland_var_increment, at sqrt(p_in p_out)) is applied at its x/X0 centroid: angle plus the displacement spread
    about the centroid, then the rest of the step is crossed on the turned line. Air (path not in `column`) gives the
    mean loss at the starting |p| and no scattering. range_mean: slab_loss's (Geant4's mean rule per slice, on the
    charge-even range table). cuts: {material name: delta cut [MeV]} (slab_loss tcut; None: no cut).

    Returns segments (track [s], start [s, 3], direction [s, 3], length [s], |p| at start [s], path offset [s]) in
    order per track, and per track: path length travelled, |p| at the end, stopped (ranged out inside the box),
    unfinished (still inside after max_iter steps: their last segment ends where they are; step_transport decides)."""
    n = len(o)
    unf = np.zeros(n, bool)
    pos, dirn = np.array(o, float), np.array(d, float)
    pc = np.array(p, float)
    dist, xcum = np.zeros(n), np.zeros(n)
    stopped = np.zeros(n, bool)
    x0 = {m: eloss.radiation_length_mm(v) for m, v in mats.items()}
    dedx_air = eloss.dedx_restricted(materials.AIR, np.maximum(pc, 1.0), 1e9, corrections=corrections)
    seg_start, seg_dist, seg_p = pos.copy(), np.zeros(n), pc.copy()     # current open segment of each track
    rows = []
    active = np.flatnonzero(pc > 1.0)
    for _ in range(max_iter):
        if not len(active):
            break
        a = active
        rem = box_exit(pos[a], dirn[a], lo, hi)
        go = rem > 1e-6
        a, rem = a[go], rem[go]
        if not len(a):
            break
        L = np.minimum(rem, step)
        col = column(pos[a], dirn[a], L)
        xs, s1, s2, solid = np.zeros(len(a)), np.zeros(len(a)), np.zeros(len(a)), np.zeros(len(a))
        p_in = pc[a].copy()
        live = np.ones(len(a), bool)
        stop_at = np.full(len(a), np.inf)
        for m in sorted(col):
            ln, m1, m2 = col[m]
            hit = np.flatnonzero((ln > 0) & live)
            if not len(hit):
                continue
            q = a[hit]
            tk0 = np.sqrt(pc[q] ** 2 + eloss.MMU ** 2) - eloss.MMU
            mat = mats[m]
            loss = slab_loss(rng, mat, pc[q], ln[hit], radiative=radiative, corrections=corrections,
                             range_mean=range_mean, tcut=1e9 if cuts is None else cuts[m])
            rl = range_loss(mat, pc[q], ln[hit], corrections=corrections)
            near = np.flatnonzero(rl > RANGE_NEAR * tk0)
            g = np.zeros(len(q))
            if len(near):
                g[near] = rng.standard_normal(len(near))
                loss[near] = range_loss(mat, pc[q[near]], ln[hit][near], g[near], corrections=corrections)
            out = loss >= tk0
            if out.any():                                   # ranged out: stop at the (straggled) range past the
                h = hit[out]                                # material's entry
                r = csda_range(mat, pc[q[out]], corrections) * np.maximum(1 + RANGE_STRAGGLE * g[out], 0.0)
                entry = np.maximum(m1[h] / ln[h] - ln[h] / 2, 0.0)
                stop_at[h] = np.minimum(stop_at[h], entry + np.clip(r, 0.0, ln[h]))
                live[h] = False
            pc[q] = _p_after(pc[q], loss)
            if out.any():
                pc[a[h]] = 0.0
            xs += ln / x0[m]
            s1 += m1 / x0[m]
            s2 += m2 / x0[m]
            solid += ln
        air = np.clip(L - solid, 0.0, None)
        pc[a[live]] = _p_after(pc[a[live]], dedx_air[a[live]] * air[live])
        dead = np.flatnonzero(~live)                        # ranged out in this step: close the segment there
        if len(dead):
            q = a[dead]
            sl = np.minimum(stop_at[dead], L[dead])
            rows.append((q, seg_start[q].copy(), dirn[q].copy(), (dist[q] - seg_dist[q]) + sl, seg_p[q].copy(),
                         seg_dist[q].copy()))
            dist[q] += sl
            stopped[q] = True
        keep = np.flatnonzero(live)
        a, L, xs, s1, s2, p_in = a[keep], L[keep], xs[keep], s1[keep], s2[keep], p_in[keep]
        sc = xs > 0
        q = a[~sc]                                          # no material in the step: the segment stays open
        pos[q] += dirn[q] * L[~sc][:, None]
        dist[q] += L[~sc]
        q = a[sc]                                           # material: kink at its x/X0 centroid
        if len(q):
            c1, c2 = s1[sc] / xs[sc], s2[sc] / xs[sc]
            var = highland_var_increment(np.sqrt(p_in[sc] * np.maximum(pc[q], 1.0)), xcum[q], xcum[q] + xs[sc])
            dth, dy = msc_sample(rng, var, np.zeros(len(q)), np.maximum(c2 - c1 ** 2, 0.0))
            xcum[q] += xs[sc]
            kink = pos[q] + dirn[q] * c1[:, None]
            rows.append((q, seg_start[q].copy(), dirn[q].copy(), (dist[q] - seg_dist[q]) + c1, seg_p[q].copy(),
                         seg_dist[q].copy()))
            dist[q] += c1
            pos[q], dirn[q] = kick(kink, dirn[q], dth, dy)
            seg_start[q], seg_dist[q], seg_p[q] = pos[q].copy(), dist[q].copy(), pc[q].copy()
            rest = L[sc] - c1                               # the material after the centroid is already charged
            pos[q] += dirn[q] * rest[:, None]
            dist[q] += rest
        active = a[pc[a] > 1.0]
    else:                                                   # a track that left on the last allowed step is done
        if len(active):
            unf[active[box_exit(pos[active], dirn[active], lo, hi) > 1e-6]] = True
    u = np.flatnonzero(unf & (dist > seg_dist))             # still inside: the open segment ends where they are
                                                            # (no zero-length one, as in a field, e.g. max_iter=0)
    if len(u):
        rows.append((u, seg_start[u].copy(), dirn[u].copy(), dist[u] - seg_dist[u], seg_p[u].copy(),
                     seg_dist[u].copy()))
    op = np.flatnonzero(~stopped & ~unf)                    # open segments of the tracks that left: to the box exit
    if len(op):
        rows.append((op, seg_start[op].copy(), dirn[op].copy(), (dist[op] - seg_dist[op]) +
                     box_exit(pos[op], dirn[op], lo, hi), seg_p[op].copy(), seg_dist[op].copy()))
    rep = np.concatenate([r[0] for r in rows]) if rows else np.zeros(0, np.int64)
    rank = np.concatenate([np.full(len(r[0]), i) for i, r in enumerate(rows)]) if rows else np.zeros(0, np.int64)
    out = [np.concatenate([r[j] for r in rows]) if rows else np.zeros((0, 3) if j in (1, 2) else 0) for j in range(6)]
    order = np.lexsort((rank, rep))
    return tuple(v[order] for v in out), dist, pc, stopped, unf


def _log_mean(a, b):
    """Logarithmic mean of a, b > 0: over a substep in which |p| falls linearly in path from a to b, int ds / p =
    s / log_mean(a, b), so a helix of that |p| has the substep's bending. (a - b) / log1p((a - b) / b), accurate for
    close a and b (in float32 too); a where they are equal."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    dd = a - b
    same = dd == 0
    return np.where(same, a, dd / np.where(same, 1.0, np.log1p(dd / b)))


def _outside(x, lo, hi):
    return np.any((x < lo) | (x > hi), axis=1)


def _exit_path(x, u, p, q, B, h, lo, hi):
    """Path in (0, h] at which the helix through (x, u) in the uniform field B leaves the closed box [lo, hi]:
    EXIT_BISECTIONS bisections of the inside test between s = 0 and s = h (assumed outside); the upper bracket."""
    a, b = np.zeros(len(x)), np.array(h, float)
    for _ in range(EXIT_BISECTIONS):
        m = 0.5 * (a + b)
        out = _outside(ehelix.helix(x, u, p, q, B, m)[0], lo, hi)
        b, a = np.where(out, m, b), np.where(out, a, m)
    return b


def _onto_exit_face(x_out, x, u, lo, hi):
    """Slide x along u onto the box face that x_out (just outside) crossed: (x on the face, path added); unchanged
    where u no longer points out through that face."""
    k = np.arange(len(x))
    viol = np.maximum(lo - x_out, x_out - hi)
    ax = np.argmax(viol, axis=1)
    up = x_out[k, ax] > hi[ax]
    face = np.where(up, hi[ax], lo[ax])
    ua = u[k, ax]
    ok = np.where(up, ua > 0, ua < 0)
    t = np.where(ok, (face - x[k, ax]) / np.where(ok, ua, 1.0), 0.0)
    return x + u * t[:, None], t


def _charges(charge, n):
    if charge is None:
        raise ValueError("step_transport: a field needs the charge of each track (charge=, units of e)")
    try:
        q = np.broadcast_to(np.asarray(charge, dtype=float), (n,)).copy()
    except ValueError:
        raise ValueError(f"charge must be scalar or shape ({n},)") from None
    if not np.all(np.isfinite(q)):
        raise ValueError("charge must be finite")
    if np.any(q == 0):
        raise ValueError("charge must be nonzero (units of e)")
    return q


def _step_transport_field(rng, column, mats, o, d, p, lo, hi, step, max_iter, radiative, field, charge, substep,
                          ambient, return_end, cuts, tail, displacement=True, corrections=False,
                          msc_width="lynch_dahl"):
    """step_transport in a magnetic field (NumPy reference of transport_jax.StepTransport(field=...)).

    Each iteration moves every live track along one helix arc of path h = min(substep, step, range_step_limit of the
    shortest CSDA range at the entry |p| over `mats`: short arcs near the end of the range), cut to end on the first
    material boundary along its chord (BOUNDARY_ARCS: first_boundary from the column's moments, the arc shortened in
    proportion and its column taken again; up to BOUNDARY_ITER passes where a material is not one stretch)
    (ehelix.helix, in the field at the arc's midpoint for a position-dependent field, as ehelix.propagate: exact in a
    uniform region, second order in the field gradient otherwise; an arc that crosses a region boundary takes its midpoint's field):
      1. the arc with the entry |p|; an arc that leaves the box is cut where it does (EXIT_BISECTIONS bisections);
      2. the material along the arc's chord (`column`; the chord is shorter than the arc by (k h)^2 / 24, k the
         curvature): straggled loss per material in name order with the range-out rules of the straight transport
         (slab_loss at the material's delta cut with Geant4's mean rule per slice, range_mean; the straggled CSDA
         range above RANGE_NEAR, a stop at the straggled range past the material's entry); `ambient` (None = vacuum) gives the mean loss of the rest of the chord at the current |p|, no
         scattering;
      3. the arc again with the log mean of the entry and exit |p| (_log_mean: the bending of a linear fall of |p|
         along the arc), cut at the stop point for a range-out (bending with the log mean of p_in and
         STOP_P_FRACTION p_in) or at the box exit;
      4. multiple scattering of the arc's material at sqrt(p_in p_out), applied at the arc's end as an angle and the
         displacement of a scatter at the material's x/X0 centroid (its lever to the end and the spread about it,
         msc_sample). msc_width "mixed": the mixed scheme of Geant4's WentzelVI and Coulomb scattering on the arc
         alone, a Gaussian core of the collisions below theta_c (mixed_core_var, MIXED_TAIL_N single scatters
         expected above theta_c per arc) and, with tail, the single scatters above it (wentzel_tail); "lynch_dahl":
         the increase of the track's cumulative Lynch-Dahl width over the arc (lynch_dahl_theta0_sq of the chi_c^2
         and chi_c^2 ln chi_a^2 summed along the track); "highland": Highland on the cumulative x/X0. For the two
         cumulative widths, with tail, the nuclear single scatters of the arc's material (single_scatter_tail,
         form-factor angle the chi_c^2-weighted theta_nuclear) above the angle where the tail of the cumulative
         chi_c^2 crosses the cumulative Gaussian core (tail_threshold). The single scatters add to the angle with the
         same lever as the core; a track that left the box is slid back onto the face it crossed.
    A track whose |p| falls to 1 MeV/c without a range-out (ambient loss) stops where it is. Tracks still inside
    after max_iter x ceil(step / h) arcs are marked in a last output, unfinished (step_transport decides).

    One segment per arc: the arc's start, the unit direction of its chord, its path length (not the chord's) and the
    |p| at its start; path offsets are path lengths. Random draws per arc, in order: the slab losses of the
    materials (name order) with their range-straggling normals, then msc_sample for the tracks with material, then
    the tail."""
    n = len(o)
    q = _charges(charge, n)
    if not (np.isfinite(substep) and substep > 0):
        raise ValueError("substep must be finite and positive [mm]")
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    h_sub = min(float(substep), float(step))
    pos, dirn = np.array(o, float), np.array(d, float)
    pc = np.array(p, float)
    dist, xcum, vcum, ccum = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    ld = msc_width == "lynch_dahl"
    mixed = msc_width == "mixed"
    if ld:
        _, ld_k, ld_a, ld_b = lynch_dahl_elements(mats)
        lcum, lsum = np.zeros(n), np.zeros(n)
    if mixed:
        wv = wentzel_elements(mats)
    stopped = np.zeros(n, bool)
    x0 = {m: eloss.radiation_length_mm(v) for m, v in mats.items()}
    tk_c = {m: tail_constants(v) for m, v in mats.items()}
    varying = callable(field)
    cap = int(max_iter) * int(np.ceil(float(step) / h_sub))
    rows = []
    unf = np.zeros(n, bool)
    active = np.flatnonzero(pc > 1.0)
    for _ in range(cap):
        if not len(active):
            break
        a = active
        x, u, pin, qa = pos[a], dirn[a], pc[a].copy(), q[a]
        h = np.full(len(a), h_sub)
        B = ehelix.field_at(field, x)
        if varying:
            B = ehelix.field_at(field, ehelix.helix(x, u, pin, qa, B, 0.5 * h)[0])
        xe = ehelix.helix(x, u, pin, qa, B, h)[0]
        out = _outside(xe, lo, hi)
        if out.any():
            h[out] = _exit_path(x[out], u[out], pin[out], qa[out], B[out], h[out], lo, hi)
            xe[out] = ehelix.helix(x[out], u[out], pin[out], qa[out], B[out], h[out])[0]
        ch = xe - x
        cl = np.linalg.norm(ch, axis=1)
        cd = np.where(cl[:, None] > 0, ch / np.where(cl > 0, cl, 1.0)[:, None], u)
        col = column(x, cd, cl)
        if BOUNDARY_ARCS and mats:                          # end the arc on the first material boundary
            todo = np.ones(len(a), bool)
            for _ in range(BOUNDARY_ITER):
                names = sorted(col)
                if not names:
                    break
                b, exact = first_boundary(*(np.stack([col[m][j] for m in names], axis=1) for j in range(3)), cl,
                                          BOUNDARY_EPS + 8 * np.finfo(float).eps * np.abs(x).max(axis=1))
                cut = np.flatnonzero(todo & np.isfinite(b) & (b < cl))
                if not len(cut):
                    break
                h[cut] *= b[cut] / cl[cut]
                xe[cut] = ehelix.helix(x[cut], u[cut], pin[cut], qa[cut], B[cut], h[cut])[0]
                out[cut] = _outside(xe[cut], lo, hi)
                ch = xe - x
                cl = np.linalg.norm(ch, axis=1)
                cd = np.where(cl[:, None] > 0, ch / np.where(cl > 0, cl, 1.0)[:, None], u)
                col = _set_column(col, column(x[cut], cd[cut], cl[cut]), cut, len(a))
                todo = np.zeros(len(a), bool)
                todo[cut] = ~exact[cut]
        if mats:                                            # short arcs near the end of the range (RANGE_STEP), from
            names = sorted(mats)                            # the range in the material where the arc starts
            zero = np.zeros(len(a))
            rng_m = np.stack([csda_range(mats[m], pin, corrections) for m in names], axis=1)
            cm = [np.stack([col[m][j] if m in col else zero for m in names], axis=1) for j in range(3)]
            eps_a = BOUNDARY_EPS + 8 * np.finfo(float).eps * np.abs(x).max(axis=1)
            r0, _ = start_range(cm[0], cm[1], rng_m, eps_a, first_boundary(*cm, cl, eps_a)[1])
            lim = range_step_limit(r0)
            sh = np.flatnonzero(lim < h)
            if len(sh):
                h[sh] = lim[sh]
                xe[sh] = ehelix.helix(x[sh], u[sh], pin[sh], qa[sh], B[sh], h[sh])[0]
                out[sh] = _outside(xe[sh], lo, hi)
                ch = xe - x
                cl = np.linalg.norm(ch, axis=1)
                cd = np.where(cl[:, None] > 0, ch / np.where(cl > 0, cl, 1.0)[:, None], u)
                col = _set_column(col, column(x[sh], cd[sh], cl[sh]), sh, len(a))
        xs, s1, s2, solid = np.zeros(len(a)), np.zeros(len(a)), np.zeros(len(a)), np.zeros(len(a))
        kz, kc = np.zeros(len(a)), np.zeros(len(a))
        ke = np.zeros((len(a), len(ld_a))) if ld else None
        if mixed:
            wn, we = np.zeros((len(a), len(wv["z"]))), np.zeros((len(a), len(wv["z"])))
        live = np.ones(len(a), bool)
        stop_at = np.full(len(a), np.inf)
        for m in sorted(col):
            ln, m1, m2 = col[m]
            hit = np.flatnonzero((ln > 0) & live)
            if not len(hit):
                continue
            t = a[hit]
            tk0 = np.sqrt(pc[t] ** 2 + eloss.MMU ** 2) - eloss.MMU
            mat = mats[m]
            loss = slab_loss(rng, mat, pc[t], ln[hit], radiative=radiative, tcut=cuts[m], corrections=corrections,
                             charge=q[t], range_mean=True)
            rl = range_loss(mat, pc[t], ln[hit], corrections=corrections)
            near = np.flatnonzero(rl > RANGE_NEAR * tk0)
            g = np.zeros(len(t))
            if len(near):
                g[near] = rng.standard_normal(len(near))
                loss[near] = range_loss(mat, pc[t[near]], ln[hit][near], g[near], corrections=corrections)
            gone = loss >= tk0
            if gone.any():                                  # ranged out: stop at the (straggled) range past the
                hg = hit[gone]                              # material's entry
                r = csda_range(mat, pc[t[gone]], corrections) * np.maximum(1 + RANGE_STRAGGLE * g[gone], 0.0)
                entry = np.maximum(m1[hg] / ln[hg] - ln[hg] / 2, 0.0)
                stop_at[hg] = np.minimum(stop_at[hg], entry + np.clip(r, 0.0, ln[hg]))
                live[hg] = False
            pc[t] = _p_after(pc[t], loss)
            if gone.any():
                pc[a[hg]] = 0.0
            xs += ln / x0[m]
            s1 += m1 / x0[m]
            s2 += m2 / x0[m]
            solid += ln
            kz += tk_c[m][0] * ln
            kc += tk_c[m][0] * ln * tk_c[m][1]
            if ld:
                ke += ln[:, None] * ld_k[m][None, :]
            if mixed:
                wn += ln[:, None] * wv["kn"][m][None, :]
                we += ln[:, None] * wv["ke"][m][None, :]
        if ambient is not None:
            lv = np.flatnonzero(live)
            rest = np.clip(cl[lv] - solid[lv], 0.0, None)
            pc[a[lv]] = _p_after(pc[a[lv]], eloss.dedx_restricted(ambient, np.maximum(pc[a[lv]], 1.0), 1e9,
                                                                  corrections=corrections, charge=q[a[lv]]) * rest)
        pout = pc[a]
        dead = ~live
        peff = np.where(dead, _log_mean(pin, STOP_P_FRACTION * pin), _log_mean(pin, np.maximum(pout, 1e-3)))
        s_end = np.where(dead, np.minimum(stop_at, h), h)
        leave = out & live
        if leave.any():
            s_end[leave] = _exit_path(x[leave], u[leave], peff[leave], qa[leave], B[leave], h[leave], lo, hi)
        xn, un = ehelix.helix(x, u, peff, qa, B, s_end)
        left = leave & _outside(xn, lo, hi)
        ch = xn - x
        cl_end = np.linalg.norm(ch, axis=1)
        cdf = np.where(cl_end[:, None] > 0, ch / np.where(cl_end > 0, cl_end, 1.0)[:, None], u)
        x_out = xn.copy()
        sc = live & (xs > 0)
        if sc.any():
            c1, c2 = s1[sc] / xs[sc], s2[sc] / xs[sc]
            t = a[sc]
            psc = np.sqrt(pin[sc] * np.maximum(pout[sc], 1.0))
            if mixed:
                pb2 = ((psc * psc / np.sqrt(psc * psc + eloss.MMU ** 2)) ** 2)[:, None]
                chin, ffp2 = wn[sc] / pb2, wv["ff"][None, :] * (psc * psc)[:, None]
                var, thc = mixed_core_var(chin, we[sc] / pb2, wentzel_ln_chia2(wv["z"], wv["lns"], psc), ffp2)
            elif ld:
                dc, dl = lynch_dahl_cumulants(ke[sc], ld_a, ld_b, psc)
                var = np.maximum(lynch_dahl_theta0_sq(lcum[t] + dc, lsum[t] + dl)
                                 - lynch_dahl_theta0_sq(lcum[t], lsum[t]), 0.0)
                lcum[t] += dc
                lsum[t] += dl
            else:
                var = highland_var_increment(psc, xcum[t], xcum[t] + xs[sc])
            e1 = np.maximum(cl[sc] - c1, 0.0)
            dth, dy = msc_sample(rng, var, e1, e1 ** 2 + np.maximum(c2 - c1 ** 2, 0.0))
            xcum[t] += xs[sc]
            vcum[t] += var
            if tail and mixed:
                tt = wentzel_tail(rng, chin, thc, wv["z"], ffp2, psc, wv["mass"])
                dth = dth + tt
                dy = dy + tt * e1[:, None]
            elif tail:
                pb2 = (psc * psc / np.sqrt(psc * psc + eloss.MMU ** 2)) ** 2
                chi = kz[sc] / pb2
                ccum[t] += chi
                thn = kc[sc] / np.maximum(kz[sc], 1e-300) / psc
                tt = single_scatter_tail(rng, chi, tail_threshold(ccum[t], np.sqrt(vcum[t])), thn)
                dth = dth + tt
                dy = dy + tt * e1[:, None]
            if not displacement:
                dy = np.zeros_like(dy)
            xn[sc], un[sc] = kick(xn[sc], un[sc], dth, dy)
        extra = np.zeros(len(a))
        back = left & sc
        if back.any():
            xn[back], extra[back] = _onto_exit_face(x_out[back], xn[back], un[back], lo, hi)
        pushed = live & ~left & _outside(xn, lo, hi)        # a displacement kick at an arc end on the box face
        if pushed.any():                                    # carried the track out: it leaves there, on the face
            xn[pushed] = np.clip(xn[pushed], lo, hi)
            left = left | pushed
        rows.append((a, x.copy(), cdf, s_end + extra, pin, dist[a].copy()))
        dist[a] += s_end + extra
        pos[a], dirn[a] = xn, un
        stopped[a[dead]] = True
        spent = live & ~left & (pc[a] <= 1.0)
        stopped[a[spent]] = True
        pc[a[spent]] = 0.0
        active = a[live & ~left & (pc[a] > 1.0)]
    else:
        if len(active):
            unf[active] = True
    rep = np.concatenate([r[0] for r in rows]) if rows else np.zeros(0, np.int64)
    rank = np.concatenate([np.full(len(r[0]), i) for i, r in enumerate(rows)]) if rows else np.zeros(0, np.int64)
    seg = [np.concatenate([r[j] for r in rows]) if rows else np.zeros((0, 3) if j in (1, 2) else 0) for j in range(6)]
    order = np.lexsort((rank, rep))
    out = (tuple(v[order] for v in seg), dist, pc, stopped)
    return (out + (pos, dirn) if return_end else out) + (unf,)
