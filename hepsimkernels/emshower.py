"""Parametric electromagnetic shower: the mean longitudinal and radial energy profile of an electron, positron or photon
shower in a homogeneous medium, inverse-CDF sampling of points from it, and charged-track pieces that carry part of
its energy (the track-length picture). NumPy reference; `emshower_jax` is the device twin.

Units: depths in radiation lengths X0, radii in Moliere radii R_M, energies in MeV. Positions come out in the unit of
the `x0` and `rm` lengths the caller passes (any unit, the same for both).

* longitudinal: the gamma-distribution profile dE/dt = E b (b t)^(a-1) exp(-b t) / Gamma(a) (Longo and Sestili,
  NIM 128 (1975) 283) with its maximum at t_max = ln(E / E_c) + C (C = -0.5 for electrons, +0.5 for photons; the
  form of the PDG review "Passage of particles through matter") and a = b t_max + 1.
* lateral: the two-component radial profile of Grindhammer and Peters (hep-ex/0001020, homogeneous media; the form
  GFlash uses), f(r) = p 2 r R_C^2 / (r^2 + R_C^2)^2 + (1 - p) 2 r R_T^2 / (r^2 + R_T^2)^2, with the core radius
  R_C, tail radius R_T and core fraction p functions of tau = t / t_max, ln E and Z. Each component's fraction
  inside radius r is r^2 / (r^2 + R^2) (radial_containment), so its quantile q sits at R sqrt(q / (1 - q)).
* shower_profile: the profile integrated over n_long equal depth bins to a depth that holds the shower (by default
  (a + 3.5 sqrt(a) + 2) / b, the tail beyond it added to the last bin; with `containment` eps, the smaller of
  that and the (1 - eps) quantile (Wilson-Hilferty), the kept part renormalised), with the lateral parameters at
  each bin's centre. Options: a head of E_c per X0 over the first `head_x0` X0 of non-photon showers (the
  primary's own ionisation before the shower develops, at most half the energy; counted as core, so spread with
  R_core rather than placed on the axis) and scale factors of the two radii and the core fraction; all neutral at
  their defaults. The lateral tau = t / t_max uses this module's (PDG) t_max, which is later than Grindhammer and
  Peters' own fitted maximum, and is not limited to their fitted range: at low E / E_c the deepest bins reach large
  tau, where the tail radius grows to tens of R_M; cap it with `r_cap` where that matters.
* radial_quadrature: radii and weights of a fixed radial quadrature of each bin (equal-probability midpoints of
  each component), for a mean deposit at fixed shape.
* profile_points: points drawn from a profile at given uniforms (depth from the binned longitudinal CDF, core or
  tail, radius and azimuth from their inverse CDFs), so the points move smoothly with the shower parameters at fixed
  random numbers.
* track_length_pieces: straight pieces of a given length and dE/dx carrying an energy (their count follows the
  energy up to the number of slots; above it each piece carries more), centred on profile points and tilted from
  the axis by a Rayleigh angle (optionally a fraction isotropic), the low-Z picture where a shower deposits along
  charged tracks crossing a few cells rather than thinly.

One implementation for NumPy and JAX: the private `_...` functions take `xp` (numpy or jax.numpy), and the public
NumPy functions here compute in float64; `emshower_jax` calls the same code with jax.numpy, in the dtype of its
inputs. The only part that differs is the regularised incomplete gamma function: `gammainc` here (series and
continued fraction, so the runtime needs no SciPy) and jax.scipy.special.gammainc on the device.

Gradients (device twin): the profile, the points at fixed uniforms and the pieces are differentiable in the energy,
E_c, b, Z, the t_max shift (scalar or per shower: a per-shower fluctuation of the maximum goes there), the head
length, the scale factors, x0, rm, the vertex and axis, the piece length, dE/dx and tilt scale. Kinks: the floors
E / E_c >= 1.0001 and a >= 1.2, the clip of p to [0, 1], the larger of the two end depths (and, with
`containment`, the smaller of the default end and the quantile), the core/tail and bin choices of a point
(piecewise constant in the uniforms' cut), and the piece count (piecewise linear in energy). The transverse frame
(basis) changes its helper vector where |d_z| crosses 0.9, so off-axis positions and piece directions at fixed
uniforms jump there as the axis turns (no frame is smooth over the whole sphere). The isotropic choice of a piece
has no gradient in its fraction. Per-shower arguments: energy, photon, b, z, tmax_shift, head_x0 and the three
scales may each be a scalar or an array [...] of the showers' shape.

Not a Geant4 model and not validated against Geant4 here: a mean parametrisation for fast, differentiable deposits.
"""
from statistics import NormalDist
from typing import NamedTuple
import math

import numpy as np

__all__ = ["Profile", "Pieces", "gammainc", "longitudinal", "lateral", "radial_containment", "radial_quantile",
           "shower_profile", "radial_quadrature", "profile_points", "basis", "place", "track_length_pieces"]

C_ELECTRON, C_PHOTON = -0.5, 0.5          # t_max = ln(E / E_c) + C
B_DEFAULT = 0.5                           # the profile's b (PDG review: about 0.5 for most media)
A_MIN = 1.2                               # floor of the shape a (a profile that rises from t = 0)
Y_MIN = 1.0001                            # floor of E / E_c
TAU_TMAX_MIN = 0.5                        # floor of t_max in the lateral tau = t / t_max (X0)
E_GEV_MIN = 1e-3                          # floor of E (GeV) in the lateral ln E


class Profile(NamedTuple):
    """Mean shower profile: leading shape [...] per shower, [..., n_long] per depth bin."""
    energy: object      # [...] MeV
    a: object           # [...] gamma shape
    tmax: object        # [...] X0
    edges: object       # [..., n_long + 1] depth bin edges, X0 (equal bins from 0)
    dF: object          # [..., n_long] energy fraction per bin (sums to 1)
    r_core: object      # [..., n_long] core radius, R_M
    r_tail: object      # [..., n_long] tail radius, R_M
    p_core: object      # [..., n_long] core fraction


class Pieces(NamedTuple):
    """Track-length pieces: [..., n] per slot."""
    start: object       # [..., n, 3]
    end: object         # [..., n, 3]
    energy: object      # [..., n] MeV
    depth: object       # [..., n] centre depth, X0
    active: object      # [..., n] bool: the slot carries energy


# ---------------------------------------------------------------------------------------------------- shared code

def _gammainc_np(a, x, max_iter=2000):
    """Regularised lower incomplete gamma P(a, x) for a > 0, x >= 0 (float64): the series below x = a + 1, the
    modified-Lentz continued fraction of Q = 1 - P above."""
    a, x = np.broadcast_arrays(np.asarray(a, float), np.asarray(x, float))
    out = np.zeros(a.shape)
    out[np.isnan(a) | np.isnan(x) | (a <= 0) | (x < 0)] = np.nan
    ok = (a > 0) & (x > 0) & np.isfinite(a)
    out[ok & np.isposinf(x)] = 1.0
    ok &= np.isfinite(x)
    if not ok.any():
        return out
    eps, tiny = np.finfo(float).eps, 1e-300
    lg = np.frompyfunc(math.lgamma, 1, 1)(a[ok]).astype(float)
    aa, xx = a[ok], x[ok]
    pre = np.exp(-xx + aa * np.log(xx) - lg)
    res = np.empty(aa.shape)
    ser = xx < aa + 1.0
    if ser.any():
        sa, sx = aa[ser], xx[ser]
        ap, term = sa.copy(), 1.0 / sa
        tot = term.copy()
        for _ in range(max_iter):
            ap = ap + 1.0
            term = term * sx / ap
            tot = tot + term
            if np.all(np.abs(term) <= np.abs(tot) * eps):
                break
        res[ser] = tot * pre[ser]
    cf = ~ser
    if cf.any():
        ca, cx = aa[cf], xx[cf]
        b = cx + 1.0 - ca
        c = np.full(ca.shape, 1.0 / tiny)
        d = 1.0 / b
        h = d.copy()
        for i in range(1, max_iter):
            an = -i * (i - ca)
            b = b + 2.0
            d = an * d + b
            d = np.where(np.abs(d) < tiny, tiny, d)
            c = b + an / c
            c = np.where(np.abs(c) < tiny, tiny, c)
            d = 1.0 / d
            de = d * c
            h = h * de
            if np.all(np.abs(de - 1.0) <= eps):
                break
        res[cf] = 1.0 - pre[cf] * h
    out[ok] = res
    return out


def _longitudinal(xp, energy, ec, photon, b, shift):
    y = xp.maximum(energy / ec, Y_MIN)
    tmax = xp.log(y) + xp.where(photon, C_PHOTON, C_ELECTRON).astype(y.dtype) + shift
    a = xp.maximum(b * tmax + 1.0, A_MIN)
    return a, tmax


def _lateral(xp, t, tmax, energy, z):
    lnE = xp.log(xp.maximum(energy * 1e-3, E_GEV_MIN))
    tau = t / xp.maximum(tmax, TAU_TMAX_MIN)
    z1 = 0.0251 + 0.00319 * lnE
    z2 = 0.1162 - 0.000381 * z
    k1 = 0.659 - 0.00309 * z
    k2, k3 = 0.645, -2.59
    k4 = 0.3585 + 0.0421 * lnE
    p1 = 2.632 - 0.00094 * z
    p2 = 0.401 + 0.00187 * z
    p3 = 1.313 - 0.0686 * lnE
    r_core = z1 + z2 * tau
    r_tail = k1 * (xp.exp(k3 * (tau - k2)) + xp.exp(k4 * (tau - k2)))
    q = (p2 - tau) / p3
    p_core = xp.clip(p1 * xp.exp(q - xp.exp(q)), 0.0, 1.0)
    return r_core, r_tail, p_core


def _profile(xp, gammainc, energy, ec, z, n_long, photon, b, shift, containment, head_x0, core_scale, tail_scale,
             core_frac_scale):
    if int(n_long) < 1:
        raise ValueError("n_long must be at least 1")
    if not 0.0 <= float(containment) < 0.5:
        raise ValueError("containment must be in [0, 0.5)")
    dt = energy.dtype
    a, tmax = _longitudinal(xp, energy, ec, photon, b, shift)
    a, tmax, energy = xp.broadcast_arrays(a, tmax, energy)
    th = xp.maximum(head_x0, 0.0)
    t_end = xp.maximum((a + 3.5 * xp.sqrt(a) + 2.0) / b, 1.5 * th)
    if containment > 0.0:   # the (1 - eps) quantile (Wilson-Hilferty) of the gamma profile
        zq = NormalDist().inv_cdf(1.0 - float(containment))
        t_q = a * (1.0 - 1.0 / (9.0 * a) + zq / (3.0 * xp.sqrt(a))) ** 3 / b
        t_end = xp.minimum(t_end, xp.maximum(t_q, 1.5 * th))
    edges = t_end[..., None] * xp.linspace(0.0, 1.0, int(n_long) + 1, dtype=dt)
    x_edge = _per_shower(xp, b) * edges[..., 1:]
    G = gammainc(xp.broadcast_to(a[..., None], x_edge.shape), x_edge)    # [..., nl]; P(a, 0) = 0
    if containment > 0.0:
        G = G / xp.maximum(G[..., -1:], 1e-30)
    G = xp.concatenate([xp.zeros_like(G[..., :1]), G[..., :-1], xp.ones_like(G[..., :1])], axis=-1)
    dG = G[..., 1:] - G[..., :-1]
    # head: E_c per X0 on the axis over [0, head_x0], at most half the energy, non-photon showers only
    e_head = xp.where(photon, 0.0, xp.minimum(ec * th, 0.5 * energy))
    pos_e = energy > 0
    fh = xp.where(pos_e, e_head / xp.where(pos_e, energy, 1.0), 0.0)[..., None]
    th_s = xp.maximum(th, 1e-6)
    th_b = th_s[..., None] if getattr(th_s, "ndim", 0) else th_s
    dH = xp.clip(xp.minimum(edges[..., 1:], th_b) - edges[..., :-1], 0.0, None) / th_b
    dF = (1.0 - fh) * dG + fh * dH
    t_mid = 0.5 * (edges[..., 1:] + edges[..., :-1])
    r_core, r_tail, p_core = _lateral(xp, t_mid, tmax[..., None], energy[..., None], _per_shower(xp, z))
    r_core, r_tail = r_core * _per_shower(xp, core_scale), r_tail * _per_shower(xp, tail_scale)
    p_core = xp.clip(p_core * _per_shower(xp, core_frac_scale), 0.0, 1.0)
    pos = dF > 0
    p_core = xp.where(pos, ((1.0 - fh) * dG * p_core + fh * dH) / xp.where(pos, dF, 1.0), p_core)  # head is core
    return Profile(energy, a, tmax, edges, dF, r_core, r_tail, p_core)


def _radial_quantile(xp, q):
    return xp.sqrt(q / (1.0 - q))


def _radial_quadrature(xp, prof, n_rad):
    if int(n_rad) < 1:
        raise ValueError("n_rad must be at least 1")
    dt = prof.r_core.dtype
    qf = _radial_quantile(xp, (xp.arange(int(n_rad), dtype=dt) + 0.5) / int(n_rad))
    radius = xp.concatenate([prof.r_core[..., None] * qf, prof.r_tail[..., None] * qf], axis=-1)
    pc = prof.p_core[..., None]
    shape = prof.p_core.shape + (int(n_rad),)
    weight = xp.concatenate([xp.broadcast_to(pc, shape), xp.broadcast_to(1.0 - pc, shape)], axis=-1) / int(n_rad)
    return radius, weight


def _interp_rows(xp, x, xs, ys):
    """Linear interpolation of x [..., n] on nondecreasing rows xs, ys [..., m] (leading shapes broadcast), clamped
    to the ends; returns (y, i) with i the interval [xs_i, xs_i+1] used (the last of equal nodes at or below x)."""
    m = xs.shape[-1]
    lead = np.broadcast_shapes(x.shape[:-1], xs.shape[:-1], ys.shape[:-1])
    x = xp.broadcast_to(x, lead + x.shape[-1:])
    xs = xp.broadcast_to(xs, lead + (m,))
    ys = xp.broadcast_to(ys, lead + (m,))
    i = xp.sum(xs[..., None, :] <= x[..., :, None], axis=-1) - 1
    i = xp.clip(i, 0, m - 2)
    take = lambda arr, k: xp.take_along_axis(arr, k, axis=-1)            # noqa: E731
    x0, x1, y0, y1 = take(xs, i), take(xs, i + 1), take(ys, i), take(ys, i + 1)
    d = x1 - x0
    pos = d > 0
    w = xp.clip(xp.where(pos, (x - x0) / xp.where(pos, d, 1.0), 0.0), 0.0, 1.0)
    return y0 + w * (y1 - y0), i


def _profile_points(xp, prof, u_depth, u_core, u_radius, u_phi, q_max, r_cap):
    dt = prof.dF.dtype
    cdf = xp.concatenate([xp.zeros_like(prof.dF[..., :1]), xp.cumsum(prof.dF, axis=-1)], axis=-1)
    cdf = cdf / xp.maximum(cdf[..., -1:], 1e-30)
    t, k = _interp_rows(xp, u_depth, cdf, prof.edges)                    # depth (X0) and its bin
    lead = k.shape[:-1]
    take = lambda arr: xp.take_along_axis(xp.broadcast_to(arr, lead + arr.shape[-1:]), k, axis=-1)   # noqa: E731
    R = xp.where(u_core < take(prof.p_core), take(prof.r_core), take(prof.r_tail))
    r = R * _radial_quantile(xp, u_radius * q_max)
    if r_cap is not None:
        r = xp.minimum(r, r_cap)
    phi = (2.0 * np.pi) * u_phi
    return t.astype(dt), r.astype(dt), phi.astype(dt)


def _unit(xp, v):
    sq = xp.sum(v * v, axis=-1, keepdims=True)
    pos = sq > 0
    n = xp.sqrt(xp.where(pos, sq, 1.0))
    return xp.where(pos, v / n, xp.asarray([0.0, 0.0, 1.0], v.dtype))


def _basis(xp, axis):
    d = _unit(xp, axis)
    helper = xp.where(xp.abs(d[..., 2:3]) < 0.9, xp.asarray([0.0, 0.0, 1.0], d.dtype),
                      xp.asarray([1.0, 0.0, 0.0], d.dtype))
    e1 = _unit(xp, xp.cross(d, helper))
    return d, e1, xp.cross(d, e1)


def _place(xp, vertex, axis, t, r, phi, x0, rm):
    d, e1, e2 = (v[..., None, :] for v in _basis(xp, axis))
    return (vertex[..., None, :] + (t * x0)[..., None] * d
            + (r * rm)[..., None] * (xp.cos(phi)[..., None] * e1 + xp.sin(phi)[..., None] * e2))


def _per_shower(xp, v):
    """A scalar stays a scalar; a per-shower array [...] gets a slot axis [..., 1]."""
    return v[..., None] if getattr(v, "ndim", 0) else v


def _pieces(xp, prof, energy, vertex, axis, x0, rm, u, length, dedx, theta0, iso_frac, u_iso, q_max, r_cap,
            min_length, max_length):
    u_depth, u_core, u_radius, u_phi, u_tilt, u_azim = u
    n = u_depth.shape[-1]
    dt = prof.dF.dtype
    t, r, phi = _profile_points(xp, prof, u_depth, u_core, u_radius, u_phi, q_max, r_cap)
    centre = _place(xp, vertex, axis, t, r, phi, x0, rm)
    d, e1, e2 = (v[..., None, :] for v in _basis(xp, axis))
    theta = _per_shower(xp, theta0) * xp.sqrt(-2.0 * xp.log(u_tilt))          # Rayleigh tilt
    if iso_frac is not None:
        if u_iso is None:
            raise ValueError("iso_frac needs u_iso")
        theta = xp.where(u_iso < _per_shower(xp, iso_frac), xp.arccos(1.0 - 2.0 * u_tilt), theta)
    psi = (2.0 * np.pi) * u_azim
    dirn = (xp.cos(theta)[..., None] * d
            + xp.sin(theta)[..., None] * (xp.cos(psi)[..., None] * e1 + xp.sin(psi)[..., None] * e2))
    ell = length
    if min_length is not None or max_length is not None:
        ell = xp.clip(ell, min_length, max_length)
    ell_s = _per_shower(xp, ell)                                               # scalar or [..., 1]
    half = 0.5 * (ell_s[..., None] if getattr(ell_s, "ndim", 0) else ell_s)
    start, end = centre - half * dirn, centre + half * dirn
    n_f = xp.clip(energy / (dedx * ell), 1.0, float(n))                        # pieces the energy fills
    w = xp.clip(n_f[..., None] - xp.arange(n, dtype=dt), 0.0, 1.0)            # sum over slots = n_f
    e_piece = energy[..., None] * w / n_f[..., None]
    active = (w > 0) & (energy > 0)[..., None]
    return Pieces(start, end, xp.where(active, e_piece, 0.0), t, active)


# ---------------------------------------------------------------------------------------------------- NumPy API

def _f64(*xs):
    return tuple(np.asarray(x, float) for x in xs)


def gammainc(a, x):
    """Regularised lower incomplete gamma function P(a, x) (float64; NaN for a <= 0 or x < 0)."""
    return _gammainc_np(a, x)


def longitudinal(energy, ec, photon=False, b=B_DEFAULT, shift=0.0):
    """(a, t_max) of the gamma profile of a shower of energy (MeV) in a medium of critical energy ec (MeV): t_max =
    ln(max(E / E_c, 1.0001)) + C + shift (X0), a = max(b t_max + 1, 1.2)."""
    energy, ec, b, shift = _f64(energy, ec, b, shift)
    return _longitudinal(np, energy, ec, np.asarray(photon, bool), b, shift)


def lateral(t, tmax, energy, z):
    """(R_core, R_tail, p_core) of the Grindhammer-Peters radial profile at depth t (X0) of a shower with maximum
    t_max (X0) and energy (MeV) in a medium of (effective) atomic number z; radii in R_M."""
    return _lateral(np, *_f64(t, tmax, energy, z))


def radial_containment(r, radius):
    """Fraction of one radial component of scale `radius` inside r: r^2 / (r^2 + radius^2)."""
    r, radius = _f64(r, radius)
    return r * r / (r * r + radius * radius)


def radial_quantile(q):
    """Radius of the quantile q of one radial component, in units of its scale: sqrt(q / (1 - q))."""
    return _radial_quantile(np, np.asarray(q, float))


def shower_profile(energy, ec, z, *, n_long, photon=False, b=B_DEFAULT, tmax_shift=0.0, containment=0.0,
                   head_x0=0.0, core_scale=1.0, tail_scale=1.0, core_frac_scale=1.0):
    """Profile of each shower: energy [...] (MeV; kinetic for e+-, total for photons), the medium's critical energy
    ec (MeV) and effective Z, n_long equal depth bins. photon, b, z, tmax_shift (X0), head_x0 and the scales:
    scalars or arrays [...]. containment: 0 (the default end depth, tail in the last bin) or eps in (0, 0.5) (end at
    the smaller of that and the (1 - eps) quantile, renormalised). head_x0 (X0), core_scale, tail_scale,
    core_frac_scale: see the module docstring."""
    energy, ec, z, b, shift, head_x0, cs, ts, cf = _f64(energy, ec, z, b, tmax_shift, head_x0, core_scale,
                                                         tail_scale, core_frac_scale)
    return _profile(np, _gammainc_np, energy, ec, z, n_long, np.asarray(photon, bool), b, shift, containment,
                    head_x0, cs, ts, cf)


def radial_quadrature(prof, n_rad):
    """(radius [..., n_long, 2 n_rad] in R_M, weight [..., n_long, 2 n_rad]): the core then the tail component at
    the quantiles (k + 1/2) / n_rad, weights p_core / n_rad and (1 - p_core) / n_rad (each bin's weights sum to 1)."""
    return _radial_quadrature(np, prof, n_rad)


def profile_points(prof, u_depth, u_core, u_radius, u_phi, *, q_max=1.0, r_cap=None):
    """(t [X0], r [R_M], phi) of points [..., n] drawn from each shower's profile at uniforms in (0, 1) of shape
    [..., n]: depth from the binned longitudinal CDF (linear inside a bin), the bin's core with probability p_core
    (u_core < p_core) else its tail, radius at the quantile u_radius q_max of that component (q_max < 1 cuts the far
    tail), capped at r_cap (R_M) if given, azimuth 2 pi u_phi."""
    return _profile_points(np, prof, *_f64(u_depth, u_core, u_radius, u_phi), float(q_max),
                           None if r_cap is None else float(r_cap))


def basis(axis):
    """(d, e1, e2): the unit axis [..., 3] and two unit vectors completing a right-handed frame."""
    return _basis(np, np.asarray(axis, float))


def place(vertex, axis, t, r, phi, x0, rm):
    """Positions [..., n, 3] of profile points (t, r, phi [..., n]) of showers starting at vertex [..., 3] along
    axis [..., 3], in a medium of radiation length x0 and Moliere radius rm (scalars or [..., 1])."""
    return _place(np, *_f64(vertex, axis, t, r, phi, x0, rm))


def track_length_pieces(prof, energy, vertex, axis, x0, rm, u, *, length, dedx, theta0, iso_frac=None, u_iso=None,
                        q_max=1.0, r_cap=None, min_length=None, max_length=None):
    """Pieces [..., n] carrying energy [...] (MeV) of each shower, for six uniforms in (0, 1) of shape [..., n]
    u = (depth, core, radius, azimuth of the centre, tilt, azimuth of the direction).

    Each piece has length `length` (scalar or [...], in the unit of x0 and rm, clipped to [min_length, max_length]
    when given) and dE/dx `dedx` (MeV per that unit), so n_f = clip(energy / (dedx length), 1, n) pieces carry the
    energy: slot k gets the weight clip(n_f - k, 0, 1) of energy / n_f (the count is continuous in energy). Its
    centre is a profile point (profile_points, placed with place); its direction is tilted from the axis by
    theta0 sqrt(-2 ln u_tilt) (Rayleigh, scale theta0 rad: scalar or [...]) at azimuth 2 pi u_azim. With iso_frac
    (scalar or [...]) and uniforms u_iso [..., n], the slots with u_iso < iso_frac get isotropic directions,
    cos theta = 1 - 2 u_tilt."""
    u = _f64(*u)
    if len(u) != 6:
        raise ValueError("u must hold six uniform arrays")
    energy, vertex, axis, x0, rm, length, dedx, theta0 = _f64(energy, vertex, axis, x0, rm, length, dedx, theta0)
    iso_frac = None if iso_frac is None else np.asarray(iso_frac, float)
    u_iso = None if u_iso is None else np.asarray(u_iso, float)
    return _pieces(np, prof, energy, vertex, axis, x0, rm, u, length, dedx, theta0, iso_frac, u_iso, float(q_max),
                   None if r_cap is None else float(r_cap), min_length, max_length)
