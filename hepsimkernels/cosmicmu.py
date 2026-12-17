"""Cosmic-ray muons at sea level from a parametrised differential flux, generated from a plane, the side of a vertical
cylinder or a half-sphere: the EcoMug method (D. Pagano, G. Bonomi, A. Donzella, A. Zenoni, G. Zumerle, N. Zurlo,
"EcoMug: An Efficient COsmic MUon Generator for cosmic-ray muon applications", Nucl. Instrum. Methods A 1014 (2021)
165732, doi:10.1016/j.nima.2021.165732). This is an independent implementation written from the paper alone; it
contains no code from the EcoMug library.

One implementation for NumPy and JAX: `Generator.sample(keys, xp=...)` is the host reference with xp = numpy and the
device twin with xp = jax.numpy; tables are built once on the host in float64.

Flux (paper eq. 2), with p in GeV/c and theta the zenith angle of the direction the muon comes from:

    J(p, theta) = 1600 (p + 2.68)^-3.175 p^0.279 cos(theta)^n(p)   [m^-2 s^-1 sr^-1 (GeV/c)^-1]
    n(p) = max(0.1, 2.856 - 0.655 ln p)

A caller may pass any other flux(p, theta, xp) >= 0 (the custom path), written with xp's functions so that it runs on
both backends.

Generation surfaces. The rate of muons entering a convex surface from the direction (theta, phi) is J times the area
the surface presents to that direction, A(theta); every shape is therefore one sampling of (p, theta) from
J(p, theta) sin(theta) A(theta), phi uniform, and a point on the surface given the direction:

    Plane(size, center)            horizontal rectangle (paper eq. 5): A = Lx Ly cos(theta); the point is uniform on it.
    Cylinder(radius, height, center)  vertical side, no caps (eq. 8): A = 2 R H sin(theta); the height is uniform, the
                                   azimuth of the point on the side is phi - psi with sin(psi) uniform in [-1, 1] (a
                                   density cos(psi) about the outward normal, as eq. 8's cos(phi) factor).
    HalfSphere(radius, center)     dome on a horizontal base, no base (eq. 11): A = pi R^2 (1 + cos(theta)) / 2, the
                                   shadow of the half-ball (a half-disc and a half-ellipse of semi-axes R, R cos(theta));
                                   the point is uniform on the shadow, carried along the direction onto the dome. This
                                   gives eq. 11's joint law of (p, theta, phi, theta0, phi0) without a 4D rejection.

The centre of a Cylinder is its mid-height point on the axis; the centre of a HalfSphere is the centre of its base.
Lengths are in the caller's unit; `unit` (metres per caller unit, default 1) makes rate() absolute.

Sampling (p, theta). The density h(x, theta) = J(e^x, theta) e^x sin(theta) A(theta) / A0 in x = ln p is bounded on a
grid of cells (default 256 in x by 128 in theta) by its maximum over a 9 x 9 sub-grid of each cell times (1 + margin);
an attempt picks a cell by its bound's mass (a float64 uniform and a float64 cumulative table in both dtypes, so that
cells down to 1e-16 of the total keep their weight in float32), a point uniform in the cell, and accepts it with
probability h / bound. The acceptance is about 0.9 for the default flux. check_envelope() looks for points where h
exceeds the bound (none for the default flux and the shapes here).

Random numbers: per-particle keyed counter streams (hepsimkernels.device.rng): a muon's draws depend only on its uint64
key (particle_keys(seed, index)), the stream and the attempt number, so a muon is the same in any batch size, order,
subset or padding, on the host and on the device. float32 and float64 draw different streams (the native precision
of keyed_uniform), so a dtype switch is a statistically equivalent change, not a bit-identical one. The device loop
does `first_round` attempts for every muon, then `round_attempts` attempts at a time for the muons still pending
(compacted into a buffer of `pending_cap` lanes), up to `max_attempts`; a muon that has not accepted by then (about
0.1^64) has ok = False.

Outputs (Muons): position [n, 3] on the surface, momentum [n, 3] in GeV/c along the motion (downward-going:
-p (sin theta cos phi, sin theta sin phi, cos theta)), p [n], theta and phi of the direction the muon comes from, charge
[n] (+1 or -1, mu+ with probability r / (1 + r), r the constant charge ratio, default 1.28 as the paper quotes), ok [n].

Rates: rate() is the absolute rate (Hz) of muons entering the surface within the momentum and angle ranges, from the
flux itself; rate(horizontal_rate=R) rescales the default flux so that a horizontal 1 m^2 plane over the default
ranges sees R Hz (an altitude or a measured rate), and is refused for a custom flux, whose normalisation is the
caller's.

Defaults: p in [0.01, 1000] GeV/c, theta in [0, pi/2], phi in [0, 2 pi): the ranges the reference EcoMug library
generates by default (the paper quotes generation up to 1000 GeV/c and a parametrisation that holds above 0.040 GeV/c,
P_VALID; below it the flux is an extrapolation of eq. 2).

Conventions relative to the reference library: its theta is pi minus the theta here and its phi is the azimuth of the
direction of motion (the phi here plus pi); its theta limits are the zenith limits here; its default rate is
rate(horizontal_rate=129) here.
"""
from dataclasses import dataclass
import hashlib
import math
from typing import NamedTuple

import numpy as np

from .device import rng as _rng

# --- flux (paper eq. 2) -----------------------------------------------------------------------------------------------
FLUX_NORM = 1600.0              # m^-2 s^-1 sr^-1 (GeV/c)^-1
FLUX_SHIFT = 2.68               # GeV/c
FLUX_INDEX = -3.175
FLUX_RISE = 0.279
N_FLOOR, N_ZERO, N_SLOPE = 0.1, 2.856, 0.655
P_VALID = 0.040                 # GeV/c: the parametrisation's lower validity limit (paper, after eq. 2)
CHARGE_RATIO = 1.28             # N(mu+) / N(mu-) at sea level (paper, section 1)
P_RANGE = (0.01, 1000.0)        # GeV/c: the reference EcoMug library's default range (below P_VALID, see the docstring)
THETA_RANGE = (0.0, 0.5 * math.pi)
PHI_RANGE = (0.0, 2.0 * math.pi)

GRID = (256, 128)               # cells in ln p and theta
SUBGRID = 9                     # points per cell edge for the bound
MARGIN = 0.02                   # bound = sub-grid maximum (1 + MARGIN)
QUAD = 8                        # Gauss-Legendre points per cell edge for the rate integral

_SALT = int.from_bytes(hashlib.sha256(b"hepsimkernels.cosmicmu").digest()[:8], "little")
S_CELL, S_X, S_THETA, S_ACCEPT, S_PHI, S_CHARGE, S_POS1, S_POS2, S_POS3 = (
    np.uint64((_SALT + i) % (1 << 64)) for i in range(9))


def default_flux(p, theta, xp=np):
    """Paper eq. 2: the differential flux J(p, theta) in m^-2 s^-1 sr^-1 (GeV/c)^-1, in the dtype of p."""
    c = xp.maximum(xp.cos(theta), 0.0)
    n = xp.maximum(N_FLOOR, N_ZERO - N_SLOPE * xp.log(p))
    return FLUX_NORM * xp.power(p + FLUX_SHIFT, FLUX_INDEX) * xp.power(p, FLUX_RISE) * xp.power(c, n)


# --- shapes -------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Plane:
    """Horizontal rectangle of sides size = (Lx, Ly) centred at center = (x, y, z)."""
    size: tuple
    center: tuple = (0.0, 0.0, 0.0)

    def area(self):
        return float(self.size[0]) * float(self.size[1])

    def weight(self, theta, xp):            # A(theta) / area()
        return xp.cos(theta)


@dataclass(frozen=True)
class Cylinder:
    """Side of a vertical cylinder (axis along z) of radius and height, centred at its mid-height point on the axis."""
    radius: float
    height: float
    center: tuple = (0.0, 0.0, 0.0)

    def area(self):
        return 2.0 * float(self.radius) * float(self.height)

    def weight(self, theta, xp):
        return xp.sin(theta)


@dataclass(frozen=True)
class HalfSphere:
    """Dome of a half-sphere of radius whose horizontal base is centred at center (the base is not a surface)."""
    radius: float
    center: tuple = (0.0, 0.0, 0.0)

    def area(self):
        return math.pi * float(self.radius) ** 2

    def weight(self, theta, xp):
        return 0.5 * (1.0 + xp.cos(theta))


class Muons(NamedTuple):
    position: object        # [n, 3] caller length unit
    momentum: object        # [n, 3] GeV/c, along the motion
    p: object               # [n] GeV/c
    theta: object           # [n] zenith of the direction the muon comes from, rad
    phi: object             # [n] azimuth of that direction, rad
    charge: object          # [n] int8, +1 or -1
    ok: object              # [n] bool: accepted within max_attempts


# --- keyed draws --------------------------------------------------------------------------------------------------------
def particle_keys(seed, index, xp=np):
    """uint64 key per muon from an integer seed and its index (any integer array): the same (seed, index) gives the same
    muon in any batch."""
    xp = _rng._xp(xp)
    s = _rng.splitmix64(np.uint64(int(seed) % (1 << 64)))
    return _rng.splitmix64(xp.asarray(index).astype(xp.uint64) ^ s, xp)


def uniforms(key, stream, ctr, dtype, xp=np):
    """Uniforms in (0, 1) of the keyed counter streams with a counter per element: key and ctr broadcast (uint64). For a
    counter shared by all rows (key [n, 1], ctr [1, m]) this is device.rng.keyed_uniform(key[:, 0], stream, ctr[0])."""
    xp = _rng._xp(xp)
    dt = _rng._float(dtype)
    key = xp.asarray(key, dtype=xp.uint64)
    ctr = xp.asarray(ctr, dtype=xp.uint64)
    base = _rng.splitmix64(key ^ _rng.splitmix64(np.uint64(stream), xp), xp)
    h = _rng.splitmix64(base ^ _rng.splitmix64(ctr, xp), xp)
    if dt == np.float64:
        return ((h >> np.uint64(11)).astype(xp.float64) + 0.5) * 2.0 ** -53
    u = ((h >> np.uint64(40)).astype(xp.float32) + np.float32(0.5)) * np.float32(2.0 ** -24)
    return xp.minimum(u, np.nextafter(np.float32(1), np.float32(0)))


# --- generator ----------------------------------------------------------------------------------------------------------
def _ranges(lo_hi, lo_min, hi_max, name):
    lo, hi = float(lo_hi[0]), float(lo_hi[1])
    if not (lo_min <= lo < hi <= hi_max):
        raise ValueError(f"{name} range must satisfy {lo_min} <= min < max <= {hi_max}, not {lo_hi}")
    return lo, hi


class Generator:
    """Muons entering `shape` (Plane, Cylinder or HalfSphere) with p in p_range (GeV/c), theta in theta_range and phi
    in phi_range (rad), from `flux` (None: default_flux; else flux(p, theta, xp) >= 0). Tables are built here, on the
    host, in float64."""

    def __init__(self, shape, p_range=P_RANGE, theta_range=THETA_RANGE, phi_range=PHI_RANGE, flux=None,
                 charge_ratio=CHARGE_RATIO, unit=1.0, grid=GRID, margin=MARGIN):
        if not isinstance(shape, (Plane, Cylinder, HalfSphere)):
            raise TypeError("shape must be a Plane, Cylinder or HalfSphere")
        if shape.area() <= 0:
            raise ValueError("the generation surface needs positive dimensions")
        self.shape = shape
        self.p_range = _ranges(p_range, 1e-300, math.inf, "p")
        self.theta_range = _ranges(theta_range, 0.0, 0.5 * math.pi, "theta")
        self.phi_range = _ranges(phi_range, -math.inf, math.inf, "phi")
        if self.phi_range[1] - self.phi_range[0] > 2.0 * math.pi * (1 + 1e-15):
            raise ValueError("phi range wider than 2 pi")
        if not charge_ratio > 0:
            raise ValueError("charge ratio must be positive")
        self.custom = flux is not None
        self.flux = default_flux if flux is None else flux
        self.charge_ratio = float(charge_ratio)
        self.p_plus = self.charge_ratio / (1.0 + self.charge_ratio)
        self.unit = float(unit)
        self.grid = (int(grid[0]), int(grid[1]))
        self.margin = float(margin)
        self._build()

    # tables ---------------------------------------------------------------------------------------------------------
    def density(self, x, theta, xp=np):
        """h(x, theta) = J(e^x, theta) e^x sin(theta) A(theta) / area: the sampled density in (ln p, theta)."""
        p = xp.exp(x)
        return self.flux(p, theta, xp) * p * xp.sin(theta) * self.shape.weight(theta, xp)

    def _build(self):
        nx, ny = self.grid
        self.x_lo, x_hi = math.log(self.p_range[0]), math.log(self.p_range[1])
        self.t_lo, t_hi = self.theta_range
        self.dx, self.dt = (x_hi - self.x_lo) / nx, (t_hi - self.t_lo) / ny
        s = SUBGRID - 1
        xs = self.x_lo + self.dx * np.arange(nx * s + 1) / s
        ts = self.t_lo + self.dt * np.arange(ny * s + 1) / s
        h = self.density(xs[:, None], ts[None, :], np)
        if not np.all(np.isfinite(h)) or np.any(h < 0):
            raise ValueError("the flux must be finite and non-negative over the generation ranges")
        # cell maxima over each (s + 1) x (s + 1) block of the sub-grid (shared edges)
        hx = np.maximum.reduceat(h, np.arange(0, nx * s, s), axis=0)
        hx = np.maximum(hx, h[s::s][:nx])                     # the upper edge of each x block
        hb = np.maximum.reduceat(hx, np.arange(0, ny * s, s), axis=1)
        hb = np.maximum(hb, hx[:, s::s][:, :ny])
        self.bound = hb.reshape(-1) * (1.0 + self.margin)     # [nx * ny], row-major (x, theta)
        mass = self.bound * self.dx * self.dt
        total = math.fsum(mass)
        if not total > 0:
            raise ValueError("the flux is zero over the generation ranges")
        cdf = np.cumsum(mass) / total
        cdf[-1] = 1.0
        self.cdf = cdf
        self.bound_mass = total
        # rate integral: Gauss-Legendre per cell
        g, w = np.polynomial.legendre.leggauss(QUAD)
        gx = (self.x_lo + self.dx * (np.arange(nx)[:, None] + 0.5 * (g[None, :] + 1))).reshape(-1)
        gt = (self.t_lo + self.dt * (np.arange(ny)[:, None] + 0.5 * (g[None, :] + 1))).reshape(-1)
        wx = np.tile(w, nx) * 0.5 * self.dx
        wt = np.tile(w, ny) * 0.5 * self.dt
        self.integral = float(np.einsum("i,ij,j->", wx, self.density(gx[:, None], gt[None, :], np), wt))
        self.efficiency = self.integral / self.bound_mass

    # rates ----------------------------------------------------------------------------------------------------------
    def rate(self, horizontal_rate=None):
        """Muons per second entering the surface within the ranges: absolute from the flux, or (default flux only)
        scaled so that a horizontal 1 m^2 plane over the default ranges sees horizontal_rate Hz."""
        r = self.integral * (self.phi_range[1] - self.phi_range[0]) * self.shape.area() * self.unit ** 2
        if horizontal_rate is None:
            return r
        if self.custom:
            raise ValueError("horizontal_rate rescales the default flux only; normalise a custom flux yourself")
        return r * float(horizontal_rate) / reference_rate()

    def check_envelope(self, n=1_000_000, seed=0):
        """Largest h / bound over n uniform points of the generation ranges (host float64); above 1 means the bound
        misses part of the flux."""
        r = np.random.default_rng(seed)
        nx, ny = self.grid
        x = self.x_lo + self.dx * nx * r.random(n)
        t = self.t_lo + self.dt * ny * r.random(n)
        cell = np.minimum((x - self.x_lo) // self.dx, nx - 1).astype(np.int64) * ny + \
            np.minimum((t - self.t_lo) // self.dt, ny - 1).astype(np.int64)
        return float(np.max(self.density(x, t, np) / self.bound[cell]))

    # sampling -------------------------------------------------------------------------------------------------------
    def _attempt(self, key, ctr, dt, xp, cdf, bound):
        """Attempts (accept, x, theta) for keys key [m, 1] and attempt counters ctr [m, r] (or [1, r])."""
        ny = self.grid[1]
        u = uniforms(key, S_CELL, ctr, np.float64, xp)
        cell = xp.minimum(xp.searchsorted(cdf, u, side="right"), cdf.shape[0] - 1)
        ix, iy = cell // ny, cell % ny
        x = self.x_lo + (ix.astype(dt) + uniforms(key, S_X, ctr, dt, xp)) * self.dx
        t = self.t_lo + (iy.astype(dt) + uniforms(key, S_THETA, ctr, dt, xp)) * self.dt
        t = xp.minimum(t, self.theta_range[1])
        acc = uniforms(key, S_ACCEPT, ctr, dt, xp) * bound[cell] < self.density(x, t, xp)
        return acc, x, t

    def sample(self, keys, dtype=None, xp=np, first_round=2, round_attempts=4, max_attempts=64, pending_cap=None):
        """Muons for uint64 keys [n] (particle_keys). dtype: float32 or float64 (default float64 on NumPy, the device
        float on JAX). With xp = jax.numpy it is jit-compatible (n static); see sampler()."""
        if xp is np:
            dt = np.dtype(np.float64 if dtype is None else dtype)
        else:
            from . import precision
            xp = _rng._xp(xp)
            dt = np.dtype(precision.FLOAT if dtype is None else dtype)
        if dt not in (np.float32, np.float64):
            raise ValueError(f"dtype must be float32 or float64, not {dt}")
        keys = xp.asarray(keys, dtype=xp.uint64)
        n = keys.shape[0]
        cdf = xp.asarray(self.cdf, dtype=xp.float64)
        bound = xp.asarray(self.bound, dtype=dt)
        r0 = int(first_round)
        acc, x, t = self._attempt(keys[:, None], xp.arange(r0, dtype=xp.uint64)[None, :], dt, xp, cdf, bound)
        first = xp.argmax(acc, axis=1)
        done = xp.any(acc, axis=1)
        x = xp.take_along_axis(x, first[:, None], axis=1)[:, 0]
        t = xp.take_along_axis(t, first[:, None], axis=1)[:, 0]
        nxt = xp.full((n,), r0, dtype=xp.int64)
        ra = int(round_attempts)
        steps = xp.arange(ra, dtype=xp.uint64)[None, :]
        if xp is np:
            while True:
                idx = np.nonzero(~done & (nxt < max_attempts))[0]
                if idx.size == 0:
                    break
                a, xx, tt = self._attempt(keys[idx, None], nxt[idx, None].astype(np.uint64) + steps, dt, np, cdf,
                                          bound)
                f = np.argmax(a, axis=1)
                got = np.any(a, axis=1)
                sel = idx[got]
                x[sel] = xx[got, f[got]]
                t[sel] = tt[got, f[got]]
                done[sel] = True
                nxt[idx] += ra
        else:
            from jax import lax
            cap = int(pending_cap) if pending_cap is not None else min(n, max(1024, n // 16))
            cap = max(1, min(cap, n))

            def cond(s):
                done_, nxt_ = s[0], s[3]
                return xp.any(~done_ & (nxt_ < max_attempts))

            def body(s):
                done_, x_, t_, nxt_ = s
                pend = ~done_ & (nxt_ < max_attempts)
                idx = xp.nonzero(pend, size=cap, fill_value=n)[0]
                valid = idx < n
                ic = xp.minimum(idx, n - 1)
                a, xx, tt = self._attempt(keys[ic][:, None], nxt_[ic][:, None].astype(xp.uint64) + steps, dt, xp,
                                          cdf, bound)
                a = a & valid[:, None]
                f = xp.argmax(a, axis=1)
                got = xp.any(a, axis=1)
                xs = xp.take_along_axis(xx, f[:, None], axis=1)[:, 0]
                ts = xp.take_along_axis(tt, f[:, None], axis=1)[:, 0]
                dst = xp.where(got, idx, n)                          # out of range: dropped
                x_ = x_.at[dst].set(xs, mode="drop")
                t_ = t_.at[dst].set(ts, mode="drop")
                done_ = done_.at[dst].set(True, mode="drop")
                nxt_ = nxt_.at[idx].add(ra, mode="drop")
                return done_, x_, t_, nxt_

            done, x, t, nxt = lax.while_loop(cond, body, (done, x, t, nxt))
        return self._finish(keys, x, t, done, dt, xp)

    def _finish(self, keys, x, t, ok, dt, xp):
        k = keys[:, None]
        c0 = xp.zeros((1, 1), dtype=xp.uint64)

        def u(stream):
            return uniforms(k, stream, c0, dt, xp)[:, 0]

        p = xp.exp(x)
        phi = self.phi_range[0] + (self.phi_range[1] - self.phi_range[0]) * u(S_PHI)
        charge = xp.where(u(S_CHARGE) < self.p_plus, 1, -1).astype(xp.int8)
        st, ct, sp, cp = xp.sin(t), xp.cos(t), xp.sin(phi), xp.cos(phi)
        d = xp.stack([st * cp, st * sp, ct], axis=-1)               # direction the muon comes from
        u1, u2 = u(S_POS1), u(S_POS2)
        sh = self.shape
        cx, cy, cz = (float(c) for c in sh.center)
        if isinstance(sh, Plane):
            pos = xp.stack([cx + (u1 - 0.5) * float(sh.size[0]), cy + (u2 - 0.5) * float(sh.size[1]),
                            xp.full_like(u1, cz)], axis=-1)
        elif isinstance(sh, Cylinder):
            a = phi - xp.arcsin(2.0 * u1 - 1.0)                     # azimuth of the point on the side
            R = float(sh.radius)
            pos = xp.stack([cx + R * xp.cos(a), cy + R * xp.sin(a), cz + (u2 - 0.5) * float(sh.height)], axis=-1)
        else:
            R = float(sh.radius)
            half_disc = u(S_POS3) * (1.0 + ct) < 1.0                # shadow: half-disc with probability 1 / (1 + cos)
            r = R * xp.sqrt(u1)
            psi = math.pi * u2
            a = r * xp.cos(psi)
            b = r * xp.sin(psi) * xp.where(half_disc, 1.0, -ct)
            e_u = xp.stack([-sp, cp, xp.zeros_like(sp)], axis=-1)
            e_v = xp.stack([-ct * cp, -ct * sp, st], axis=-1)
            s = xp.sqrt(xp.maximum(R * R - a * a - b * b, 0.0))
            pos = a[:, None] * e_u + b[:, None] * e_v + s[:, None] * d
            pos = pos + xp.asarray([cx, cy, cz], dtype=dt)
        return Muons(position=pos, momentum=-p[:, None] * d, p=p, theta=t, phi=phi, charge=charge, ok=ok)

    def sampler(self, dtype=None, **kw):
        """jax.jit(keys -> Muons) on the device for this generator (tables are compile-time constants)."""
        import jax
        import jax.numpy as jnp
        _rng._jax()
        return jax.jit(lambda keys: self.sample(keys, dtype=dtype, xp=jnp, **kw))


_REFERENCE = []


def reference_rate():
    """Absolute rate (Hz) of the default flux through a horizontal 1 m^2 plane over the default ranges."""
    if not _REFERENCE:
        _REFERENCE.append(Generator(Plane((1.0, 1.0))).rate())
    return _REFERENCE[0]
