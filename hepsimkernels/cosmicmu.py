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
grid of cells (default 512 in x by 256 in theta) by its maximum over a 5 x 5 sub-grid of each cell times (1 + margin,
default 0.005); an attempt picks a cell from an integer alias table (Walker's method: one table lookup, no search) that
samples the cells' bound masses exactly as rationals of 2^(bits + fraction bits), 2^40 for the default grid (cells down to
about 1e-12 of the total keep at least their weight), a point uniform in the cell, and accepts it with probability h / bound. The acceptance is about 0.97 for
the default flux. check_envelope() looks for points where h exceeds the bound (none for the default flux and the shapes
here).

Random numbers: each muon has its own SplitMix64 stream, its state a hash of the muon's uint64 key (particle_keys(seed,
index)) and its draws at fixed counters (finishing draws 0-4, attempt a at 8 + 4 a + j). A muon's draws depend only on
its key, so a muon is the same in any batch size, order, subset or padding, on the host and on the device. float32
takes two or three 24-bit uniforms from each 64-bit draw (an attempt is two draws, the finishing draws two or three);
float64 takes one 53-bit uniform per draw; a dtype switch is therefore a statistically equivalent change, not a
bit-identical one. A muon takes its first accepted attempt; on the device every muon makes `first_round` attempts in one
fused pass, and the muons still pending are compacted into `pending_cap` lanes that run `round_attempts` attempts at a
time, up to `max_attempts`; this schedule changes the time, never the muons. A muon that has not accepted by then (about
0.03^64) has ok = False, and p = 1 GeV/c, theta = 0. The streams of two muons are disjoint unless their hashed states
fall within a few dozen steps of each other, about one pair in 10^9 muons (physically harmless).

Angle limits act on the direction: phi_range limits the azimuth of the direction the muon comes from, for every shape
(not the azimuth of the entry point).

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

GRID = (512, 256)               # cells in ln p and theta
SUBGRID = 5                     # points per cell edge for the bound
MARGIN = 0.005                  # bound = sub-grid maximum (1 + MARGIN)
QUAD = 6                        # Gauss-Legendre points per cell edge for the rate integral

_SALT = np.uint64(int.from_bytes(hashlib.sha256(b"hepsimkernels.cosmicmu").digest()[:8], "little"))
FINISH0 = 0                     # counters of a muon's stream: finishing draws FINISH0 + j,
ATTEMPT0, ATTEMPT_STRIDE = 8, 4  # attempt a: ATTEMPT0 + ATTEMPT_STRIDE a + j
_M64 = (1 << 64) - 1
_BELOW1_32 = np.nextafter(np.float32(1), np.float32(0))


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

    def weight_cs(self, c, s):              # the same from cos(theta) and sin(theta)
        return c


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

    def weight_cs(self, c, s):
        return s


@dataclass(frozen=True)
class HalfSphere:
    """Dome of a half-sphere of radius whose horizontal base is centred at center (the base is not a surface)."""
    radius: float
    center: tuple = (0.0, 0.0, 0.0)

    def area(self):
        return math.pi * float(self.radius) ** 2

    def weight(self, theta, xp):
        return 0.5 * (1.0 + xp.cos(theta))

    def weight_cs(self, c, s):
        return 0.5 * (1.0 + c)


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


def stream_state(keys, xp=np):
    """State of each muon's SplitMix64 stream (uint64 [n]) from its key."""
    xp = _rng._xp(xp)
    return _rng.splitmix64(xp.asarray(keys, dtype=xp.uint64) ^ _SALT, xp)


def draw(state, ctr, xp=np):
    """Output ctr (0, 1, ...) of the SplitMix64 generator with state `state`: 64 random bits that depend only on the
    muon's key and ctr. ctr is a Python int or an integer scalar or array (traced on the device)."""
    if isinstance(ctr, (int, np.integer)):
        step = np.uint64((int(ctr) * int(_rng.GOLDEN)) & _M64)
    else:
        step = xp.asarray(ctr).astype(xp.uint64) * _rng.GOLDEN
    with np.errstate(over="ignore"):
        return _rng.splitmix64(state + step, xp)


def _u53(h, xp):
    """float64 uniform in (0, 1) from the top 53 bits."""
    return ((h >> np.uint64(11)).astype(xp.float64) + 0.5) * 2.0 ** -53


def _u24(h, shift, xp):
    """float32 uniform in (0, 1) from the 24 bits of h starting at bit `shift`: (k + 1/2) 2**-24 rounded to float32 (to
    even in the upper half, where float32 steps are 2**-24), at most the largest float32 below 1."""
    k = ((h >> np.uint64(shift)).astype(xp.uint32) & np.uint32(0xFFFFFF)).astype(xp.float32)
    return xp.minimum((k + np.float32(0.5)) * np.float32(2.0 ** -24), _BELOW1_32)


def _alias_table(q, bits, frac_bits):
    """Integer alias table (Walker, Vose) for cell probabilities q [N] over 2**bits slots of 2**frac_bits units: slot s
    is cell s if its fraction draw is below thr[s], else cell alias[s]. Each cell's probability is m / 2**(bits +
    frac_bits) exactly, with m >= q 2**(bits + frac_bits) except for the largest cells, lowered by at most one unit.
    Returns thr, alias (int64 [2**bits]) and m (int64 [N])."""
    P, S = 1 << bits, 1 << frac_bits
    T = P * S
    mf = q * float(T)
    m = np.where(q > 0, np.ceil(mf), 0.0).astype(np.int64)
    excess = int(m.sum()) - T
    if excess:
        big = np.argsort(-m, kind="stable")[:abs(excess)]
        if excess > 0 and np.any(m[big] < 2):
            raise ValueError("alias table: too many cells for the fraction resolution")
        m[big] -= int(np.sign(excess))
    r = np.zeros(P, np.int64)
    r[:m.size] = m
    r = r.tolist()
    thr, alias = [S] * P, list(range(P))
    small = [i for i in range(P) if r[i] < S]
    large = [i for i in range(P) if r[i] >= S]
    while small and large:
        s, l = small.pop(), large[-1]
        thr[s], alias[s] = r[s], l
        r[l] -= S - r[s]
        if r[l] < S:
            small.append(large.pop())
    if small or any(r[i] != S for i in large):
        raise RuntimeError("alias table construction lost mass")
    return np.asarray(thr, np.int64), np.asarray(alias, np.int64), m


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
        """h(x, theta) = J(e^x, theta) e^x sin(theta) A(theta) / area: the sampled density in (ln p, theta). The default
        flux is evaluated as one exponential of 1.279 x - 3.175 ln(e^x + 2.68) + n ln(cos theta) (eq. 2 times e^x)."""
        if self.custom:
            p = xp.exp(x)
            return self.flux(p, theta, xp) * p * xp.sin(theta) * self.shape.weight(theta, xp)
        c, s = xp.maximum(xp.cos(theta), 0.0), xp.sin(theta)
        n = xp.maximum(N_FLOOR, N_ZERO - N_SLOPE * x)
        with np.errstate(divide="ignore"):
            lc = xp.log(c)                                     # -inf at the horizon: the flux is 0 there (n > 0)
        e = (FLUX_RISE + 1.0) * x + FLUX_INDEX * xp.log(xp.exp(x) + FLUX_SHIFT) + n * lc
        return FLUX_NORM * xp.exp(e) * s * self.shape.weight_cs(c, s)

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
        hb = np.maximum(hb, hx[:, s::s][:, :ny]).reshape(-1)  # [nx * ny], row-major (x, theta)
        mass = hb * (1.0 + self.margin) * self.dx * self.dt
        total = math.fsum(mass)
        if not total > 0:
            raise ValueError("the flux is zero over the generation ranges")
        # cell pick: an integer alias table over 2**bits slots; the bound is the one the table samples exactly
        ncell = nx * ny
        bits = max(1, (ncell - 1).bit_length())
        if bits > 24:
            raise ValueError("at most 2**24 cells")
        self._bits, self._frac_bits = bits, min(31, 40 - bits)
        thr, alias, m = _alias_table(mass / total, self._bits, self._frac_bits)
        self._thr, self._alias = thr.astype(np.uint32), alias.astype(np.int32)
        # the bound the table samples is K m; K is the smallest scale that keeps it above every sub-grid maximum
        # (the cells lowered by one unit only raise K, by at most one unit in 2**frac_bits; any margin >= 0 works)
        pos = m > 0
        K = float(np.max(hb[pos] / m[pos]))
        self.bound = K * m.astype(np.float64)
        self.bound_mass = K * float(1 << (self._bits + self._frac_bits)) * self.dx * self.dt
        # rate integral: Gauss-Legendre per cell
        g, w = np.polynomial.legendre.leggauss(QUAD)
        gx = (self.x_lo + self.dx * (np.arange(nx)[:, None] + 0.5 * (g[None, :] + 1))).reshape(-1)
        gt = (self.t_lo + self.dt * (np.arange(ny)[:, None] + 0.5 * (g[None, :] + 1))).reshape(-1)
        wx = np.tile(w, nx) * 0.5 * self.dx
        wt = np.tile(w, ny) * 0.5 * self.dt
        self.integral = float(np.einsum("i,ij,j->", wx, self.density(gx[:, None], gt[None, :], np), wt))
        self.efficiency = self.integral / self.bound_mass
        self._dev = {}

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
        with np.errstate(invalid="ignore"):
            q = self.density(x, t, np) / self.bound[cell]
        return float(np.max(np.where(self.bound[cell] > 0, q, 0.0)))

    # sampling -------------------------------------------------------------------------------------------------------
    def _tables(self, dt, xp):
        if xp is np:
            return self._thr, self._alias, self.bound.astype(dt)
        k = np.dtype(dt).name
        if k not in self._dev:
            self._dev[k] = (np.asarray(self._thr), np.asarray(self._alias), self.bound.astype(dt))
        return tuple(xp.asarray(v) for v in self._dev[k])

    def _attempt(self, state, a, dt, xp, tab):
        """Attempt a (int, or a traced integer scalar) of the muons with stream states `state`: (accepted, x, theta).
        float32: two draws, [slot | acceptance 24 | fraction] and [x 24 | theta 24]; float64: four (53-bit uniforms)."""
        thr, alias, bound = tab
        c0 = ATTEMPT0 + ATTEMPT_STRIDE * a
        hA = draw(state, c0, xp)
        slot = (hA >> np.uint64(64 - self._bits)).astype(xp.int32)
        frac = (hA & np.uint64((1 << self._frac_bits) - 1)).astype(xp.uint32)
        cell = xp.where(frac < thr[slot], slot, alias[slot])
        if dt == np.float32:
            hB = draw(state, c0 + 1, xp)
            ux, ut, ua = _u24(hB, 40, xp), _u24(hB, 16, xp), _u24(hA, 40 - self._bits, xp)
        else:
            ux, ut, ua = (_u53(draw(state, c0 + j, xp), xp) for j in (1, 2, 3))
        ny = self.grid[1]
        x = self.x_lo + ((cell // ny).astype(dt) + ux) * self.dx
        t = xp.minimum(self.t_lo + ((cell % ny).astype(dt) + ut) * self.dt, self.theta_range[1])
        acc = ua * bound[cell] < self.density(x, t, xp)
        return acc, x, t

    def sample(self, keys, dtype=None, xp=np, first_round=None, round_attempts=4, max_attempts=64, pending_cap=None):
        """Muons for uint64 keys [n] (particle_keys). dtype: float32 or float64 (default float64 on NumPy, the device
        float on JAX). With xp = jax.numpy it is jit-compatible (n static); see sampler(). A muon takes its first
        accepted attempt in 0, 1, ..., max_attempts - 1, so first_round, round_attempts and pending_cap (the device
        schedule) change the time, never the muons."""
        if xp is np:
            dt = np.dtype(np.float64 if dtype is None else dtype)
        else:
            from . import precision
            xp = _rng._xp(xp)
            dt = np.dtype(precision.FLOAT if dtype is None else dtype)
        if dt not in (np.float32, np.float64):
            raise ValueError(f"dtype must be float32 or float64, not {dt}")
        mx = int(max_attempts)
        if mx < 1:
            raise ValueError("max_attempts must be at least 1")
        state = stream_state(keys, xp)
        n = state.shape[0]
        tab = self._tables(dt, xp)
        if xp is np:
            x, t, done = np.zeros(n, dt), np.zeros(n, dt), np.zeros(n, bool)
            idx = np.arange(n)
            for a in range(mx):
                if idx.size == 0:
                    break
                acc, xa, ta = self._attempt(state[idx], a, dt, np, tab)
                sel = idx[acc]
                x[sel], t[sel], done[sel] = xa[acc], ta[acc], True
                idx = idx[~acc]
        else:
            x, t, done = self._device_rounds(state, dt, xp, tab, first_round, round_attempts, mx, pending_cap)
        return self._finish(state, x, t, done, dt, xp)

    def _device_rounds(self, state, dt, xp, tab, first_round, round_attempts, mx, pending_cap):
        """first_round attempts for every muon in one fused pass (default 1, the fastest on CPU and GPU); the muons still
        pending are compacted into pending_cap lanes, which run round_attempts attempts per loop step until each accepts
        or reaches max_attempts (an outer loop takes more lanes if more muons are pending)."""
        from jax import lax
        n = state.shape[0]
        if first_round is None:
            first_round = 1
        k1 = max(1, min(int(first_round), mx))
        acc, x, t = self._attempt(state, 0, dt, xp, tab)
        done = acc
        for a in range(1, k1):
            acc, xa, ta = self._attempt(state, a, dt, xp, tab)
            new = acc & ~done
            x, t, done = xp.where(new, xa, x), xp.where(new, ta, t), done | acc
        if k1 >= mx or n == 0:
            return xp.where(done, x, 0.0), xp.where(done, t, 0.0), done
        if pending_cap is None:
            est = n * max(1.0 - self.efficiency, 0.0) ** k1
            cap = int(2.0 * est + 8.0 * math.sqrt(est)) + 256
            cap = -(-cap // 256) * 256
        else:
            cap = int(pending_cap)
        cap = max(1, min(cap, n))
        ra = max(1, int(round_attempts))

        def inner_cond(c):
            d, _, _, a = c
            return (a < mx) & xp.any(~d)

        def inner_body(c, st):
            d, xc, tc, a = c
            for j in range(ra):
                acc, xa, ta = self._attempt(st, a + j, dt, xp, tab)
                new = acc & ~d & (a + j < mx)
                xc, tc, d = xp.where(new, xa, xc), xp.where(new, ta, tc), d | new
            return d, xc, tc, a + ra

        def outer_cond(s):
            return xp.any(~s[0] & ~s[3])

        def outer_body(s):
            done_, x_, t_, tried = s
            idx = xp.nonzero(~done_ & ~tried, size=cap, fill_value=n)[0]
            valid = idx < n
            st = state[xp.minimum(idx, n - 1)]
            init = (~valid, xp.zeros(cap, dt), xp.zeros(cap, dt), xp.asarray(k1, xp.int32))
            d, xc, tc, _ = lax.while_loop(inner_cond, lambda c: inner_body(c, st), init)
            dst = xp.where(d & valid, idx, n)                    # out of range: dropped
            x_ = x_.at[dst].set(xc, mode="drop")
            t_ = t_.at[dst].set(tc, mode="drop")
            done_ = done_.at[dst].set(True, mode="drop")
            tried = tried.at[idx].set(True, mode="drop")
            return done_, x_, t_, tried

        done, x, t, _ = lax.while_loop(outer_cond, outer_body, (done, x, t, xp.zeros(n, bool)))
        return xp.where(done, x, 0.0), xp.where(done, t, 0.0), done      # not accepted: x = theta = 0, as on the host

    def _finish(self, state, x, t, ok, dt, xp):
        """phi, charge and the point on the surface: float32 from [phi 24 | charge 24], [pos1 24 | pos2 24], [pos3 24]
        (half-sphere); float64 from one draw each."""
        if dt == np.float32:
            h0, h1 = draw(state, FINISH0, xp), draw(state, FINISH0 + 1, xp)
            u_phi, u_q, u1, u2 = _u24(h0, 40, xp), _u24(h0, 16, xp), _u24(h1, 40, xp), _u24(h1, 16, xp)

            def u3():
                return _u24(draw(state, FINISH0 + 2, xp), 40, xp)
        else:
            u_phi, u_q, u1, u2 = (_u53(draw(state, FINISH0 + j, xp), xp) for j in range(4))

            def u3():
                return _u53(draw(state, FINISH0 + 4, xp), xp)

        p = xp.exp(x)
        phi = self.phi_range[0] + (self.phi_range[1] - self.phi_range[0]) * u_phi
        charge = xp.where(u_q < self.p_plus, 1, -1).astype(xp.int8)
        st, ct, sp, cp = xp.sin(t), xp.cos(t), xp.sin(phi), xp.cos(phi)
        d = xp.stack([st * cp, st * sp, ct], axis=-1)               # direction the muon comes from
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
            half_disc = u3() * (1.0 + ct) < 1.0                     # shadow: half-disc with probability 1 / (1 + cos)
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
