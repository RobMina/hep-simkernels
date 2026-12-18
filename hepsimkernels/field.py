"""Ordered multi-map magnetic field bank (NumPy reference; field_jax.FieldBank is its device twin).

A bank holds regular-grid maps (a G4BL map, ehelix.read_g4bl, or any (lo, spacing, n, grid) of the same layout) in a
fixed order. A position takes the field of the first map whose closed box contains it; fields of overlapping maps are
never summed. A map may be stored for y >= 0 only and reflected (G4BL "extendY flip=By": B_y changes sign below
y = 0). Positions outside every map are reported as not covered (B = 0 there), so missing coverage is not silently
vacuum. Inside a map the interpolation is trilinear with half-open cells (ehelix.grid_field); the closed upper faces
of a map are interpolated in the last cell. The whole bank is multiplied by one scale factor.

ToroidalMap is the axisymmetric case (a magnetic horn): a purely azimuthal field B = B_phi(r, z) phi_hat stored as
r B_phi on an (r, z) grid. r B_phi is smooth (constant between conductors, zero on the axis), so its bilinear
interpolation divided by r keeps the 1/r shape of the field between conductors exact. Positions outside the grid are
not covered (B = 0 there); the whole map is multiplied by one scale (the current relative to the map's current, its
sign the polarity).

UniformRegions is the piecewise-constant case (a magnetised-iron spectrometer such as the DUNE TMS, whose simulation
uses uniform +-1 T regions): axis-aligned closed boxes, each with one constant B; a position takes the field of the
first box that contains it, B = 0 and not covered outside every box.

Units: positions in mm, fields in T. Experiment configuration (which maps, their order, the scale) is the caller's.
"""
from pathlib import Path

import numpy as np

from . import ehelix

REFLECT_Y = "extendY flip=By"      # G4BL header token of a map stored for y >= 0 with B_y odd in y
MU0_2PI = 2e-4                     # mu0 / (2 pi) [T mm / A]: r B_phi of a line current I is MU0_2PI I


def reflects_y(header_path):
    """True when a G4BL header declares the y reflection (REFLECT_Y)."""
    return REFLECT_Y in Path(header_path).read_text()


def unit_grid(n, grid):
    """Callable trilinear interpolation in grid units (index space) on a grid (nx, ny, nz, 3), zero outside.

    The eight corners are gathered at once and summed in a fixed order (dx, dy, dz) from a positive zero, so the sum
    does not depend on the batch."""
    n = np.asarray(n)
    corners = np.array([[dx, dy, dz] for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)])
    offsets = (corners[:, 0] * n[1] + corners[:, 1]) * n[2] + corners[:, 2]
    flat = np.asarray(grid).reshape(-1, 3)

    def field(x):
        uu = np.asarray(x, dtype=float)
        i = np.floor(uu).astype(int)
        inside = np.all((i >= 0) & (i < n - 1), axis=1)
        i = np.clip(i, 0, n - 2)
        f = uu - i
        wx, wy, wz = np.stack((1 - f, f), axis=1).transpose(2, 0, 1)
        weights = ((wx[:, :, None, None] * wy[:, None, :, None]) * wz[:, None, None, :]).reshape(-1, 8)
        base = (i[:, 0] * n[1] + i[:, 1]) * n[2] + i[:, 2]
        values = flat[base[:, None] + offsets]
        values *= weights[:, :, None]
        values[:, 0, :] += 0.0
        np.add.accumulate(values, axis=1, out=values)
        return np.where(inside[:, None], values[:, -1, :], 0.0)

    return field


class FieldBank:
    """Ordered first-containing field bank with coverage (see the module docstring).

    maps: iterable of (lo (3,), spacing (3,), n (3,), grid (nx, ny, nz, 3), reflect_y); scale: one factor for the
    bank. Attributes: maps (lo, hi, spacing, n, reflect_y, interpolator), scale, max_field_t (an upper bound of |B|
    over the bank, inf if a map holds a non-finite value)."""

    def __init__(self, maps, scale=1.0):
        if not np.isfinite(scale):
            raise ValueError("field scale must be finite")
        self.maps = []
        self.raw = []
        self._grid_max = []
        self._domains = []
        self.max_field_t = 0.0
        self.scale = float(scale)
        for lo, spacing, n, grid, reflect in maps:
            lo, spacing, n = np.asarray(lo, float), np.asarray(spacing, float), np.asarray(n, int)
            grid = np.asarray(grid)
            bound = abs(self.scale) * np.linalg.norm(np.max(np.abs(grid), axis=(0, 1, 2)))
            self.max_field_t = max(self.max_field_t, bound * (1 + 1e-12)) if np.isfinite(bound) else np.inf
            hi = lo + spacing * (n - 1)
            reflect = bool(reflect)
            if reflect and lo[1] != 0:
                raise ValueError("Y-reflected map must start at y=0")
            self.maps.append((lo, hi, spacing, n, reflect, unit_grid(n, grid)))
            self.raw.append((lo, spacing, n, grid, reflect))
            domain_lo = lo.copy()
            if reflect:
                domain_lo[1] = -hi[1]
            self._domains.append((domain_lo, hi))
            # the interpolation uses half-open cells; the closed upper faces are clipped into the last cell
            self._grid_max.append(np.nextafter((n - 1).astype(float), 0))
        if not self.maps:
            raise ValueError("field bank needs at least one map")

    @classmethod
    def from_g4bl(cls, headers, scale=1.0):
        """Bank of G4BL maps (.header + .bin) in the given order; the y reflection is read from each header."""
        return cls([(*ehelix.read_g4bl(str(h)), reflects_y(h)) for h in headers], scale)

    def evaluate(self, x):
        """(B (N, 3) [T], covered (N,)): first containing map, B_y flipped below y = 0 in a reflected map."""
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != 3 or not np.all(np.isfinite(x)):
            raise ValueError("positions must be finite N by 3")
        out, covered = np.zeros_like(x), np.zeros(len(x), bool)
        remaining = np.arange(len(x))
        for (lo, hi, spacing, n, reflect, interp), grid_max in zip(self.maps, self._grid_max):
            if not remaining.size:
                break
            pos = x[remaining]                     # later maps only see the rows no earlier map took
            if reflect:
                pos[:, 1] = np.abs(pos[:, 1])
            mask = np.all((pos >= lo) & (pos <= hi), axis=1)
            if mask.any():
                selected = remaining[mask]
                out[selected] = interp(np.clip((pos[mask] - lo) / spacing, 0, grid_max))
                if reflect:
                    out[selected, 1] *= np.where(x[selected, 1] < 0, -1.0, 1.0)
                covered[selected] = True
                remaining = remaining[~mask]
        return self.scale * out, covered

    def safety(self, x):
        """Lower bound [mm] of the distance to uncovered space (zero outside every map): the largest clearance to the
        faces of one containing map (a reflected map extends across y = 0). It does not certify that the selected map
        stays the same inside that sphere."""
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != 3 or not np.all(np.isfinite(x)):
            raise ValueError("positions must be finite N by 3")
        clearance = np.zeros(len(x))
        for lo, hi in self._domains:
            clearance = np.maximum(clearance, np.min(np.minimum(x - lo, hi - x), axis=1))
        return np.nextafter(clearance, 0.0)

    def __call__(self, x):
        return self.evaluate(x)[0]

    def device(self, dtype=None):
        """The device twin (field_jax.FieldBank) of the same maps and scale, floats in dtype (None: JAX default)."""
        from . import field_jax
        return field_jax.FieldBank(self.raw, self.scale, dtype)


def axis_r2(dtype):
    """r^2 [mm^2] at or below which a ToroidalMap takes a position as on the axis (B = 0): sqrt of the smallest
    normal number of dtype (about 1e-19 in float32, 1e-154 in float64), so that the 1 / r^2 of the field and of its
    derivatives stays finite (B there is the map's value at r < 3e-10 mm, of no physical consequence)."""
    return float(np.sqrt(np.finfo(dtype).tiny))


def toroidal_grid(z, r, rb):
    """Checked (z (nz,), r (nr,), rb (nz, nr)) of a ToroidalMap as float64 arrays and the bound of |B| [T] of the
    unscaled map. z: uniform, increasing [mm]; r: strictly increasing, r[0] >= 0 [mm]; rb: r B_phi [T mm], finite.

    The bilinear interpolant of rb divided by r is, on each cell, monotone in r at fixed z and linear in z at fixed r,
    so |B| on the cell is largest at one of its corners: the bound is the largest |rb| / r over the nodes with r > 0
    (times 1 + 1e-12, the float64 rounding; a float32 evaluation can exceed it by about 1e-7 relative). A node on the axis (r = 0) with rb != 0 makes B unbounded near the axis (inf)."""
    z, r, rb = np.asarray(z, float), np.asarray(r, float), np.asarray(rb, float)
    if z.ndim != 1 or r.ndim != 1 or z.size < 2 or r.size < 2 or rb.shape != (z.size, r.size):
        raise ValueError("toroidal map needs z (nz >= 2,), r (nr >= 2,) and rb (nz, nr)")
    if not (np.all(np.isfinite(z)) and np.all(np.isfinite(r)) and np.all(np.isfinite(rb))):
        raise ValueError("toroidal map must be finite")
    dz = np.diff(z)
    if np.any(dz <= 0) or np.ptp(dz) > 1e-9 * abs(dz[0]) * z.size:
        raise ValueError("toroidal map z grid must be uniform and increasing")
    if r[0] < 0 or np.any(np.diff(r) <= 0):
        raise ValueError("toroidal map r grid must be strictly increasing from r >= 0")
    on_axis = r == 0
    if np.any(rb[:, on_axis] != 0):
        bound = np.inf
    else:
        bound = float(np.max(np.abs(rb[:, ~on_axis]) / r[~on_axis], initial=0.0)) * (1 + 1e-12)
    return z, r, rb, bound


def ideal_toroid(z_lo, z_hi, r_in, r_out, current_a, dz=10.0, dr=0.5, r_max=None):
    """(z, r, rb) of an ideal horn for tests and examples: rb = MU0_2PI current_a at the nodes with r_in < r < r_out and
    z_lo < z < z_hi, zero at the others (no conductor thickness); grid steps dz, dr [mm] from r = 0 to r_max (default
    2 r_out) and 5 dz past each end. The interpolated field is exactly B_phi = MU0_2PI current_a / r in the cells
    whose nodes are all inside (r_in + dr <= r <= r_out - dr and z_lo + dz <= z <= z_hi - dz with the bounds on
    nodes) and ramps over one cell at each conductor and end."""
    r_max = 2 * r_out if r_max is None else r_max
    z = z_lo - 5 * dz + dz * np.arange(int(round((z_hi - z_lo) / dz)) + 11)
    r = dr * np.arange(int(round(r_max / dr)) + 1)
    inside = (z[:, None] > z_lo) & (z[:, None] < z_hi) & (r[None] > r_in) & (r[None] < r_out)
    return z, r, np.where(inside, MU0_2PI * current_a, 0.0)


class ToroidalMap:
    """Axisymmetric azimuthal field from r B_phi on an (r, z) grid (see the module docstring); the axis is z.

    z (nz,): uniform grid [mm]; r (nr,): increasing radii [mm], r[0] >= 0 (r[0] = 0 covers the axis); rb (nz, nr):
    r B_phi [T mm] at scale 1; scale: one factor (e.g. the current over the map's current). Inside the closed box
    z[0] <= z <= z[-1], r[0] <= r <= r[-1] the value is bilinear in (r, z) with half-open cells (closed upper faces
    in the last cell) and B = scale rb(r, z) phi_hat / r, zero on the axis (r^2 <= axis_r2); outside, B = 0 and not
    covered.

    Attributes: z, r, rb, scale, max_field_unscaled_t (toroidal_grid's bound of the unscaled map) and max_field_t
    (|scale| times it, inf for a map with field on the axis)."""

    def __init__(self, z, r, rb, scale=1.0):
        if not np.isfinite(scale):
            raise ValueError("field scale must be finite")
        self.z, self.r, self.rb, self.max_field_unscaled_t = toroidal_grid(z, r, rb)
        self.scale = float(scale)
        self.max_field_t = (np.inf if not np.isfinite(self.max_field_unscaled_t)
                            else abs(self.scale) * self.max_field_unscaled_t)
        self._dz = self.z[1] - self.z[0]
        self._gmax_z = np.nextafter(float(self.z.size - 1), 0)

    def evaluate(self, x):
        """(B (N, 3) [T], covered (N,)) at positions x (N, 3) [mm]."""
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != 3 or not np.all(np.isfinite(x)):
            raise ValueError("positions must be finite N by 3")
        r2 = x[:, 0] ** 2 + x[:, 1] ** 2
        on = r2 > axis_r2(np.float64)
        rr = np.sqrt(r2)
        covered = (x[:, 2] >= self.z[0]) & (x[:, 2] <= self.z[-1]) & (rr >= self.r[0]) & (rr <= self.r[-1])
        u = np.clip((x[:, 2] - self.z[0]) / self._dz, 0, self._gmax_z)
        iz = np.minimum(np.floor(u).astype(int), self.z.size - 2)
        fz = u - iz
        ir = np.clip(np.searchsorted(self.r, rr, side="right") - 1, 0, self.r.size - 2)
        r0, r1 = self.r[ir], self.r[ir + 1]
        fr = np.clip((rr - r0) / (r1 - r0), 0, 1)
        rb = self.rb
        v = ((1 - fz) * ((1 - fr) * rb[iz, ir] + fr * rb[iz, ir + 1])
             + fz * ((1 - fr) * rb[iz + 1, ir] + fr * rb[iz + 1, ir + 1]))
        v = np.where(covered & on, v, 0.0) / np.where(on, r2, 1.0)
        b = np.stack([-x[:, 1] * v, x[:, 0] * v, np.zeros_like(v)], axis=1)
        return self.scale * b, covered

    def safety(self, x):
        """Lower bound [mm] of the distance to uncovered space (zero outside the map): the clearance to the end planes
        and to the radial limits (r[0] only when it is above the axis)."""
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != 3 or not np.all(np.isfinite(x)):
            raise ValueError("positions must be finite N by 3")
        rr = np.hypot(x[:, 0], x[:, 1])
        c = np.minimum(np.minimum(x[:, 2] - self.z[0], self.z[-1] - x[:, 2]), self.r[-1] - rr)
        if self.r[0] > 0:
            c = np.minimum(c, rr - self.r[0])
        return np.nextafter(np.maximum(c, 0.0), 0.0)

    def __call__(self, x):
        return self.evaluate(x)[0]

    def device(self, dtype=None):
        """The device twin (field_jax.ToroidalMap) of the same map and scale, floats in dtype (None: JAX default)."""
        from . import field_jax
        return field_jax.ToroidalMap(self.z, self.r, self.rb, self.scale, dtype)


def uniform_regions(lo, hi, b):
    """Checked (lo (R, 3), hi (R, 3), b (R, 3)) of UniformRegions as float64 arrays: finite, lo <= hi per axis, at
    least one region."""
    lo, hi, b = (np.atleast_2d(np.asarray(a, float)) for a in (lo, hi, b))
    if lo.ndim != 2 or lo.shape[1] != 3 or lo.shape != hi.shape or lo.shape != b.shape or not len(lo):
        raise ValueError("uniform regions need lo, hi and B of shape (R, 3), R >= 1")
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(np.isfinite(b))):
        raise ValueError("uniform regions must be finite")
    if np.any(lo > hi):
        raise ValueError("uniform regions need lo <= hi on every axis")
    return lo, hi, b


class UniformRegions:
    """Constant fields in axis-aligned boxes (see the module docstring): region r is the closed box [lo[r], hi[r]]
    [mm] with field b[r] [T]; the first region (in the given order) that contains a position gives its field, times
    one scale. Outside every region B = 0 and the position is not covered (field.FieldBank's convention: a stepper
    that only needs B takes B = 0 there, which is the field of the gaps between magnetised plates).

    Attributes: lo, hi, b (R, 3) float64, scale, max_field_t (|scale| times the largest |b[r]|)."""

    def __init__(self, lo, hi, b, scale=1.0):
        if not np.isfinite(scale):
            raise ValueError("field scale must be finite")
        self.lo, self.hi, self.b = uniform_regions(lo, hi, b)
        self.scale = float(scale)
        self.max_field_t = abs(self.scale) * float(np.max(np.linalg.norm(self.b, axis=1)))

    def evaluate(self, x):
        """(B (N, 3) [T], covered (N,)) at positions x (N, 3) [mm]."""
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != 3 or not np.all(np.isfinite(x)):
            raise ValueError("positions must be finite N by 3")
        inside = np.all((x[:, None, :] >= self.lo) & (x[:, None, :] <= self.hi), axis=2)      # (N, R)
        covered = inside.any(axis=1)
        k = np.argmax(inside, axis=1)
        return self.scale * np.where(covered[:, None], self.b[k], 0.0), covered

    def safety(self, x):
        """Lower bound [mm] of the distance at which the field can change: the clearance to the faces of the region
        that gives the field (zero outside every region; with the first containing region giving the field, a region
        listed before it may cut in earlier, so this is a bound only when the regions do not overlap)."""
        x = np.asarray(x, dtype=float)
        inside = np.all((x[:, None, :] >= self.lo) & (x[:, None, :] <= self.hi), axis=2)
        k = np.argmax(inside, axis=1)
        c = np.min(np.minimum(x - self.lo[k], self.hi[k] - x), axis=1)
        return np.nextafter(np.where(inside.any(axis=1), np.maximum(c, 0.0), 0.0), 0.0)

    def __call__(self, x):
        return self.evaluate(x)[0]

    def device(self, dtype=None):
        """The device twin (field_jax.UniformRegions) of the same regions and scale, floats in dtype (None: JAX
        default)."""
        from . import field_jax
        return field_jax.UniformRegions(self.lo, self.hi, self.b, self.scale, dtype)
