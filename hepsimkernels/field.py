"""Ordered multi-map magnetic field bank (NumPy reference; field_jax.FieldBank is its device twin).

A bank holds regular-grid maps (a G4BL map, ehelix.read_g4bl, or any (lo, spacing, n, grid) of the same layout) in a
fixed order. A position takes the field of the first map whose closed box contains it; fields of overlapping maps are
never summed. A map may be stored for y >= 0 only and reflected (G4BL "extendY flip=By": B_y changes sign below
y = 0). Positions outside every map are reported as not covered (B = 0 there), so missing coverage is not silently
vacuum. Inside a map the interpolation is trilinear with half-open cells (ehelix.grid_field); the closed upper faces
of a map are interpolated in the last cell. The whole bank is multiplied by one scale factor.

Units: positions in mm, fields in T. Experiment configuration (which maps, their order, the scale) is the caller's.
"""
from pathlib import Path

import numpy as np

from . import ehelix

REFLECT_Y = "extendY flip=By"      # G4BL header token of a map stored for y >= 0 with B_y odd in y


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
