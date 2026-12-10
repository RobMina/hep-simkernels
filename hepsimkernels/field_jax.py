"""Field maps on the device: the JAX twin of ehelix.grid_field and of the ordered bank field.FieldBank.

  * GridMap, grid_map, grid_field: one regular-grid map (G4BL layout), trilinear with half-open cells, zero outside
    (ehelix.grid_field);
  * first_containing: a tuple of GridMaps where the first map whose half-open box contains a position gives its field
    (no coverage, no reflection: a lookup for callers that only need B);
  * FieldBank: field.FieldBank on the device (closed map boxes, the G4BL y reflection, coverage, one scale): one
    gather per corner from the concatenated grids, so the cost does not grow with the number of maps.

The kernels compute in the dtype of the grids and positions given to them; pass float32 grids for a float32 chain.
"""
from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp

from . import ehelix
from .field import reflects_y

jax.config.update("jax_enable_x64", True)   # 64-bit indices and the float64 mode; floats follow the inputs


class GridMap(NamedTuple):
    lo: object      # (3,) grid origin [mm]
    d: object       # (3,) spacing [mm]
    n: object       # (3,) int points per axis
    B: object       # (nx, ny, nz, 3) [T]


def grid_map(lo, d, n, B, dtype=None, index_dtype=None):
    """GridMap as device arrays (dtype: of the floats, default as given; index_dtype: of n, default as given)."""
    return GridMap(jnp.asarray(lo, dtype), jnp.asarray(d, dtype), jnp.asarray(n, index_dtype), jnp.asarray(B, dtype))


def read_g4bl(header_path, dtype=None):
    """GridMap of a G4BL map (ehelix.read_g4bl, with the experiment's MAP_SCALE hook applied in float64)."""
    return grid_map(*ehelix.read_g4bl(header_path), dtype=dtype)


def grid_field(fm, pos):
    """B [T] at positions pos (N, 3) [mm] from one GridMap; zero outside the grid (ehelix.grid_field)."""
    u = (pos - fm.lo) / fm.d
    i = jnp.floor(u).astype(jnp.int32)
    inside = jnp.all((i >= 0) & (i < fm.n - 1), axis=-1)
    i = jnp.clip(i, 0, fm.n - 2)
    f = u - i
    out = jnp.zeros(pos.shape, fm.B.dtype)
    for dx in (0, 1):
        wx = f[:, 0] if dx else 1 - f[:, 0]
        for dy in (0, 1):
            wy = f[:, 1] if dy else 1 - f[:, 1]
            for dz in (0, 1):
                wz = f[:, 2] if dz else 1 - f[:, 2]
                out = out + (wx * wy * wz)[:, None] * fm.B[i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz]
    return jnp.where(inside[:, None], out, 0.0)


def first_containing(maps, x, const=None):
    """B [T] (dtype of x) of the first GridMap of `maps` whose half-open box [lo, lo + d (n - 1)) contains each
    position; zero where none does. Empty `maps`: the constant field `const` everywhere."""
    if not maps:
        return jnp.broadcast_to(jnp.asarray(const, x.dtype), x.shape)
    out = jnp.zeros(x.shape, x.dtype)
    todo = jnp.ones(x.shape[0], bool)
    for fm in maps:
        hi = fm.lo + fm.d * (fm.n - 1).astype(x.dtype)
        inside = todo & jnp.all((x >= fm.lo) & (x < hi), axis=1)
        out = jnp.where(inside[:, None], grid_field(fm, x), out)
        todo = todo & ~inside
    return out


class FieldBank:
    """field.FieldBank on the device: B and coverage with fixed first-containing precedence (closed map boxes) and
    the B_y flip of reflected maps below y = 0, times one scale.

    maps: list of (lo, spacing, n, grid (nx, ny, nz, 3), reflect_y), as field.FieldBank. The grids are concatenated
    into one device array (`grid`); with_grid gives the same bank reading a traced copy of it, so a jitted chain can
    take the maps as an argument instead of compiling them in as constants. dtype: of the floating arrays; None takes
    the JAX default in force at construction (a chain that sets its float through a JAX x64 scope builds the bank
    inside that scope)."""

    def __init__(self, maps, scale=1.0, dtype=None):
        if not maps:
            raise ValueError("field bank needs at least one map")
        self.scale = float(scale)
        lo, sp, n, hi, base, refl, flats = [], [], [], [], [], [], []
        offset = 0
        for l, d, nn, g, r in maps:
            l, d, nn = np.asarray(l, float), np.asarray(d, float), np.asarray(nn, int)
            if r and l[1] != 0:
                raise ValueError("Y-reflected map must start at y=0")
            lo.append(l), sp.append(d), n.append(nn), hi.append(l + d * (nn - 1)), refl.append(bool(r))
            base.append(offset)
            flats.append(np.asarray(g, float).reshape(-1, 3))
            offset += flats[-1].shape[0]
        self.lo, self.sp, self.hi = (jnp.asarray(np.array(a), dtype) for a in (lo, sp, hi))
        self.n = jnp.asarray(np.array(n))
        self.gmax = jnp.asarray(np.nextafter((np.array(n) - 1).astype(float), 0), dtype)
        self.base = jnp.asarray(np.array(base))
        self.reflect = jnp.asarray(np.array(refl))
        self.grid = jnp.asarray(np.concatenate(flats), dtype)
        self.max_field_t = float(abs(self.scale) * max(np.linalg.norm(np.max(np.abs(f), axis=0)) for f in flats))

    @classmethod
    def from_g4bl(cls, headers, scale=1.0, dtype=None):
        """Bank of G4BL maps in the given order; the y reflection is read from each header."""
        return cls([(*ehelix.read_g4bl(str(h)), reflects_y(h)) for h in headers], scale, dtype)

    def with_grid(self, grid):
        """The same bank reading its field values from `grid` (e.g. a traced argument of a jitted function)."""
        out = object.__new__(type(self))
        out.__dict__.update(self.__dict__)
        out.grid = grid
        return out

    def evaluate(self, x):
        """(B (N, 3) [T], covered (N,)) at positions x (N, 3) [mm]."""
        pos = jnp.where(self.reflect[None, :, None],
                        jnp.stack([x[:, 0], jnp.abs(x[:, 1]), x[:, 2]], 1)[:, None, :], x[:, None, :])
        inmap = jnp.all((pos >= self.lo) & (pos <= self.hi), axis=2)           # (N, maps)
        covered = jnp.any(inmap, axis=1)
        k = jnp.argmax(inmap, axis=1)
        u = jnp.clip((pos[jnp.arange(x.shape[0]), k] - self.lo[k]) / self.sp[k], 0, self.gmax[k])
        i = jnp.floor(u).astype(jnp.int64)
        f = u - i
        n = self.n[k]
        b = jnp.zeros_like(x)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
                         * (f[:, 2] if dz else 1 - f[:, 2]))
                    j = ((i[:, 0] + dx) * n[:, 1] + i[:, 1] + dy) * n[:, 2] + i[:, 2] + dz
                    b = b + w[:, None] * self.grid[self.base[k] + j]
        flip = self.reflect[k] & (x[:, 1] < 0)
        b = b.at[:, 1].multiply(jnp.where(flip, -1.0, 1.0))
        return self.scale * jnp.where(covered[:, None], b, 0.0), covered

    def __call__(self, x):
        return self.evaluate(x)[0]
