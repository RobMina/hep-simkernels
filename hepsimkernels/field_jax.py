"""Field maps on the device: the JAX twin of ehelix.grid_field and of the ordered bank field.FieldBank.

  * GridMap, grid_map, grid_field: one regular-grid map (G4BL layout), trilinear with half-open cells, zero outside
    (ehelix.grid_field);
  * first_containing: a tuple of GridMaps where the first map whose half-open box contains a position gives its field
    (no coverage, no reflection: a lookup for callers that only need B);
  * FieldBank: field.FieldBank on the device (closed map boxes, the G4BL y reflection, coverage, one scale): one
    gather per corner from the concatenated grids, so the cost does not grow with the number of maps. A FieldBank
    (and every subclass) is a JAX pytree whose leaves are its arrays, the field values and the scale included, so a
    jitted function can take the bank, or a bank with_grid / with_scale of traced arguments, without recompiling when
    those values change, and differentiate through them;
  * UniformRegions: field.UniformRegions on the device (constant fields in axis-aligned boxes, first containing box
    wins), a pytree whose leaves are the boxes, the fields and the scale;
  * ToroidalMap: field.ToroidalMap on the device (an axisymmetric azimuthal field from r B_phi on an (r, z) grid, as
    in a magnetic horn), a FieldBank subclass that shares its pytree, with_grid and with_scale, so the horn current
    can be a traced, differentiable argument.

The kernels compute in the dtype of the grids and positions given to them; pass float32 grids for a float32 chain.
"""
from functools import partial
from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp

from . import ehelix
from .field import axis_r2, reflects_y, toroidal_grid, uniform_regions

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


_ARRAY_FIELDS = ("lo", "sp", "hi", "n", "gmax", "base", "reflect", "grid", "scale")


def _is_array(v):
    return isinstance(v, (jax.Array, jax.core.Tracer, np.ndarray))


class FieldBank:
    """field.FieldBank on the device: B and coverage with fixed first-containing precedence (closed map boxes) and
    the B_y flip of reflected maps below y = 0, times one scale.

    maps: list of (lo, spacing, n, grid (nx, ny, nz, 3), reflect_y), as field.FieldBank. The grids are concatenated
    into one device array (`grid`); with_grid gives the same bank reading a traced copy of it, so a jitted chain can
    take the maps as an argument instead of compiling them in as constants; with_scale does the same for the scale.
    dtype: of the floating arrays; None takes the JAX default in force at construction (a chain that sets its float
    through a JAX x64 scope builds the bank inside that scope).

    Attributes: lo, sp, hi (maps, 3) [mm] box corners and spacing; n (maps, 3) points per axis; gmax (maps, 3) the
    largest cell coordinate; base (maps,) offset of each map in grid; reflect (maps,) the G4BL y reflection; grid
    (points, 3) [T] the unscaled field values; scale: a 0-d array in the dtype of grid (so a float32 bank stays
    float32); max_field_t [T]: a Python float, an upper bound of |B| at the construction scale (|scale| times
    max_field_unscaled_t, the bound of the unscaled grids, inf when the grids are not finite), for step-size limits on
    the host (a property; inf inside a trace).

    Pytree: FieldBank and every subclass (registered in __init_subclass__) flatten to their array attributes (the
    children: lo, sp, hi, n, gmax, base, reflect, grid, scale, then any further array attribute a subclass adds, by
    name; a subclass may declare them in _LEAVES) and keep the other attributes (max_field_unscaled_t, a subclass's
    own) as auxiliary data,
    hashed and compared by value: two banks that differ only in their arrays share one compiled program, and a bank
    passed to a jitted function is traced, not compiled in. A subclass's non-array attributes must therefore be
    hashable (numbers, strings, tuples) and hold no arrays. Unflattening rebuilds the bank without calling __init__.
    Some leaves are integer or boolean index arrays (n, base, reflect), so differentiate through with_grid /
    with_scale (floating arguments), not with jax.grad over the bank itself."""

    _LEAVES = _ARRAY_FIELDS    # leaf attributes; a subclass with arrays of its own may extend it (see _flatten_bank)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        jax.tree_util.register_pytree_node(cls, _flatten_bank, partial(_unflatten_bank, cls))

    def __init__(self, maps, scale=1.0, dtype=None):
        if not maps:
            raise ValueError("field bank needs at least one map")
        scale = float(scale)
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
        # the largest cell coordinate, just below n - 1 in the bank's own float (a float64 nextafter cast to float32
        # rounds back up to n - 1 and lets a point on the upper face read past its map)
        fdt = np.dtype(self.lo.dtype)
        self.gmax = jnp.asarray(np.nextafter((np.array(n) - 1).astype(fdt), fdt.type(0)), fdt)
        self.base = jnp.asarray(np.array(base))
        self.reflect = jnp.asarray(np.array(refl))
        self.grid = jnp.asarray(np.concatenate(flats), dtype)
        self.scale = jnp.asarray(scale, self.grid.dtype)
        bound = max(np.linalg.norm(np.max(np.abs(f), axis=0)) for f in flats)
        # as field.FieldBank: a non-finite grid has no bound (inf; a NaN would also break the jit cache's aux compare)
        self.max_field_unscaled_t = float(bound) if np.isfinite(bound) else np.inf

    @property
    def max_field_t(self):
        """An upper bound of |B| [T] at the bank's scale (a Python float, for step-size limits on the host):
        |scale| x max_field_unscaled_t, with the scale as the bank holds it (in its float). Inside a trace the scale has
        no value and the bound is inf (unknown): a caller that sizes steps there must bound the scale itself."""
        if isinstance(self.scale, jax.core.Tracer) or not np.isfinite(self.max_field_unscaled_t):
            return np.inf
        return abs(float(self.scale)) * self.max_field_unscaled_t

    @classmethod
    def from_g4bl(cls, headers, scale=1.0, dtype=None):
        """Bank of G4BL maps in the given order; the y reflection is read from each header."""
        return cls([(*ehelix.read_g4bl(str(h)), reflects_y(h)) for h in headers], scale, dtype)

    def with_grid(self, grid):
        """The same bank reading its field values from `grid` (e.g. a traced argument of a jitted function). A grid in
        another float converts the bank's floating arrays (box corners, spacing, scale; gmax recomputed in that float,
        where n - 1 must round down) so the bank evaluates in the grid's float."""
        out = object.__new__(type(self))
        out.__dict__.update(self.__dict__)
        out.grid = grid
        dt = getattr(grid, "dtype", None)
        if dt is not None and jnp.issubdtype(dt, jnp.floating) and dt != self.grid.dtype:
            out.lo, out.sp, out.hi, out.scale = (a.astype(dt) for a in (self.lo, self.sp, self.hi, self.scale))
            npdt = np.dtype(dt)
            out.gmax = jnp.asarray(np.nextafter((np.asarray(self.n) - 1).astype(npdt), npdt.type(0)), dt)
        return out

    def with_scale(self, scale):
        """The same bank times `scale` (a number, a 0-d array or a traced argument of a jitted function) in place of
        its own scale, cast to the bank's float (the dtype of grid: a float32 bank given a float64 scale stays
        float32). The scale is a leaf, not static data: banks of any scale share one compiled program, and
        max_field_t follows the scale (inf while it is traced)."""
        out = object.__new__(type(self))
        out.__dict__.update(self.__dict__)
        out.scale = jnp.asarray(scale).astype(self.grid.dtype)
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


_LEAF_KEYS = "_pytree_leaf_keys"     # set by unflatten: the leaf names of the tree a bank was rebuilt from


def _flatten_bank(bank):
    """(children, aux) of a FieldBank: the leaf attributes in a fixed order; aux = (their names, the other attributes
    as sorted (name, value) pairs).

    Leaves, by presence and not by value (JAX re-flattens trees whose leaves are placeholders: vmap's in_axes,
    eval_shape): the class's declared ``_LEAVES`` that the bank has, then the names a rebuilt bank inherited from the
    tree it came from, then any other array attribute by name."""
    d = bank.__dict__
    declared = type(bank)._LEAVES
    keys = tuple(k for k in declared if k in d)
    keys += tuple(k for k in d.get(_LEAF_KEYS, ()) if k not in keys and k in d)
    keys += tuple(sorted(k for k, v in d.items() if k not in keys and k != _LEAF_KEYS and _is_array(v)))
    static = tuple(sorted((k, v) for k, v in d.items() if k not in keys and k != _LEAF_KEYS))
    for k, v in static:
        if any(_is_array(leaf) for leaf in jax.tree_util.tree_leaves(v)):
            raise TypeError(f"{type(bank).__name__}.{k} holds arrays inside a container: a FieldBank's arrays must be "
                            "attributes of their own (leaves); containers of arrays cannot be static data")
    return tuple(d[k] for k in keys), (keys, static)


def _unflatten_bank(cls, aux, children):
    """The bank of class cls from _flatten_bank's output, without __init__ (the leaves may be tracers or JAX's
    placeholders); it remembers its leaf names, so flattening it again gives the same tree whatever its leaves hold."""
    keys, static = aux
    out = object.__new__(cls)
    out.__dict__.update(static)
    out.__dict__.update(zip(keys, children))
    out.__dict__[_LEAF_KEYS] = keys
    return out


jax.tree_util.register_pytree_node(FieldBank, _flatten_bank, partial(_unflatten_bank, FieldBank))


class ToroidalMap(FieldBank):
    """field.ToroidalMap on the device: B = scale rb(r, z) phi_hat / r about the z axis, bilinear in (r, z), zero and
    not covered outside the grid's closed box, zero on the axis (r^2 <= field.axis_r2 of the float, which keeps the
    derivatives finite next to it).

    z (nz,) uniform [mm], r (nr,) increasing from r[0] >= 0 [mm], rb (nz, nr) r B_phi [T mm] at scale 1 (checked by
    field.toroidal_grid); scale: one factor; dtype: of the floating arrays (None: the JAX default in force).

    It is a FieldBank subclass for the pytree, with_grid and with_scale, not a multi-map bank: its arrays are grid
    (the (nz, nr) table rb), scale (0-d, dtype of grid), r, z0, dz and zhi = z[-1] (0-d), all leaves; max_field_unscaled_t
    (field.toroidal_grid's bound, inf with field on the axis) is static data and max_field_t FieldBank's property.
    with_grid takes a traced (nz, nr) table, with_scale a traced scale (the horn current), both differentiable."""

    _LEAVES = FieldBank._LEAVES + ("dz", "r", "z0", "zhi")

    def __init__(self, z, r, rb, scale=1.0, dtype=None):
        scale = float(scale)
        if not np.isfinite(scale):
            raise ValueError("field scale must be finite")
        z, r, rb, bound = toroidal_grid(z, r, rb)
        self.grid = jnp.asarray(rb, dtype)
        dt = self.grid.dtype
        self.r = jnp.asarray(r, dt)
        self.z0 = jnp.asarray(z[0], dt)
        self.dz = jnp.asarray(z[1] - z[0], dt)
        self.zhi = jnp.asarray(z[-1], dt)
        self.scale = jnp.asarray(scale, dt)
        self.max_field_unscaled_t = float(bound)

    @classmethod
    def from_g4bl(cls, headers, scale=1.0, dtype=None):
        raise TypeError("ToroidalMap is built from (z, r, rb), not from G4BL maps")

    def with_grid(self, grid):
        """The same map reading its r B_phi table from `grid` (e.g. a traced argument of a jitted function). A table in
        another float converts the scale and the coordinates (r, z0, dz, zhi) too, so a float32 table in a float64 map
        evaluates in float32 (FieldBank.with_grid converts a bank's box arrays, which a ToroidalMap does not have)."""
        out = object.__new__(type(self))
        out.__dict__.update(self.__dict__)
        out.grid = grid
        dt = getattr(grid, "dtype", None)
        if dt is not None and jnp.issubdtype(dt, jnp.floating) and dt != self.grid.dtype:
            for k in ("scale", "r", "z0", "dz", "zhi"):
                setattr(out, k, getattr(self, k).astype(dt))
        return out

    def evaluate(self, x):
        """(B (N, 3) [T], covered (N,)) at positions x (N, 3) [mm]."""
        nz, nr = self.grid.shape
        dt = jnp.result_type(x, self.grid)
        r2 = x[:, 0] ** 2 + x[:, 1] ** 2
        on = r2 > axis_r2(dt)
        r2s = jnp.where(on, r2, 1)
        rr = jnp.where(on, jnp.sqrt(r2s), 0)
        covered = (x[:, 2] >= self.z0) & (x[:, 2] <= self.zhi) & (rr >= self.r[0]) & (rr <= self.r[-1])
        gmax = jnp.asarray(np.nextafter(np.asarray(nz - 1, dt), np.asarray(0, dt)), dt)
        u = jnp.clip((x[:, 2] - self.z0) / self.dz, 0, gmax)
        iz = jnp.minimum(jnp.floor(u).astype(jnp.int32), nz - 2)
        fz = u - iz
        ir = jnp.clip(jnp.searchsorted(self.r, rr, side="right") - 1, 0, nr - 2)
        r0, r1 = self.r[ir], self.r[ir + 1]
        fr = jnp.clip((rr - r0) / (r1 - r0), 0, 1)
        g = self.grid
        v = ((1 - fz) * ((1 - fr) * g[iz, ir] + fr * g[iz, ir + 1])
             + fz * ((1 - fr) * g[iz + 1, ir] + fr * g[iz + 1, ir + 1]))
        v = jnp.where(covered & on, v, 0) / r2s
        b = jnp.stack([-x[:, 1] * v, x[:, 0] * v, jnp.zeros_like(v)], axis=1)
        return self.scale * b, covered


@jax.tree_util.register_pytree_node_class
class UniformRegions:
    """field.UniformRegions on the device: region r is the closed box [lo[r], hi[r]] [mm] with the constant field b[r]
    [T]; the first containing region gives B (times scale), B = 0 and not covered outside every region.

    A pytree: lo, hi, b (R, 3) and scale (0-d) are leaves (traced when passed to a jitted function, so the fields can
    be differentiable arguments); max_field_unscaled_t is static. dtype: of the floating arrays (None: the JAX default
    in force)."""

    def __init__(self, lo, hi, b, scale=1.0, dtype=None):
        scale = float(scale)
        if not np.isfinite(scale):
            raise ValueError("field scale must be finite")
        lo, hi, b = uniform_regions(lo, hi, b)
        self.lo, self.hi, self.b = (jnp.asarray(a, dtype) for a in (lo, hi, b))
        self.scale = jnp.asarray(scale, self.b.dtype)
        self.max_field_unscaled_t = float(np.max(np.linalg.norm(b, axis=1)))

    @property
    def max_field_t(self):
        """|scale| x the largest |b| [T] (a Python float; inf while the scale is traced)."""
        if isinstance(self.scale, jax.core.Tracer):
            return np.inf
        return abs(float(self.scale)) * self.max_field_unscaled_t

    def tree_flatten(self):
        return (self.lo, self.hi, self.b, self.scale), (self.max_field_unscaled_t,)

    @classmethod
    def tree_unflatten(cls, aux, children):
        out = object.__new__(cls)
        out.lo, out.hi, out.b, out.scale = children
        (out.max_field_unscaled_t,) = aux
        return out

    def evaluate(self, x):
        """(B (N, 3) [T], covered (N,)) at positions x (N, 3) [mm]."""
        inside = jnp.all((x[:, None, :] >= self.lo) & (x[:, None, :] <= self.hi), axis=2)     # (N, R)
        covered = jnp.any(inside, axis=1)
        k = jnp.argmax(inside, axis=1)
        return self.scale * jnp.where(covered[:, None], self.b[k], 0.0), covered

    def __call__(self, x):
        return self.evaluate(x)[0]
