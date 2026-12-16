"""A box lattice of identical cells, each holding one nested navigator in the cell's frame.

``BoxLattice(nav, origin, pitch, shape, xp=numpy)`` places copies of one cell on a regular, axis-aligned grid: cell
(i, j, k) is centred at origin + (i, j, k) * pitch, for 0 <= i, j, k < shape. ``nav`` describes one cell in a frame
centred on the cell: a csg.NestedNavigator on the host (xp=numpy) or a csg_jax.DeviceNestedNavigator on the device
(xp=jax.numpy), and anything else with the same ``locate(x)`` and ``next_boundary(x, u, smax, push)``. Its volumes
must lie inside the cell box (|x| <= pitch / 2 per axis); the rest of the cell is its label 0. A lattice of detector
modules (with their walls) is one nest the size of a module, at a cost per lane that does not grow with the number of
modules, where one nest of every module would cost every module's volumes on every lane.

- ``cell(x)``: (ijk [N, 3], flat [N] cell index, -1 outside the lattice; inside [N]).
- ``centre(ijk)`` and ``to_cell(x, ijk)``: a cell's centre and a position in its frame.
- ``locate(x)``: (flat, label) of each point, label in ``nav.labels`` (0 outside the lattice).
- ``next_boundary(x, u, smax, push=None)``: (flat, label, distance) of a step from x along the unit direction u: the
  cell and volume the step goes into (a point on or within push of a cell face goes to the cell u leads into) and
  the distance to the first boundary of that volume's region or of the cell, at most smax. Outside the lattice:
  flat -1, label 0, the distance to the lattice box (or smax). With nav.material_index[label] this drives a
  stepping loop with transport.material_step across the whole lattice.

The cell of a position is computed from (x - corner) / pitch; positions are shifted into the cell frame without
rotation, so the nest's own placements carry any rotation inside the cell. All functions take and return arrays of
the xp given; with jax.numpy they are traceable (jax.jit) and have no host callbacks.
"""
import numpy as np


class BoxLattice:
    """A regular box lattice of one nested navigator; see the module docstring."""

    def __init__(self, nav, origin, pitch, shape, xp=np):
        self.nav, self.xp = nav, xp
        self.origin = np.asarray(origin, float).reshape(3)
        self.pitch = np.asarray(pitch, float).reshape(3)
        self.shape = tuple(int(n) for n in shape)
        if len(self.shape) != 3 or min(self.shape) < 1 or np.any(self.pitch <= 0):
            raise ValueError("a lattice needs three cell counts >= 1 and three positive pitches")
        self.labels = list(nav.labels)
        self.material_index = np.asarray(nav.material_index, np.int64)
        self.n_cells = int(np.prod(self.shape))

    def _float(self, *xs):
        xp = self.xp
        dt = xp.result_type(*xs)
        return dt if xp.issubdtype(dt, xp.floating) else np.dtype(np.float64)

    def _const(self, a, dt):
        return np.asarray(a, dt)

    def cell(self, x, u=None, push=None):
        """(ijk [N, 3], flat [N] (-1 outside), inside [N]) of the cells holding the points x [N, 3]. With directions u
        [N, 3] and push [N] (mm): a point within push of a cell face counts as on it and goes, per axis, to the cell
        u leads into (the lower one where u < 0)."""
        xp = self.xp
        x = xp.asarray(x, self._float(x))
        dt = x.dtype
        pitch = self._const(self.pitch, dt)
        s = (x - self._const(self.origin - 0.5 * self.pitch, dt)) / pitch
        if u is None:
            ijk = xp.floor(s)
        else:
            r = xp.round(s)
            s = xp.where(xp.abs(s - r) * pitch <= push[:, None], r, s)
            ijk = xp.where(xp.asarray(u) < 0, xp.ceil(s) - 1, xp.floor(s))
        ijk = ijk.astype(np.int64)
        n = np.asarray(self.shape, np.int64)
        inside = xp.all((ijk >= 0) & (ijk < n), axis=1)
        flat = (ijk[:, 0] * n[1] + ijk[:, 1]) * n[2] + ijk[:, 2]
        return ijk, xp.where(inside, flat, -1), inside

    def centre(self, ijk, dtype=np.float64):
        """[N, 3] centres of the cells ijk [N, 3]."""
        return self._const(self.origin, dtype) + self.xp.asarray(ijk).astype(dtype) * self._const(self.pitch, dtype)

    def to_cell(self, x, ijk):
        """[N, 3] positions x in the frames of the cells ijk."""
        x = self.xp.asarray(x, self._float(x))
        return x - self.centre(ijk, x.dtype)

    def locate(self, x):
        """(flat [N] cell index (-1 outside), label [N] in nav.labels (0 outside or in no volume of the cell))."""
        xp = self.xp
        x = xp.asarray(x, self._float(x))
        ijk, flat, inside = self.cell(x)
        label = self.nav.locate(self.to_cell(x, xp.where(inside[:, None], ijk, 0)))
        return flat, xp.where(inside, label, 0)

    def _exit(self, q, u, half):
        """[N] distance from q (cell frame) along u to the cell box [-half, half] exit (q inside or on it)."""
        xp = self.xp
        big = self._const(np.inf, q.dtype)
        safe = xp.where(u == 0, 1.0, u)
        t = xp.where(u > 0, (half - q) / safe, xp.where(u < 0, (-half - q) / safe, big))
        return xp.maximum(xp.min(t, axis=1), 0.0)

    def _entry(self, x, u):
        """[N] distance along u to the entry of the lattice box, ahead of x (inf: none, or x is on its way out)."""
        xp = self.xp
        dt = x.dtype
        lo = self._const(self.origin - 0.5 * self.pitch, dt)
        hi = self._const(self.origin + (np.asarray(self.shape) - 0.5) * self.pitch, dt)
        safe = xp.where(u == 0, 1.0, u)
        a, b = (lo - x) / safe, (hi - x) / safe
        inf = self._const(np.inf, dt)
        par = (u == 0) & ((x < lo) | (x > hi))                       # parallel to a slab and outside it: never enters
        t0 = xp.max(xp.where(u == 0, -inf, xp.minimum(a, b)), axis=1)
        t1 = xp.min(xp.where(u == 0, inf, xp.maximum(a, b)), axis=1)
        hit = (t0 <= t1) & (t0 > 0) & ~xp.any(par, axis=1)
        return xp.where(hit, t0, inf)

    def next_boundary(self, x, u, smax, push=None):
        """(flat [N], label [N], distance [N]) of steps from x along the unit directions u, at most smax (scalar or
        [N], mm): the cell (-1: outside the lattice) and the nest label the step goes into, and the distance to the
        first boundary of that label's region or of the cell (outside: to the lattice box). push [mm] (default 16
        ulps of max(1, |x|_inf), positive): a point within push of a cell face goes to the cell u leads into (per
        axis, by the sign of u, so grazing directions too); the nest's own next_boundary gets the same push."""
        xp = self.xp
        dt = self._float(x, u)
        x, u = xp.asarray(x, dt), xp.asarray(u, dt)
        n = x.shape[0]
        smax = xp.broadcast_to(xp.asarray(smax, dt), (n,))
        if push is None:
            push = 16 * np.finfo(dt).eps * xp.maximum(1.0, xp.max(xp.abs(x), axis=1))
        push = xp.broadcast_to(xp.asarray(push, dt), (n,))
        ijk, flat, inside = self.cell(x, u, push)
        ijk = xp.where(inside[:, None], ijk, 0)
        q = self.to_cell(x, ijk)
        exit_ = self._exit(q, u, self._const(0.5 * self.pitch, dt))
        label, d = self.nav.next_boundary(q, u, xp.maximum(xp.minimum(smax, exit_), push), push)
        dist = xp.minimum(xp.minimum(d, exit_), smax)
        outside = xp.minimum(self._entry(x, u), smax)
        return flat, xp.where(inside, label, 0), xp.where(inside, dist, outside)
