"""A box lattice of identical cells, each holding one nested navigator in the cell's frame.

``BoxLattice(nav, origin, pitch, shape, xp=numpy)`` places copies of one cell on a regular, axis-aligned grid: cell
(i, j, k) is centred at origin + (i, j, k) * pitch, for 0 <= i, j, k < shape. ``nav`` describes one cell in a frame
centred on the cell: a csg.NestedNavigator on the host (xp=numpy) or a csg_jax.DeviceNestedNavigator on the device
(xp=jax.numpy), and anything else with the same ``locate(x)`` and ``next_boundary(x, u, smax, push)``. Its volumes
must lie inside the cell box (|x| <= pitch / 2 per axis); the rest of the cell is its label 0. A lattice of detector
modules (with their walls) is one nest the size of a module, at a cost per lane that does not grow with the number of
modules, where one nest of every module would cost every module's volumes on every lane.

- ``cell(x, u=None, push=None)``: (ijk [N, 3], flat [N] cell index, -1 outside the lattice; inside [N]).
- ``centre(ijk)`` and ``to_cell(x, ijk)``: a cell's centre and a position in its frame.
- ``locate(x)``: (flat, label) of each point, label in ``nav.labels`` (0 outside the lattice).
- ``next_boundary(x, u, smax, push=None)``: (flat, label, distance) of a step from x along the unit direction u: the
  cell and volume the step goes into (a point on a cell face, or within push of it along u, goes to the cell u leads
  into) and the distance to the first boundary of that volume's region or of the cell, at most smax. Outside the
  lattice: flat -1, label 0, the distance to the lattice box (or smax).
- ``material(label)``: the material index of each label ([N], -1 where there is none: label 0 and volumes without a
  material), from the xp array ``material_table`` (``material_index`` is the same table in NumPy). Mask -1 before
  indexing a material list with it. With it next_boundary drives a stepping loop with transport.material_step across
  the whole lattice.

A position's cell is first estimated from (x - corner) / pitch, then settled per axis in that cell's frame, where the
exit distance is computed too: a point past a cell face, by rounding or because the corner and the centres round
differently, goes to the neighbour cell; a point on a face, or within push of it along u, goes to the cell u leads
into; an axis along which u is 0 never moves a point across a face. Across each axis the reach is at least 1.5 ulps
of the coordinate, so a grazing line does not crawl at a face it cannot resolve: a step to the face would move the
coordinate by less than an ulp. The position in the cell frame is then clipped to the cell box (it moves by at most
push along u, or by 1.5 ulps, or by rounding), so the nest sees a point inside the cell and a step never stalls on a
face. Positions are shifted into the cell frame without rotation, so the nest's own placements carry
any rotation inside the cell. All functions take and return arrays of the xp given; with jax.numpy they are traceable
(jax.jit) and have no host callbacks.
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
        self.material_table = xp.asarray(self.material_index)
        self.n_cells = int(np.prod(self.shape))

    def _float(self, *xs):
        xp = self.xp
        dt = xp.result_type(*xs)
        return dt if xp.issubdtype(dt, xp.floating) else np.dtype(np.float64)

    def _const(self, a, dt):
        return np.asarray(a, dt)

    def _push(self, x, push):
        xp = self.xp
        if push is None:
            push = 16 * np.finfo(x.dtype).eps * xp.maximum(1.0, xp.max(xp.abs(x), axis=1))
        return xp.broadcast_to(xp.asarray(push, x.dtype), (x.shape[0],))

    def _place(self, x, u=None, push=None):
        """(ijk, flat, inside, q, q_raw): the cells of the points x [N, 3] and the positions in their frames, clipped
        to the cell box (the clip carries no derivative) and not. Without u a point goes to a cell whose box holds it
        (on a face between two cells: either)."""
        xp = self.xp
        dt = x.dtype
        pitch, half = self._const(self.pitch, dt), self._const(0.5 * self.pitch, dt)
        ijk = xp.floor((x - self._const(self.origin - 0.5 * self.pitch, dt)) / pitch)
        q = x - (self._const(self.origin, dt) + ijk * pitch)
        if u is None:
            up, down = q > half, q < -half
        else:
            # push along u, across each axis, and at least 1.5 ulps of the coordinate: a grazing step to a face
            # closer than that moves the coordinate by less than an ulp, so the point would never get across
            ulp = np.finfo(dt).eps * xp.exp2(xp.floor(xp.log2(xp.maximum(xp.abs(x), 1.0))))
            reach = xp.maximum(self._push(x, push)[:, None] * xp.abs(u), 1.5 * ulp)
            up = xp.where(u > 0, q >= half - reach, q > half + reach)
            down = xp.where(u < 0, q <= -half + reach, q < -half - reach)
        step = up.astype(dt) - down.astype(dt)
        ijk = ijk + step
        q_raw = q - step * pitch
        off = xp.clip(q_raw, -half, half) - q_raw                     # exact: q_raw + off is the clipped value
        if xp is not np:
            import jax
            off = jax.lax.stop_gradient(off)                          # a lane on a face moves with its start point
        q = q_raw + off
        ijk = ijk.astype(np.int64)
        n = np.asarray(self.shape, np.int64)
        inside = xp.all((ijk >= 0) & (ijk < n), axis=1)
        flat = (ijk[:, 0] * n[1] + ijk[:, 1]) * n[2] + ijk[:, 2]
        return ijk, xp.where(inside, flat, -1), inside, q, q_raw

    def cell(self, x, u=None, push=None):
        """(ijk [N, 3], flat [N] (-1 outside), inside [N]) of the cells holding the points x [N, 3] (on a face between
        two cells: either). With directions u [N, 3] (push [N] mm, default as in next_boundary): a point on a
        face, or within push of it along u (or 1.5 ulps of the coordinate), goes per axis to the cell u leads into."""
        xp = self.xp
        x = xp.asarray(x, self._float(x))
        if u is not None:
            u = xp.asarray(u, x.dtype)
        return self._place(x, u, push)[:3]

    def centre(self, ijk, dtype=np.float64):
        """[N, 3] centres of the cells ijk [N, 3]."""
        return self._const(self.origin, dtype) + self.xp.asarray(ijk).astype(dtype) * self._const(self.pitch, dtype)

    def to_cell(self, x, ijk):
        """[N, 3] positions x in the frames of the cells ijk."""
        x = self.xp.asarray(x, self._float(x))
        return x - self.centre(ijk, x.dtype)

    def material(self, label):
        """[N] material index of each label (-1: none, as for label 0)."""
        return self.xp.take(self.material_table, self.xp.asarray(label))

    def locate(self, x):
        """(flat [N] cell index (-1 outside), label [N] in nav.labels (0 outside or in no volume of the cell))."""
        xp = self.xp
        x = xp.asarray(x, self._float(x))
        _, flat, inside, q, _ = self._place(x)
        label = self.nav.locate(q)
        return flat, xp.where(inside, label, 0)

    def _exit(self, q, u, half):
        """[N] distance from q (cell frame) along u to the cell box [-half, half] exit (q inside or on it)."""
        xp = self.xp
        big = self._const(np.inf, q.dtype)
        safe = xp.where(u == 0, 1.0, u)
        t = xp.where(u > 0, (half - q) / safe, xp.where(u < 0, (-half - q) / safe, big))
        return xp.maximum(xp.min(t, axis=1), 0.0)

    def _entry(self, ijk, q, u):
        """[N] distance along u to the entry of the lattice box, ahead of the point at q (unclipped) in the frame of
        its cell ijk (inf: none, or the point is on its way out). In the cell frame, as the cell choice, so the two
        agree on which side of an outer face a point is."""
        xp = self.xp
        dt = q.dtype
        pitch, half = self._const(self.pitch, dt), self._const(0.5 * self.pitch, dt)
        k = ijk.astype(dt)
        lo = -half - k * pitch                                        # the lattice box in this cell's frame
        hi = half + (self._const(np.asarray(self.shape) - 1, dt) - k) * pitch
        safe = xp.where(u == 0, 1.0, u)
        a, b = (lo - q) / safe, (hi - q) / safe
        inf = self._const(np.inf, dt)
        n = np.asarray(self.shape, np.int64)
        par = (u == 0) & ((ijk < 0) | (ijk >= n))                     # parallel to a slab and outside it: never enters
        t0 = xp.max(xp.where(u == 0, -inf, xp.minimum(a, b)), axis=1)
        t1 = xp.min(xp.where(u == 0, inf, xp.maximum(a, b)), axis=1)
        hit = (t0 <= t1) & (t0 > 0) & ~xp.any(par, axis=1)
        return xp.where(hit, t0, inf)

    def next_boundary(self, x, u, smax, push=None):
        """(flat [N], label [N], distance [N]) of steps from x along the unit directions u, at most smax (scalar or
        [N], mm): the cell (-1: outside the lattice) and the nest label the step goes into, and the distance to the
        first boundary of that label's region or of the cell (outside: to the lattice box). push [mm] (default 16
        ulps of max(1, |x|_inf), positive): a point on a cell face, or within push of it along u, goes to the cell u
        leads into (per axis, by the sign of u, so grazing directions too); the nest's own next_boundary gets the same
        push."""
        xp = self.xp
        dt = self._float(x, u)
        x, u = xp.asarray(x, dt), xp.asarray(u, dt)
        n = x.shape[0]
        smax = xp.broadcast_to(xp.asarray(smax, dt), (n,))
        push = self._push(x, push)
        ijk, flat, inside, q, q_raw = self._place(x, u, push)
        exit_ = self._exit(q, u, self._const(0.5 * self.pitch, dt))
        label, d = self.nav.next_boundary(q, u, xp.maximum(xp.minimum(smax, exit_), push), push)
        dist = xp.minimum(xp.minimum(d, exit_), smax)
        outside = xp.minimum(self._entry(ijk, q_raw, u), smax)
        return flat, xp.where(inside, label, 0), xp.where(inside, dist, outside)
