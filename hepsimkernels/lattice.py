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
  cell and volume the step goes into (a point on a cell face, or within push of it along u, or push / 10 across the
  axis, goes to the cell u leads into) and the distance to the first boundary of that volume's region or of the
  cell, at most smax. Outside the lattice: flat -1, label 0, the distance to the lattice box (or smax).
- ``material(label)``: the material index of each label ([N], -1 where there is none: label 0 and volumes without a
  material), from the xp array ``material_table`` (``material_index`` is the same table in NumPy). Mask -1 before
  indexing a material list with it. With it next_boundary drives a stepping loop with transport.material_step across
  the whole lattice.

A position's cell is first estimated from (x - corner) / pitch, then settled per axis in that cell's frame, where the
exit distance is computed too: a point past a cell face, by rounding or because the corner and the centres round
differently, goes to the neighbour cell; a point on a face, or within push of it along u, goes to the cell u leads
into; an axis along which u is 0 never moves a point across a face. Across each axis the reach is at least push / 10
and 1.5 ulps of the coordinate, so a grazing line does not crawl at a face it cannot resolve, where a step to the
face would move the coordinate by less than an ulp: here, or in a caller's frame with coarser ulps (an array's host
stepped in a detector frame), which push carries (its default, 16 ulps of the largest coordinate, makes push / 10 at
least 1.6 ulps of every coordinate). The position in the cell frame is then clipped to the cell box (it moves by at
most push along u, or by push / 10, or by 1.5 ulps, or by rounding), so the nest sees a point inside the cell and
a step never stalls on a face. Positions are shifted into the cell frame without rotation, so the nest's own
placements carry any rotation inside the cell. All functions take and return arrays of the xp given; with jax.numpy
they are traceable (jax.jit) and have no host callbacks.

``nested_arrays(nested, arrays, xp=numpy)`` turns the regular arrays of identical daughters inside a nest (a grid of
pixel chips on a readout tile, tiles on a plane, sensors along a bar) into box lattices placed in their mothers: a
``NestedArrays`` with the flat nest's ``labels``, ``material_index``, ``locate`` and ``next_boundary``, at a cost per
lane of the nest without its arrays plus one element per array, where the flat nest tests every element on every
lane. Arrays may hold arrays. It can be the nest of a BoxLattice. The rules an array must follow are at the function.
"""
import numpy as np

from .csg import BOOLEANS, NestedNavigator, _box_corners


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
            # push along u, across each axis, and at least push / 10 and 1.5 ulps of the coordinate: a grazing step
            # to a face closer than that moves the coordinate, here or in the caller's coarser frame (push is 16 of
            # its ulps by default), by less than an ulp, so the point would never get across. Without the push / 10
            # floor a float64 lane crawled 1e-13 mm from an array's face, 2.5 m out in the caller's frame
            # (test_lattice's coarser-caller-frame test). A caller passing a push below ~5 ulps of its own coordinates
            # loses this guarantee. The nests count a face within the full push along its normal as reached; a full
            # push here moved float32 grazing lanes up to push / |u_n| into the next cell, so between this reach and
            # push a grazing lane may take the label beyond a face flush with the cell face for that stretch.
            ulp = np.finfo(dt).eps * xp.exp2(xp.floor(xp.log2(xp.maximum(xp.abs(x), 1.0))))
            p = self._push(x, push)[:, None]
            reach = xp.maximum(p * xp.maximum(xp.abs(u), 0.1), 1.5 * ulp)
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
        face, or within push of it along u (or push / 10, or 1.5 ulps of the coordinate), goes per axis to the cell u
        leads into."""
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
        ulps of max(1, |x|_inf), positive): a point on a cell face, or within push of it along u (at least push / 10
        and 1.5 ulps across the axis), goes to the cell u leads into (per axis, by the sign of u, so grazing directions
        too); the nest's own next_boundary gets the same push."""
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


# ---------------------------------------------------------------- regular arrays of daughters inside a nest

class NestedArrays:
    """A nest whose regular arrays of identical daughters are box lattices: the flat nest's labels, at a cost per lane
    that does not grow with the number of array elements. Build it with ``nested_arrays``; see there."""

    def __init__(self, outer, outer_label, inserts, labels, material_index, names, xp=np):
        self.outer, self.inserts, self.xp = outer, inserts, xp
        self.labels = list(labels)
        self.material_index = np.asarray(material_index, np.int64)
        self.names = list(names)
        self.outer_label = xp.asarray(np.asarray(outer_label, np.int64))

    def _float(self, *xs):
        """The dtype of the computation: float64 on the host (as csg.NestedNavigator), else the positions' float."""
        xp = self.xp
        dt = xp.result_type(*xs)
        return dt if xp is not np and xp.issubdtype(dt, xp.floating) else np.dtype(np.float64)

    def _frames(self, ins, outer, x, u=None):
        """(instance [N], in_host [N], q [N, 3], v [N, 3]): the host instance of each lane (by its outer label) and the
        lane's position and direction in that host's frame (instance 0's frame where it is in no host)."""
        xp = self.xp
        dt = x.dtype
        inst = xp.take(ins["host_of"], outer)
        k = xp.maximum(inst, 0)
        R = xp.take(xp.asarray(np.asarray(ins["R"], dt)), k, axis=0)          # [N, 3, 3]
        t = xp.take(xp.asarray(np.asarray(ins["t"], dt)), k, axis=0)
        d = x - t
        q = d[:, 0, None] * R[:, 0] + d[:, 1, None] * R[:, 1] + d[:, 2, None] * R[:, 2]   # (x - t) @ R
        v = None if u is None else u[:, 0, None] * R[:, 0] + u[:, 1, None] * R[:, 1] + u[:, 2, None] * R[:, 2]
        return k, inst >= 0, q, v

    def _label(self, ins, k, flat, lab, hit, label):
        xp = self.xp
        table = ins["table"]
        g = table[k, xp.maximum(flat, 0), xp.where(hit, lab, 0)]
        return xp.where(hit, g, label)

    def locate(self, x):
        """[N] label of the innermost volume holding each point (the flat nest's labels; 0: none)."""
        xp = self.xp
        x = xp.asarray(x, self._float(x))
        outer = xp.asarray(self.outer.locate(x))
        label = xp.take(self.outer_label, outer)
        for ins in self.inserts:
            k, in_host, q, _ = self._frames(ins, outer, x)
            flat, lab = ins["lattice"].locate(q)
            label = self._label(ins, k, flat, lab, in_host & (flat >= 0) & (lab > 0), label)
        return label

    def next_boundary(self, x, u, smax, push=None):
        """(label [N], distance [N] mm) as csg.NestedNavigator.next_boundary (the flat nest's labels), at most smax
        (scalar or [N], mm). In an array's lattice box the distance stops at the faces of the element cells too (a
        boundary with the same label on both sides). push [mm] (default 16 ulps of max(1, |x|_inf)) as there; the
        arrays get the same push."""
        xp = self.xp
        dt = self._float(x, u)
        x, u = xp.asarray(x, dt), xp.asarray(u, dt)
        n = x.shape[0]
        smax = xp.broadcast_to(xp.asarray(smax, dt), (n,))
        if push is None:
            push = 16 * np.finfo(dt).eps * xp.maximum(1.0, xp.max(xp.abs(x), axis=1))
        push = xp.broadcast_to(xp.asarray(push, dt), (n,))
        outer, d = (xp.asarray(a) for a in self.outer.next_boundary(x, u, smax, push))
        label, dist = xp.take(self.outer_label, outer), d
        reach = xp.maximum(xp.minimum(smax, d), push)
        for ins in self.inserts:
            k, in_host, q, v = self._frames(ins, outer, x, u)
            flat, lab, dl = ins["lattice"].next_boundary(q, v, reach, push)
            label = self._label(ins, k, flat, lab, in_host & (flat >= 0) & (lab > 0), label)
            dist = xp.where(in_host, xp.minimum(dist, dl), dist)
        return label, dist

    def material(self, label):
        """[N] material index of each label (-1: none)."""
        return self.xp.take(self.xp.asarray(self.material_index), self.xp.asarray(label))


def _subtree(parent, i):
    """Indices of volume i and its descendants, in volume order."""
    keep = np.zeros(len(parent), bool)
    keep[i] = True
    for j in range(i + 1, len(parent)):
        if parent[j] >= 0 and keep[parent[j]]:
            keep[j] = True
    return np.flatnonzero(keep)


def _grid(c, tol):
    """(origin [3], pitch [3] (0 on an axis of one element), shape, ijk [E, 3]) of element centres c [E, 3] on a full
    regular grid, else ValueError."""
    origin, pitch, shape, ijk = np.zeros(3), np.zeros(3), [], np.zeros((len(c), 3), np.int64)
    for a in range(3):
        v = np.sort(c[:, a])
        cuts = np.flatnonzero(np.diff(v) > tol)
        levels = np.array([g.mean() for g in np.split(v, cuts + 1)])
        origin[a] = levels[0]
        if len(levels) > 1:
            pitch[a] = (levels[-1] - levels[0]) / (len(levels) - 1)
        k = np.rint((c[:, a] - origin[a]) / pitch[a]).astype(np.int64) if pitch[a] > 0 else np.zeros(len(c), np.int64)
        if np.any(np.abs(origin[a] + k * pitch[a] - c[:, a]) > tol):
            raise ValueError("array elements are not on a regular grid")
        shape.append(len(levels))
        ijk[:, a] = k
    flat = (ijk[:, 0] * shape[1] + ijk[:, 1]) * shape[2] + ijk[:, 2]
    if len(c) != np.prod(shape) or len(np.unique(flat)) != len(c):
        raise ValueError(f"array elements do not fill their {tuple(shape)} grid (one element per cell)")
    return origin, pitch, tuple(shape), ijk


def nested_arrays(nested, arrays, xp=np, tol=1e-6):
    """A NestedArrays: the nest navigated as csg.NestedNavigator does (``labels``, ``material_index``, ``locate``,
    ``next_boundary``, ``material``; not its columns, safety or parameters), its regular arrays of daughters as box
    lattices, so a lane pays for one element of each array, not all.

    nested: a csg.NestedNavigator (e.g. from read_gdml_nested); arrays: volume names (as the nest names them) whose
    placements are array elements. Under each mother, the elements of one name and one rotation relative to the mother
    form one array (elements turned another way form another, as two columns of modules facing each other): they must
    hold identical subtrees (names, materials, solids by kind and parameters, placements) and sit on a full regular
    grid along the mother's axes (one element per cell, centres within tol mm of it; an axis with one element is a
    cell as wide as the element's box), elements no wider than the pitch. The lattice is consulted only where the
    nest without the arrays has the mother, and a step there ends where it leaves the mother, so its cells may reach
    out of the mother and around the mother's other daughters (the elements lie in the mother, as in any valid
    geometry). Every mother of the same name holding the same array (the same grid, rotation and subtree within tol)
    shares one lattice. An element's subtree may hold arrays itself (a lattice of tiles each holding a grid of chips):
    those named in ``arrays`` are built the same way inside the element's cell. Elements are placed at their cell
    centres (they move by at most tol along each axis).

    xp=numpy: host (csg.NestedNavigator nests, BoxLattice), in float64 as csg.NestedNavigator; xp=jax.numpy: device
    (csg_jax.DeviceNestedNavigator, traceable, no host callbacks), computing in the dtype of the positions. Costs per
    lane: the nest without the arrays, plus per array one element's subtree and a box lattice cell. Steps in a
    lattice box also stop at its cell faces (BoxLattice's rule): the labels and the path per volume of a walked line
    are the flat nest's, the step count is larger. Where two elements touch across a cell face, a point within 1e-10
    mm of the face (the flat nest's containment margin) or a grazing step within the lattice's cross-axis reach of
    it (at least push / 10 and 1.5 ulps) may take the other element's label than the flat nest gives (the flat
    nest takes the later placed, the lattice the cell). Raises ValueError when an array breaks a rule above or a
    name in ``arrays`` places nothing."""
    arrays = set(arrays)
    missing = sorted(arrays - {v[5] for v in nested.volumes})
    if missing:
        raise ValueError(f"no volume named {missing} in the nest")
    return _arrays(nested, arrays, xp, tol)


def _arrays(nested, arrays, xp, tol, cell=False):
    """nested_arrays on one nest, recursing into the element cells (cell=True: the nest of one element, its volume 0,
    which is not an array element there)."""
    vols, parent = nested.volumes, np.asarray(nested.parent)
    V = len(vols)
    under = np.zeros(V, bool)                    # below an array element (its arrays are built in its cell)
    element = np.zeros(V, bool)
    for i, v in enumerate(vols):
        p = parent[i]
        under[i] = p >= 0 and (under[p] or element[p])
        element[i] = v[5] in arrays and not under[i] and not (cell and i == 0)
    top = list(np.flatnonzero(element))
    if xp is np:
        wrap = lambda nest: nest
    else:
        from .csg_jax import DeviceNestedNavigator
        wrap = lambda nest: DeviceNestedNavigator(nest) if isinstance(nest, NestedNavigator) else nest
    if not top:
        return wrap(nested)

    groups = {}                                 # (name, mother, rotation class) -> elements
    rots = {}                                   # (name, mother) -> [rotation relative to the mother] per class
    for i in top:
        p = int(parent[i])
        rel = (np.eye(3) if p < 0 else np.asarray(vols[p][1], float)).T @ np.asarray(vols[i][1], float)
        known = rots.setdefault((vols[i][5], p), [])
        k = next((k for k, r in enumerate(known) if np.allclose(r, rel, rtol=0, atol=1e-9)), None)
        if k is None:
            known.append(rel)
            k = len(known) - 1
        groups.setdefault((vols[i][5], p, k), []).append(i)
    removed = np.zeros(V, bool)
    for i in top:
        removed[_subtree(parent, i)] = True
    keep = np.flatnonzero(~removed)
    new = -np.ones(V, np.int64)
    new[keep] = np.arange(len(keep))
    outer_vols = [(*vols[j][:4], int(new[parent[j]]) if parent[j] >= 0 else -1, vols[j][5]) for j in keep]
    outer = NestedNavigator(nested.envelopes, outer_vols, nested.materials)
    outer_label = np.r_[0, keep + 1].astype(np.int64)

    def frame(h):
        return (np.eye(3), np.zeros(3)) if h < 0 else (np.asarray(vols[h][1], float), np.asarray(vols[h][2], float))

    inserts = []                                # host-side: dict(spec, hosts [(h, elements by flat cell)])
    for (name, h, _), elems in groups.items():
        Rh, th = frame(h)
        rel_R = [Rh.T @ np.asarray(vols[e][1], float) for e in elems]
        c = np.array([Rh.T @ (np.asarray(vols[e][2], float) - th) for e in elems])
        try:
            origin, pitch, shape, ijk = _grid(c, tol)
        except ValueError as err:
            raise ValueError(f"the {name} elements in {_host_name(vols, h)}: {err}") from None
        lo, hi = _box_corners(*vols[elems[0]][0].bounds(), rel_R[0], np.zeros(3))
        for a in range(3):
            half = max(-lo[a], hi[a])
            if shape[a] == 1:
                pitch[a] = 2 * half
            elif half > pitch[a] / 2 + tol:
                raise ValueError(f"the {name} elements in {_host_name(vols, h)} are wider than their pitch")
        sub0 = _subtree(parent, elems[0])
        sig = _signature(vols, parent, sub0, Rh, c[0], th)
        for e, ce in zip(elems[1:], c[1:]):
            if not _same(sig, _signature(vols, parent, _subtree(parent, e), Rh, ce, th), tol):
                raise ValueError(f"the {name} elements in {_host_name(vols, h)} are not identical")
        cells = np.empty(len(elems), np.int64)
        flat = (ijk[:, 0] * shape[1] + ijk[:, 1]) * shape[2] + ijk[:, 2]
        cells[flat] = elems
        spec = (name, None if h < 0 else vols[h][5], origin, pitch, shape, rel_R[0], sig)
        for ins in inserts:
            o = ins["spec"]
            if o[:2] == spec[:2] and o[4] == shape and np.allclose(o[2], origin, 0, tol) and \
                    np.allclose(o[3], pitch, 0, tol) and np.allclose(o[5], rel_R[0], 0, 1e-9) and _same(o[6], sig, tol):
                ins["hosts"].append((h, cells))
                break
        else:
            inserts.append(dict(spec=spec, hosts=[(h, cells)]))

    built = []
    for ins in inserts:
        name, _, origin, pitch, shape, _, _ = ins["spec"]
        h0, cells0 = ins["hosts"][0]
        Rh, th = frame(h0)
        e0 = cells0[0]
        ce = Rh.T @ (np.asarray(vols[e0][2], float) - th)
        sub = _subtree(parent, e0)
        loc = {int(j): n for n, j in enumerate(sub)}
        cell_vols = [(vols[j][0], Rh.T @ np.asarray(vols[j][1], float),
                      Rh.T @ (np.asarray(vols[j][2], float) - th) - ce,
                      vols[j][3], loc.get(int(parent[j]), -1) if j != e0 else -1, vols[j][5]) for j in sub]
        cell = _arrays(NestedNavigator([], cell_vols, nested.materials), arrays, xp, tol, cell=True)
        H, C, L = len(ins["hosts"]), int(np.prod(shape)), len(sub) + 1
        table = np.zeros((H, C, L), np.int64)
        host_of = -np.ones(len(keep) + 1, np.int64)
        R, t = np.zeros((H, 3, 3)), np.zeros((H, 3))
        for k, (h, cells) in enumerate(ins["hosts"]):
            R[k], t[k] = frame(h)
            host_of[0 if h < 0 else new[h] + 1] = k
            for c_, e in enumerate(cells):
                table[k, c_, 1:] = _subtree(parent, e) + 1
        built.append(dict(lattice=BoxLattice(cell, origin, pitch, shape, xp), host_of=xp.asarray(host_of),
                          R=R, t=t, table=xp.asarray(table), name=name, hosts=H))
    return NestedArrays(wrap(outer), outer_label, built, nested.labels, nested.material_index,
                        list(nested.materials), xp)


def _host_name(vols, h):
    return "the nest's top level" if h < 0 else vols[h][5]


def _nums(o):
    if isinstance(o, (list, tuple)):
        return np.concatenate([_nums(q) for q in o]) if o else np.zeros(0)
    return np.ravel(np.asarray(o, float))


def _solid(s):
    """(structure, numbers) of a csg.Solid: the boolean tree and solid kinds, and every parameter that shapes it
    (box and xtru planes; tube radii, half length and phi range; boolean placements), so that two solids are the
    same when the structures are equal and the numbers agree within tol."""
    if s.tag in BOOLEANS:
        sa, na = _solid(s.a)
        sb, nb = _solid(s.b)
        first = () if s.first is None else s.first
        return (s.tag, sa, sb, s.first is None), np.r_[na, nb, _nums((s.R, s.t)), _nums(first)]
    if s.tag in ("box", "xtru"):
        return (s.tag, tuple(_nums(p).size for p in s.planes)), _nums(s.planes)
    return (s.tag,), np.array([s.rmin, s.rmax, s.extent, s.phi, s.width])


def _signature(vols, parent, sub, Rh, ce, th):
    """An element subtree in its own frame: names, materials, parent offsets, solids, placements."""
    root = sub[0]
    return [(vols[j][5], vols[j][3], -1 if j == root else int(parent[j] - root), *_solid(vols[j][0]),
             Rh.T @ np.asarray(vols[j][1], float), Rh.T @ (np.asarray(vols[j][2], float) - th) - ce) for j in sub]


def _same(a, b, tol):
    return len(a) == len(b) and all(
        x[:4] == y[:4] and x[4].shape == y[4].shape and np.allclose(x[4], y[4], 0, tol)
        and np.allclose(x[5], y[5], 0, 1e-9) and np.allclose(x[6], y[6], 0, tol) for x, y in zip(a, b))
