"""Navigation in a geometry of signed convex pieces with labels (hepsimkernels.gdml.subtree_pieces): the label at a
point and the path length per label along chords, and the adaptive candidate grid of the device twin
(navigator_jax.DeviceNavigator).

A label is a placed volume and its material ('volume|material'), with a G4Region (gdml.region_of_volumes); label 0 is
vacuum, the rest of space. A point's label is the one with the largest positive signed count of pieces holding it
(mother minus daughters: the mother's + piece and the daughter's - piece in the mother's label cancel). A chord's path
per label is the signed sum of its clipped length in each piece, clipped at 0, and label 0 gets the rest.

Exact solids: a geometry may carry an `exact` model next to its pieces (e.g. many thin coaxial tubes that would be
millions of n-gon pieces), with its own labels `exact.keys`; it provides `box()` -> (lo, hi) [m, 3] of its parts,
`locate_layer(x)` -> [n] 1 + the index of the key at x (0: none) and `layer_columns(x0, x1)` -> [n, len(keys)] path
per key along chords. Its keys win over the pieces where it says a point is inside, and its paths add to the chords'.
`Navigator.from_gdml(..., exact_volume=name, exact_builder=f)` leaves that volume (and what is below it) out of the
pieces and builds the model with f(gdml_path, name, mothers, bbox); the volume's solid still cuts a material mother,
so inside it only the model's keys count.

`build_grid`: the adaptive candidate grid. Level-0 cells of size `cell` list the pieces whose box overlaps the cell
grown by `reach` and that no face plane separates from it; a cell with more than `cap` candidates splits into octants
with a shorter reach (at most `depth` levels), when that shortens the lists. Pieces are grouped by plane count
(BUCKETS), so a few wide polygons do not pad every lookup. A chord no longer than the reach of the leaf holding its
start needs only that leaf's candidates (`candidates`, the NumPy lookup, is the reference of the device's).

Units: mm.
"""
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from . import gdml as GD
from . import world as WD

VACUUM = "vacuum"


@dataclass
class Navigator:
    """Signed convex pieces with labels. labels[0] is vacuum; material[i], region[i], volume[i] per label.
    sign [P], label [P] (>= 1), planes [P, K, 4] (n . x <= d, padded with always-true planes), lo / hi [P, 3];
    exact: an exact-solid model (see the module), or None, and exact_label [len(exact.keys)] its keys' labels."""
    labels: list
    volume: list
    material: list
    region: list
    sign: np.ndarray
    label: np.ndarray
    planes: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    skipped: dict = field(default_factory=dict)
    exact: object = None
    exact_label: np.ndarray = None

    @classmethod
    def from_gdml(cls, gdml_path, mothers=None, bbox=None, roots=(), ngon=WD.NGON, exclude=None, chord_tol=None,
                  exact_volume=None, exact_builder=None, vacuum=GD.VACUUM_MATERIALS, copy=None):
        """The pieces of the placed volumes `mothers` (logical volume names, or one name; each with everything below
        it), overlapping bbox ((lo, hi) global corners, mm); default: every volume of the world. roots: the G4Region
        root volumes (gdml.region_of_volumes). exclude, chord_tol, vacuum, copy: as gdml.subtree_pieces.
        exact_volume: a volume name left out of the pieces (with everything below it) and modelled by
        exact_builder(gdml_path, exact_volume, mothers, bbox); its solid still cuts a material mother, so the exact
        model owns everything inside it (its layers; the rest of it counts as vacuum)."""
        pieces, skipped = GD.subtree_pieces(gdml_path, mothers, bbox, ngon, exclude, chord_tol, vacuum,
                                            exact=exact_volume or None, copy=copy)
        ex = None
        if exact_volume:
            ex = exact_builder(gdml_path, exact_volume, mothers, bbox)
        if not pieces and ex is None:
            raise ValueError(f"no material volumes for {mothers} in {gdml_path}")
        return cls.from_pieces(pieces, GD.region_of_volumes(gdml_path, roots, copy=copy), skipped, ex)

    @classmethod
    def from_pieces(cls, pieces, regions, skipped=None, exact=None):
        """From signed labelled pieces [(sign, 'volume|material', P, lo, hi)] and {volume: region} (a volume not in
        it is in gdml.DEFAULT_REGION)."""
        keys = sorted({p[1] for p in pieces} | set(exact.keys if exact is not None else ()))
        labels = [VACUUM] + keys
        idx = {k: i for i, k in enumerate(labels)}
        vol = [VACUUM] + [k.split("|")[0] for k in keys]
        mat = [VACUUM] + [k.split("|")[1] for k in keys]
        reg = [GD.DEFAULT_REGION] + [regions.get(v, GD.DEFAULT_REGION) for v in vol[1:]]
        kmax = max([len(p[2]) for p in pieces] + [1])
        planes = np.zeros((len(pieces), kmax, 4))
        planes[:, :, 3] = 1.0                                         # 0 . x <= 1: always true
        for i, p in enumerate(pieces):
            planes[i, :len(p[2])] = p[2]
        lo = np.array([p[3] for p in pieces], float).reshape(-1, 3)
        hi = np.array([p[4] for p in pieces], float).reshape(-1, 3)
        return cls(labels, vol, mat, reg, np.array([p[0] for p in pieces], np.int64),
                   np.array([idx[p[1]] for p in pieces], np.int64), planes, lo, hi, skipped or {}, exact,
                   None if exact is None else np.array([idx[k] for k in exact.keys], np.int64))

    def extent(self):
        """(lo, hi) [3] of the pieces and the exact solids."""
        if not len(self.sign) and self.exact is None:
            raise ValueError("an empty geometry has no extent")
        lo, hi = [self.lo], [self.hi]
        if self.exact is not None:
            slo, shi = self.exact.box()
            lo.append(slo)
            hi.append(shi)
        return np.concatenate(lo).min(0), np.concatenate(hi).max(0)

    def __len__(self):
        return len(self.sign)

    @property
    def n_labels(self):
        return len(self.labels)

    def label_index(self, key):
        return self.labels.index(key)

    def _counts(self, x, chunk=2048):
        """[n, L] signed piece counts per label at points x [n, 3] (pieces tested only where their box holds x)."""
        x = np.atleast_2d(np.asarray(x, float))
        c = np.zeros((len(x), self.n_labels))
        for a in range(0, len(x), chunk):
            xs = x[a:a + chunk]
            inbox = np.all((xs[:, None] >= self.lo[None] - 1e-9) & (xs[:, None] <= self.hi[None] + 1e-9), axis=2)
            for p in np.nonzero(inbox.any(0))[0]:
                rows = np.nonzero(inbox[:, p])[0]
                P = self.planes[p]
                ins = np.all(xs[rows] @ P[:, :3].T <= P[:, 3] + 1e-9, axis=1)
                c[a + rows[ins], self.label[p]] += self.sign[p]
        return c

    def locate(self, x):
        """[n] label of each point (0: vacuum)."""
        c = self._counts(x)
        best = np.argmax(c, axis=1)
        out = np.where(c[np.arange(len(c)), best] > 0, best, 0)
        if self.exact is not None:
            lay = self.exact.locate_layer(x)
            out = np.where(lay > 0, self.exact_label[np.maximum(lay - 1, 0)], out)
        return out

    def columns(self, x0, x1, chunk=2048):
        """[n, L] path length per label along the chords x0 -> x1 (label 0: the rest of the chord)."""
        x0, x1 = np.atleast_2d(np.asarray(x0, float)), np.atleast_2d(np.asarray(x1, float))
        L = np.linalg.norm(x1 - x0, axis=1)
        out = np.zeros((len(x0), self.n_labels))
        for a in range(0, len(x0), chunk):                           # box masks of at most chunk chords
            xa, xb = x0[a:a + chunk], x1[a:a + chunk]
            blo, bhi = np.minimum(xa, xb), np.maximum(xa, xb)
            hit = np.all((bhi[:, None] >= self.lo[None] - 1e-9) & (blo[:, None] <= self.hi[None] + 1e-9), axis=2)
            for q in np.nonzero(hit.any(0))[0]:
                rows = np.nonzero(hit[:, q])[0]
                t = clip(self.planes[q][None], xa[rows], xb[rows])
                out[a + rows, self.label[q]] += self.sign[q] * t
        out = np.clip(out, 0.0, None) * L[:, None]
        if self.exact is not None:
            sl = self.exact.layer_columns(x0, x1)
            for j, lab in enumerate(self.exact_label):
                out[:, lab] += sl[:, j]
        out[:, 0] = np.clip(L - out[:, 1:].sum(1), 0.0, None)
        return out

    def regions(self):
        """Sorted region names and [L] region index per label."""
        names = sorted(set(self.region))
        return names, np.array([names.index(r) for r in self.region], np.int64)


def clip(P, x0, x1, xp=np):
    """Fraction of the chords x0 -> x1 inside convex pieces: P [..., K, 4], x0 / x1 [..., 3] broadcast -> [...]."""
    d = x1 - x0
    a = xp.einsum("...kj,...j->...k", P[..., :3], d)
    b = P[..., 3] - xp.einsum("...kj,...j->...k", P[..., :3], x0)
    tiny = 1e-300 if xp is np else xp.finfo(a.dtype).tiny
    r = b / xp.where(xp.abs(a) > tiny, a, 1.0)
    lo = xp.max(xp.where(a < -tiny, r, 0.0), axis=-1)
    hi = xp.min(xp.where(a > tiny, r, 1.0), axis=-1)
    par = xp.all((xp.abs(a) > tiny) | (b >= 0), axis=-1)                # chord parallel to a plane and outside it
    return xp.where(par, xp.clip(hi - lo, 0.0, 1.0) * (hi > lo), 0.0)


BUCKETS = (8, 16, 40, 1 << 30)    # pieces grouped by plane count, so boxes are not padded to the widest wedge


class Grid(NamedTuple):
    """Adaptive candidate grid: level-0 cells of size `cell` (nodes 0..ncell-1); a cell with more than `cap`
    candidates splits into 8 octants (consecutive nodes from child[node]), down to `depth` levels. A leaf lists the
    pieces whose box overlaps the leaf grown by its reach, min(reach, leaf size), so a chord from a point of the leaf
    no longer than that reach needs only the leaf's list. lists: per bucket (offsets [nleaf + 1], items)."""
    origin: np.ndarray
    cell: float
    shape: np.ndarray
    depth: int
    child: np.ndarray      # [N] first child node, -1 for a leaf
    leaf: np.ndarray       # [N] leaf index (-1 for an internal node)
    reach: np.ndarray      # [N] reach of the node
    lists: tuple           # per bucket: (offsets [nleaf + 1], items [k]) into the bucket's pieces
    bucket_pieces: tuple   # per bucket: piece indices of the geometry


def _overlap(lo, hi, blo, bhi):
    return np.all((hi >= blo) & (lo <= bhi), axis=-1)


def _touch(P, c, h):
    """[m] False where the cube of centre c [3] or [m, 3] and half-size h lies wholly outside a face plane of the
    piece P [m, K, 4] (then no chord from the cube's inner cell reaches it); padding planes are always true."""
    n = P[..., :3]
    return np.all(np.einsum("mkj,mj->mk", n, np.broadcast_to(c, (len(P), 3))) - h * np.abs(n).sum(-1)
                  <= P[..., 3] + 1e-6, axis=-1)


def build_grid(geom, cell=100.0, reach=100.0, cap=128, depth=4, gain=0.6):
    """Grid of the geometry's pieces (see Grid). A piece is listed in a node when its box overlaps the node grown by
    the node's reach and no face plane of the piece separates it from that cube. A node splits only when the mean
    of its octants' lists is at most `gain` of its own (else large pieces cover the octants too)."""
    lo, hi = geom.extent()
    lo, hi = lo - reach, hi + reach
    shape = np.maximum(np.ceil((hi - lo) / cell).astype(int), 1)
    a = np.floor((geom.lo - reach - lo) / cell).astype(int).clip(0, shape - 1)
    b = np.floor((geom.hi + reach - lo) / cell).astype(int).clip(0, shape - 1)
    ncell = int(np.prod(shape))
    cells, pieces = [], []
    for p in range(len(geom)):
        ii, jj, kk = (np.arange(a[p, q], b[p, q] + 1) for q in range(3))
        flat = ((ii[:, None, None] * shape[1] + jj[None, :, None]) * shape[2] + kk[None, None, :]).ravel()
        centre = lo + (np.stack(np.unravel_index(flat, tuple(shape)), 1) + 0.5) * cell
        flat = flat[_touch(np.broadcast_to(geom.planes[p], (flat.size,) + geom.planes[p].shape), centre,
                           0.5 * cell + reach)]
        cells.append(flat)
        pieces.append(np.full(flat.size, p))
    cells = np.concatenate(cells) if cells else np.zeros(0, int)
    pieces = np.concatenate(pieces) if pieces else np.zeros(0, int)
    order = np.argsort(cells, kind="stable")
    cells, pieces = cells[order], pieces[order]
    start = np.searchsorted(cells, np.arange(ncell + 1))
    ijk = np.stack(np.unravel_index(np.arange(ncell), tuple(shape)), 1)
    child = [-1] * ncell
    rch = [float(reach)] * ncell
    cand = [None] * ncell
    node_lo = list(lo + ijk * cell)
    node_size = [float(cell)] * ncell
    for c in range(ncell):
        cand[c] = pieces[start[c]:start[c + 1]]
    queue = [(c, 0) for c in range(ncell) if cand[c].size > cap]
    while queue:
        node, d = queue.pop()
        if d >= depth:
            continue
        s2 = node_size[node] / 2
        r2 = min(float(reach), s2)
        cp = cand[node]
        kids = []
        for o in range(8):
            clo = node_lo[node] + np.array([(o >> 2) & 1, (o >> 1) & 1, o & 1]) * s2
            ck = cp[_overlap(geom.lo[cp], geom.hi[cp], clo - r2, clo + s2 + r2)]
            kids.append((clo, ck[_touch(geom.planes[ck], clo + 0.5 * s2, 0.5 * s2 + r2)]))
        if sum(k[1].size for k in kids) > 8 * gain * cp.size:
            continue                      # large pieces cover the octants too: splitting would not shorten the list
        base = len(child)
        child[node] = base
        for o, (clo, ck) in enumerate(kids):
            child.append(-1)
            rch.append(r2)
            cand.append(ck)
            node_lo.append(clo)
            node_size.append(s2)
            if ck.size > cap:
                queue.append((base + o, d + 1))
        cand[node] = None
    child = np.array(child, np.int64)
    leaves = np.flatnonzero(child < 0)
    leaf = np.full(child.size, -1, np.int64)
    leaf[leaves] = np.arange(leaves.size)
    nplanes = np.array([int((np.abs(P[:, :3]).sum(1) > 0).sum()) for P in geom.planes]) if len(geom) else np.zeros(0)
    kb = np.searchsorted(np.array(BUCKETS), nplanes)
    lists, bp = [], []
    for k in range(len(BUCKETS)):
        mine = np.flatnonzero(kb == k)
        local = np.full(len(geom), -1, np.int64)
        local[mine] = np.arange(mine.size)
        per = [local[cand[n]] for n in leaves]
        per = [x[x >= 0] for x in per]
        off = np.r_[0, np.cumsum([x.size for x in per])].astype(np.int64)
        lists.append((off, np.concatenate(per).astype(np.int64) if per else np.zeros(0, np.int64)))
        bp.append(mine)
    return Grid(lo, float(cell), shape, int(depth), child, leaf, np.array(rch), tuple(lists), tuple(bp))


def leaf_of(grid, x):
    """(node [n], ok [n]) of points x [n, 3]: the grid leaf holding each point (ok False outside the level-0 cells,
    where the point's level-0 cell is clamped to the grid). NumPy twin of the device lookup."""
    x = np.atleast_2d(np.asarray(x, float))
    shape = np.asarray(grid.shape)
    ijk = np.floor((x - grid.origin) / grid.cell).astype(np.int64)
    ok = np.all((ijk >= 0) & (ijk < shape), axis=-1)
    ijk = np.clip(ijk, 0, shape - 1)
    node = (ijk[:, 0] * shape[1] + ijk[:, 1]) * shape[2] + ijk[:, 2]
    lo = grid.origin + ijk * grid.cell
    size = np.full(len(x), float(grid.cell))
    for _ in range(grid.depth):
        ch = grid.child[node]
        inner = ch >= 0
        s2 = 0.5 * size
        o = (x - lo >= s2[:, None]).astype(np.int64)
        nxt = ch + o[:, 0] * 4 + o[:, 1] * 2 + o[:, 2]
        lo = np.where(inner[:, None], lo + o * s2[:, None], lo)
        size = np.where(inner, s2, size)
        node = np.where(inner, nxt, node)
    return node, ok


def candidates(grid, x):
    """[n] arrays of the geometry's piece indices listed in the leaf of each point x [n, 3] (empty outside the grid),
    with the leaf's reach [n] (the grid's level-0 reach outside it): a chord from x no longer than that reach can only
    touch these pieces."""
    node, ok = leaf_of(grid, x)
    lf = grid.leaf[node]
    out = []
    for n, k in zip(lf, ok):
        if not k:
            out.append(np.zeros(0, np.int64))
            continue
        out.append(np.sort(np.concatenate([bp[items[off[n]:off[n + 1]]] for (off, items), bp in
                                           zip(grid.lists, grid.bucket_pieces)])))
    return out, np.where(ok, grid.reach[node], grid.reach[0])
