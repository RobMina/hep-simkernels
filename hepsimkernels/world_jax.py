"""JAX twin of world.PieceSet.column: path length (and its first two moments) per material of line segments through
convex pieces, with fixed shapes on the device.

column clips every (segment, piece) pair against the piece's bounding box and planes (dense [segments, pieces]: right
for a few dozen pieces); column_grid takes the pairs from an x-z grid of the pieces (pack_grid), expanded in fixed-size
chunks, so its cost follows the pieces near each segment (thousands of pieces). Both reduce per material on the
device. Same convention as the NumPy column: segment o + s d, s in [0, length]; a piece's interval [a, b] is clipped to
it; padding planes never cut.
moments=True also returns int s ds and int s^2 ds over the segment's part in each material (for x/X0 centroids and
lever arms), as PieceSet.column(..., moments=True).
"""
from functools import partial

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from . import precision as dprec
from . import world as world_mod

dprec.register(__name__)   # JAX creators here follow the device float

jax.config.update("jax_enable_x64", True)


def pack(pieces):
    """((planes [P, K, 4], material index [P], lo [P, 3], hi [P, 3]) as NumPy arrays, material names) of a PieceSet or
    a list of pieces; material indices follow the sorted names, as PieceSet."""
    ps = pieces if isinstance(pieces, world_mod.PieceSet) else world_mod.PieceSet(pieces)
    return (np.asarray(ps.P, float), np.asarray(ps.mat, np.int64), np.asarray(ps.lo, float).reshape(-1, 3),
            np.asarray(ps.hi, float).reshape(-1, 3)), list(ps.mats)


def slab(o, d, lo, hi):
    """(entry, exit) path parameters [n, P] of lines o + s d through boxes [lo, hi] (parallel rays: d = TINY)."""
    inv = 1.0 / jnp.where(d == 0., dprec.TINY, d)
    a = (lo[None] - o[:, None]) * inv[:, None]
    b = (hi[None] - o[:, None]) * inv[:, None]
    return jnp.minimum(a, b).max(-1), jnp.maximum(a, b).min(-1)


@partial(dprec.jit, static_argnames=("nmats", "moments"))
def column(o, d, length, planes, mat, lo, hi, nmats, moments=False):
    """Path length per material [n, nmats] of the segments o + s d, s in [0, length]; moments=True: the tuple
    (length, int s ds, int s^2 ds), each [n, nmats]."""
    enter = jnp.zeros((len(o), len(mat)))
    leave = jnp.broadcast_to(length[:, None], enter.shape)
    outside = jnp.zeros(enter.shape, bool)

    def clip(k, state):
        a, b, bad = state
        n, dd = planes[:, k, :3], planes[:, k, 3]
        den = d @ n.T
        num = dd[None] - o @ n.T
        s = num / jnp.where(den == 0., 1., den)
        return (jnp.maximum(a, jnp.where(den < 0, s, -jnp.inf)),
                jnp.minimum(b, jnp.where(den > 0, s, jnp.inf)), bad | ((den == 0.) & (num < 0.)))

    enter, leave, outside = lax.fori_loop(0, planes.shape[1], clip, (enter, leave, outside))
    box_in, box_out = slab(o, d, lo, hi)
    box_hit = jnp.minimum(box_out, length[:, None]) > jnp.maximum(box_in, 0.)
    lengths = jnp.where(outside | ~box_hit, 0., jnp.maximum(leave - enter, 0.))

    def per_mat(x):                                # one segment sum over the pieces, not one masked pass per material
        return (jax.ops.segment_sum(x.T, mat, num_segments=nmats).T
                if nmats else jnp.zeros((len(o), 0), dprec.float_of(o)))

    if not moments:
        return per_mat(lengths)
    a = jnp.where(lengths > 0, enter, 0.)          # pairs that miss carry no moments (and no inf - inf)
    e1 = a + lengths
    return (per_mat(lengths), per_mat(0.5 * (e1 * e1 - a * a)), per_mat((e1 * e1 * e1 - a * a * a) / 3.0))


# ---------------------------------------------------------------------------------------------------------------------
# grid broadphase: (segment, piece) pairs from an x-z grid, so the cost follows the pieces near each segment


def pack_grid(lo, hi, box_lo, box_hi, cell, margin=1.0):
    """Host x-z grid over the box [box_lo, box_hi] for column_grid: (g0 [2], ng [2], cell_start [ncells + 1],
    cell_items [*]) as NumPy; each cell lists (ascending) the pieces whose box, widened by `margin` mm, overlaps it,
    indices clipped to the grid as column_grid clips the segments. The margin covers the device float's rounding of the
    cell a pair is counted in (a wider list only adds candidates; each pair still counts once). cell: at least the
    longest segment column_grid will see (each segment then touches at most 2 x 2 cells)."""
    lo = np.asarray(lo, float).reshape(-1, 3) - margin
    hi = np.asarray(hi, float).reshape(-1, 3) + margin
    g0 = np.array([box_lo[0], box_lo[2]], float)
    ng = np.maximum(np.ceil((np.array([box_hi[0], box_hi[2]], float) - g0) / cell).astype(np.int64), 1)

    def idx(v, a):
        return np.clip(np.floor((v - g0[a]) / cell).astype(np.int64), 0, ng[a] - 1)

    ix0, ix1, iz0, iz1 = idx(lo[:, 0], 0), idx(hi[:, 0], 0), idx(lo[:, 2], 1), idx(hi[:, 2], 1)
    nx, nz = ix1 - ix0 + 1, iz1 - iz0 + 1
    cnt = nx * nz
    ip = np.repeat(np.arange(len(lo)), cnt)
    k = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    cid = (ix0[ip] + k // nz[ip]) * ng[1] + iz0[ip] + k % nz[ip]
    order = np.lexsort((ip, cid))
    start = np.r_[0, np.cumsum(np.bincount(cid, minlength=int(ng[0] * ng[1])))].astype(np.int64)
    return g0, ng, start, ip[order].astype(np.int64)


@partial(dprec.jit, static_argnames=("nmats", "moments", "cell", "chunk"))
def column_grid(o, d, length, planes, mat, lo, hi, g0, ng, cell_start, cell_items, nmats, cell, moments=False,
                chunk=1 << 18):
    """column() through the grid of pack_grid: the candidate (segment, piece) pairs of each segment's 2 x 2 cells are
    expanded in chunks of `chunk` pairs; a piece seen in several cells counts once, in the cell holding the low
    corner of its box's overlap with the segment's box. Segments must not be longer than `cell` (a longer one
    raises nothing but misses pieces: the caller keeps them within a step)."""
    n = o.shape[0]
    dt = dprec.float_of(o)
    e = o + d * length[:, None]
    x0, x1 = jnp.minimum(o[:, 0], e[:, 0]), jnp.maximum(o[:, 0], e[:, 0])
    z0, z1 = jnp.minimum(o[:, 2], e[:, 2]), jnp.maximum(o[:, 2], e[:, 2])

    def idx(v, a):
        return jnp.clip(jnp.floor((v - g0[a]) / cell).astype(jnp.int64), 0, ng[a] - 1)

    cx0, cz0, cx1, cz1 = idx(x0, 0), idx(z0, 1), idx(x1, 0), idx(z1, 1)
    # the (up to) 2 x 2 cells of each segment: slot s = 2 * dx + dz
    dx = jnp.array([0, 0, 1, 1])
    dz = jnp.array([0, 1, 0, 1])
    cx = cx0[:, None] + dx[None]
    cz = cz0[:, None] + dz[None]
    use = (cx <= cx1[:, None]) & (cz <= cz1[:, None]) & (length[:, None] > 0)
    cid = jnp.where(use, cx * ng[1] + cz, 0)
    cnt = jnp.where(use, cell_start[cid + 1] - cell_start[cid], 0).reshape(-1)       # [n * 4]
    end = jnp.cumsum(cnt)
    begin = end - cnt
    total = end[-1] if cnt.shape[0] else jnp.int64(0)
    first = cell_start[cid].reshape(-1)
    cidf, cxf, czf = cid.reshape(-1), cx.reshape(-1), cz.reshape(-1)
    acc = jnp.zeros((n, max(nmats, 1)), dt)
    accs = (acc, acc, acc) if moments else (acc,)
    inv = 1.0 / jnp.where(d == 0., dprec.TINY, d)

    def body(state):
        base, accs = state
        q = base + jnp.arange(chunk, dtype=jnp.int64)
        ok = q < total
        src = jnp.clip(jnp.searchsorted(end, q, side="right"), 0, cnt.shape[0] - 1)
        lane = src // 4
        piece = cell_items[jnp.clip(first[src] + (q - begin[src]), 0, cell_items.shape[0] - 1)]
        plo, phi = lo[piece], hi[piece]
        # count the pair in one cell only: the one holding the low corner of (piece box) n (segment box)
        kx = idx(jnp.maximum(plo[:, 0], x0[lane]), 0)
        kz = idx(jnp.maximum(plo[:, 2], z0[lane]), 1)
        ok = ok & (kx == cxf[src]) & (kz == czf[src])
        ol, dl, il, tm = o[lane], d[lane], inv[lane], length[lane]
        t1 = (plo - ol) * il
        t2 = (phi - ol) * il
        tin = jnp.maximum(jnp.minimum(t1, t2).max(1), 0.)
        tout = jnp.minimum(jnp.maximum(t1, t2).min(1), tm)
        ok = ok & (tout > tin)
        pp = planes[piece]                                       # [chunk, K, 4]
        den = jnp.einsum("mj,mkj->mk", dl, pp[:, :, :3])
        num = pp[:, :, 3] - jnp.einsum("mj,mkj->mk", ol, pp[:, :, :3])
        s = num / jnp.where(den == 0., 1., den)
        enter = jnp.where(den < 0, s, -jnp.inf).max(1)
        leave = jnp.where(den > 0, s, jnp.inf).min(1)
        bad = ((den == 0.) & (num < 0.)).any(1)
        a = jnp.maximum(enter, 0.)
        L = jnp.where(ok & ~bad, jnp.maximum(jnp.minimum(leave, tm) - a, 0.), 0.)
        m = mat[piece]
        if moments:
            a = jnp.where(L > 0, a, 0.)
            e1 = a + L
            vals = (L, 0.5 * (e1 * e1 - a * a), (e1 * e1 * e1 - a * a * a) / 3.0)
        else:
            vals = (L,)
        accs = tuple(x.at[lane, m].add(v) for x, v in zip(accs, vals))
        return base + chunk, accs

    _, accs = lax.while_loop(lambda s: s[0] < total, body, (jnp.int64(0), accs))
    accs = tuple(x[:, :nmats] for x in accs)
    return accs if moments else accs[0]
