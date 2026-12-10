"""JAX twin of world.PieceSet.column: path length (and its first two moments) per material of line segments through
convex pieces, with fixed shapes on the device.

Every (segment, piece) pair is clipped against the piece's bounding box and planes (no grid: the dense [segments,
pieces] form suits the device); the result is reduced per material without host compaction. Same convention as the
NumPy column: segment o + s d, s in [0, length]; a piece's interval [a, b] is clipped to it; padding planes never cut.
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

    def per_mat(x):
        return (jnp.stack([jnp.where(mat[None] == k, x, 0.).sum(1) for k in range(nmats)], axis=1)
                if nmats else jnp.zeros((len(o), 0), dprec.float_of(o)))

    if not moments:
        return per_mat(lengths)
    a = jnp.where(lengths > 0, enter, 0.)          # pairs that miss carry no moments (and no inf - inf)
    e1 = a + lengths
    return (per_mat(lengths), per_mat(0.5 * (e1 * e1 - a * a)), per_mat((e1 * e1 * e1 - a * a * a) / 3.0))
