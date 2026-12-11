"""Device twin of navigator.Navigator: the label at points and the path length per label along chords, on the adaptive
candidate grid (navigator.build_grid). Same arithmetic as the NumPy reference, in the dtype of the positions (the
tables are held in `dtype`, by default the device float of hepsimkernels.precision, and cast to the positions' dtype
at use). In float32, plane offsets and positions are absolute coordinates: about 1e-7 relative, 0.01 mm at 1e5 mm.

A chord from x0 must be no longer than `reach_at(x0)`, the reach of the leaf holding x0 (a transport caps its steps
by it): then the leaf's candidates are every piece the chord can touch. Points are tested against the candidates of
their own leaf (`locate`) or of the chord's start (`locate_chord`, for points along a chord: one gather per chord).

Exact solids (navigator's `exact` model) need a device twin: `exact_device(exact, origin, cell, shape, reach, dtype)`
-> an object with `locate_layer(x)` and `layer_columns(x0, x1)` as the host model's, built on the level-0 cells of the
grid (origin, cell, shape) for chords up to `reach`.

The methods are plain JAX functions of their array arguments: jit them (dprec.jit, jax.jit) or call them inside a
jitted kernel. Units: mm.
"""
import numpy as np

import jax
import jax.numpy as jnp

from . import precision as dprec
from .navigator import build_grid, clip

dprec.register(__name__)   # JAX creators here follow the device float

jax.config.update("jax_enable_x64", True)


class DeviceNavigator:
    """JAX twin of navigator.Navigator on an adaptive candidate grid (build_grid). `locate(x)`, `columns(x0, x1)`
    compute in the dtype of x; a chord from x0 must be no longer than `reach_at(x0)`. exact_device: the device twin
    factory of the geometry's exact model (required when it has one)."""

    def __init__(self, geom, cell=100.0, reach=100.0, dtype=None, cap=128, depth=4, exact_device=None):
        self.geom, self.reach = geom, float(reach)
        g = build_grid(geom, cell, reach, cap, depth)
        self.grid = g
        dt = dprec.FLOAT if dtype is None else dtype
        self.n_labels = geom.n_labels
        self.origin = jnp.asarray(g.origin, dt)
        self.cell = g.cell
        self.shape = jnp.asarray(g.shape)
        self.depth = g.depth
        self.child = jnp.asarray(g.child)
        self.leaf = jnp.asarray(g.leaf)
        self.node_reach = jnp.asarray(g.reach, dt)
        self.buckets = []
        for (off, items), mine in zip(g.lists, g.bucket_pieces):
            if mine.size == 0:
                continue
            cnt = np.diff(off)
            C = max(1, int(cnt.max()))
            K = max(1, int(max((np.abs(geom.planes[p][:, :3]).sum(1) > 0).sum() for p in mine)))
            P = np.zeros((mine.size + 1, K, 4))
            P[:, :, 3] = 1.0
            for i, p in enumerate(mine):
                rows = geom.planes[p][np.abs(geom.planes[p][:, :3]).sum(1) > 0]
                P[i, :len(rows)] = rows
            P[-1, 0] = [0.0, 0.0, 0.0, -1.0]                      # the last piece: empty, for padding
            self.buckets.append(dict(off=jnp.asarray(off[:-1]), cnt=jnp.asarray(cnt), items=jnp.asarray(
                np.r_[items, mine.size]), C=C, empty=mine.size, planes=jnp.asarray(P, dt),
                sign=jnp.asarray(np.r_[geom.sign[mine], 0]), label=jnp.asarray(np.r_[geom.label[mine], 0])))
        self.max_candidates = sum(b["C"] for b in self.buckets)
        self.exact = None
        if geom.exact is not None:                              # exact solids on the level-0 cells (reach: reach)
            if exact_device is None:
                raise ValueError("the geometry has an exact model: give its device twin (exact_device)")
            self.exact = exact_device(geom.exact, g.origin, g.cell, g.shape, reach, dt)
            self.exact_label = jnp.asarray(geom.exact_label)

    def _node(self, x):
        org = self.origin.astype(x.dtype)
        ijk = jnp.floor((x - org) / self.cell).astype(jnp.int32)
        ok = jnp.all((ijk >= 0) & (ijk < self.shape), axis=-1)
        ijk = jnp.clip(ijk, 0, self.shape - 1)
        node = (ijk[..., 0] * self.shape[1] + ijk[..., 1]) * self.shape[2] + ijk[..., 2]
        lo = org + ijk.astype(x.dtype) * self.cell
        size = jnp.full(x.shape[:-1], self.cell, x.dtype)
        for _ in range(self.depth):
            ch = self.child[node]
            inner = ch >= 0
            s2 = 0.5 * size
            o = (x - lo >= s2[..., None]).astype(jnp.int32)
            nxt = ch + o[..., 0] * 4 + o[..., 1] * 2 + o[..., 2]
            lo = jnp.where(inner[..., None], lo + o.astype(x.dtype) * s2[..., None], lo)
            size = jnp.where(inner, s2, size)
            node = jnp.where(inner, nxt, node)
        return node, ok

    def reach_at(self, x):
        """[n] the longest chord from x [n, 3] that columns() resolves (the geometry's reach outside the grid)."""
        node, ok = self._node(x)
        return jnp.where(ok, self.node_reach.astype(x.dtype)[node], self.reach)

    def _cands(self, x):
        """Per bucket: candidate piece indices [n, C] of the leaf of x (the empty piece where none)."""
        node, ok = self._node(x)
        lf = jnp.maximum(self.leaf[node], 0)
        out = []
        for b in self.buckets:
            i = jnp.arange(b["C"])
            use = ok[:, None] & (i[None, :] < b["cnt"][lf][:, None])
            idx = jnp.where(use, b["off"][lf][:, None] + i[None, :], b["items"].shape[0] - 1)
            out.append((b, jnp.where(use, b["items"][idx], b["empty"])))
        return out

    def _labels(self, b, c, w):
        return jax.vmap(lambda lab, ww: jnp.zeros(self.n_labels, ww.dtype).at[lab].add(ww))(b["label"][c], w)

    def locate(self, x):
        """[n] label of each point x [n, 3] (0: vacuum)."""
        eps = 1e-9 if x.dtype == jnp.float64 else 1e-4
        cnt = jnp.zeros((x.shape[0], self.n_labels), jnp.int32)
        for b, c in self._cands(x):
            P = b["planes"].astype(x.dtype)[c]                         # [n, C, K, 4]
            inside = jnp.all(jnp.einsum("nckj,nj->nck", P[..., :3], x) <= P[..., 3] + eps, axis=-1)
            cnt = cnt + self._labels(b, c, jnp.where(inside, b["sign"][c], 0))
        best = jnp.argmax(cnt, axis=-1)
        out = jnp.where(jnp.take_along_axis(cnt, best[:, None], 1)[:, 0] > 0, best, 0)
        if self.exact is not None:
            lay = self.exact.locate_layer(x)
            out = jnp.where(lay > 0, self.exact_label[jnp.maximum(lay - 1, 0)], out)
        return out

    def locate_chord(self, x0, pts):
        """[n, T] labels of the points pts [n, T, 3] on the chords from x0 [n, 3] (each within reach_at(x0) of x0),
        tested against the candidates of x0's leaf as columns() does: one gather of the candidates per chord, the
        points one at a time (lax.scan), so the memory is that of one locate of n points, not of n T."""
        eps = 1e-9 if x0.dtype == jnp.float64 else 1e-4
        cands = self._cands(x0)
        Ps = [b["planes"].astype(x0.dtype)[c] for b, c in cands]                  # [n, C, K, 4] per bucket

        def one(_, x):
            cnt = jnp.zeros((x.shape[0], self.n_labels), jnp.int32)
            for (b, c), P in zip(cands, Ps):
                inside = jnp.all(jnp.einsum("nckj,nj->nck", P[..., :3], x) <= P[..., 3] + eps, axis=-1)
                cnt = cnt + self._labels(b, c, jnp.where(inside, b["sign"][c], 0))
            best = jnp.argmax(cnt, axis=-1)
            out = jnp.where(jnp.take_along_axis(cnt, best[:, None], 1)[:, 0] > 0, best, 0)
            if self.exact is not None:
                lay = self.exact.locate_layer(x)
                out = jnp.where(lay > 0, self.exact_label[jnp.maximum(lay - 1, 0)], out)
            return None, out
        return jax.lax.scan(one, None, jnp.swapaxes(pts, 0, 1))[1].T

    def columns(self, x0, x1):
        """[n, L] path length per label along the chords x0 -> x1 [n, 3] (label 0: the rest), candidates of x0's
        leaf."""
        L = jnp.linalg.norm(x1 - x0, axis=-1)
        out = jnp.zeros((x0.shape[0], self.n_labels), x0.dtype)
        for b, c in self._cands(x0):
            t = clip(b["planes"].astype(x0.dtype)[c], x0[:, None], x1[:, None], jnp)
            out = out + self._labels(b, c, b["sign"][c].astype(x0.dtype) * t)
        out = jnp.clip(out, 0.0, None) * L[:, None]
        if self.exact is not None:
            out = out.at[:, self.exact_label].add(self.exact.layer_columns(x0, x1))
        rest = jnp.clip(L - out[:, 1:].sum(1), 0.0, None)
        return out.at[:, 0].set(rest)
