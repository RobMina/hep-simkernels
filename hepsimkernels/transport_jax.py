"""JAX twins of the transport pieces: sliced slab loss, Highland increments, correlated scattering, the CSDA range
rules, and transport.step_transport (material-only stepping through a world of convex pieces) on the device.

Physics follows transport.py; RNG streams differ (jax.random keys folded per batch, step and material, or per
track with StepTransport.run(ids=...): then a track draws the same random numbers whatever its batch, and its result
agrees to rounding), the distributions do not. step_transport runs as one jitted program per fixed-shape batch:
every lane takes the same number of steps (lanes that left the box or stopped are masked), and each lane's polyline
segments go to a fixed-capacity buffer that the host compacts. Float32 and float64 follow hepsimkernels.precision.
"""
from functools import partial

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from . import eloss, eloss_jax as ej, materials, muradiative_jax as RJ
from . import precision as dprec
from . import transport as T
from . import world_jax as WJ

dprec.register(__name__)   # JAX creators and samplers here follow the device float

jax.config.update("jax_enable_x64", True)

RAD_FOLD = 0x52414401      # radiative stream of a slab: fold_in(slab key, RAD_FOLD)
MSC_FOLD = 0x4D534301      # scattering stream of a step: fold_in(step key, MSC_FOLD)
TRACK_FOLD = 0x54524B01    # per-track streams: fold_in(fold_in(key(seed), TRACK_FOLD), id), apart from batch keys

# the track keys of a batch's ids (one compiled program for every run)
_track_keys = jax.jit(jax.vmap(jax.random.fold_in, (None, 0)))


def _lane_keys(key, p):
    """True when key holds one key per lane of p (a typed key array shaped like p, or raw keys [*p.shape, 2])."""
    return RJ._per_lane_keys(key, p)


def _fold(key, data, p):
    """fold_in(key, data) of one key, or of each lane's key (_lane_keys)."""
    if _lane_keys(key, p):
        return jax.vmap(jax.random.fold_in, (0, None))(key, data)
    return jax.random.fold_in(key, data)


def _per_lane(fn, key, *lanes):
    """fn(key, *lanes) with one key for every lane; with one key per lane (_lane_keys), fn on each lane alone
    (shape-1 slices of the lane arrays, vmapped), so a lane's draws come from its own key whatever the other lanes
    are."""
    if not _lane_keys(key, lanes[0]):
        return fn(key, *lanes)
    out = jax.vmap(lambda k, *a: fn(k, *(x[None] for x in a)))(key, *lanes)
    return jax.tree_util.tree_map(lambda x: x[:, 0], out)


def p_after(p, loss):
    """|p| after losing kinetic energy `loss` [MeV], floored at 0 (transport._p_after)."""
    tk = jnp.sqrt(p * p + eloss.MMU ** 2) - eloss.MMU - loss
    return jnp.sqrt(jnp.maximum((jnp.maximum(tk, 0.) + eloss.MMU) ** 2 - eloss.MMU ** 2, 0.))


@partial(dprec.jit, static_argnames=("sampler",))
def slab_loss(key, c, p, length, sampler=None):
    """Ionisation part of transport.slab_loss (slicing, stopping and mean-tail rules) with fixed-shape lanes; c a
    Material or eloss_jax.MatConsts; key: one key, or one per lane (each lane's slices from its own key).
    sampler(key, c, p, step, tcut): the per-slice Urban sampler, eloss_jax.sample_loss by default (a faster execution
    twin with the same distribution may be passed). Radiative loss: after_ionisation."""
    sampler = ej.sample_loss if sampler is None else sampler
    tk0 = jnp.sqrt(p * p + eloss.MMU ** 2) - eloss.MMU

    def cond(state):
        i, left, lost = state
        return (i < T.N_SLICES_MAX) & jnp.any((left > 0) & (tk0 - lost > T.TK_STOP))

    def body(state):
        i, left, lost = state
        tk = tk0 - lost
        go = (left > 0) & (tk > T.TK_STOP)
        pg = jnp.sqrt(jnp.maximum((jnp.maximum(tk, 0.) + eloss.MMU) ** 2 - eloss.MMU ** 2, 1e-6))
        dd = ej.dedx_restricted(c, pg, 1e9)
        fine = T.SLICE_FRAC * tk / jnp.maximum(dd, 1e-30)
        step = jnp.where(tk > 3. * dd * left, left / T.MAX_SLICES_PER_SLAB, fine)
        step = jnp.minimum(left, jnp.maximum(step, fine))
        step = jnp.where(left <= step * 1.0001, left, step)
        step = jnp.where(go, step, 0.)
        dl = _per_lane(lambda k, pp, ss: sampler(k, c, pp, ss, 1e9), _fold(key, i, p), pg, step)
        dl = jnp.where(dl >= tk, dd * step, dl)
        return i + 1, left - step, lost + jnp.where(go, dl, 0.)

    _, left, lost = lax.while_loop(cond, body, (0, length, jnp.zeros_like(p)))
    rest = (left > 0) & (tk0 - lost > T.TK_STOP)
    pg = jnp.sqrt(jnp.maximum((jnp.maximum(tk0 - lost, 0.) + eloss.MMU) ** 2 - eloss.MMU ** 2, 1e-6))
    lost += jnp.where(rest, ej.dedx_restricted(c, pg, 1e9) * left, 0.)
    return jnp.where(tk0 - lost <= T.TK_STOP, tk0, jnp.minimum(lost, tk0))


def highland_var_increment(p, x_prev, x_new, mass=eloss.MMU):
    """transport.highland_var_increment on the device."""
    p = jnp.maximum(p, 1e-3)
    beta2 = p * p / (p * p + mass * mass)

    def g(x):
        x = jnp.maximum(x, 0.)
        return jnp.where(x > 0, x * (1 + 0.038 * jnp.log(jnp.maximum(x, 1e-30) / beta2)) ** 2, 0.)

    return (13.6 ** 2 / (beta2 * p * p)) * jnp.maximum(g(x_new) - g(x_prev), 0.)


def msc_sample(key, var, e1, e2):
    """transport.msc_sample on the device: correlated (angle, displacement) [n, 2] in two transverse planes."""
    kt, ky = jax.random.split(key)
    z_t = jax.random.normal(kt, (len(var), 2))
    z_y = jax.random.normal(ky, (len(var), 2))
    a = jnp.sqrt(jnp.maximum(var, 0.))
    dth = z_t * a[:, None]
    dy = dth * e1[:, None] + z_y * (a * jnp.sqrt(jnp.maximum(e2 - e1 ** 2, 0.)))[:, None]
    return dth, dy


def kick(pos, d, dth, dy):
    """transport.kick on the device."""
    ref = jnp.where(jnp.abs(d[:, :1]) < 0.9, jnp.array([1., 0., 0.]), jnp.array([0., 0., 1.]))
    u = jnp.cross(d, ref)
    u /= jnp.linalg.norm(u, axis=1)[:, None]
    v = jnp.cross(d, u)
    dn = d + u * jnp.tan(dth[:, :1]) + v * jnp.tan(dth[:, 1:])
    return pos + u * dy[:, :1] + v * dy[:, 1:], dn / jnp.linalg.norm(dn, axis=1)[:, None]


def box_exit(o, d, lo, hi):
    """transport.box_exit on the device."""
    ta, tb = (lo - o) / d, (hi - o) / d
    big = jnp.finfo(dprec.float_of(o)).max
    t = jnp.nan_to_num(jnp.maximum(ta, tb), nan=big, posinf=big, neginf=-big).min(1)
    return jnp.maximum(t, 0.)


def box_exit_gap(o, d, lo, hi):
    """(box_exit, open): open is False for lanes within 4 ulps of their exit face in that face's coordinate. In
    float32 a track that close cannot move: a step of box_exit (split at its kink) shifts the coordinate by less
    than half an ulp, so it would step in place until max_iter; such a lane has left the box. Float64: ~1e-11 mm."""
    ta, tb = (lo - o) / d, (hi - o) / d
    big = jnp.finfo(dprec.float_of(o)).max
    tt = jnp.nan_to_num(jnp.maximum(ta, tb), nan=big, posinf=big, neginf=-big)
    a = jnp.argmin(tt, axis=1)[:, None]
    rem = jnp.maximum(jnp.take_along_axis(tt, a, 1)[:, 0], 0.)
    da = jnp.take_along_axis(d, a, 1)[:, 0]
    face = jnp.where(da > 0, jnp.take(hi, a[:, 0]), jnp.take(lo, a[:, 0]))
    tol = 4 * jnp.finfo(dprec.float_of(o)).eps * jnp.maximum(jnp.abs(face), 1.)
    return rem, rem * jnp.abs(da) > tol


def range_tables(mats):
    """Stacked (T [M, k], R [M, k]) CSDA tables (transport.range_table) of a list of materials (NumPy, float64)."""
    tabs = [T.range_table(m) for m in mats]
    return np.stack([t[0] for t in tabs]), np.stack([t[1] for t in tabs])


def csda_range(tg, rg, p):
    """CSDA range [mm] at |p| from one material's table (tg, rg)."""
    return jnp.interp(jnp.sqrt(p * p + eloss.MMU ** 2) - eloss.MMU, tg, rg)


def range_loss(tg, rg, p, length, g=None):
    """transport.range_loss on the device, from one material's table (tg, rg)."""
    tin = jnp.sqrt(p * p + eloss.MMU ** 2) - eloss.MMU
    r0 = jnp.interp(tin, tg, rg)
    if g is not None:
        r0 = r0 * jnp.maximum(1 + T.RANGE_STRAGGLE * g, 0.)
    rout = r0 - length
    return tin - jnp.where(rout > 0, jnp.interp(rout, rg, tg), 0.)


class StepTransport:
    """transport.step_transport on the device for one world: pieces (a world.PieceSet, or None for no material) with
    materials {name: Material}, the transport box [lo, hi], the step [mm]. Prepare once, then run() any number of
    track sets; batches of batch_size lanes run as one compiled program each.

    seg_cap: polyline segments kept per track (each step closes at most one; default from the box diagonal, capped at
    max_iter + 1 so a large box with a short step cannot size the buffers past what a track can fill); a track
    that would need more raises, as does a track still inside the box after max_iter steps (as step_transport).
    sampler: per-slice Urban sampler for slab_loss (default eloss_jax.sample_loss).
    grid: the steps' column through an x-z grid of pieces (world_jax.column_grid, cost follows the pieces near each
    step) instead of every piece (world_jax.column); None: the grid above GRID_MIN pieces. The straight-line
    line_material always uses every piece.
    navigator: in place of pieces (give pieces=None), a device navigator with ``names`` (its material keys) and
    ``column_moments(o, d, length)`` -> (length, int s ds, int s^2 ds) [n, len(names)], e.g. csg_jax.
    DeviceNestedNavigator for exact nested GDML volumes; the steps' and line_material's columns come from it."""

    GRID_MIN = 64

    def __init__(self, pieces, mats, lo, hi, step=500.0, batch_size=8192, seg_cap=None, max_iter=400,
                 radiative=True, sampler=None, grid=None, navigator=None):
        if batch_size < 1 or step <= 0:
            raise ValueError("batch_size and step must be positive")
        self.navigator = navigator
        if navigator is not None:
            if pieces is not None and len(pieces):
                raise ValueError("step transport: give pieces or a navigator, not both")
            self.world, self.names = None, list(navigator.names)
        elif pieces is not None and len(pieces):
            self.world, self.names = WJ.pack(pieces)
        else:
            self.world, self.names = None, []
        missing = sorted(set(self.names) - set(mats))
        if missing:
            raise ValueError(f"step transport: no Material for {missing}")
        self.mats = [mats[m] for m in self.names]
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.step, self.batch_size, self.max_iter = float(step), int(batch_size), int(max_iter)
        diag = float(np.linalg.norm(self.hi - self.lo))
        self.seg_cap = (int(seg_cap) if seg_cap is not None
                        else min(int(np.ceil(1.5 * diag / self.step)) + 8, self.max_iter + 1))
        self.radiative, self.sampler = bool(radiative), sampler
        self.consts = [ej.consts(m) for m in self.mats]
        self.x0 = [float(eloss.radiation_length_mm(m)) for m in self.mats]
        self.tables = range_tables(self.mats) if self.mats else (np.zeros((0, 2)), np.zeros((0, 2)))
        n_pieces = 0 if self.world is None else len(self.world[1])
        self.use_grid = bool(n_pieces) and (n_pieces > self.GRID_MIN if grid is None else bool(grid))
        self.cell = self.step * 1.01 + 1.0      # a step spans at most 2 x 2 cells, with room for rounding
        self.grid = (WJ.pack_grid(self.world[2], self.world[3], self.lo, self.hi, self.cell) if self.use_grid
                     else ())
        self.kernel = dprec.jit(self._batch)
        self.line_kernel = dprec.jit(self._line)

    # -- device programs -------------------------------------------------------------------------------------------

    def _column(self, world, o, d, length, dense=False):
        if self.navigator is not None:
            return self.navigator.column_moments(o, d, length)
        if self.world is None:
            z = jnp.zeros((len(o), 0), dprec.float_of(o))
            return z, z, z
        if self.use_grid and not dense:
            return WJ.column_grid(o, d, length, *world, len(self.names), self.cell, moments=True)
        return WJ.column(o, d, length, *world[:4], len(self.names), moments=True)

    def _line(self, o, d, p, t, world, tg, rg):
        # the column of the reversed line from the end point: its second moment is the lever term int (t - s)^2 ds
        # itself (as transport.line_material; the expansion about the start cancels in float32)
        m0, _, m2 = self._column(world, o + d * t[:, None], -d, t, dense=True)
        f, X, lev2 = jnp.zeros_like(p), jnp.zeros_like(p), jnp.zeros_like(p)
        for j, x0 in enumerate(self.x0):
            f += m0[:, j] / jnp.maximum(csda_range(tg[j], rg[j], p), 1e-30)
            X += m0[:, j] / x0
            lev2 += m2[:, j] / x0
        var = highland_var_increment(p, 0., X)
        return f, jnp.sqrt(var), jnp.sqrt(var * jnp.where(X > 0, jnp.maximum(lev2, 0.) / jnp.maximum(X, 1e-30), 0.))

    def _batch(self, key, o, d, p, valid, world, tg, rg, lo, hi):
        n, S, M = o.shape[0], self.seg_cap, len(self.names)
        rows = jnp.arange(n)
        rads = [RJ.table(m) for m in self.mats] if self.radiative else []
        dedx_air = ej.dedx_restricted(materials.AIR, jnp.maximum(p, 1.), 1e9)
        zero = jnp.zeros_like(p)

        def append(bufs, nseg, overflow, flag, vals):
            idx = jnp.minimum(nseg, S - 1)
            out = []
            for b, v in zip(bufs, vals):
                f = flag[:, None] if b.ndim == 3 else flag
                out.append(b.at[rows, idx].set(jnp.where(f, v, b[rows, idx])))
            return tuple(out), nseg + flag.astype(nseg.dtype), overflow | jnp.any(flag & (nseg >= S))

        def step_body(st):
            (i, pos, dirn, pc, dist, xcum, stopped, active, s_start, s_dist, s_p, bufs, nseg, over) = st
            k = _fold(key, i, p)
            rem, open_ = box_exit_gap(pos, dirn, lo, hi)
            act = active & (rem > 1e-6) & open_
            L = jnp.where(act, jnp.minimum(rem, self.step), 0.)
            m0, m1, m2 = self._column(world, pos, dirn, L)
            p_in = pc
            live, stop_at = act, jnp.full_like(p, jnp.inf)
            xs, s1, s2, solid = zero, zero, zero, zero
            for j in range(M):
                ln, a1, a2 = m0[:, j], m1[:, j], m2[:, j]
                hit = (ln > 0) & live
                kj = _fold(k, j, p)

                def mat_step(args, j=j, ln=ln, a1=a1, hit=hit, kj=kj):
                    pc, live, stop_at = args
                    lh = jnp.where(hit, ln, 0.)
                    tk0 = jnp.sqrt(pc * pc + eloss.MMU ** 2) - eloss.MMU
                    rl = range_loss(tg[j], rg[j], pc, lh)
                    near = hit & (rl > T.RANGE_NEAR * tk0)
                    # near the end of the range the straggled range loss replaces the slab loss, so those lanes are
                    # left out of the slicing (each lane's loss law is unchanged; the loop no longer waits ~90 slices
                    # for the lanes about to stop)
                    li = jnp.where(near, 0., lh)
                    loss = slab_loss(_fold(kj, 0, p), self.consts[j], pc, li, self.sampler)
                    if self.radiative:
                        loss = RJ.after_ionisation(_fold(kj, RAD_FOLD, p), rads[j], pc, li, loss)
                    g = jnp.where(near, _per_lane(lambda kk, x: jax.random.normal(kk, x.shape), _fold(kj, 2, p),
                                                  pc), 0.)
                    loss = jnp.where(near, range_loss(tg[j], rg[j], pc, lh, g), loss)
                    out = hit & (loss >= tk0)
                    r = csda_range(tg[j], rg[j], pc) * jnp.maximum(1 + T.RANGE_STRAGGLE * g, 0.)
                    entry = jnp.maximum(a1 / jnp.where(ln > 0, ln, 1.) - ln / 2, 0.)
                    stop_at = jnp.where(out, jnp.minimum(stop_at, entry + jnp.clip(r, 0., ln)), stop_at)
                    pc = jnp.where(hit, jnp.where(out, 0., p_after(pc, loss)), pc)
                    return pc, live & ~out, stop_at

                pc, live, stop_at = lax.cond(jnp.any(hit), mat_step, lambda a: a, (pc, live, stop_at))
                xs += ln / self.x0[j]
                s1 += a1 / self.x0[j]
                s2 += a2 / self.x0[j]
                solid += ln
            air = jnp.maximum(L - solid, 0.)
            pc = jnp.where(live, p_after(pc, dedx_air * air), pc)
            # ranged out in this step: close the segment at the stop point
            dead = act & ~live
            sl = jnp.minimum(stop_at, L)
            bufs, nseg, over = append(bufs, nseg, over, dead,
                                      (s_start, dirn, (dist - s_dist) + sl, s_p, s_dist))
            dist = jnp.where(dead, dist + sl, dist)
            stopped = stopped | dead
            # no material in the step: move on, the segment stays open
            sc = live & (xs > 0)
            ns = live & ~(xs > 0)
            pos = jnp.where(ns[:, None], pos + dirn * L[:, None], pos)
            dist = jnp.where(ns, dist + L, dist)
            # material: kink at its x/X0 centroid, close the segment there, open the next one after the kick
            xsafe = jnp.where(xs > 0, xs, 1.)
            c1, c2 = s1 / xsafe, s2 / xsafe
            var = highland_var_increment(jnp.sqrt(p_in * jnp.maximum(pc, 1.)), xcum, xcum + xs)
            dth, dy = _per_lane(msc_sample, _fold(k, MSC_FOLD, p), var, zero, jnp.maximum(c2 - c1 ** 2, 0.))
            xcum = jnp.where(sc, xcum + xs, xcum)
            kink = pos + dirn * c1[:, None]
            bufs, nseg, over = append(bufs, nseg, over, sc,
                                      (s_start, dirn, (dist - s_dist) + c1, s_p, s_dist))
            d1 = dist + c1
            pk, dk = kick(kink, dirn, dth, dy)
            s_start = jnp.where(sc[:, None], pk, s_start)
            s_dist = jnp.where(sc, d1, s_dist)
            s_p = jnp.where(sc, pc, s_p)
            rest = L - c1
            pos = jnp.where(sc[:, None], pk + dk * rest[:, None], pos)
            dirn = jnp.where(sc[:, None], dk, dirn)
            dist = jnp.where(sc, d1 + rest, dist)
            active = live & (pc > 1.)
            return (i + 1, pos, dirn, pc, dist, xcum, stopped, active, s_start, s_dist, s_p, bufs, nseg, over)

        def cond(st):
            return (st[0] < self.max_iter) & jnp.any(st[7])

        bufs = (jnp.zeros((n, S, 3)), jnp.zeros((n, S, 3)), jnp.zeros((n, S)), jnp.zeros((n, S)), jnp.zeros((n, S)))
        st = (0, o, d, p, zero, zero, jnp.zeros(n, bool), valid & (p > 1.), o, zero, p, bufs,
              jnp.zeros(n, jnp.int32), jnp.array(False))
        st = lax.while_loop(cond, step_body, st)
        (_, pos, dirn, pc, dist, _, stopped, active, s_start, s_dist, s_p, bufs, nseg, over) = st
        # the open segments of the tracks that left the box (or never moved): to the box exit
        op = ~stopped
        bufs, nseg, over = append(bufs, nseg, over, op,
                                  (s_start, dirn, (dist - s_dist) + box_exit(pos, dirn, lo, hi), s_p, s_dist))
        # still inside: a lane that left the box on the last allowed step is done, not stuck
        rem, open_ = box_exit_gap(pos, dirn, lo, hi)
        return bufs, nseg, dist, pc, stopped, over, jnp.any(active & valid & (rem > 1e-6) & open_)

    # -- host drivers ----------------------------------------------------------------------------------------------

    def _world_args(self):
        tg, rg = self.tables
        return (tuple(self.world) + tuple(self.grid) if self.world is not None else ()), tg, rg

    def line_material(self, o, d, p, t):
        """transport.line_material on the device (this world): (range fraction, Highland angle, displacement [mm])."""
        o, d, p, t = (np.asarray(a, np.float64) for a in (o, d, p, t))
        world, tg, rg = self._world_args()
        out = [np.zeros(len(p)) for _ in range(3)]
        b = self.batch_size
        for start in range(0, len(p), b):
            m = min(b, len(p) - start)
            pad = lambda a, fill: np.concatenate([a[start:start + m], np.broadcast_to(fill, (b - m,) + a.shape[1:])])
            res = dprec.host(jax.device_get(self.line_kernel(
                *dprec.dev((pad(o, 0.), pad(d, np.array([0., -1., 0.])), pad(p, 1000.), pad(t, 0.), world, tg, rg)))))
            for k in range(3):
                out[k][start:start + m] = res[k][:m]
        return tuple(out)

    def run(self, o, d, p, seed, first_batch=0, ids=None):
        """step_transport's (segments, path length, |p| at the end, stopped) for tracks o + s d with |p| p; seed: an
        integer (batch i draws from fold_in(key(seed), first_batch + i), so results depend on batch_size; a caller
        that splits a sample into blocks passes the batches already used as first_batch).
        ids: one integer in [0, 2**32) per track, unique over everything drawn with this seed (a caller that splits a
        sample into blocks passes the sample-wide ids; first_batch must stay 0). Track t then draws only from its own
        stream (fold_in(fold_in(key(seed), TRACK_FOLD), ids[t])): the same random numbers whatever the batch size,
        its batch's other tracks or the order of the tracks, so its result agrees to rounding (column sums and
        matmuls may round differently at another batch shape). Tracks with equal ids draw equal numbers."""
        o, d, p = (np.asarray(a, np.float64) for a in (o, d, p))
        n = len(p)
        if n and (not np.isfinite(o).all() or not np.isfinite(d).all() or not np.isfinite(p).all()):
            raise ValueError("step transport needs finite tracks")
        key = jax.random.key(int(seed) & 0xffffffff)
        if ids is not None:
            ids = np.asarray(ids)
            if ids.shape != (n,) or (n and (not np.issubdtype(ids.dtype, np.integer) or ids.min() < 0
                                             or ids.max() >= 2 ** 32)):
                raise ValueError("step transport: ids must be one integer in [0, 2**32) per track")
            if first_batch:
                raise ValueError("step transport: first_batch is for batch streams; with ids pass sample-wide ids")
            ids = ids.astype(np.uint32)
            tkey = jax.random.fold_in(key, TRACK_FOLD)
        world, tg, rg = self._world_args()
        b = self.batch_size
        dist, pend, stopped = np.zeros(n), np.zeros(n), np.zeros(n, bool)
        parts = []
        for i, start in enumerate(range(0, n, b)):
            m = min(b, n - start)
            ob = np.tile(self.lo - 1.0, (b, 1)); ob[:m] = o[start:start + m]
            db = np.tile([0., -1., 0.], (b, 1)); db[:m] = d[start:start + m]
            pb = np.zeros(b); pb[:m] = p[start:start + m]
            if ids is None:
                bk = jax.random.fold_in(key, first_batch + i)
            else:
                ib = np.zeros(b, np.uint32); ib[:m] = ids[start:start + m]
                bk = _track_keys(tkey, jnp.asarray(ib))
            res = self.kernel(bk, *dprec.dev((ob, db, pb)), jnp.arange(b) < m,
                              *dprec.dev((world, tg, rg, self.lo, self.hi)))
            bufs, nseg, dd, pc, st, over, still = dprec.host(jax.device_get(res))
            if bool(over):
                raise RuntimeError(f"step transport: a track needs more than seg_cap={self.seg_cap} segments")
            if bool(still):
                raise RuntimeError(f"step transport: tracks still inside the box after {self.max_iter} steps")
            nseg = np.asarray(nseg[:m], np.int64)
            keep = np.arange(self.seg_cap)[None] < nseg[:, None]
            parts.append((np.repeat(np.arange(start, start + m), nseg),) + tuple(a[:m][keep] for a in bufs))
            dist[start:start + m], pend[start:start + m], stopped[start:start + m] = dd[:m], pc[:m], st[:m]
        if parts:
            seg = tuple(np.concatenate([q[j] for q in parts]) for j in range(6))
        else:
            seg = (np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0), np.zeros(0))
        return seg, dist, pend, stopped

    def n_batches(self, n):
        """Batches run() uses for n tracks."""
        return -(-int(n) // self.batch_size)
