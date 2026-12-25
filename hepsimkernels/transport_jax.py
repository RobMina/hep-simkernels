"""JAX twins of the transport pieces: sliced slab loss, Highland increments, correlated scattering, the CSDA range
rules, and transport.step_transport (stepping through a world of convex pieces, straight or in a magnetic field) on
the device.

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

from . import eloss, eloss_jax as ej, ehelix_jax as EJ, materials, msc_jax as MJ, mucorr_jax as MC, muradiative_jax as RJ
from . import precision as dprec
from . import transport as T
from . import world_jax as WJ

dprec.register(__name__)   # JAX creators and samplers here follow the device float

jax.config.update("jax_enable_x64", True)

RAD_FOLD = 0x52414401      # radiative stream of a slab: fold_in(slab key, RAD_FOLD)
MSC_FOLD = 0x4D534301      # scattering stream of a step: fold_in(step key, MSC_FOLD)
DELTA_FOLD = 0x444C5401    # delta rays of a slice: fold_in(slice key, DELTA_FOLD)
TAIL_FOLD = 0x5441494C     # single-scattering tail of an arc: fold_in(arc key, TAIL_FOLD), split per lane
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


def charge_tables(mat, corrections):
    """The range tables mean_loss_rule reads on the device for `mat`: (T, R) of transport.range_table, stacked
    [mu-, mu+] (shape [2, k]) with the corrections (their charge-odd terms), one charge-even pair (shape [k]) without."""
    if not corrections:
        return T.range_table(mat, False)
    a, b = T.range_table(mat, True, -1.0), T.range_table(mat, True, 1.0)
    return np.stack([a[0], b[0]]), np.stack([a[1], b[1]])


def mean_loss_rule(tk, step, dedx, rtab, charge=None):
    """transport.mean_loss_rule on the device: dE/dx x step up to LIN_LOSS_LIMIT of the kinetic energy tk, otherwise
    tk - T(R(tk) - step) from rtab (charge_tables; per charge: the lane's sign picks the table, mu- for a negative
    charge, mu+ otherwise; StepTransport.run accepts only nonzero charges)."""
    tg, rg = rtab
    tg, rg = jnp.asarray(tg, tk.dtype), jnp.asarray(rg, tk.dtype)
    if tg.ndim == 1:
        r = jnp.interp(tk, tg, rg) - step
        t_out = jnp.interp(jnp.maximum(r, 0.), rg, tg)
    else:
        if charge is None:
            raise ValueError("mean_loss_rule: per-charge tables need the charge")
        neg = jnp.broadcast_to(jnp.asarray(charge) < 0, tk.shape)
        r = jnp.where(neg, jnp.interp(tk, tg[0], rg[0]), jnp.interp(tk, tg[1], rg[1])) - step
        rp = jnp.maximum(r, 0.)
        t_out = jnp.where(neg, jnp.interp(rp, rg[0], tg[0]), jnp.interp(rp, rg[1], tg[1]))
    full = dedx * step
    return jnp.where(full > T.LIN_LOSS_LIMIT * tk, tk - jnp.where(r > 0, t_out, 0.), full)


@partial(dprec.jit, static_argnames=("sampler", "tcut"))
def slab_loss(key, c, p, length, sampler=None, tcut=1e9, corr=None, charge=None, rtab=None):
    """Ionisation part of transport.slab_loss (slicing, stopping and mean-tail rules) with fixed-shape lanes; c a
    Material or eloss_jax.MatConsts; key: one key, or one per lane (each lane's slices from its own key).
    sampler(key, c, p, step, tcut): the per-slice Urban sampler, eloss_jax.sample_loss by default (a faster execution
    twin with the same distribution may be passed). Radiative loss: after_ionisation.
    tcut [MeV] (static; default 1e9 = no cut, the original program): restricted Urban loss below it and the delta
    rays above it (eloss_jax.delta_sum, stream fold_in(slice key, DELTA_FOLD)), as transport.slab_loss.
    corr (default None: off): a mucorr_jax plan of the material, the G4MuBetheBlochModel corrections of the mean and
    of the delta spectrum (transport.slab_loss corrections=); charge (None, scalar or per lane, units of e) for the
    charge-odd terms. With corr the sampler is called with mean= (the corrected mean loss of the slice).
    rtab (default None, the original rule; the field transport passes it): charge_tables of the material, each slice's
    mean by Geant4's continuous-loss rule on the full mean (mean_loss_rule; transport.slab_loss range_mean=True): the deltas above the cut at the
    slice-start rate and the restricted Urban loss around the rest of that mean."""
    if not tcut > 0:
        raise ValueError("tcut must be positive [MeV]")
    cut = tcut < 1e9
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
        dd = ej.dedx_restricted(c, pg, 1e9, corrections=corr, charge=charge)
        fine = T.SLICE_FRAC * tk / jnp.maximum(dd, 1e-30)
        step = jnp.where(tk > 3. * dd * left, left / T.MAX_SLICES_PER_SLAB, fine)
        step = jnp.minimum(left, jnp.maximum(step, fine))
        step = jnp.where(left <= step * 1.0001, left, step)
        step = jnp.where(go, step, 0.)
        ki = _fold(key, i, p)
        dr = (ej.dedx_restricted(c, pg, tcut, corrections=corr, charge=charge) if cut else dd)
        mr = dr * step if rtab is None else mean_loss_rule(tk, step, dd, rtab, charge) - (dd - dr) * step
        if corr is None and rtab is None:
            dl = _per_lane(lambda k, pp, ss: sampler(k, c, pp, ss, tcut if cut else 1e9), ki, pg, step)
        else:
            dl = _per_lane(lambda k, pp, ss, mm: sampler(k, c, pp, ss, tcut if cut else 1e9, mean=mm), ki, pg, step,
                           mr)
        dl = jnp.where(dl >= tk, mr, dl)
        if cut:
            dl = dl + _per_lane(lambda k, pp, ss: ej.delta_sum(k, c, pp, ss, tcut, corrections=corr),
                                _fold(ki, DELTA_FOLD, p), pg, step)
        return i + 1, left - step, lost + jnp.where(go, dl, 0.)

    _, left, lost = lax.while_loop(cond, body, (0, length, jnp.zeros_like(p)))
    rest = (left > 0) & (tk0 - lost > T.TK_STOP)
    pg = jnp.sqrt(jnp.maximum((jnp.maximum(tk0 - lost, 0.) + eloss.MMU) ** 2 - eloss.MMU ** 2, 1e-6))
    lost += jnp.where(rest, ej.dedx_restricted(c, pg, 1e9, corrections=corr, charge=charge) * left, 0.)
    return jnp.where(tk0 - lost <= T.TK_STOP, tk0, jnp.minimum(lost, tk0))


def highland_var_increment(p, x_prev, x_new, mass=eloss.MMU):
    """transport.highland_var_increment on the device."""
    p = jnp.maximum(p, 1e-3)
    beta2 = p * p / (p * p + mass * mass)

    def g(x):
        x = jnp.maximum(x, 0.)
        return jnp.where(x > 0, x * (1 + 0.038 * jnp.log(jnp.maximum(x, 1e-30) / beta2)) ** 2, 0.)

    return (13.6 ** 2 / (beta2 * p * p)) * jnp.maximum(g(x_new) - g(x_prev), 0.)


def lynch_dahl_cumulants(ke, a, b, p, mass=eloss.MMU):
    """transport.lynch_dahl_cumulants on the device."""
    p = jnp.maximum(p, 1e-3)
    beta2 = p * p / (p * p + mass * mass)
    pb2 = (p * p) ** 2 / (p * p + mass * mass)
    ce = ke / pb2[:, None]
    lnchia2 = a[None, :] + jnp.log1p(b[None, :] / beta2[:, None]) - 2 * jnp.log(p)[:, None]
    return ce.sum(axis=1), (ce * lnchia2).sum(axis=1)


def lynch_dahl_theta0_sq(chic2, lsum, f=T.LD_F):
    """transport.lynch_dahl_theta0_sq on the device."""
    cs = jnp.where(chic2 > 0, chic2, 1.)
    lnv = jnp.log(cs) - lsum / cs + float(np.log(0.5 / (1 - f)))    # a Python float keeps the device float
    v = jnp.exp(jnp.minimum(lnv, 80.))
    big = lnv > -6.9
    vs = jnp.where(big, v, 1.)
    fv = jnp.where(big, (1 + 1 / vs) * jnp.log1p(vs) - 1, v / 2 - v * v / 6)
    return jnp.where(chic2 > 0, chic2 / (1 + f * f) * fv, 0.)


def wentzel_ln_chia2(z, lns, p, mass=eloss.MMU):
    """transport.wentzel_ln_chia2 on the device."""
    p = jnp.maximum(p, 1e-3)
    ib2 = 1 + mass * mass / (p * p)
    c = jnp.where(z[None, :] > 1, jnp.minimum(1.13 * z[None, :], 1.13 + 3.76 * (z[None, :] * eloss.ALPHA) ** 2
                                              * ib2[:, None]), 1.)
    return lns[None, :] + jnp.log(c) - 2 * jnp.log(p)[:, None]


def mixed_core_var(chin, chie, lnchia2, ffp2, n_tail=None):
    """transport.mixed_core_var on the device."""
    n_tail = T.MIXED_TAIL_N if n_tail is None else n_tail
    a = jnp.exp(lnchia2)
    s = (chin.sum(axis=1) / n_tail)[:, None]
    x = ffp2 * s / 2
    core_n = jnp.log1p(s / a) - s / (s + a) + (-jnp.log1p(x) + 1 / (1 + x) - 1)
    se = T.ME_OVER_MMU ** 2
    core_e = jnp.log1p(se / a) - se / (se + a)
    return 0.5 * (chin * core_n + chie * core_e).sum(axis=1), jnp.sqrt(s[:, 0])


def first_boundary(ln, m1, m2, cl, eps):
    """transport.first_boundary on the device; the contiguity test's rounding floor follows the device float."""
    has = ln > 0
    lns = jnp.where(has, ln, 1.)
    c = m1 / lns
    st, en = c - ln / 2, c + ln / 2
    var = m2 / lns - c * c
    fl = 4 * jnp.finfo(ln.dtype).eps * (cl[:, None] * cl[:, None] + 1) + 1e-12
    contig = jnp.abs(var - ln * ln / 12) <= 1e-3 * ln * ln + fl
    e, hi = eps[:, None], cl[:, None] - eps[:, None]
    cand = jnp.minimum(jnp.where(has & (st > e) & (st < hi), st, jnp.inf),
                       jnp.where(has & (en > e) & (en < hi), en, jnp.inf))
    return cand.min(axis=1), (~has | contig).all(axis=1)


def range_step_limit(r):
    """transport.range_step_limit on the device (RANGE_STEP read when the program is traced)."""
    if T.RANGE_STEP is None:
        return jnp.full_like(r, jnp.inf)
    al, f = T.RANGE_STEP
    return jnp.where(r > f, r * al + f * (1 - al) * (2 - f / jnp.maximum(r, f)), f)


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


def range_tables(mats, corrections=False):
    """Stacked (T [M, k], R [M, k]) CSDA tables (transport.range_table) of a list of materials (NumPy, float64)."""
    tabs = [T.range_table(m, corrections) for m in mats]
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


def log_mean(a, b):
    """transport._log_mean on the device: (a - b) / log1p((a - b) / b), a where a == b."""
    dd = a - b
    same = dd == 0
    return jnp.where(same, a, dd / jnp.where(same, 1., jnp.log1p(dd / b)))


def onto_exit_face(x_out, x, u, lo, hi):
    """transport._onto_exit_face on the device: (x slid along u onto the face x_out crossed, path added)."""
    viol = jnp.maximum(lo - x_out, x_out - hi)
    ax = jnp.argmax(viol, axis=1)[:, None]
    xo = jnp.take_along_axis(x_out, ax, 1)[:, 0]
    up = xo > jnp.take(hi, ax[:, 0])
    face = jnp.where(up, jnp.take(hi, ax[:, 0]), jnp.take(lo, ax[:, 0]))
    ua = jnp.take_along_axis(u, ax, 1)[:, 0]
    ok = jnp.where(up, ua > 0, ua < 0)
    t = jnp.where(ok, (face - jnp.take_along_axis(x, ax, 1)[:, 0]) / jnp.where(ok, ua, 1.), 0.)
    return x + u * t[:, None], t


class StepTransport:
    """transport.step_transport on the device for one world: pieces (a world.PieceSet, or None for no material) with
    materials {name: Material}, the transport box [lo, hi], the step [mm]. Prepare once, then run() any number of
    track sets; batches of batch_size lanes run as one compiled program each.

    field (default None: the straight-line transport, unchanged): a magnetic field, as transport.step_transport's
    (transport._step_transport_field on the device): a constant B vector [T], a NumPy field object with device()
    (field.FieldBank, field.ToroidalMap, field.UniformRegions; its device twin is passed to the compiled program as an
    argument, so its arrays follow the device float), a device field (field_jax.FieldBank, field_jax.UniformRegions) or
    a callable B(x) on device arrays (compiled in). substep [mm]: the helix arc of each iteration (at most step);
    ambient: the material of the path not in the world (default air, None = vacuum). delta_cut, tail, displacement and
    msc_width: as transport.step_transport's (default: transport.DELTA_CUT, the tail and the displacement on, the
    mixed scheme; on straight lines delta_cut alone applies, default no cut, as transport.step_transport's), with the same arc limit near the end of the range (transport.RANGE_STEP, from the range in the
    material where the arc starts: transport.start_range) and Geant4's mean rule for each slice of the loss
    (slab_loss rtab, transport.slab_loss range_mean). run() then needs the charge of every track. One segment
    per arc (its chord's direction, its path length); arcs end on material boundaries (transport.BOUNDARY_ARCS), with
    at most two cut passes per arc (NumPy: transport.BOUNDARY_ITER; a material in three or more stretches on one chord
    can be cut differently), and a cut or range-shortened chord that holds one material takes its column from its
    length instead of a new query (NumPy queries it, so the sliver a curved arc's end carries past a face is charged
    to the next material there and to the previous one here). seg_cap defaults from the box diagonal over the
    substep plus transport.range_step_arcs and three per piece (the boundary cuts; with a navigator the pieces are not
    known: pass seg_cap), capped at max_iter x ceil(step / substep) + 1.
    The buffers are batch_size x seg_cap per column: a +-5 m box at the 10 mm substep gives ~2300 segments, ~1.4 GB of
    float64 buffers at batch_size 8192, so a large box takes a smaller batch_size or an explicit seg_cap.

    seg_cap: polyline segments kept per track (each step closes at most one; default from the box diagonal, capped at
    max_iter + 1 so a large box with a short step cannot size the buffers past what a track can fill); a track
    that would need more raises, as does a track still inside the box after max_iter steps (as step_transport).
    sampler: per-slice Urban sampler for slab_loss (default eloss_jax.sample_loss); with corrections it is called with
    mean= (the corrected mean loss of the slice).
    corrections (None = transport.CORRECTIONS, on): as transport.step_transport's (both paths; a plan per material,
    mucorr_jax.plan; in a field with each track's charge).
    range_mean (None = on in a field, off on straight lines): as transport.step_transport's; on straight lines True
    gives each slice of slab_loss Geant4's mean rule on the charge-even CSDA tables the transport already carries
    (slab_loss rtab), and the default keeps the straight transport's draws and output unchanged. On straight lines the
    rule is not validated (validation/g4straightslab).
    grid: the steps' column through an x-z grid of pieces (world_jax.column_grid, cost follows the pieces near each
    step) instead of every piece (world_jax.column); None: the grid above GRID_MIN pieces. The straight-line
    line_material always uses every piece.
    navigator: in place of pieces (give pieces=None), a device navigator with ``names`` (its material keys) and
    ``column_moments(o, d, length)`` -> (length, int s ds, int s^2 ds) [n, len(names)], e.g. csg_jax.
    DeviceNestedNavigator for exact nested GDML volumes; the steps' and line_material's columns come from it."""

    GRID_MIN = 64

    def __init__(self, pieces, mats, lo, hi, step=500.0, batch_size=8192, seg_cap=None, max_iter=400,
                 radiative=True, sampler=None, grid=None, navigator=None, field=None, substep=T.SUBSTEP,
                 ambient=materials.AIR, delta_cut=None, tail=None, displacement=None, corrections=None,
                 msc_width=None, range_mean=None):
        if batch_size < 1 or step <= 0:
            raise ValueError("batch_size and step must be positive")
        if field is None and (substep != T.SUBSTEP or ambient is not materials.AIR
                              or tail is not None or displacement is not None or msc_width is not None):
            raise ValueError("step transport: substep, ambient, tail, displacement and msc_width apply only with a "
                             "field")
        if field is not None and range_mean is not None and not range_mean:
            raise ValueError("step transport: the field transport always takes each slice's mean by Geant4's rule "
                             "(range_mean)")
        self.range_mean = True if field is not None else bool(range_mean)
        if field is not None and not (np.isfinite(substep) and substep > 0):
            raise ValueError("substep must be finite and positive [mm]")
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
        self.field = field
        if field is None:
            self.seg_cap = (int(seg_cap) if seg_cap is not None
                            else min(int(np.ceil(1.5 * diag / self.step)) + 8, self.max_iter + 1))
            cuts = None if delta_cut is None else T.delta_cuts(delta_cut, self.names)
            self.cuts = [1e9 if cuts is None else cuts[m] for m in self.names]
        else:
            self.h_sub = min(float(substep), self.step)
            self.ambient = ambient
            cuts = T.delta_cuts(delta_cut, self.names)
            self.cuts = [cuts[m] for m in self.names]
            self.tail = True if tail is None else bool(tail)
            self.displacement = True if displacement is None else bool(displacement)
            self.tail_c = [T.tail_constants(m) for m in self.mats]
            self.msc_width = T._msc_width(msc_width)
            _, ldk, lda, ldb = T.lynch_dahl_elements(dict(zip(self.names, self.mats)))
            self.ld = (np.array([ldk[m] for m in self.names]).reshape(len(self.names), len(lda)), lda, ldb)
            wv = T.wentzel_elements(dict(zip(self.names, self.mats)))
            ne = len(wv["z"])
            self.wv = (np.array([wv["kn"][m] for m in self.names]).reshape(len(self.names), ne),
                       np.array([wv["ke"][m] for m in self.names]).reshape(len(self.names), ne),
                       wv["z"], wv["lns"], wv["ff"], wv["mass"])
            self.arc_cap = self.max_iter * int(np.ceil(self.step / self.h_sub))
            # boundary-aligned arcs: a track enters and leaves a convex piece at most once, each a cut (x 1.5 margin)
            nb = 3 * len(pieces) if T.BOUNDARY_ARCS and navigator is None and pieces is not None else 0
            self.seg_cap = (int(seg_cap) if seg_cap is not None
                            else min(int(np.ceil(1.5 * diag / self.h_sub)) + 8 + T.range_step_arcs(self.h_sub) + nb,
                                     self.arc_cap + 1))
            const = isinstance(field, (np.ndarray, jax.Array, list, tuple))
            if not const and callable(getattr(field, "device", None)):
                field = field.device()                      # NumPy field object -> its device twin
            if not const and hasattr(field, "evaluate"):
                self.field_arg, self.field_static, self.field_varying = field, None, True
            elif not const and callable(field):
                self.field_arg, self.field_static, self.field_varying = None, field, True
            else:
                b = np.asarray(field, float)
                if b.shape != (3,) or not np.all(np.isfinite(b)):
                    raise ValueError("a constant field must be a finite 3-vector [T]")
                self.field_arg, self.field_static, self.field_varying = b, None, False
        self.radiative, self.sampler = bool(radiative), sampler
        self.corrections = T.CORRECTIONS if corrections is None else bool(corrections)
        self.plans = [MC.plan(m) if self.corrections else None for m in self.mats]
        self.consts = [ej.consts(m) for m in self.mats]
        self.rtabs = [charge_tables(m, self.corrections) for m in self.mats] if field is not None else None
        self.x0 = [float(eloss.radiation_length_mm(m)) for m in self.mats]
        self.tables = (range_tables(self.mats, self.corrections) if self.mats
                       else (np.zeros((0, 2)), np.zeros((0, 2))))
        n_pieces = 0 if self.world is None else len(self.world[1])
        self.use_grid = bool(n_pieces) and (n_pieces > self.GRID_MIN if grid is None else bool(grid))
        self.cell = self.step * 1.01 + 1.0      # a step spans at most 2 x 2 cells, with room for rounding
        self.grid = (WJ.pack_grid(self.world[2], self.world[3], self.lo, self.hi, self.cell) if self.use_grid
                     else ())
        self.kernel = dprec.jit(self._batch if field is None else self._batch_field)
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
        dedx_air = ej.dedx_restricted(materials.AIR, jnp.maximum(p, 1.), 1e9, corrections=self.corrections)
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
                    loss = slab_loss(_fold(kj, 0, p), self.consts[j], pc, li, self.sampler, self.cuts[j],
                                     corr=self.plans[j], rtab=(tg[j], rg[j]) if self.range_mean else None)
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

    def _batch_field(self, key, o, d, p, q, valid, world, tg, rg, lo, hi, field):
        """transport._step_transport_field on the device: one helix arc per iteration for every lane (finished lanes
        masked), the same arc, loss, range-out, scattering and exit rules; streams fold_in(key, arc) per arc, then per
        material as _batch, MSC_FOLD for the scattering, DELTA_FOLD for the single delta rays and TAIL_FOLD for the
        single-scattering tail."""
        n, S, M = o.shape[0], self.seg_cap, len(self.names)
        rows = jnp.arange(n)
        rads = [RJ.table(m) for m in self.mats] if self.radiative else []
        fld = self.field_static if field is None else field
        zero = jnp.zeros_like(p)
        h_sub = self.h_sub

        def append(bufs, nseg, overflow, flag, vals):
            idx = jnp.minimum(nseg, S - 1)
            out = []
            for b, v in zip(bufs, vals):
                f = flag[:, None] if b.ndim == 3 else flag
                out.append(b.at[rows, idx].set(jnp.where(f, v, b[rows, idx])))
            return tuple(out), nseg + flag.astype(nseg.dtype), overflow | jnp.any(flag & (nseg >= S))

        def outside(x):
            return jnp.any((x < lo) | (x > hi), axis=1)

        def exit_path(x, u, pp, B, h):
            def bis(_, c):
                a, b = c
                m = 0.5 * (a + b)
                gone = outside(EJ.helix(x, u, pp, q, B, m)[0])
                return jnp.where(gone, a, m), jnp.where(gone, m, b)
            return lax.fori_loop(0, T.EXIT_BISECTIONS, bis, (jnp.zeros_like(h), h))[1]

        def unit(v, fallback):
            ln = jnp.linalg.norm(v, axis=1)
            return jnp.where(ln[:, None] > 0, v / jnp.where(ln > 0, ln, 1.)[:, None], fallback), ln

        def arc_body(st):
            (i, pos, dirn, pc, dist, xcum, stopped, active, bufs, nseg, over, vcum, ccum, lcum, lsum) = st
            k = jax.random.fold_in(key, i)
            act = active
            pin = jnp.where(act, pc, 1.)
            h = jnp.where(act, h_sub, 0.)
            B, _ = EJ.evaluate(fld, pos)
            if self.field_varying:
                B, _ = EJ.evaluate(fld, EJ.helix(pos, dirn, pin, q, B, 0.5 * h)[0])
            out = act & outside(EJ.helix(pos, dirn, pin, q, B, h)[0])
            h = lax.cond(jnp.any(out), lambda: jnp.where(out, exit_path(pos, dirn, pin, B, h), h), lambda: h)
            cd, cl = unit(EJ.helix(pos, dirn, pin, q, B, h)[0] - pos, dirn)
            L = jnp.where(act, cl, 0.)
            m0, m1, m2 = self._column(world, pos, cd, L)
            if M and T.BOUNDARY_ARCS:                       # end the arc on the first material boundary
                beps = T.BOUNDARY_EPS + 8 * jnp.finfo(pos.dtype).eps * jnp.abs(pos).max(axis=1)

                def recut(args, b, cut):
                    h, out, cd, L = args
                    hn = jnp.where(cut, h * jnp.where(cut, b, 0.) / jnp.where(L > 0, L, 1.), h)
                    xe = EJ.helix(pos, dirn, pin, q, B, hn)[0]
                    cdn, cln = unit(xe - pos, dirn)
                    return (hn, jnp.where(cut, outside(xe), out), jnp.where(cut[:, None], cdn, cd),
                            jnp.where(cut, jnp.where(act, cln, 0.), L))

                b, exact = first_boundary(m0, m1, m2, L, beps)
                cut = act & jnp.isfinite(b) & (b < L)
                # the cut chord ends on the first boundary, so it holds the one material that covers [0, b] (none: the
                # ambient): its column follows from the new length without another column query (the query is most
                # of an arc's cost in a many-layer world). A chord whose materials are not single stretches (exact
                # False) places b early; its column is queried again, and cut once more
                has = m0 > 0
                c = m1 / jnp.where(has, m0, 1.)
                e2 = beps[:, None]
                cover = has & (c - m0 / 2 <= e2) & (c + m0 / 2 >= b[:, None] - e2)
                f = (cover / jnp.maximum(cover.sum(axis=1, keepdims=True), 1)).astype(m0.dtype)
                h, out, cd, L = recut((h, out, cd, L), b, cut)
                c2 = cut[:, None]
                m0, m1, m2 = (jnp.where(c2, f * (L ** k / k)[:, None], m) for k, m in ((1, m0), (2, m1), (3, m2)))
                redo = cut & ~exact

                def again(args):
                    h, out, cd, L, m0, m1, m2 = args
                    n0, n1, n2 = self._column(world, pos, cd, L)
                    r2 = redo[:, None]
                    m0, m1, m2 = jnp.where(r2, n0, m0), jnp.where(r2, n1, m1), jnp.where(r2, n2, m2)
                    b2, _ = first_boundary(m0, m1, m2, L, beps)
                    cut2 = redo & jnp.isfinite(b2) & (b2 < L)
                    h, out, cd, L = recut((h, out, cd, L), b2, cut2)
                    n0, n1, n2 = self._column(world, pos, cd, L)
                    r2 = cut2[:, None]
                    return h, out, cd, L, jnp.where(r2, n0, m0), jnp.where(r2, n1, m1), jnp.where(r2, n2, m2)

                h, out, cd, L, m0, m1, m2 = lax.cond(jnp.any(redo), again, lambda a: a, (h, out, cd, L, m0, m1, m2))
            if M:                                           # short arcs near the end of the range (RANGE_STEP), from
                rj = jnp.stack([csda_range(tg[j], rg[j], pin) for j in range(M)], axis=1)   # the start material's range
                eps0 = T.BOUNDARY_EPS + 8 * jnp.finfo(pos.dtype).eps * jnp.abs(pos).max(axis=1)
                r0, start = T.start_range(m0, m1, rj, eps0, first_boundary(m0, m1, m2, L, eps0)[1], jnp)
                lim = range_step_limit(r0)
                sh = act & (lim < h)

                def shorten(args):
                    # the shorter arc is the start of the chord: one that holds only its start material (slivers of at
                    # most eps aside) keeps it, its column follows from the new length; any other chord is queried again
                    h, out, cd, L, m0, m1, m2 = args
                    h = jnp.where(sh, lim, h)
                    xe = EJ.helix(pos, dirn, pin, q, B, h)[0]
                    cdn, cln = unit(xe - pos, dirn)
                    out = jnp.where(sh, outside(xe), out)
                    cd = jnp.where(sh[:, None], cdn, cd)
                    L = jnp.where(sh, jnp.where(act, cln, 0.), L)
                    one = start.any(axis=1) & ((m0 > eps0[:, None]).sum(axis=1) == 1)
                    oh = start.astype(m0.dtype)
                    d2 = (sh & one)[:, None]
                    m0, m1, m2 = (jnp.where(d2, oh * (L ** k / k)[:, None], m) for k, m in ((1, m0), (2, m1), (3, m2)))
                    multi = sh & ~one

                    def query(ms):
                        n0, n1, n2 = self._column(world, pos, cd, L)
                        r2 = multi[:, None]
                        return tuple(jnp.where(r2, nv, mv) for nv, mv in zip((n0, n1, n2), ms))
                    m0, m1, m2 = lax.cond(jnp.any(multi), query, lambda ms: ms, (m0, m1, m2))
                    return h, out, cd, L, m0, m1, m2

                h, out, cd, L, m0, m1, m2 = lax.cond(jnp.any(sh), shorten, lambda a: a, (h, out, cd, L, m0, m1, m2))
            live, stop_at = act, jnp.full_like(p, jnp.inf)
            xs, s1, s2, solid, kz, kc = zero, zero, zero, zero, zero, zero
            for j in range(M):
                ln, a1, a2 = m0[:, j], m1[:, j], m2[:, j]
                hit = (ln > 0) & live
                kj = jax.random.fold_in(k, j)

                def mat_step(args, j=j, ln=ln, a1=a1, hit=hit, kj=kj):
                    pc, live, stop_at = args
                    lh = jnp.where(hit, ln, 0.)
                    tk0 = jnp.sqrt(pc * pc + eloss.MMU ** 2) - eloss.MMU
                    rl = range_loss(tg[j], rg[j], pc, lh)
                    near = hit & (rl > T.RANGE_NEAR * tk0)
                    li = jnp.where(near, 0., lh)
                    loss = slab_loss(jax.random.fold_in(kj, 0), self.consts[j], pc, li, self.sampler, self.cuts[j],
                                     corr=self.plans[j], charge=q, rtab=self.rtabs[j])
                    if self.radiative:
                        loss = RJ.after_ionisation(jax.random.fold_in(kj, RAD_FOLD), rads[j], pc, li, loss)
                    g = jnp.where(near, jax.random.normal(jax.random.fold_in(kj, 2), pc.shape), 0.)
                    loss = jnp.where(near, range_loss(tg[j], rg[j], pc, lh, g), loss)
                    gone = hit & (loss >= tk0)
                    r = csda_range(tg[j], rg[j], pc) * jnp.maximum(1 + T.RANGE_STRAGGLE * g, 0.)
                    entry = jnp.maximum(a1 / jnp.where(ln > 0, ln, 1.) - ln / 2, 0.)
                    stop_at = jnp.where(gone, jnp.minimum(stop_at, entry + jnp.clip(r, 0., ln)), stop_at)
                    pc = jnp.where(hit, jnp.where(gone, 0., p_after(pc, loss)), pc)
                    return pc, live & ~gone, stop_at

                pc, live, stop_at = lax.cond(jnp.any(hit), mat_step, lambda a: a, (pc, live, stop_at))
                xs += ln / self.x0[j]
                s1 += a1 / self.x0[j]
                s2 += a2 / self.x0[j]
                solid += ln
                kz += self.tail_c[j][0] * ln
                kc += self.tail_c[j][0] * self.tail_c[j][1] * ln
            if self.ambient is not None:
                rest = jnp.maximum(L - solid, 0.)
                pc = jnp.where(live, p_after(pc, ej.dedx_restricted(self.ambient, jnp.maximum(pc, 1.), 1e9,
                                                                    corrections=self.corrections, charge=q) * rest), pc)
            dead = act & ~live
            pout = pc
            peff = jnp.where(dead, log_mean(pin, T.STOP_P_FRACTION * pin), log_mean(pin, jnp.maximum(pout, 1e-3)))
            peff = jnp.where(act, peff, 1.)
            s_end = jnp.where(dead, jnp.minimum(stop_at, h), h)
            leave = out & live
            s_end = lax.cond(jnp.any(leave), lambda: jnp.where(leave, exit_path(pos, dirn, peff, B, h), s_end),
                             lambda: s_end)
            xn, un = EJ.helix(pos, dirn, peff, q, B, s_end)
            left = leave & outside(xn)
            cdf, _ = unit(xn - pos, dirn)
            x_out = xn
            # scattering of the arc's material at its end: the angle and the displacement of a scatter at the x/X0
            # centroid (lever to the end, spread about it)
            sc = live & (xs > 0)
            xsafe = jnp.where(xs > 0, xs, 1.)
            c1, c2 = s1 / xsafe, s2 / xsafe
            psc = jnp.sqrt(pin * jnp.maximum(pout, 1.))
            if self.msc_width == "mixed":
                wkn, wke, wz, wlns, wff, wmass = (jnp.asarray(v, dtype=pc.dtype) for v in self.wv)
                pb2 = ((psc * psc / jnp.sqrt(psc * psc + eloss.MMU ** 2)) ** 2)[:, None]
                chin = jnp.where(sc[:, None], (m0 @ wkn) / pb2, 0.)
                ffp2 = wff[None, :] * (psc * psc)[:, None]
                var, thc = mixed_core_var(chin, jnp.where(sc[:, None], (m0 @ wke) / pb2, 0.),
                                          wentzel_ln_chia2(wz, wlns, psc), ffp2)
                var = jnp.where(sc, var, 0.)
            elif self.msc_width == "lynch_dahl":
                ldk, lda, ldb = (jnp.asarray(v, dtype=pc.dtype) for v in self.ld)
                dc, dl = lynch_dahl_cumulants(m0 @ ldk, lda, ldb, psc)
                var = jnp.where(sc, jnp.maximum(lynch_dahl_theta0_sq(lcum + dc, lsum + dl)
                                                - lynch_dahl_theta0_sq(lcum, lsum), 0.), 0.)
                lcum = jnp.where(sc, lcum + dc, lcum)
                lsum = jnp.where(sc, lsum + dl, lsum)
            else:
                var = highland_var_increment(psc, xcum, xcum + xs)
            e1 = jnp.maximum(L - c1, 0.)
            dth, dy = msc_sample(jax.random.fold_in(k, MSC_FOLD), var, e1, e1 * e1 + jnp.maximum(c2 - c1 * c1, 0.))
            xcum = jnp.where(sc, xcum + xs, xcum)
            vcum = jnp.where(sc, vcum + var, vcum)
            if self.tail and self.msc_width == "mixed":
                tt = MJ.wentzel_tail(jax.random.split(jax.random.fold_in(k, TAIL_FOLD), n), chin, thc, wz, ffp2, psc,
                                     wmass)
                dth = dth + tt
                dy = dy + tt * e1[:, None]
            elif self.tail:
                pb2 = (psc * psc / jnp.sqrt(psc * psc + eloss.MMU ** 2)) ** 2
                chi = jnp.where(sc, kz / pb2, 0.)
                ccum = ccum + chi
                thn = kc / jnp.where(kz > 0, kz, 1.) / psc
                thmin = MJ.tail_threshold(ccum, jnp.sqrt(vcum))
                tt = MJ.nuclear_tail(jax.random.split(jax.random.fold_in(k, TAIL_FOLD), n), chi, thmin,
                                     jnp.where(kz > 0, thn, 1.))
                dth = dth + tt
                dy = dy + tt * e1[:, None]
            if not self.displacement:
                dy = jnp.zeros_like(dy)
            xk, uk = kick(xn, un, dth, dy)
            xn = jnp.where(sc[:, None], xk, xn)
            un = jnp.where(sc[:, None], uk, un)
            back = left & sc
            xb, tb = onto_exit_face(x_out, xn, un, lo, hi)
            xn = jnp.where(back[:, None], xb, xn)
            seglen = s_end + jnp.where(back, tb, 0.)
            pushed = live & ~left & outside(xn)             # a displacement kick at an arc end on the box face
            xn = jnp.where(pushed[:, None], jnp.clip(xn, lo, hi), xn)    # carried the track out: it leaves there
            left = left | pushed
            bufs, nseg, over = append(bufs, nseg, over, act, (pos, cdf, seglen, pin, dist))
            dist = jnp.where(act, dist + seglen, dist)
            pos = jnp.where(act[:, None], xn, pos)
            dirn = jnp.where(act[:, None], un, dirn)
            spent = live & ~left & (pc <= 1.)
            pc = jnp.where(spent, 0., pc)
            return (i + 1, pos, dirn, pc, dist, xcum, stopped | dead | spent, live & ~left & (pc > 1.), bufs, nseg,
                    over, vcum, ccum, lcum, lsum)

        def cond(st):
            return (st[0] < self.arc_cap) & jnp.any(st[7])

        bufs = (jnp.zeros((n, S, 3)), jnp.zeros((n, S, 3)), jnp.zeros((n, S)), jnp.zeros((n, S)), jnp.zeros((n, S)))
        st = (0, o, d, p, zero, zero, jnp.zeros(n, bool), valid & (p > 1.), bufs, jnp.zeros(n, jnp.int32),
              jnp.array(False), zero, zero, zero, zero)
        st = lax.while_loop(cond, arc_body, st)
        (_, pos, dirn, pc, dist, _, stopped, active, bufs, nseg, over, _, _, _, _) = st
        return bufs, nseg, dist, pc, stopped, over, jnp.any(active & valid), pos, dirn

    # -- host drivers ----------------------------------------------------------------------------------------------

    def _world_args(self, tables=None):
        tg, rg = self.tables if tables is None else tables
        return (tuple(self.world) + tuple(self.grid) if self.world is not None else ()), tg, rg

    def line_material(self, o, d, p, t):
        """transport.line_material on the device (this world): (range fraction, Highland angle, displacement [mm]);
        the range fraction from the tables without the dE/dx corrections, as transport.line_material."""
        o, d, p, t = (np.asarray(a, np.float64) for a in (o, d, p, t))
        if self.corrections and not hasattr(self, "line_tables"):
            self.line_tables = range_tables(self.mats, False) if self.mats else self.tables
        world, tg, rg = self._world_args(getattr(self, "line_tables", None) if self.corrections else None)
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

    def run(self, o, d, p, seed, first_batch=0, ids=None, charge=None, return_end=False):
        """step_transport's (segments, path length, |p| at the end, stopped) for tracks o + s d with |p| p; seed: an
        integer (batch i draws from fold_in(key(seed), first_batch + i), so results depend on batch_size; a caller
        that splits a sample into blocks passes the batches already used as first_batch).
        ids: one integer in [0, 2**32) per track, unique over everything drawn with this seed (a caller that splits a
        sample into blocks passes the sample-wide ids; first_batch must stay 0). Track t then draws only from its own
        stream (fold_in(fold_in(key(seed), TRACK_FOLD), ids[t])): the same random numbers whatever the batch size,
        its batch's other tracks or the order of the tracks, so its result agrees to rounding (column sums and
        matmuls may round differently at another batch shape). Tracks with equal ids draw equal numbers.
        charge (scalar or (N,), units of e): required with a field, not accepted without; ids are not yet supported
        with a field. return_end=True: also the end position and unit direction of each track
        (transport.step_transport's)."""
        if self.field is not None:
            if ids is not None:
                raise ValueError("step transport: ids are not yet supported with a field")
            return self._run_field(o, d, p, seed, first_batch, charge, return_end)
        if charge is not None:
            raise ValueError("step transport: charge applies only with a field")
        out = self._run(o, d, p, seed, first_batch, ids)
        return out + T._segment_ends(out[0], len(out[1]), o, d) if return_end else out

    def _run_field(self, o, d, p, seed, first_batch, charge, return_end):
        o, d, p = (np.asarray(a, np.float64) for a in (o, d, p))
        n = len(p)
        if n and (not np.isfinite(o).all() or not np.isfinite(d).all() or not np.isfinite(p).all()):
            raise ValueError("step transport needs finite tracks")
        q = T._charges(charge, n)
        key = jax.random.key(int(seed) & 0xffffffff)
        world, tg, rg = self._world_args()
        fld = self.field_arg
        b = self.batch_size
        dist, pend, stopped = np.zeros(n), np.zeros(n), np.zeros(n, bool)
        end, dend = np.array(o, float), np.array(d, float)
        parts = []
        for i, start in enumerate(range(0, n, b)):
            m = min(b, n - start)
            ob = np.tile(self.lo - 1.0, (b, 1)); ob[:m] = o[start:start + m]
            db = np.tile([0., -1., 0.], (b, 1)); db[:m] = d[start:start + m]
            pb = np.zeros(b); pb[:m] = p[start:start + m]
            qb = np.zeros(b); qb[:m] = q[start:start + m]
            res = self.kernel(jax.random.fold_in(key, first_batch + i), *dprec.dev((ob, db, pb, qb)),
                              jnp.arange(b) < m, *dprec.dev((world, tg, rg, self.lo, self.hi, fld)))
            bufs, nseg, dd, pc, st, over, still, pe, de = dprec.host(jax.device_get(res))
            if bool(over):
                raise RuntimeError(f"step transport: a track needs more than seg_cap={self.seg_cap} segments")
            if bool(still):
                raise RuntimeError(f"step transport: tracks still inside the box after {self.max_iter} steps")
            nseg = np.asarray(nseg[:m], np.int64)
            keep = np.arange(self.seg_cap)[None] < nseg[:, None]
            parts.append((np.repeat(np.arange(start, start + m), nseg),) + tuple(a[:m][keep] for a in bufs))
            dist[start:start + m], pend[start:start + m], stopped[start:start + m] = dd[:m], pc[:m], st[:m]
            end[start:start + m], dend[start:start + m] = pe[:m], de[:m]
        if parts:
            seg = tuple(np.concatenate([q_[j] for q_ in parts]) for j in range(6))
        else:
            seg = (np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0), np.zeros(0))
        out = (seg, dist, pend, stopped)
        return out + (end, dend) if return_end else out

    def _run(self, o, d, p, seed, first_batch=0, ids=None):
        """run() without a field."""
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
