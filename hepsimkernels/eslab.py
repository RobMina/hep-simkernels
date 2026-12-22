"""e-/e+ crossing of a uniform slab with Geant4 EM option 4 physics, optionally in a magnetic field.

The slab is 0 <= z <= length, unbounded in x and y; tracks start at the origin with directions d (d_z > 0), or at a
depth z0 inside the slab in any direction. Each step is the shortest of the free path to the next discrete interaction
(Seltzer-Berger photon above kcut or Moller / Bhabha delta above tcut, from the cross sections at the pre-step energy;
for e+ also annihilation in flight; above 100 MeV with msc also a single Coulomb scattering; each process keeps its
number of interaction lengths left from step to step, as Geant4 does), the step limit of
option 4's e+- step function (mean continuous loss at most STEP_FRACTION of the kinetic energy, not below
FINAL_RANGE), with msc the msc model's own limit, and the distance to the slab face. The fluctuated continuous loss
(eioni.continuous_loss) is taken over every step. At a brem/delta point the interaction happens with probability
sigma(post) / sigma(pre) (G4VEnergyLossProcess integral approach); annihilation and single Coulomb scattering are
sampled against a majorant and thinned. Photons and deltas are returned, not transported; the parent's direction
changes by their recoil. With msc=True the step follows Geant4's msc model of the pre-step energy: up to
emsc.MSC_ENERGY_LIMIT the Goudsmit-Saunderson step of option 4 (emsc_gs: single scattering near a face, msc steps
inside the safety with the angle and lateral displacement sampled at the step limit; a track whose range cannot reach
a face gets no msc step limit and no displacement, only the angle after the step; on a face the true length follows
ComputeTrueStepLength and there is no scattering, nor on the last step), above it WentzelVI (emsc_vi). A positron
that annihilates in flight or stops gives two photons (eannihil). Energies in MeV, lengths in mm.
"""
from typing import NamedTuple

import numpy as np

from . import eannihil, ebrem, ehelix, eioni, eloss, emsc, emsc_gs, emsc_vi
from .eloss import ME as _ME

STEP_FRACTION = 0.2      # G4EmStandardPhysics_option4 SetStepFunction(0.2, 10 um) for e+-
FINAL_RANGE = 0.01       # mm
T_STOP = 1e-3            # MeV: below this the electron deposits what it has left
FACE_TOL = 1e-12         # mm: an msc step ending this close to a face, pointing out, leaves (ehelix.to_plane starts
                         # its search at s = 1e-12 and cannot see a face nearer than that)
MSC_SLAB_STEPS = 10      # default max_step = length / MSC_SLAB_STEPS (accepted for callers; the GS step has no cap)
HARD_PER_STEP = 2        # default hard_per_step (accepted for callers; not used by the GS step)
MAX_STEPS = 100_000
SIGMA_MAX_FRACTION = 0.5  # annihilation and hard elastic: majorant cross section at this fraction of the energy


class Secondaries(NamedTuple):
    track: np.ndarray     # index of the parent
    s: np.ndarray         # path length of the parent from the slab entry [mm]
    energy: np.ndarray    # kinetic energy [MeV]
    direction: np.ndarray
    position: np.ndarray  # (n, 3) emission point [mm]


class SlabResult(NamedTuple):
    T: np.ndarray           # kinetic energy where the track leaves the slab (0 if stopped or annihilated)
    direction: np.ndarray   # direction there
    continuous: np.ndarray  # continuous loss deposited along the path [MeV]
    stopped: np.ndarray     # stopped inside (ranged out or annihilated)
    photons: Secondaries
    deltas: Secondaries
    position: np.ndarray    # (n, 3) exit or stopping point
    path: np.ndarray        # path length in the slab [mm]
    reflected: np.ndarray   # left through the entry face (z = 0)
    annihilated: np.ndarray  # e+ annihilated in flight
    annihilation: Secondaries  # annihilation photons (in flight and at rest), two rows per positron
    paused: np.ndarray = None  # max_path: still inside, moving, after the path budget (None without max_path)


def _empty():
    e = np.empty(0)
    return Secondaries(e.astype(int), e, e, np.empty((0, 3)), np.empty((0, 3)))


def _cat(parts):
    if not parts:
        return _empty()
    return Secondaries(*(np.concatenate(c) for c in zip(*parts)))


def _sigmas(mat, T, tcut, kcut, positron):
    sb = np.where(T > kcut, ebrem.xsec_per_mm(mat, T, kcut, positron), 0.0)
    sd = np.where(eioni.max_secondary(T, positron) > tcut, eioni.xsec_per_mm(mat, T, tcut, positron), 0.0)
    return sb, sd


def _free_left(nl, sig):
    """Free paths of nl interaction lengths left at macroscopic cross sections sig (infinite where sig = 0)."""
    return np.where(sig > 0, nl / np.where(sig > 0, sig, 1.0), np.inf)


def _to_face(z, dz, length):
    """Distance along the direction to the face the track is heading to."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(dz > 0, (length - z) / dz, np.where(dz < 0, -z / dz, np.inf))


_RANGE = {}


def _range_table(mat, tcut, kcut, positron):
    """(ln T grid, restricted CSDA range [mm]) from T_STOP to 1 GeV, cached by material name and cuts."""
    key = (mat.name, tcut, kcut, positron)
    if key not in _RANGE:
        _RANGE[key] = _build_range(mat, tcut, kcut, positron)
    return _RANGE[key]


def _build_range(mat, tcut, kcut, positron):
    T = np.geomspace(T_STOP, ebrem.T_MAX, 400)
    dedx = eioni.dedx_restricted(mat, T, tcut, positron) + ebrem.dedx_restricted(mat, T, kcut, positron)
    f = T / dedx
    lt = np.log(T)
    rng = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(lt))])
    return lt, rng


def csda_range(mat, T, tcut, kcut, positron=False):
    """Restricted CSDA range [mm] above T_STOP (continuous loss only: an upper bound on the path length)."""
    lt, r = _range_table(mat, float(tcut), float(kcut), bool(positron))
    return np.interp(np.log(np.maximum(np.asarray(T, float), T_STOP)), lt, r)


def csda_energy(mat, R, tcut, kcut, positron=False):
    """Kinetic energy [MeV] whose restricted CSDA range is R [mm] (the inverse of csda_range)."""
    lt, r = _range_table(mat, float(tcut), float(kcut), bool(positron))
    return np.exp(np.interp(np.asarray(R, float), r, lt))


def electron_slab(rng, mat, T, d, length, tcut, kcut, positron=False, msc=False, annihilation=True, max_step=None,
                  hard_per_step=HARD_PER_STEP, field=None, z0=None, pcut=None, max_path=None, side_planes=None):
    """Cross a slab of thickness `length` [mm] of `mat` from z = 0 along directions d (n, 3) from kinetic energies
    T [MeV]; msc=True adds multiple scattering, annihilation=False switches off e+ annihilation; max_step and
    hard_per_step are accepted for callers and not used (option 4's msc models set their own steps); field (a
    3-vector [T], an (n, 3)
    array of per-track constant fields, or a callable B(x)) bends every step on the helix of the field at its start
    (ehelix), the faces found along the helix; z0 [mm] (scalar or per track, 0 <= z0 <= length) starts the tracks
    inside the slab at that depth, in any direction (e.g. an electron born in a foil), default the entry face.
    A track starting on a face and pointing out of the slab exits without transport. `length` may be per track
    (array [n], e.g. one step of a stepper through a world, estep): every use of the thickness is then per track
    (faces, the GS and WentzelVI safety); a scalar gives the same numbers and draws as before.
    pcut [MeV]: the e+ production threshold, which sets the GS scattering-power correction of positrons (default
    tcut). max_path [mm] (scalar or per track): a path budget; a track that has gone
    that far without leaving or stopping ends its transport there, still moving (`paused` in the result, its pending
    continuous loss applied), so a caller can restart it from that point (estep: the side faces of a piece).
    side_planes [n, K, 4] (slab coordinates, m . x <= c inside; padding rows m = 0, c = 1e30): faces of the volume
    other than the slab's two, which the slab does not stop at but which bound the msc safety (the GS and WentzelVI
    step limits and the displacement cap take the distance to the nearest of them and the two slab faces, as
    Geant4's safety would); None (default) gives the same numbers and draws as before.

    msc follows option 4's two models of the pre-step energy, each step the shortest of the discrete free paths, the
    step function, the msc limit and the face: up to emsc.MSC_ENERGY_LIMIT Geant4's GS step (emsc_gs: fUseSafetyPlus
    with skin 3 and range factor 0.08, the accurate SampleMSC), above it Geant4's WentzelVI step (emsc_vi, with single
    Coulomb scattering above theta_max). The angle and the lateral displacement come at the step end in the frame of
    the post-step direction, the displacement capped at 0.99 of the safety there (none on a face)."""
    T = np.array(np.atleast_1d(T), float)
    n = T.size
    d = np.array(d, float).reshape(n, 3)
    L = np.array(np.broadcast_to(np.asarray(length, float), (n,)))
    if (L < 0).any():
        raise ValueError("electron_slab: length must not be negative")
    pos = np.zeros((n, 3))
    if z0 is not None:
        pos[:, 2] = np.broadcast_to(np.asarray(z0, float), (n,))
        if ((pos[:, 2] < 0) | (pos[:, 2] > L)).any():
            raise ValueError("electron_slab: z0 outside [0, length]")
    path = np.zeros(n)
    pend = np.zeros(n)       # path since the last continuous-loss point
    cont = np.zeros(n)
    stopped = np.zeros(n, bool)
    exited = (T > T_STOP) & (((pos[:, 2] == 0) & (d[:, 2] < 0)) | ((pos[:, 2] == L) & (d[:, 2] > 0)))
    annihilated = np.zeros(n, bool)
    anni = positron and annihilation
    per_track = field is not None and not callable(field) and np.ndim(field) == 2
    if per_track:
        field = np.asarray(field, float).reshape(n, 3)
    budget = None if max_path is None else np.array(np.broadcast_to(np.asarray(max_path, float), (n,)))
    paused = np.zeros(n, bool)
    charge = 1.0 if positron else -1.0
    side = None if side_planes is None else np.asarray(side_planes, float).reshape(n, -1, 4)

    def side_safety(p, rows):
        """Distance from slab points p [m, 3] of tracks `rows` to their nearest side plane (inf without any)."""
        if side is None:
            return np.inf
        S = side[rows]
        return np.clip((S[:, :, 3] - np.einsum("mkj,mj->mk", S[:, :, :3], p)).min(1), 0.0, None)

    def energy_of(r):
        return csda_energy(mat, r, tcut, kcut, positron)
    photons, deltas, gammas = [], [], []

    def stop_at_rest(idx):
        if anni and idx.size:
            e, u = eannihil.at_rest(rng, idx.size)
            gammas.append((np.repeat(idx, 2), np.repeat(path[idx], 2), e.ravel(), u.reshape(-1, 3),
                           np.repeat(pos[idx], 2, axis=0)))

    live = np.flatnonzero((T > T_STOP) & ~exited)
    low0 = np.flatnonzero(T <= T_STOP)
    cont[low0] += T[low0]
    T[low0] = 0.0
    stopped[low0] = True
    stop_at_rest(low0)
    # numbers of interaction lengths left (G4VProcess theNumberOfInteractionLengthLeft) of the photon + delta process,
    # the annihilation and the hard Coulomb majorants: kept from step to step, used up at the pre-step cross section,
    # drawn again after the process's point (accepted or thinned)
    nlb, nla, nlh = (rng.exponential(1.0, n) for _ in range(3))
    for _ in range(MAX_STEPS):
        if live.size == 0:
            break
        Tl = T[live]
        sb, sd = _sigmas(mat, Tl, tcut, kcut, positron)
        sig = sb + sd
        free = _free_left(nlb[live], sig)
        dedx = eioni.dedx_restricted(mat, Tl, tcut, positron) + ebrem.dedx_restricted(mat, Tl, kcut, positron)
        pl = pend[live]
        rem = np.maximum(STEP_FRACTION * Tl / np.where(dedx > 0, dedx, np.inf), FINAL_RANGE) - pl
        mcap = np.full(live.size, np.inf)
        free_a = free_h = mcap
        if anni:
            sa_max = eannihil.xsec_per_mm(mat, SIGMA_MAX_FRACTION * Tl)
            free_a = _free_left(nla[live], sa_max)
        if msc:
            nl = live.size
            zl = pos[live, 2]
            Ll = L[live]
            vi = Tl > emsc.MSC_ENERGY_LIMIT
            ig, iv = np.flatnonzero(~vi), np.flatnonzero(vi)
            mcap = np.full(nl, np.inf)
            sh_max = np.zeros(nl)
            free_h = np.full(nl, np.inf)
            if ig.size:
                Tg = Tl[ig]
                saf = np.minimum(np.clip(np.minimum(zl[ig], Ll[ig] - zl[ig]), 0.0, None),
                                 side_safety(pos[live[ig]], live[ig]))
                rg = csda_range(mat, Tg, tcut, kcut, positron)
                physg = np.minimum(np.minimum(free[ig], rem[ig]), free_a[ig])
                if budget is not None:
                    physg = np.minimum(physg, np.maximum(budget[live[ig]] - path[live[ig]], 0.0))
                gst = emsc_gs.step_limit(rng, mat, Tg, physg, rg, saf, tcut, positron, pcut)
                mcap[ig] = np.where(gst.t < physg, gst.t, np.inf)
            if iv.size:
                kv = emsc_vi.Kin(mat, Tl[iv], tcut, positron)
                sh_max[iv] = emsc_vi.coulomb_xsec(kv)[0][-1]
                free_h[iv] = _free_left(nlh[live[iv]], sh_max[iv])
                phys = np.minimum(np.minimum(free[iv], rem[iv]), np.minimum(free_a[iv], free_h[iv]))
                if budget is not None:
                    phys = np.minimum(phys, np.maximum(budget[live[iv]] - path[live[iv]], 0.0))
                rv = csda_range(mat, Tl[iv], tcut, kcut, positron)
                vst = emsc_vi.step_limit(kv, phys, rv, np.minimum(np.minimum(zl[iv], Ll[iv] - zl[iv]),
                                                                  side_safety(pos[live[iv]], live[iv])),
                                         eloss.radiation_length_mm(mat), energy_of)
                mcap[iv] = np.where(vst.t < phys, vst.t, np.inf)
        limit = np.minimum(rem, mcap)
        if budget is not None:
            limit = np.minimum(limit, np.maximum(budget[live] - path[live], 0.0))
        plan = np.minimum(np.minimum(free, limit), np.minimum(free_a, free_h))
        dl = d[live]
        xl = pos[live]
        if field is not None:
            pmom = np.sqrt(Tl * (Tl + 2 * eioni.ME))
            fld = field[live] if per_track else field

        Lf = L[live]

        def face(x, u, smax, sel=slice(None)):
            if field is None:
                return _to_face(x[:, 2], u[:, 2], Lf[sel])
            f = fld[sel] if per_track else fld
            B = ehelix.field_at(f, x)
            return np.minimum(ehelix.to_plane(x, u, pmom[sel], charge, B, Lf[sel], smax),
                              ehelix.to_plane(x, u, pmom[sel], charge, B, 0.0, smax))

        def move(x, u, s, sel=slice(None)):
            if field is None:
                return x + s[:, None] * u, u
            f = fld[sel] if per_track else fld
            return ehelix.helix(x, u, pmom[sel], charge, ehelix.field_at(f, x), s)

        if msc:
            step = np.zeros(nl)
            left = np.zeros(nl, bool)
            apply = np.ones(nl, bool)
            npos, nd = xl.copy(), dl.copy()
            if ig.size:
                pg, xg, dg = plan[ig], xl[ig], dl[ig]
                mode = gst.mode
                sm = mode == emsc_gs.MODE_SINGLE
                mt = np.flatnonzero(~sm)
                zz = pg.copy()
                par1 = np.full(ig.size, -1.0)
                ndir = np.tile([0.0, 0.0, 1.0], (ig.size, 1))
                ldisp = np.zeros((ig.size, 3))
                if mt.size:
                    ms = mode[mt] == emsc_gs.MODE_MSC
                    res = emsc_gs.sample_msc(rng, mat, Tg[mt], pg[mt], rg[mt], energy_of, tcut, positron, pcut,
                                             displace=ms)
                    zgeo, pgeo = emsc_gs.geom_length(mat, Tg[mt], pg[mt], rg[mt], gst.lam1[mt], energy_of, tcut,
                                                     positron, pcut, return_par=True)
                    zz[mt] = np.where(ms, res.zpath, zgeo)
                    par1[mt] = np.where(ms, -1.0, pgeo)
                    ndir[mt], ldisp[mt] = res.direction, res.displacement
                hit1 = np.flatnonzero(sm & gst.single)
                if hit1.size:
                    us = emsc_gs.sample_single(rng, mat, Tg[hit1], tcut, positron, pcut)
                    ndir[hit1] = emsc.deflect(rng, ndir[hit1], us)
                gg = face(xg, dg, zz, ig)
                outg = (gg <= zz) & (mode != emsc_gs.MODE_MSC)     # an msc step ends inside the safety sphere
                geo = np.where(outg, gg, zz)
                pgv, dpost = move(xg, dg, geo, ig)
                # true length: the planned step, or on a face ComputeTrueStepLength (single scattering: the distance)
                ttr = emsc_gs.true_length(geo, pg, gst.lam1, par1, rg)
                sgt = np.where(outg, np.where(sm, geo, ttr), pg)
                # no scattering on a face (DoNothing), on a tiny step or on the last step (AlongStepDoIt)
                sc = ~outg & emsc_gs.scatters(sgt, rg)
                sg = np.minimum(np.clip(np.minimum(pgv[:, 2], Lf[ig] - pgv[:, 2]), 0.0, None),
                                side_safety(pgv, live[ig]))
                dsp = emsc_vi.cap_displacement(emsc_gs.to_frame(dpost, ldisp), np.where(sc, sg, 0.0))
                npos[ig] = pgv + dsp
                nd[ig] = np.where(sc[:, None], emsc_gs.to_frame(dpost, ndir), dpost)
                step[ig] = sgt
                # an msc step ends inside the safety sphere, but its path can round onto (or an ulp past) a face, or
                # end within FACE_TOL of it; pointing outward it leaves there with its angle, as a track starting on
                # a face does (the face query cannot see a face at s = 0)
                msl = mode == emsc_gs.MODE_MSC
                pz, dz = npos[ig, 2], nd[ig, 2]
                Lg = Lf[ig]
                hi, lo = msl & (pz >= Lg - FACE_TOL) & (dz > 0), msl & (pz <= FACE_TOL) & (dz < 0)
                npos[ig, 2] = np.where(hi, Lg, np.where(lo, 0.0, np.where(msl, np.clip(pz, 0.0, Lg), pz)))
                left[ig] = outg | hi | lo
            if iv.size:
                xv, dv = xl[iv], dl[iv]
                gv = face(xv, dv, vst.z, iv)
                outv = gv <= vst.z
                geo = np.where(outv, gv, vst.z)
                emsc_vi.true_length(vst, geo, phys, energy_of)
                pv, dpost = move(xv, dv, geo, iv)
                dnew, disp = emsc_vi.sample_scattering(rng, vst, dpost)
                safety = np.where(outv, 0.0, np.minimum(np.clip(np.minimum(pv[:, 2], Lf[iv] - pv[:, 2]), 0.0, None),
                                                        side_safety(pv, live[iv])))
                npos[iv] = pv + emsc_vi.cap_displacement(disp, safety)
                nd[iv] = dnew
                step[iv] = vst.t
                left[iv] = outv
            pos[live], d[live] = npos, nd
        else:
            g = face(xl, dl, plan)
            left = g <= plan
            step = np.where(left, g, plan)
            pos[live], d[live] = move(xl, dl, step)
            apply = np.ones(live.size, bool)
        pend[live] += step
        path[live] += step
        nlb[live] = np.maximum(nlb[live] - step * sig, 0.0)
        if anni:
            nla[live] = np.maximum(nla[live] - step * sa_max, 0.0)
        if msc and iv.size:
            nlh[live[iv]] = np.maximum(nlh[live[iv]] - step[iv] * sh_max[iv], 0.0)
        out = np.zeros(live.size, bool)
        ia = np.flatnonzero(apply)
        ja = live[ia]
        loss = eioni.continuous_loss(rng, mat, T[ja], pend[ja], tcut, kcut, positron)
        oa = loss >= T[ja] - T_STOP
        out[ia] = oa
        cont[ja] += np.where(oa, T[ja], loss)
        T[ja] = np.where(oa, 0.0, T[ja] - loss)
        pend[ja] = 0.0
        stopped[ja[oa]] = True
        stop_at_rest(ja[oa])
        ex = left & ~out
        exited[live[ex]] = True
        act = ~left & ~out
        hit = act & (free <= np.minimum(np.minimum(limit, free_a), free_h))
        nlb[live[hit]] = rng.exponential(1.0, int(hit.sum()))
        if hit.any():
            idx, Tp = live[hit], T[live[hit]]
            sbp, sdp = _sigmas(mat, Tp, tcut, kcut, positron)
            r = rng.random(idx.size) * sig[hit]
            brem = r < sbp
            ioni = (~brem) & (r < sbp + sdp)
            if brem.any():
                j = idx[brem]
                k, zz = ebrem.sample_k(rng, mat, T[j], kcut, positron, return_z=True)
                dg, d[j] = ebrem.emit(rng, T[j], d[j], k, zz)
                photons.append((j, path[j].copy(), k, dg, pos[j].copy()))
                T[j] -= k
            if ioni.any():
                j = idx[ioni]
                w = eioni.sample_delta(rng, T[j], tcut, positron)
                dd, d[j] = eioni.delta_direction(rng, T[j], d[j], w)
                deltas.append((j, path[j].copy(), w, dd, pos[j].copy()))
                T[j] -= w
        ah = act & (free_a < np.minimum(np.minimum(limit, free), free_h))
        nla[live[ah]] = rng.exponential(1.0, int(ah.sum()))
        if ah.any():
            m = np.flatnonzero(ah)
            idx = live[m]
            acc = rng.random(idx.size) * sa_max[m] <= eannihil.xsec_per_mm(mat, T[idx])
            j = idx[acc]
            if j.size:
                e, u2 = eannihil.in_flight(rng, T[j], d[j])
                gammas.append((np.repeat(j, 2), np.repeat(path[j], 2), e.ravel(), u2.reshape(-1, 3),
                               np.repeat(pos[j], 2, axis=0)))
                T[j] = 0.0
                annihilated[j] = True
                stopped[j] = True
        if msc:
            hh = act & (free_h < np.minimum(np.minimum(limit, free), free_a))
            m = np.flatnonzero(hh & vi)
            nlh[live[m]] = rng.exponential(1.0, m.size)
            if m.size:
                idx = live[m]
                kp = emsc_vi.Kin(mat, T[idx], tcut, positron)
                keep = rng.random(idx.size) * sh_max[m] <= emsc_vi.coulomb_xsec(kp)[0][-1]
                keep &= T[idx] >= emsc.MSC_ENERGY_LIMIT     # G4VEmProcess: model active at the post-step energy
                j, kj = idx[keep], kp.take(np.flatnonzero(keep))
                if j.size:
                    d[j], trec = emsc_vi.sample_coulomb(rng, kj, d[j])
                    cont[j] += trec
                    T[j] -= trec
        cur = live[~stopped[live] & ~exited[live]]
        low = cur[T[cur] <= T_STOP]
        cont[low] += T[low]
        T[low] = 0.0
        stopped[low] = True
        stop_at_rest(low)
        if budget is not None:
            cur = live[~stopped[live] & ~exited[live]]
            done = cur[path[cur] >= budget[cur] - 1e-9]   # every step applies its loss, so none is pending here
            paused[done] = True
        live = live[~stopped[live] & ~exited[live] & ~paused[live]]
    if live.size:
        raise RuntimeError(f"electron_slab: {live.size} tracks still inside after {MAX_STEPS} steps; first: "
                           f"T {T[live[:5]]} MeV, at z {pos[live[:5], 2]} of {L[live[:5]]} mm")
    reflected = exited & (d[:, 2] < 0)
    return SlabResult(T, d, cont, stopped, _cat(photons), _cat(deltas), pos, path, reflected, annihilated,
                      _cat(gammas), paused if budget is not None else None)


def slab_local(rng, mat, T, x, u, e1, e2, n, thickness, tcut, kcut, B=None, z0=None, msc=True, positron=False,
               slab=None):
    """Electron slab crossing in a local frame: (e1, e2, n) orthonormal per row with n the slab normal, the entry face
    through x (a track born inside starts at depth z0 along n), the per-track constant field B [T] (global frame) or
    none. The direction and field are taken to the frame, the slab crossed there, and the result taken back. slab:
    the crossing, slab(rng, mat, T, d, thickness, tcut, kcut, B_local, z0, msc, positron=...) -> (T, position,
    direction, stopped, path) in the frame; default electron_slab. Returns (T, position, unit direction, stopped or
    T <= 0, path in the layer)."""
    def loc(v):
        return np.stack([(v * e1).sum(1), (v * e2).sum(1), (v * n).sum(1)], axis=1)
    d, Bl = loc(u), None if B is None else loc(B)
    if slab is None:
        r = electron_slab(rng, mat, T, d, thickness, tcut, kcut, positron=positron, msc=msc, z0=z0, field=Bl)
        lT, lp, dn, stop, path = r.T, r.position, r.direction, r.stopped, r.path
    else:
        lT, lp, dn, stop, path = slab(rng, mat, T, d, thickness, tcut, kcut, Bl, z0, msc, positron=positron)
    xn = x + lp[:, :1] * e1 + lp[:, 1:2] * e2 + lp[:, 2:3] * n      # slab coordinates: origin on the entry face
    un = dn[:, :1] * e1 + dn[:, 1:2] * e2 + dn[:, 2:3] * n
    return lT, xn, un / np.linalg.norm(un, axis=1, keepdims=True), stop | (lT <= 0), path


# --- e+- loss over a length (no transport inside the slab) -----------------------------------------------------------

LENGTH_CUT_MEV = 0.1    # electron_length_loss: delta and photon cut [MeV]; transfers above it are sampled one by one


def electron_length_loss(rng, mat, p, length, cut=LENGTH_CUT_MEV, positron=False):
    """Kinetic-energy loss [MeV] of electrons of momentum p [MeV/c] over `length` [mm] of `mat`, with no transport
    inside (a thin layer crossed along a known chord): continuous restricted ionisation and brem below `cut` with
    Urban fluctuations (eioni.continuous_loss), plus the deltas above it (Poisson count at the start energy,
    eioni.sample_delta) and the brem photons along the length (ebrem.sample_along), whose energy leaves the track.
    Capped at the kinetic energy. positron: Bhabha (largest transfer T, deltas once T > cut) and the positron brem;
    annihilation in flight is not sampled."""
    pos = bool(positron)
    p = np.atleast_1d(np.asarray(p, float))
    T = np.sqrt(p ** 2 + _ME ** 2) - _ME
    length = np.asarray(length, float) * np.ones_like(T)
    lost = eioni.continuous_loss(rng, mat, T, length, cut, cut, pos)
    ok = T > (1 if pos else 2) * cut
    if ok.any():
        lam = np.zeros_like(T)
        lam[ok] = eioni.xsec_per_mm(mat, T[ok], cut, pos) * length[ok]
        k = rng.poisson(lam)
        rep = np.repeat(np.arange(len(T)), k)
        if len(rep):
            np.add.at(lost, rep, eioni.sample_delta(rng, T[rep], cut, pos))
    idx, _, kph, _, _ = ebrem.sample_along(rng, mat, np.maximum(T, 0.0), length, cut, pos)
    if len(idx):
        np.add.at(lost, idx, kph)
    return np.minimum(lost, T)


def electron_restricted_loss(rng, mat, p, length, tcut):
    """Restricted ionisation [MeV] of electrons over `length` [mm] of `mat`: Moller mean below tcut
    (eioni.dedx_restricted) with Urban fluctuations and the electron's largest transfer T/2, no Gaussian regime
    (eioni.continuous_loss without brem), e.g. for a gas whose deltas above tcut are made elsewhere."""
    from . import eloss
    p = np.atleast_1d(np.asarray(p, float))
    T = np.sqrt(p ** 2 + _ME ** 2) - _ME
    length = np.asarray(length, float) * np.ones_like(T)
    tmax = 0.5 * T
    gam = 1.0 + T / _ME
    beta2 = 1.0 - 1.0 / gam ** 2
    mean = eioni.dedx_restricted(mat, T, tcut) * length
    return eloss.fluctuate(rng, mat, mean, length, np.minimum(tcut, tmax), tmax, beta2, gam, gaussian=False)
