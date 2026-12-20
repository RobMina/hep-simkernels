"""Field-off e-/e+ transport through a world of convex pieces with Geant4 EM option 4 physics, step by step (NumPy).

The world is a list of convex pieces (material name, planes [K, 4] with n . x <= c inside, lo, hi), as world.load
and world.PieceSet use. The pieces must not overlap (a point inside two goes to the first in the list, and a step in
the first does not see the second) and should lie inside the world box [lo, hi]. Outside every piece is air (`air`,
default G4_AIR) or vacuum (air=None). Per step of a track:

* in a piece: one slab crossing (eslab.electron_slab with per-track thickness, start depth and msc: continuous
  loss with Urban fluctuations, Seltzer-Berger photons and Moller / Bhabha deltas above the cuts,
  Goudsmit-Saunderson-like soft scattering with hard elastic collisions, e+ annihilation) on the piece's own faces:
  the face the track meets ahead along its direction and the face opposite it (a box: the piece's thickness across
  that pair; a piece without an opposite face: the plane through the track parallel to the face ahead), the track
  starting at its depth in that slab in its own direction. The track leaves through either face, stops, or, after
  the path it may go before it could reach one of the piece's other (side) faces (at least max_step), pauses
  inside; its position, direction and energy are taken back to the world frame and the next step starts from there.
  The msc safety (GS and WentzelVI step limits, displacement cap) is the distance to the nearest face of the piece,
  the side faces included (eslab's side_planes), as Geant4's safety;
* in air: straight to the next piece along the direction (or out of the world box), with the fluctuated loss of
  eslab.electron_length_loss over that length (its deltas and photons are not returned: their energy is tallied in
  `air` with the rest of the loss in air) and no scattering. A track that ranges out in air stops after its
  restricted CSDA range in air (or on the face it was heading to, if that is nearer), and a positron annihilates
  there at rest.

A slab step is a condensed history of the path in the piece between faces of the piece itself, so a track born
inside a piece (or crossing it at any angle) meets the real faces where Geant4 would, with no step boundary inside
the material (for a piece with parallel face pairs; in one without a face opposite the face ahead, the plane through
the track is a slab face, which zeroes the msc safety at each step start and ends a step on any crossing back): a
slab built along the track's direction instead (its far face perpendicular to the direction) holds material beyond
an oblique face, and its faces inside the piece cut the msc steps, both of which keep tracks in the piece (e.g.
~1.6 % fewer Michel e+ escaping a 19 mm Al plate they are born in, ~7 % fewer 30 MeV e+ born at 80 degrees). The slab
has no side faces: an end point that drifted out through one (within the path budget, which is the distance to the
nearest side face, or max_step near an edge) is pulled back to where the chord from the step's start leaves the
piece, and the next step starts in the neighbour it entered (no piece is jumped, however thin); the deposit of that
step is charged to the piece, the error being the part of the path beyond the side face, and its secondaries born
beyond the piece's faces are placed at the pulled-back end point. A track that leaves a piece is nudged EPS_MM past
the face along that face's normal.
Photons, deltas and annihilation photons are returned (positions and directions in the world frame), not
transported; their energy leaves the track.
Annihilation photons are kept apart (``annihilation``): their energies include the 2 m_e of the pair. The energy left
in each piece (continuous loss plus the kinetic energy of tracks that stop there) is tallied per track and piece, and
the energy lost in air per track, so T0 = T + sum(edep) + air + photons + deltas + annihilation - 2 m_e per pair.
Tracks that start outside the world box are escaped at once; tracks that start at or below eslab.T_STOP stop where
they are.

    PieceWorld   locate / exit distance and face / slab frame of a step / next piece along a line, over the pieces
    transport    the stepping loop -> Result (state at the end, deposits, secondaries, polyline segments)
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import eannihil, eslab, materials

MAX_STEP_MM = 5.0
EPS_MM = 1e-6            # push past a face so the next locate sees the piece entered
MAX_ITER = 20_000


class PieceWorld:
    """Convex pieces packed into arrays: planes [P, K, 4] (padding planes never cut), material index per piece."""

    def __init__(self, pieces):
        if not pieces:
            raise ValueError("PieceWorld needs at least one piece")
        self.mats = sorted({q[0] for q in pieces})
        mi = {m: i for i, m in enumerate(self.mats)}
        self.mat = np.array([mi[q[0]] for q in pieces], np.int64)
        kmax = max(len(q[1]) for q in pieces)
        P = np.zeros((len(pieces), kmax, 4))
        P[:, :, 3] = 1e30
        for i, q in enumerate(pieces):
            P[i, :len(q[1])] = np.asarray(q[1], float)
        self.P = P

    def __len__(self):
        return len(self.mat)

    def locate(self, x, tol=1e-9):
        """Index of the piece holding each point (-1 in air); a point on a shared face goes to the first piece."""
        s = np.einsum("pkj,nj->npk", self.P[:, :, :3], np.asarray(x, float)) - self.P[None, :, :, 3]
        inside = (s <= tol).all(-1)
        return np.where(inside.any(1), np.argmax(inside, axis=1), -1)

    def exit_distance(self, x, u, idx):
        """Path along u from x to leave piece idx (x inside it)."""
        Pi = self.P[idx]                                            # [n, K, 4]
        nu = np.einsum("nkj,nj->nk", Pi[:, :, :3], u)
        nx = np.einsum("nkj,nj->nk", Pi[:, :, :3], x)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(nu > 1e-15, (Pi[:, :, 3] - nx) / nu, np.inf)
        return np.clip(t.min(1), 0.0, None)

    def slab_frame(self, x, u, idx, min_budget):
        """The slab of one step of a track at x (inside piece idx) heading along u: the face it meets ahead (its
        outward normal n) and the face of the piece opposite it, if the piece has one (a box: the slab is the piece's
        own thickness across that pair, the track at depth z0 in it); otherwise the plane through x parallel to the
        face ahead (z0 = 0). budget: the path the track may go before a side face (any other face) can be reached,
        at least min_budget. Returns SlabFrame(e1, e2, n, thickness, z0, budget)."""
        Pi = self.P[idx]
        nrm, c = Pi[:, :, :3], Pi[:, :, 3]
        nu = np.einsum("nkj,nj->nk", nrm, u)
        nx = np.einsum("nkj,nj->nk", nrm, x)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(nu > 1e-15, (c - nx) / nu, np.inf)
        rows = np.arange(len(x))
        k = np.argmin(t, axis=1)
        n = nrm[rows, k]
        real = c < 1e29                                              # padding planes never cut
        opp = (np.einsum("nkj,nj->nk", nrm, n) < -1.0 + 1e-9) & real
        has = opp.any(1)
        j = np.argmax(opp, axis=1)
        ck, cj, xk = c[rows, k], c[rows, j], nx[rows, k]
        thick = np.where(has, ck + cj, np.maximum(ck - xk, 0.0))
        z0 = np.where(has, np.clip(xk + cj, 0.0, thick), 0.0)
        side = real.copy()
        side[rows, k] = False
        side[rows[has], j[has]] = False
        safety = np.where(side, np.clip(c - nx, 0.0, None), np.inf).min(1)
        e1, e2 = _frame(n)
        # the side faces in slab coordinates p (x = x0 + e1 p1 + e2 p2 + n (p3 - z0)): m . p <= c - n_w . x0 + m3 z0
        m = np.stack([np.einsum("nkj,nj->nk", nrm, e) for e in (e1, e2, n)], axis=-1)
        cl = c - nx + m[:, :, 2] * z0[:, None]
        planes = np.where(side[:, :, None], np.concatenate([m, cl[:, :, None]], axis=-1),
                          np.array([0.0, 0.0, 0.0, 1e30]))
        return SlabFrame(e1, e2, n, thick, z0, np.maximum(safety, min_budget), planes)

    def exit_face(self, x, u, idx):
        """(path along u from x to leave piece idx, outward normal of the face it leaves through)."""
        Pi = self.P[idx]
        nu = np.einsum("nkj,nj->nk", Pi[:, :, :3], u)
        nx = np.einsum("nkj,nj->nk", Pi[:, :, :3], x)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(nu > 1e-15, (Pi[:, :, 3] - nx) / nu, np.inf)
        k = np.argmin(t, axis=1)
        rows = np.arange(len(x))
        return np.clip(t[rows, k], 0.0, None), Pi[rows, k, :3]

    def outside(self, x, idx, tol=EPS_MM):
        """Points x beyond a face of their piece idx by more than tol."""
        Pi = self.P[idx]
        return (np.einsum("nkj,nj->nk", Pi[:, :, :3], x) - Pi[:, :, 3] > tol).any(1)

    def next_piece(self, x, u):
        """(path to the nearest piece ahead along u, its index): (inf, -1) where the line meets none."""
        n = len(x)
        nu = np.einsum("pkj,nj->npk", self.P[:, :, :3], u)
        nx = np.einsum("pkj,nj->npk", self.P[:, :, :3], x)
        c = self.P[None, :, :, 3] - nx                              # n . (x + t u) <= c  <=>  t nu <= c - nx
        with np.errstate(divide="ignore", invalid="ignore"):
            t = c / nu
        enter = np.where(nu < -1e-15, t, -np.inf).max(-1)
        leave = np.where(nu > 1e-15, t, np.inf).min(-1)
        parallel_out = ((np.abs(nu) <= 1e-15) & (c < 0)).any(-1)
        t_in = np.maximum(enter, 0.0)
        ok = (t_in < leave) & ~parallel_out
        t_in = np.where(ok, t_in, np.inf)
        j = np.argmin(t_in, axis=1)
        tj = t_in[np.arange(n), j]
        return tj, np.where(np.isfinite(tj), j, -1)


class SlabFrame(NamedTuple):
    e1: np.ndarray
    e2: np.ndarray
    n: np.ndarray            # outward normal of the face ahead (the slab's far face)
    thickness: np.ndarray
    z0: np.ndarray           # depth of the track in the slab
    budget: np.ndarray       # path before a side face can be reached (at least max_step)
    side: np.ndarray         # [n, K, 4] the side faces in slab coordinates (padding rows 0, 0, 0, 1e30): msc safety


class Secondaries(NamedTuple):
    track: np.ndarray
    energy: np.ndarray
    direction: np.ndarray
    position: np.ndarray


class Result(NamedTuple):
    T: np.ndarray            # kinetic energy at the end (0 if stopped)
    position: np.ndarray     # where the track left the world box or stopped
    direction: np.ndarray
    stopped: np.ndarray      # stopped (ranged out, annihilated) inside the world box
    escaped: np.ndarray      # left the world box (or started outside it)
    path: np.ndarray         # total path [mm]
    edep: dict               # piece index -> energy deposited per track [n] (continuous loss + T at stop)
    air: np.ndarray          # energy lost in air per track (fluctuated loss incl. its deltas and photons, + T at stop)
    photons: Secondaries     # bremsstrahlung photons
    deltas: Secondaries
    annihilation: Secondaries  # e+ annihilation photons, two per annihilation (their energies include 2 m_e)
    segments: tuple          # (track, start [s, 3], end [s, 3], T at the start of the segment [s]) in order per track


def _frame(u):
    """(e1, e2) orthonormal to unit vectors u [n, 3]."""
    a = np.where(np.abs(u[:, :1]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
    e1 = np.cross(a, u)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    return e1, np.cross(u, e1)


def _cat(parts):
    if not parts:
        return Secondaries(np.zeros(0, np.int64), np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3)))
    return Secondaries(*(np.concatenate([p[k] for p in parts]) for k in range(4)))


def _box_exit(x, u, lo, hi):
    with np.errstate(divide="ignore", invalid="ignore"):
        ta, tb = (lo - x) / u, (hi - x) / u
    t = np.nan_to_num(np.maximum(ta, tb), nan=np.inf, posinf=np.inf, neginf=-np.inf).min(1)
    return np.clip(t, 0.0, None)


def transport(rng, world, mats, x, u, T, tcut, kcut, lo, hi, positron=False, max_step=MAX_STEP_MM,
              air=materials.AIR, msc=True, annihilation=True, segments=False, max_iter=MAX_ITER, pcut=None):
    """Carry e- (or e+, positron=True; a scalar or per track [n] bool) from x [n, 3] along u with kinetic energies
    T [MeV] through the PieceWorld `world` (materials {name: Material}) until they stop or leave the box [lo, hi].
    tcut, kcut: delta and photon production thresholds [MeV] (scalars or {material name: value}); pcut: the e+
    production threshold in the same form, which sets eslab's GS scattering-power correction of positrons (default
    tcut, as eslab.electron_slab). max_step [mm]: the least path of a slab step near a piece's side faces (above).
    segments=True also returns the polyline of each track (straight between steps). Returns Result."""
    x = np.array(x, float).reshape(-1, 3)
    u = np.array(u, float).reshape(-1, 3)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    n = len(x)
    T = np.array(np.broadcast_to(np.asarray(T, float), (n,)))
    pos_flag = np.broadcast_to(np.asarray(positron, bool), (n,))
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    path = np.zeros(n)
    stopped = np.zeros(n, bool)
    escaped = np.zeros(n, bool)
    edep = {}
    air_dep = np.zeros(n)
    photons, deltas, anni, segs = [], [], [], []
    cut = (lambda c, m: c[m] if isinstance(c, dict) else float(c))

    def deposit(piece, tracks, e):
        for p in np.unique(piece):
            s = piece == p
            acc = edep.setdefault(int(p), np.zeros(n))
            np.add.at(acc, tracks[s], e[s])

    def stop_here(idx, piece):
        """Tracks idx come to rest at x: T goes to the piece (or air, piece -1); stopped e+ annihilate at rest."""
        if not idx.size:
            return
        inp = piece >= 0
        deposit(piece[inp], idx[inp], T[idx[inp]])
        air_dep[idx[~inp]] += T[idx[~inp]]
        T[idx] = 0.0
        stopped[idx] = True
        k = idx[pos_flag[idx]] if annihilation else idx[:0]
        if k.size:
            e, d = eannihil.at_rest(rng, k.size)
            anni.append((np.repeat(k, 2), e.ravel(), d.reshape(-1, 3), np.repeat(x[k], 2, axis=0)))

    outside = ~((x >= lo) & (x <= hi)).all(1)
    escaped[outside] = True
    low = np.flatnonzero(~outside & (T <= eslab.T_STOP))
    stop_here(low, world.locate(x[low]) if low.size else low)
    live = np.flatnonzero(~stopped & ~escaped)
    for _ in range(max_iter):
        if not live.size:
            break
        inbox = ((x[live] >= lo) & (x[live] <= hi)).all(1)
        escaped[live[~inbox]] = True
        live = live[inbox]
        if not live.size:
            break
        where = world.locate(x[live])
        # --- air: straight to the next piece or out of the box -------------------------------------------------------
        a = live[where < 0]
        if a.size:
            t_box = _box_exit(x[a], u[a], lo, hi)
            t_p, j = world.next_piece(x[a], u[a])
            to_piece = t_p < t_box
            L = np.where(to_piece, t_p + EPS_MM, t_box + EPS_MM)
            x0 = x[a].copy()
            Ta = T[a].copy()
            loss = np.zeros(a.size)
            reach = np.full(a.size, np.inf)
            if air is not None:
                for flag in (False, True):
                    s = pos_flag[a] == flag
                    if s.any():
                        p = np.sqrt(Ta[s] * (Ta[s] + 2 * eslab._ME))
                        loss[s] = eslab.electron_length_loss(rng, air, p, L[s], positron=flag)
                        reach[s] = eslab.csda_range(air, Ta[s], eslab.LENGTH_CUT_MEV, eslab.LENGTH_CUT_MEV, flag)
            dies = Ta - loss <= eslab.T_STOP
            # a track that ranges out in air stops part way, after its restricted CSDA range in air (the loss over
            # the gap is capped at T, so it cannot say where), at most on the face it was heading to (not the EPS_MM
            # nudge beyond)
            go = np.where(dies, np.minimum(reach, np.where(to_piece, t_p, t_box)), L)
            T[a] = np.maximum(Ta - loss, 0.0)
            air_dep[a] += np.minimum(loss, Ta)
            x[a] = x0 + u[a] * go[:, None]
            path[a] += go
            if segments:
                segs.append((a, x0, x[a].copy(), Ta))
            dead = a[dies]
            x[dead] = np.clip(x[dead], lo, hi)      # one on the box face stays in the box (rounding)
            stop_here(dead, np.full(dead.size, -1))
            escaped[a[~to_piece & ~dies]] = True
        # --- in a piece: one slab step on the faces of the piece ----------------------------------------------------
        b = live[where >= 0]
        pb = where[where >= 0]
        if b.size:
            sl = world.slab_frame(x[b], u[b], pb, max_step)
            mi = world.mat[pb]
            for m in np.unique(mi):
                for flag in (False, True):
                    s = (mi == m) & (pos_flag[b] == flag)
                    if not s.any():
                        continue
                    tr, piece = b[s], pb[s]
                    name = world.mats[m]
                    e1, e2, nn = sl.e1[s], sl.e2[s], sl.n[s]
                    z0 = sl.z0[s]
                    d0 = np.stack([(u[tr] * e1).sum(1), (u[tr] * e2).sum(1), (u[tr] * nn).sum(1)], axis=1)
                    r = eslab.electron_slab(rng, mats[name], T[tr], d0, sl.thickness[s], cut(tcut, name),
                                            cut(kcut, name), positron=flag, msc=msc, annihilation=annihilation,
                                            pcut=None if pcut is None else cut(pcut, name), z0=z0,
                                            max_path=sl.budget[s], side_planes=sl.side[s])

                    def glob(v, k=slice(None)):
                        return v[:, :1] * e1[k] + v[:, 1:2] * e2[k] + v[:, 2:3] * nn[k]

                    def rel(p, k=slice(None)):
                        return glob(p - np.stack([np.zeros_like(z0[k]), np.zeros_like(z0[k]), z0[k]], axis=1), k)

                    x0 = x[tr].copy()
                    T0 = T[tr].copy()
                    newx = rel(r.position) + x0
                    # the slab has no side faces: an end point that drifted out of the piece through one (the path
                    # budget keeps this rare: at least the distance to the nearest side face, or max_step) is pulled
                    # back to where the chord from the start leaves the piece, so the next step starts in the
                    # neighbour the track entered (no thin piece is jumped)
                    over = world.outside(newx, piece)
                    # nudge past the face it left, along that face's outward normal (a step along a grazing
                    # direction could stay within locate's tolerance), so the next locate is unambiguous
                    out_n = np.where((r.position[:, 2] >= 0.5 * sl.thickness[s])[:, None], nn, -nn)
                    if over.any():
                        ch = newx[over] - x0[over]
                        ln = np.linalg.norm(ch, axis=1)
                        cu = ch / np.where(ln > 0, ln, 1.0)[:, None]
                        te, fn = world.exit_face(x0[over], cu, piece[over])
                        newx[over] = x0[over] + cu * np.minimum(te, ln)[:, None]
                        out_n[over] = fn

                    def sec(part, out):
                        if len(part.track):
                            k = part.track
                            at = rel(part.position, k) + x0[k]
                            # secondaries of a pulled-back step born beyond the piece's faces: at its end point
                            bad = over[k] & world.outside(at, piece[k])
                            at[bad] = newx[k[bad]]
                            out.append((tr[k], part.energy, glob(part.direction, k), at))

                    sec(r.photons, photons)
                    sec(r.annihilation, anni)
                    sec(r.deltas, deltas)
                    dn = glob(r.direction)
                    nrm = np.linalg.norm(dn, axis=1, keepdims=True)
                    u[tr] = np.where(nrm > 0, dn / np.where(nrm > 0, nrm, 1.0), u[tr])
                    # a paused or stopped track stays where it is (one pulled back from beyond a side face leaves)
                    left = ~r.stopped & (~r.paused | over)
                    x[tr] = newx + np.where(left[:, None], out_n * EPS_MM, 0.0)
                    path[tr] += r.path
                    deposit(piece, tr, r.continuous)          # includes the T of tracks that stopped
                    T[tr] = r.T
                    stopped[tr[r.stopped]] = True
                    if segments:
                        segs.append((tr, x0, newx, T0))
        live = live[~stopped[live] & ~escaped[live]]
    if live.size:
        raise RuntimeError(f"estep.transport: {live.size} tracks still live after {max_iter} steps")
    if segments and segs:
        tr = np.concatenate([s[0] for s in segs])
        rank = np.concatenate([np.full(len(s[0]), i) for i, s in enumerate(segs)])
        order = np.lexsort((rank, tr))
        seg = tuple(np.concatenate([s[k] for s in segs])[order] for k in range(4))
    else:
        seg = (np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0))
    return Result(T, x, u, stopped, escaped, path, edep, air_dep, _cat(photons), _cat(deltas), _cat(anni), seg)
