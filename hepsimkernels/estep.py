"""Field-off e-/e+ transport through a world of convex pieces with Geant4 EM option 4 physics, step by step (NumPy).

The world is a list of convex pieces (material name, planes [K, 4] with n . x <= c inside, lo, hi), as world.load
and world.PieceSet use; outside every piece is air (`air`, default G4_AIR) or vacuum (air=None). Per step of a track:

* in a piece: the distance t to leave it along the current direction (convex: the nearest plane ahead); one step of
  at most `max_step` and t is crossed as a slab of the piece's material whose normal is the current direction,
  thickness L = min(t, max_step) (eslab.electron_slab with per-track thickness and msc: continuous loss with Urban
  fluctuations, Seltzer-Berger photons and Moller / Bhabha deltas above the cuts, Goudsmit-Saunderson-like soft
  scattering with hard elastic collisions, e+ annihilation). The track leaves that slab at its far face (forward),
  at its entry face (backscatter), or stops in it; its position, direction and energy are taken back to the world
  frame and the next step starts from there (the piece is found again: a track that scattered out of the piece
  continues in air or in the neighbour);
* in air: straight to the next piece along the direction (or out of the world box), with the electron's mean loss
  in air over that length (eslab.electron_length_loss) and no scattering.

A slab step is a condensed history of the path in the piece: material beyond the piece's other faces is not seen
within one step (the step length bounds that error), and a backscattered track behind its entry face is placed
there as if the same material continued. Photons, deltas and annihilation photons are returned (positions and
directions in the world frame), not transported; their energy leaves the track. Annihilation photons are kept apart
(``annihilation``): their energies include the 2 m_e of the pair. The energy left in each piece
(continuous loss plus the kinetic energy of tracks that stop) is tallied per track and piece.

    PieceWorld   locate / exit distance / next piece along a line, over the pieces
    transport    the stepping loop -> Result (state at the end, deposits, secondaries, polyline segments)
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import eslab, materials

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
    escaped: np.ndarray      # left the world box
    path: np.ndarray         # total path [mm]
    edep: dict               # piece index -> energy deposited per track [n] (continuous loss + T at stop)
    photons: Secondaries     # bremsstrahlung photons
    deltas: Secondaries
    annihilation: Secondaries  # e+ annihilation photons, two per annihilation (their energies include 2 m_e)
    segments: tuple          # (track, start [s, 3], end [s, 3], T at start [s]) in order per track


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
              air=materials.AIR, msc=True, annihilation=True, segments=False, max_iter=MAX_ITER):
    """Carry e- (or e+, positron=True; a scalar or per track [n] bool) from x [n, 3] along u with kinetic energies
    T [MeV] through the PieceWorld `world` (materials {name: Material}) until they stop or leave the box [lo, hi].
    tcut, kcut: delta and photon production thresholds [MeV] (scalars or {material name: value}). segments=True
    also returns the polyline of each track (straight between steps). Returns Result."""
    x = np.array(x, float).reshape(-1, 3)
    u = np.array(u, float).reshape(-1, 3)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    n = len(x)
    T = np.array(np.broadcast_to(np.asarray(T, float), (n,)))
    pos_flag = np.broadcast_to(np.asarray(positron, bool), (n,))
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    path = np.zeros(n)
    stopped = T <= eslab.T_STOP
    escaped = np.zeros(n, bool)
    edep = {}
    photons, deltas, anni, segs = [], [], [], []
    cut = (lambda c, m: c[m] if isinstance(c, dict) else float(c))

    def deposit(piece, tracks, e):
        for p in np.unique(piece):
            s = piece == p
            acc = edep.setdefault(int(p), np.zeros(n))
            np.add.at(acc, tracks[s], e[s])

    live = np.flatnonzero(~stopped)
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
            if air is not None:
                for flag in (False, True):
                    s = pos_flag[a] == flag
                    if s.any():
                        p = np.sqrt(T[a[s]] * (T[a[s]] + 2 * eslab._ME))
                        loss = eslab.electron_length_loss(rng, air, p, L[s], positron=flag)
                        T[a[s]] = np.maximum(T[a[s]] - loss, 0.0)
            x[a] += u[a] * L[:, None]
            path[a] += L
            if segments:
                segs.append((a, x0, x[a].copy(), T[a].copy()))
            dead = a[T[a] <= eslab.T_STOP]
            stopped[dead] = True
            T[dead] = 0.0
            escaped[a[~to_piece & (T[a] > eslab.T_STOP)]] = True
        # --- in a piece: one slab step along the direction --------------------------------------------------------
        b = live[where >= 0]
        pb = where[where >= 0]
        if b.size:
            t_exit = world.exit_distance(x[b], u[b], pb)
            L = np.maximum(np.minimum(t_exit, max_step), EPS_MM)
            mi = world.mat[pb]
            for m in np.unique(mi):
                for flag in (False, True):
                    s = (mi == m) & (pos_flag[b] == flag)
                    if not s.any():
                        continue
                    tr, piece = b[s], pb[s]
                    name = world.mats[m]
                    e1, e2 = _frame(u[tr])
                    d0 = np.tile([0.0, 0.0, 1.0], (len(tr), 1))
                    r = eslab.electron_slab(rng, mats[name], T[tr], d0, L[s], cut(tcut, name), cut(kcut, name),
                                            positron=flag, msc=msc, annihilation=annihilation)

                    def glob(v, k=slice(None)):
                        return v[:, :1] * e1[k] + v[:, 1:2] * e2[k] + v[:, 2:3] * u[tr][k]

                    def sec(part, out):
                        if len(part.track):
                            k = part.track
                            out.append((tr[k], part.energy, glob(part.direction, k),
                                        glob(part.position, k) + x[tr][k]))

                    sec(r.photons, photons)
                    sec(r.annihilation, anni)
                    sec(r.deltas, deltas)
                    x0 = x[tr].copy()
                    T0 = T[tr].copy()
                    newx = glob(r.position) + x0
                    dn = glob(r.direction)
                    nrm = np.linalg.norm(dn, axis=1, keepdims=True)
                    u[tr] = np.where(nrm > 0, dn / np.where(nrm > 0, nrm, 1.0), u[tr])
                    # nudge past the face it left so the next locate is unambiguous
                    left = ~r.stopped
                    x[tr] = newx + np.where(left[:, None], u[tr] * EPS_MM, 0.0)
                    path[tr] += r.path
                    deposit(piece, tr, r.continuous)          # includes the T of tracks that stopped
                    T[tr] = r.T
                    stopped[tr[r.stopped]] = True
                    if segments:
                        segs.append((tr, x0, newx, T0))
        live = live[~stopped[live] & ~escaped[live]]
    else:
        raise RuntimeError(f"estep.transport: {live.size} tracks still live after {max_iter} steps")
    if segments and segs:
        tr = np.concatenate([s[0] for s in segs])
        rank = np.concatenate([np.full(len(s[0]), i) for i, s in enumerate(segs)])
        order = np.lexsort((rank, tr))
        seg = tuple(np.concatenate([s[k] for s in segs])[order] for k in range(4))
    else:
        seg = (np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0))
    return Result(T, x, u, stopped, escaped, path, edep, _cat(photons), _cat(deltas), _cat(anni), seg)
