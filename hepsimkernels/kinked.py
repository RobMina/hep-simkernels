"""Kinked straight-line transport through material given by a column callable (NumPy reference).

A charged track crosses material along straight segments; the scattering accumulated over a segment is applied as one
kink at its end: a correlated (angle, displacement) pair in the two planes transverse to the track (kink_core), the
displacement from the material's own x/X0-weighted lever-arm moments along the segment, plus optionally the
single-scattering tail (group_tail). Energy is lost per material (transport.slab_loss). A segment holding more than
kink_xx0 of material is split (split_length) at the first of split_probes equal fractions holding kink_xx0, so a kink
holds kink_xx0 plus at most one fraction's material. The geometry is any column callable called as
column(o, d, seg, moments=...) -> {material name: path [n]} or, with moments=True, {name: (path, int s ds,
int s^2 ds)} per row (s from o along d), e.g. world.CoaxialShells.column or world.SignedPieceSet.column. The loss and
tail models are the muon's (slab_loss, chi_c2); mass enters the kinematics and Highland.

    kink_core       correlated Gaussian kink from a variance and lever-arm moments
    group_tail      single-scattering tail of kink groups (nuclear per material with its form factor, and electrons)
    slab_group      one slab of one material crossed as a single kink group (validation against slab references)
    p_of_t          |p| from kinetic energy with a floor
    replace_rows    column dicts with some rows replaced (fixed material order: reproducible draws)
    KinkedTransport support / sums / split_length / kink_step / exit_scatter over a column callable
"""
import numpy as np

from . import eloss, materials
from . import transport as tr

KINK_MAX = 0.6       # rad: largest space angle of one kink (the projected-angle sum is a small-angle form)
T_FLOOR = 0.5        # MeV: kinetic energy below which a track is stopped (p_of_t floor, kink_step's alive test)


def p_of_t(tk, mass=eloss.MMU, floor=T_FLOOR):
    """|p| [MeV/c] of kinetic energy tk [MeV], tk floored at `floor`."""
    tk = np.maximum(tk, floor)
    return np.sqrt((tk + mass) ** 2 - mass ** 2)


def kink_core(rng, V, w1, w2):
    """Correlated kink (dth [n, 2], dy [n, 2], sigma [n]): per plane var(dth) = V, cov(dth, dy) = V w1, var(dy) = V w2,
    with w1, w2 the lever-arm moments of the scattering along the kink (mean distance to the kink end and its second
    moment). Draws z_t then z_y (standard normals [n, 2] each); a device twin with this arithmetic agrees for the same
    normals. transport.msc_sample is the same law in the (e1, e2) form."""
    a = np.sqrt(V)
    b = np.sqrt(np.clip(V * w2 - (V * w1) ** 2 / np.maximum(V, 1e-30), 0, None))
    z_t = rng.standard_normal((len(V), 2))
    z_y = rng.standard_normal((len(V), 2))
    dth = z_t * a[:, None]
    dy = z_t * (V * w1 / np.maximum(a, 1e-30))[:, None] + z_y * b[:, None]
    return dth, dy, a


def group_tail(rng, parts, gk, pm, p_k, a, tail_k=None):
    """Single-scattering tail [G, 2] of kink groups: parts = [(material, path per member row)], gk = group of each row,
    pm = |p| per row, p_k = |p| per group, a = core width per group. Nuclear tails per material with its own form
    factor, then the electron tail (largest deflection m_e / m_mu); threshold from the summed chi_c^2 and the core
    width (transport.tail_threshold, tail_k as there)."""
    ng = len(p_k)
    chic2, che, nuc = np.zeros(ng), np.zeros(ng), []
    for mat, ln in parts:
        x2 = np.bincount(gk, tr.chi_c2(mat, ln, pm, electrons=False), minlength=ng)
        if x2.any():
            nuc.append((mat, x2))
            chic2 += x2
        che += np.bincount(gk, tr.chi_c2_electron(mat, ln, pm), minlength=ng)
    th_min = tr.tail_threshold(chic2 + che, a, tail_k)
    tt = np.zeros((ng, 2))
    for mat, x2 in nuc:
        tt += tr.single_scatter_tail(rng, x2, th_min, tr.theta_nuclear(mat, p_k))
    tt += tr.single_scatter_tail(rng, che, th_min, None, tr.ME_OVER_MMU)
    return tt


def _cap(dth, dy, kink_max):
    th = np.hypot(dth[:, 0], dth[:, 1])
    big = th > kink_max
    if big.any():
        f = (kink_max / th[big])[:, None]
        dth[big] *= f
        dy[big] *= f
    return dth, dy


def slab_group(rng, mat, length_mm, p, tail=True, tail_k=None, mass=eloss.MMU):
    """One slab of `mat` (length_mm at normal incidence, entry |p| p [n]) crossed as one kink group at its exit face:
    sampled loss (transport.slab_loss), Highland on its x/X0 at the exit |p|, the tail, and a point lever arm at the
    slab midpoint (w2 = (L/2)^2, as stepping code treats a lone segment; not the PDG uniform-slab L^2/3). mat: a
    Material. Returns (alive, p_exit, dth [n, 2], dy [n, 2]); stopped tracks keep their sampled kink (alive says which
    stopped). One unsplit group, not a multi-kink slab traversal."""
    n = len(p)
    L = np.full(n, float(length_mm))
    tk = np.sqrt(p ** 2 + mass ** 2) - mass
    lost = tr.slab_loss(rng, mat, np.maximum(p, 1.0), L)
    alive = tk - lost > T_FLOOR
    p_k = p_of_t(tk - lost, mass)
    X = L / eloss.radiation_length_mm(mat)
    V = tr.highland_var_increment(p_k, np.zeros(n), X, mass)
    w1, w2 = 0.5 * L, 0.25 * L ** 2
    dth, dy, a = kink_core(rng, V, w1, w2)
    if tail:
        tt = group_tail(rng, [(mat, L)], np.arange(n), p_k, p_k, a, tail_k)
        dth += tt
        dy += tt * w1[:, None]
    return alive, p_k, dth, dy


def replace_rows(col, mom, ci, cc, cm, nr):
    """For callers' stepping loops: column dicts (col, and moments mom when given) with rows ci replaced by the columns
    cc (moments cm) of their shortened segments. Material order: col's, then new ones in cc's order (loss sampling draws in this order; a set's
    iteration order would change between processes)."""
    out, outm = {}, {}
    for m in list(col) + [k for k in cc if k not in col]:
        v = col[m].copy() if m in col else np.zeros(nr)
        v[ci] = cc[m] if m in cc else 0.0
        out[m] = v
        if mom:
            w = [np.array(x, float, copy=True) for x in mom[m]] if m in mom else [np.zeros(nr) for _ in range(3)]
            for k in range(3):
                w[k][ci] = cm[m][k] if m in cm else 0.0
            outm[m] = tuple(w)
    return out, outm


class KinkedTransport:
    """Kinked straight-line transport through the material of a column callable (see the module docstring).

    column(o, d, seg, moments=...): the material column of segments; material(name) -> Material (default
    materials.get: an unknown name is an error); mass of the track; kink_max: largest space angle of one kink;
    split_probes: equal fractions of a segment that split_length bisects over. A subclass may override _column instead
    of passing column."""

    def __init__(self, column=None, material=materials.get, mass=eloss.MMU, kink_max=KINK_MAX, split_probes=16):
        self.column_fn, self.material, self.mass = column, material, mass
        self.kink_max, self.split_probes = kink_max, split_probes

    def _column(self, o, d, seg, moments):
        return self.column_fn(o, d, seg, moments=moments)

    def support(self, o, d, seg, moments):
        """Non-empty material columns of segments (o, d, seg): ({name: path}, {name: (path, m1, m2)} or {})."""
        col = self._column(o, d, seg, moments)
        if moments:
            mom = {m: v for m, v in col.items() if v[0].any()}
            return {m: v[0] for m, v in mom.items()}, mom
        return {m: c for m, c in col.items() if c.any()}, {}

    def sums(self, col, mom, nr):
        """Per row: solid path, x/X0, and the x/X0-weighted moments int s ds, int s^2 ds."""
        solid, x, m1, m2 = np.zeros(nr), np.zeros(nr), np.zeros(nr), np.zeros(nr)
        for m, c in col.items():
            solid += c
            x0m = eloss.radiation_length_mm(self.material(m))
            x += c / x0m
            if m in mom:
                m1 += mom[m][1] / x0m
                m2 += mom[m][2] / x0m
        return solid, x, m1, m2

    def split_length(self, o, d, seg, target):
        """Shortest of split_probes equal fractions of each segment holding at least `target` x/X0 (so a split
        segment's first kink holds material); the whole segment if none does. Bisection over the fraction index,
        log2(split_probes) column calls."""
        n = self.split_probes
        lo = np.zeros(len(seg), np.int64)
        hi = np.full(len(seg), n, np.int64)
        while np.any(hi - lo > 1):
            act = np.flatnonzero(hi - lo > 1)
            mid = (lo[act] + hi[act]) // 2
            L = seg[act] * mid / n
            x = self.sums(self.support(o[act], d[act], L, False)[0], {}, len(act))[1]
            ok = x >= target[act]
            hi[act[ok]] = mid[ok]
            lo[act[~ok]] = mid[~ok]
        return seg * hi / n

    def kink_step(self, rng, o, d, left, p_in, tk, xcum, kink_xx0, tail=True, tail_k=None):
        """One kink of the material ahead of each row along `left` [mm]: rows with no material ahead (x/X0 <= 1e-6)
        are dropped; the others cross a segment of kink_xx0 x/X0 plus at most one probe (split_length), lose energy per
        material (slab_loss at max(p_in, 1)), and kink at its end: Highland on the cumulative x/X0 (xcum to xcum + X)
        at the mean |p| of the kink, lever arms from the material's own moments, the tail, the space angle capped at
        kink_max; a row that stops (tk - loss <= T_FLOOR) does not kink. tk: entry kinetic energy. Draw order: losses
        (per material, column order), core, tail. Returns a dict: rows (indices kept), seg, solid, X, loss, alive,
        p (exit |p|), dth, dy, end (unkinked segment end), pos, dir (after the kink)."""
        col, _ = self.support(o, d, left, False)
        x_sup = self.sums(col, {}, len(o))[1]
        rows = np.flatnonzero(x_sup > 1e-6)
        if not len(rows):                                   # nothing ahead: no column calls, no draws
            z, z2, z3 = np.zeros(0), np.zeros((0, 2)), np.zeros((0, 3))
            return dict(rows=rows, seg=z, solid=z, X=z, loss=z, alive=np.zeros(0, bool), p=z, dth=z2, dy=z2, end=z3,
                        pos=z3, dir=z3)
        o, d, left, p_in, tk, xcum, x_sup = o[rows], d[rows], left[rows], p_in[rows], tk[rows], xcum[rows], x_sup[rows]
        seg = self.split_length(o, d, left, np.minimum(x_sup, kink_xx0))
        col, mom = self.support(o, d, seg, True)
        solid, X, m1, m2 = self.sums(col, mom, len(rows))
        loss = np.zeros(len(rows))
        for m, c in col.items():
            h = np.flatnonzero(c > 0)
            if len(h):
                loss[h] += tr.slab_loss(rng, self.material(m), np.maximum(p_in[h], 1.0), c[h])
        alive = tk - loss > T_FLOOR
        pk = p_of_t(np.maximum(tk - loss, 0.0), self.mass)
        pm = np.maximum(0.5 * (p_in + pk), 1.0)
        V = tr.highland_var_increment(pm, xcum, xcum + X, self.mass)
        Xs = np.maximum(X, 1e-30)
        w1 = np.clip(seg - m1 / Xs, 0.0, seg)
        w2 = np.clip(seg ** 2 - 2 * seg * m1 / Xs + m2 / Xs, w1 ** 2, seg ** 2)
        dth, dy, a = kink_core(rng, V, w1, w2)
        if tail:
            tt = group_tail(rng, [(self.material(m), c) for m, c in col.items()], np.arange(len(rows)), pm, pm, a,
                            tail_k)
            dth += tt
            dy += tt * w1[:, None]
        dth, dy = _cap(dth, dy, self.kink_max)
        dth[~alive], dy[~alive] = 0.0, 0.0
        end = o + d * seg[:, None]
        pos, dn = tr.kick(end, d, dth, dy)
        return dict(rows=rows, seg=seg, solid=solid, X=X, loss=loss, alive=alive, p=pk, dth=dth, dy=dy, end=end,
                    pos=pos, dir=dn)

    def exit_scatter(self, rng, o, d, p, xcum, length, kink_xx0, tail=True, tail_k=None, max_kinks=64):
        """Material ahead of each track (o, d, |p| p, cumulative x/X0 xcum) over `length` [mm] (per track) crossed as
        kinks of kink_xx0 plus at most one probe (kink_step), up to max_kinks per track; tracks with p <= 1 MeV/c or
        length <= 1 mm do not move. Returns the kinks as a dict of arrays: it (track), end, pos, dir, path (from o),
        p (exit |p|), for the tracks that go on after each kink."""
        n = len(o)
        o, d, p, xc = o.copy(), d.copy(), p.copy(), xcum.copy()
        length = np.broadcast_to(np.asarray(length, float), (n,))
        trav = np.zeros(n)
        out = []
        act = np.flatnonzero((p > 1.0) & (length > 1.0))
        for _ in range(max_kinks):
            if not len(act):
                break
            tk = np.sqrt(p[act] ** 2 + self.mass ** 2) - self.mass
            k = self.kink_step(rng, o[act], d[act], length[act] - trav[act], p[act], tk, xc[act], kink_xx0, tail,
                               tail_k)
            act = act[k["rows"]]
            if not len(act):
                break
            alive = k["alive"]
            out.append({"it": act[alive].copy(), "end": k["end"][alive], "pos": k["pos"][alive],
                        "dir": k["dir"][alive], "path": (trav[act] + k["seg"])[alive], "p": k["p"][alive]})
            o[act], d[act], p[act] = k["pos"], k["dir"], k["p"]
            xc[act] += k["X"]
            trav[act] += k["seg"]
            act = act[alive & (trav[act] < length[act] - 1.0)]
        if not out:
            z3 = np.zeros((0, 3))
            return {"it": np.zeros(0, np.int64), "end": z3, "pos": z3, "dir": z3, "path": np.zeros(0), "p": np.zeros(0)}
        return {k: np.concatenate([q[k] for q in out]) for k in out[0]}
