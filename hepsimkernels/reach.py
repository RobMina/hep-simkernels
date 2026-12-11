"""Will a straight line reach a volume? Exact required margins and entry points of segments against boxes and
axis-aligned solid cylinders, and the range bookkeeping of a muon along a material column (NumPy reference; device
twin reach_jax).

A pre-filter that decides, from the generated primaries alone, which ones can reach a detector needs, per primary
and detector envelope:

* the **required margin** m*: the smallest m for which the segment o + t d, 0 <= t <= t_max, meets the envelope grown
  by m (a box grown by m on every face; a cylinder by m in radius and half length); m* < 0 means the segment passes
  at least |m*| inside. A margin scan is then a threshold on one number per envelope;
* the **entry** parameter t >= 0 into the envelope grown by a given m (inf when the segment misses);
* the **kinetic energy left** at the entry: the material column up to it as a reference-material-equivalent length
  (each material's length scaled by its mean dE/dx relative to the reference at one momentum), and a CSDA range
  table of the reference material (`RangeTable`, with `equivalent_length` for the column).

Box margins are exact (pairwise slab bounds); cylinder margins minimise the convex max(rho(t) - R, |z(t)| - H) by a
ternary search of CYL_ITERATIONS steps over [0, t_max] (converged to about 5e-6 mm at the default t_max, not exact).
Everything computes in the dtype of the inputs (float32 or float64).
"""
import numpy as np

from . import eloss

T_MAX = 1.0e6                    # mm: default longest segment
CYL_ITERATIONS = 64              # ternary-search steps of the cylinder margin (interval T_MAX * (2/3)**64 ~ 5e-6 mm)
EPS_DIR = 1e-12                  # |d_i| at or below this: the segment is parallel to that slab (or to the axis)
TK_TABLE_MIN = 1.0               # MeV: range table start (range linear to zero below, Bethe is not valid there)
TK_TABLE_MAX = 1.0e7             # MeV: range table end
TABLE_POINTS = 4000


# ----------------------------------------------------------------------------------------------- boxes
def box_bounds(o, d, lo, hi):
    """Slab data of a box for segments o + t d [N, 3]: A, B [N, 3] (entry/exit parameters of each slab), U = 1/|d|
    [N, 3] (0 on axes with d = 0, where A = -inf, B = +inf) and G [N] (largest signed distance along those axes)."""
    flat = np.abs(d) <= EPS_DIR
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(flat, 0.0, 1.0 / np.where(flat, 1.0, d))
        t1 = (lo - o) * inv
        t2 = (hi - o) * inv
    A = np.where(flat, -np.inf, np.minimum(t1, t2))
    B = np.where(flat, np.inf, np.maximum(t1, t2))
    U = np.where(flat, 0.0, np.abs(inv))
    G = np.where(flat, np.maximum(lo - o, o - hi), -np.inf).max(1)
    return A, B, U, G


def box_required_margin(o, d, lo, hi, t_max=T_MAX):
    """Smallest m with which the segment o + t d, 0 <= t <= t_max, meets the box [lo - m, hi + m] (exact).

    The slab of axis i holds t in [A_i - m U_i, B_i + m U_i]; with the segment as a fourth interval [0, t_max]
    (U = 0), the intervals share a point iff every lower bound is below every upper bound, so m is the largest
    pairwise threshold (A_i - B_j) / (U_i + U_j), or the signed distance along an axis the line does not cross."""
    dt = np.result_type(o, d)
    lo = np.asarray(lo, dt)
    hi = np.asarray(hi, dt)
    A, B, U, G = box_bounds(o, d, lo, hi)
    n = len(o)
    A = np.concatenate([A, np.zeros((n, 1), dt)], 1)
    B = np.concatenate([B, np.full((n, 1), t_max, dt)], 1)
    U = np.concatenate([U, np.zeros((n, 1), dt)], 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pair = (A[:, :, None] - B[:, None, :]) / (U[:, :, None] + U[:, None, :])
    pair = np.where(np.isnan(pair), -np.inf, pair)
    return np.maximum(pair.max((1, 2)), G).astype(dt)


def box_entry(o, d, lo, hi, m, t_max=T_MAX):
    """Entry parameter t >= 0 of the segment into the box grown by m (one margin, or one per segment; inf when it
    misses)."""
    dt = np.result_type(o, d)
    A, B, U, G = box_bounds(o, d, np.asarray(lo, dt), np.asarray(hi, dt))
    m = np.asarray(m, dt)
    mm = m[:, None] if m.ndim else m
    low = np.maximum((A - mm * U).max(1), 0)
    high = np.minimum((B + mm * U).min(1), t_max)
    return np.where((low <= high) & (G <= m), low, np.inf).astype(dt)


# ----------------------------------------------------------------------------------------------- cylinders
def cylinder_frame(o, d, center, axis):
    """(w_T [N, 2], d_T [N, 2], w_a [N], d_a [N]): the segment relative to the centre, split into the two transverse
    components and the component along the global axis `axis` (0, 1 or 2)."""
    dt = np.result_type(o, d)
    c = np.asarray(center, dt)
    tr = [k for k in range(3) if k != axis]
    w = o - c
    return w[:, tr], d[:, tr], w[:, axis], d[:, axis]


def cylinder_required_margin(o, d, center, axis, radius, half, t_max=T_MAX):
    """Smallest m with which the segment meets the solid cylinder (centre, global `axis`, radius, half length) grown
    by m (radius + m, half length + m): min over t in [0, t_max] of max(rho(t) - R, |z(t)| - H), a convex function,
    by ternary search."""
    dt = np.result_type(o, d)
    wT, dT, wa, da = cylinder_frame(o, d, center, axis)
    R, H = dt.type(radius), dt.type(half)

    def f(t):
        q = wT + t[:, None] * dT
        return np.maximum(np.sqrt((q * q).sum(1)) - R, np.abs(wa + t * da) - H)

    a = np.zeros(len(o), dt)
    b = np.full(len(o), t_max, dt)
    for _ in range(CYL_ITERATIONS):
        m1 = a + (b - a) / 3
        m2 = b - (b - a) / 3
        left = f(m1) <= f(m2)
        b = np.where(left, m2, b)
        a = np.where(left, a, m1)
    return np.minimum(f(0.5 * (a + b)), np.minimum(f(np.zeros_like(a)), f(np.full_like(a, t_max)))).astype(dt)


def cylinder_entry(o, d, center, axis, radius, half, m, t_max=T_MAX):
    """Entry parameter t >= 0 into the cylinder grown by m (inf when it misses, also when m shrinks the radius or the
    half length below zero). The radial interval is taken around the transverse point of closest approach (no
    cancellation for distant start points)."""
    dt = np.result_type(o, d)
    wT, dT, wa, da = cylinder_frame(o, d, center, axis)
    m = np.asarray(m, dt)
    R, H = dt.type(radius) + m, dt.type(half) + m
    aa = (dT * dT).sum(1)
    flat = aa <= EPS_DIR ** 2
    t0 = np.where(flat, 0, -(wT * dT).sum(1) / np.where(flat, 1, aa))
    q = wT + t0[:, None] * dT
    D2 = (q * q).sum(1)
    with np.errstate(invalid="ignore"):
        half_w = np.sqrt(np.maximum(R * R - D2, 0) / np.where(flat, 1, aa))
    r_lo = np.where(flat, -np.inf, t0 - half_w)
    r_hi = np.where(flat, np.inf, t0 + half_w)
    r_ok = (R >= 0) & (D2 <= R * R)
    zflat = np.abs(da) <= EPS_DIR
    with np.errstate(divide="ignore", invalid="ignore"):
        z1 = (-H - wa) / np.where(zflat, 1, da)
        z2 = (H - wa) / np.where(zflat, 1, da)
    z_lo = np.where(zflat, -np.inf, np.minimum(z1, z2))
    z_hi = np.where(zflat, np.inf, np.maximum(z1, z2))
    z_ok = (H >= 0) & (~zflat | (np.abs(wa) <= H))
    low = np.maximum(np.maximum(r_lo, z_lo), 0)
    high = np.minimum(np.minimum(r_hi, z_hi), t_max)
    return np.where(r_ok & z_ok & (low <= high), low, np.inf).astype(dt)


def cylinder_bounds(center, axis, radius, half):
    """(lo, hi) [3]: the axis-aligned bounding box of a solid cylinder along global `axis`."""
    c = np.asarray(center, float)
    h = np.full(3, float(radius))
    h[axis] = float(half)
    return c - h, c + h


def cylinder_required_margin_bounded(o, d, center, axis, radius, half, exact_up_to, t_max=T_MAX):
    """cylinder_required_margin where the bounding-box margin (a lower bound: the grown cylinder lies inside its grown
    bounding box) is at most `exact_up_to`; the box margin elsewhere. Saves the ternary search for segments far from
    the cylinder; margins above exact_up_to are then lower bounds only."""
    lo, hi = cylinder_bounds(center, axis, radius, half)
    m = box_required_margin(o, d, lo, hi, t_max)
    near = m <= exact_up_to
    if near.any():
        m[near] = cylinder_required_margin(o[near], d[near], center, axis, radius, half, t_max)
    return m


# ----------------------------------------------------------------------------------------------- range
class RangeTable:
    """CSDA range of a muon in a reference material from the full mean ionisation dE/dx (eloss.dedx_restricted with
    no delta cut) on a kinetic-energy grid [TK_TABLE_MIN, TK_TABLE_MAX] (linear to zero below), and the
    reference-equivalent length of a material column: each material's length scaled by dE/dx(p_ref) / dE/dx_ref(p_ref).
    Radiative losses (bremsstrahlung, pair production, photonuclear) are not included: they become comparable to
    ionisation only at hundreds of GeV, where the table overestimates the range.

    scale(name): a material registered in hepsimkernels.materials is scaled by its own dE/dx; one without constants
    by its density relative to the reference (`densities`, g/cm3: dE/dx per g/cm2 varies by about 10 % between
    concrete and iron), or counts as the reference when its density is unknown too; either way it is recorded in
    `unknown`, which the caller should check (an unknown material is a silent approximation otherwise)."""

    def __init__(self, ref, p_ref=500.0, n=TABLE_POINTS, densities=None, materials=None):
        from . import materials as materials_mod
        self.ref = ref
        self.by_name = materials_mod.BY_NAME if materials is None else materials
        self.densities = dict(densities or {})
        tk = np.geomspace(TK_TABLE_MIN, TK_TABLE_MAX, n)
        p = np.sqrt((tk + eloss.MMU) ** 2 - eloss.MMU ** 2)
        inv = 1.0 / eloss.dedx_restricted(ref, p, 1e9)
        r = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(tk))])
        self.tk = np.concatenate([[0.0], tk])
        self.r = np.concatenate([[0.0], r + TK_TABLE_MIN * inv[0]])   # linear to zero below the table start
        self.p_ref = p_ref
        self._ref_dedx = float(eloss.dedx_restricted(ref, np.array([p_ref]), 1e9)[0])
        self._scale = {}
        self.unknown = set()

    def scale(self, name):
        """Reference-equivalent length per unit length of the named material."""
        if name not in self._scale:
            mat = self.by_name.get(name)
            if mat is None:
                self.unknown.add(name)
                rho = self.densities.get(name)
                self._scale[name] = rho / self.ref.rho if rho is not None else 1.0
            else:
                self._scale[name] = float(eloss.dedx_restricted(mat, np.array([self.p_ref]), 1e9)[0]) / self._ref_dedx
        return self._scale[name]

    def scales(self, names):
        """[len(names)] scale of each name (for the device twin's per-material column)."""
        return np.array([self.scale(n) for n in names], float)

    def range_of(self, tk):
        return np.interp(tk, self.tk, self.r)

    def ke_after(self, tk, length_eq):
        """Kinetic energy after a reference-equivalent length; -1 when the muon ranges out before."""
        left = self.range_of(tk) - length_eq
        return np.where(left > 0, np.interp(np.maximum(left, 0), self.r, self.tk), -1.0)


def equivalent_length(lengths, scales, t, air_scale):
    """Reference-equivalent length [N] of paths of total length t [N] with per-material lengths [N, M] (scales [M],
    RangeTable.scales) and the rest of the path (t minus the material lengths, at least 0) at air_scale; the
    per-material sums run in material order (reach_jax.equivalent_length is the same arithmetic)."""
    lengths = np.asarray(lengths)
    solid = np.zeros(lengths.shape[0], lengths.dtype)
    eq = np.zeros(lengths.shape[0], lengths.dtype)
    for j in range(lengths.shape[1]):
        solid = solid + lengths[:, j]
        eq = eq + scales[j] * lengths[:, j]
    return eq + air_scale * np.clip(t - solid, 0, None)
