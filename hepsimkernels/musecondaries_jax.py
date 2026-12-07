"""JAX twin of musecondaries: rates and sampling of a muon's hard secondaries in fixed-shape lanes, float32 or float64.

Same distributions as the NumPy reference (which follows the Geant4 algorithms draw for draw); the draws differ:
  * rates above the cut: per-material tables of the reference's cross sections on a kinetic-energy grid
    (NODES_PER_DECADE per decade, exact nodes at the brems and pair thresholds, an exact node at the delta onset
    Tmax = cut and ONSET_NODES_PER_DECADE nodes over the factor ONSET_SPAN above it), linear in ln T; the delta rate
    is stored divided by 1 - cut / Tmax (it rises from zero with that factor) and multiplied back per lane; the pair
    rate is the reference's pair_rate_per_mm (by default with Geant4's lambda-table factor, which rises from zero at
    the pair threshold: PAIR_ONSET_NODES_PER_DECADE extra nodes over the factor PAIR_ONSET_SPAN above it);
  * delta energy: the inverse of the closed-form CDF of f(T) / T^2 (f = 1 - beta^2 T / Tmax + T^2 / 2E^2) by
    bisection in ln T, then the radiative factor by rejection against the model's majorant (acceptance above 0.95,
    DELTA_ROUNDS rounds);
  * brems photon energy: the element from the interpolated partial rates, then the inverse CDF of dsigma / deps
    above the cut at an energy node chosen with the interpolation weight (as muradiative_jax), stored as the fraction
    s = ln(eps / cut) / ln(T / cut) so a lane between nodes stays inside [cut, T];
  * pair energy: Geant4's own sampling tables and FindScaledEnergy (bisection in place of the binary search, the
    model's 10-draw loop as 10 fixed rounds);
  * Michel electron: the antineutrino fraction from Beta(2, 2) (the median of three uniforms: the density x (1 - x)
    of the model's inner loop), the outer acceptance x >= 1 - Ee in MICHEL_ROUNDS rounds.
Every function computes in the dtype of its kinetic-energy (or momentum) argument; keys are jax.random keys, one per
call (lanes are drawn together).
"""
from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from .eloss import ME, MMU
from . import musecondaries as S
from . import muradiative as R
from . import precision as dprec

jax.config.update("jax_enable_x64", True)

NODES_PER_DECADE = 128          # linear in ln T: interpolation error below 1e-3 of the rate (h^2 / 8 scaling)
T_LO, T_HI = 1.0, 1.0e8          # kinetic-energy grid [MeV]
N_U = 257                        # brems quantiles per node
ONSET_NODES_PER_DECADE = 512     # extra nodes above the delta onset (rate rises from zero there)
ONSET_SPAN = 4.0
PAIR_ONSET_NODES_PER_DECADE = 512  # extra nodes above the pair threshold (Geant4's table rises from zero there)
PAIR_ONSET_SPAN = 1.4              # to beyond the table's first bin (0.85-1.19 GeV)
DELTA_BISECT = 60
DELTA_ROUNDS = 16
MICHEL_ROUNDS = 48
PROCESSES = ("delta", "brems", "pair")


class SecTable(NamedTuple):
    lnT: object        # [nT] ln kinetic energy of the nodes
    rate: object       # [nmat, 3, nT] secondaries above the cut per mm: delta / delta_open(T), brems, pair
    ne: object         # [nmat] electrons per mm3
    br_cum: object     # [nmat, nel, nT] cumulative element shares of the brems rate (last = 1 where the rate is > 0)
    br_s: object       # [nZA, nT, N_U] brems inverse CDF as s = ln(eps / cut) / ln(T / cut), per distinct (Z, A)
    br_el: object      # [nmat, nel] row of br_s of each element (0: padding)
    pr_cum: object     # [nmat, nel, nT] cumulative element shares of the pair rate
    el_z: object       # [nmat, nel] Z of each element (0: padding)
    pv: object         # [5, nE, nX] Geant4 pair tables (PairTables.v)
    px: object         # [nX] scaled-energy nodes
    py: object         # [nE] ln kinetic energy rows
    pymin: float
    cut: float         # secondary-energy cut [MeV] (delta and photon kinetic energy, pair energy)
    mass: float


def delta_onset(cut, mass=MMU):
    """Kinetic energy at which the delta Tmax reaches the cut (no delta above the cut below it)."""
    lo, hi = 1e-3, 1e9
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if S.delta_tmax(mid, mass) < cut else (lo, mid)
    return hi


def _grid(cut, mass):
    n = int(round(NODES_PER_DECADE * np.log10(T_HI / T_LO)))
    t = np.geomspace(T_LO, T_HI, n + 1)
    td = delta_onset(cut, mass)
    onset = td * np.geomspace(1.0, ONSET_SPAN, int(round(ONSET_NODES_PER_DECADE * np.log10(ONSET_SPAN))) + 1)
    extra = [S.BREMS_TK_MIN, S.BREMS_TK_MIN * (1 + 1e-9), S.PAIR_TK_MIN, S.PAIR_TK_MIN * (1 + 1e-9)]
    pair_on = S.PAIR_TK_MIN * np.geomspace(
        1.0, PAIR_ONSET_SPAN, int(round(PAIR_ONSET_NODES_PER_DECADE * np.log10(PAIR_ONSET_SPAN))) + 1)[1:]
    g = np.unique(np.concatenate([t, onset, extra, pair_on]))
    return g[(g >= T_LO) & (g <= T_HI)]


def _brems_quantiles(Z, A, tk, cut, mass, n_eps=600):
    """s quantiles [N_U] of the brems photon energy above cut at kinetic energy tk (exact dxs)."""
    if tk <= S.BREMS_TK_MIN or cut >= tk:
        return np.linspace(0.0, 1.0, N_U)
    s = np.linspace(0.0, 1.0, n_eps)
    eps = cut * (tk / cut) ** s
    f = eps * R.brems_dxs(np.full(eps.shape, tk + mass), eps, Z, A, mass)      # dsigma / d ln eps
    c = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(s))])
    if c[-1] <= 0:
        return np.linspace(0.0, 1.0, N_U)
    return np.interp(np.linspace(0.0, 1.0, N_U) * c[-1], c, s)


def table(mats, cut, mass=MMU, pair_xs="table", pair_table_cut=S.PAIR_MIN_ENERGY):
    """SecTable of the materials (stacked in this order; lanes index them by `mat`) for secondaries above cut.
    pair_xs and pair_table_cut: as xs and table_cut of musecondaries.pair_rate_per_mm (Geant4's lambda table by
    default, or "model")."""
    t = _grid(cut, mass)
    atoms = [S._atoms(m) for m in mats]
    nel = max(len(a) for a in atoms)
    nm, nt = len(mats), t.size
    rate = np.zeros((nm, 3, nt))
    br_cum = np.ones((nm, nel, nt))
    pr_cum = np.ones((nm, nel, nt))
    za = sorted({(Z, A) for at in atoms for Z, A, n in at})         # the quantiles depend on the element only
    br_s = np.stack([[_brems_quantiles(Z, A, tk, cut, mass) for tk in t] for Z, A in za])
    br_el = np.zeros((nm, nel), np.int32)
    el_z = np.zeros((nm, nel))
    for i, (m, at) in enumerate(zip(mats, atoms)):
        rate[i, 0] = _delta_reduced(S.delta_rate_per_mm(m, t, cut, mass), delta_open_np(t, cut, mass))
        pb = np.stack([n * S.brems_xs_atom(t, Z, A, cut, mass) for Z, A, n in at])
        pp = np.stack([n * S.pair_xs_atom(t, Z, cut, mass) for Z, A, n in at])
        rate[i, 1] = pb.sum(0)
        rate[i, 2] = S.pair_rate_per_mm(m, t, cut, mass, xs=pair_xs, table_cut=pair_table_cut)
        for j, (Z, A, n) in enumerate(at):
            el_z[i, j] = Z
            br_el[i, j] = za.index((Z, A))
        for src, dst in ((pb, br_cum), (pp, pr_cum)):
            tot = src.sum(0)
            c = np.cumsum(src, 0) / np.where(tot > 0, tot, 1.0)
            dst[i, :len(at)] = np.where(tot > 0, c, 1.0)
    pt = S.pair_tables(mass)
    return SecTable(jnp.asarray(np.log(t)), jnp.asarray(rate), jnp.asarray([m.electron_density_per_mm3 for m in mats]),
                    jnp.asarray(br_cum), jnp.asarray(br_s), jnp.asarray(br_el), jnp.asarray(pr_cum), jnp.asarray(el_z),
                    jnp.asarray(pt.v), jnp.asarray(pt.x), jnp.asarray(pt.ylog), float(pt.ymin), float(cut),
                    float(mass))


def _node(tab, tkin):
    lnT = tab.lnT.astype(tkin.dtype)
    x = jnp.log(jnp.clip(tkin, jnp.exp(lnT[0]), jnp.exp(lnT[-1])))
    j = jnp.clip(jnp.searchsorted(lnT, x) - 1, 0, lnT.shape[0] - 2)
    w = (x - lnT[j]) / (lnT[j + 1] - lnT[j])
    return j, w


def delta_open_np(tkin, cut, mass=MMU):
    """1 - cut / Tmax, clipped at 0: the delta rate vanishes with it at the onset."""
    return np.clip(1.0 - cut / S.delta_tmax(tkin, mass), 0.0, None)


def delta_open(tkin, cut, mass=MMU):
    """Device twin of delta_open_np, in the dtype of tkin."""
    tau = tkin / mass
    ratio = ME / mass
    tmax = 2.0 * ME * tau * (tau + 2.0) / (1.0 + 2.0 * (tau + 1.0) * ratio + ratio * ratio)
    return jnp.clip(1.0 - cut / tmax, 0.0, None)


def _delta_reduced(rate, w):
    """rate / w, smooth through the onset (the rate rises as w, plus w^2 for beta -> 1); nodes at or below the onset
    take the first open node's value."""
    out = np.zeros_like(rate)
    open_ = w > 1e-12
    out[open_] = rate[open_] / w[open_]
    if open_.any():
        out[~open_] = out[np.argmax(open_)]
    return out


def rates(tab, tkin, mat):
    """[n, 3] secondaries above the table's cut per mm (delta, brems, pair) for kinetic energies tkin [n] in the
    materials mat [n]; zero below each model's threshold."""
    dt = tkin.dtype
    j, w = _node(tab, tkin)
    r = tab.rate.astype(dt)
    p = jnp.arange(3)[None, :]
    lo = r[mat[:, None], p, j[:, None]]                      # [n, 3]
    hi = r[mat[:, None], p, (j + 1)[:, None]]
    out = (1 - w)[:, None] * lo + w[:, None] * hi
    on = jnp.stack([jnp.ones_like(tkin, bool), tkin > S.BREMS_TK_MIN, tkin > S.PAIR_TK_MIN], -1)
    out = out.at[:, 0].multiply(delta_open(tkin, tab.cut, tab.mass))
    return jnp.where(on, jnp.maximum(out, 0.0), 0.0)


# --- kinematics ---------------------------------------------------------------------------------------------------

def _mephi_theta(u, tkin, e_sec, mass):
    gam = 1.0 + tkin / mass
    rmax = gam * (0.5 * np.pi) * jnp.minimum(1.0, gam * mass / e_sec - 1.0)
    rmax2 = rmax * rmax
    x = u * rmax2 / (1.0 + rmax2)
    return jnp.sqrt(x / (1.0 - x)) / gam


def mephi_cost(u, tkin, e_sec, mass=MMU):
    """G4ModifiedMephi::SampleCosTheta."""
    return jnp.cos(_mephi_theta(u, tkin, e_sec, mass))


def mephi_omc(u, tkin, e_sec, mass=MMU):
    """1 - cos of the same angle (same u), as 2 sin^2(theta / 2): it keeps angles far below sqrt(2 eps) of the float
    (3.5e-4 rad in float32), where cos rounds to 1."""
    s = jnp.sin(0.5 * _mephi_theta(u, tkin, e_sec, mass))
    return 2.0 * s * s


def rotate_uz(u, local):
    """CLHEP Hep3Vector::rotateUz for [n, 3] arrays."""
    u1, u2, u3 = u[:, 0], u[:, 1], u[:, 2]
    x, y, z = local[:, 0], local[:, 1], local[:, 2]
    up = u1 * u1 + u2 * u2
    big = up > 0
    sup = jnp.sqrt(jnp.where(big, up, 1.0))
    flip = u3 < 0
    rx = jnp.where(big, (u1 * u3 * x - u2 * y) / sup + u1 * z, jnp.where(flip, -x, x))
    ry = jnp.where(big, (u2 * u3 * x + u1 * y) / sup + u2 * z, y)
    rz = jnp.where(big, -sup * x + u3 * z, jnp.where(flip, -z, z))
    return jnp.stack([rx, ry, rz], -1)


def direction(cost, phi, u, omc=None):
    """Unit vectors at polar angle acos(cost), azimuth phi about the unit vectors u [n, 3]. With omc (1 - cos of the
    angle) the sine comes from it, exact at small angles in float32 (cost is then not used)."""
    if omc is None:
        sint = jnp.sqrt(jnp.clip((1.0 - cost) * (1.0 + cost), 0.0, None))
    else:
        sint = jnp.sqrt(jnp.clip(omc * (2.0 - omc), 0.0, None))
        cost = 1.0 - omc
    return rotate_uz(u, jnp.stack([sint * jnp.cos(phi), sint * jnp.sin(phi), cost], -1))


# --- delta rays ---------------------------------------------------------------------------------------------------

def sample_delta(key, tkin, cut, mass=MMU, with_omc=False):
    """(kinetic energy, cos angle to the muon) of a delta above cut for each lane; (0, 1) where cut >= Tmax. With
    with_omc, also 1 - cos of the angle (third element; 0 where cut >= Tmax), free of the cancellation in 1 - cos."""
    dt = tkin.dtype
    tiny = dprec.tiny_of(dt)
    tau = tkin / mass
    ratio = ME / mass
    tmax = 2.0 * ME * tau * (tau + 2.0) / (1.0 + 2.0 * (tau + 1.0) * ratio + ratio * ratio)
    live = cut < tmax
    lo = jnp.where(live, cut, 1.0)
    hi = jnp.where(live, tmax, 2.0)
    tot = tkin + mass
    e2 = tot * tot
    beta2 = tkin * (tkin + 2.0 * mass) / e2

    def cdf(t):                                              # integral of f / T^2 from lo
        return 1.0 / lo - 1.0 / t - beta2 / hi * jnp.log(t / lo) + 0.5 * (t - lo) / e2

    total = cdf(hi)
    radc = (tmax > S.DELTA_RAD_TMIN) & (tkin > S.DELTA_RAD_TKIN)
    grej = 1.0 + jnp.where(radc, S.ALPHAPRIME * jnp.log(2.0 * tot / mass) ** 2, 0.0)

    def draw(k):
        target = jax.random.uniform(k, tkin.shape, dtype=dt) * total
        a, b = jnp.log(lo), jnp.log(hi)

        def step(_, ab):
            a, b = ab
            m = 0.5 * (a + b)
            below = cdf(jnp.exp(m)) < target
            return jnp.where(below, m, a), jnp.where(below, b, m)

        a, b = lax.fori_loop(0, DELTA_BISECT, step, (a, b))
        return jnp.exp(0.5 * (a + b))

    def radf(t):
        a1 = jnp.log(1.0 + 2.0 * t / ME)
        a3 = jnp.log(jnp.maximum(4.0 * tot * (tot - t) / (mass * mass), tiny))
        return jnp.where(radc & (t > S.DELTA_RAD_TMIN), 1.0 + S.ALPHAPRIME * a1 * (a3 - a1), 1.0)

    def body(i, carry):
        t, done = carry
        kd, ka = jax.random.split(jax.random.fold_in(key, i))
        c = draw(kd)
        ok = grej * jax.random.uniform(ka, tkin.shape, dtype=dt) <= radf(c)
        take = ok & ~done
        return jnp.where(take, c, t), done | ok

    t0 = draw(jax.random.fold_in(key, DELTA_ROUNDS + 1))
    t, _ = lax.fori_loop(0, DELTA_ROUNDS, body, (t0, ~radc))
    t = jnp.where(radc, t, t0)
    pmu = jnp.sqrt(tkin * (tkin + 2.0 * mass))
    pd = jnp.sqrt(t * (t + 2.0 * ME))
    cost = jnp.minimum(t * (tot + ME) / jnp.where(live, pd * pmu, 1.0), 1.0)
    if not with_omc:
        return jnp.where(live, t, 0.0), jnp.where(live, cost, 1.0)
    return jnp.where(live, t, 0.0), jnp.where(live, cost, 1.0), jnp.where(live, delta_omc(t, tkin, mass), 0.0)


def delta_omc(t, tkin, mass=MMU):
    """1 - cos of the kinematic delta angle, cos = T (E + me) / (p_delta p_mu), written without the cancellation:
    (a^2 - b^2) / (a (a + b)) with a = p_delta p_mu, b = T (E + me) and a^2 - b^2 = T [2 me (p_mu^2 - T E) -
    T (M^2 + me^2)]."""
    tot = tkin + mass
    p2 = tkin * (tkin + 2.0 * mass)
    a = jnp.sqrt(t * (t + 2.0 * ME)) * jnp.sqrt(p2)
    b = t * (tot + ME)
    num = t * (2.0 * ME * (p2 - t * tot) - t * (mass * mass + ME * ME))
    den = a * (a + b)
    return jnp.clip(num / jnp.where(den > 0, den, 1.0), 0.0, 2.0)


# --- bremsstrahlung -----------------------------------------------------------------------------------------------

def _pick_element(u, cum, j, w, mat):
    """Element index per lane from the cumulative shares [nmat, nel, nT] interpolated at the lane's node."""
    e = jnp.arange(cum.shape[1])[None, :]
    lo = cum[mat[:, None], e, j[:, None]]                    # [n, nel]
    hi = cum[mat[:, None], e, (j + 1)[:, None]]
    cc = (1 - w)[:, None] * lo + w[:, None] * hi
    return jnp.minimum(jnp.sum(u[:, None] > cc, -1), cum.shape[1] - 1)


def sample_brems(key, tab, tkin, mat, with_omc=False):
    """(photon energy, cos angle to the muon, Z) of a brems photon above the table's cut; (0, 1, 0) below the
    model's threshold or where cut >= tkin. With with_omc, also 1 - cos of the angle (fourth element)."""
    dt = tkin.dtype
    cut = tab.cut
    live = (tkin > S.BREMS_TK_MIN) & (tkin > cut)
    j, w = _node(tab, tkin)
    ke, kn, kq, ka = jax.random.split(key, 4)
    n = tkin.shape[0]
    iel = _pick_element(jax.random.uniform(ke, (n,), dtype=dt), tab.br_cum.astype(dt), j, w, mat)
    node = j + (jax.random.uniform(kn, (n,), dtype=dt) < w)
    uq = jax.random.uniform(kq, (n,), dtype=dt) * (N_U - 1)
    k = jnp.minimum(jnp.floor(uq).astype(jnp.int32), N_U - 2)
    f = uq - k
    e = tab.br_el[mat, iel]                                   # gather, then cast: no copy of the whole table
    s = (1 - f) * tab.br_s[e, node, k].astype(dt) + f * tab.br_s[e, node, k + 1].astype(dt)
    tk = jnp.where(live, tkin, 2.0 * cut)
    eps = cut * jnp.exp(s * jnp.log(tk / cut))
    ua = jax.random.uniform(ka, (n,), dtype=dt)
    cost = mephi_cost(ua, tk, eps, tab.mass)
    z = tab.el_z[mat, iel].astype(dt)
    out = (jnp.where(live, eps, 0.0), jnp.where(live, cost, 1.0), jnp.where(live, z, 0.0))
    return out + (jnp.where(live, mephi_omc(ua, tk, eps, tab.mass), 0.0),) if with_omc else out


# --- pair production ----------------------------------------------------------------------------------------------

_PZ = np.array(S.PAIR_Z, float)


def _table_pair(z):
    """PairTables.table_pair for per-lane Z (array)."""
    zi = jnp.round(z)
    iz2 = jnp.sum(zi[:, None] > jnp.asarray(_PZ)[None, :], -1)            # first table with Z <= ZDAT
    exact = jnp.any(zi[:, None] == jnp.asarray(_PZ)[None, :], -1)
    iz2 = jnp.minimum(iz2, len(_PZ) - 1)
    iz1 = jnp.where(exact, iz2, jnp.maximum(iz2 - 1, 0))
    past = zi > _PZ[-1]
    to_last = (iz1 == 0) | past
    last = len(_PZ) - 1
    return jnp.where(to_last, last, iz1), jnp.where(to_last, last, iz2)


def _bin(nodes, z):
    return jnp.clip(jnp.searchsorted(nodes, z, side="left") - 1, 0, nodes.shape[0] - 2)


def _value(pv, px, py, iz, xx, yy):
    x = jnp.clip(xx, px[0], px[-1])
    y = jnp.clip(yy, py[0], py[-1])
    ix, iy = _bin(px, x), _bin(py, y)
    x1, x2, y1, y2 = px[ix], px[ix + 1], py[iy], py[iy + 1]
    v11, v12 = pv[iz, iy, ix], pv[iz, iy, ix + 1]
    v21, v22 = pv[iz, iy + 1, ix], pv[iz, iy + 1, ix + 1]
    return ((y2 - y) * (v11 * (x2 - x) + v12 * (x - x1)) + (y - y1) * (v21 * (x2 - x) + v22 * (x - x1))) / \
        ((x2 - x1) * (y2 - y1))


def _interp_x(pv, px, iz, iy, rand):
    """InterpolateLinearX on the row (iz, iy) of each lane: lower bound of rand * last by bisection."""
    nx = px.shape[0]
    y = rand * pv[iz, iy, nx - 1]

    def step(_, ab):
        a, b = ab                                            # v[a] < y <= v[b] invariant (a may be 0)
        m = (a + b) // 2
        up = pv[iz, iy, m] < y
        return jnp.where(up, m, a), jnp.where(up, b, m)

    a0 = jnp.zeros_like(iz)
    b0 = jnp.full_like(iz, nx - 1)
    a, b = lax.fori_loop(0, int(np.ceil(np.log2(nx))) + 1, step, (a0, b0))
    n3 = jnp.clip(b, 1, nx - 1)
    n1 = n3 - 1
    v1, v3 = pv[iz, iy, n1], pv[iz, iy, n3]
    d = v3 - v1
    return px[n1] + jnp.where(d > 0, (y - v1) * (px[n3] - px[n1]) / jnp.where(d > 0, d, 1.0), 0.0)


def _find_scaled_energy(pv, px, py, iz, rand, logt, yymin, yymax):
    pmin = _value(pv, px, py, iz, yymin, logt)
    pmax = _value(pv, px, py, iz, yymax, logt)
    p0 = _value(pv, px, py, iz, jnp.zeros_like(logt), logt)
    r = (pmin + rand * (pmax - pmin)) / p0
    y = jnp.clip(logt, py[0], py[-1])
    iy = _bin(py, y)
    x1 = _interp_x(pv, px, iz, iy, r)
    x2 = _interp_x(pv, px, iz, iy + 1, r)
    d = py[iy + 1] - py[iy]
    return x1 + (x2 - x1) * (y - py[iy]) / d


def sample_pair_energy(key, tab, tkin, z):
    """Pair energy above the table's cut on element z per lane (Geant4's tables, the 10-draw loop); 0 if none."""
    dt = tkin.dtype
    pv, px, py = tab.pv.astype(dt), tab.px.astype(dt), tab.py.astype(dt)
    mass = tab.mass
    maxe = tkin + mass * (1.0 - 0.75 * S.SQRTE * jnp.round(z) ** (1.0 / 3.0))
    mine = jnp.maximum(tab.cut, S.PAIR_MIN_ENERGY)
    live = (mine < maxe) & (tkin > S.PAIR_TK_MIN) & (z > 0)
    tk = jnp.where(live, tkin, 2.0 * S.PAIR_TK_MIN)
    maxe_ = jnp.where(live, maxe, 2.0 * mine)
    coeff = jnp.log(S.PAIR_MIN_ENERGY / tk) / tab.pymin
    yymin = jnp.log(mine / tk) / coeff
    yymax = jnp.log(maxe_ / tk) / coeff
    logt = jnp.log(tk)
    iz1, iz2 = _table_pair(jnp.where(z > 0, z, 13.0))
    lz1 = jnp.log(jnp.asarray(_PZ, dt)[iz1])
    lz2 = jnp.log(jnp.asarray(_PZ, dt)[iz2])
    lz = jnp.log(jnp.maximum(jnp.round(z), 1.0))
    mix = jnp.where(iz1 != iz2, (lz - lz1) / jnp.where(iz1 != iz2, lz2 - lz1, 1.0), 0.0)

    def body(i, carry):
        e, done = carry
        r = jax.random.uniform(jax.random.fold_in(key, i), tkin.shape, dtype=dt)
        x = _find_scaled_energy(pv, px, py, iz1, r, logt, yymin, yymax)
        x2 = _find_scaled_energy(pv, px, py, iz2, r, logt, yymin, yymax)
        x = x + (x2 - x) * mix
        c = tk * jnp.exp(x * coeff)
        e = jnp.where(done, e, c)
        return e, done | ((c >= mine) & (c <= maxe_))

    e, _ = lax.fori_loop(0, 10, body, (jnp.zeros_like(tkin), jnp.zeros(tkin.shape, bool)))
    return jnp.where(live, e, 0.0)


def sample_pair(key, tab, tkin, mat):
    """dict(ke_minus, ke_plus, cos_minus, cos_plus, omc_minus, omc_plus, phi, Z) of a pair above the table's cut (the
    positron at azimuth phi + pi; omc = 1 - cos, exact at small angles); zero energies where no pair is allowed."""
    dt = tkin.dtype
    n = tkin.shape[0]
    j, w = _node(tab, tkin)
    ke, kp, kr, kf, k1, k2 = jax.random.split(key, 6)
    iel = _pick_element(jax.random.uniform(ke, (n,), dtype=dt), tab.pr_cum.astype(dt), j, w, mat)
    z = tab.el_z[mat, iel].astype(dt)
    z = jnp.where(tkin > S.PAIR_TK_MIN, z, 0.0)
    eps = sample_pair_energy(kp, tab, tkin, z)
    live = eps > 0
    mass = tab.mass
    tot = tkin + mass
    eps_ = jnp.where(live, eps, 2.0 * S.PAIR_MIN_ENERGY)
    rmax = (1.0 - 6.0 * mass * mass / (tot * jnp.maximum(tot - eps_, 1.0))) * jnp.sqrt(1.0 - S.PAIR_MIN_ENERGY / eps_)
    r = rmax * (2.0 * jax.random.uniform(kr, (n,), dtype=dt) - 1.0)
    e_minus = (1.0 - r) * eps_ * 0.5
    e_plus = eps_ - e_minus
    phi = (2.0 * np.pi) * jax.random.uniform(kf, (n,), dtype=dt)
    tk = jnp.where(live, tkin, 2.0 * S.PAIR_TK_MIN)
    u1, u2 = jax.random.uniform(k1, (n,), dtype=dt), jax.random.uniform(k2, (n,), dtype=dt)
    c_minus, c_plus = mephi_cost(u1, tk, eps_, mass), mephi_cost(u2, tk, eps_, mass)
    zf = lambda a, fill=0.0: jnp.where(live, a, fill)
    return dict(ke_minus=zf(jnp.maximum(e_minus - ME, 0.0)), ke_plus=zf(jnp.maximum(e_plus - ME, 0.0)),
                cos_minus=zf(c_minus, 1.0), cos_plus=zf(c_plus, 1.0), omc_minus=zf(mephi_omc(u1, tk, eps_, mass)),
                omc_plus=zf(mephi_omc(u2, tk, eps_, mass)), phi=phi, Z=zf(z))


# --- decay in flight ----------------------------------------------------------------------------------------------

def michel_rest(key, n, dtype, mass=MMU):
    """(kinetic energy, unit direction [n, 3]) of the decay electron in the muon rest frame."""
    emax = mass / 2.0 - ME

    def body(i, carry):
        ee, done = carry
        k = jax.random.fold_in(key, i)
        u = jax.random.uniform(k, (4, n), dtype=dtype)
        x = jnp.median(u[1:], axis=0)                       # Beta(2, 2): density x (1 - x)
        ok = x >= 1.0 - u[0]
        return jnp.where(done, ee, u[0]), done | ok

    ee, _ = lax.fori_loop(0, MICHEL_ROUNDS, body, (jnp.zeros(n, dtype), jnp.zeros(n, bool)))
    kc, kp = jax.random.split(jax.random.fold_in(key, MICHEL_ROUNDS + 1))
    cost = 2.0 * jax.random.uniform(kc, (n,), dtype=dtype) - 1.0
    phi = (2.0 * np.pi) * jax.random.uniform(kp, (n,), dtype=dtype)
    sint = jnp.sqrt(jnp.clip(1.0 - cost * cost, 0.0, None))
    return ee * emax, jnp.stack([sint * jnp.cos(phi), sint * jnp.sin(phi), cost], -1)


def sample_decay(key, p_mu, mass=MMU):
    """Decay electron of muons with momenta p_mu [n, 3] (MeV/c): (kinetic energy, momentum [n, 3]) in the lab."""
    dt = p_mu.dtype
    n = p_mu.shape[0]
    ke, u = michel_rest(key, n, dt, mass)
    pe = jnp.sqrt(ke * (ke + 2.0 * ME))
    emu = jnp.sqrt(jnp.sum(p_mu * p_mu, -1) + mass * mass)
    beta = p_mu / emu[:, None]
    b2 = jnp.sum(beta * beta, -1)
    gam = emu / mass
    p3 = pe[:, None] * u
    e = ke + ME
    bp = jnp.sum(beta * p3, -1)
    g2 = jnp.where(b2 > 0, (gam - 1.0) / jnp.where(b2 > 0, b2, 1.0), 0.0)
    p_lab = p3 + (g2 * bp + gam * e)[:, None] * beta
    e_lab = gam * (e + bp)
    return e_lab - ME, p_lab
