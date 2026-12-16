"""JAX twin of photoelectric: photoelectric absorption as Geant4 11.3.2 standard EM (option 0) makes it
(G4LivermorePhotoElectricModel with G4SauterGavrilaAngularDistribution; fluorescence and Auger off, so the binding
energy is deposited locally), in fixed-shape lanes, float32 or float64.

The same algorithms as the NumPy reference, step for step (see its docstring for the Geant4 source of each):
  * `table` packs the reference's elements (photoelectric.load) into flat device arrays: the fit parameters per
    element, padded to the largest shell count, and every data vector (pe-cs, with spline second derivatives where
    enabled; pe-le-cs; the pe-ss-cs shells) concatenated, with each vector's start and length;
  * `xs_per_atom`, `select_shell`, `select_element` evaluate the fits and vectors per lane; a vector's bin is a
    fixed-iteration binary search for std::lower_bound (the bin np.searchsorted(side="left") gives the reference);
  * `sample` / `sample_from_uniforms` give the final state; the Sauter-Gavrila rejection loop runs until every lane
    has accepted or SG_ROUNDS rounds (explicit uniforms: their round count), a lane still open keeps its last proposal
    and is flagged (`open`). The acceptance per round is at least about 1/3, so the open fraction is below 1e-11.
Every function computes in the dtype of its energy argument and is vmappable; lanes are 1-D (directions [n, 3]).

Float32: the angular sampling is rewritten without cancellations (identities, the same distribution):
1 - beta = 1 / (gamma^2 (1 + beta)) for A = (1 - beta) / beta and 1 / A, gamma - 2 = tau - 1, and the proposal's
denominator (A + 2)^2 - 4 r = 4 (1 - r) + A (A + 4); the result is 1 - cos theta itself, so small angles keep their
precision. In float64 these differ from Geant4's expressions (kept in the reference) by rounding only: a relative
2 eps / (1 - beta) in A, below 1e-10 up to the 100 MeV switch.
"""
from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from . import precision as dprec
from . import photoelectric as P
from .eloss import ME
from . import musecondaries_jax as SJ

jax.config.update("jax_enable_x64", True)
dprec.register(__name__)

SG_ROUNDS = P.SG_ROUNDS
BARN_MM2 = P.BARN_MM2

__all__ = ["PhotTable", "table", "vector_value", "xs_per_atom", "select_shell", "sauter_gavrila_omc", "sample",
           "sample_from_uniforms", "xs_per_volume", "select_element", "SG_ROUNDS"]


class PhotTable(NamedTuple):
    Z: object          # [nel] atomic numbers (int)
    n_shells: object   # [nel] fNShells (int)
    n_used: object     # [nel] fNShellsUsed (int)
    high: object       # [nel, 1 + 7 smax] fParamHigh, zero padded
    low: object        # [nel, 1 + 7 smax] fParamLow, zero padded
    vx: object         # [nv] nodes of every vector, concatenated [MeV]
    vy: object         # [nv] values (sigma E^3, barn MeV^3)
    vd2: object        # [nv] spline second derivatives (0 for linear vectors)
    v_start: object    # [nvec] first node of each vector (int)
    v_count: object    # [nvec] nodes of each vector (int)
    v_spline: object   # [nvec] spline flag
    cs_vec: object     # [nel] vector index of pe-cs
    le_vec: object     # [nel] vector index of pe-le-cs (pe-cs for one-shell elements, never reached there)
    comp_vec: object   # [nel, smax] vector index of each pe-ss-cs component (pe-cs as padding)
    comp_id: object    # [nel, smax] shell index of each component (0 as padding)


def table(elements):
    """PhotTable of the elements (photoelectric.Element, or the {Z: Element} of photoelectric.load), stacked in this
    order: lanes name their element by its position."""
    els = list(elements.values()) if isinstance(elements, dict) else list(elements)
    if not els:
        raise ValueError("no elements")
    smax = max(max(el.n_shells, el.n_used) for el in els)
    nel = len(els)
    high = np.zeros((nel, 1 + 7 * smax))
    low = np.zeros((nel, 1 + 7 * smax))
    vecs = []

    def add(v):
        vecs.append(v)
        return len(vecs) - 1

    cs_vec = np.zeros(nel, np.int64)
    le_vec = np.zeros(nel, np.int64)
    comp_vec = np.zeros((nel, smax), np.int64)
    comp_id = np.zeros((nel, smax), np.int64)
    for i, el in enumerate(els):
        high[i, :el.high.size] = el.high
        low[i, :el.low.size] = el.low
        cs_vec[i] = add(el.cs)
        le_vec[i] = add(el.cs_le) if el.cs_le is not None else cs_vec[i]
        comp_vec[i] = cs_vec[i]
        for j, v in enumerate(el.shells):
            comp_vec[i, j] = add(v)
            comp_id[i, j] = el.shell_ids[j]
    count = np.array([v.x.size for v in vecs], np.int64)
    start = np.concatenate([[0], np.cumsum(count)[:-1]]).astype(np.int64)
    vx = np.concatenate([v.x for v in vecs])
    vy = np.concatenate([v.y for v in vecs])
    vd2 = np.concatenate([v.d2 if v.d2 is not None else np.zeros(v.x.size) for v in vecs])
    spl = np.array([v.d2 is not None for v in vecs])
    i64 = lambda a: jnp.asarray(a, dtype=jnp.int64)                                    # noqa: E731
    return PhotTable(i64([el.Z for el in els]), i64([el.n_shells for el in els]), i64([el.n_used for el in els]),
                     jnp.asarray(high), jnp.asarray(low), jnp.asarray(vx), jnp.asarray(vy), jnp.asarray(vd2),
                     i64(start), i64(count), jnp.asarray(spl, dtype=bool), i64(cs_vec), i64(le_vec), i64(comp_vec),
                     i64(comp_id))


# --- evaluation ------------------------------------------------------------------------------------------------------

def vector_value(tab, v, e):
    """G4PhysicsVector::Value of the vectors v [n] (indices into the table) at energies e [n]."""
    dt = e.dtype
    start = tab.v_start[v]
    count = tab.v_count[v]
    vx = tab.vx
    def halve(_, c):                                                 # lower bound of e in the vector's nodes
        lo, hi = c
        mid = (lo + hi) // 2
        xm = vx[start + jnp.minimum(mid, count - 1)].astype(dt)
        live = lo < hi
        go = live & (xm < e)
        return jnp.where(go, mid + 1, lo), jnp.where(live & ~go, mid, hi)

    # a rolled loop: unrolled, these dependent gathers made XLA's CPU compile run for minutes under JAX >= 0.11
    lo, _ = lax.fori_loop(0, int(np.ceil(np.log2(vx.shape[0] + 1))) + 1, halve, (jnp.zeros_like(count), count))
    i = start + jnp.clip(lo - 1, 0, count - 2)
    x1 = vx[i].astype(dt)
    x2 = vx[i + 1].astype(dt)
    y1 = tab.vy[i].astype(dt)
    dy = tab.vy[i + 1].astype(dt) - y1
    dl = x2 - x1
    b = (e - x1) / jnp.where(dl > 0, dl, 1.0)
    res = y1 + b * dy
    c0 = (2.0 - b) * tab.vd2[i].astype(dt)
    c1 = (1.0 + b) * tab.vd2[i + 1].astype(dt)
    res = jnp.where(tab.v_spline[v], res + (b * (b - 1.0)) * (c0 + c1) * (dl * dl * (1.0 / 6.0)), res)
    first = start
    last = start + count - 1
    return jnp.where(e <= vx[first].astype(dt), tab.vy[first].astype(dt),
                     jnp.where(e >= vx[last].astype(dt), tab.vy[last].astype(dt), res))


def _fit(p, elem, idx, xs):
    """Fit row sum a_1 + x1 a_2 + ... + x5 a_6 with a_1 at p[elem, idx] (idx per lane), as Geant4 writes it."""
    dt = xs[0].dtype
    a = [p[elem, idx + k].astype(dt) for k in range(6)]
    x1, x2, x3, x4, x5 = xs
    return a[0] + x1 * a[1] + x2 * a[2] + x3 * a[3] + x4 * a[4] + x5 * a[5]


def xs_per_atom(tab, eg, elem):
    """ComputeCrossSectionPerAtom [mm2] for photon energies eg [n] on elements elem [n] (table positions)."""
    dt = eg.dtype
    idx = tab.n_shells[elem] * 7 - 5
    hi0 = tab.high[elem, 0].astype(dt)
    lo0 = tab.low[elem, 0].astype(dt)
    k_bind = tab.high[elem, 1].astype(dt)
    e = jnp.maximum(eg, tab.high[elem, idx - 1].astype(dt))
    x1 = 1.0 / e
    x2 = x1 * x1
    x3 = x2 * x1
    x4 = x2 * x2
    x5 = x4 * x1
    xs = (x1, x2, x3, x4, x5)
    f_hi = x1 * _fit(tab.high, elem, idx, xs)
    f_lo = x1 * _fit(tab.low, elem, idx, xs)
    t = x3 * jnp.where(e >= k_bind, vector_value(tab, tab.cs_vec[elem], e), vector_value(tab, tab.le_vec[elem], e))
    cs = jnp.where(e >= hi0, f_hi, jnp.where(e >= lo0, f_lo, t))
    return cs * BARN_MM2


def select_shell(tab, eg, elem, u):
    """Shell index (row of pe-high) per lane for photon energies eg, elements elem and uniforms u."""
    dt = eg.dtype
    nn = tab.n_used[elem]
    smax = tab.comp_id.shape[1]
    hi_br = eg >= tab.high[elem, 0].astype(dt)
    lo_br = ~hi_br & (eg >= tab.low[elem, 0].astype(dt))
    x1 = 1.0 / eg
    x2 = x1 * x1
    x3 = x2 * x1
    x4 = x3 * x1
    x5 = x4 * x1
    xs = (x1, x2, x3, x4, x5)
    shell = jnp.maximum(nn - 1, 0)
    for p, br in ((tab.high, hi_br), (tab.low, lo_br)):
        cs0 = u * _fit(p, elem, nn * 7 - 5, xs)
        found = jnp.zeros(eg.shape, bool)
        for s in range(smax):
            cs = _fit(p, elem, jnp.full(eg.shape, s * 7 + 2), xs)
            hit = ~found & (s < nn) & (eg > p[elem, s * 7 + 1].astype(dt)) & (cs >= cs0)
            shell = jnp.where(br & hit, s, shell)
            found = found | hit
    k_bind = tab.high[elem, 1].astype(dt)
    cs = u * jnp.where(eg >= k_bind, vector_value(tab, tab.cs_vec[elem], eg),
                       vector_value(tab, tab.le_vec[elem], eg))
    done = jnp.zeros(eg.shape, bool)
    tab_br = ~(hi_br | lo_br)
    for j in range(smax):
        sid = tab.comp_id[elem, j]
        live = ~done & (j < nn)
        sub = vector_value(tab, tab.comp_vec[elem, j], eg)
        cs = jnp.where(live & (eg > tab.low[elem, 7 * sid + 1].astype(dt)), cs - sub, cs)
        stop = live & ((cs <= 0.0) | (j + 1 == nn))
        shell = jnp.where(tab_br & stop, sid, shell)
        done = done | stop
    return jnp.where(nn <= 1, 0, shell)


def _sg_constants(eg):
    energy = jnp.maximum(eg, P.SG_EMIN)
    tau = energy / ME
    gamma = 1.0 + tau
    beta = jnp.sqrt(tau * (tau + 2.0)) / gamma
    g2b = gamma * gamma * (1.0 + beta)               # 1 / (1 - beta)
    ac = 1.0 / (g2b * beta)                          # (1 - beta) / beta
    inv_ac = beta * g2b
    a1 = 0.5 * beta * gamma * tau * (tau - 1.0)      # gamma - 2 = tau - 1
    gtmax = 2.0 * (a1 + inv_ac)
    return energy, ac, a1, gtmax


def sauter_gavrila_omc(eg, draw, rounds):
    """1 - cos theta of the photoelectron (G4SauterGavrilaAngularDistribution) for photon energies eg, the round's
    uniforms from draw(i) -> [2, n] for i < rounds; (tsam, round) as photoelectric.sauter_gavrila_omc."""
    dt = eg.dtype
    energy, ac, a1, gtmax = _sg_constants(eg)
    n = eg.shape[0]

    def cond(c):
        i, done = c[0], c[1]
        return (i < rounds) & ~jnp.all(done)

    def body(c):
        i, done, tsam, rnd = c
        r = draw(i)
        rand = r[0]
        t = 2.0 * ac * (2.0 * rand + (ac + 2.0) * jnp.sqrt(rand)) / (4.0 * (1.0 - rand) + ac * (ac + 4.0))
        gtr = (2.0 - t) * (a1 + 1.0 / (ac + t))
        ok = ~done & ~(r[1] * gtmax > gtr)
        return i + 1, done | ok, jnp.where(done, tsam, t), jnp.where(ok, i, rnd)

    above = energy > P.SG_EMAX
    init = (jnp.int64(0), above, jnp.zeros(n, dt), jnp.full(n, rounds, jnp.int64))
    _, _, tsam, rnd = lax.while_loop(cond, body, init)
    return jnp.where(above, 0.0, tsam), jnp.where(above, 0, rnd)


def _final_state(tab, eg, elem, u_shell, draw, rounds, u_phi, u):
    dt = eg.dtype
    n = eg.shape[0]
    shell = select_shell(tab, eg, elem, u_shell)
    b = tab.high[elem, shell * 7 + 1].astype(dt)
    emitted = eg >= b
    ke = jnp.where(emitted, eg - b, 0.0)
    edep = jnp.where(emitted, b, eg)
    omc, rnd = sauter_gavrila_omc(eg, draw, rounds)
    u = jnp.tile(jnp.array([0.0, 0.0, 1.0], dt), (n, 1)) if u is None else u.astype(dt)
    d = SJ.direction(None, (2.0 * np.pi) * u_phi, u, omc)
    return dict(shell=shell, emitted=emitted, ke_e=ke, dir_e=d, omc_e=omc, edep=edep, sg_round=rnd,
                open=emitted & (rnd >= rounds))


def sample(key, tab, eg, elem, u=None):
    """Photoelectric final state for photon energies eg [n] on elements elem [n] (table positions), photon directions
    u [n, 3] (default +z): dict of shell, emitted (an electron leaves: E >= binding energy), ke_e (0 where none),
    dir_e, omc_e (1 - cos of the electron's angle to the photon), edep (local deposit: the binding energy, or E where
    nothing is emitted), sg_round (accepted rejection round) and open (an emitted electron whose SG_ROUNDS rejection
    rounds all failed)."""
    dt = eg.dtype
    n = eg.shape[0]
    ks, ka, kp = jax.random.split(key, 3)
    draw = lambda i: jax.random.uniform(jax.random.fold_in(ka, i), (2, n), dtype=dt)   # noqa: E731
    return _final_state(tab, eg, elem, jax.random.uniform(ks, (n,), dtype=dt), draw, SG_ROUNDS,
                        jax.random.uniform(kp, (n,), dtype=dt), u)


def sample_from_uniforms(tab, eg, elem, u_shell, u_sg, u_phi, u=None):
    """sample with explicit draws: u_shell [n], u_sg [R, 2, n] (round i: proposal, test), u_phi [n]; the same draws
    as photoelectric.sample_from_uniforms, which it matches lane for lane."""
    draw = lambda i: lax.dynamic_index_in_dim(u_sg, i, 0, keepdims=False).astype(eg.dtype)   # noqa: E731
    return _final_state(tab, eg, elem, u_shell.astype(eg.dtype), draw, u_sg.shape[0], u_phi.astype(eg.dtype), u)


# --- mixtures --------------------------------------------------------------------------------------------------------

def xs_per_volume(tab, eg, elems, n_atoms):
    """sum_i n_atoms[:, i] sigma(elems[:, i]) [1/mm] for lanes eg [n] with their elements elems [n, k] and atom
    densities n_atoms [n, k] [1/mm3] (zero for padding)."""
    out = jnp.zeros(eg.shape, eg.dtype)
    for i in range(elems.shape[1]):
        out = out + n_atoms[:, i].astype(eg.dtype) * xs_per_atom(tab, eg, elems[:, i])
    return out


def select_element(tab, u, eg, elems, n_atoms):
    """G4VEmModel::SelectRandomAtom per lane: column of elems [n, k] (photoelectric.select_element)."""
    k = elems.shape[1]
    cum = []
    c = jnp.zeros(eg.shape, eg.dtype)
    for i in range(k):
        c = c + n_atoms[:, i].astype(eg.dtype) * xs_per_atom(tab, eg, elems[:, i])
        cum.append(c)
    cum = jnp.stack(cum, -1)
    hit = (u.astype(eg.dtype) * cum[:, -1])[:, None] <= cum
    return jnp.where(jnp.any(hit, -1), jnp.argmax(hit, -1), 0)
