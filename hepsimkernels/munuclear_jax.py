"""JAX twin of munuclear: muonNuclear rate and e+-/gamma secondaries in fixed-shape lanes, float32 or float64.

Same distributions as the NumPy reference; the draws differ:
  * rate and element choice: Geant4's per-element log vectors (61 nodes, linear in T, clamped), as the reference;
  * eps: the model's table, row by the nearest TDAT node, the bin by one search in the table flattened with the row
    index added (rows are increasing and end at 1, so the flattened array is increasing);
  * t: the model's proposal in the algebraically equal form tmax t1 / (tmax expm1(u ln w3) + t1 w3^u), and t - t_min
    from the same variable (no cancellation in float32), its rejection as T_ROUNDS fixed rounds (acceptance is above
    1/2 on the domain, so the chance that every round rejects is below 2^-T_ROUNDS; such a lane keeps the last
    proposal, as the model does after its loop limit);
  * the muon angle with Geant4's double-precision rounding in either float: 1 - cos(theta) = 2 sin^2(theta / 2)
    rounded to the double grid below 1 (steps of 2^-53), sin(theta) = sqrt(d (2 - d)) of that d (Geant4's smallest
    nonzero angle is 1.49e-8 rad, and q, tilted from the muon by p_out sin(theta) / |q|, inherits the steps); and
    q_z = eps (T_in + T_out + 2 m) / (p_in + p_out) + p_out d (the reference's p_in - p_out cos(theta) without float32
    cancellation);
  * the record: select "nearest" by a bounded binary search of ln eps in the record range of (row, side of 10 GeV),
    select "bin" uniform in the merged bin; the device copy keeps the products above cut / (largest scale factor of
    a draw), so K, the most products of one record, is as small as the cut allows; every lane returns K slots and a
    mask.
Every function computes in the dtype of its kinetic-energy argument; keys are jax.random keys, one per call.
"""
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from .eloss import ME, MMU
from . import munuclear as N
from . import musecondaries_jax as SJ

jax.config.update("jax_enable_x64", True)

T_ROUNDS = 40


@dataclass(frozen=True)
class NucTable:
    """Device tables (arrays: pytree leaves) and the static configuration K, cut, scale, library, mass (pytree
    metadata: a change recompiles; jit sees them as Python values)."""
    xs_E: object        # [61] log-vector nodes [MeV]
    xs_rate: object     # [nmat, nel, 61] partial macroscopic rates [1/mm]
    el_z: object        # [nmat, nel] Z (0: padding)
    lib_row: object     # [nmat, nel, 2] pool row of each material element for mu- (0) and mu+ (1)
    cum: object         # [73 * 800] eps table, row index added
    X: object           # [801] y nodes
    ln_tdat: object     # [73]
    edges: object       # [nb + 1] fine ln eps edges
    coarse: object      # [nb] fine bin -> pool bin
    c_start: object     # [rows, nc] first record of the pool bin
    c_count: object     # [rows, nc]
    seg_lo: object      # [rows, 2] nearest: first record of the row's side (0 below 10 GeV, 1 at or above)
    seg_hi: object      # [rows, 2] end of that range
    rec_eps: object     # [nrec]
    rec_ln: object      # [nrec] ln rec_eps
    rec_start: object   # [nrec] first product (device copy)
    rec_count: object   # [nrec]
    prod_code: object   # [nprod] 0 gamma, 1 e-, 2 e+
    prod_p: object      # [nprod, 3] q frame
    K: int              # product slots per lane
    cut: float
    scale: bool
    library: bool
    mass: float
    select: str
    neighbours: int
    search: int         # binary-search rounds (covers the longest record range)


_META = ("K", "cut", "scale", "library", "mass", "select", "neighbours", "search")
jax.tree_util.register_dataclass(
    NucTable, data_fields=[f for f in NucTable.__dataclass_fields__ if f not in _META], meta_fields=list(_META))


def _nearest_span(L, k):
    """Largest |ln eps - ln eps_recorded| of a nearest draw: the widest window of k records in a (row, side) range,
    and the end windows reaching to the range's domain ends (200 MeV, 10 GeV, the top fine edge: a transfer above it,
    from a muon above about 10 TeV, can scale past the bound and lose a product the reference keeps)."""
    s0, s1, _, _ = N.segments(L)
    ln = np.log(L.rec_eps)
    ends = ((np.log(N.CUT_FIXED), np.log(N.BERTINI_MAX)), (np.log(N.BERTINI_MAX), L.edges[-1]))
    span = 0.0
    for r in range(s0.shape[0]):
        for side in (0, 1):
            x = ln[s0[r, side]:s1[r, side]]
            m = min(k, x.size)
            lo, hi = ends[side]
            span = max(span, float(np.max(x[m - 1:] - x[:x.size - m + 1])),
                       float(x[m - 1] - min(lo, x[0])), float(max(hi, x[-1]) - x[-m]))
    return span


def table(mats, cut=N.CUT, library=True, bins_per_decade=10, scale=True, lib=None, mass=MMU, select="nearest",
          neighbours=N.NEIGHBOURS):
    """NucTable of the materials (lanes index them by `mat`), for e+-/gamma above cut [MeV/c]; the switches as
    munuclear.sample_nuclear."""
    if select not in N.SELECT:
        raise ValueError(f"select must be one of {N.SELECT}")
    atoms = [N._atoms(m) for m in mats]
    nel = max(len(a) for a in atoms)
    nodes = N.xs_table(1, mass)[0]
    xs = np.zeros((len(mats), nel, nodes.size))
    el_z = np.zeros((len(mats), nel), np.int32)
    lib_row = np.zeros((len(mats), nel, 2), np.int32)
    L = N.library() if (lib is None and library) else lib
    for i, at in enumerate(atoms):
        for j, (Z, A, n) in enumerate(at):
            xs[i, j] = n * N.xs_table(Z, mass)[1]
            el_z[i, j] = Z
            if library:
                for k, sp in enumerate((13, -13)):
                    lib_row[i, j, k] = N.library_row(L, Z, sp) if sp in L.species else -1
    cum, X = N.sampling_table(mass)
    cumf = (cum + np.arange(cum.shape[0])[:, None]).ravel()
    if library:
        if cut < L.pmin:
            raise ValueError(f"cut {cut} MeV/c is below the library's stored threshold {L.pmin} MeV/c")
        inv, start, count = N.merged_cells(L, bins_per_decade)
        # largest eps / eps_recorded inside a pool bin (clipped domain ends included: eps above the top edge is
        # served by the top bin; the device keeps a 10 % margin)
        width = np.zeros(inv.max() + 1)
        for c in range(width.size):
            f = np.nonzero(inv == c)[0]
            width[c] = L.edges[f[-1] + 1] - L.edges[f[0]]
        if select == "nearest":
            width = np.array([_nearest_span(L, neighbours)])
        smax = float(np.exp(width.max())) * 1.1 if scale else 1.0
        pm = np.linalg.norm(L.prod_p, axis=1)
        keep = pm * smax > cut
        rec_id = np.repeat(np.arange(L.rec_count.size), L.rec_count)
        cnt_keep = np.bincount(rec_id[keep], minlength=L.rec_count.size).astype(np.int64)
        new_start = np.concatenate([[0], np.cumsum(cnt_keep)[:-1]]).astype(np.int64)
        code, pp = L.prod_code[keep], L.prod_p[keep]
        K = int(max(1, cnt_keep.max() if cnt_keep.size else 1))
        s0, s1, _, _ = N.segments(L)
        lib_arrays = (L.edges, inv, start, count, s0, s1, L.rec_eps, new_start, cnt_keep, code, pp)
    else:
        K = 1
        lib_arrays = (np.zeros(2), np.zeros(1, np.int64), np.zeros((1, 1), np.int64), np.ones((1, 1), np.int64),
                      np.zeros((1, 2), np.int64), np.ones((1, 2), np.int64), np.ones(1), np.zeros(1, np.int64),
                      np.zeros(1, np.int64), np.zeros(1, np.int8), np.zeros((1, 3)))
    e, inv, st, ct, s0, s1, re, rs, rc, code, pp = lib_arrays
    search = int(np.ceil(np.log2(max(2, int(np.max(s1 - s0)) + 1)))) + 1
    return NucTable(jnp.asarray(nodes), jnp.asarray(xs), jnp.asarray(el_z), jnp.asarray(lib_row), jnp.asarray(cumf),
                    jnp.asarray(X), jnp.asarray(np.log(N.TDAT)), jnp.asarray(e), jnp.asarray(inv, jnp.int32),
                    jnp.asarray(st, jnp.int32), jnp.asarray(ct, jnp.int32), jnp.asarray(s0, jnp.int32),
                    jnp.asarray(s1, jnp.int32), jnp.asarray(re), jnp.asarray(np.log(re)),
                    jnp.asarray(rs, jnp.int32), jnp.asarray(rc, jnp.int32), jnp.asarray(code, jnp.int32),
                    jnp.asarray(pp), K, float(cut), bool(scale), bool(library), float(mass), str(select),
                    int(neighbours), search)


def _partial_rates(tab, tkin, mat):
    """[n, nel] per-element macroscopic rates at tkin (Geant4's log vector: linear in T; below the first node its
    value, above the last node node XS_ABOVE's, as munuclear.nuclear_xs_atom)."""
    dt = tkin.dtype
    E = tab.xs_E.astype(dt)
    nb = E.shape[0] - 1
    i = jnp.clip(jnp.searchsorted(E, tkin, side="right") - 1, 0, nb - 1)
    f = jnp.clip((tkin - E[i]) / (E[i + 1] - E[i]), 0.0, 1.0)
    r = tab.xs_rate[mat].astype(dt)                          # [n, nel, 61]
    lo = jnp.take_along_axis(r, i[:, None, None], axis=2)[..., 0]
    hi = jnp.take_along_axis(r, (i + 1)[:, None, None], axis=2)[..., 0]
    above = r[..., N.XS_ABOVE]                               # Geant4's value above the last node
    return jnp.where((tkin > E[-1])[:, None], above, lo + (hi - lo) * f[:, None])


def rate_per_mm(tab, tkin, mat):
    """muonNuclear interactions per mm (Geant4's rate) for kinetic energies tkin [n] in materials mat [n]."""
    return jnp.sum(_partial_rates(tab, tkin, mat), axis=-1)


def sample_eps(key, tab, tkin):
    """Energy transfer for lanes above T_ACTIVE (other lanes: a value inside the domain, to be masked)."""
    dt = tkin.dtype
    mass = tab.mass
    tk = jnp.maximum(tkin, N.T_ACTIVE * 1.001)
    it = jnp.argmin(jnp.abs(jnp.log(tk)[:, None] - tab.ln_tdat.astype(dt)[None, :]), axis=1)
    k1, k2 = jax.random.split(key)
    r = jax.random.uniform(k1, tk.shape, dtype=dt)
    cum = tab.cum.astype(dt)
    pos = jnp.searchsorted(cum, r + it.astype(dt), side="left")
    iy = jnp.clip(pos - it * N.NBIN, 0, N.NBIN - 1)
    X = tab.X.astype(dt)
    y = X[iy] + jax.random.uniform(k2, tk.shape, dtype=dt) * (X[iy + 1] - X[iy])
    epmax = tk + mass - 0.5 * N.MP
    return N.CUT_FIXED * jnp.exp(jnp.exp(y) * jnp.log(epmax / N.CUT_FIXED))


def sample_t(key, tkin, eps, mass=MMU):
    """(t, t - t_min) by the model's proposal and rejection, T_ROUNDS fixed rounds. t - t_min comes from the
    proposal's own variable, t_min (t_max + t1) e^a expm1((1 - u) ln w3) / (t_max expm1(a) + t1 e^a), a = u ln w3
    (algebraically t - t_min; no cancellation where t is close to t_min, which float32 would otherwise lose)."""
    dt = tkin.dtype
    tot = tkin + mass
    yy = eps / tot
    tmin = mass * mass * yy * yy / (1.0 - yy)
    tmax = 2.0 * N.MP * eps
    lo = N.CUT_FIXED < eps
    t1 = jnp.where(lo, N.CUT_FIXED ** 2, eps * eps)
    t2 = jnp.where(lo, eps * eps, N.CUT_FIXED ** 2)
    lw3 = jnp.log(tmax) + jnp.log(tmin + t1) - jnp.log(tmin) - jnp.log(tmax + t1)
    y1, y2 = 1.0 - yy, 0.5 * yy * yy
    y3 = y1 + y2

    def prop(k):
        r = jax.random.uniform(k, tkin.shape, dtype=dt)
        a = r * lw3
        den = tmax * jnp.expm1(a) + t1 * jnp.exp(a)
        return tmax * t1 / den, tmin * (tmax + t1) * jnp.exp(a) * jnp.expm1((1.0 - r) * lw3) / den

    def body(i, carry):
        t, dtm, done = carry
        kp, ka = jax.random.split(jax.random.fold_in(key, i))
        c, dc = prop(kp)
        rej = (1.0 - c / tmax) * (y1 * dc / c + y2) / (y3 * (1.0 - c / t2))
        ok = jax.random.uniform(ka, tkin.shape, dtype=dt) <= rej
        t = jnp.where(done, t, c)
        dtm = jnp.where(done, dtm, dc)
        return t, dtm, done | ok

    t0, d0 = prop(jax.random.fold_in(key, T_ROUNDS + 1))
    t, dtm, _ = lax.fori_loop(0, T_ROUNDS, body, (t0, d0, jnp.zeros(tkin.shape, bool)))
    return jnp.clip(t, tmin, tmax), jnp.clip(dtm, 0.0, tmax - tmin)


class NuclearLanes(NamedTuple):
    eps: object       # [n] (0: no interaction effect)
    tkin_out: object  # [n]
    mu_dir: object    # [n, 3]
    q_dir: object     # [n, 3]
    z: object         # [n]
    pdg: object       # [n, K] 22, 11, -11 (0: empty slot)
    p: object         # [n, K, 3] lab momentum [MeV/c]
    energy: object    # [n, K]
    cos_mu: object    # [n, K]
    mask: object      # [n, K]
    rec: object       # [n] library record of the lane (-1: none)


def sample(key, tab, tkin, u, mat, plus=None):
    """One muonNuclear interaction per lane: tkin [n], unit directions u [n, 3], material indices mat [n], plus [n]
    (bool: mu+; default all mu-). A lane whose sign has no pool in the table's library (row -1) is refused at
    table build for that material, so every row used here exists."""
    dt = tkin.dtype
    n = tkin.shape[0]
    mass = tab.mass
    ke, kv, kt, kp, kr, ka = jax.random.split(key, 6)
    part = _partial_rates(tab, tkin, mat)
    tot = jnp.sum(part, -1)
    cumel = jnp.cumsum(part, -1) / jnp.where(tot > 0, tot, 1.0)[:, None]
    iel = jnp.minimum(jnp.sum(jax.random.uniform(ke, (n,), dtype=dt)[:, None] > cumel, -1), part.shape[1] - 1)
    z = tab.el_z[mat, iel]
    act = tkin > N.T_ACTIVE
    tk = jnp.where(act, tkin, N.T_ACTIVE * 2.0)
    eps = sample_eps(kv, tab, tk)
    t, dtm = sample_t(kt, tk, eps, mass)
    E = tk + mass
    yy = eps / E
    tmin = mass * mass * yy * yy / (1.0 - yy)
    s2 = jnp.clip(0.5 * dtm / (2.0 * (E * (E - eps) - mass * mass) - tmin), 0.0, 1.0)
    dlt = jnp.round(2.0 * s2 * 2.0 ** 53) * 2.0 ** -53     # Geant4's 1 - cos(theta) on the double grid
    cost = 1.0 - dlt
    sint = jnp.sqrt(dlt * (2.0 - dlt))
    phi = 2.0 * jnp.pi * jax.random.uniform(kp, (n,), dtype=dt)
    d = SJ.rotate_uz(u, jnp.stack([sint * jnp.cos(phi), sint * jnp.sin(phi), cost], -1))
    tout = tk - eps
    pin = jnp.sqrt(tk * (E + mass))
    pout = jnp.sqrt(tout * (tout + 2.0 * mass))
    # q in the muon frame (z along u): transverse -pout sin(theta) along -(cos phi, sin phi), longitudinal stable
    qz = eps * (tk + tout + 2.0 * mass) / (pin + pout) + pout * dlt
    qloc = jnp.stack([-pout * sint * jnp.cos(phi), -pout * sint * jnp.sin(phi), qz], -1)
    qd = SJ.rotate_uz(u, qloc / jnp.linalg.norm(qloc, axis=-1, keepdims=True))
    eps = jnp.where(act, eps, 0.0)
    tout = jnp.where(act, tout, tkin)
    d = jnp.where(act[:, None], d, u)
    qd = jnp.where(act[:, None], qd, u)
    K = tab.K
    if not tab.library:
        zero = jnp.zeros((n, K), dt)
        return NuclearLanes(eps, tout, d, qd, z, jnp.zeros((n, K), jnp.int32), jnp.zeros((n, K, 3), dt), zero,
                            zero + 1.0, jnp.zeros((n, K), bool), jnp.full(n, -1, jnp.int32))
    sgn = jnp.zeros(n, jnp.int32) if plus is None else plus.astype(jnp.int32)
    le = jnp.maximum(tab.lib_row[mat, iel, sgn], 0)
    leps = jnp.log(jnp.where(act, eps, N.CUT_FIXED * 1.01))
    if tab.select == "nearest":
        side = (jnp.where(act, eps, 0.0) >= N.BERTINI_MAX).astype(jnp.int32)
        a, b = tab.seg_lo[le, side], tab.seg_hi[le, side]

        def step(i, lh):                                  # first record of [a, b) with ln eps >= leps
            lo, hi = lh
            mid = (lo + hi) // 2
            go = (mid < hi) & (tab.rec_ln[jnp.minimum(mid, tab.rec_ln.shape[0] - 1)].astype(dt) < leps)
            return jnp.where(go, mid + 1, lo), jnp.where(go, hi, jnp.maximum(mid, lo))

        pos, _ = lax.fori_loop(0, tab.search, step, (a, b))
        w = jnp.minimum(tab.neighbours, b - a)
        lo = jnp.clip(pos - tab.neighbours // 2, a, b - w)
        rec = lo + jnp.minimum((jax.random.uniform(kr, (n,), dtype=dt) * w).astype(jnp.int32), w - 1)
    else:
        edges = tab.edges.astype(dt)
        ib = jnp.clip(jnp.searchsorted(edges, leps, side="right") - 1, 0, edges.shape[0] - 2)
        c = tab.coarse[ib]
        cnt = tab.c_count[le, c]
        rec = tab.c_start[le, c] + jnp.minimum(
            (jax.random.uniform(kr, (n,), dtype=dt) * cnt).astype(jnp.int32), cnt - 1)
    rc = tab.rec_count[rec]
    slot = jnp.arange(K, dtype=jnp.int32)[None, :]
    ok = (slot < rc[:, None]) & act[:, None]
    pi = jnp.clip(tab.rec_start[rec][:, None] + slot, 0, tab.prod_p.shape[0] - 1)
    loc = tab.prod_p[pi].astype(dt)                          # [n, K, 3] (gather, then cast)
    if tab.scale:
        loc = loc * (eps / tab.rec_eps[rec].astype(dt))[:, None, None]
    az = 2.0 * jnp.pi * jax.random.uniform(ka, (n,), dtype=dt)
    ca, sa = jnp.cos(az)[:, None], jnp.sin(az)[:, None]
    loc = jnp.stack([ca * loc[..., 0] - sa * loc[..., 1], sa * loc[..., 0] + ca * loc[..., 1], loc[..., 2]], -1)
    p = SJ.rotate_uz(jnp.repeat(qd, K, axis=0), loc.reshape(n * K, 3)).reshape(n, K, 3)
    pm = jnp.linalg.norm(p, axis=-1)
    ok = ok & (pm > tab.cut)
    code = tab.prod_code[pi]
    pdg = jnp.where(ok, jnp.asarray([22, 11, -11], jnp.int32)[code], 0)
    m = jnp.where(code == 0, 0.0, ME).astype(dt)
    energy = jnp.where(ok, jnp.sqrt(pm * pm + m * m), 0.0)
    cos_mu = jnp.where(ok, jnp.sum(p * u[:, None, :], -1) / jnp.where(ok, pm, 1.0), 1.0)
    p = jnp.where(ok[..., None], p, 0.0)
    return NuclearLanes(eps, tout, d, qd, z, pdg, p, energy, cos_mu, ok, jnp.where(act, rec, -1))
