"""JAX twin of emsc_gs: Geant4's GS msc step of EM option 4 (fUseSafetyPlus, accurate SampleMSC) for the device slab
step (eslab_jax._slab_body), on the tables of eslab_jax.Tables or their per-lane view.

host_tables builds, per material and charge, the arrays the device functions read (float64, from emsc / emsc_gs):
  gs_lnuc (NR, 241) and gs_lsig1 (241,)  the soft/hard boundary table of emsc.u_cut and ln Sigma_1 on emsc's T grid;
  gs_soft (241, NU)                       ln(Sigma_1(u < u_c) / Sigma_1) on (ln T, ln u_c) (as emsc_jax);
  gs_lnl0, gs_lsn, gs_q1, gs_g2 (NT,)     ln lambda_0, ln(Sigma_0 / N), mcToQ1, mcToG2PerG1 on eslab_jax's ln T grid;
  gs_dfac ()                              the optimisation's range factor (emsc_gs.distance_factor).
With lna (ln A), rng (range) and gs_rej / gs_spl (the Mott rejection function) of eslab_jax.Tables. Fixed-shape
loops: the single-scattering rejection redraws until every lane accepted (at most 1000 rounds, as Geant4); the hard
collisions of both half steps share one loop, each lane's Poisson count drawn as the arrivals of a unit-rate process
before its mean (no separate Poisson sampler loop), run to the largest count of the batch. Computes in the dtype of T.
"""
from typing import NamedTuple

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from . import emsc as E
from . import emsc_gs as G
from . import emsc_jax as EJ
from . import emsc_vi_jax as VJ
from . import precision as dprec
from .eloss import ME
from .musecondaries_jax import direction, rotate_uz

dprec.register(__name__)

FIELDS = ("gs_lnuc", "gs_lsig1", "gs_soft", "gs_lnl0", "gs_lsn", "gs_q1", "gs_g2", "gs_dfac")

_LG = np.log(E._TGRID)
_T0, _T1 = float(E._TGRID[0]), float(E._TGRID[-1])
_LG0, _DLG, _NT = float(_LG[0]), float(_LG[1] - _LG[0]), int(_LG.size)
_LR0, _LR1, _DLR, _NR = float(E._LNRATE[0]), float(E._LNRATE[-1]), float(E._LNRATE[1] - E._LNRATE[0]), int(E._LNRATE.size)
_LU0, _DLU, _NU = float(E._LNU[0]), float(E._LNU[1] - E._LNU[0]), int(E._LNU.size)
_UMIN = float(np.exp(E._LNU[0]))
_LNC1 = float(np.log(E.C1))
MAX_SS_ROUNDS = 1000


def host_tables(mat, tcut, positron, pcut, T):
    """The GS fields of eslab_jax.Tables for `mat` (float64 host arrays), T the eslab_jax ln T grid."""
    ecut = E._ecut(tcut, pcut, positron)
    lnuc, lsig1 = E._uc_table(mat, ecut, positron)
    uu = np.exp(E._LNU)
    soft = np.zeros((E._TGRID.size, uu.size))
    for j, t in enumerate(E._TGRID):
        frac = E.transport_xsec(mat, np.full(uu.size, t), uu, ecut, positron) / np.exp(lsig1[j])
        soft[j] = np.log(np.maximum(frac, 1e-300))
    _, s0, _, _ = E.gs_params(mat, T, tcut, positron, pcut)
    *_, norm = E._gs_integrals(mat, T, E.U_MAX, positron)
    p = G.params(mat, T, tcut, positron, pcut)
    return dict(gs_lnuc=lnuc, gs_lsig1=lsig1, gs_soft=soft, gs_lnl0=np.log(p.lam0), gs_lsn=np.log(s0 / norm),
                gs_q1=p.q1, gs_g2=p.g2, gs_dfac=np.float64(G.distance_factor(mat)))


def _cell(x, x0, dx, n):
    f = (x - x0) / dx
    i = jnp.clip(jnp.floor(f).astype(jnp.int32), 0, n - 2)
    return i, f - i


def _lsig1(tab, T):
    lt = jnp.log(jnp.clip(T, _T0, _T1))
    i, x = _cell(lt, _LG0, _DLG, _NT)
    return tab.gs_lsig1[i] * (1 - x) + tab.gs_lsig1[i + 1] * x, i, x


def params(tab, I, T):
    """emsc_gs.params on the device: (A, lambda_0, G1, lambda_1, mcToQ1, mcToG2PerG1)."""
    T = jnp.maximum(T, G.EF_ENERGY_MIN)
    A = jnp.exp(I(tab.lna, T))
    lam0 = jnp.exp(I(tab.gs_lnl0, T))
    G1 = 2.0 * A * ((1.0 + A) * jnp.log1p(1.0 / A) - 1.0)
    return A, lam0, G1, lam0 / G1, I(tab.gs_q1, T), I(tab.gs_g2, T)


def u_cut(tab, T, hard_path):
    """emsc.u_cut with a per-lane hard path [mm] (inf: every C1 lambda_1)."""
    lsig, i, x = _lsig1(tab, T)
    lr = jnp.clip(jnp.maximum(lsig - _LNC1, -jnp.log(hard_path)), _LR0, _LR1)
    j, y = _cell(lr, _LR0, _DLR, _NR)
    g = lambda jj, ii: tab.gs_lnuc[jj, ii]                                     # noqa: E731
    v = (1 - y) * ((1 - x) * g(j, i) + x * g(j, i + 1)) + y * ((1 - x) * g(j + 1, i) + x * g(j + 1, i + 1))
    return jnp.exp(v)


def soft_xsec(tab, T, uc):
    """Sigma_1 [mm-1] of the collisions with u < uc (emsc.transport_xsec)."""
    lsig, i, x = _lsig1(tab, T)
    lu = jnp.log(jnp.clip(uc, _UMIN, E.U_MAX))
    j, y = _cell(lu, _LU0, _DLU, _NU)
    g = lambda ii, jj: tab.gs_soft[ii, jj]                                     # noqa: E731
    lnf = (1 - x) * ((1 - y) * g(i, j) + y * g(i, j + 1)) + x * ((1 - y) * g(i + 1, j) + y * g(i + 1, j + 1))
    return jnp.exp(lsig + lnf)


def hard_xsec(tab, I, T, uc):
    """Trial rate [mm-1] of collisions above uc (emsc.hard_xsec)."""
    A = jnp.exp(I(tab.lna, T))
    return jnp.exp(I(tab.gs_lsn, T)) * A * (E.U_MAX - uc) / (uc + 2.0 * A)


def rejection(tab, T, u):
    """The material's Mott rejection function R(T, u): emsc_jax.rejection_rows with the same arithmetic, reading the
    table entries each lane needs (two angle nodes of two energy rows, the spline coefficients) instead of gathering
    whole rows."""
    w, (gi, gj) = _rej_node(T)
    na = E.GS_NUM_ANGLE
    a = jnp.clip(jnp.sqrt(0.5 * u), 0.0, 1.0)
    x = a * (na - 1)
    k = jnp.minimum(jnp.floor(x).astype(jnp.int32), na - 1)
    kk = jnp.minimum(k, na - 2)
    R, S = tab.gs_rej, tab.gs_spl
    lo = R[gi, kk] * (1 - w) + R[gj, kk] * w
    hi = R[gi, kk + 1] * (1 - w) + R[gj, kk + 1] * w
    lin = lo + (x - kk) * (hi - lo)
    s0, s1, s2, s3 = (S[gi, c] * (1 - w) + S[gj, c] * w for c in range(4))
    d = a - 1.0 + 1.0 / (na - 1)
    last = s0 + d * (s1 + d * (s2 + d * s3))
    return jnp.where(k < na - 2, lin, last)


def _rej_node(T):
    gi, w = EJ.gs_node(T)
    return w, (gi, jnp.minimum(gi + 1, E.GS_NUM_EKIN - 1))


def _rutherford(r, A, uc):
    """u above uc from the screened Rutherford density with screening A, uniform r: the inverse CDF written without
    the cancellation of 1 / (w1 - r (w1 - w2)) - 2A (float32 at A ~ 1e-7)."""
    c = (E.U_MAX - uc) / (E.U_MAX + 2.0 * A)
    rc = r * c
    return jnp.clip((uc + 2.0 * A * rc) / (1.0 - rc), uc, E.U_MAX)


def _turn(d, u, phi):
    out = direction(1.0 - u, phi, d, omc=u)
    return out / jnp.linalg.norm(out, axis=1, keepdims=True)


def _u_of(d):
    s2 = d[:, 0] ** 2 + d[:, 1] ** 2
    return jnp.where(d[:, 2] > 0, s2 / (1.0 + jnp.abs(d[:, 2])), 1.0 - d[:, 2])


class Step(NamedTuple):
    mode: jax.Array
    t: jax.Array
    single: jax.Array
    lam1: jax.Array


def step_limit(key, tab, I, T, phys, rng_mm, safety):
    """emsc_gs.step_limit."""
    _, lam0, _, lam1, _, _ = params(tab, I, T)
    trapped = rng_mm * tab.gs_dfac[()] < safety
    skin = G.SKIN * lam0
    ss = ~trapped & ((safety < skin) | (phys < skin))
    sslimit = jax.random.exponential(key, T.shape, T.dtype) * lam0
    single = ss & (sslimit < phys)
    tmsc = jnp.minimum(jnp.minimum(phys, G.RANGE_FACTOR * rng_mm), jnp.minimum(safety, G.LAMBDA1_FRACTION * lam1))
    mode = jnp.where(trapped, G.MODE_TRAPPED, jnp.where(ss, G.MODE_SINGLE, G.MODE_MSC))
    t = jnp.where(single, sslimit, jnp.where(mode == G.MODE_MSC, tmsc, phys))
    return Step(mode, t, single, lam1)


def sample_single(key, tab, I, T, on):
    """emsc_gs.sample_single for lanes `on` (0 elsewhere): screened Rutherford with the Mott rejection, redrawn until
    every lane accepted (at most MAX_SS_ROUNDS rounds; a lane still rejecting then keeps its last draw)."""
    A = jnp.exp(I(tab.lna, T))
    dt = T.dtype

    def cond(c):
        return jnp.any(~c[2]) & (c[0] < MAX_SS_ROUNDS)

    def body(c):
        i, u, acc = c
        k1, k2 = jax.random.split(jax.random.fold_in(key, i))
        un = _rutherford(jax.random.uniform(k1, T.shape, dt), A, 0.0)
        ok = jax.random.uniform(k2, T.shape, dt) <= rejection(tab, T, un)
        take = ~acc
        return i + 1, jnp.where(take, un, u), acc | (take & ok)

    _, u, _ = lax.while_loop(cond, body, (jnp.int32(0), jnp.zeros_like(T), ~on))
    return jnp.where(on, u, 0.0)


class _Half(NamedTuple):
    us: jax.Array       # soft deflection u
    d: jax.Array        # (n, 3) direction after the soft deflection
    uc: jax.Array       # soft/hard boundary u_c
    mu: jax.Array       # mean number of hard collisions (0 on lanes off)
    k_arr: jax.Array    # key of the hard-collision arrivals
    k_loop: jax.Array   # key of the hard-collision angles and rejections


def _soft_half(key, tab, I, T, s, soft_only, on):
    """The soft part of emsc_gs.sample_half_step and the hard-collision setup of that half step."""
    dt = T.dtype
    k_soft, k_phi, k_arr, k_loop = jax.random.split(key, 4)
    hp = jnp.where(s > 0, s / G.HARD_PER_HALF_STEP, jnp.inf)
    uc = jnp.where(soft_only, E.U_MAX, u_cut(tab, T, hp))
    m1 = -jnp.expm1(-s * soft_xsec(tab, T, uc))
    us = jnp.where(on, jnp.minimum(jax.random.exponential(k_soft, T.shape, dt) * m1, E.U_MAX), 0.0)
    z = jnp.zeros((T.shape[0], 3), dt).at[:, 2].set(1.0)
    d = _turn(z, us, 2 * jnp.pi * jax.random.uniform(k_phi, T.shape, dt))
    rate = jnp.where(on & (uc < E.U_MAX), hard_xsec(tab, I, T, jnp.minimum(uc, E.U_MAX)), 0.0)
    mu = rate * s
    return _Half(us, d, uc, jnp.where(jnp.isfinite(mu), mu, 0.0), k_arr, k_loop)   # a non-finite mean never loops


def _hard_halves(tab, I, T, halves):
    """The hard collisions of half steps at the same energies T, in one loop. A lane's collisions are the arrivals of
    a unit-rate Poisson process before its mean mu (Exp(1) gaps), so their number is Poisson(mu) as in emsc_gs; each
    one samples screened Rutherford with the Mott rejection. The loop runs to the largest count of all halves plus
    one (the arrival past mu). Returns per half (direction, accepted collisions)."""
    dt = T.dtype
    A = jnp.exp(I(tab.lna, T))
    zero = jnp.zeros(T.shape, dt)

    def cond(c):
        return jnp.any(jnp.stack([jnp.any(cs < h.mu) for h, (_, _, cs) in zip(halves, c[1])]))

    def body(c):
        j, st = c
        out = []
        for h, (d, nacc, cs) in zip(halves, st):
            k1, k2, k3 = jax.random.split(jax.random.fold_in(h.k_loop, j), 3)
            cs = cs + jax.random.exponential(jax.random.fold_in(h.k_arr, j), T.shape, dt)
            uh = _rutherford(jax.random.uniform(k1, T.shape, dt), A, h.uc)
            hit = (cs < h.mu) & (jax.random.uniform(k2, T.shape, dt) <= rejection(tab, T, uh))
            dh = _turn(d, uh, 2 * jnp.pi * jax.random.uniform(k3, T.shape, dt))
            out.append((jnp.where(hit[:, None], dh, d), nacc + hit, cs))
        return j + 1, tuple(out)

    st0 = tuple((h.d, jnp.zeros(T.shape, jnp.int32), zero) for h in halves)
    _, st = lax.while_loop(cond, body, (jnp.int32(0), st0))
    return [(d, nacc) for d, nacc, _ in st]


def _half_u(h, d, nacc, on):
    return jnp.where(on & ~((nacc == 0) & (h.us <= G.U_ZERO)), _u_of(d), 0.0)


def sample_half_step(key, tab, I, T, s, soft_only, on):
    """emsc_gs.sample_half_step for lanes `on` (u = 0 elsewhere)."""
    h = _soft_half(key, tab, I, T, s, soft_only, on)
    (d, nacc), = _hard_halves(tab, I, T, [h])
    return _half_u(h, d, nacc, on)


class Msc(NamedTuple):
    direction: jax.Array
    displacement: jax.Array
    zpath: jax.Array


def sample_msc(key, tab, I, T, t, rng_mm, displace, on):
    """emsc_gs.sample_msc for lanes `on` (elsewhere direction +z, no displacement, zpath = t)."""
    dt = T.dtype
    n = T.shape[0]
    ks = jax.random.split(key, 6)
    e1 = jnp.where(t < rng_mm, VJ.inverse_range(tab, jnp.maximum(rng_mm - t, 0.0)), 0.0)
    eloss = jnp.maximum(T - e1, 0.0)
    Tm = T - 0.5 * eloss
    tau = Tm / ME
    tau2 = tau * tau
    eps0 = eloss / T
    epsm = eloss / Tm
    efe = Tm * (1.0 - epsm * epsm * (6.0 + 10.0 * tau + 5.0 * tau2) / (24.0 * tau2 + 48.0 * tau + 72.0))
    f = epsm / ((tau + 1.0) * (tau + 2.0))
    efs = t * (1.0 - 0.166666 * (4.0 + tau * (6.0 + tau * (7.0 + tau * (4.0 + tau)))) * f * f)
    A, lam0, G1, _, q1, g2 = params(tab, I, efe)
    lamn = jnp.where(lam0 > 0, efs / lam0, 0.0)
    scat = on & (lamn > G.LAMBDAN_MIN)
    qn1 = lamn * G1
    iso = 0.5 * qn1 > G.ISOTROPIC_HALF_QN1
    gs = scat & ~iso
    so = ~displace
    h1 = _soft_half(ks[0], tab, I, efe, 0.5 * efs, so, gs)
    h2 = _soft_half(ks[1], tab, I, efe, 0.5 * efs, so, gs)
    (d1, n1), (d2, n2) = _hard_halves(tab, I, efe, [h1, h2])        # both half steps' hard collisions in one loop
    u1, u2 = _half_u(h1, d1, n1, gs), _half_u(h2, d2, n2, gs)
    u1 = jnp.where(iso, 2.0 * jax.random.uniform(ks[2], (n,), dt), u1)
    u2 = jnp.where(iso, 2.0 * jax.random.uniform(ks[3], (n,), dt), u2)
    scat = scat & ((u1 > 0) | (u2 > 0))
    c1, c2 = 1.0 - u1, 1.0 - u2
    s1 = jnp.sqrt(jnp.clip(u1 * (2.0 - u1), 0.0, None))
    s2 = jnp.sqrt(jnp.clip(u2 * (2.0 - u2), 0.0, None))
    ph = 2 * jnp.pi * jax.random.uniform(ks[4], (2, n), dt)
    cp1, sp1, cp2, sp2 = jnp.cos(ph[0]), jnp.sin(ph[0]), jnp.cos(ph[1]), jnp.sin(ph[1])
    us2, vs2 = s2 * cp2, s2 * sp2
    u2p = c1 * us2 + s1 * c2
    uss = u2p * cp1 - vs2 * sp1
    vss = u2p * sp1 + vs2 * cp1
    wss = c1 * c2 - s1 * us2
    dirn = jnp.stack([uss, vss, wss], axis=1)
    dirn = dirn / jnp.linalg.norm(dirn, axis=1, keepdims=True)
    q = qn1 * q1
    par = jnp.where(q < 0.7, 1.0, jnp.where(q < 7.0, -0.031376 * q + 1.01356, 0.79))
    loga = jnp.log1p(1.0 / A)
    la1 = loga * (1.0 + A) - 1.0
    la2 = loga * (1.0 + 2.0 * A) - 2.0
    gamma = 6.0 * A * (1.0 + A) * la2 / G1 * g2
    eta = jnp.sqrt(jax.random.uniform(ks[5], (n,), dt))
    eta1 = 0.5 * (1.0 - eta)
    delta = 0.9082483 - (0.1020621 - 0.0263747 * gamma) * q
    temp1 = 2.0 + tau
    temp = ((2.0 + tau * temp1) / ((tau + 1.0) * temp1) - (tau + 1.0) / ((tau + 2.0) * la1)) * epsm
    temp1 = 1.0 - temp
    delta = delta + 0.40824829 * (eps0 * (tau + 1.0) / ((tau + 2.0) * la1 * la2) - 0.25 * temp * temp)
    b = eta * delta
    c = eta * (1.0 - delta)
    w1v2 = c1 * vs2
    ut = b * s1 * cp1 + c * (cp1 * us2 - sp1 * w1v2) + eta1 * uss * temp1
    vt = b * s1 * sp1 + c * (sp1 * us2 + cp1 * w1v2) + eta1 * vss * temp1
    wt = eta1 * (1.0 + temp) + b * c1 + c * c2 + eta1 * wss * temp1
    xyz = jnp.stack([ut, vt, wt], axis=1) * (par * t)[:, None]
    zp = jnp.minimum(jnp.linalg.norm(xyz, axis=1), t)
    dsp = xyz.at[:, 2].add(-zp)
    ok = scat & displace
    zero3 = jnp.zeros_like(dirn)
    ez = zero3.at[:, 2].set(1.0)
    return Msc(jnp.where(scat[:, None], dirn, ez), jnp.where(ok[:, None], dsp, zero3), jnp.where(ok, zp, t))


def geom_length(tab, I, T, t, rng_mm, lam1, return_par=False):
    """emsc_gs.geom_length."""
    t = jnp.minimum(t, rng_mm)
    tau = t / lam1
    z = jnp.where(tau < G.TAULIM, t * (1.0 - 0.5 * tau), lam1 * -jnp.expm1(-tau))
    z = jnp.where(tau <= G.TAUSMALL, jnp.minimum(t, lam1), z)
    far = (t >= rng_mm * G.DTRL) & (tau > G.TAUSMALL)
    whole = far & ((T < ME) | (t >= rng_mm))
    rfin = jnp.maximum(rng_mm - t, 0.01 * rng_mm)
    lam1f = params(tab, I, VJ.inverse_range(tab, rfin))[3]
    tsafe = jnp.where(t > 0, t, 1.0)
    par1 = jnp.where(whole, 1.0 / jnp.where(rng_mm > 0, rng_mm, 1.0), (lam1 - lam1f) / (lam1 * tsafe))
    good = far & (par1 > 0)
    p1 = jnp.where(good, par1, 1.0)
    par3 = 1.0 + 1.0 / (p1 * lam1)
    zf = jnp.where(t < rng_mm, 1.0 - jnp.power(jnp.clip(1.0 - p1 * t, 0.0, None), par3), 1.0) / (p1 * par3)
    good = good & jnp.isfinite(zf)
    z = jnp.where(good, zf, z)
    z = jnp.where(t < G.TLIMIT_MIN2, t, z)
    z = jnp.minimum(z, lam1)
    if return_par:
        return z, jnp.where(good & (t >= G.TLIMIT_MIN2), par1, -1.0)
    return z


def true_length(geo, t, lam1, par1, rng_mm):
    """emsc_gs.true_length."""
    small = (geo < G.TLIMIT_MIN2) | (geo <= lam1 * G.TAUSMALL)
    x1 = jnp.where(geo < lam1, geo / lam1, 0.0)
    tl_log = jnp.where(geo < lam1, -lam1 * jnp.log1p(-x1), jnp.inf)
    pos = par1 > 0
    p1 = jnp.where(pos, par1, 1.0)
    par3 = 1.0 + 1.0 / (p1 * lam1)
    x = p1 * par3 * geo
    xs = jnp.where(x < 1.0, x, 0.0)
    tl_pow = jnp.where(x < 1.0, -jnp.expm1(jnp.log1p(-xs) / par3) / p1, rng_mm)
    tl = jnp.where(pos, tl_pow, tl_log)
    tl = jnp.where(jnp.isfinite(tl) & (tl >= geo) & (tl <= t), tl, geo)
    return jnp.where(small, geo, tl)


def scatters(t, rng_mm):
    """emsc_gs.scatters."""
    return (t > G.GEOM_MIN) & (t < rng_mm)


def to_frame(d, local):
    """Local vectors in the frame whose z axis is d (CLHEP rotateUz)."""
    return rotate_uz(d, local)
