"""JAX twin of eloss.dedx_restricted and eloss.sample_loss (Geant4 11.3.2 Urban fluctuations), jit-able, float32 and
float64.

Same physics branches as eloss.py; the numpy module stays the default. How the eloss.py constructs map to JAX
(see docs/gpu_port.md; branch structure as in Celeritas EnergyLossUrbanDistribution/Gaussian/Gamma):
  * numpy Generator -> explicit jax.random keys, one subkey per random quantity; same key -> bit-identical output;
  * boolean-mask assignment -> every branch evaluated on the full array, selected with jnp.where (fixed shapes);
  * truncated-Gauss rejection loop -> exact inverse-CDF sampling of the Gauss truncated to [0, 2 eav] (ndtri);
  * gamma (Bohr regime with mean/sigma < 2) -> Marsaglia-Tsang with a fixed number of rounds (+ alpha<1 boost);
  * Poisson counts + np.repeat/bincount -> inverse-CDF Poisson in a fixed K-round fori_loop that also sums the
    ionisation terms of the first k rounds. All Poisson means are <= 8 (excitations: Gaussian above _NMAXCONT; the
    ionisation count after the continuous part is 8 a3 / (8 + a3) < 8, computed in closed form), so K = 32
    truncates with P < 1e-10.
Materials: a Material (closed over, constants folded) or MatConsts (pytree of scalars or per-step arrays).
delta_rate / delta_sum: delta electrons above a cut (eloss.delta_rate_per_mm, eloss.sample_deltas summed per track).
corrections (opt-in, as eloss): dedx_restricted / sample_loss take corrections=True (Material) or a mucorr_jax plan
(any materials; MatConsts callers pass the plan of the same material, mixed-material MatConsts a mucorr_jax.Lanes)
and charge; delta_rate / delta_sum
take corrections=True for the radiative factor (mucorr_jax).
sample_loss_rounds: the same sampler with its random rounds batched (no K-trip loop), paired to rounding.
Precision: every kernel computes in the dtype of its inputs (precision.float_of; the device float inside a
precision.jit kernel). With float32 inputs the traced program holds no float64 operation, also with per-step MatConsts
built in float64 (stack_consts): the constants are cast to the compute dtype. tests/test_eloss_jax_float32.py checks
that and the float32 against float64 agreement.
CLI: python3 -m hepsimkernels.eloss_jax --bench [--n N ...]  (default 1e5 and 1e6 steps)
"""
from functools import partial
from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.special import ndtr, ndtri

from .eloss import ME, MMU, P_FLOOR, TWOLN10, TWOPI_MC2_RCL2, _A0, _BOHR_MIN, _FW, _MINLOSS, _NMAXCONT, _RATE
from . import mucorr_jax as MC
from . import precision as dprec

jax.config.update("jax_enable_x64", True)

K_POISSON = 32      # fixed Poisson rounds (all means <= 8: truncation probability < 1e-10)
GAMMA_ROUNDS = 10   # Marsaglia-Tsang rounds (acceptance >= 0.95 per round: unaccepted < 1e-12)


class MatConsts(NamedTuple):
    """Material constants used by the sampler (MeV, mm); fields may be scalars or arrays broadcastable to the steps."""
    I: object
    ne: object
    C: object
    X0: object
    X1: object
    a: object
    m: object
    d0: object
    f1: object
    f2: object
    e1: object
    e2: object
    e0: object


def consts(mat):
    """Material -> MatConsts (Python floats, weak-typed in the device kernels); MatConsts pass through."""
    if isinstance(mat, MatConsts):
        return mat
    C, X0, X1, a, m, d0 = mat.density_params()
    f = mat.fluct_params()
    return MatConsts(*(float(v) for v in (mat.I_eV * 1e-6, mat.electron_density_per_mm3, C, X0, X1, a, m, d0,
                                                 f["f1"], f["f2"], f["e1"], f["e2"], f["e0"])))


def _consts_as(c, dt):
    """MatConsts with every field in the compute dtype dt (per-step float64 arrays from stack_consts included)."""
    return MatConsts(*(jnp.asarray(v, dt) for v in c))


def stack_consts(mats, index):
    """Per-step MatConsts from a list of materials and an integer material index per step (mixed-material batches)."""
    cs = [consts(m) for m in mats]
    return MatConsts(*(jnp.asarray(np.array([getattr(c, f) for c in cs]))[jnp.asarray(index)] for f in MatConsts._fields))


def kinematics(p, mass=MMU):
    """|p| [MeV/c] -> (kinetic energy, beta^2, beta*gamma squared, gamma, Tmax); p is clamped at P_FLOOR."""
    p = jnp.maximum(jnp.asarray(p, dprec.float_of(p)), P_FLOOR)
    e = jnp.sqrt(p * p + mass * mass)
    gam = e / mass
    bg2 = (p / mass) ** 2
    beta2 = bg2 / (gam * gam)
    ratio = ME / mass
    tmax = 2 * ME * bg2 / (1 + 2 * gam * ratio + ratio * ratio)
    return e - mass, beta2, bg2, gam, tmax


def _density_correction(c, bg2):
    x = jnp.log(bg2) / TWOLN10
    y = jnp.where(x >= c.X1, TWOLN10 * x - c.C, TWOLN10 * x - c.C + c.a * jnp.clip(c.X1 - x, 0, None) ** c.m)
    low = jnp.where(c.d0 > 0, c.d0 * jnp.exp(TWOLN10 * (x - c.X0)), 0.0)
    return jnp.where(x < c.X0, low, y)


def _dedx(c, p, tcut, mass, corr=None, charge=None):
    tkin, beta2, bg2, gam, tmax = kinematics(p, mass)
    cut = jnp.minimum(tcut, tmax)
    d = jnp.log(2 * ME * bg2 * cut / (c.I * c.I)) - (1 + cut / tmax) * beta2
    d = d + (0.5 * cut / (tkin + mass)) ** 2
    d = d - _density_correction(c, bg2)
    if corr is not None:
        d = d + MC.bracket(corr, jnp.maximum(p, P_FLOOR), tcut, charge, mass)
    return jnp.maximum(d * TWOPI_MC2_RCL2 * c.ne / beta2, 0.0)


_dedx_jit = jax.jit(_dedx)   # shared kernel: computes in the dtype of its inputs (dprec.float_of)


def _corr_plan(mat, corrections):
    """corrections -> plan or None: False/None -> None, True -> mucorr_jax.plan(mat) (a Material), a plan passes
    through. A plan belongs to one material; mixed-material MatConsts (stack_consts) take a mucorr_jax.Lanes."""
    if corrections is None or corrections is False:
        return None
    if corrections is True:
        if isinstance(mat, MatConsts):
            raise ValueError("corrections=True needs a Material; with MatConsts pass mucorr_jax.plan(material)")
        return MC.plan(mat)
    return corrections


def dedx_restricted(mat, p, tcut, mass=MMU, corrections=False, charge=None):
    """Restricted mean energy loss [MeV/mm] for delta electrons below tcut [MeV] (jit-able; jnp array out).
    corrections: False, True (mat a Material) or a mucorr_jax plan: adds the G4MuBetheBlochModel corrections
    (eloss.dedx_restricted); charge in units of e, None for the charge-even terms only."""
    dt = dprec.float_of(p)
    corr = _corr_plan(mat, corrections)
    if corr is None:
        return _dedx_jit(_consts_as(consts(mat), dt), jnp.asarray(p, dt), jnp.asarray(tcut, dt),
                         jnp.asarray(mass, dt))
    corr = MC.cast(corr, dt)
    return _dedx_jit(_consts_as(consts(mat), dt), jnp.asarray(p, dt), jnp.asarray(tcut, dt), jnp.asarray(mass, dt),
                     corr, None if charge is None else jnp.asarray(charge, dt))


def _gauss_clipped(u, eav, sig2):
    """G4UniversalFluctuation::SampleGauss from one uniform: uniform in [0, 2 eav] if eav < sig/4, else exact
    inverse-CDF Gauss truncated to [0, 2 eav] (replaces the rejection loop)."""
    sig = jnp.sqrt(jnp.maximum(sig2, 0.0))
    flat = eav < 0.25 * sig
    b = jnp.where(sig2 > 0, eav / jnp.where(sig2 > 0, sig, 1.0), 1.0)
    pa = ndtr(-b)
    z = jnp.clip(ndtri(pa + u * (1 - 2 * pa)), -b, b)
    return jnp.where(flat, eav + (2 * u - 1) * eav, jnp.where(sig2 > 0, eav + sig * z, 0.0))


def _gamma_fixed(key, alpha, rounds, unroll=False):
    """Gamma(alpha, 1) by Marsaglia-Tsang with a fixed number of rounds; alpha < 1 via the U^(1/alpha) boost.
    unroll: unroll the rounds in the compiled kernel (same draws; no device loop)."""
    kb, kr = jax.random.split(key)
    a1 = jnp.where(alpha < 1, alpha + 1, alpha)
    d = a1 - 1.0 / 3.0
    cc = 1.0 / jnp.sqrt(9 * d)

    def body(i, carry):
        val, done = carry
        kn, ku = jax.random.split(jax.random.fold_in(kr, i))
        x = jax.random.normal(kn, alpha.shape, alpha.dtype)
        v = (1 + cc * x) ** 3
        lu = jnp.log(jax.random.uniform(ku, alpha.shape, alpha.dtype, minval=dprec.tiny_of(alpha.dtype)))
        ok = (v > 0) & (lu < 0.5 * x * x + d - d * v + d * jnp.log(jnp.where(v > 0, v, 1.0)))
        take = ok & ~done
        return jnp.where(take, d * v, val), done | ok

    val, _ = lax.fori_loop(0, rounds, body, (d, jnp.zeros(alpha.shape, bool)), **({"unroll": True} if unroll else {}))
    ub = jax.random.uniform(kb, alpha.shape, alpha.dtype, minval=dprec.tiny_of(alpha.dtype))
    return jnp.where(alpha < 1, val * ub ** (1 / jnp.where(alpha > 0, alpha, 1.0)), val)


def _ion_split(a3, w1):
    """Ionisation continuous/Poisson split (G4UniversalFluctuation, a3 > _NMAXCONT): (alfa, alfa1, namean, p3).

    G4 computes namean = a3 w1 (alfa-1) / ((w1-1) alfa) and p3 = a3 - namean, which is algebraically
    namean = a3^2 / (_NMAXCONT + a3), p3 = _NMAXCONT a3 / (_NMAXCONT + a3) < _NMAXCONT; the G4 form cancels
    catastrophically for w1 -> 1 (p3 up to ~30 at w1 - 1 = 1e-12), the closed form is used so p3 < 8 holds exactly.
    """
    cont = a3 > _NMAXCONT
    alfa = jnp.where(cont, w1 * (_NMAXCONT + a3) / (w1 * _NMAXCONT + a3), 1.0)
    am1 = jnp.where(cont, a3 * (w1 - 1) / (w1 * _NMAXCONT + a3), 1.0)  # alfa - 1 without cancellation
    am1 = jnp.where(am1 > 0, am1, 1.0)
    alfa1 = jnp.where(cont, jnp.where(am1 < 1e-8, 1 + 0.5 * am1, alfa * jnp.log1p(am1) / am1), 0.0)
    p3 = jnp.where(cont, _NMAXCONT * a3 / (_NMAXCONT + a3), a3)
    namean = jnp.where(cont, a3 - p3, 0.0)
    return alfa, alfa1, namean, p3


@partial(jax.jit, static_argnames=("K", "gamma_rounds", "gaussian", "unroll"))   # shared kernel: dtype of its inputs
def _sample(key, c, p, length, tcut, mass, K=K_POISSON, gamma_rounds=GAMMA_ROUNDS, mean=None, tmax=None,
            gaussian=True, unroll=False):
    """Urban/Gaussian/Gamma loss sample. unroll (opt-in): the fixed-trip Poisson and Gamma loops are unrolled in the
    compiled kernel, the same draws and arithmetic; on a GPU a loop inside an iterated kernel otherwise runs one
    device launch per trip."""
    dt = dprec.float_of(p)
    p = jnp.asarray(p, dt)
    p, length, tcut = jnp.broadcast_arrays(p, jnp.asarray(length, dt), jnp.asarray(tcut, dt))
    c = MatConsts(*(jnp.broadcast_to(jnp.asarray(v, dt), p.shape) for v in c))
    sh = p.shape
    ks = jax.random.split(key, 9)
    tkin, beta2, bg2, gam, tmax_mu = kinematics(p, mass)
    # tmax: caller's largest transfer (e+-: T/2 Moller, T Bhabha); gaussian=False skips the Gaussian/Gamma regime (e+-)
    tmax = tmax_mu if tmax is None else jnp.broadcast_to(jnp.asarray(tmax, dt), sh)
    cut = jnp.minimum(tcut, tmax)
    # mean: caller-supplied mean loss (e.g. range-integrated, as G4VEnergyLossProcess for long steps)
    mean = _dedx(c, p, tcut, mass) * length if mean is None else jnp.broadcast_to(jnp.asarray(mean, dt), sh)
    # Gaussian/Gamma regime: many collisions, cut close to tmax
    bohr = (mean >= _BOHR_MIN * cut) & (tmax <= 2 * cut)
    if not gaussian:
        bohr = jnp.zeros_like(bohr)
    siga = jnp.sqrt(jnp.clip((tmax / beta2 - 0.5 * cut) * TWOPI_MC2_RCL2 * length * c.ne, 0, None))
    sn = mean / jnp.where(siga > 0, siga, 1)
    gs = bohr & (sn >= 2)
    gm = bohr & (sn < 2)
    x_gs = _gauss_clipped(jax.random.uniform(ks[0], sh, dt), mean, siga ** 2)
    neff = jnp.where(gm, sn * sn, 1.0)
    x_gm = mean * _gamma_fixed(ks[1], neff, gamma_rounds, unroll) / neff
    # Urban model for the rest (inputs made safe outside u so every lane stays finite)
    u = ~bohr & (mean >= _MINLOSS) & (cut > c.e0)
    tc = jnp.where(u, cut, 1.0)
    scaling = jnp.minimum(1 + 0.5e-3 / tc, 1.5)
    ml = jnp.where(u, mean, 0.0) / scaling
    w2 = jnp.where(tc > c.I, jnp.log(2 * ME * beta2 * gam ** 2) - beta2, 0.0)
    lnI, lne1, lne2 = jnp.log(c.I), jnp.log(c.e1), jnp.log(c.e2)
    ok = (tc > c.I) & (w2 > lnI)
    full = ok & (w2 > lne2)
    C = ml * (1 - _RATE) / jnp.where(w2 > lnI, w2 - lnI, 1)
    a1 = jnp.where(full, C * c.f1 * (w2 - lne1) / c.e1, jnp.where(ok, ml * (1 - _RATE) / c.e1, 0.0))
    a2 = jnp.where(full, C * c.f2 * (w2 - lne2) / c.e2, 0.0)
    small = ok & (a1 < _A0)
    fwnow = jnp.where(small, 0.5 + (_FW - 0.5) * jnp.sqrt(jnp.clip(a1, 0, None) / _A0), _FW)
    e1 = jnp.where(ok, c.e1 * fwnow, c.e1)
    a1 = jnp.where(ok, a1 / fwnow, a1)
    e2 = c.e2
    w1 = tc / c.e0
    lw1 = jnp.log(jnp.where(w1 > 1, w1, 2.0))
    a3 = _RATE * ml * (tc - c.e0) / (c.e0 * tc * lw1)
    a3 = jnp.where(a1 + a2 <= 0, a3 / _RATE, a3)
    # excitation: Gaussian (continuous) part above _NMAXCONT, Poisson below
    cont1, cont2 = a1 > _NMAXCONT, a2 > _NMAXCONT
    eav = jnp.where(cont1, a1 * e1, 0.0) + jnp.where(cont2, a2 * e2, 0.0)
    s2 = jnp.where(cont1, a1 * e1 * e1, 0.0) + jnp.where(cont2, a2 * e2 * e2, 0.0)
    lam1 = jnp.where(cont1 | (a1 <= 0), 0.0, a1)
    lam2 = jnp.where(cont2 | (a2 <= 0), 0.0, a2)
    # ionisation: continuous part above _NMAXCONT, the rest as Poisson count of 1/E^2 terms
    cont = a3 > _NMAXCONT
    alfa, alfa1, namean, p3 = _ion_split(a3, w1)
    eav3 = namean * c.e0 * alfa1
    s23 = c.e0 * c.e0 * namean * (alfa - alfa1 * alfa1)
    w3 = alfa * c.e0
    has = tc > w3
    w = jnp.where(has, (tc - w3) / tc, 0.0)
    lam3 = jnp.where(has, jnp.clip(p3, 0, None), 0.0)
    # one fixed-trip loop: inverse-CDF Poisson counts for lam1, lam2, lam3 and the sum of the first n3 ionisation terms
    uu = jax.random.uniform(ks[2], (3,) + sh, dt)
    kr = ks[3]
    lams = jnp.stack([lam1, lam2, lam3])

    def body(j, carry):
        pmf, cdf, k, ion = carry
        above = uu > cdf
        r = jax.random.uniform(jax.random.fold_in(kr, j), sh, dt)
        ion = ion + jnp.where(above[2], w3 / (1 - w * r), 0.0)
        pmf = pmf * lams / (j + 1)
        return pmf, cdf + pmf, k + above, ion

    pmf0 = jnp.exp(-lams)
    _, _, kk, ion = lax.fori_loop(0, K, body, (pmf0, pmf0, jnp.zeros((3,) + sh, jnp.int32), jnp.zeros(sh, dt)),
                                  **({"unroll": True} if unroll else {}))
    rx = jax.random.uniform(ks[4], (2,) + sh, dt)
    loss = jnp.where(kk[0] > 0, ((kk[0] + 1) - 2 * rx[0]) * e1, 0.0)
    loss = loss + jnp.where(kk[1] > 0, ((kk[1] + 1) - 2 * rx[1]) * e2, 0.0)
    loss = loss + jnp.where(s2 > 0, _gauss_clipped(jax.random.uniform(ks[5], sh, dt), eav, s2), 0.0)
    loss = loss + ion
    loss = loss + jnp.where(s23 > 0, _gauss_clipped(jax.random.uniform(ks[6], sh, dt), eav3,
                                                    jnp.where(s23 > 0, s23, 0.0)), 0.0)
    out = jnp.where(gs, x_gs, jnp.where(gm, x_gm, mean))
    # the ionisation sum above accumulates in the compute dtype (a float32 kernel holds no float64 accumulator)
    return jnp.where(u, loss * scaling, out).astype(dt)


def sample_loss_electron(key, mat, T, length, cut, mean, positron=False, K=K_POISSON, unroll=False):
    """Urban fluctuation of the continuous e-/e+ loss `mean` [MeV] over `length` [mm] at kinetic energy T: the
    eioni.continuous_loss counterpart (tmax = T/2 or T, cut = min(tcut, tmax), no Gaussian/Gamma regime). unroll:
    as _sample (opt-in)."""
    dt = dprec.float_of(T, mean)
    T = jnp.asarray(T, dt)
    p = jnp.sqrt(T * (T + 2 * ME))
    tmax = T if positron else 0.5 * T
    return _sample(key, _consts_as(consts(mat), dt), p, length, jnp.minimum(jnp.asarray(cut, dt), tmax),
                   jnp.asarray(ME, dt), K=K, mean=jnp.asarray(mean, dt), tmax=tmax, gaussian=False,
                   **({"unroll": True} if unroll else {}))


def sample_loss(key, mat, p, length, tcut, mass=MMU, K=K_POISSON, mean=None, corrections=False, charge=None):
    """Sampled restricted energy loss [MeV] over `length` [mm] (arrays broadcast to p's shape), G4 Urban model.

    key: jax.random key; mat: Material or MatConsts. jit-able (close over a Material, or pass MatConsts as arrays).
    mean: optional mean loss [MeV] replacing dE/dx(p) * length (the fluctuation width still uses p, length, tcut).
    corrections, charge: as dedx_restricted, for the mean (not with mean=: a caller-supplied mean carries its own
    corrections).
    """
    dt = dprec.float_of(p)
    if mean is not None and _corr_plan(mat, corrections) is not None:
        raise ValueError("sample_loss: pass corrections or mean, not both")
    if _corr_plan(mat, corrections) is not None:
        mean = dedx_restricted(mat, p, tcut, mass, corrections, charge) * jnp.asarray(length, dt)
    return _sample(key, _consts_as(consts(mat), dt), p, length, jnp.asarray(tcut, dt), jnp.asarray(mass, dt), K=K,
                   mean=mean)


# --- round-batched sampler -------------------------------------------------------------------------------------------
# The same Urban/Gauss/Gamma physics, material constants, split(key, 9) layout, fold_in round streams, K-round capped
# Poisson and Gamma rounds as _sample; only the scheduling changes, for GPUs: the random rounds are drawn in one batched
# operation, the small Poisson PMF/CDF recurrence is fully unrolled, and compare/count/reduce run over the round axis
# (no K-trip loop per call). Gamma proposals are evaluated in parallel and the first accepted round wins (the draws of
# _gamma_fixed); a scalar condition skips the Gamma work when no lane needs it. The ionisation terms are summed by a
# parallel reduction in the compute dtype (_sample sums them in a sequential loop), so the result is paired with
# sample_loss to rounding, not bit for bit (float64: rtol 2e-12, atol 2e-13 MeV). Temporary storage O(K x batch).

def _round_keys(key, rounds):
    """fold_in(key, i) for i < rounds, vectorized (the round substreams of _sample, never split(key, rounds))."""
    return jax.vmap(lambda i: jax.random.fold_in(key, i))(jnp.arange(rounds, dtype=jnp.int32))


def _gamma_parallel(key, alpha, rounds=GAMMA_ROUNDS):
    """_gamma_fixed's draws with the rounds evaluated at once: the first accepted round wins."""
    dt = alpha.dtype
    kb, kr = jax.random.split(key)
    a1 = jnp.where(alpha < 1, alpha + 1, alpha)
    d = a1 - 1.0 / 3.0
    cc = 1.0 / jnp.sqrt(9 * d)
    if rounds:
        keys = jax.vmap(jax.random.split)(_round_keys(kr, rounds))
        x = jax.vmap(lambda k: jax.random.normal(k, alpha.shape, dt))(keys[:, 0])
        lu = jnp.log(jax.vmap(lambda k: jax.random.uniform(k, alpha.shape, dt, minval=dprec.tiny_of(dt)))(keys[:, 1]))
        v = (1 + cc * x) ** 3
        ok = (v > 0) & (lu < 0.5 * x * x + d - d * v + d * jnp.log(jnp.where(v > 0, v, 1.0)))
        first = jnp.argmax(ok, axis=0)
        val = jnp.take_along_axis(d * v, first[None], axis=0)[0]
        val = jnp.where(jnp.any(ok, axis=0), val, d)
    else:
        val = d
    ub = jax.random.uniform(kb, alpha.shape, dt, minval=dprec.tiny_of(dt))
    return jnp.where(alpha < 1, val * ub ** (1 / jnp.where(alpha > 0, alpha, 1.0)), val)


def _poisson_cdfs(lams, K=K_POISSON):
    """CDF[j] = P(N <= j), j < K, in _sample's arithmetic order (an unrolled recurrence: no log-PMF, cumprod or
    reassociated prefix sums, so near-boundary Poisson decisions are kept)."""
    if K == 0:
        return jnp.zeros((0,) + lams.shape, lams.dtype)
    pmf0 = jnp.exp(-lams)

    def cdf_step(carry, j):
        pmf, cdf = carry
        nxt = pmf * lams / (j + 1)
        return (nxt, cdf + nxt), cdf

    _, cdfs = lax.scan(cdf_step, (pmf0, pmf0), jnp.arange(K), unroll=K)
    return cdfs


def _poisson_ion(key, lams, uu, w3, w, K=K_POISSON):
    """_sample's capped inverse-CDF Poisson counts and ionisation sum, rounds compared, drawn and reduced at once."""
    if K == 0:
        return jnp.zeros(lams.shape, jnp.int32), jnp.zeros(w3.shape, w3.dtype)
    above = uu[None] > _poisson_cdfs(lams, K)
    r = jax.vmap(lambda k: jax.random.uniform(k, w3.shape, w3.dtype))(_round_keys(key, K))
    ion = jnp.sum(jnp.where(above[:, 2], w3 / (1 - w * r), 0.0), axis=0)
    return jnp.sum(above, axis=0, dtype=jnp.int32), ion


@partial(jax.jit, static_argnames=("K", "gamma_rounds"))   # shared kernel: dtype of its inputs
def _sample_rounds(key, c, p, length, tcut, mass, K=K_POISSON, gamma_rounds=GAMMA_ROUNDS, mean=None):
    dt = dprec.float_of(p)
    p = jnp.asarray(p, dt)
    p, length, tcut = jnp.broadcast_arrays(p, jnp.asarray(length, dt), jnp.asarray(tcut, dt))
    c = MatConsts(*(jnp.broadcast_to(jnp.asarray(v, dt), p.shape) for v in c))
    sh = p.shape
    ks = jax.random.split(key, 9)
    tkin, beta2, bg2, gam, tmax = kinematics(p, mass)
    cut = jnp.minimum(tcut, tmax)
    mean = _dedx(c, p, tcut, mass) * length if mean is None else jnp.broadcast_to(jnp.asarray(mean, dt), sh)
    bohr = (mean >= _BOHR_MIN * cut) & (tmax <= 2 * cut)
    siga = jnp.sqrt(jnp.clip((tmax / beta2 - 0.5 * cut) * TWOPI_MC2_RCL2 * length * c.ne, 0, None))
    sn = mean / jnp.where(siga > 0, siga, 1)
    gs = bohr & (sn >= 2)
    gm = bohr & (sn < 2)
    x_gs = _gauss_clipped(jax.random.uniform(ks[0], sh, dt), mean, siga ** 2)
    neff = jnp.where(gm, sn * sn, 1.0)
    x_gm = lax.cond(jnp.any(gm), lambda: mean * _gamma_parallel(ks[1], neff, gamma_rounds) / neff,
                    lambda: jnp.zeros(sh, dt))
    u = ~bohr & (mean >= _MINLOSS) & (cut > c.e0)
    tc = jnp.where(u, cut, 1.0)
    scaling = jnp.minimum(1 + 0.5e-3 / tc, 1.5)
    ml = jnp.where(u, mean, 0.0) / scaling
    w2 = jnp.where(tc > c.I, jnp.log(2 * ME * beta2 * gam ** 2) - beta2, 0.0)
    lnI, lne1, lne2 = jnp.log(c.I), jnp.log(c.e1), jnp.log(c.e2)
    ok = (tc > c.I) & (w2 > lnI)
    full = ok & (w2 > lne2)
    C = ml * (1 - _RATE) / jnp.where(w2 > lnI, w2 - lnI, 1)
    a1 = jnp.where(full, C * c.f1 * (w2 - lne1) / c.e1, jnp.where(ok, ml * (1 - _RATE) / c.e1, 0.0))
    a2 = jnp.where(full, C * c.f2 * (w2 - lne2) / c.e2, 0.0)
    small = ok & (a1 < _A0)
    fwnow = jnp.where(small, 0.5 + (_FW - 0.5) * jnp.sqrt(jnp.clip(a1, 0, None) / _A0), _FW)
    e1 = jnp.where(ok, c.e1 * fwnow, c.e1)
    a1 = jnp.where(ok, a1 / fwnow, a1)
    e2 = c.e2
    w1 = tc / c.e0
    lw1 = jnp.log(jnp.where(w1 > 1, w1, 2.0))
    a3 = _RATE * ml * (tc - c.e0) / (c.e0 * tc * lw1)
    a3 = jnp.where(a1 + a2 <= 0, a3 / _RATE, a3)
    cont1, cont2 = a1 > _NMAXCONT, a2 > _NMAXCONT
    eav = jnp.where(cont1, a1 * e1, 0.0) + jnp.where(cont2, a2 * e2, 0.0)
    s2 = jnp.where(cont1, a1 * e1 * e1, 0.0) + jnp.where(cont2, a2 * e2 * e2, 0.0)
    lam1 = jnp.where(cont1 | (a1 <= 0), 0.0, a1)
    lam2 = jnp.where(cont2 | (a2 <= 0), 0.0, a2)
    alfa, alfa1, namean, p3 = _ion_split(a3, w1)
    eav3 = namean * c.e0 * alfa1
    s23 = c.e0 * c.e0 * namean * (alfa - alfa1 * alfa1)
    w3 = alfa * c.e0
    has = tc > w3
    w = jnp.where(has, (tc - w3) / tc, 0.0)
    lam3 = jnp.where(has, jnp.clip(p3, 0, None), 0.0)
    uu = jax.random.uniform(ks[2], (3,) + sh, dt)
    kk, ion = _poisson_ion(ks[3], jnp.stack([lam1, lam2, lam3]), uu, w3, w, K)
    rx = jax.random.uniform(ks[4], (2,) + sh, dt)
    loss = jnp.where(kk[0] > 0, ((kk[0] + 1) - 2 * rx[0]) * e1, 0.0)
    loss = loss + jnp.where(kk[1] > 0, ((kk[1] + 1) - 2 * rx[1]) * e2, 0.0)
    loss = loss + jnp.where(s2 > 0, _gauss_clipped(jax.random.uniform(ks[5], sh, dt), eav, s2), 0.0)
    loss = loss + ion
    loss = loss + jnp.where(s23 > 0, _gauss_clipped(jax.random.uniform(ks[6], sh, dt), eav3,
                                                    jnp.where(s23 > 0, s23, 0.0)), 0.0)
    out = jnp.where(gs, x_gs, jnp.where(gm, x_gm, mean))
    return jnp.where(u, loss * scaling, out).astype(dt)


def sample_loss_rounds(key, mat, p, length, tcut, mass=MMU, K=K_POISSON, mean=None, corrections=False, charge=None):
    """sample_loss with the random rounds batched (see the section comment): the same draws, paired to rounding. Same
    arguments; usable as transport_jax.slab_loss(sampler=) and StepTransport(sampler=)."""
    dt = dprec.float_of(p)
    if mean is not None and _corr_plan(mat, corrections) is not None:
        raise ValueError("sample_loss_rounds: pass corrections or mean, not both")
    if _corr_plan(mat, corrections) is not None:
        mean = dedx_restricted(mat, p, tcut, mass, corrections, charge) * jnp.asarray(length, dt)
    return _sample_rounds(key, _consts_as(consts(mat), dt), p, length, jnp.asarray(tcut, dt), jnp.asarray(mass, dt),
                          K=K, mean=mean)


# --- delta electrons above a cut --------------------------------------------------------------------------------------

def delta_rate(mat, p, tcut, mass=MMU, corrections=False):
    """Mean number of delta electrons with T in [tcut, tmax] per mm: eloss.delta_rate_per_mm on the device (the total
    energy from p directly, sqrt(p^2 + m^2)). mat: Material or MatConsts; corrections=True adds Kokoulin's radiative
    correction (mucorr_jax.delta_rate_correction)."""
    dt = dprec.float_of(p)
    c = _consts_as(consts(mat), dt)
    p, tcut, mass = jnp.asarray(p, dt), jnp.asarray(tcut, dt), jnp.asarray(mass, dt)
    _, beta2, _, _, tmax = kinematics(p, mass)
    tot = jnp.sqrt(p * p + mass ** 2)
    t2 = jnp.where(tmax > tcut, tmax, 2 * tcut)
    integral = (1 / tcut - 1 / t2) - beta2 / tmax * jnp.log(t2 / tcut) + (t2 - tcut) / (2 * tot * tot)
    if corrections:
        integral = integral + MC.delta_rate_correction(jnp.maximum(p, P_FLOOR), tcut, mass)
    return jnp.where(tmax > tcut, TWOPI_MC2_RCL2 * c.ne / beta2 * integral, 0.)


def delta_sum(key, mat, p, length, tcut, mass=MMU, batch=32, corrections=False):
    """Summed kinetic energy [MeV] of the delta electrons above tcut along `length` [mm] per track: the device twin of
    eloss.sample_deltas followed by a per-track sum. A Poisson count (no cap), then 1/T^2 proposals with the
    spin-1/2 rejection weight (1 - beta^2 T/Tmax + T^2/(2E^2)) drawn `batch` at a time per track until every track
    has its count (no tail cap). Same law as sample_deltas, other random numbers; corrections=True adds the radiative
    factor and the corrected rate (sample_deltas(corrections=True))."""
    dt = dprec.float_of(p)
    p, tcut, mass = jnp.asarray(p, dt), jnp.asarray(tcut, dt), jnp.asarray(mass, dt)
    p, length = jnp.broadcast_arrays(p, jnp.asarray(length, dt))
    _, beta2, _, _, tmax = kinematics(p, mass)
    tot = jnp.sqrt(p * p + mass ** 2)
    kn, ke = jax.random.split(key)
    count = jax.random.poisson(kn, jnp.maximum(delta_rate(mat, p, tcut, mass, corrections) * length, 0.),
                               dtype=jnp.int32)

    def cond(state):
        return jnp.any(state[0] < count)

    def body(state):
        done, energy, stream = state
        stream, kr, ka = jax.random.split(stream, 3)
        shape = (batch,) + p.shape
        r = jax.random.uniform(kr, shape, dt)
        value = tcut * tmax / (tmax * (1 - r) + tcut * r)
        weight = 1 - beta2 * value / tmax + value * value / (2 * tot * tot)
        major = 1 + tmax * tmax / (2 * tot * tot)
        if corrections:
            f, grej = MC.delta_weight(value, tot, tmax, mass)
            weight, major = weight * f, major * grej
        accept = jax.random.uniform(ka, shape, dt) * major <= weight
        take = accept & (jnp.cumsum(accept, axis=0) <= (count - done)[None])
        energy = energy + jnp.sum(jnp.where(take, value, 0.), axis=0)
        return done + jnp.sum(take, axis=0, dtype=done.dtype), energy, stream

    return lax.while_loop(cond, body, (jnp.zeros_like(count), jnp.zeros_like(p), ke))[1]


def _bench(n, reps=3):
    """Samples/s of numpy eloss.sample_loss vs this module on the default JAX device, for three typical cases."""
    import time
    from . import eloss, materials as M
    gas = M.Material("StrawGas", 0.001696, 158.62097145526,
                     {"Ar": 0.784057035890315, "O": 0.15700963928136, "C": 0.0589333248283256})
    rng = np.random.default_rng(1)
    cases = [("straw gas 990 eV, 1-10 mm, 3 GeV/c", gas, np.full(n, 3000.0), rng.uniform(1, 10, n), 990e-6),
             ("polystyrene 87.2 keV, 20 mm, 0.3-10 GeV/c", M.POLYSTYRENE, np.geomspace(300, 1e4, n), 20.0, 0.0872),
             ("aluminium 1e9 cut, 5-50 mm, 0.2-3 GeV/c", M.ALUMINIUM, np.geomspace(200, 3e3, n),
              rng.uniform(5, 50, n), 1e9)]
    print(f"device: {jax.devices()[0]}, n = {n}")
    for name, mat, p, L, tc in cases:
        t = time.perf_counter()
        for _ in range(reps):
            eloss.sample_loss(rng, mat, p, L, tc)
        tn = (time.perf_counter() - t) / reps
        pj, Lj = jnp.asarray(p), jnp.asarray(np.broadcast_to(L, p.shape))
        t = time.perf_counter()
        sample_loss(jax.random.key(0), mat, pj, Lj, tc).block_until_ready()
        tcmp = time.perf_counter() - t
        t = time.perf_counter()
        for i in range(reps):
            sample_loss(jax.random.key(i + 1), mat, pj, Lj, tc).block_until_ready()
        tj = (time.perf_counter() - t) / reps
        print(f"{name:45s} numpy {n / tn:10.3e}/s  jax {n / tj:10.3e}/s  (first call incl. compile {tcmp:.2f} s)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--n", type=int, nargs="+", default=[100_000, 1_000_000])
    a = ap.parse_args()
    if a.bench:
        for n in a.n:
            _bench(n)
    else:
        ap.print_help()
