"""JAX twin of ufluct: Geant4 EM option 0's e+- loss fluctuations (G4UniversalFluctuation's one-level SampleGlandz)
for fixed-shape lanes inside a caller's jitted step.

The Poisson counts are drawn by inverse CDF in a fixed ``K``-round loop (their means here are at most NMAXCONT = 8:
above it the excitation part is Gaussian, and the ionisation part keeps 8 a3 / (8 + a3) < 8 as a Poisson count), and
SampleGauss's rejection loop is replaced by the inverse CDF of the same truncated Gauss (one uniform per lane): the
same distributions as the NumPy reference, not the same draws. Computes in the dtype of ``mean``.
"""
import jax
import jax.numpy as jnp
from jax import lax

from . import precision as dprec
from .ufluct import MINLOSS, NMAXCONT, ion_split, params

dprec.register(__name__)

__all__ = ["K_POISSON", "sample_gauss", "sample_universal"]

K_POISSON = 32


def sample_gauss(u, eav, sig2):
    """SampleGauss from one uniform per lane: uniform in [0, 2 eav] if eav < sig/4, else the Gauss truncated to
    [0, 2 eav] by inverse CDF (replaces the rejection loop; same distribution)."""
    from jax.scipy.special import ndtr, ndtri

    sig = jnp.sqrt(jnp.maximum(sig2, 0.0))
    flat = eav < 0.25 * sig
    b = jnp.where(sig2 > 0, eav / jnp.where(sig2 > 0, sig, 1.0), 1.0)
    pa = ndtr(-b)
    z = jnp.clip(ndtri(pa + u * (1 - 2 * pa)), -b, b)
    return jnp.where(flat, eav + (2 * u - 1) * eav, jnp.where(sig2 > 0, eav + sig * z, 0.0))


def sample_universal(key, mean, cut, I, e0, K: int = K_POISSON):
    """Sampled e+- continuous loss [MeV] for mean loss ``mean`` and cut = min(tcut, Tmax) [MeV] (arrays of one shape;
    I and e0 [MeV] scalars). Returns ``mean`` itself where Geant4 does (mean < MINLOSS or cut <= e0)."""
    dt = mean.dtype
    sh = mean.shape
    cut, I, e0 = (jnp.asarray(x, dt) for x in (cut, I, e0))      # one dtype throughout (the loop carry's)
    u = (mean >= MINLOSS) & (cut > e0)
    tc = jnp.where(u, cut, 1.0)
    scaling = jnp.minimum(1.0 + 0.5e-3 / tc, 1.5)
    ml = jnp.where(u, mean, 0.0) / scaling
    a1, e1, a3, w1 = params(ml, tc, I, e0, jnp)
    cont1 = a1 > NMAXCONT
    eav = jnp.where(cont1, a1 * e1, 0.0)
    s2 = jnp.where(cont1, a1 * e1 * e1, 0.0)
    lam1 = jnp.where(cont1 | (a1 <= 0.0), 0.0, a1)
    alfa, alfa1, namean, p3 = ion_split(a3, w1, jnp)
    eav3 = namean * e0 * alfa1
    s23 = e0 * e0 * namean * (alfa - alfa1 * alfa1)
    w3 = alfa * e0
    has = (tc > w3) & (a3 > 0.0)
    w = jnp.where(has, (tc - w3) / tc, 0.0)
    lam3 = jnp.where(has, jnp.clip(p3, 0.0, None), 0.0)
    ks = jax.random.split(key, 5)
    uu = jax.random.uniform(ks[0], (2,) + sh, dt)
    lams = jnp.stack([lam1, lam3])

    def body(j, carry):
        pmf, cdf, k, ion = carry
        above = uu > cdf
        r = jax.random.uniform(jax.random.fold_in(ks[1], j), sh, dt)
        ion = ion + jnp.where(above[1], w3 / (1.0 - w * r), 0.0)
        pmf = pmf * lams / (j + 1)
        return pmf, cdf + pmf, k + above, ion

    pmf0 = jnp.exp(-lams)
    _, _, kk, ion = lax.fori_loop(0, K, body, (pmf0, pmf0, jnp.zeros((2,) + sh, jnp.int32), jnp.zeros(sh, dt)))
    rx = jax.random.uniform(ks[2], sh, dt)
    loss = jnp.where(kk[0] > 0, ((kk[0] + 1) - 2.0 * rx) * e1, 0.0)
    loss = loss + jnp.where(s2 > 0, sample_gauss(jax.random.uniform(ks[3], sh, dt), eav, s2), 0.0)
    loss = loss + ion
    loss = loss + jnp.where(s23 > 0, sample_gauss(jax.random.uniform(ks[4], sh, dt), eav3, s23), 0.0)
    return jnp.where(u, loss * scaling, mean).astype(dt)
