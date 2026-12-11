"""JAX twin of decays: isotropic directions, Lorentz boosts, the two-body rest-frame momentum and the two-body decay
in flight with a massless partner (pi -> mu nu), for fixed-shape lanes inside a caller's jitted step.

The functions trace into the caller's program and compute in the dtype they are given (`dtype`) or of their inputs.
With dtype=None, two_body_massless draws in precision.float_of(p): the device float inside a precision.jit kernel,
else the dtype of p (float32 p -> float32, float64 p -> float64), so eager and plain-jit callers get no mixed
dtypes; isotropic has no input array and draws in the device float (this module is registered with precision), so a
plain-jit caller passes its dtype. Inputs are 2-D lane stacks: p [N, 3], pv and P [n, 3].
Masses are Python floats, folded into the program as constants exactly as the caller's own arithmetic did. The
module does not change jax_enable_x64. Draws use jax.random keys, so they differ from the NumPy sampler (decays); the
distributions do not.
"""
import numpy as np

import jax
import jax.numpy as jnp

from . import precision as dprec

dprec.register(__name__)

__all__ = ["isotropic", "boost", "two_body_momentum", "two_body_massless"]


def _dtype(dtype):
    """dtype as a keyword, or none: with dtype=None precision's float32-mode sampler wrapper adds the device float as
    a keyword itself (a dtype=None keyword or positional argument would be given twice)."""
    return {} if dtype is None else {"dtype": dtype}


def isotropic(key, n, dtype=None):
    """n unit vectors uniform on the sphere, [n, 3]. Keys: split(key) -> (cos(theta), phi)."""
    k1, k2 = jax.random.split(key)
    c = 2 * jax.random.uniform(k1, (n,), **_dtype(dtype)) - 1
    s = jnp.sqrt(jnp.maximum(1 - c * c, 0.0))
    ph = 2 * jnp.pi * jax.random.uniform(k2, (n,), **_dtype(dtype))
    return jnp.stack([s * jnp.cos(ph), s * jnp.sin(ph), c], 1)


def boost(e, pv, P, E, M):
    """Lab momenta [n, 3] of particles with rest-frame energy e [n] and momentum pv [n, 3] in a system of momentum
    P [n, 3], energy E [n] and mass M [n] (decays.boost)."""
    b = P / E[:, None]
    g = E / M
    bp = jnp.sum(b * pv, axis=1)
    b2 = jnp.sum(b * b, axis=1)
    coef = jnp.where(b2 > 0, (g - 1) * bp / jnp.where(b2 > 0, b2, 1.0), 0.0) + g * e
    return pv + coef[:, None] * b


def two_body_momentum(M, m1, m2):
    """Daughter momentum of M -> m1 m2 at rest (M > m1 + m2); M, m1, m2 scalars or arrays."""
    return jnp.sqrt(jnp.maximum((M ** 2 - (m1 + m2) ** 2) * (M ** 2 - (m1 - m2) ** 2), 0.0)) / (2 * M)


def two_body_massless(key_cos, key_phi, p, m_parent, m_daughter, dtype=None, partner=False):
    """Daughter momenta [N, 3] (and the massless partner's if partner=True) of parents with momenta p [N, 3] and
    mass m_parent decaying isotropically to m_daughter + a massless partner (decays.two_body_massless).

    Draws: cos(theta) uniform in [-1, 1) from key_cos, phi uniform in [0, 2 pi) from key_phi, shape (N,), in dtype
    (precision.float_of(p) when None). p is 2-D, [N, 3]. m_parent and m_daughter are Python floats: the rest-frame
    energy jnp.hypot(pstar, m_daughter) stays a weakly typed JAX constant, as in the callers this replaced (a NumPy
    hypot could differ from XLA's in the last bit and would change their float64 draws)."""
    if dtype is None:
        dtype = dprec.float_of(p)
    shape = p.shape[:-1]
    costh = jax.random.uniform(key_cos, shape, minval=-1.0, maxval=1.0, **_dtype(dtype))
    phi = jax.random.uniform(key_phi, shape, minval=0.0, maxval=2 * np.pi, **_dtype(dtype))
    sinth = jnp.sqrt(jnp.maximum(1 - costh * costh, 0.0))
    dirn = jnp.stack([sinth * jnp.cos(phi), sinth * jnp.sin(phi), costh], 1)
    pstar = (m_parent - m_daughter) * (m_parent + m_daughter) / (2 * m_parent)
    rest = pstar * dirn
    ep = jnp.hypot(jnp.linalg.norm(p, axis=1), m_parent)
    proj = jnp.sum(p * rest, axis=1) / (ep + m_parent)
    daughter = rest + ((jnp.hypot(pstar, m_daughter) + proj) / m_parent)[:, None] * p
    if not partner:
        return daughter
    return daughter, -rest + ((pstar - proj) / m_parent)[:, None] * p
