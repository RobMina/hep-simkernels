"""JAX twin of eannihil: positron annihilation as in Geant4 11.3.2 (G4eplusAnnihilation with its defaults).

In flight: G4eeToTwoGammaModel's Heitler cross section per electron, and two photons isotropic in the centre-of-mass
frame, boosted along the positron (``in_flight``); ``in_flight_from`` takes the centre-of-mass direction, so a caller
(or a test) can reuse its own draws. At rest: G4SimplePositronAtRestModel, two back-to-back photons of m_e c^2 in an
isotropic direction (``at_rest``). Energies in MeV, cross sections in mm2. The frame turn is CLHEP's rotateUz
(``musecondaries_jax.rotate_uz``).

Everything computes in the dtype of its inputs (float32 or float64) and traces into a caller's jitted step; lanes are
1-D in T and [n, 3] in directions. Draws use jax.random keys, so they differ from the NumPy sampler (eannihil); the
distributions do not, and given the same centre-of-mass direction the kinematics are those of the reference.
"""
import jax
import jax.numpy as jnp

from . import precision as dprec
from .eannihil import PI_RE2
from .eloss import ME
from .musecondaries_jax import rotate_uz

dprec.register(__name__)

__all__ = ["xsec_per_electron", "isotropic", "in_flight_from", "in_flight", "at_rest"]


def xsec_per_electron(T):
    """Heitler two-photon annihilation cross section per atomic electron [mm2] (ComputeCrossSectionPerElectron)."""
    T = jnp.maximum(T, 1e-6)
    tau = T / ME
    gam = tau + 1.0
    bg2 = tau * (tau + 2.0)                              # (gam - 1)(gam + 1) without the cancellation at low T
    bg = jnp.sqrt(bg2)
    return PI_RE2 * ((gam * gam + 4 * gam + 1.0) * jnp.log(gam + bg) - (gam + 3.0) * bg) / (bg2 * (gam + 1.0))


def isotropic(u1, u2):
    """Unit vectors [n, 3] from two uniforms per lane, as eannihil._isotropic: cos = 2 u1 - 1, phi = 2 pi u2."""
    cost = 2 * u1 - 1
    sint = jnp.sqrt((1 - cost) * (1 + cost))
    phi = 2 * jnp.pi * u2
    return jnp.stack([sint * jnp.cos(phi), sint * jnp.sin(phi), cost], axis=1)


def in_flight_from(T, d, n):
    """Two photons of positrons of kinetic energy T [n] and unit direction d [n, 3] annihilating on free electrons at
    rest, given each pair's centre-of-mass direction n [n, 3]: (energies [n, 2], directions [n, 2, 3])."""
    etot = T + 2 * ME
    p = jnp.sqrt(T * (T + 2 * ME))
    half = jnp.sqrt(0.5 * ME * etot)                    # photon energy in the CMS: sqrt(etot^2 - p^2) / 2, exactly
    beta = p / etot
    gam = etot / (2 * half)
    e1 = gam * half * (1 + beta * n[:, 2])
    k1 = jnp.stack([half * n[:, 0], half * n[:, 1], gam * half * (n[:, 2] + beta)], axis=1)
    k1 = rotate_uz(d, k1)
    k2 = p[:, None] * d - k1
    e2 = etot - e1
    dirs = jnp.stack([k1 / jnp.linalg.norm(k1, axis=1, keepdims=True),     # |k1| = e1 (renormalised: float32)
                      k2 / jnp.linalg.norm(k2, axis=1, keepdims=True)], axis=1)
    return jnp.stack([e1, e2], axis=1), dirs


def in_flight(key, T, d):
    """in_flight_from with the centre-of-mass direction drawn from ``key`` (two uniforms per lane, in T's dtype)."""
    k1, k2 = jax.random.split(key)
    return in_flight_from(T, d, isotropic(jax.random.uniform(k1, T.shape, T.dtype),
                                          jax.random.uniform(k2, T.shape, T.dtype)))


def at_rest(key, n, dtype):
    """Two back-to-back photons of m_e c^2 per stopped positron: (energies [n, 2], directions [n, 2, 3])."""
    k1, k2 = jax.random.split(key)
    u = isotropic(jax.random.uniform(k1, (n,), dtype), jax.random.uniform(k2, (n,), dtype))
    return jnp.full((n, 2), ME, dtype), jnp.stack([u, -u], axis=1)
