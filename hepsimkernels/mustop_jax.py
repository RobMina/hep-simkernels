"""JAX twin of mustop: muons at rest as in Geant4 11.3.2 (mu+ decay, mu- capture or bound decay), for fixed-shape
lanes inside a caller's jitted step.

The material enters as host tables (``nucleus_tables``: per isotope the cumulative G4ElementSelector probability,
capture and bound decay rates and the K-level energy, computed by the NumPy reference), so the device does no table
lookups by (Z, A). Accept-reject loops run a fixed number of rounds and report the lanes that never accepted:

- the mu+ positron fraction Ee is drawn from its marginal Ee^2 (3 - 2 Ee) (rounds of an acceptance of 1/2). That is
  the marginal of G4MuonDecayChannel's nested loops, which the NumPy reference runs as written; x(1 - x) is negative
  above x = 1, so its xmax > 1 changes nothing;
- the bound-decay x from (3 - 2x) x^2 on [xmin, xmax] (acceptance about 1/2) in ``inner`` rounds, and the
  kinematic condition (T >= 0, neutrino-pair mass^2 >= 0) in ``outer`` rounds.

A lane fails after ``outer`` rounds with probability about q^outer, q being the share of the boosted Michel
spectrum below T = 0 (electron energy below m_e + 2K): q ~ 1e-5 in Al, ~0.1 in Pb and W, so the failure probability
grows steeply with Z. With the defaults (inner 32, outer 12) it is below about 1e-11 per lane up to Pb (the inner
loop adds 2^-32 per round). Compute in the dtype of the device float
(precision); draws use jax.random keys, so they differ from the NumPy sampler; the distributions do not."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import mustop as R
from . import precision as dprec
from .eloss import ME, MMU

dprec.register(__name__)

__all__ = ["NucleusTables", "nucleus_tables", "isotropic", "michel_fraction", "mu_plus_decay", "bound_electron",
           "mu_minus_at_rest"]


class NucleusTables(NamedTuple):
    cum: jnp.ndarray        # cumulative selection probability per isotope
    Z: jnp.ndarray
    A: jnp.ndarray
    capture: jnp.ndarray    # 1/ns
    decay: jnp.ndarray      # 1/ns
    K: jnp.ndarray          # K-shell binding energy [MeV]


def nucleus_tables(mat):
    """Device tables of material mat for mu_minus_at_rest (host NumPy arithmetic, float64 until moved)."""
    zs, As, cum = R.nucleus_weights(mat)
    return NucleusTables(dprec.dev(cum), jnp.asarray(zs), jnp.asarray(As), dprec.dev(R.capture_rate(zs, As)),
                         dprec.dev(R.bound_decay_rate(zs, As)), dprec.dev(R.k_level_energy(zs)))


def isotropic(u1, u2):
    """Unit vectors [..., 3]: cos = 2 u1 - 1, phi = 2 pi u2."""
    cost = 2 * u1 - 1
    sint = jnp.sqrt(jnp.maximum((1 - cost) * (1 + cost), 0))
    phi = 2 * jnp.pi * u2
    return jnp.stack([sint * jnp.cos(phi), sint * jnp.sin(phi), cost], axis=-1)


def _first(ok, values, axis):
    """Values of the first accepted round along axis, and whether any round accepted."""
    idx = jnp.argmax(ok, axis=axis)
    any_ok = ok.any(axis=axis)
    taken = jnp.take_along_axis(values, jnp.expand_dims(idx, axis), axis=axis)
    return jnp.squeeze(taken, axis), any_ok


def michel_fraction(key, n, rounds=32):
    """(Ee, accepted) of n mu+ decays: Ee from Ee^2 (3 - 2 Ee) on [0, 1]."""
    k1, k2 = jax.random.split(key)
    e = jax.random.uniform(k1, (n, rounds), dprec.FLOAT)
    u = jax.random.uniform(k2, (n, rounds), dprec.FLOAT)
    return _first(u <= e * e * (3 - 2 * e), e, 1)


def mu_plus_decay(key, n, rounds=32):
    """(time [ns], positron kinetic energy [MeV], direction [n, 3], accepted) of n mu+ decays at rest."""
    kt, ke, kd = jax.random.split(key, 3)
    t = -jnp.log(jax.random.uniform(kt, (n,), dprec.FLOAT, minval=dprec.TINY)) * R.MU_PLUS_LIFETIME_NS
    ee, ok = michel_fraction(ke, n, rounds)
    u = jax.random.uniform(kd, (n, 2), dprec.FLOAT)
    return t, ee * R.EMAX, isotropic(u[:, 0], u[:, 1]), ok


def _boost(E, p, beta):
    b2 = (beta * beta).sum(-1)
    gamma = 1 / jnp.sqrt(1 - b2)
    bp = (beta * p).sum(-1)
    gamma2 = jnp.where(b2 > 0, (gamma - 1) / jnp.where(b2 > 0, b2, 1), 0)
    return gamma * (E + bp), p + (gamma2 * bp + gamma * E)[..., None] * beta


def bound_electron(key, K, inner=32, outer=12):
    """(kinetic energy, direction [n, 3], accepted) of the decay electrons of mu- bound with energy K [n] [MeV]."""
    n = K.shape[0]
    kx, ka, km, ke = jax.random.split(key, 4)
    x = R.XMIN_BOUND + (R.XMAX - R.XMIN_BOUND) * jax.random.uniform(kx, (n, outer, inner), dprec.FLOAT)
    a = jax.random.uniform(ka, (n, outer, inner), dprec.FLOAT)
    x, x_ok = _first(a <= (3 - 2 * x) * x * x, x, 2)                     # [n, outer]
    um = jax.random.uniform(km, (n, outer, 2), dprec.FLOAT)
    ue = jax.random.uniform(ke, (n, outer, 2), dprec.FLOAT)
    Kt = K[:, None]
    pmu = jnp.sqrt(Kt * (Kt + 2 * MMU))
    emu = Kt + MMU
    mdir = isotropic(um[..., 0], um[..., 1])
    beta = mdir * (pmu / emu)[..., None]
    Ee = x * (MMU * 0.5)
    low = Ee <= ME
    Pe = jnp.where(low, 0, jnp.sqrt(jnp.maximum(Ee * Ee - ME * ME, 0)))
    Ee = jnp.where(low, ME, Ee)
    Eb, pb = _boost(Ee, isotropic(ue[..., 0], ue[..., 1]) * Pe[..., None], beta)
    T = Eb - ME - 2 * Kt
    nn_e = emu - Eb
    nn_p = mdir * pmu[..., None] - pb
    ecm = nn_e * nn_e - (nn_p * nn_p).sum(-1)
    ok = x_ok & (T >= 0) & (ecm >= 0)
    T1, any_ok = _first(ok, T, 1)
    idx = jnp.argmax(ok, axis=1)
    p1 = jnp.take_along_axis(pb, idx[:, None, None], axis=1)[:, 0]
    norm = jnp.linalg.norm(p1, axis=-1, keepdims=True)
    return T1, p1 / jnp.where(norm > 0, norm, 1), any_ok


class MuMinusAtRest(NamedTuple):
    Z: jnp.ndarray
    A: jnp.ndarray
    time: jnp.ndarray
    decayed: jnp.ndarray
    T: jnp.ndarray          # 0 where captured
    direction: jnp.ndarray  # 0 where captured
    accepted: jnp.ndarray   # the decay electron's rounds accepted (True where captured)


def mu_minus_at_rest(key, tables, n, inner=32, outer=12):
    """n mu- stopping in the material of tables (nucleus_tables): nucleus, time, decay or capture, decay electron."""
    ks, kt, kd, ke = jax.random.split(key, 4)
    i = jnp.minimum(jnp.searchsorted(tables.cum, jax.random.uniform(ks, (n,), dprec.FLOAT)), tables.cum.shape[0] - 1)
    lc, ld = tables.capture[i], tables.decay[i]
    lam = lc + ld
    t = -jnp.log(jax.random.uniform(kt, (n,), dprec.FLOAT, minval=dprec.TINY)) / lam
    decayed = jax.random.uniform(kd, (n,), dprec.FLOAT) * lam >= lc
    T, d, ok = bound_electron(ke, tables.K[i], inner, outer)
    return MuMinusAtRest(tables.Z[i], tables.A[i], t, decayed, jnp.where(decayed, T, 0),
                         jnp.where(decayed[:, None], d, 0), ok | ~decayed)

