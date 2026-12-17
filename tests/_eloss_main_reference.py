"""Frozen copies of main's default muon delta-ray and dE/dx functions (before the opt-in corrections of mucorr), so
tests/test_mucorr.py can check that corrections=False leaves eloss and eloss_jax bit-identical to them. Copied
unchanged from hepsimkernels/eloss.py and eloss_jax.py at main (cad94c0); not used by the package."""
import numpy as np

from hepsimkernels.eloss import ME, MMU, TWOPI_MC2_RCL2, density_correction, kinematics


def dedx_restricted(mat, p, tcut, mass=MMU):
    """Restricted mean energy loss [MeV/mm] for delta electrons below tcut [MeV]."""
    tkin, beta2, bg2, gam, tmax = kinematics(p, mass)
    cut = np.minimum(tcut, tmax)
    I = mat.I_eV * 1e-6
    d = np.log(2 * ME * bg2 * cut / (I * I)) - (1 + cut / tmax) * beta2
    tot = tkin + mass
    d = d + (0.5 * cut / tot) ** 2
    d = d - density_correction(mat, bg2)
    return np.maximum(d * TWOPI_MC2_RCL2 * mat.electron_density_per_mm3 / beta2, 0.0)


def delta_rate_per_mm(mat, p, tcut, mass=MMU):
    """Mean number of delta electrons with T in [tcut, tmax] per mm (spin-1/2 cross-section integral)."""
    tkin, beta2, bg2, gam, tmax = kinematics(p, mass)
    tot = tkin + mass
    ok = tmax > tcut
    t1, t2 = tcut, np.where(ok, tmax, 2 * tcut)
    n = (1 / t1 - 1 / t2) - beta2 / tmax * np.log(t2 / t1) + (t2 - t1) / (2 * tot * tot)
    return np.where(ok, TWOPI_MC2_RCL2 * mat.electron_density_per_mm3 / beta2 * n, 0.0)


def sample_deltas(rng, mat, p, length, tcut, mass=MMU):
    """Delta electrons above tcut along `length` [mm]: returns (track index, kinetic energy [MeV]) of each delta.

    Energies from 1/T^2 sampling with the spin-1/2 rejection weight (1 - beta^2 T/Tmax + T^2/(2E^2)), as in
    G4MuBetheBlochModel::SampleSecondaries (radiative correction neglected, below 1 % here).
    """
    p = np.asarray(p, float)
    tkin, beta2, bg2, gam, tmax = kinematics(p, mass)
    tot = tkin + mass
    lam = delta_rate_per_mm(mat, p, tcut, mass) * np.asarray(length, float)
    n = rng.poisson(lam)
    idx = np.repeat(np.arange(p.size), n)
    T = np.empty(idx.size)
    todo = np.ones(idx.size, bool)
    while todo.any():
        k = np.flatnonzero(todo)
        tm = tmax[idx[k]]
        r = rng.random(k.size)
        t = tcut * tm / (tm * (1 - r) + tcut * r)
        g = 1 - beta2[idx[k]] * t / tm + t * t / (2 * tot[idx[k]] ** 2)
        acc = rng.random(k.size) * (1 + tm * tm / (2 * tot[idx[k]] ** 2)) <= g
        T[k[acc]] = t[acc]
        todo[k[acc]] = False
    return idx, T


def device_reference():
    """(dedx, delta_rate, delta_sum) of main's eloss_jax, defined on first use (JAX optional)."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from hepsimkernels import precision as dprec
    from hepsimkernels.eloss_jax import _consts_as, _density_correction, consts
    from hepsimkernels.eloss_jax import kinematics as kinematics_j

    def _dedx(c, p, tcut, mass):
        tkin, beta2, bg2, gam, tmax = kinematics_j(p, mass)
        cut = jnp.minimum(tcut, tmax)
        d = jnp.log(2 * ME * bg2 * cut / (c.I * c.I)) - (1 + cut / tmax) * beta2
        d = d + (0.5 * cut / (tkin + mass)) ** 2
        d = d - _density_correction(c, bg2)
        return jnp.maximum(d * TWOPI_MC2_RCL2 * c.ne / beta2, 0.0)

    def dedx_restricted(mat, p, tcut, mass=MMU):
        dt = dprec.float_of(p)
        return jax.jit(_dedx)(_consts_as(consts(mat), dt), jnp.asarray(p, dt), jnp.asarray(tcut, dt),
                              jnp.asarray(mass, dt))

    def delta_rate(mat, p, tcut, mass=MMU):
        """Mean number of delta electrons with T in [tcut, tmax] per mm: eloss.delta_rate_per_mm on the device (the total
        energy from p directly, sqrt(p^2 + m^2)). mat: Material or MatConsts."""
        dt = dprec.float_of(p)
        c = _consts_as(consts(mat), dt)
        p, tcut, mass = jnp.asarray(p, dt), jnp.asarray(tcut, dt), jnp.asarray(mass, dt)
        _, beta2, _, _, tmax = kinematics_j(p, mass)
        tot = jnp.sqrt(p * p + mass ** 2)
        t2 = jnp.where(tmax > tcut, tmax, 2 * tcut)
        integral = (1 / tcut - 1 / t2) - beta2 / tmax * jnp.log(t2 / tcut) + (t2 - tcut) / (2 * tot * tot)
        return jnp.where(tmax > tcut, TWOPI_MC2_RCL2 * c.ne / beta2 * integral, 0.)


    def delta_sum(key, mat, p, length, tcut, mass=MMU, batch=32):
        """Summed kinetic energy [MeV] of the delta electrons above tcut along `length` [mm] per track: the device twin of
        eloss.sample_deltas followed by a per-track sum. A Poisson count (no cap), then 1/T^2 proposals with the
        spin-1/2 rejection weight (1 - beta^2 T/Tmax + T^2/(2E^2)) drawn `batch` at a time per track until every track
        has its count (no tail cap). Same law as sample_deltas, other random numbers."""
        dt = dprec.float_of(p)
        p, tcut, mass = jnp.asarray(p, dt), jnp.asarray(tcut, dt), jnp.asarray(mass, dt)
        p, length = jnp.broadcast_arrays(p, jnp.asarray(length, dt))
        _, beta2, _, _, tmax = kinematics_j(p, mass)
        tot = jnp.sqrt(p * p + mass ** 2)
        kn, ke = jax.random.split(key)
        count = jax.random.poisson(kn, jnp.maximum(delta_rate(mat, p, tcut, mass) * length, 0.), dtype=jnp.int32)

        def cond(state):
            return jnp.any(state[0] < count)

        def body(state):
            done, energy, stream = state
            stream, kr, ka = jax.random.split(stream, 3)
            shape = (batch,) + p.shape
            r = jax.random.uniform(kr, shape, dt)
            value = tcut * tmax / (tmax * (1 - r) + tcut * r)
            weight = 1 - beta2 * value / tmax + value * value / (2 * tot * tot)
            accept = jax.random.uniform(ka, shape, dt) * (1 + tmax * tmax / (2 * tot * tot)) <= weight
            take = accept & (jnp.cumsum(accept, axis=0) <= (count - done)[None])
            energy = energy + jnp.sum(jnp.where(take, value, 0.), axis=0)
            return done + jnp.sum(take, axis=0, dtype=done.dtype), energy, stream

        return lax.while_loop(cond, body, (jnp.zeros_like(count), jnp.zeros_like(p), ke))[1]

    return dedx_restricted, delta_rate, delta_sum
