"""JAX twin of xcom: photon mass attenuation (log-log on the XCOM grid, NaN at unsupported energies) and the uncollided
survival weight, for use inside device kernels. Energies MeV, lengths mm, densities g/cm3, mu/rho cm2/g.

DeviceTable holds the logs of the grid and the coefficients, precomputed in float64 on the host. The functions compute
in the dtype of their energy input (precision.float_of: the device float inside a dprec.jit kernel), casting the table
to it, so they serve float32 and float64 callers alike. Against the NumPy reference: float64 agrees to a few ulp
(jnp.interp and np.interp round differently), float32 to float32 rounding of the logs; supported masks agree except
for energies within one float32 ulp of a grid end or gap end (the bounds are compared in the input dtype). At a gap
end both twins return the node value where the log of the energy would pick the interval across the gap, decided the
same way (xcom._gap_end_nodes, on the energy grid in the compute dtype). Weights
inherit exp()'s conditioning (relative error ~ optical depth x the depth's rounding), and on devices that flush
subnormals (XLA on CPU) weights below the smallest normal float come back as 0.
"""
from typing import NamedTuple

import numpy as np
import jax
import jax.numpy as jnp

from . import precision as dprec
from .xcom import _gap_end_nodes, _gap_intervals

jax.config.update("jax_enable_x64", True)     # 64-bit integers and keys in both modes (precision)


class DeviceTable(NamedTuple):
    """Host arrays: log energies, log mu_rho, grid ends, gap ends (k,), the energy grid (float64) and the indices of
    its gap intervals (int64, xcom._gap_intervals); a pytree, so it can be closed over or passed to a jitted kernel."""
    log_energy: np.ndarray
    log_mu: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    gap_lo: np.ndarray
    gap_hi: np.ndarray
    energy: np.ndarray
    gap_index: np.ndarray


def device_table(tab):
    """DeviceTable of an xcom.Table."""
    e = np.asarray(tab.energy, dtype=float)
    g = np.asarray(tab.gaps, dtype=float).reshape(-1, 2)
    return DeviceTable(np.log(e), np.log(np.asarray(tab.mu_rho, dtype=float)), np.asarray(e[0]), np.asarray(e[-1]),
                       g[:, 0].copy(), g[:, 1].copy(), e.copy(), _gap_intervals(e, g))


def supported(dt, energy):
    """True where mu_rho has a value: finite, on the grid, outside every open gap."""
    energy = jnp.asarray(energy)
    f = dprec.float_of(energy)
    energy = energy.astype(f)
    ok = jnp.isfinite(energy) & (energy >= jnp.asarray(dt.lo, f)) & (energy <= jnp.asarray(dt.hi, f))
    if len(dt.gap_lo):
        lo, hi = jnp.asarray(dt.gap_lo, f), jnp.asarray(dt.gap_hi, f)
        inside = (energy[..., None] > lo) & (energy[..., None] < hi)
        ok &= ~jnp.any(inside, axis=-1)
    return ok


def mu_rho(dt, energy):
    """Total mass attenuation coefficient (cm2/g), NaN where unsupported, in the dtype of energy (float_of)."""
    energy = jnp.asarray(energy)
    f = dprec.float_of(energy)
    energy = energy.astype(f)
    ok = supported(dt, energy)
    le, lm = jnp.asarray(dt.log_energy, f), jnp.asarray(dt.log_mu, f)
    safe = jnp.where(ok, energy, jnp.asarray(dt.lo, f))
    log_energy = jnp.log(safe)
    log_value = jnp.interp(log_energy, le, lm)
    if len(dt.gap_index):
        at_end, node = _gap_end_nodes(jnp, jnp.asarray(dt.energy, f), le, lm, jnp.asarray(dt.gap_index), safe,
                                      log_energy)
        log_value = jnp.where(at_end, node, log_value)
    return jnp.where(ok, jnp.exp(log_value), jnp.asarray(jnp.nan, f))


def uncollided_weight(dt, energy, distance_mm, density_g_cm3):
    """{'weight', 'supported'}: exp(-mu_rho * density * distance / 10), the semantics of xcom.uncollided_weight (zero
    length or density gives exactly 1; invalid inputs or unsupported energies give NaN and False)."""
    energy = jnp.asarray(energy)
    f = dprec.float_of(energy, distance_mm, density_g_cm3)
    mu = mu_rho(dt, energy.astype(f))
    mu, distance, density = jnp.broadcast_arrays(mu, jnp.asarray(distance_mm, f), jnp.asarray(density_g_cm3, f))
    ok = jnp.isfinite(mu) & jnp.isfinite(distance) & (distance >= 0) & jnp.isfinite(density) & (density >= 0)
    depth = jnp.where((distance == 0) | (density == 0), jnp.asarray(0.0, f), mu * density * (distance / 10.0))
    return {"weight": jnp.where(ok, jnp.exp(-depth), jnp.asarray(jnp.nan, f)), "supported": ok}
