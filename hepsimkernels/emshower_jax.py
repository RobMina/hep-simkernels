"""JAX twin of emshower: the parametric electromagnetic shower profile, points sampled from it and track-length pieces,
for use inside device kernels. Same functions and arguments as the NumPy reference (units and options in emshower's
docstring); the code is emshower's own shared implementation called with jax.numpy, and the incomplete gamma function
is jax.scipy.special.gammainc (differentiable in both arguments).

Precision: each function computes in the dtype of its floating inputs (precision.float_of: float32 if any input is
float32, the device float inside a dprec.jit kernel, else float64). Against the NumPy reference: float64 agrees to
rounding (the two incomplete gamma functions differ by a few ulp), float32 to float32 rounding; a point whose depth
uniform falls within rounding of a bin edge's cumulative fraction may land in the neighbouring bin (another core and
tail radius) in float32. Differentiable at fixed uniforms except at the kinks emshower lists (gradients and kinks).
"""
import jax
import jax.numpy as jnp
from jax.scipy.special import gammainc as _jax_gammainc

from . import precision as dprec
from .emshower import (B_DEFAULT, Pieces, Profile, _basis, _lateral, _longitudinal, _pieces, _place, _profile,
                       _profile_points, _radial_quadrature, _radial_quantile)

jax.config.update("jax_enable_x64", True)     # 64-bit integers and keys in both modes (precision)
dprec.register(__name__)

__all__ = ["Profile", "Pieces", "gammainc", "longitudinal", "lateral", "radial_containment", "radial_quantile",
           "shower_profile", "radial_quadrature", "profile_points", "basis", "place", "track_length_pieces"]


def _cast(f, *xs):
    return tuple(None if x is None else jnp.asarray(x, f) for x in xs)


def _gammainc(a, x):
    return _jax_gammainc(a, x)


def gammainc(a, x):
    """Regularised lower incomplete gamma function P(a, x), in the dtype of its inputs."""
    f = dprec.float_of(a, x)
    return _jax_gammainc(*_cast(f, a, x))


def longitudinal(energy, ec, photon=False, b=B_DEFAULT, shift=0.0):
    """(a, t_max): emshower.longitudinal."""
    f = dprec.float_of(energy, ec, b, shift)
    energy, ec, b, shift = _cast(f, energy, ec, b, shift)
    return _longitudinal(jnp, energy, ec, jnp.asarray(photon, bool), b, shift)


def lateral(t, tmax, energy, z):
    """(R_core, R_tail, p_core): emshower.lateral."""
    f = dprec.float_of(t, tmax, energy, z)
    return _lateral(jnp, *_cast(f, t, tmax, energy, z))


def radial_containment(r, radius):
    """emshower.radial_containment."""
    f = dprec.float_of(r, radius)
    r, radius = _cast(f, r, radius)
    return r * r / (r * r + radius * radius)


def radial_quantile(q):
    """emshower.radial_quantile."""
    q = jnp.asarray(q)
    return _radial_quantile(jnp, q.astype(dprec.float_of(q)))


def shower_profile(energy, ec, z, *, n_long, photon=False, b=B_DEFAULT, tmax_shift=0.0, containment=0.0,
                   head_x0=0.0, core_scale=1.0, tail_scale=1.0, core_frac_scale=1.0):
    """emshower.shower_profile (n_long and containment are static)."""
    args = (energy, ec, z, b, tmax_shift, head_x0, core_scale, tail_scale, core_frac_scale)
    f = dprec.float_of(*args)
    energy, ec, z, b, shift, head_x0, cs, ts, cf = _cast(f, *args)
    return _profile(jnp, _gammainc, energy, ec, z, n_long, jnp.asarray(photon, bool), b, shift, containment,
                    head_x0, cs, ts, cf)


def radial_quadrature(prof, n_rad):
    """emshower.radial_quadrature (n_rad is static)."""
    return _radial_quadrature(jnp, prof, n_rad)


def profile_points(prof, u_depth, u_core, u_radius, u_phi, *, q_max=1.0, r_cap=None):
    """emshower.profile_points, in the profile's dtype."""
    f = prof.dF.dtype
    q_max, r_cap = _cast(f, q_max, r_cap)
    return _profile_points(jnp, prof, *_cast(f, u_depth, u_core, u_radius, u_phi), q_max, r_cap)


def basis(axis):
    """emshower.basis."""
    axis = jnp.asarray(axis)
    return _basis(jnp, axis.astype(dprec.float_of(axis)))


def place(vertex, axis, t, r, phi, x0, rm):
    """emshower.place."""
    args = (vertex, axis, t, r, phi, x0, rm)
    return _place(jnp, *_cast(dprec.float_of(*args), *args))


def track_length_pieces(prof, energy, vertex, axis, x0, rm, u, *, length, dedx, theta0, iso_frac=None, u_iso=None,
                        q_max=1.0, r_cap=None, min_length=None, max_length=None):
    """emshower.track_length_pieces, in the profile's dtype."""
    if len(u) != 6:
        raise ValueError("u must hold six uniform arrays")
    f = prof.dF.dtype
    u = _cast(f, *u)
    energy, vertex, axis, x0, rm, length, dedx, theta0, iso_frac, u_iso, q_max, r_cap, min_length, max_length = _cast(
        f, energy, vertex, axis, x0, rm, length, dedx, theta0, iso_frac, u_iso, q_max, r_cap, min_length, max_length)
    return _pieces(jnp, prof, energy, vertex, axis, x0, rm, u, length, dedx, theta0, iso_frac, u_iso, q_max, r_cap,
                   min_length, max_length)
