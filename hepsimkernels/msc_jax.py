"""JAX twins of the multiple-scattering pieces that transport_jax does not hold, and the thin-layer crossing.

transport_jax already has the cumulative Highland increment (highland_var_increment), the correlated draw
(msc_sample), the kick (kick) and p_after; this module adds, for steppers that keep their own loops:

  * highland_theta0: one-shot Highland width (eloss.highland_theta0);
  * tail_threshold: angle above which single scatters are added to the Gaussian core (transport.tail_threshold);
  * poisson_small: inverse-CDF Poisson counts for small means, capped;
  * kink_core: the correlated (angle, displacement) of a kink from given normals and the path moments of the
    traversed material (variance V, <s>/L = w1, <s^2>/L^2 = w2 in units of the kink length);
  * kink_dir: the direction turn of transport_jax.kick without the displacement;
  * nuclear_tail: the single-scattering tail with a nuclear form factor (transport.single_scatter_tail) with
    per-lane keys and a device loop over the largest count;
  * thin_layer: a thin layer crossed in one go: sliced Urban loss and one Highland kick at the geometric-mean
    momentum.

The kernels compute in the dtype of their inputs (no precision registration: no untyped array creators here), so they
serve float32 and float64 chains alike. Angles in rad, momenta in MeV/c, lengths in mm.
"""
import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from . import eloss, eloss_jax
from . import precision as dprec
from . import transport as T

jax.config.update("jax_enable_x64", True)   # 64-bit indices and the float64 mode; floats follow the inputs


def highland_theta0(p, x_over_x0, mass=eloss.MMU):
    """eloss.highland_theta0 on the device: plane-projected RMS angle [rad] of a unit charge of |p| [MeV/c]."""
    e = jnp.sqrt(p * p + mass * mass)
    beta = p / e
    xx = jnp.maximum(x_over_x0, 1e-12)
    return 13.6 / (beta * p) * jnp.sqrt(xx) * (1 + 0.038 * jnp.log(xx / beta ** 2))


def tail_threshold(chic2, theta0, k=None, iterations=30):
    """transport.tail_threshold on the device: k * theta0 when k is given, else the Newton solution (from u = 6, at
    least u = 2) of u^4 exp(-u^2/2) = 2 chi_c^2 / theta0^2, times theta0. The ratio guard is the dtype's tiny
    (precision.tiny_of: 1e-300 in float64, as the NumPy reference)."""
    th0 = jnp.maximum(theta0, 1e-12)
    if k is not None:
        return k * th0
    r = jnp.maximum(chic2 / th0 ** 2, dprec.tiny_of(jnp.result_type(chic2)))
    lr = jnp.log(2 * r)

    def body(_, u):
        h = 4 * jnp.log(u) - 0.5 * u * u - lr
        return jnp.maximum(u - h / (4 / u - u), 2.0)

    return lax.fori_loop(0, iterations, body, jnp.full_like(r, 6.0)) * th0


def poisson_small(lam, u, n):
    """Inverse-CDF Poisson counts (int32) of means lam for uniforms u, capped at n (for means << 1); also whether the
    cap was reached (the count is then a lower bound)."""
    pmf = jnp.exp(-lam)
    cdf = pmf
    k = jnp.zeros(lam.shape, jnp.int32)
    for j in range(n):
        above = u > cdf
        k = k + above
        pmf = pmf * lam / (j + 1)
        cdf = cdf + pmf
    return k, u > cdf


def kink_core(z, V, w1, w2):
    """Correlated kink (dth [B, 2], dy [B, 2], sigma [B]) from normals z [B, 4] (angles z[:, :2], independent part of
    the displacement z[:, 2:]): per plane var(dth) = V, cov(dth, dy) = V w1 and var(dy) = V w2, with w1 and w2 the
    caller's lever-arm moments of the scattering along the kink (e.g. the x/X0-weighted mean distance to the kink end
    and its second moment). sigma = sqrt(V)."""
    a = jnp.sqrt(V)
    b = jnp.sqrt(jnp.clip(V * w2 - (V * w1) ** 2 / jnp.maximum(V, 1e-30), 0, None))
    dth = z[:, :2] * a[:, None]
    dy = z[:, :2] * (V * w1 / jnp.maximum(a, 1e-30))[:, None] + z[:, 2:] * b[:, None]
    return dth, dy, a


def kink_dir(d, dth):
    """New unit directions after projected angles dth [B, 2] about the frame of transport_jax.kick (no
    displacement)."""
    ref = jnp.where(jnp.abs(d[:, [0]]) < 0.9, jnp.array([[1.0, 0, 0]], d.dtype), jnp.array([[0, 0, 1.0]], d.dtype))
    u = jnp.cross(d, ref)
    u = u / jnp.linalg.norm(u, axis=1)[:, None]
    v = jnp.cross(d, u)
    dn = d + u * jnp.tan(dth[:, [0]]) + v * jnp.tan(dth[:, [1]])
    return dn / jnp.linalg.norm(dn, axis=1)[:, None]


def _fold(keys, value):
    return jax.vmap(lambda k: jax.random.fold_in(k, value))(keys)


def nuclear_tail(keys, chi, thmin, thn, theta_max=T.THETA_TAIL_MAX, dtype=None):
    """transport.single_scatter_tail with a nuclear form factor, on the device: projected angles [B, 2].

    keys [B]: one key per lane (the count from fold_in(key, 0), proposal i from fold_in(key, i + 1)); chi [B]:
    chi_c^2; thmin [B]: lower space angle; thn [B]: form-factor angle (transport.theta_nuclear); theta_max: scalar
    upper angle. Poisson(chi (1/thmin^2 - 1/theta_max^2)) proposals from 1/theta^3, each kept with probability
    (1 + theta^2/thn^2)^-4, uniform azimuth; the loop runs to the largest count. dtype: of the uniforms (default the
    dtype of chi)."""
    dtype = jnp.result_type(chi) if dtype is None else dtype
    a = 1 / jnp.maximum(thmin, 1e-12) ** 2
    b = 1 / theta_max ** 2
    lam = jnp.maximum(chi * (a - b), 0.0)
    nk = _fold(keys, 0)
    count = jax.vmap(lambda k, l: jax.random.poisson(k, l))(nk, lam)
    maxcount = count.max(initial=0)

    def body(i, out):
        u = jax.vmap(lambda k: jax.random.uniform(jax.random.fold_in(k, i + 1), (3,), dtype))(keys)
        th = 1 / jnp.sqrt(a - u[:, 0] * (a - b))
        keep = (i < count) & (u[:, 1] < (1 + (th / thn) ** 2) ** -4)
        ph = 2 * np.pi * u[:, 2]
        return out + jnp.where(keep[:, None], th[:, None] * jnp.stack([jnp.cos(ph), jnp.sin(ph)], 1), 0.0)

    return lax.fori_loop(0, maxcount, body, jnp.zeros((len(chi), 2), jnp.result_type(chi)))


def _orthonormal(u):
    a = jnp.where(jnp.abs(u[:, 2:3]) < 0.9, jnp.array([0.0, 0.0, 1.0], u.dtype), jnp.array([1.0, 0.0, 0.0], u.dtype))
    e1 = jnp.cross(u, a)
    e1 = e1 / jnp.linalg.norm(e1, axis=1, keepdims=True)
    return e1, jnp.cross(u, e1)


def thin_layer(key, c, x0_mm, p, u, length, active, n_slices=4, tcut=1.0, msc=True, mass=eloss.MMU, t_stop=0.1):
    """A thin layer crossed in one go by lanes `active`: Urban loss (eloss_jax) in n_slices equal slices of `length`
    [mm] (restricted below tcut [MeV]), then, with msc, one Gaussian kick of the Highland width at the geometric mean
    momentum over the layer (x/X0 = length / x0_mm, capped at 1e6 mm) for lanes that did not stop. c: Material or
    eloss_jax.MatConsts. Returns (p, u, stopped): stopped where the kinetic energy fell below t_stop [MeV]."""
    kl, km = jax.random.split(key)
    c = eloss_jax.consts(c)
    length = jnp.asarray(length, p.dtype)  # in p's dtype: a float64 length or x0 must not widen a float32 layer
    x0_mm = jnp.asarray(x0_mm, p.dtype)
    dl = length / n_slices
    m = jnp.asarray(mass, p.dtype)
    pk = p
    for s in range(n_slices):
        loss = eloss_jax._sample(jax.random.fold_in(kl, s), c, pk, dl, tcut, m)
        tk = jnp.sqrt(pk * pk + mass ** 2) - mass - loss
        tk = jnp.maximum(tk, 0.0)
        pk = jnp.sqrt(tk * (tk + 2 * mass))
    tk_out = jnp.sqrt(pk * pk + mass ** 2) - mass
    stopped = active & (tk_out < t_stop)
    p_new = jnp.where(active, pk, p)
    if msc:
        pm = jnp.sqrt(jnp.maximum(p * p_new, 1.0))
        e = jnp.sqrt(pm * pm + mass ** 2)
        beta = pm / e
        xx = jnp.maximum(jnp.minimum(length, 1e6) / x0_mm, 1e-12)
        th0 = 13.6 / (beta * pm) * jnp.sqrt(xx) * (1 + 0.038 * jnp.log(xx / beta ** 2))
        g = jax.random.normal(km, (p.shape[0], 2), p.dtype) * th0[:, None]
        e1, e2 = _orthonormal(u)
        un = u + g[:, :1] * e1 + g[:, 1:] * e2
        un = un / jnp.linalg.norm(un, axis=1, keepdims=True)
        u = jnp.where((active & ~stopped)[:, None], un, u)
    return p_new, u, stopped
