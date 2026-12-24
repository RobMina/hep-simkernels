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
  * wentzel_tail: the single scatters of the mixed scheme under Geant4's WentzelVI law (transport.wentzel_tail);
  * thin_layer: a thin layer crossed in one go: sliced Urban loss and one Highland kick at the geometric-mean
    momentum.

The band form of a whole crossing scattered at once (a column binned in bands along the track, each band with its x/X0
and lever arm to the end):

  * band_moments: angle-displacement covariance (syt, syy) of a crossing from the band weights and lever arms;
  * band_kink: the correlated (angle, displacement) from given normals, the width and that covariance;
  * to_plane: the straight line to a plane, kinked there, and the kinked line back onto the plane;
  * band_scatter: the three with the one-shot Highland width at |p| on the summed x/X0 and x/X0 band weights.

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
    (precision.tiny_of: 1e-300 in float64, as the NumPy reference); max(2 theta0, chi_c) where there is no
    crossing, as there."""
    th0 = jnp.maximum(theta0, 1e-12)
    if k is not None:
        return k * th0
    r = jnp.maximum(chic2 / th0 ** 2, dprec.tiny_of(jnp.result_type(chic2)))
    lr = jnp.log(2 * r)

    def body(_, u):
        h = 4 * jnp.log(u) - 0.5 * u * u - lr
        d = 4 / u - u                                     # 0 at u = 2: no step there (double where: finite grads)
        neg = d < 0
        return jnp.maximum(u - jnp.where(neg, h / jnp.where(neg, d, -1.0), 0.0), 2.0)

    u = lax.fori_loop(0, iterations, body, jnp.full_like(r, 6.0))
    none = lr >= T.TAIL_LHS_MAX
    chi_c = jnp.sqrt(jnp.where(none, chic2, 1.0))           # double where: no sqrt'(0) on the crossing branch
    return jnp.where(none, jnp.maximum(2.0 * th0, chi_c), u * th0)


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


def wentzel_tail(keys, chin, thmin, z, ffp2, p, mtarget, theta_max=T.THETA_TAIL_MAX, dtype=None):
    """transport.wentzel_tail on the device: projected angles [B, 2] of the nuclear single scatters above thmin.

    keys [B]: one key per lane (the count from fold_in(key, 0), proposal i from fold_in(key, i + 1)); chin [B, E] the
    nuclear chi_c^2 per element; thmin, p [B]; z, mtarget [E]; ffp2 [B, E] formfactA. Poisson(sum chin (1/thmin^2 -
    1/theta_max^2)) proposals from 1/theta^3, each on element e with probability chin_e / sum chin and kept with
    transport.wentzel_weight; uniform azimuth; the loop runs to the largest count. dtype: of the uniforms (default the
    dtype of chin)."""
    dtype = jnp.result_type(chin) if dtype is None else dtype
    if chin.shape[1] == 0:                                     # no elements (vacuum): no scatters, nothing to trace
        return jnp.zeros((chin.shape[0], 2), jnp.result_type(chin))
    ft = jnp.result_type(chin)
    chin, thmin, ffp2, p = (jnp.asarray(v, ft) for v in (chin, thmin, ffp2, p))   # NumPy inputs indexed by a
    z, mtarget = jnp.asarray(z, ft), jnp.asarray(mtarget, ft)                    # traced element index below
    tot = chin.sum(axis=1)
    a = 1 / jnp.maximum(thmin, 1e-12) ** 2
    b = 1 / theta_max ** 2
    lam = jnp.maximum(tot * (a - b), 0.0)
    nk = _fold(keys, 0)
    count = jax.vmap(lambda k, l: jax.random.poisson(k, l))(nk, lam)
    maxcount = count.max(initial=0)
    cw = jnp.cumsum(chin, axis=1)
    ne = chin.shape[1]
    rows = jnp.arange(chin.shape[0])
    fb = 0.5 * p * p / (p * p + eloss.MMU ** 2)

    def body(i, out):
        u = jax.vmap(lambda k: jax.random.uniform(jax.random.fold_in(k, i + 1), (4,), dtype))(keys)
        th = 1 / jnp.sqrt(a - u[:, 0] * (a - b))
        e = jnp.minimum((u[:, 1:2] * cw[:, -1:] > cw).sum(axis=1), ne - 1)
        z1 = 1 - jnp.cos(th)
        ze = z[e]
        g = ((1 - z1 * fb + T.WVI_FACTB1 * ze * jnp.sqrt(z1 * fb) * (2 - z1)) / (1 + ffp2[rows, e] * z1) ** 2
             / (1 + z1 * p / mtarget[e]))
        keep = (i < count) & (u[:, 2] < jnp.minimum(g, 1.0))
        ph = 2 * np.pi * u[:, 3]
        return out + jnp.where(keep[:, None], th[:, None] * jnp.stack([jnp.cos(ph), jnp.sin(ph)], 1), 0.0)

    return lax.fori_loop(0, maxcount, body, jnp.zeros((len(tot), 2), jnp.result_type(chin)))


def _orthonormal(u):
    a = jnp.where(jnp.abs(u[:, 2:3]) < 0.9, jnp.array([0.0, 0.0, 1.0], u.dtype), jnp.array([1.0, 0.0, 0.0], u.dtype))
    e1 = jnp.cross(u, a)
    e1 = e1 / jnp.linalg.norm(e1, axis=1, keepdims=True)
    return e1, jnp.cross(u, e1)


def band_moments(theta0, w, bh, blen=None):
    """Angle-displacement covariance per plane of a crossing binned in K bands [B, K]: weights w (the share of the
    variance in each band, summing to 1), lever arms bh (band to the crossing's end) and, optionally, band lengths blen
    (the spread of the scattering points inside a band, uniform: + L^2/12; w is 0 on rows without material). With
    stt = theta0^2: syt = stt sum w bh,
    syy = stt sum w (bh^2 [+ blen^2 / 12]). Returns (syt, syy)."""
    stt = theta0 ** 2
    syt = stt * (w * bh).sum(1)
    syy = stt * (w * bh ** 2).sum(1)
    if blen is not None:
        syy = syy + stt * (w * blen ** 2).sum(1) / 12
    return syt, syy


def band_kink(zt, zy, theta0, syt, syy):
    """Correlated (dth [B, 2], dy [B, 2]) from normals zt, zy [B, 2]: var(dth) = theta0^2, cov(dth, dy) = syt,
    var(dy) = syy per plane (band_moments). theta0 may be negative (the Highland log term at tiny x/X0): the kink then
    has the opposite sign, with the same covariance; pass |theta0| for the positive-width convention."""
    dth = zt * theta0[:, None]
    dy = zt * (syt / jnp.where(theta0 < 0, theta0, jnp.maximum(theta0, 1e-30)))[:, None]
    dy = dy + zy * jnp.sqrt(jnp.maximum(syy - syt ** 2 / jnp.maximum(theta0 ** 2, 1e-30), 0.))[:, None]
    return dth, dy


def to_plane(o, d, dth, dy, plane, axis=1):
    """Lines o + s d to the plane x[axis] = plane, kinked there (displacement dy and angles dth in the two planes
    transverse to d, the frame of transport_jax.kick), and the kinked line taken back onto the plane. Returns (point on
    the plane, new unit direction, path to it: the straight length less the step back)."""
    length = (o[:, axis] - plane) / -d[:, axis]
    ref = jnp.where(jnp.abs(d[:, :1]) < .9, jnp.array([1., 0., 0.], d.dtype), jnp.array([0., 0., 1.], d.dtype))
    u = jnp.cross(d, ref)
    u = u / jnp.linalg.norm(u, axis=1)[:, None]
    v = jnp.cross(d, u)
    end = o + d * length[:, None] + u * dy[:, :1] + v * dy[:, 1:]
    dn = d + u * jnp.tan(dth[:, :1]) + v * jnp.tan(dth[:, 1:])
    dn = dn / jnp.linalg.norm(dn, axis=1)[:, None]
    back = (end[:, axis] - plane) / dn[:, axis]
    return end - dn * back[:, None], dn, length - back


def band_scatter(zt, zy, o, d, p, plane, xx0, bh, mass=eloss.MMU, axis=1):
    """A crossing of K bands [B, K] (x/X0 xx0, lever arms bh to the plane) scattered at once onto the plane
    x[axis] = plane: Highland (highland_theta0) at |p| on the summed x/X0, the bands weighted by their x/X0, the kink
    from normals zt, zy [B, 2] (band_kink), to_plane. Computes in the inputs' dtype. Returns to_plane's (point,
    direction, path)."""
    total = xx0.sum(1)
    theta0 = highland_theta0(p, total, mass)
    w = xx0 / jnp.maximum(total[:, None], 1e-30)
    syt, syy = band_moments(theta0, w, bh)
    dth, dy = band_kink(zt, zy, theta0, syt, syy)
    return to_plane(o, d, dth, dy, plane, axis)


def thin_layer(key, c, x0_mm, p, u, length, active, n_slices=4, tcut=1.0, msc=True, mass=eloss.MMU, t_stop=0.1,
               corrections=None, charge=None):
    """A thin layer crossed in one go by lanes `active`: Urban loss (eloss_jax) in n_slices equal slices of `length`
    [mm] (restricted below tcut [MeV]), then, with msc, one Gaussian kick of the Highland width at the geometric mean
    momentum over the layer (x/X0 = length / x0_mm, capped at 1e6 mm) for lanes that did not stop. c: Material or
    eloss_jax.MatConsts. Returns (p, u, stopped): stopped where the kinetic energy fell below t_stop [MeV].
    corrections (default None or False: off): True (c a Material), a mucorr_jax plan of c's material, or a
    mucorr_jax.Lanes for per-lane materials;
    each slice is then drawn with the corrected mean (eloss_jax.dedx_restricted corrections=, charge= in units of e,
    None for the charge-even terms only)."""
    kl, km = jax.random.split(key)
    if corrections is False:
        corrections = None
    elif corrections is True:                   # a Material's own plan (MatConsts need one passed)
        corrections = eloss_jax._corr_plan(c, True)
    c = eloss_jax.consts(c)
    length = jnp.asarray(length, p.dtype)  # in p's dtype: a float64 length or x0 must not widen a float32 layer
    x0_mm = jnp.asarray(x0_mm, p.dtype)
    dl = length / n_slices
    m = jnp.asarray(mass, p.dtype)
    pk = p
    for s in range(n_slices):
        if corrections is None:
            loss = eloss_jax._sample(jax.random.fold_in(kl, s), c, pk, dl, tcut, m)
        else:
            mean = eloss_jax.dedx_restricted(c, pk, tcut, m, corrections=corrections, charge=charge) * dl
            loss = eloss_jax._sample(jax.random.fold_in(kl, s), c, pk, dl, tcut, m, mean=mean)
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
