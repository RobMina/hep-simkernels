"""JAX twin of fitmaterial (BTrk MatEnv / DetMaterial deterministic material effects for track fits), jit-able.

The host side (MatEnv database, det_material constants) is fitmaterial's: build the per-material dict there and close
over it: its values are Python floats, folded as constants, and some of them select code at trace time (delta0's
sign, elossmode, taul inside math.log), so M cannot be a traced pytree under jit. The functions compute
in the dtype of their inputs, so they run in float32 or float64 under hepsimkernels.precision; they create no
arrays without a shape template. Importing the module leaves the jax_enable_x64 flag alone (a caller such as a
stock-exact fit may switch it per trace); float64 inputs need x64 on, as everywhere.

Arithmetic hook (`ops`): every product, quotient, power, square root and logarithm goes through an `Ops` namespace,
in the order the C++ evaluates them. The default `PLAIN` is ordinary JAX arithmetic. A caller that must reproduce a C++
build bit for bit (no fused multiply-adds, true IEEE quotients instead of reciprocal products, libm pow) passes its
own guarded operations: `g(p)` returns a product that the compiler may not fuse into a following add, `m(*xs)` a
left-to-right product rounded after every factor, `dv(a, b)` the IEEE quotient, `pow(a, b)`, `sqrt(x)` and `log(x)`
(log defaults to jnp.log, so an Ops built with the first five fields keeps working).
The electron radiative loss model (KinKal v3.10.0 or earlier) is chosen on the host, fitmaterial.det_material's
erad_model, and reaches this module through M["erad"].
"""
import math
from typing import Callable, NamedTuple

import jax.numpy as jnp

from .fitmaterial import ME, DGEV, TWOLN10, MOYAL_MEAN


def _prod(*xs):
    p = xs[0]
    for x in xs[1:]:
        p = p * x
    return p


class Ops(NamedTuple):
    g: Callable
    m: Callable
    dv: Callable
    pow: Callable
    sqrt: Callable
    log: Callable = jnp.log


PLAIN = Ops(g=lambda p: p, m=_prod, dv=lambda a, b: a / b, pow=jnp.power, sqrt=jnp.sqrt, log=jnp.log)


def beta(mom, mass, ops=PLAIN):
    o = ops
    return o.dv(mom, o.sqrt(o.g(mom * mom) + o.g(mass * mass)))


def gamma(mom, mass, ops=PLAIN):
    o = ops
    return o.dv(o.sqrt(o.g(mom * mom) + o.g(mass * mass)), mass)


def xi(M, b, pathlen, ops=PLAIN):
    o = ops
    return o.dv(o.m(DGEV, M["za"], M["density"], jnp.abs(pathlen)), o.g(b * b))


def density_correction(M, bg2, ops=PLAIN):
    o = ops
    x = o.dv(o.log(bg2), TWOLN10)
    lowx = (o.g(M["delta0"] * o.pow(10.0, o.g(2 * (x - M["x0"])))) if M["delta0"] > 0 else jnp.zeros_like(x))
    delta = o.g(TWOLN10 * x) - M["bigc"]
    delta = jnp.where(x < M["x1"], delta + o.g(M["afactor"] * o.pow(M["x1"] - x, M["mpower"])), delta)
    return jnp.where(x < M["x0"], lowx, delta)


def shell_correction(M, bg2, tau, ops=PLAIN):
    o = ops
    bg2lim, taulim = 0.0169, 8.4146e-3
    sh_hi = jnp.zeros_like(bg2)
    x = jnp.ones_like(bg2)
    for k in range(3):
        x = o.g(x * bg2)
        sh_hi = sh_hi + o.dv(M["shell"][k], x)
    sh_lo = 0.0
    xl = 1.0
    for k in range(2):
        xl *= bg2lim
        sh_lo += M["shell"][k] / xl
    sh_lo = o.g(sh_lo * o.dv(o.log(o.dv(tau, M["taul"])), math.log(taulim / M["taul"])))
    return jnp.where(bg2 > bg2lim, sh_hi, sh_lo)


def mpv(M, mom, pathlen, mass, ops=PLAIN):
    o = ops
    pathlen = jnp.abs(pathlen)
    b = beta(mom, mass, o)
    gm = gamma(mom, mass, o)
    tau = gm - 1
    beta2 = o.g(b * b)
    bg2 = o.g(beta2 * o.g(gm * gm))
    x = xi(M, b, pathlen, o)
    deltap = o.log(o.dv(o.m(2. * ME, bg2), M["eexc"])) + o.log(o.dv(x, M["eexc"]))
    deltap = deltap - beta2
    deltap = deltap + 0.200
    deltap = deltap - (density_correction(M, bg2, o) + shell_correction(M, bg2, tau, o))
    return o.g(deltap * -x)


def _is_electron(mass):
    return jnp.abs(mass - ME) < 1e-3


def energy_loss(M, mom, pathlen, mass, ops=PLAIN):
    """DetMaterial::energyLoss: ionization (MPV or Moyal mean, 0 for mom <= 0) plus the electron's radiative loss."""
    o = ops
    b = beta(mom, mass, o)
    x = xi(M, b, pathlen, o)
    dp = mpv(M, mom, pathlen, mass, o)
    ion = o.g(-1.0 * (jnp.abs(dp) + o.g(x * MOYAL_MEAN))) if M["elossmode"] == 1 else dp
    r = jnp.where(mom > 0.0, ion, 0.0)
    return jnp.where(_is_electron(mass), r + o.g(o.g(-mom * pathlen) * M["erad"]), r)


def energy_loss_var(M, mom, pathlen, mass, ops=PLAIN):
    """DetMaterial::energyLossVar: (Moyal RMS)^2 plus the electron's radiative variance."""
    o = ops
    pisqrt2 = math.pi / math.sqrt(2.0)
    el = o.g(pisqrt2 * xi(M, beta(mom, mass, o), jnp.abs(pathlen), o))
    r = jnp.where(mom > 0.0, o.g(el * el), 0.0)
    mp = o.g(mom * pathlen)
    return jnp.where(_is_electron(mass), r + o.g(o.g(mp * mp) * M["eradvar"]), r)


def scatter_angle_var(M, mom, pathlen, mass, ops=PLAIN):
    """DetMaterial::scatterAngleVar: variance of the projected scattering angle (1 for mom <= 0)."""
    o = ops
    b = beta(mom, mass, o)
    invmom2 = o.dv(1.0, o.g(mom * mom))
    invb2 = o.dv(1.0, o.g(b * b))
    path = o.g(jnp.abs(pathlen) * M["density"])
    chic2 = o.m(M["chic2"], path, invb2, invmom2)
    chia2 = o.m(M["chia2_1"], 1.0 + o.g(M["chia2_2"] * invb2), invmom2)
    omega = o.dv(chic2, chia2)
    v = o.g((0.5 / (1 - M["scatterfrac"])) * omega)
    sig2factor = 1.0 / (1 + M["scatterfrac"] * M["scatterfrac"])
    sig2 = o.m(sig2factor, chic2, o.dv(o.g((1 + v) * o.log(1 + v)), v) - 1)
    sig2 = jnp.where(0.0 < sig2, sig2, 0.0)          # std::max(0.0, sig2): NaN (pathlen 0: 0/0) gives 0
    return jnp.where(mom > 0.0, sig2, 1.0)


def radiation_fraction(M, pathlen, ops=PLAIN):
    o = ops
    return o.dv(o.g(M["density"] * pathlen), M["radthick"])
