"""JAX twin of decays: isotropic directions, Lorentz boosts, the two-body rest-frame momentum, two-body decays and
three-body decays uniform in phase space at rest, the two-body decay in flight with a massless partner (pi -> mu nu)
and the table-driven decay of parents in flight (channels and branching ratios are data), for fixed-shape lanes
inside a caller's jitted step.

Three-body decays use the reference's accept-reject on the Dalitz plane with a fixed number of rounds (`rounds`
candidates per lane, the first accepted one kept) and return whether a lane accepted one; with the default 32 rounds
a lane runs out only with probability (1 - efficiency)^32 (efficiency about pi/8 = 0.39 near threshold, e.g.
K -> pi pi0 pi0 or eta -> 3 pi0: 1e-7 per lane). decay()
returns fixed-shape slots [N, D] (D the largest number of daughters of any channel) with a valid mask, in place of
the reference's variable-length rows.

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

__all__ = ["isotropic", "boost", "two_body_momentum", "two_body", "three_body", "at_rest", "two_body_massless",
           "decay"]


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


def two_body(key, M, m1, m2, n, dtype=None):
    """Momenta [n, 2, 3] of an isotropic two-body decay M -> m1 m2 at rest (decays.two_body). Keys: isotropic(key)."""
    d = isotropic(key, n, dtype) * two_body_momentum(M, m1, m2)
    return jnp.stack([d, -d], axis=1)


def three_body(key, M, ms, n, dtype=None, phase_space="flat", rounds=32):
    """(momenta [n, 3, 3], accepted [n]) of a three-body decay M -> m1 m2 m3 at rest (decays.three_body).

    The reference's accept-reject on the Dalitz plane with `rounds` (static) candidates per lane: m12 uniform on
    [m1 + m2, M - m3] (phase_space="flat", uniform in phase space) or m12^2 uniform (phase_space="legacy_m12sq"),
    accepted with weight q p3 / (q_max p3_max); each lane keeps its first accepted candidate. A lane with none
    accepted has accepted False (its momenta are those of its first candidate, not a phase-space draw).
    Keys: split(key, 4) -> (m12 uniforms [rounds, n], acceptance uniforms [rounds, n], isotropic direction of
    daughter 3, isotropic 1-2 axis). M, ms are Python floats; M <= m1 + m2 + m3 raises ValueError."""
    from .decays import PHASE_SPACE
    if phase_space not in PHASE_SPACE:
        raise ValueError(f"phase_space must be one of {PHASE_SPACE}, not {phase_space!r}")
    m1, m2, m3 = (float(m) for m in ms)
    M = float(M)
    if not M > m1 + m2 + m3:
        raise ValueError(f"three-body decay below threshold: M = {M} <= {m1} + {m2} + {m3}")
    km, ka, k3, kq = jax.random.split(key, 4)
    um = jax.random.uniform(km, (rounds, n), **_dtype(dtype))
    ua = jax.random.uniform(ka, (rounds, n), **_dtype(dtype))
    if phase_space == "flat":
        m12 = (m1 + m2) + ((M - m3) - (m1 + m2)) * um
    else:
        lo, hi = (m1 + m2) ** 2, (M - m3) ** 2
        m12 = jnp.sqrt(lo + (hi - lo) * um)
    q = jnp.sqrt(jnp.maximum((m12 ** 2 - (m1 + m2) ** 2) * (m12 ** 2 - (m1 - m2) ** 2), 0.0)) / (2 * m12)
    p3 = jnp.sqrt(jnp.maximum((M ** 2 - (m12 + m3) ** 2) * (M ** 2 - (m12 - m3) ** 2), 0.0)) / (2 * M)
    pmax = float(np.sqrt((M ** 2 - (m1 + m2 + m3) ** 2) * (M ** 2 - (m1 + m2 - m3) ** 2)) / (2 * M)) + 1e-12
    qmax = float(np.sqrt(((M - m3) ** 2 - (m1 + m2) ** 2) * ((M - m3) ** 2 - (m1 - m2) ** 2)) / (2 * (M - m3))) + 1e-12
    ok = ua < (q * p3) / (qmax * pmax)
    first = jnp.argmax(ok, axis=0)
    accepted = jnp.any(ok, axis=0)
    pick = lambda a: jnp.take_along_axis(a, first[None, :], axis=0)[0]          # noqa: E731
    m12, q, p3 = pick(m12), pick(q), pick(p3)
    P3 = isotropic(k3, n, dtype) * p3[:, None]
    dq = isotropic(kq, n, dtype) * q[:, None]
    E12 = jnp.sqrt(m12 ** 2 + p3 ** 2)
    out1 = boost(jnp.sqrt(q ** 2 + m1 ** 2), dq, -P3, E12, m12)
    out2 = boost(jnp.sqrt(q ** 2 + m2 ** 2), -dq, -P3, E12, m12)
    return jnp.stack([out1, out2, P3], axis=1), accepted


def at_rest(key, M, ms, n, dtype=None, phase_space="flat", rounds=32):
    """(daughter momenta at rest, accepted [n]) (decays.at_rest): one mass -> [n, 2, 3], the daughter and its massless
    neutral partner; two masses -> [n, 2, 3]; three masses -> [n, 3, 3] (three_body). Two-body lanes always accept."""
    if len(ms) == 1:
        return two_body(key, M, ms[0], 0.0, n, dtype), jnp.ones(n, dtype=bool)
    if len(ms) == 2:
        return two_body(key, M, ms[0], ms[1], n, dtype), jnp.ones(n, dtype=bool)
    if len(ms) == 3:
        return three_body(key, M, ms, n, dtype, phase_space, rounds)
    raise ValueError(f"1 to 3 daughter masses, not {len(ms)}")


def decay(key, pdg, u, p, channels, masses, self_conjugate=(111,), phase_space="flat", rounds=32, dtype=None):
    """Daughters of the parents in flight with directions u [N, 3] and momenta p [N] (decays.decay, fixed shapes):
    dict pdg [N, D] (0 in an empty slot), pvec [N, D, 3], valid [N, D] and accepted [N] (False where a three-body
    decay ran out of rounds; its slots are still filled), D the largest number of daughters of any channel.

    channels, masses and self_conjugate as in decays.decay (static Python data): {positive parent code: ((branching
    ratio, daughter codes of the positive parent), ...)}; the negative parent takes the charge-conjugate daughters
    (masses only of the positive parent's daughters are needed: a conjugate has the same mass);
    a channel with one daughter has an implicit massless neutral partner that is not returned; a channel with no
    daughters emits nothing. Lanes whose |pdg| has no channels are not decayed (no valid slot). Every (parent,
    channel) pair is computed for all N lanes and selected per lane, so the cost grows with the number of channels.

    Keys: split(key) -> (channel, rest). One channel uniform per lane (from the channel key, used by parents with
    several channels); the rest-frame momenta of the j-th (parent, channel) pair in `channels` order from
    fold_in(rest, j), at_rest(phase_space, rounds). Draws differ from the reference's; the distributions do not.
    Computes in dtype (precision.float_of(u, p) when None)."""
    if dtype is None:
        dtype = dprec.float_of(u, p)
    u = jnp.asarray(u, dtype=dtype)
    p = jnp.asarray(p, dtype=dtype)
    pdg = jnp.asarray(pdg)
    n = pdg.shape[0]
    D = max([len(codes) for chans in channels.values() for _, codes in chans] + [1])
    m0 = jnp.zeros(n, dtype=dtype)
    for code, m in masses.items():
        m0 = jnp.where(jnp.abs(pdg) == abs(code), jnp.asarray(m, dtype=dtype), m0)   # a conjugate's mass is the same
    Msafe = jnp.where(m0 > 0, m0, 1.0)      # undecayed lanes (padding, codes without mass) get a dummy mass of 1
    E = jnp.hypot(p, Msafe)                 # so E > 0 everywhere and the boost has no 0/0 in its gradient
    P = u * p[:, None]
    sgn = jnp.sign(pdg)
    out_pdg = jnp.zeros((n, D), dtype=pdg.dtype)
    out_p = jnp.zeros((n, D, 3), dtype=dtype)
    valid = jnp.zeros((n, D), dtype=bool)
    accepted = jnp.ones(n, dtype=bool)
    kch, krest = jax.random.split(key)
    uch = jax.random.uniform(kch, (n,), dtype=dtype)
    j = 0
    for parent, chans in channels.items():
        on = jnp.abs(pdg) == parent
        M = _mass(masses, parent)
        if len(chans) > 1:
            cum = np.cumsum([br for br, _ in chans])
            ch = jnp.searchsorted(jnp.asarray(cum / cum[-1], dtype=dtype), uch, side="right")
        else:
            ch = jnp.zeros(n, dtype=jnp.int32)
        for c, (_, codes) in enumerate(chans):
            kc = jax.random.fold_in(krest, j)
            j += 1
            if not codes:
                continue
            sel = on & (ch == c)
            # charge conjugates share their masses: one rest-frame draw per (parent, channel) for both signs (lanes
            # of opposite sign are disjoint), with the positive daughters' masses, as the reference's one-channel case
            md = [_mass(masses, a) for a in codes]
            moms, acc = at_rest(kc, M, md, n, dtype, phase_space, rounds)
            plus = _conjugate(codes, 1, self_conjugate)
            minus = _conjugate(codes, -1, self_conjugate)
            for d in range(len(codes)):
                e = jnp.sqrt(jnp.sum(moms[:, d] ** 2, axis=1) + md[d] ** 2)
                lab = boost(e, moms[:, d], P, E, Msafe)
                code = jnp.where(sgn > 0, plus[d], minus[d]).astype(pdg.dtype)
                out_pdg = out_pdg.at[:, d].set(jnp.where(sel, code, out_pdg[:, d]))
                out_p = out_p.at[:, d].set(jnp.where(sel[:, None], lab, out_p[:, d]))
                valid = valid.at[:, d].set(valid[:, d] | sel)
            accepted = jnp.where(sel, acc, accepted)
    return dict(pdg=out_pdg, pvec=out_p, valid=valid, accepted=accepted)


def _mass(masses, code):
    """Mass of code, or of its charge conjugate when only that one is listed (they are equal)."""
    return float(masses[code] if code in masses else masses[-code])


def _conjugate(codes, sign, self_conjugate):
    return tuple(a if a in self_conjugate else sign * a for a in codes)
