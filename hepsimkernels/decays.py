"""Decay kinematics (NumPy reference): mass and lifetime tables by PDG code, exponential proper lifetimes, isotropic
directions, Lorentz boosts, two-body and flat three-body decays at rest, two-body decays in flight with a massless
partner (pi -> mu nu), and a table-driven decay of a batch of parents in flight. Momenta MeV/c, masses MeV/c^2,
times ns. JAX twin: decays_jax.

The physics tables are data: every function takes its masses, lifetimes and channels as arguments. PDG_MASS_MEV and
PDG_LIFETIME_NS are read-only defaults (PDG 2024) for callers without their own. No spin or polarisation is tracked
and three-body decays are uniform in phase space by default (no matrix element; three_body(phase_space=...)).

Random draws are part of the interface: each function documents the order in which it consumes the generator, so a
caller that switches to these functions keeps its random streams.
"""
from types import MappingProxyType

import numpy as np

__all__ = ["PDG_MASS_MEV", "PDG_LIFETIME_NS", "mass_mev", "lifetime_ns", "sample_proper_lifetime", "isotropic",
           "boost", "two_body_momentum", "two_body", "three_body", "at_rest", "two_body_massless",
           "charge_conjugate", "decay"]

PDG_MASS_MEV = MappingProxyType({11: 0.51099895, -11: 0.51099895, 13: 105.6583755, -13: 105.6583755, 111: 134.9768,
                                 211: 139.57039, -211: 139.57039, 130: 497.611, 321: 493.677, -321: 493.677})
# pi0 (8.4e-8 ns) is left out: it decays at its production point; electrons are stable
PDG_LIFETIME_NS = MappingProxyType({13: 2196.9811, -13: 2196.9811, 211: 26.033, -211: 26.033, 130: 51.16,
                                    321: 12.380, -321: 12.380})
PHASE_SPACE = ("flat", "legacy_m12sq")


def _lookup(pdg, table, what):
    pdg = np.asarray(pdg)
    codes = np.asarray(list(table))
    values = np.asarray(list(table.values()), dtype=float)
    hit = pdg[..., None] == codes
    if not np.all(hit.any(axis=-1)):
        raise ValueError(f"pdg must contain only codes of the {what} table {sorted(table)}")
    return np.asarray(values[np.argmax(hit, axis=-1)])


def mass_mev(pdg, table=PDG_MASS_MEV):
    """Masses of scalar/array PDG codes from `table` (code -> MeV/c^2); a code outside the table raises ValueError."""
    return _lookup(pdg, table, "mass")


def lifetime_ns(pdg, table=PDG_LIFETIME_NS):
    """Mean proper lifetimes [ns] of scalar/array PDG codes from `table`; a code outside the table raises ValueError."""
    return _lookup(pdg, table, "lifetime")


def sample_proper_lifetime(rng, pdg, table=PDG_LIFETIME_NS):
    """Exponential proper lifetimes [ns], shape of pdg: one rng.exponential call with the table lifetimes as scale.

    Integrate d(proper time) = m ds / (p c) along the flight; at fixed momentum the decay distance is
    (p / m) c tau."""
    return rng.exponential(lifetime_ns(pdg, table))


def isotropic(rng, n):
    """n unit vectors uniform on the sphere, [n, 3]. Draws: n uniforms for cos(theta), then n for phi.

    Bit for bit the same as cos(theta) = 2 rng.random(n) - 1, phi = 2 pi rng.random(n) (tests/test_decays.py)."""
    c = rng.uniform(-1.0, 1.0, n)
    ph = rng.uniform(0.0, 2 * np.pi, n)
    s = np.sqrt(np.maximum(1 - c * c, 0.0))
    return np.stack([s * np.cos(ph), s * np.sin(ph), c], axis=1)


def boost(e, pv, P, E, M):
    """Momenta [n, 3] in the lab of particles with rest-frame energy e [n] and momentum pv [n, 3], boosted from the
    rest frame of a system of momentum P [n, 3], energy E [n] and mass M [n]. A system at rest leaves pv unchanged."""
    b = P / E[:, None]
    g = E / M
    bp = np.sum(b * pv, axis=1)
    b2 = np.sum(b * b, axis=1)
    coef = np.where(b2 > 0, (g - 1) * bp / np.where(b2 > 0, b2, 1.0), 0.0) + g * e
    return pv + coef[:, None] * b


def two_body_momentum(M, m1, m2):
    """Momentum of either daughter of a two-body decay M -> m1 m2 at rest (M > m1 + m2); scalars or arrays."""
    return np.sqrt(np.maximum((M ** 2 - (m1 + m2) ** 2) * (M ** 2 - (m1 - m2) ** 2), 0.0)) / (2 * M)


def two_body(M, m1, m2, n, rng):
    """Momenta [n, 2, 3] of an isotropic two-body decay at rest. Draws: isotropic(rng, n)."""
    d = isotropic(rng, n) * two_body_momentum(M, m1, m2)
    return np.stack([d, -d], axis=1)


def three_body(M, ms, n, rng, phase_space="flat"):
    """Momenta [n, 3, 3] of a three-body decay M -> m1 m2 m3 at rest (accept-reject on the Dalitz plane).

    phase_space="flat" (default): uniform in phase space, dGamma ~ |p1*| |p3| dm12 (PDG kinematics): m12 uniform on
    [m1 + m2, M - m3], accepted with weight q p3 (q = |p1*| in the 12 frame, p3 in the rest frame).
    phase_space="legacy_m12sq": m12^2 uniform with the same weight q p3, so the m12 density carries an extra factor
    m12 (not phase space: about a 30 % tilt across the Dalitz plot of K -> pi pi0 pi0). Kept to reproduce the draws
    of earlier callers bit for bit.

    Draws per pass over the k pending decays: k uniforms for m12 (or m12^2), k for the acceptance, then
    isotropic(rng, a) for the direction of daughter 3 and isotropic(rng, a) for the 1-2 axis (a = accepted); passes
    repeat until done. M <= m1 + m2 + m3 raises ValueError."""
    if phase_space not in PHASE_SPACE:
        raise ValueError(f"phase_space must be one of {PHASE_SPACE}, not {phase_space!r}")
    m1, m2, m3 = ms
    if not M > m1 + m2 + m3:
        raise ValueError(f"three-body decay below threshold: M = {M} <= {m1} + {m2} + {m3}")
    out = np.zeros((n, 3, 3))
    todo = np.arange(n)
    while todo.size:
        k = todo.size
        if phase_space == "flat":
            m12 = (m1 + m2) + ((M - m3) - (m1 + m2)) * rng.random(k)
        else:
            lo, hi = (m1 + m2) ** 2, (M - m3) ** 2
            m12 = np.sqrt(lo + (hi - lo) * rng.random(k))
        # momenta in the 12 frame and of 3 in the rest frame
        q = np.sqrt(np.maximum((m12 ** 2 - (m1 + m2) ** 2) * (m12 ** 2 - (m1 - m2) ** 2), 0)) / (2 * m12)
        p3 = np.sqrt(np.maximum((M ** 2 - (m12 + m3) ** 2) * (M ** 2 - (m12 - m3) ** 2), 0)) / (2 * M)
        pmax = np.sqrt(((M ** 2 - (m1 + m2 + m3) ** 2) * (M ** 2 - (m1 + m2 - m3) ** 2))) / (2 * M) + 1e-12
        qmax = np.sqrt(((M - m3) ** 2 - (m1 + m2) ** 2) * ((M - m3) ** 2 - (m1 - m2) ** 2)) / (2 * (M - m3)) + 1e-12
        ok = rng.random(k) < (q * p3) / (qmax * pmax)
        i = todo[ok]
        m12, q, p3 = m12[ok], q[ok], p3[ok]
        kk = i.size
        d3 = isotropic(rng, kk)
        P3 = d3 * p3[:, None]
        dq = isotropic(rng, kk)
        e1 = np.sqrt(q ** 2 + m1 ** 2)
        e2 = np.sqrt(q ** 2 + m2 ** 2)
        # boost the 12 pair (momentum -P3, mass m12) from its rest frame
        P12 = -P3
        E12 = np.sqrt(m12 ** 2 + p3 ** 2)
        for j, (e, pv) in enumerate(((e1, dq * q[:, None]), (e2, -dq * q[:, None]))):
            out[i, j] = boost(e, pv, P12, E12, m12)
        out[i, 2] = P3
        todo = todo[~ok]
    return out


def at_rest(M, ms, n, rng, phase_space="flat"):
    """Daughter momenta at rest: one mass -> [n, 2, 3], the daughter and its massless neutral partner (two-body);
    two masses -> [n, 2, 3] (two-body); three masses -> [n, 3, 3] (three_body with phase_space)."""
    if len(ms) == 1:
        return two_body(M, ms[0], 0.0, n, rng)
    if len(ms) == 2:
        return two_body(M, ms[0], ms[1], n, rng)
    if len(ms) == 3:
        return three_body(M, ms, n, rng, phase_space)
    raise ValueError(f"1 to 3 daughter masses, not {len(ms)}")


def _momenta(pvec):
    pvec = np.asarray(pvec, dtype=float)
    if pvec.ndim != 2 or pvec.shape[1] != 3 or not np.all(np.isfinite(pvec)):
        raise ValueError("pvec must be finite with shape (N, 3)")
    return pvec


def two_body_massless(rng, pvec, m_parent, m_daughter):
    """Return (daughter_pvec, partner_pvec), each [N, 3], of parents of mass m_parent and momenta pvec [N, 3]
    decaying isotropically (rest frame) to a daughter of mass m_daughter and a massless partner (pi -> mu nu).

    Draws: N uniforms for cos(theta), then N for phi. The boost is nonsingular for a parent at rest; pvec is not
    modified; an empty batch is supported."""
    pvec = _momenta(pvec)
    costh = rng.uniform(-1.0, 1.0, len(pvec))
    phi = rng.uniform(0.0, 2 * np.pi, len(pvec))
    sinth = np.sqrt(np.maximum(1 - costh * costh, 0.0))
    direction = np.column_stack((sinth * np.cos(phi), sinth * np.sin(phi), costh))
    pstar = (m_parent - m_daughter) * (m_parent + m_daughter) / (2 * m_parent)
    rest = pstar * direction
    ed = np.hypot(pstar, m_daughter)
    ep = np.hypot(np.linalg.norm(pvec, axis=1), m_parent)
    projection = np.sum(pvec * rest, axis=1) / (ep + m_parent)
    daughter = rest + ((ed + projection) / m_parent)[:, None] * pvec
    partner = -rest + ((pstar - projection) / m_parent)[:, None] * pvec
    return daughter, partner


def charge_conjugate(codes, sign, self_conjugate=(111,)):
    """Daughter codes of a parent of charge sign `sign` from those of the positive parent."""
    return tuple(a if a in self_conjugate else sign * a for a in codes)


def decay(rng, pdg, u, p, channels, masses, keep=None, self_conjugate=(111,), phase_space="flat"):
    """Daughters of the parents in flight with directions u [N, 3] and momenta p [N]: dict pdg [K], parent [K]
    (row in the input), pvec [K, 3].

    channels: {positive parent code: ((branching ratio, daughter codes of the positive parent), ...)}, in the order
    the parents are decayed; the negative parent takes the charge-conjugate daughters (self_conjugate codes stay).
    Only a channel with one daughter has an implicit massless neutral partner (mu nu); a channel with two or three
    daughters is decayed as exactly those daughters, so listing a semileptonic decay without its neutrino (K+ ->
    pi0 mu+ nu as (111, -13)) decays it as two-body: an approximation of the caller's table. A channel with no
    daughters emits nothing. Three-body channels use three_body(phase_space=...).
    masses: code -> mass for the parents and daughters (lanes of other codes take mass 0 and are not decayed).
    keep(code) -> bool selects the daughters returned (all by default); the others are drawn but not returned.

    Draws, per parent code in `channels` order with any lanes: one channel -> its daughter momenta at rest for all
    of those lanes at once (at_rest), split by parent sign (+ then -); several channels -> one uniform per lane for
    the channel, then per channel and sign (+ then -) with lanes, at_rest for those lanes. Daughters are returned in
    the same order: parent code, (channel,) sign, daughter."""
    pdg = np.asarray(pdg)
    m0 = np.zeros(pdg.shape)
    for k, v in masses.items():
        m0[pdg == k] = v
    E = np.hypot(p, m0)
    P = u * p[:, None]
    blocks = []

    def emit(idx, codes, moms):
        for j, c in enumerate(codes):
            if keep is not None and not keep(c):
                continue
            pv = boost(np.hypot(np.linalg.norm(moms[:, j], axis=1), masses[c]), moms[:, j], P[idx], E[idx], m0[idx])
            blocks.append((np.full(idx.size, c), idx, pv))

    for parent, chans in channels.items():
        lanes = np.flatnonzero(np.abs(pdg) == parent)
        if not lanes.size:
            continue
        M = masses[parent]
        sgn = np.sign(pdg[lanes])
        if len(chans) == 1:
            codes = tuple(chans[0][1])
            if not codes:
                continue
            moms = at_rest(M, [masses[a] for a in codes], lanes.size, rng, phase_space)
            for sign in (1, -1):
                k = lanes[sgn == sign]
                if k.size:
                    emit(k, charge_conjugate(codes, sign, self_conjugate), moms[sgn == sign])
            continue
        cum = np.cumsum([br for br, _ in chans])
        ch = np.searchsorted(cum / cum[-1], rng.random(lanes.size), side="right")
        for c, (_, codes) in enumerate(chans):
            for sign in (1, -1):
                k = lanes[(ch == c) & (sgn == sign)]
                if not k.size or not codes:
                    continue
                cc = charge_conjugate(codes, sign, self_conjugate)
                emit(k, cc, at_rest(M, [masses[a] for a in cc], k.size, rng, phase_space))
    if not blocks:
        return dict(pdg=np.zeros(0, np.int64), parent=np.zeros(0, np.int64), pvec=np.zeros((0, 3)))
    return dict(pdg=np.concatenate([b[0] for b in blocks]), parent=np.concatenate([b[1] for b in blocks]),
                pvec=np.concatenate([b[2] for b in blocks]))
