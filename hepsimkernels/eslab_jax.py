"""JAX twin of eslab.electron_slab (e-/e+ through a slab with msc, annihilation and optional field and compaction).

Same physics and step logic as eslab; how the NumPy constructs map to JAX:
  * every cross section, stopping power, range, soft/hard msc rate and u_c is a host table on a uniform ln T grid
    (build_tables, float64 from the NumPy models), interpolated linearly in ln T in the kernel;
  * the Seltzer-Berger photon energy comes from an inverse-CDF table in x = ln(k / kcut) / ln(T / kcut) per ln T node,
    its nodes crowded towards the hard end
    (the node picked with the linear-interpolation weight) instead of rejection sampling;
  * rejection samplers (Moller/Bhabha transfer, 2BS photon angle) run a fixed number of rounds;
  * the step loop is a lax.while_loop over all tracks, finished tracks masked; photons, deltas and annihilation photons
    are returned as per-track counts and energy sums, not as lists (lane_step_photons optionally records each step's
    bremsstrahlung emission only, without photon transport);
  * annihilation is thinned against its value at half the pre-step energy as in eslab;
  * the GS step below emsc.MSC_ENERGY_LIMIT is emsc_gs_jax (Geant4's fUseSafetyPlus step and SampleMSC, the Mott
    rejection function evaluated from the material's 31-energy tables), the WentzelVI step above it emsc_vi_jax
    (closed forms, its SampleScattering loop a nested lax.while_loop); msc deflections use u = 1 - cos theta (no
    cosine rounding in float32).
The kernel computes in the dtype of T (shared kernel, hepsimkernels.precision.float_of): float64 from host code,
the device float inside a dprec.jit stage. Energies in MeV, lengths in mm.
"""
from functools import partial
from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from . import eannihil, ebrem, eioni, eloss, eloss_jax, emsc, emsc_vi, eslab
from . import emsc_gs as EG
from . import emsc_gs_jax as GJ
from . import emsc_vi_jax as VJ
from .musecondaries_jax import direction as _direction
from . import ehelix_jax as EH
from .ehelix_jax import SCAN_UNROLL, UNROLL, _unroll  # noqa: F401  (eslab_jax names)
from . import precision as dprec
from .eloss import ME

NT = 513                      # ln T nodes from eslab.T_STOP to 1 GeV
NX = 257                      # inverse-CDF nodes of the brem photon energy
REJECT_ROUNDS = 24            # fixed rounds of the rejection samplers
C_POWER = 3.0                 # brem CDF nodes C = 1 - (1 - u)^C_POWER, u uniform on [0, 1]
C_NODES = 1.0 - (1.0 - np.linspace(0.0, 1.0, NX)) ** C_POWER
_CACHE = {}


class Tables(NamedTuple):
    lnt0: object
    dlnt: object
    sig_b: object     # (NT,) brem above kcut [mm-1]
    sig_d: object     # (NT,) delta above tcut
    dedx: object      # (NT,) restricted continuous loss [MeV/mm]
    sig_a: object     # (NT,) annihilation in flight
    lam1: object      # (NT,) first transport mean free path [mm] (GS with the Mott correction)
    rng: object       # (NT,) restricted CSDA range [mm]
    lna: object       # (NT,) ln of the GS screening parameter A
    gs_rej: object    # (31, 32) GS Mott rejection function on (energy node, sin(theta/2) node)
    gs_spl: object    # (31, 4) its last-bin cubic
    brem_cum: object  # (nel, NT) cumulative element fractions of brem
    brem_x: object    # (NT, NX) inverse CDF: x at the CDF values C_NODES
    z: object         # (nel,)
    ffa: object       # (nel,) nuclear form factor constant [MeV-2] (WentzelVI)
    mott: object      # (nel, 5, 6) electron Mott fit coefficients (WentzelVI)
    el_n: object      # (nel,) atoms per mm3
    el_mass: object   # (nel,) target mass [MeV] (Coulomb recoil)
    inva23: object    # () atom-weighted A^(-2/3)
    radlen: object    # () radiation length [mm]
    gs_lnuc: object   # (NR, 241) GS step (emsc_gs_jax.host_tables): ln u_c on (ln rate, ln T) of emsc
    gs_lsig1: object  # (241,) ln Sigma_1 on emsc's T grid
    gs_soft: object   # (241, NU) ln of the soft share of Sigma_1 on (ln T, ln u_c)
    gs_lnl0: object   # (NT,) ln lambda_0 (elastic mean free path)
    gs_lsn: object    # (NT,) ln(Sigma_0 / N) (trial rate of the screened Rutherford sampler)
    gs_q1: object     # (NT,) Mott first-moment factor mcToQ1
    gs_g2: object     # (NT,) Mott second-moment factor mcToG2PerG1
    gs_dfac: object   # () the trapped test's range factor


def _grid():
    lnt = np.linspace(np.log(eslab.T_STOP), np.log(ebrem.T_MAX), NT)
    return lnt, np.clip(np.exp(lnt), eslab.T_STOP, ebrem.T_MAX)


def build_tables(mat, tcut, kcut, positron=False, max_hard_path=np.inf, pcut=None):
    """Host float64 tables of `mat` for the cuts and particle; pcut: the e+ production threshold of the GS
    scattering-power correction (default tcut). max_hard_path is accepted for callers and not used (the GS step of
    option 4 sets its own hard collisions per half step, emsc_gs)."""
    key = (mat.name, float(tcut), float(kcut), bool(positron), None if pcut is None else float(pcut))
    if key in _CACHE:
        return _CACHE[key]
    lnt, T = _grid()
    sb, sd = eslab._sigmas(mat, T, tcut, kcut, positron)
    dedx = eioni.dedx_restricted(mat, T, tcut, positron) + ebrem.dedx_restricted(mat, T, kcut, positron)
    sa = eannihil.xsec_per_mm(mat, T) if positron else np.zeros_like(T)
    lam1 = emsc.lambda1(mat, T, tcut, positron, pcut)
    rng = eslab.csda_range(mat, T, tcut, kcut, positron)
    lna = np.log(emsc.gs_params(mat, T, tcut, positron, pcut)[0])
    _, gs_rej, gs_spl = emsc.gs_material(mat, positron)
    z, n, a, ff, mass, inva23 = emsc_vi.material(mat)
    on = T > kcut
    part = np.zeros((z.size, T.size))
    if on.any():
        part[:, on] = ebrem._partial_xsec(mat, T[on], kcut, positron)
    tot = part.sum(axis=0)
    brem_cum = np.cumsum(part, axis=0) / np.where(tot > 0, tot, 1.0)
    brem_x = _brem_inverse_cdf(mat, T, kcut, positron)
    mott = emsc.mott_coefficients()[np.minimum(z, 92).astype(int)]
    out = Tables(lnt[0], lnt[1] - lnt[0], sb, sd, dedx, sa, lam1, rng, lna, gs_rej, gs_spl, brem_cum, brem_x, z, ff,
                 mott, n, mass, np.float64(inva23), np.float64(eloss.radiation_length_mm(mat)),
                 **GJ.host_tables(mat, tcut, positron, pcut, T))
    _CACHE[key] = out
    return out


def _brem_inverse_cdf(mat, T, kcut, positron):
    """x at the CDF values C_NODES for each T node: photon density in x = ln(k / kcut) / ln(T / kcut) is proportional
    to k dsigma/dk with the Ter-Mikaelian factor (ebrem._kdsdk_material). C_NODES crowd towards 1, where the
    Seltzer-Berger density falls steeply at k -> T."""
    out = np.tile(C_NODES, (T.size, 1))
    on = np.flatnonzero(T > kcut * 1.0001)
    if on.size == 0:
        return out
    xf = 1.0 - (1.0 - np.linspace(0.0, 1.0, 8 * NX)) ** 3
    Tj = T[on][:, None]
    k = kcut * (Tj / kcut) ** xf[None, :]
    dens = ebrem._kdsdk_material(mat, k.ravel(), np.broadcast_to(Tj, k.shape).ravel(), positron).reshape(k.shape)
    cdf = np.concatenate([np.zeros((on.size, 1)), np.cumsum(0.5 * (dens[:, 1:] + dens[:, :-1]) * np.diff(xf),
                                                              axis=1)], axis=1)
    cdf /= np.where(cdf[:, -1:] > 0, cdf[:, -1:], 1.0)
    for r, j in enumerate(on):
        out[j] = np.interp(C_NODES, cdf[r], xf)
    return out


def _interp(tab, lnt0, dlnt, T):
    """Linear interpolation in ln T of a (NT,) or (m, NT) table at T (clamped to the grid)."""
    f = jnp.clip((jnp.log(jnp.maximum(T, 1e-30)) - lnt0) / dlnt, 0.0, NT - 1.000001)
    i = f.astype(jnp.int32)
    w = f - i
    return tab[..., i] * (1 - w) + tab[..., i + 1] * w


def _rotate_uz(d, cost, phi):
    """Directions at polar cos `cost` and azimuth phi about the unit vectors d (CLHEP rotateUz)."""
    sint = jnp.sqrt(jnp.clip((1 - cost) * (1 + cost), 0.0, None))
    x, y, zl = sint * jnp.cos(phi), sint * jnp.sin(phi), cost
    u1, u2, u3 = d[:, 0], d[:, 1], d[:, 2]
    up = u1 * u1 + u2 * u2
    s = jnp.sqrt(jnp.where(up > 0, up, 1.0))
    o0 = jnp.where(up > 0, (u1 * u3 * x - u2 * y) / s + u1 * zl, jnp.where(u3 > 0, x, -x))
    o1 = jnp.where(up > 0, (u2 * u3 * x + u1 * y) / s + u2 * zl, jnp.where(u3 > 0, y, -y))
    o2 = jnp.where(up > 0, -s * x + u3 * zl, jnp.where(u3 > 0, zl, -zl))
    o = jnp.stack([o0, o1, o2], axis=1)
    return o / jnp.linalg.norm(o, axis=1, keepdims=True)


def _rotate_u(d, u, phi):
    """Directions at polar u = 1 - cos theta and azimuth phi about d, the sine from u (exact at small angles)."""
    o = _direction(1.0 - u, phi, d, omc=u)
    return o / jnp.linalg.norm(o, axis=1, keepdims=True)


# the field steps live in ehelix_jax (same kernels); the old names stay for callers
K_FIELD = EH.K
_hframe, _sc = EH._hframe, EH._sc
_helix = helix = EH.helix
_to_plane = to_plane = EH.to_plane


def _pick(cum, u):
    """Row index of cumulative fractions cum (m, n) for uniforms u (n,)."""
    return jnp.minimum((u[None, :] > cum).sum(axis=0), cum.shape[0] - 1)


def _sample_delta(key, T, tcut, positron, dt, unroll=False):
    """G4MollerBhabhaModel transfer with REJECT_ROUNDS rejection rounds (the last trial if none is accepted)."""
    tmax = T if positron else 0.5 * T
    ok = tcut < tmax
    Ts = jnp.where(ok, T, 4 * tcut + 1.0)
    tmax = Ts if positron else 0.5 * Ts
    xmin, xmax = tcut / Ts, tmax / Ts
    gam = (Ts + ME) / ME
    beta2 = 1.0 - 1.0 / (gam * gam)
    if positron:
        y = 1.0 / (1.0 + gam)
        y2 = y * y
        y12 = 1.0 - 2.0 * y
        b1, b2 = 2.0 - y2, y12 * (3.0 + y2)
        b4 = y12 ** 3
        b3 = b4 + y12 * y12
        yy = xmax * xmax
        grej = 1.0 + (yy * yy * b4 - xmin ** 3 * b3 + yy * b2 - xmin * b1) * beta2

        def zfun(x):
            xx = x * x
            return 1.0 + (xx * xx * b4 - x * xx * b3 + xx * b2 - x * b1) * beta2
    else:
        gg = (2.0 * gam - 1.0) / (gam * gam)
        yv = 1.0 - xmax
        grej = 1.0 - gg * xmax + xmax * xmax * (1.0 - gg + (1.0 - gg * yv) / (yv * yv))

        def zfun(x):
            yv = 1.0 - x
            return 1.0 - gg * x + x * x * (1.0 - gg + (1.0 - gg * yv) / (yv * yv))

    def body(i, carry):
        val, done = carry
        u = jax.random.uniform(jax.random.fold_in(key, i), (2,) + T.shape, dt)
        x = xmin * xmax / (xmin * (1.0 - u[0]) + xmax * u[0])
        acc = grej * u[1] <= zfun(x)
        return jnp.where(done, val, x), done | acc

    x, _ = lax.fori_loop(0, REJECT_ROUNDS, body, (xmin, jnp.zeros(T.shape, bool)), **_unroll(unroll))
    return x * Ts


def _cos_2bs(key, T, k, z, dt, unroll=False):
    """G4Generator2BS photon polar cosine with REJECT_ROUNDS rounds (ebrem.sample_cos_theta)."""
    energy = T + ME
    ratio = (energy - k) / energy
    ratio1 = (1 + ratio) ** 2
    ratio2 = 1 + ratio * ratio
    gam = energy / ME
    beta = jnp.sqrt((gam - 1) * (gam + 1)) / gam
    fz = 0.00008116224 * jnp.cbrt(z) * jnp.cbrt(z + 1)
    ymax = 2 * beta * (1 + beta) * gam * gam

    def rej(y):
        y2 = (1 + y) ** 2
        x = 4 * y * ratio / y2
        return 4 * x - ratio1 - (ratio2 - x) * jnp.log(fz / y2)

    gmax = jnp.maximum(rej(jnp.zeros_like(T)), rej(ymax))

    def body(i, carry):
        val, done = carry
        u = jax.random.uniform(jax.random.fold_in(key, i), (2,) + T.shape, dt)
        yy = u[0] * ymax / (1 + ymax * (1 - u[0]))
        acc = (u[1] * gmax <= rej(yy)) & (yy <= ymax)
        return jnp.where(done, val, yy), done | acc

    y, _ = lax.fori_loop(0, REJECT_ROUNDS, body, (jnp.zeros_like(T), jnp.zeros(T.shape, bool)), **_unroll(unroll))
    return 1 - 2 * y / ymax


MOTT = "option4"   # the one Mott treatment of option 4 (GS rejection functions, WentzelVI fit); kept as a static tag


class SlabOut(NamedTuple):
    T: object
    direction: object
    position: object
    path: object
    continuous: object
    stopped: object
    reflected: object
    annihilated: object
    n_photons: object
    photon_energy: object
    n_deltas: object
    delta_energy: object
    n_annihilation: object
    annihilation_energy: object
    steps: object        # loop iterations used (all tracks)


class BremsPhotonRecord(NamedTuple):
    """At most one bremsstrahlung emission per lane per step, not a propagated photon or flux-exit record.

    energy (n,) [MeV], position (n, 3) [mm] and direction (n, 3) are at emission in the slab frame;
    path (n,) [mm] is the parent's accumulated path at emission. valid (n,) marks emissions; all other
    entries are zero (including direction). Excludes annihilation photons, delta cascades and showers.
    """
    energy: object
    position: object
    direction: object
    path: object
    valid: object


def _slab_body(key, tab, mc, I, n, dt, L, tcut, kcut, dsmax, positron, msc, anni, mott, B, unroll=False,
               return_photons=False, boundary=None, safety=None):
    """One step of the slab loop as a function of the state dict (used by _run and by callers that embed the slab
    step in their own loop, e.g. with per-lane materials: tab / I from lane_tables). B: per-track fields or None.
    unroll (opt-in): the fixed-trip loops inside the step are unrolled (same draws, to rounding).
    return_photons is a static Python flag: False returns the existing state only; True returns
    (next_state, BremsPhotonRecord), using the same draws and pre-recoil photon direction. No extra RNG draws."""
    field = B is not None
    nel = tab.z.shape[0]

    def to_face(z, dz):
        return jnp.where(dz > 0, (L - z) / jnp.where(dz > 0, dz, 1.0), jnp.where(dz < 0, -z / jnp.where(dz < 0, dz, -1.0),
                                                                                 jnp.inf))

    def expo(k):
        return -jnp.log(jax.random.uniform(k, (n,), dt, minval=dprec.tiny_of(dt)))

    def body(st):
        # numbers of interaction lengths left (nlb photon + delta, nla annihilation, nlh hard Coulomb majorants), kept
        # from step to step as Geant4 does; -1 asks for a new draw. A state without all three draws every step.
        keep_nl = all(k in st for k in ("nlb", "nla", "nlh"))

        def left_or_draw(name, k):
            e = expo(k)
            return jnp.where(st[name] >= 0, st[name], e) if keep_nl else e

        live = ~st["stopped"] & ~st["exited"]
        ks = jax.random.split(jax.random.fold_in(key, st["it"]), 24)
        T = jnp.where(live, st["T"], 1.0)
        sb, sd = I(tab.sig_b, T), I(tab.sig_d, T)
        sig = sb + sd
        nb = left_or_draw("nlb", ks[0])
        free = jnp.where(sig > 0, nb / jnp.where(sig > 0, sig, 1.0), jnp.inf)
        dedx = I(tab.dedx, T)
        rem = jnp.maximum(eslab.STEP_FRACTION * T / jnp.where(dedx > 0, dedx, jnp.inf), eslab.FINAL_RANGE) - st["pend"]
        if anni:
            sa_max = I(tab.sig_a, eslab.SIGMA_MAX_FRACTION * T)
            na = left_or_draw("nla", ks[1])
            free_a = jnp.where(sa_max > 0, na / jnp.where(sa_max > 0, sa_max, 1.0), jnp.inf)
        else:
            free_a = jnp.full(n, jnp.inf, dt)
        x, d = st["x"], st["d"]
        if msc:
            zl = x[:, 2]
            safe = jnp.minimum(zl, L - zl) if safety is None else safety(x)
            vi = T > emsc.MSC_ENERGY_LIMIT
            rT = I(tab.rng, T)
            kv = VJ.kin(tab, T, tcut, positron)
            sh = jnp.where(vi, VJ.coulomb_xsec(kv)[0][-1], 0.0)
            nh = left_or_draw("nlh", ks[2])
            free_h = jnp.where(sh > 0, nh / jnp.where(sh > 0, sh, 1.0), jnp.inf)
            phys = jnp.minimum(jnp.minimum(free, rem), jnp.minimum(free_a, free_h))
            vst = VJ.step_limit(tab, T, tcut, positron, phys, rT, safe)
            # GS (pre-step T <= MSC_ENERGY_LIMIT): Geant4's fUseSafetyPlus step (emsc_gs)
            gst = GJ.step_limit(ks[3], tab, I, T, phys, rT, jnp.maximum(safe, 0.0))
            mt = jnp.where(vi, vst["t"], gst.t)
            mcap = jnp.where(mt < phys, mt, jnp.inf)
        else:
            mcap = free_h = jnp.full(n, jnp.inf, dt)
        limit = jnp.minimum(rem, mcap)
        plan = jnp.minimum(jnp.minimum(free, limit), jnp.minimum(free_a, free_h))
        if boundary is not None:
            plan = jnp.where(live, jnp.maximum(plan, 0.0), 0.0)
        if field or boundary is not None or msc:
            pm = jnp.sqrt(T * (T + 2 * ME))
            q = 1.0 if positron else -1.0
        if boundary is not None:
            def material_face(xx, uu, smax, on):
                proposed = jnp.where(on, jnp.maximum(smax, 0.0), 0.0)
                distance = boundary(xx, uu, pm, q, B, proposed)
                return jnp.where(on, distance, jnp.inf)
        if field:
            def hface(xx, uu, smax):
                return jnp.minimum(_to_plane(xx, uu, pm, q, B, L, smax, unroll),
                                   _to_plane(xx, uu, pm, q, B, 0.0, smax, unroll))
        if msc:
            # GS lanes: the geometric distance along the pre-step direction (msc: SampleMSC's zpath; trapped:
            # ComputeGeomPathLength; single scattering: the step), the angle and displacement in the direction's frame
            gsl = live & ~vi
            ms = gsl & (gst.mode == EG.MODE_MSC)
            tr = gsl & (gst.mode == EG.MODE_TRAPPED)
            s1h = gsl & gst.single
            res = GJ.sample_msc(ks[4], tab, I, T, plan, rT, ms, ms | tr)
            zgeo, par1 = GJ.geom_length(tab, I, T, plan, rT, gst.lam1, return_par=True)
            zz = jnp.where(ms, res.zpath, jnp.where(tr, zgeo, plan))
            par1 = jnp.where(tr, par1, -1.0)
            us = GJ.sample_single(ks[5], tab, I, T, s1h)
            ez = jnp.zeros_like(d).at[:, 2].set(1.0)
            ndir = jnp.where(s1h[:, None], _rotate_u(ez, us, 2 * jnp.pi * jax.random.uniform(ks[16], (n,), dt)),
                             res.direction)
            q1 = jnp.where(vi, vst["z"], zz)                    # both models: the whole geometric step
            if boundary is not None:
                g1 = material_face(x, d, q1, live)
            elif field:
                g1 = hface(x, d, q1)
            else:
                g1 = to_face(x[:, 2], d[:, 2])
            # an msc step ends inside the safety sphere (t <= safety) and never at a face; in float32 the sampled
            # path can round to t = safety at normal incidence, which the face query would read as an exit
            out1 = (g1 <= q1) & ~ms
            # with a boundary hook, an msc step whose face query still finds the face within it (rounding) leaves at
            # the face with its angle: a lane left on or just past a hook's face may never see it again
            em = ms & (g1 <= q1) if boundary is not None else jnp.zeros(n, bool)
            geo = jnp.where(out1 | em, g1, q1)
            if field:
                pv, dpost = _helix(x, d, pm, q, B, geo)
            else:
                pv, dpost = x + geo[:, None] * d, d
            if safety is None:
                psafe = jnp.clip(jnp.minimum(pv[:, 2], L - pv[:, 2]), 0.0, None)
            else:
                psafe = jnp.maximum(safety(pv), 0.0)
            # GS true length: the planned step, or on a face ComputeTrueStepLength (single scattering: the distance);
            # no scattering on a face, on a tiny step or on the last step (AlongStepDoIt)
            ttr = GJ.true_length(geo, plan, gst.lam1, par1, rT)
            step = jnp.where(out1, jnp.where(gst.mode == EG.MODE_SINGLE, geo, ttr), plan)
            sc = ~out1 & GJ.scatters(step, rT)
            xn = pv + VJ.cap_displacement(GJ.to_frame(dpost, res.displacement), jnp.where(sc & ~em, psafe, 0.0))
            dn = jnp.where(sc[:, None], GJ.to_frame(dpost, ndir), dpost)
            left = out1 | em
            if boundary is None:
                # eslab: an msc step that rounds onto (or past) a face or ends within FACE_TOL of it leaves there
                # with its angle when it points outward (the face query cannot see a face at s = 0)
                zc = xn[:, 2]
                hi = ms & (zc >= L - eslab.FACE_TOL) & (dn[:, 2] > 0)
                lo = ms & (zc <= eslab.FACE_TOL) & (dn[:, 2] < 0)
                zc = jnp.where(hi, L, jnp.where(lo, 0.0, jnp.where(ms, jnp.clip(zc, 0.0, L), zc)))
                xn = xn.at[:, 2].set(zc.astype(xn.dtype))
                left = out1 | hi | lo
            apply = jnp.ones(n, bool)
        elif field:
            g = hface(x, d, plan) if boundary is None else material_face(x, d, plan, live)
            left = g <= plan
            step = jnp.where(left, g, plan)
            xn, dn = _helix(x, d, pm, q, B, step)
            apply = jnp.ones(n, bool)
        else:
            g = to_face(x[:, 2], d[:, 2]) if boundary is None else material_face(x, d, plan, live)
            left = g <= plan
            step = jnp.where(left, g, plan)
            xn, dn = x + step[:, None] * d, d
            apply = jnp.ones(n, bool)
        if msc:
            # WentzelVI step (pre-step T > MSC_ENERGY_LIMIT): geometric length to the face, true length, scattering
            # and displacement at the step end in the frame of the post-step direction
            onv = live & vi
            vst = VJ.true_length(tab, vst, geo, phys, tcut, positron)
            dv, disp = VJ.sample_scattering(ks[20], tab, vst, dpost, tcut, positron, onv)
            xv = pv + VJ.cap_displacement(disp, jnp.where(out1, 0.0, psafe))
            xn = jnp.where(vi[:, None], xv, xn)
            dn = jnp.where(vi[:, None], dv, dn)
            step = jnp.where(vi, vst["t"], step)
        step = jnp.where(live, step, 0.0)
        xn = jnp.where(live[:, None], xn, x)
        dn = jnp.where(live[:, None], dn, d)
        pend = st["pend"] + step
        path = st["path"] + step
        app = live & apply
        loss = eloss_jax.sample_loss_electron(ks[6], mc, T, jnp.where(app, pend, 1e-6), tcut,
                                              jnp.where(app, dedx * pend, 0.0), positron,
                                              **({"unroll": True} if unroll else {})).astype(dt)
        out = app & (loss >= T - eslab.T_STOP)
        cont = st["cont"] + jnp.where(app, jnp.where(out, T, loss), 0.0)
        Tn = jnp.where(app, jnp.where(out, 0.0, T - loss), st["T"])
        pend = jnp.where(app, 0.0, pend)
        stopped = st["stopped"] | out
        exited = st["exited"] | (live & left & ~out)
        act = live & ~left & ~out
        nan, ean = st["nan"], st["ean"]
        if anni:
            nan = jnp.where(out, nan + 2, nan)
            ean = jnp.where(out, ean + 2 * ME, ean)
        # brem or delta at the step end (integral approach: sigma(post) / sigma(pre))
        hit = act & (free <= jnp.minimum(jnp.minimum(limit, free_a), free_h))
        Tp = jnp.where(hit, Tn, 1.0)
        sbp, sdp = I(tab.sig_b, Tp), I(tab.sig_d, Tp)
        r = jax.random.uniform(ks[7], (n,), dt) * sig
        brem = hit & (r < sbp)
        ioni = hit & ~brem & (r < sbp + sdp)
        # brem photon: node picked by the interpolation weight, x from the inverse CDF, element for the 2BS angle
        f = jnp.clip((jnp.log(Tp) - tab.lnt0) / tab.dlnt, 0.0, NT - 1.000001)
        j0 = f.astype(jnp.int32)
        jj = j0 + (jax.random.uniform(ks[8], (n,), dt) < f - j0)
        uc_ = jax.random.uniform(ks[9], (n,), dt)
        c = (1.0 - (1.0 - uc_) ** (1.0 / C_POWER)) * (NX - 1)          # node coordinate of the CDF value
        ci = jnp.minimum(c.astype(jnp.int32), NX - 2)
        xb = tab.brem_x[jj, ci] * (1 - (c - ci)) + tab.brem_x[jj, ci + 1] * (c - ci)
        kph = jnp.where(brem, kcut * jnp.exp(xb * jnp.log(jnp.maximum(Tp, kcut) / kcut)), 0.0)
        kph = jnp.minimum(kph, Tp)
        zb = tab.z[_pick(I(tab.brem_cum, Tp), jax.random.uniform(ks[10], (n,), dt))]
        cg = _cos_2bs(ks[11], Tp, jnp.where(brem, kph, 0.5 * Tp), zb, dt, unroll)
        dg = _rotate_uz(dn, cg, 2 * jnp.pi * jax.random.uniform(ks[12], (n,), dt))
        pp = jnp.sqrt(Tp * (Tp + 2 * ME))
        db = pp[:, None] * dn - kph[:, None] * dg
        db = db / jnp.linalg.norm(db, axis=1, keepdims=True)
        # delta ray
        w = jnp.where(ioni, _sample_delta(ks[13], Tp, tcut, positron, dt, unroll), 0.0)
        pd = jnp.sqrt(w * (w + 2 * ME))
        cd = jnp.minimum(w * (Tp + 2 * ME) / jnp.where(ioni, pd * pp, 1.0), 1.0)
        ddl = _rotate_uz(dn, cd, 2 * jnp.pi * jax.random.uniform(ks[14], (n,), dt))
        de = pp[:, None] * dn - pd[:, None] * ddl
        de = de / jnp.linalg.norm(de, axis=1, keepdims=True)
        dn = jnp.where(brem[:, None], db, jnp.where(ioni[:, None], de, dn))
        Tn = Tn - kph - w
        nph = st["nph"] + brem
        eph = st["eph"] + kph
        nde = st["nde"] + ioni
        ede = st["ede"] + w
        annih = st["annih"]
        if anni:
            ah = act & (free_a < jnp.minimum(jnp.minimum(limit, free), free_h))
            acc = ah & (jax.random.uniform(ks[15], (n,), dt) * sa_max <= I(tab.sig_a, jnp.where(ah, Tn, 1.0)))
            nan = jnp.where(acc, nan + 2, nan)
            ean = jnp.where(acc, ean + Tn + 2 * ME, ean)
            Tn = jnp.where(acc, 0.0, Tn)
            annih = annih | acc
            stopped = stopped | acc
        if msc:
            hh = act & (free_h < jnp.minimum(jnp.minimum(limit, free), free_a))
            Th = jnp.where(hh, Tn, 1.0)
            # WentzelVI regime: single Coulomb scattering above theta_max (thinned to the post-step rate)
            kp = VJ.kin(tab, Th, tcut, positron)
            keep = hh & vi & (Th >= emsc.MSC_ENERGY_LIMIT)      # G4VEmProcess: model active at the post-step energy
            keep = keep & (jax.random.uniform(ks[21], (n,), dt) * sh <= VJ.coulomb_xsec(kp)[0][-1])
            dc, trec = VJ.sample_coulomb(ks[22], tab, kp, dn)
            trec = jnp.where(keep, trec, 0.0)
            dn = jnp.where(keep[:, None], dc, dn)
            cont = cont + trec
            Tn = Tn - trec
        low = ~stopped & ~exited & (Tn <= eslab.T_STOP)
        cont = cont + jnp.where(low, Tn, 0.0)
        if anni:
            nan = jnp.where(low, nan + 2, nan)
            ean = jnp.where(low, ean + 2 * ME, ean)
        Tn = jnp.where(low, 0.0, Tn)
        stopped = stopped | low
        next_state = dict(T=Tn, d=dn, x=xn, path=path, pend=pend, cont=cont, stopped=stopped, exited=exited, annih=annih,
                          nph=nph, eph=eph, nde=nde, ede=ede, nan=nan, ean=ean, it=st["it"] + 1)
        if keep_nl:
            # used up at the pre-step cross sections; drawn again (-1) after the process's point, accepted or thinned
            next_state["nlb"] = jnp.where(live, jnp.where(hit, -1.0, jnp.maximum(nb - step * sig, 0.0)), st["nlb"])
            next_state["nla"] = (jnp.where(live, jnp.where(ah, -1.0, jnp.maximum(na - step * sa_max, 0.0)), st["nla"])
                                 if anni else st["nla"])
            next_state["nlh"] = (jnp.where(live & vi, jnp.where(hh, -1.0, jnp.maximum(nh - step * sh, 0.0)), st["nlh"])
                                 if msc else st["nlh"])
        if return_photons:
            zero = jnp.zeros((n,), dt)
            zero3 = jnp.zeros((n, 3), dt)
            photons = BremsPhotonRecord(jnp.where(brem, kph, zero), jnp.where(brem[:, None], xn, zero3),
                                        jnp.where(brem[:, None], dg, zero3), jnp.where(brem, path, zero), brem)
            return next_state, photons
        return next_state
    return body


@partial(jax.jit, static_argnames=("positron", "msc", "annihilation", "max_steps", "mott", "return_state"))
def _run(key, tab, mc, T0, d0, L, tcut, kcut, dsmax, positron, msc, annihilation, max_steps, mott, x0=None, B=None,
         st_in=None, it_end=None, return_state=False):
    """The step loop. Optional: start positions x0, per-track constant fields B (helix steps, faces along the
    helix), a state st_in to resume from (lane compaction) and a traced iteration bound it_end."""
    dt = dprec.float_of(T0)
    tab = Tables(*(jnp.asarray(v, dt) for v in tab))
    mc = eloss_jax.MatConsts(*(jnp.asarray(v, dt) for v in mc))
    n = T0.shape[0]
    L, tcut, kcut, dsmax = (jnp.asarray(v, dt) for v in (L, tcut, kcut, dsmax))
    anni = positron and annihilation
    field = B is not None
    if field:
        B = jnp.asarray(B, dt)
    if st_in is None:
        f32z = jnp.zeros(n, dt)
        st0 = dict(T=jnp.asarray(T0, dt), d=jnp.asarray(d0, dt), x=jnp.zeros((n, 3), dt), path=f32z, pend=f32z,
                   cont=f32z, stopped=T0 <= eslab.T_STOP, exited=jnp.zeros(n, bool), annih=jnp.zeros(n, bool),
                   nph=jnp.zeros(n, jnp.int32), eph=f32z, nde=jnp.zeros(n, jnp.int32), ede=f32z,
                   nan=jnp.zeros(n, jnp.int32), ean=f32z, it=jnp.int32(0), nlb=f32z - 1, nla=f32z - 1, nlh=f32z - 1)
        if x0 is not None:
            st0["x"] = jnp.asarray(x0, dt)
        z, dz = st0["x"][:, 2], st0["d"][:, 2]
        st0["exited"] = ~st0["stopped"] & (((z == 0) & (dz < 0)) | ((z == L) & (dz > 0)))
        st0["cont"] = jnp.where(st0["stopped"], st0["T"], 0.0)
        if anni:
            st0["nan"] = jnp.where(st0["stopped"], 2, 0)
            st0["ean"] = jnp.where(st0["stopped"], 2 * ME, 0.0)
        st0["T"] = jnp.where(st0["stopped"], 0.0, st0["T"])
    else:
        st0 = st_in
    stop_at = max_steps if it_end is None else jnp.minimum(it_end, max_steps)
    I = lambda tabv, T: _interp(tabv, tab.lnt0, tab.dlnt, T)
    body = _slab_body(key, tab, mc, I, n, dt, L, tcut, kcut, dsmax, positron, msc, anni, mott, B)

    def cond(st):
        return jnp.any(~st["stopped"] & ~st["exited"]) & (st["it"] < stop_at)

    st = lax.while_loop(cond, body, st0)
    if return_state:
        return st
    refl = st["exited"] & (st["d"][:, 2] < 0)
    return SlabOut(st["T"], st["d"], st["x"], st["path"], st["cont"], st["stopped"], refl, st["annih"], st["nph"],
                   st["eph"], st["nde"], st["ede"], st["nan"], st["ean"], st["it"])


def electron_slab(key, mat, T, d, length, tcut, kcut, positron=False, msc=False, annihilation=True, max_step=None,
                  hard_per_step=eslab.HARD_PER_STEP, max_steps=200_000, z0=None, field=None, chunk=None,
                  min_bucket=256, pcut=None):
    """eslab.electron_slab on the device: same arguments with a jax.random key; returns SlabOut (per-track
    secondary counts and energy sums). Computes in the dtype of T. Opt-in, as in eslab: z0 (start depth) and field
    (a 3-vector or (n, 3) per-track constant fields [T]: helix steps, faces along the helix). Tracks starting on a
    face and pointing outward exit without transport. chunk (positive integer): run the loop in rounds of `chunk`
    iterations and keep only the live lanes between rounds (padded to a power of two, at least
    min_bucket); statistically equivalent, not identical per seed (a lane's random numbers depend on its slot).
    pcut: the e+ production threshold (GS scattering-power correction of positrons), default tcut."""
    if chunk is not None and (not isinstance(chunk, (int, np.integer)) or isinstance(chunk, (bool, np.bool_)) or chunk <= 0):
        raise ValueError("electron_slab: chunk must be a positive integer")
    dt = dprec.float_of(T)
    T = jnp.asarray(T, dt)
    n = T.shape[0]
    dsmax = length / eslab.MSC_SLAB_STEPS if max_step is None else float(max_step)
    tab = build_tables(mat, tcut, kcut, positron, dsmax / hard_per_step if msc else np.inf, pcut)
    mc = eloss_jax.consts(mat)
    x0 = None
    if z0 is not None:
        z0 = np.broadcast_to(np.asarray(z0, float), (n,))
        if ((z0 < 0) | (z0 > length)).any():
            raise ValueError("electron_slab: z0 outside [0, length]")
        x0 = jnp.asarray(np.stack([np.zeros(n), np.zeros(n), z0], axis=1), dt)
    B = None if field is None else jnp.asarray(np.broadcast_to(np.asarray(field, float), (n, 3)), dt)
    args = (tab, mc, T, jnp.asarray(d, dt), length, tcut, kcut, dsmax, bool(positron), bool(msc), bool(annihilation),
            int(max_steps), MOTT)
    if chunk is None:
        if x0 is None and B is None:
            return _run(key, *args)
        return _run(key, *args, x0=x0, B=B)
    return _compacted(key, args, x0, B, int(chunk), int(min_bucket))


def _compacted(key, args, x0, B, chunk, min_bucket):
    """Rounds of `chunk` iterations; between rounds the live lanes are gathered into a power-of-two bucket (dead
    padding lanes are marked stopped) and finished lanes are written back on the host."""
    tab, mc, T, d, *rest = args
    n = T.shape[0]
    max_steps = rest[-2]
    st = _run(key, tab, mc, T, d, *rest, x0=x0, B=B, it_end=jnp.int32(chunk), return_state=True)
    final = {k: np.array(v) for k, v in st.items() if k != "it"}
    idx = np.arange(n)
    Bh = None if B is None else np.asarray(B)
    rounds = 1
    while True:
        it = int(st["it"])
        stv = {k: np.asarray(v) for k, v in st.items() if k != "it"}
        real = idx >= 0
        for k in final:
            final[k][idx[real]] = stv[k][real]
        live = real & ~stv["stopped"] & ~stv["exited"]
        if not live.any() or it >= max_steps:
            break
        keep = np.flatnonzero(live)
        m = max(min_bucket, 1 << int(np.ceil(np.log2(keep.size))))
        m = min(m, max(n, min_bucket))
        sel = np.concatenate([keep, np.full(m - keep.size, keep[0])])
        nst = {k: v[sel] for k, v in stv.items()}
        nst["stopped"][keep.size:] = True             # padding lanes: copies of a live lane, inert
        idx = np.concatenate([idx[keep], np.full(m - keep.size, -1)])
        Bc = None if Bh is None else jnp.asarray(Bh[np.maximum(idx, 0)])
        nst = {k: jnp.asarray(v) for k, v in nst.items()}
        nst["it"] = jnp.int32(it)
        st = _run(key, tab, mc, nst["T"], nst["d"], *rest, B=Bc, st_in=nst, it_end=jnp.int32(it + chunk),
                  return_state=True)
        rounds += 1
    refl = final["exited"] & (final["d"][:, 2] < 0)
    return SlabOut(final["T"], final["d"], final["x"], final["path"], final["cont"], final["stopped"], refl,
                   final["annih"], final["nph"], final["eph"], final["nde"], final["ede"], final["nan"], final["ean"],
                   np.int32(it))


class LaneTables(NamedTuple):
    """Slab tables of several layer types stacked on a leading axis (lane_tables), for per-lane materials."""
    tab: Tables       # (M, ...) arrays; elements padded to the largest count (zero-width picks), common ln T grid
    mc: object        # eloss_jax.MatConsts of (M,) arrays
    length: object    # (M,) slab thickness [mm]
    tcut: object      # (M,)
    kcut: object      # (M,)
    dsmax: object     # (M,) msc step cap


def lane_tables(layers, positron=False, msc=True, hard_per_step=eslab.HARD_PER_STEP):
    """LaneTables of layer types given as (material, length, tcut, kcut), (..., max_step) or (..., max_step, pcut),
    with the tables and step caps electron_slab would build for each of them on its own."""
    tabs, mcs, rows = [], [], []
    for spec in layers:
        mat, length, tcut, kcut = spec[:4]
        dsmax = length / eslab.MSC_SLAB_STEPS if len(spec) < 5 or spec[4] is None else float(spec[4])
        pcut = spec[5] if len(spec) > 5 else None
        tabs.append(build_tables(mat, tcut, kcut, positron, dsmax / hard_per_step if msc else np.inf, pcut))
        mcs.append(eloss_jax.consts(mat))
        rows.append((length, tcut, kcut, dsmax))
    nmax = max(t.z.size for t in tabs)

    def pad_el(a, fill):                       # (nel, ...) -> (nmax, ...), extra rows `fill` or a copy of the last
        extra = nmax - a.shape[0]
        if extra == 0:
            return np.asarray(a, float)
        rep = np.repeat(a[-1:], extra, axis=0) if fill is None else np.full((extra,) + a.shape[1:], fill, float)
        return np.concatenate([a, rep], axis=0)
    out = {}
    for f in Tables._fields:
        vals = [getattr(t, f) for t in tabs]
        if f in ("lnt0", "dlnt"):
            if len(set(float(v) for v in vals)) != 1:
                raise ValueError(f"lane_tables: {f} differs between layer types")
            out[f] = float(vals[0])
        elif f in ("z", "el_mass"):
            out[f] = np.stack([pad_el(np.asarray(v, float), 1.0) for v in vals])
        elif f == "el_n":                      # padded elements have no atoms: zero rates
            out[f] = np.stack([pad_el(np.asarray(v, float), 0.0) for v in vals])
        elif f == "brem_cum":
            out[f] = np.stack([pad_el(v, None) for v in vals])
        elif f == "ffa":
            out[f] = np.stack([pad_el(np.asarray(v, float), 0.0) for v in vals])
        elif f == "mott":
            out[f] = np.stack([pad_el(v, None) for v in vals])
        else:
            out[f] = np.stack([np.asarray(v, float) for v in vals])
    mc = eloss_jax.MatConsts(*(np.array([getattr(c, f) for c in mcs], float) for f in eloss_jax.MatConsts._fields))
    return LaneTables(Tables(**out), mc, *(np.array(c, float) for c in zip(*rows)))


class _Lanes:
    """A stacked table seen through the per-lane layer index: a[i] -> stack[mi, i] (shape without the layer axis)."""

    def __init__(self, a, mi):
        self.a, self.mi = a, mi
        self.shape = a.shape[1:]

    def __getitem__(self, idx):
        return self.a[(self.mi,) + (idx if isinstance(idx, tuple) else (idx,))]


def _interp_lanes(tab, lnt0, dlnt, T):
    """_interp of a _Lanes table: lane j reads its own layer's row."""
    f = jnp.clip((jnp.log(jnp.maximum(T, 1e-30)) - lnt0) / dlnt, 0.0, NT - 1.000001)
    i = f.astype(jnp.int32)
    w = f - i
    a, mi = tab.a, tab.mi
    if a.ndim == 2:
        return a[mi, i] * (1 - w) + a[mi, i + 1] * w
    return (a[mi, :, i] * (1 - w)[:, None] + a[mi, :, i + 1] * w[:, None]).T


def lane_state(T, d, z0, length, positron=False, annihilation=True):
    """Slab loop state for lanes starting at depth z0 in direction d (local frame) with kinetic energy T, as
    electron_slab starts them (below T_STOP: stopped; on a face pointing outward: exited). Device arrays. nlb, nla
    and nlh are the numbers of interaction lengths left of the photon + delta, annihilation and hard Coulomb
    processes (-1: draw at the next step); a state without them draws every step."""
    dt = dprec.float_of(T)
    T = jnp.asarray(T, dt)
    n = T.shape[0]
    zero = jnp.zeros(n, dt)
    x = jnp.zeros((n, 3), dt).at[:, 2].set(jnp.asarray(z0, dt))
    d = jnp.asarray(d, dt)
    stopped = T <= eslab.T_STOP
    z, dz = x[:, 2], d[:, 2]
    anni = positron and annihilation
    return dict(T=jnp.where(stopped, 0.0, T), d=d, x=x, path=zero, pend=zero, cont=jnp.where(stopped, T, 0.0),
                stopped=stopped, exited=~stopped & (((z == 0) & (dz < 0)) | ((z == length) & (dz > 0))),
                annih=jnp.zeros(n, bool), nph=jnp.zeros(n, jnp.int32), eph=zero, nde=jnp.zeros(n, jnp.int32), ede=zero,
                nan=jnp.where(stopped, 2, 0).astype(jnp.int32) if anni else jnp.zeros(n, jnp.int32),
                ean=jnp.where(stopped, 2 * ME, 0.0).astype(dt) if anni else zero, it=jnp.int32(0),
                nlb=zero - 1, nla=zero - 1, nlh=zero - 1)


def lane_step(key, lt, mi, st, B=None, positron=False, msc=True, annihilation=True, mott=None, unroll=False,
              *, boundary=None, safety=None):
    """One slab step for every lane of the state dict st (lane_state), lane j in layer type mi[j] of the LaneTables
    lt, with per-lane constant fields B (n, 3) [T] in the slab frame or None; finished lanes (stopped or exited) are
    left as they are. Traceable (call inside a jitted loop); the random stream is key folded with st["it"]. unroll
    (opt-in): fixed-trip loops unrolled (fewer device launches per step on a GPU).

    Optional keyword-only boundary and safety must be supplied together; their complete-material contract is
    identical to lane_step_photons. No photon record is allocated. Omitting both retains the slab geometry.
    """
    if (boundary is None) != (safety is None):
        raise ValueError("lane_step: boundary and safety must be supplied together")
    return _lane_step(key, lt, mi, st, B, positron, msc, annihilation, mott, unroll, False, boundary, safety)


def lane_step_photons(key, lt, mi, st, B=None, positron=False, msc=True, annihilation=True, mott=None, unroll=False,
                      *, boundary=None, safety=None):
    """lane_step with a fixed-shape bremsstrahlung-only emission record: (next_state, BremsPhotonRecord).

    Traceable inside jitted loops, with the same arguments, random keys and next state as lane_step. The record
    contains at most one photon per lane: its energy, emission position, pre-recoil direction, parent path and
    valid mask. Finished lanes and non-emitting steps have invalid, zero records (direction is also zero).
    This does not record annihilation photons or delta cascades, propagate a shower, or report flux at an exit.

    Optional keyword-only boundary(x, d, p, q, B, smax) replaces the step's axial face query with the earliest
    complete material exit in [0, smax], or inf; a lane on a face pointing out of the material gets 0 (an msc step
    whose path rounds onto the face it reports leaves there with its angle). safety(x) replaces the planar isotropic
    safety (the msc step limit, the GS skin and trapping test, and the displacement cap); both hooks
    must be supplied together. Hooks are deterministic, vectorized and JAX-traceable. B is None for straight
    legs, p is the leg momentum and q is +/-1. Inactive/completed legs receive zero proposed paths.
    """
    if (boundary is None) != (safety is None):
        raise ValueError("lane_step_photons: boundary and safety must be supplied together")
    return _lane_step(key, lt, mi, st, B, positron, msc, annihilation, mott, unroll, True, boundary, safety)


def _lane_step(key, lt, mi, st, B, positron, msc, annihilation, mott, unroll, return_photons,
               boundary=None, safety=None):
    """Shared lane setup for the state-only and bremsstrahlung-recording forms of the same slab step."""
    dt = dprec.float_of(st["T"])
    tab = Tables(*(v if isinstance(v, float) else _Lanes(jnp.asarray(v, dt), mi) for v in lt.tab))
    mc = eloss_jax.MatConsts(*(jnp.asarray(v, dt)[mi] for v in lt.mc))
    n = st["T"].shape[0]
    L, tcut, kcut, dsmax = (jnp.asarray(v, dt)[mi] for v in (lt.length, lt.tcut, lt.kcut, lt.dsmax))
    I = lambda tabv, T: _interp_lanes(tabv, tab.lnt0, tab.dlnt, T)
    body = _slab_body(key, tab, mc, I, n, dt, L, tcut, kcut, dsmax, bool(positron), bool(msc),
                      bool(positron and annihilation), MOTT,
                      None if B is None else jnp.asarray(B, dt), unroll, return_photons, boundary, safety)
    return body(st)


def compare_numpy(mat, T0, length, tcut, kcut, positron=False, msc=True, n=100_000, seed=1, z0=None, field=None,
                  chunk=None, isotropic=False):
    """Statistical parity with eslab.electron_slab: fates, loss of transmitted primaries, exit angle, displacement and
    secondary yields; two-sample chi2 (slabcompare.chi2) on equal-probability bins of the NumPy sample. z0, field and
    chunk as in electron_slab; isotropic: directions uniform on the sphere (with z0) instead of along +z."""
    import time
    from . import slabcompare as eslab_g4
    d = np.tile([0.0, 0.0, 1.0], (n, 1))
    if isotropic:
        g = np.random.default_rng(seed + 1000)
        ct, ph = g.uniform(-1, 1, n), g.uniform(0, 2 * np.pi, n)
        d = np.stack([np.sqrt(1 - ct ** 2) * np.cos(ph), np.sqrt(1 - ct ** 2) * np.sin(ph), ct], axis=1)
    t0 = time.time()
    r = eslab.electron_slab(np.random.default_rng(seed), mat, np.full(n, T0), d, length, tcut, kcut, positron,
                            msc=msc, z0=z0, field=field)
    t1 = time.time()
    fd = dprec.FLOAT             # the device float of this process (<PREFIX>_DEVICE_FLOAT)
    j = electron_slab(jax.random.PRNGKey(seed), mat, np.full(n, T0, fd), d.astype(fd), length, tcut, kcut, positron,
                      msc=msc, z0=z0, field=field, chunk=chunk)
    j = jax.tree_util.tree_map(np.asarray, j)
    t2 = time.time()
    th = lambda dd: np.arctan2(np.hypot(dd[:, 0], dd[:, 1]), dd[:, 2])
    tn, tj = ~r.stopped & ~r.reflected, ~j.stopped & ~j.reflected
    out = dict(material=mat.name, T=T0, length=length, positron=positron, msc=msc, n=n, seconds=[t1 - t0, t2 - t1],
               steps=int(j.steps), dtype=str(j.T.dtype))
    for k, a, b in (("stopped", r.stopped, j.stopped), ("reflected", r.reflected, j.reflected),
                    ("annihilated", r.annihilated, j.annihilated)):
        out[k] = [float(a.mean()), float(b.mean())]
    for k, a, b in (("loss", T0 - r.T[tn], T0 - j.T[tj]), ("theta", th(r.direction)[tn], th(j.direction)[tj]),
                    ("r", np.hypot(*r.position[tn, :2].T), np.hypot(*j.position[tj, :2].T))):
        e = eslab_g4.quantile_edges(a, 40, 0.0, max(a.max(), b.max()) * 1.0001)
        c, nb = eslab_g4.chi2(a, b, e)
        out[k] = dict(chi2_ndf=c / max(nb, 1), mean=[float(a.mean()), float(b.mean())],
                      err=float(a.std() / np.sqrt(a.size)))
    out["photons_per_event"] = [r.photons.track.size / n, float(j.n_photons.mean())]
    out["deltas_per_event"] = [r.deltas.track.size / n, float(j.n_deltas.mean())]
    out["photon_energy_per_event"] = [float(r.photons.energy.sum() / n), float(j.photon_energy.mean())]
    return out


def bench(mat, T0, length, tcut, kcut, n, positron=False, msc=True, reps=2, chunk=None, field=None):
    """Device throughput: seconds per call (after a compile call) for n primaries; float of the process setting;
    chunk (lane compaction) and field (constant 3-vector [T]) as in electron_slab."""
    import time
    fd = dprec.FLOAT
    d = np.tile(np.array([0.0, 0.0, 1.0], fd), (n, 1))
    T = np.full(n, T0, fd)
    kw = dict(msc=msc, chunk=chunk, field=field)
    t0 = time.time()
    out = electron_slab(jax.random.PRNGKey(0), mat, T, d, length, tcut, kcut, positron, **kw)
    jax.block_until_ready(out.T)
    first = time.time() - t0
    times = []
    for r in range(reps):
        t0 = time.time()
        out = electron_slab(jax.random.PRNGKey(r + 1), mat, T, d, length, tcut, kcut, positron, **kw)
        jax.block_until_ready(out.T)
        times.append(time.time() - t0)
    return dict(material=mat.name, T=T0, length=length, n=n, dtype=str(np.dtype(fd)), backend=jax.default_backend(),
                device=str(jax.devices()[0].device_kind), first_call_s=first, call_s=times, steps=int(out.steps),
                per_primary_us=1e6 * min(times) / n, chunk=chunk, field=None if field is None else list(field),
                stopped=float(np.mean(np.asarray(out.stopped))), reflected=float(np.mean(np.asarray(out.reflected))))


if __name__ == "__main__":
    import argparse
    import json
    from . import materials
    ap = argparse.ArgumentParser(prog="python3 -m hepsimkernels.eslab_jax", description="device vs NumPy slab parity")
    ap.add_argument("material")
    ap.add_argument("T", type=float)
    ap.add_argument("length", type=float)
    ap.add_argument("tcut", type=float)
    ap.add_argument("kcut", type=float)
    ap.add_argument("--positron", action="store_true")
    ap.add_argument("--no-msc", action="store_true")
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--bench", action="store_true", help="device timing only (no NumPy arm)")
    ap.add_argument("--chunk", type=int, help="lane compaction every CHUNK iterations")
    ap.add_argument("--field", type=float, nargs=3, help="constant field [T]")
    ap.add_argument("--z0", type=float, help="start depth [mm] (parity only)")
    ap.add_argument("--isotropic", action="store_true", help="isotropic start directions (parity only)")
    a = ap.parse_args()
    if a.bench:
        print(json.dumps(bench(materials.BY_NAME[a.material], a.T, a.length, a.tcut, a.kcut, a.n, a.positron,
                               not a.no_msc, chunk=a.chunk, field=a.field), indent=1))
        raise SystemExit
    print(json.dumps(compare_numpy(materials.BY_NAME[a.material], a.T, a.length, a.tcut, a.kcut, a.positron,
                                   not a.no_msc, a.n, z0=a.z0, field=a.field, chunk=a.chunk,
                                   isotropic=a.isotropic), indent=1))


# --- e+- loss over a length (device twin of eslab.electron_length_loss) ----------------------------------------------

LENGTH_TABLES = ("dedx", "sig_d", "sig_b", "brem_x")   # per-material tables of length_tables


def length_tables(mats, dt, cut=eslab.LENGTH_CUT_MEV, positron=False):
    """Per material on the ln T grid of this module: continuous restricted loss below cut (Moller, or Bhabha for
    positrons, + Seltzer-Berger), delta and brem cross sections above cut, brem photon inverse CDF, 1/X0; and the
    materials' eloss_jax.MatConsts in dt. Returns (tables dict with lnt0, dlnt, the LENGTH_TABLES arrays and invx0,
    MatConsts). The tables stay NumPy float64 (the caller moves them to the device)."""
    from . import eloss
    lnt, T = _grid()
    pos = bool(positron)
    dedx = np.stack([eioni.dedx_restricted(m, T, cut, pos) + ebrem.dedx_restricted(m, T, cut, pos) for m in mats])
    sig_d = np.stack([eioni.xsec_per_mm(m, T, cut, pos) for m in mats])
    sig_b = np.stack([ebrem.xsec_per_mm(m, T, cut, pos) for m in mats])
    brem_x = np.stack([_brem_inverse_cdf(m, T, cut, pos) for m in mats])
    cs = [eloss_jax.consts(m) for m in mats]
    mc = eloss_jax.MatConsts(*(jnp.asarray(np.array([getattr(c, f) for c in cs]), dt)
                               for f in eloss_jax.MatConsts._fields))
    invx0 = np.array([1.0 / eloss.radiation_length_mm(m) for m in mats])
    return dict(lnt0=float(lnt[0]), dlnt=float(lnt[1] - lnt[0]), dedx=dedx, sig_d=sig_d, sig_b=sig_b,
                brem_x=brem_x, invx0=invx0), mc


def interp_lnt(tab, lnt0, dlnt, T, col):
    """Linear interpolation in ln T of per-material tables tab [M, NT] at T [m] for materials col [m]."""
    f = jnp.clip((jnp.log(jnp.maximum(T, 1e-30)) - lnt0) / dlnt, 0.0, NT - 1.000001)
    i = f.astype(jnp.int32)
    w = f - i
    return tab[col, i] * (1 - w) + tab[col, i + 1] * w


def electron_length_loss(key, tables, mc, lnt0, dlnt, p, ln, col, cut=eslab.LENGTH_CUT_MEV, nd=4, nb=4,
                         positron=False, unroll=False):
    """eslab.electron_length_loss for (track, material) pairs on the device: p, ln [m] (ln 0: no loss), col [m]
    material index into tables (length_tables, built for the same cut and positron flag) and mc. Continuous (Urban
    with the e+- largest transfer: T/2, or T for positrons), up to nd deltas (Poisson count at the start energy) and
    nb brem photons (free paths at the running energy, inverse-CDF photon energy) above cut. positron: Bhabha deltas
    and the positron tables (annihilation in flight is not sampled). unroll: the samplers' fixed-trip loops unrolled
    (same draws). Returns (loss [m] capped at T, number of pairs whose delta count passed nd, number still emitting
    after nb photons). Computes in p's dtype (dprec.float_of); the tables are cast to it."""
    dt = dprec.float_of(p)
    Tb = {k: jnp.asarray(v, dt) for k, v in tables.items() if k in LENGTH_TABLES}
    p = jnp.asarray(p, dt)
    pos = bool(positron)
    T = jnp.sqrt(p * p + ME * ME) - ME
    on = ln > 0
    lnz = jnp.where(on, jnp.asarray(ln, dt), 0.0)
    k = jax.random.split(key, 6)                    # 6 keys, 4 used: the key layout of the tracker stepper it replaces
    mean = interp_lnt(Tb["dedx"], lnt0, dlnt, T, col) * lnz
    mcp = eloss_jax.MatConsts(*(f[col] for f in mc))
    lost = eloss_jax.sample_loss_electron(k[0], mcp, T, lnz, cut, mean, pos, unroll=unroll)
    lost = jnp.where(on, lost, 0.0)
    # deltas: Poisson count of transfers above cut at the start energy
    dok = on & (T > (1 if pos else 2) * cut)
    lam = jnp.where(dok, interp_lnt(Tb["sig_d"], lnt0, dlnt, T, col) * lnz, 0.0)
    u = jax.random.uniform(k[1], ln.shape, dt)
    pmf = jnp.exp(-lam)
    cdf = pmf
    cnt = jnp.zeros(ln.shape, jnp.int32)
    for j in range(nd):
        above = u > cdf
        cnt = cnt + above
        pmf = pmf * lam / (j + 1)
        cdf = cdf + pmf
    dcap = jnp.sum(dok & (u > cdf))
    Td = jnp.where(dok, T, 4 * cut + 1.0)
    de = _sample_delta(k[2], jnp.broadcast_to(Td, (nd,) + Td.shape), cut, pos, dt,
                       REJECT_ROUNDS if unroll else False)                        # all nd at once
    lost = lost + jnp.sum(jnp.where(cnt[None] > jnp.arange(nd)[:, None], de, 0.0), 0)
    # brem photons along the length, the energy reduced after each one (ebrem.sample_along)
    bx = Tb["brem_x"]

    def brem(j, c):
        Tc, s, live, lost = c
        kj = jax.random.split(jax.random.fold_in(k[3], j), 4)
        sig = interp_lnt(Tb["sig_b"], lnt0, dlnt, Tc, col)
        e = jax.random.exponential(kj[0], ln.shape, dt)
        s = s + jnp.where(sig > 0, e / jnp.where(sig > 0, sig, 1.0), jnp.inf)
        hit = live & (s < lnz)
        Tp = jnp.where(hit, Tc, 1.0)
        f = jnp.clip((jnp.log(Tp) - lnt0) / dlnt, 0.0, NT - 1.000001)
        j0 = f.astype(jnp.int32)
        jj = j0 + (jax.random.uniform(kj[1], ln.shape, dt) < f - j0)
        uc = jax.random.uniform(kj[2], ln.shape, dt)
        cc = (1.0 - (1.0 - uc) ** (1.0 / C_POWER)) * (NX - 1)
        ci = jnp.minimum(cc.astype(jnp.int32), NX - 2)
        xb = bx[col, jj, ci] * (1 - (cc - ci)) + bx[col, jj, ci + 1] * (cc - ci)
        kph = jnp.where(hit, cut * jnp.exp(xb * jnp.log(jnp.maximum(Tp, cut) / cut)), 0.0)
        kph = jnp.minimum(kph, Tp)
        return Tc - kph, s, hit & (Tc - kph > cut), lost + kph

    c0 = (T, jnp.zeros_like(T), on & (T > cut), lost)
    if nb <= 4:
        c = c0
        for j in range(nb):
            c = brem(j, c)
    else:
        c = lax.fori_loop(0, nb, brem, c0, unroll=8 if unroll else 1)
    Tc, s, live, lost = c
    return jnp.minimum(lost, T), dcap, jnp.sum(live)
