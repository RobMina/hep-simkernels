"""JAX twin of emsc_vi: Geant4 11.3.2's WentzelVI msc step and single Coulomb scattering (EM option 4 above 100 MeV)
for the device slab stepper (eslab_jax), lane by lane.

The material comes as a table object `tab` whose per-element fields (z, el_n, ffa, el_mass, mott) are indexed by an
element number (a Python int, giving a scalar or a per-lane array) or by a per-lane element array, and whose scalars
inva23 and radlen are read with [()] (eslab_jax.Tables, or its per-lane view). Everything is computed in u = 1 - cos
theta, so small angles keep their precision in float32. The functions mirror emsc_vi one to one; the loop of
SampleScattering is a lax.while_loop over the lanes (single scatterings at their free paths, one or two soft
deflections). Computes in the dtype of T.
"""
import jax
import jax.numpy as jnp
from jax import lax

from . import emsc as E
from . import emsc_vi as V
from . import precision as dprec
from .eloss import ME
from .musecondaries_jax import direction, rotate_uz

MAX_LOOP = 512        # bound of the SampleScattering loop (single-scattering mode has fewer than ~40 collisions)


def u_electron(T, tcut, positron):
    """Largest u of scattering on atomic electrons (ComputeMaxElectronScattering, light particles). Float64 keeps
    emsc.u_electron's form; in float32 the cosine from the law of cosines is within ~1e-6 of 1 above ~100 MeV, so u
    is computed directly: u = t (2m - t (r^2 - 1)) / (2 p p1), r = (E + E1) / (p + p1), with
    r^2 - 1 = 2 m^2 (1 + (E^2 + E1^2 - m^2) / (E E1 + p p1)) / (p + p1)^2 (all terms positive)."""
    mom2 = T * (T + 2 * ME)
    t = jnp.minimum(tcut, T if positron else 0.5 * T)
    mom21 = t * (t + 2 * ME)
    t1 = T - t
    mom22 = t1 * (t1 + 2 * ME)
    tiny = dprec.tiny_of(T.dtype)
    if T.dtype == jnp.float64:
        ctm = (mom2 + mom22 - mom21) * 0.5 / jnp.sqrt(jnp.maximum(mom2 * mom22, tiny))
        ctm = jnp.where(ctm < 1.0, ctm, 1.0)
        if not positron:
            ctm = jnp.maximum(ctm, 0.0)
        return jnp.clip(1.0 - ctm, 0.0, E.U_MAX)
    p, p1 = jnp.sqrt(mom2), jnp.sqrt(mom22)
    e, e1 = T + ME, t1 + ME
    pp = jnp.maximum(p + p1, tiny)
    r2m1 = 2 * ME * ME * (1 + (e * e + e1 * e1 - ME * ME) / (e * e1 + p * p1)) / (pp * pp)
    u = t * (2 * ME - t * r2m1) * 0.5 / jnp.maximum(p * p1, tiny)
    u = jnp.where(p1 > 0, u, 1.0)
    u = jnp.maximum(u, 0.0)
    if not positron:
        u = jnp.minimum(u, 1.0)
    return jnp.clip(u, 0.0, E.U_MAX)


def _screen(z, T, mom2, invb2):
    tau = T / ME
    z23 = z ** (2.0 / 3.0)
    f = jnp.minimum(1.13 * z, 1.13 + 3.76 * z * z * invb2 * E.ALPHA ** 2 * jnp.sqrt(tau / (tau + z23)))
    f = jnp.where(z == 1, 1.0, f)
    return f * E.SCREEN_A0 * z23 / mom2


def kin(tab, T, tcut, positron):
    """emsc_vi.Kin on the device: dict of per-lane kinematics and per-element lists (s, kin, fb, n, z, mott)."""
    mom2 = T * (T + 2 * ME)
    invb2 = (T + ME) ** 2 / mom2
    nel = tab.z.shape[0]
    k = dict(T=T, mom2=mom2, invb2=invb2, beta=jnp.sqrt(1.0 / invb2),
             u_nuc=jnp.minimum(V.FACTOR_A2 * tab.inva23[()] / mom2, 2.0), u_el=u_electron(T, tcut, positron),
             s=[], kin=[], fb=[], n=[], z=[], mott=[], positron=positron)
    for e in range(nel):
        z = tab.z[e]
        s = _screen(z, T, mom2, invb2)
        k["z"].append(z)
        k["n"].append(tab.el_n[e])
        k["s"].append(s)
        k["kin"].append(E.COEFF * z * invb2 / mom2)
        k["fb"].append(s * 0.5 / invb2)
        k["mott"].append(1.0 + 2e-4 * z * z if not positron else jnp.ones_like(z))
    return k


def _f_tr(x, fb):
    small = x < V.NUMLIMIT
    xs = jnp.where(small, x, 0.0)
    x2 = 0.5 * xs * xs
    ser = x2 * ((1.0 - 1.3333333 * xs + 3 * x2) - fb * xs * (0.6666667 - xs))
    xl = jnp.where(small, 1.0, x)
    x1 = xl / (1 + xl)
    lg = jnp.log1p(xl)
    return jnp.maximum(jnp.where(small, ser, lg - x1 - fb * (xl + x1 - 2 * lg)), 0.0)


def transport_xsec(k, u_max, electrons=True):
    """emsc_vi.transport_xsec."""
    ue = jnp.minimum(u_max, k["u_el"])
    tot = 0.0
    for s, kk, fb, n, z in zip(k["s"], k["kin"], k["fb"], k["n"], k["z"]):
        xs = z * _f_tr(u_max / s, fb)
        if electrons:
            xs = xs + _f_tr(ue / s, fb)
        tot = tot + n * kk * xs
    return jnp.where(u_max > 0, tot, 0.0)


def _rates(k, u1, u2):
    cum, prob, acc = [], [], 0.0
    e1, e2 = jnp.minimum(u1, k["u_el"]), jnp.minimum(u2, k["u_el"])
    on = u1 < u2
    for s, kk, n, z, mf in zip(k["s"], k["kin"], k["n"], k["z"], k["mott"]):
        nuc = z * kk * (u2 - u1) / ((u1 + s) * (u2 + s))
        el = jnp.where(e2 > e1, kk * (e2 - e1) / ((e1 + s) * (e2 + s)), 0.0)
        tot = (nuc + el) * mf
        prob.append(jnp.where(on & (tot > 0), el * mf / jnp.where(tot > 0, tot, 1.0), 0.0))
        acc = acc + jnp.where(on, n * tot, 0.0)
        cum.append(acc)
    return cum, prob


def single_rates(k, u1):
    """emsc_vi.single_rates: (cumulative rate list, electron fraction list)."""
    return _rates(k, u1, k["u_nuc"])


def coulomb_xsec(k):
    """emsc_vi.coulomb_xsec."""
    return _rates(k, k["u_nuc"], jnp.full_like(k["u_nuc"], 2.0))


def _pick(cum, u):
    q = u * cum[-1]
    el = 0
    for c in cum[:-1]:
        el = el + (c < q)
    return jnp.asarray(el, jnp.int32)


def _sel(lst, el):
    out = lst[-1]
    for e in range(len(lst) - 2, -1, -1):
        out = jnp.where(el == e, lst[e], out)
    return out


def sample_single(key, tab, k, el, u1, u2, prob):
    """emsc_vi.sample_single: u of one single scattering on element el (0 where rejected)."""
    T, mom2, invb2 = k["T"], k["mom2"], k["invb2"]
    dt = T.dtype
    k1, k2, k3 = jax.random.split(key, 3)
    z = jnp.broadcast_to(tab.z[el], T.shape).astype(dt)
    s = _screen(z, T, mom2, invb2)
    elec = jax.random.uniform(k1, T.shape, dt) <= prob
    formf = jnp.where(elec, 0.0, tab.ffa[el] * mom2)
    a1 = jnp.where(elec, jnp.minimum(u1, k["u_el"]), u1)
    a2 = jnp.where(elec, jnp.minimum(u2, k["u_el"]), u2)
    w3 = jax.random.uniform(k2, T.shape, dt) * (a2 - a1)
    z1 = ((a2 - w3) * s + a1 * a2) / (s + a1 + w3)
    fm = 1.0 / (1.0 + formf * z1) ** 2
    coef = tab.mott[el]
    if coef.ndim == 2:
        coef = jnp.broadcast_to(coef, T.shape + coef.shape)
    b0 = k["beta"] - E.MOTT_BETA_SHIFT
    bk = jnp.stack([b0 ** j for j in range(6)], axis=-1)
    aj = (coef * bk[:, None, :]).sum(axis=-1)
    su = jnp.sqrt(jnp.maximum(z1, 0.0))
    grej = sum(aj[:, j] * su ** j for j in range(5)) * fm
    mf = 1.0 + 2e-4 * z * z if not k["positron"] else jnp.ones_like(z)
    acc = (a1 < a2) & (mf * jax.random.uniform(k3, T.shape, dt) <= grej)
    return jnp.where(acc, jnp.clip(z1, 0.0, 2.0), 0.0)


def _turn(key, d, u):
    phi = 2 * jnp.pi * jax.random.uniform(key, u.shape, u.dtype)
    out = direction(1.0 - u, phi, d, omc=u)
    return out / jnp.linalg.norm(out, axis=1, keepdims=True)


def inverse_range(tab, R):
    """Kinetic energy whose range in tab.rng (ln T grid lnt0, dlnt) is R: the node below R by counting (one compare
    per node), then linear in ln T. tab.rng is a (NT,) table or a per-lane view with `a` (M, NT) and `mi`."""
    rows = tab.rng.a[tab.rng.mi] if hasattr(tab.rng, "mi") else tab.rng[None, :]
    nt = rows.shape[-1]
    lo = jnp.clip(jnp.sum(rows <= R[:, None], axis=-1) - 1, 0, nt - 2).astype(jnp.int32)
    r0 = jnp.take_along_axis(jnp.broadcast_to(rows, (R.shape[0], nt)), lo[:, None], 1)[:, 0]
    r1 = jnp.take_along_axis(jnp.broadcast_to(rows, (R.shape[0], nt)), lo[:, None] + 1, 1)[:, 0]
    f = jnp.clip((R - r0) / jnp.where(r1 > r0, r1 - r0, 1.0), 0.0, 1.0)
    return jnp.exp(tab.lnt0 + (lo + f) * tab.dlnt)


def step_limit(tab, T, tcut, positron, phys, rng_mm, presafety):
    """emsc_vi.step_limit (ComputeTruePathLengthLimit + ComputeGeomPathLength): a dict with t, z and the step state."""
    k = kin(tab, T, tcut, positron)
    tl = jnp.minimum(phys, rng_mm)
    lam0 = 1.0 / transport_xsec(k, k["u_nuc"], electrons=False)          # emsc_vi.lambda_eff
    rlimit = jnp.maximum(V.RANGE_FACTOR * rng_mm, k["u_nuc"] * lam0 * V.INV_SS_FACTOR)
    lim = jnp.minimum(jnp.maximum(jnp.minimum(tl, rlimit), V.TLIMIT_MIN), 50 * tab.radlen[()] / V.GEOM_FACTOR)
    free = (tl < V.TLIMIT_MIN) | (rng_mm < presafety)
    t = jnp.where(free, tl, lim)
    cum0, _ = single_rates(k, jnp.zeros_like(t))
    xt0 = cum0[-1]
    single = ~(lam0 > 0) | (t * xt0 < V.MIN_N_COLLISIONS)
    tau = t / lam0
    zs = t * (1.0 - 0.5 * tau + tau * tau / 6.0)
    big = ~single & (t >= V.NUMLIMIT * lam0)
    e1 = jnp.where(rng_mm > t, inverse_range(tab, jnp.maximum(rng_mm - t, 0.0)), 0.0)
    teff = jnp.where(big, 0.5 * (e1 + T), T)
    k2 = kin(tab, teff, tcut, positron)
    lam2 = jnp.where(big, 1.0 / transport_xsec(k2, k2["u_nuc"], electrons=False), lam0)
    zb = jnp.where(t * V.NUMLIMIT < lam2, lam2 * -jnp.expm1(-t / lam2), lam2)
    z = jnp.where(single, t, jnp.where(big, zb, zs))
    lam = jnp.where(single, jnp.inf, lam2)
    return dict(t=t, z=z, lam=lam, single=single, xtsec=xt0, teff=teff, T0=T, range=rng_mm)


def true_length(tab, st, g, phys, tcut, positron):
    """emsc_vi.true_length: the step state after the geometric step g, with t capped at the range and at phys."""
    single0, t, z, lam = st["single"], st["t"], st["z"], st["lam"]
    fin = jnp.isfinite(lam)
    lamf = jnp.where(fin, lam, 1.0)
    short = ~single0 & (g < z)
    to_single = short & (g * st["xtsec"] < V.MIN_N_COLLISIONS)
    single = single0 | to_single
    lam = jnp.where(to_single, jnp.inf, lam)
    ms = short & ~to_single
    small = ms & (g < V.NUMLIMIT * lam)
    tau = g / lamf
    t = jnp.where(small, g * (1.0 + 0.5 * tau + tau * tau / 3.0), t)
    medium = ms & ~small
    tm = t * g / jnp.where(z > 0, z, 1.0)
    e1 = jnp.where(st["range"] > tm, inverse_range(tab, jnp.maximum(st["range"] - tm, 0.0)), 0.0)
    teff = jnp.where(medium, 0.5 * (e1 + st["T0"]), st["teff"])
    k = kin(tab, teff, tcut, positron)
    lam = jnp.where(medium, 1.0 / transport_xsec(k, k["u_nuc"], electrons=False), lam)
    taum = g / jnp.where(medium, lam, 1.0)
    t = jnp.where(medium, jnp.where(taum < 0.999999, -lam * jnp.log1p(-jnp.minimum(taum, 0.999999)), st["range"]), t)
    t = jnp.where(single, g, t)
    z = jnp.where(single | short, g, z)
    msm = ~single
    u_min = jnp.where(single, 0.0, V.SS_FACTOR * t / jnp.where(jnp.isfinite(lam), lam, 1.0))
    upd = msm & (u_min < k["u_nuc"])
    cross = transport_xsec(k, u_min)
    cum2, prob2 = single_rates(k, u_min)
    cum0, prob0 = single_rates(k, jnp.zeros_like(t))
    xts = cum2[-1]
    xtsec = jnp.where(msm, jnp.where(upd, xts, 0.0), st["xtsec"])
    to_ss = upd & (cross <= 0)
    single = single | to_ss
    lam = jnp.where(to_ss, jnp.inf, lam)
    t = jnp.where(to_ss, z, t)
    u_min = jnp.where(to_ss, 0.0, u_min)
    soft = upd & ~to_ss & (xts > 0)
    lam = jnp.where(soft, 1.0 / jnp.where(cross > 0, cross, 1.0), lam)
    taus = z * jnp.where(soft, cross, 0.0)
    lams = jnp.where(soft, lam, 1.0)
    tsoft = jnp.where(taus < V.NUMLIMIT, z * (1.0 + 0.5 * taus + taus * taus / 3.0),
                      jnp.where(taus < 0.999999, -lams * jnp.log1p(-jnp.minimum(taus, 0.999999)), st["range"]))
    t = jnp.where(soft, tsoft, t)
    t = jnp.minimum(jnp.minimum(t, st["range"]), phys)
    xsecn = [jnp.where(msm, a, b) for a, b in zip(cum2, cum0)]
    prob = [jnp.where(msm, a, b) for a, b in zip(prob2, prob0)]
    return dict(st, t=t, z=z, lam=lam, single=single, u_min=u_min, xtsec=xtsec, xsecn=xsecn, prob=prob, teff=teff)


def sample_scattering(key, tab, st, d_post, tcut, positron, on):
    """emsc_vi.sample_scattering for the lanes `on`: (new directions, displacement in the global frame)."""
    k = kin(tab, st["teff"], tcut, positron)
    t, z = st["t"], st["z"]
    dt = t.dtype
    n = t.shape[0]
    single = st["single"]
    lam = st["lam"]
    invl = jnp.where(jnp.isfinite(lam) & (lam > 0), 0.5 / jnp.where(jnp.isfinite(lam), lam, 1.0), 0.0)
    x0 = t
    z0 = x0 * invl
    two = ~single & (z0 > 0.05) & (z0 < 30.0)
    x0 = jnp.where(two, 0.5 * x0, x0)
    z0 = jnp.where(two, 0.5 * z0, z0)
    z0 = jnp.where(two, z0 + jnp.exp(-1.0 / jnp.where(two, z0, 1.0)), z0)
    nmsc = jnp.where(single, 0, jnp.where(two, 2, 1)).astype(jnp.int32)
    xt = st["xtsec"]
    kx, kl = jax.random.split(key)
    e0 = jax.random.exponential(kx, (n,), dt)
    x1 = jnp.where(xt > 0, e0 / jnp.where(xt > 0, xt, 1.0), 2 * t)
    active = on & (t > V.GEOM_MIN) & (t < st["range"]) & ~(single & (x1 > t))
    mscfac = jnp.where(t > 0, z / jnp.where(t > 0, t, 1.0), 1.0)
    dirl = jnp.zeros((n, 3), dt).at[:, 2].set(1.0)
    disp = jnp.zeros((n, 3), dt).at[:, 2].set(-z)
    ones = jnp.ones(n, dt)

    def cond(c):
        return jnp.any(c["run"]) & (c["it"] < MAX_LOOP)

    def body(c):
        ks = jax.random.split(jax.random.fold_in(kl, c["it"]), 8)
        run, x1, x2, dirl, disp, nmsc = c["run"], c["x1"], c["x2"], c["dirl"], c["disp"], c["nmsc"]
        endss = run & single & (x1 > x2)
        disp = disp + jnp.where(endss[:, None], (x2 * mscfac)[:, None] * dirl, 0.0)
        run = run & ~endss
        ss = run & (x1 <= x2)
        ms = run & ~ss
        step = jnp.where(ss, x1, x2)
        disp = disp + jnp.where(run[:, None], (step * mscfac)[:, None] * dirl, 0.0)
        # single scattering
        el = _pick(st["xsecn"], jax.random.uniform(ks[0], (n,), dt))
        us = sample_single(ks[1], tab, k, el, st["u_min"], k["u_nuc"], _sel(st["prob"], el))
        ds = _turn(ks[2], dirl, jnp.where(ss, us, 0.0))
        x2s = x2 - step
        x1s = jax.random.exponential(ks[3], (n,), dt) / jnp.where(xt > 0, xt, 1.0)
        # soft deflection with lateral displacement
        zz = -z0 * jnp.log1p(-jax.random.uniform(ks[4], (n,), dt) * -jnp.expm1(-1.0 / jnp.where(z0 > 0, z0, 1.0)))
        uu = jnp.clip(2.0 * zz, 0.0, 2.0)
        sint = jnp.sqrt(uu * (2.0 - uu))
        phi = 2 * jnp.pi * jax.random.uniform(ks[5], (n,), dt)
        vx, vy = sint * jnp.cos(phi), sint * jnp.sin(phi)
        rms = jnp.where(z0 > 0, V.INV_SQRT12 * jnp.sqrt(2 * jnp.maximum(z0, 0.0)), 0.0)
        r = x0 * mscfac
        g = jax.random.normal(ks[6], (2, n), dt)
        dx = r * (0.5 * vx + rms * g[0])
        dy = r * (0.5 * vy + rms * g[1])
        rho2 = dx * dx + dy * dy
        dd = r * r - rho2
        okd = ms & (dd >= 0.0)
        tmp = jnp.stack([dx, dy, -rho2 / (jnp.sqrt(jnp.maximum(dd, 0.0)) + r + dprec.tiny_of(dt))], axis=1)
        disp = disp + jnp.where(okd[:, None], rotate_uz(dirl, tmp), 0.0)
        dm = rotate_uz(dirl, jnp.stack([vx, vy, 1.0 - uu], axis=1))
        dm = dm / jnp.linalg.norm(dm, axis=1, keepdims=True)
        dirl = jnp.where(ss[:, None], ds, jnp.where(ms[:, None], dm, dirl))
        x2 = jnp.where(ss, x2s, jnp.where(ms, x0, x2))
        x1 = jnp.where(ss, x1s, jnp.where(ms, x1 - step, x1))
        nmsc = jnp.where(ms, nmsc - 1, nmsc)
        run = run & ~(ms & (nmsc <= 0))
        return dict(run=run, x1=x1, x2=x2, dirl=dirl, disp=disp, nmsc=nmsc, it=c["it"] + 1)

    c = lax.while_loop(cond, body, dict(run=active, x1=x1, x2=x0 * ones, dirl=dirl, disp=disp, nmsc=nmsc,
                                        it=jnp.int32(0)))
    dnew = rotate_uz(d_post, c["dirl"])
    dnew = dnew / jnp.linalg.norm(dnew, axis=1, keepdims=True)
    dispg = rotate_uz(d_post, c["disp"])
    return jnp.where(active[:, None], dnew, d_post), jnp.where(active[:, None], dispg, 0.0)


def cap_displacement(disp, safety):
    """emsc_vi.cap_displacement."""
    r = jnp.linalg.norm(disp, axis=1)
    ps = V.SAFETY_FACTOR * safety
    full = (ps > 0) & (r <= ps)
    scale = jnp.where(full, 1.0, jnp.where(ps > V.GEOM_MIN, ps / jnp.where(r > 0, r, 1.0), 0.0))
    return disp * scale[:, None]


def sample_coulomb(key, tab, k, d):
    """emsc_vi.sample_coulomb: (new directions, nuclear recoil energy [MeV])."""
    n = k["T"].shape[0]
    k1, k2, k3 = jax.random.split(key, 3)
    cum, prob = coulomb_xsec(k)
    el = _pick(cum, jax.random.uniform(k1, (n,), k["T"].dtype))
    u = sample_single(k2, tab, k, el, k["u_nuc"], jnp.full_like(k["u_nuc"], 2.0), _sel(prob, el))
    mass = tab.el_mass[el]
    trec = jnp.minimum(k["mom2"] * u / (mass + (ME + k["T"]) * u), k["T"])
    return _turn(k3, d, u), trec
