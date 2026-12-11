"""JAX twin of variance_reduction: the device pieces of the weighting schemes, on lanes (one muon step or interaction
per lane), float32 or float64.

* `draw`: one interaction of a given process per lane (musecondaries_jax samplers; same distributions as
  variance_reduction.draw, other draws);
* `copy_rule`: the process copier of variance_reduction.copies_of on [lanes, samples, particles] (exact);
* `split_samples`: the copier on each lane: up to `nmax` samples (static), the lane's factor of them valid (a factor
  above nmax is clamped to nmax), with the muon's transfer from the last valid sample;
* `Reservoir` / `reservoir` / `reservoir_update` / `reservoir_emit` / `reservoir_flush`: the ``forced`` scheme's
  weighted reservoir over the steps of a region crossing, per process (with the chosen step's material), and the
  forced interactions it emits at the end of the crossing (variance_reduction.run_muon's `flush`);
* `stripped_weights`: 1 - the sum of the family weights per event (segment sums; variance_reduction.families).

As the other shared kernels (hepsimkernels.precision), every function computes in the dtype of its energy argument
(float32 or float64); keys are jax.random keys, one per call (lanes are drawn together).
"""
from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp

from . import musecondaries_jax as SJ

jax.config.update("jax_enable_x64", True)

ME = SJ.ME


def draw(key, tab, proc, tkin, mat, u):
    """One interaction of process `proc` (static: 0 muIoni, 1 muBrems, 2 muPairProd) per lane: (pdg [n, 2],
    ke [n, 2], dir [n, 2, 3], transfer [n]); the second particle has ke 0 except for pairs. tab: musecondaries_jax.table
    of the materials `mat` [n] indexes."""
    dt = tkin.dtype
    n = tkin.shape[0]
    kd, kp = jax.random.split(key)
    zero = jnp.zeros(n, dt)
    if proc == 0:
        t, c = SJ.sample_delta(kd, tkin, tab.cut, tab.mass)
        d = SJ.direction(c, (2.0 * np.pi) * jax.random.uniform(kp, (n,), dtype=dt), u)
        return (jnp.tile(jnp.array([11, 0]), (n, 1)), jnp.stack([t, zero], -1), jnp.stack([d, d], 1), t)
    if proc == 1:
        g, c, _ = SJ.sample_brems(kd, tab, tkin, mat)
        d = SJ.direction(c, (2.0 * np.pi) * jax.random.uniform(kp, (n,), dtype=dt), u)
        return (jnp.tile(jnp.array([22, 0]), (n, 1)), jnp.stack([g, zero], -1), jnp.stack([d, d], 1), g)
    p = SJ.sample_pair(kd, tab, tkin, mat)
    dm = SJ.direction(p["cos_minus"], p["phi"], u)
    dp = SJ.direction(p["cos_plus"], p["phi"] + np.pi, u)
    ke = jnp.stack([p["ke_minus"], p["ke_plus"]], -1)
    # a lane where no pair is allowed (below threshold) has zero energies and transfers nothing; the reference never
    # draws there, so every drawn pair agrees with it (transfer ke- + ke+ + 2 m_e)
    tr = jnp.where(ke.sum(-1) > 0, ke.sum(-1) + 2.0 * ME, 0.0)
    return jnp.tile(jnp.array([11, -11]), (n, 1)), ke, jnp.stack([dm, dp], 1), tr


def copy_rule(ke, factor, max_energy):
    """variance_reduction.copies_of on [n, nmax, k] kinetic energies, factor [n] (samples valid: index < factor) and
    max_energy [n] (0: no limit): (keep, weight, forced), each [n, nmax, k]."""
    nmax = ke.shape[1]
    i = jnp.arange(nmax)[None, :, None]
    f = factor[:, None, None]
    valid = i < f
    last = i == f - 1
    hard = (max_energy[:, None, None] > 0) & (ke > max_energy[:, None, None])
    single = f <= 1
    keep = valid & (ke > 0) & (single | ~hard | last)
    copied = keep & ~single & ~hard
    w = jnp.where(copied, 1.0 / jnp.maximum(f, 1).astype(ke.dtype), 1.0).astype(ke.dtype)
    return keep, jnp.where(keep, w, 0.0), copied


def split_samples(key, tab, proc, tkin, mat, u, factor, max_energy, nmax):
    """`nmax` (static) samples per lane of one interaction of `proc`; dict of pdg, ke, dir [n, nmax, 2(, 3)], keep,
    weight, forced [n, nmax, 2] and transfer [n] (the last valid sample's). A lane whose factor exceeds nmax is
    clamped to nmax samples at 1/nmax each (the same expectation, less splitting): size nmax to the largest factor
    to keep the copier's rule exactly."""
    n = tkin.shape[0]
    factor = jnp.minimum(factor, nmax)
    rep = lambda a: jnp.repeat(a, nmax, axis=0)
    pdg, ke, d, tr = draw(key, tab, proc, rep(tkin), rep(mat), rep(u))
    pdg, ke, d, tr = pdg.reshape(n, nmax, 2), ke.reshape(n, nmax, 2), d.reshape(n, nmax, 2, 3), tr.reshape(n, nmax)
    keep, w, forced = copy_rule(ke, factor, max_energy.astype(ke.dtype))
    last = jnp.clip(factor - 1, 0, nmax - 1)
    return dict(pdg=pdg, ke=ke, dir=d, keep=keep, weight=w, forced=forced,
                transfer=jnp.take_along_axis(tr, last[:, None], 1)[:, 0])


class Reservoir(NamedTuple):
    """Per lane and process: lam [n, 3] (the crossing's integral of the rate), and the chosen step's tkin [n, 3],
    u [n, 3, 3], x [n, 3, 3] (step start), h [n, 3] (step length), tau [n, 3], mat [n, 3] (material index)."""
    lam: object
    tkin: object
    u: object
    x: object
    h: object
    tau: object
    mat: object


def reservoir(n, dtype):
    """An empty reservoir of n lanes."""
    z = jnp.zeros((n, 3), dtype)
    return Reservoir(z, z, jnp.zeros((n, 3, 3), dtype), jnp.zeros((n, 3, 3), dtype), z, z, jnp.zeros((n, 3), jnp.int32))


def reservoir_update(res, key, lam_step, tkin, u, x, h, tau, active, mat):
    """Add one step (lam_step [n, 3] = rate * h; tkin, h, tau [n]; u, x [n, 3]; mat [n], the step's material index)
    on the lanes `active` [n]; the step becomes the chosen one with probability lam_step / lam."""
    lam_step = jnp.where(active[:, None], lam_step, 0.0)
    lam = res.lam + lam_step
    r = jax.random.uniform(key, lam.shape, dtype=lam.dtype)
    take = (lam_step > 0) & (r * lam < lam_step)
    sel = lambda old, new: jnp.where(take, new[:, None], old)
    sel3 = lambda old, new: jnp.where(take[..., None], new[:, None, :], old)
    return Reservoir(lam, sel(res.tkin, tkin), sel3(res.u, u), sel3(res.x, x), sel(res.h, h), sel(res.tau, tau),
                     sel(res.mat, mat.astype(res.mat.dtype)))


def reservoir_emit(key, tab, res, proc):
    """The forced interaction of process `proc` (static) per lane from the reservoir, in the material of its chosen
    step: dict of pdg, ke, dir [n, 2(, 3)], pos [n, 3] (uniform in the chosen step), tau [n], weight [n] (lam; 0 where
    nothing was accumulated)."""
    k1, k2 = jax.random.split(key)
    tk = res.tkin[:, proc]
    on = res.lam[:, proc] > 0
    pdg, ke, d, _ = draw(k1, tab, proc, jnp.where(on, tk, 1e4), res.mat[:, proc], res.u[:, proc])
    s = jax.random.uniform(k2, tk.shape, dtype=tk.dtype) * res.h[:, proc]
    return dict(pdg=pdg, ke=jnp.where(on[:, None], ke, 0.0), dir=d, pos=res.x[:, proc] + s[:, None] * res.u[:, proc],
                tau=res.tau[:, proc], weight=jnp.where(on, res.lam[:, proc], 0.0))


def reservoir_flush(key, tab, res):
    """End of a forced crossing: the forced interaction of every process (reservoir_emit for 0, 1, 2 with keys split
    from `key`), stacked on a process axis: dict of pdg, ke, dir [n, 3, 2(, 3)], pos [n, 3, 3], tau, weight [n, 3];
    forced [n, 3, 2] marks the secondaries written as families (ke > 0, weight > 0)."""
    ks = jax.random.split(key, 3)
    e = [reservoir_emit(ks[p], tab, res, p) for p in range(3)]
    out = {k: jnp.stack([x[k] for x in e], 1) for k in e[0]}
    out["forced"] = (out["ke"] > 0) & (out["weight"][..., None] > 0)
    return out


def stripped_weights(event, weight, forced, n_events):
    """1 - sum of the family weights per event: event [k] (0..n_events-1), weight [k], forced [k]. The stream weight
    is left out: variance_reduction.families multiplies it in (stream_weight * (1 - sum))."""
    return 1.0 - jax.ops.segment_sum(jnp.where(forced, weight, 0.0), event, num_segments=n_events)
