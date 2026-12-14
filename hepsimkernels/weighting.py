"""Weighted Monte Carlo pieces for fixed-shape, differentiable transport: forced interactions along a piecewise-constant
hazard, a process choice with a stop-gradient proposal, and systematic resampling of weighted slots.

One implementation for NumPy and JAX: every function takes `xp` (numpy, the default, or jax.numpy) and its uniforms
as arguments, so the same code is the host reference and the device twin, and a test can feed both the same draws.
It computes in the dtype of its inputs. With xp = jax.numpy the discrete choices (segment, process, resampled index)
are made on stop-gradient values and the weights carry the gradient, so derivatives of weighted sums are unbiased
pathwise or likelihood-ratio estimates:

* forced_point: the interaction point is forced into the ray, t* from the truncated exponential of the optical depth
  tau(t), and the slot's weight is multiplied by p_force = 1 - exp(-tau_total). t* is a continuous function of the
  rates for a fixed uniform (the inverse of tau(t)), so its gradient is the pathwise one; p_force is exact.
* choose: process i with probability r_i = rate_i / sum(rate); the factor r_i / stop_gradient(r_i) is 1 in value and
  carries d log r_i, so E[factor g(i)] has the gradient of sum_i r_i g_i.
* systematic_resample: n slots drawn from M weighted ones with one uniform (copies of slot i: floor or ceil of
  n w_i / W); the new weight W / n * w_i / stop_gradient(w_i) is W / n in value and carries the gradient of w_i.

Units: whatever the caller uses (lengths and 1/length rates).
"""
import numpy as np

__all__ = ["forced_point", "choose", "systematic_resample"]


def _sg(xp, x):
    if xp is np:
        return x
    import jax
    return jax.lax.stop_gradient(x)


def forced_point(u, start, length, rate, xp=np):
    """Interaction point forced into a ray of S segments [..., S] (start, length, rate; a gap has rate 0), for
    uniforms u [...] in [0, 1). Returns (t_star [...], segment k [...] (int), p_force [...] = 1 - exp(-tau_total)).

    tau_s = rate_s length_s; tau* = -log(1 - u p_force) is the optical depth of the point; k is the first segment
    whose cumulative optical depth reaches tau*; t* = start_k + (tau* - tau before k) / rate_k. A ray with no
    material (tau_total = 0) gets p_force 0, k 0 and t* = start_0: its weight vanishes."""
    tau_s = rate * length
    cum = xp.cumsum(tau_s, axis=-1)
    tau = cum[..., -1]
    p = -xp.expm1(-tau)
    tau_star = -xp.log1p(-u * p)
    k = xp.sum(_sg(xp, cum) < _sg(xp, tau_star)[..., None], axis=-1)
    # tau* can exceed the last cumulative depth by rounding: keep k on the last segment with material
    seg = xp.arange(cum.shape[-1])
    k = xp.minimum(k, xp.max(xp.where(_sg(xp, tau_s) > 0, seg, 0), axis=-1))
    take = lambda a: xp.take_along_axis(a, k[..., None], axis=-1)[..., 0]          # noqa: E731
    r_k = take(rate)
    r_safe = xp.where(r_k > 0, r_k, 1.0)
    t_star = take(start) + xp.where(r_k > 0, (tau_star - (take(cum) - take(tau_s))) / r_safe, 0.0)
    return t_star, k, p


def choose(u, rates, xp=np):
    """Process index [...] drawn with probability rates / sum(rates) over the last axis [..., P] for uniforms u
    [...], and the factor r_i / stop_gradient(r_i) (1 in value; with JAX it carries the gradient of the choice
    probability). Rows with all rates 0 choose the last process with factor 0."""
    tot = xp.sum(rates, axis=-1, keepdims=True)
    r = rates / xp.where(tot > 0, tot, 1.0)
    q = _sg(xp, r)
    cq = xp.cumsum(q, axis=-1)
    i = xp.minimum(xp.sum(cq <= u[..., None], axis=-1), rates.shape[-1] - 1)
    r_i = xp.take_along_axis(r, i[..., None], axis=-1)[..., 0]
    q_i = xp.take_along_axis(q, i[..., None], axis=-1)[..., 0]
    return i, xp.where(q_i > 0, r_i / xp.where(q_i > 0, q_i, 1.0), 0.0)


def systematic_resample(u, w, n, xp=np):
    """(indices [n], weights [n]) of n slots resampled systematically from weights w [M] (nonnegative) with one
    uniform u in [0, 1): slot i takes the points (u + j) / n in [c_{i-1}, c_i) of the normalised cumulative weight c.
    The new weight is W / n times w_i / stop_gradient(w_i) (W = sum w). The cumulative weight is divided by its own
    last element, so no point lands past the last positive weight, and a zero weight owns an empty interval: zero
    weights are never picked. W = 0 gives index 0, weight 0."""
    ws = _sg(xp, w)
    c = xp.cumsum(ws)
    W = xp.sum(w)
    Ws = _sg(xp, W)
    cdf = c / xp.where(c[-1] > 0, c[-1], 1.0)
    pts = (u + xp.arange(n, dtype=cdf.dtype)) / n
    idx = xp.minimum(xp.searchsorted(cdf, pts, side="right"), w.shape[0] - 1)
    wi = w[idx]
    wis = ws[idx]
    ok = (Ws > 0) & (wis > 0)
    return idx, xp.where(ok, Ws / n * wi / xp.where(wis > 0, wis, 1.0), 0.0)
