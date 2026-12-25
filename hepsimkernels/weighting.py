"""Weighted Monte Carlo pieces for fixed-shape, differentiable transport: forced interactions along a piecewise-constant
hazard, a process choice with a stop-gradient proposal, and systematic resampling of weighted slots.

One implementation for NumPy and JAX: every function takes `xp` (numpy, the default, or jax.numpy) and its uniforms
as arguments, so the same code is the host reference and the device twin, and a test can feed both the same draws.
It computes in the dtype of its inputs. With xp = jax.numpy the discrete choices (segment, process, resampled index)
are made on stop-gradient values and the weights carry the gradient, so derivatives of weighted sums are unbiased
pathwise or likelihood-ratio estimates for every positive rate or weight. A zero rate or weight (a gap, a closed
process, an emptied slot) is a structural zero: it is never chosen, so its gradient is not estimated (0); floor the
proposal yourself if such derivatives are needed:

* forced_point: the interaction point is forced into the ray, t* from the truncated exponential of the optical depth
  tau(t), and the slot's weight is multiplied by p_force = 1 - exp(-tau_total). The segment is chosen on stop-gradient
  probabilities (its factor carries their gradient) and the point inside it moves pathwise with its own rate.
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
    uniforms u [...] in [0, 1). Returns (t_star [...], segment k [...] (int), p_force [...]): p_force is
    1 - exp(-tau_total) in value, the factor the slot's weight takes.

    The point has the truncated-exponential distribution of the optical depth tau(t) along the ray. It is drawn in
    two steps from the one uniform: segment k with probability P_k = exp(-tau before k) (1 - exp(-tau_k)) / p_force
    (on stop-gradient values, so gaps, P_k = 0, are never picked, u = 0 included), then the point inside k from the
    uniform rescaled to that segment, t* = start_k - log(1 - u' (1 - exp(-tau_k))) / rate_k, clipped to the segment.
    The values are those of t* = tau^-1(-log(1 - u p_force)); the two steps make the gradient unbiased: t* moves
    with segment k's own rate (pathwise) and p_force carries P_k / stop_gradient(P_k) (the segment choice), so a
    point never jumps across an inner gap as a rate changes. A ray with no material gets p_force 0, k 0 and
    t* = start_0."""
    tau_s = rate * length
    cum = xp.cumsum(tau_s, axis=-1)
    before = cum - tau_s
    tau = cum[..., -1]
    p = -xp.expm1(-tau)
    p_safe = xp.where(p > 0, p, 1.0)
    P = xp.where((p > 0)[..., None], xp.exp(-before) * -xp.expm1(-tau_s) / p_safe[..., None], 0.0)
    q = _sg(xp, P)
    cq = xp.cumsum(q, axis=-1)
    seg = xp.arange(cum.shape[-1])
    k = xp.sum(cq <= _sg(xp, u)[..., None], axis=-1)
    k = xp.minimum(k, xp.max(xp.where(q > 0, seg, 0), axis=-1))      # rounding past the end: the last material
    take = lambda a: xp.take_along_axis(a, k[..., None], axis=-1)[..., 0]          # noqa: E731
    q_k, r_k, tau_k, L_k = take(q), take(rate), take(tau_s), take(length)
    q_safe = xp.where(q_k > 0, q_k, 1.0)
    u1 = xp.clip((_sg(xp, u) - (take(cq) - q_k)) / q_safe, 0.0, 1.0)
    t_star = take(start) + _depth(u1, tau_k, r_k, L_k, xp)
    return t_star, k, xp.where(q_k > 0, p * take(P) / q_safe, 0.0)


def _depth(u1, tau_k, r_k, L_k, xp=np):
    """Depth of the point inside the chosen segment, -log(1 - u1 (1 - exp(-tau_k))) / r_k clipped to [0, L_k]
    (0 for a segment with rate 0). When u1 (1 - exp(-tau_k)) rounds to 1 (u1 clipped to 1 by rounding, in a segment
    thick enough that exp(-tau_k) is below the precision: tau_k above about 17 in float32, 37 in float64) the point is
    the segment's end, the value the clip gave to the infinite log, and the log is not evaluated, so the gradient is
    finite (it was 0 * inf = NaN through the clip)."""
    a = u1 * -xp.expm1(-tau_k)
    ok = (r_k > 0) & ~(a >= 1)                     # a NaN stays NaN through the log, as before
    r_safe = xp.where(r_k > 0, r_k, 1.0)
    depth = xp.where(ok, -xp.log1p(-xp.where(ok, a, 0.0)) / r_safe, xp.where(r_k > 0, L_k, 0.0))
    return xp.clip(depth, 0.0, L_k)


def choose(u, rates, xp=np):
    """Process index [...] drawn with probability rates / sum(rates) over the last axis [..., P] for uniforms u
    [...], and the factor r_i / stop_gradient(r_i) (1 in value; with JAX it carries the gradient of the choice
    probability). Rows with all rates 0 choose process 0 with factor 0."""
    tot = xp.sum(rates, axis=-1, keepdims=True)
    r = rates / xp.where(tot > 0, tot, 1.0)
    q = _sg(xp, r)
    cq = xp.cumsum(q, axis=-1)
    last = xp.max(xp.where(q > 0, xp.arange(rates.shape[-1]), 0), axis=-1)
    i = xp.minimum(xp.sum(cq <= u[..., None], axis=-1), last)            # rounding past the end: last positive rate
    r_i = xp.take_along_axis(r, i[..., None], axis=-1)[..., 0]
    q_i = xp.take_along_axis(q, i[..., None], axis=-1)[..., 0]
    return i, xp.where(q_i > 0, r_i / xp.where(q_i > 0, q_i, 1.0), 0.0)


def systematic_resample(u, w, n, xp=np):
    """(indices [n], weights [n]) of n slots resampled systematically from weights w [M] (nonnegative) with one
    uniform u in [0, 1): slot i takes the points (u + j) / n in [c_{i-1}, c_i) of the normalised cumulative weight c.
    The new weight is W / n times w_i / stop_gradient(w_i) (W = sum w). The cumulative weight is divided by its own
    last element, so no point lands past the last positive weight, and a zero weight owns an empty interval: zero
    weights are never picked. W = 0 gives weights 0."""
    ws = _sg(xp, w)
    c = xp.cumsum(ws)
    W = xp.sum(w)
    Ws = _sg(xp, W)
    cdf = c / xp.where(c[-1] > 0, c[-1], 1.0)
    pts = (u + xp.arange(n, dtype=cdf.dtype)) / n
    last = xp.max(xp.where(ws > 0, xp.arange(w.shape[0]), 0))
    idx = xp.minimum(xp.searchsorted(cdf, pts, side="right"), last)     # a point rounded to 1: last positive weight
    wi = w[idx]
    wis = ws[idx]
    ok = (Ws > 0) & (wis > 0)
    return idx, xp.where(ok, Ws / n * wi / xp.where(wis > 0, wis, 1.0), 0.0)
