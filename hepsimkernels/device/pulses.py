"""Superposed tabulated pulses on lanes: each lane's pulses summed at its query times, as one Pallas (Triton) kernel
per block of lanes or as the XLA form.

A lane holds up to `cap` pulses (slots), in start-time order. Pulse i starts at t_i; its template is interpolated
between rows k_i and k_i + 1 of a float32 table [rows, bins] with weights a_i and b_i, and it carries an echo of the
same template delayed by d_i and scaled by s_i:

    v_i(q) = a_i (T[k_i, x] + s_i T[k_i, y]) + b_i (T[k_i + 1, x] + s_i T[k_i + 1, y])

with x the template bin of q - t_i and y that of q - t_i - d_i (bin width 1 / rate, the template's zero at bins / 2).
Pulse i counts at query q when its slot is valid, q > t_i - lookback and (optionally) i >= first. The lane value is
scale * sum_i v_i(q).

Bins are formed as the drift-chamber electronics this comes from forms them:

  * explicit queries q [lanes, Q]: x = int32(clip(float32((q - t) * rate + bins / 2), 0, bins - 1)), and y the same
    with float32(d * rate) subtracted from that float32 value;
  * lattice queries (lattice=m, an integer bin stride): the query j of a lane sits m * (j + offset) bins after the
    lane's origin, x = int32(clip(floor((origin - t) * rate + bins / 2) + m * (j + offset), 0, bins - 1)) and y with
    floor((origin - t) * rate + bins / 2 - d * rate). The validity cut still uses q.

The products are float32 (table, weights and echo scale are float32); the sum is in `dtype` (the float type of t by
default) and the result in the promoted type of `dtype` and the scale's type, as jnp promotes `sum * scale`; origin
and queries promote with t as written above. The kernel adds the pulses in slot order and XLA in its own reduction order. With a float64
sum of float32 products the two agree bit for bit as long as a lane's partial sums stay exact in float64, which holds
when its products span less than about 2^29 in magnitude; a template whose tail decays further (as the benchmark's
does) makes them agree to float64 rounding instead. That needs both forms to round each float32 product the same
way: where one form contracts a float32 multiply-add into a fused operation and the other does not (XLA against the
Pallas interpreter on some CPUs), the products and so the sums differ by float32 rounding, about 1e-7 of the peak
per pulse. With a float32 sum they agree to float32 rounding.

The kernel loops each block of lanes from its smallest `first` to its last valid pulse with t - lookback before the
lane's largest (non-NaN) query, so it costs the live pulses only, not the padded slots; it needs no ordering of the
slots for correctness. It reads the table rows of every slot in that range, so it maps the row of an invalid slot to
row 0 and clamps every row to [0, rows - 2]: invalid slots may hold any k.

impl: "xla" (the reference, any backend), "pallas" (the Triton kernel, NVIDIA CUDA only) or "interpret" (the kernel
under the Pallas interpreter, for tests on CPU). default_impl() reads <PREFIX>_PULSE_KERNEL: xla (the default),
pallas, or auto (pallas on a CUDA backend where a probe kernel compiles, xla elsewhere); provenance() records it.
"""
import jax
import jax.numpy as jnp
from jax import lax

from .. import settings

IMPLS = ("xla", "pallas", "interpret")
LANE_BUDGET = 4096        # block lanes x padded queries per program (the accumulator size)
LANE_PAD = 128            # lanes are padded to a multiple of the largest block
_PALLAS = {}


def cuda_backend():
    """True when the default JAX device is an NVIDIA GPU under CUDA (the only platform the Triton kernel targets)."""
    try:
        d = jax.devices()[0]
        return d.platform == "gpu" and "cuda" in str(getattr(d.client, "platform_version", "")).lower()
    except Exception:
        return False


def pallas_available():
    """Whether a small pulse sum compiles and runs as a Triton kernel on this device (checked once; the failure is
    kept for provenance)."""
    if "ok" not in _PALLAS:
        try:
            return _probe()
        except jax.errors.ConcretizationTypeError:
            return False        # first reached inside a jit trace: XLA for that trace, not cached; an eager call probes
    return _PALLAS["ok"]


def _probe():
    if "ok" not in _PALLAS:
        try:
            t = jnp.array([[0.0, 5.0]] * 4, jnp.float32)
            one = jnp.ones((4, 2), jnp.float32)
            z = jnp.zeros((4, 2), jnp.int32)
            q = jnp.array([[1.0, 10.0]] * 4, jnp.float32)
            table = jnp.arange(16, dtype=jnp.float32).reshape(2, 8)
            args = (t, one, z, one, one, one, jnp.ones((4, 2), bool), q, jnp.ones(4, jnp.float32), table)
            kw = dict(rate=1.0, bins=8, lookback=1.0)
            a = pulse_sum(*args, impl="pallas", **kw)
            b = pulse_sum(*args, impl="xla", **kw)
            _PALLAS["ok"] = bool(jnp.all(a == b))
            _PALLAS["error"] = None if _PALLAS["ok"] else "probe kernel gave other values than the XLA form"
        except jax.errors.ConcretizationTypeError:
            raise                   # a trace, not the device: never cached as unavailable
        except Exception as e:      # noqa: BLE001 (any lowering or compile failure means: use the XLA path)
            _PALLAS["ok"], _PALLAS["error"] = False, f"{type(e).__name__}: {str(e)[:200]}"
    return _PALLAS["ok"]


def default_impl():
    """Implementation for callers that do not force one: <PREFIX>_PULSE_KERNEL=xla (default), pallas, or auto."""
    v = (settings.get("PULSE_KERNEL", "xla") or "").strip().lower() or "xla"
    if v == "auto":
        return "pallas" if cuda_backend() and pallas_available() else "xla"
    if v not in ("xla", "pallas"):
        raise ValueError(f"{settings.name('PULSE_KERNEL')} must be xla, pallas or auto, not {v!r}")
    return v


def provenance():
    """Pulse-sum implementation record: the setting, the resolved implementation, whether the backend is CUDA and, if
    the kernel was probed, why it is unavailable."""
    return {"setting": settings.get("PULSE_KERNEL", "xla"), "impl": default_impl(), "cuda": cuda_backend(),
            "pallas_error": _PALLAS.get("error")}


def layout(t, d, k, a, b, s, valid, table):
    """The kernel's slot-major layout of a set of lanes (per-slot arrays padded and transposed to [slots, lanes]), for
    many pulse_sum calls on the same pulses: pass it as `laid=` and the calls skip that step. A dict of arrays and the
    lane and slot counts; build it inside the traced program that uses it. pulse_sum checks a layout's lane and slot
    counts, time dtype and table shape against the call; it cannot check the values, so pass only the layout of the
    call's own t, d, k, a, b, s, valid and table."""
    _check_table(table)
    n, cap = t.shape
    cp, npad = _pow2(cap), -(-max(n, 1) // LANE_PAD) * LANE_PAD

    def slots(x):
        return jnp.pad(x, ((0, npad - n), (0, cp - cap))).T

    row = jnp.clip(jnp.where(valid, k, 0), 0, table.shape[0] - 2).astype(jnp.int32)   # in-table reads only
    return {"n": n, "cap": cap, "dtype": jnp.dtype(t.dtype), "table": tuple(table.shape), "t": slots(t), "d": slots(d), "row": slots(row), "a": slots(a), "b": slots(b),
            "s": slots(s), "valid": slots(valid.astype(jnp.int32))}


def pulse_sum(t, d, k, a, b, s, valid, q, scale, table, *, rate, bins, lookback, first=None, lattice=None,
              origin=None, offset=0, dtype=None, impl=None, laid=None):
    """Lane values [lanes, Q] of the superposed pulses (module doc).

    t, d [lanes, cap] (float), k [lanes, cap] (int, template row in valid slots: 0 <= k <= rows - 2, else the two
    forms may differ; any value in invalid slots), a, b, s [lanes, cap]
    (float32), valid [lanes, cap] (bool), q [lanes, Q] (float), scale [lanes], table [rows, bins] (float32); rate,
    bins, lookback: Python numbers. first [lanes] (int) or None; lattice: an integer bin stride or None; origin
    [lanes] (lattice queries; default q[:, 0]); offset: int (may be traced). dtype: the sum's float type (default
    t.dtype). impl: None (default_impl()), "xla", "pallas" or "interpret". laid: layout() of these t, d, k, a, b, s,
    valid and table (unchecked beyond shapes and dtype), reused by the kernel (the XLA form ignores it). The kernel
    needs table [rows >= 2, bins]."""
    impl = default_impl() if impl is None else impl
    if impl not in IMPLS:
        raise ValueError(f"pulse_sum impl must be one of {IMPLS}, not {impl!r}")
    dtype = t.dtype if dtype is None else jnp.dtype(dtype)
    if t.shape[1] == 0 or q.shape[1] == 0:
        return jnp.zeros((t.shape[0], q.shape[1]), jnp.result_type(dtype, scale.dtype))
    if impl == "xla":
        return _xla(t, d, k, a, b, s, valid, q, scale, table, rate, bins, lookback, first, lattice, origin, offset,
                    dtype)
    _check_table(table, bins)
    if laid is None:
        laid = layout(t, d, k, a, b, s, valid, table)
    elif ((laid["n"], laid["cap"]) != t.shape or laid["dtype"] != jnp.dtype(t.dtype)
          or laid["table"] != tuple(table.shape)):
        raise ValueError("laid is the layout of other lanes (lane or slot count, time dtype or table shape differ)")
    return _kernel_call(laid, q, scale, table, rate, bins, lookback, first, lattice, origin, offset, dtype,
                        impl == "interpret")


def _xla(t, d, k, a, b, s, valid, q, scale, T, rate, bins, lookback, first, lattice, origin, offset, dtype):
    if lattice is None:
        u = ((q[:, None, :] - t[:, :, None]) * rate + bins / 2.).astype(jnp.float32)
        ix = jnp.clip(u, 0, bins - 1).astype(jnp.int32)
        ir = jnp.clip(u - (d * rate).astype(jnp.float32)[:, :, None], 0, bins - 1).astype(jnp.int32)
    else:
        origin = q[:, 0] if origin is None else origin
        u = (origin[:, None] - t) * rate + bins / 2.
        stride = (jnp.arange(q.shape[1]) + offset) * lattice
        ix = jnp.clip(jnp.floor(u)[:, :, None] + stride, 0, bins - 1).astype(jnp.int32)
        ir = jnp.clip(jnp.floor(u - d * rate)[:, :, None] + stride, 0, bins - 1).astype(jnp.int32)
    kk = k[:, :, None]
    v = a[:, :, None] * (T[kk, ix] + s[:, :, None] * T[kk, ir]) + b[:, :, None] * (T[kk + 1, ix] + s[:, :, None] * T[kk + 1, ir])
    ok = valid[:, :, None] & (t[:, :, None] - lookback < q[:, None, :])
    if first is not None:
        ok &= (jnp.arange(t.shape[1])[None, :] >= first[:, None])[:, :, None]
    v = jnp.sum(jnp.where(ok, v, 0).astype(dtype), axis=1)
    v *= scale[:, None]
    return v


def _check_table(table, bins=None):
    """The kernel reads table[row, bin] from the flattened table: it needs [rows >= 2, bins] exactly."""
    if table.ndim != 2 or table.shape[0] < 2 or (bins is not None and table.shape[1] != bins):
        raise ValueError(f"the pulse kernel needs a table [rows >= 2, bins={bins}], not {tuple(table.shape)}")


def _pow2(n):
    return 1 << max(int(n) - 1, 0).bit_length()


def _kernel_call(laid, q, scale, table, rate, bins, lookback, first, lattice, origin, offset, dtype, interpret):
    from jax.experimental import pallas as pl
    n = laid["n"]
    cp, npad = laid["t"].shape
    nq = q.shape[1]
    qp = _pow2(nq)
    block = max(16, min(LANE_PAD, LANE_BUDGET // qp))

    def lanes(x, v=0):
        return jnp.pad(x, (0, npad - n), constant_values=v)

    lo = lanes(jnp.zeros(n, jnp.int32) if first is None else jnp.maximum(first, 0).astype(jnp.int32), cp)
    slot = jnp.arange(cp, dtype=jnp.int32)[:, None]
    live = (laid["valid"] != 0) & (laid["t"] - lookback < lanes(jnp.nanmax(q, axis=1))[None, :])
    hi = jnp.max(jnp.where(live, slot + 1, 0), axis=0).astype(jnp.int32)
    qq = jnp.pad(jnp.where(jnp.isnan(q), -jnp.inf, q), ((0, npad - n), (0, qp - nq))).T   # NaN: no pulse counts, no NaN bin
    org = q[:, 0] if origin is None else origin
    out_dtype = jnp.result_type(dtype, scale.dtype)
    ops = [lo, hi, laid["t"], laid["d"], laid["row"], laid["a"], laid["b"], laid["s"], laid["valid"], qq, lanes(org),
           lanes(scale), jnp.full((block,), offset, jnp.int32), table.reshape(-1)]
    l1 = pl.BlockSpec((block,), lambda i: (i,))
    c2 = pl.BlockSpec((cp, block), lambda i: (0, i))
    q2 = pl.BlockSpec((qp, block), lambda i: (0, i))
    specs = [l1, l1, c2, c2, c2, c2, c2, c2, c2, q2, l1, l1, pl.BlockSpec((block,), lambda i: (0,)),
             pl.BlockSpec((table.size,), lambda i: (0,))]
    body = _make_kernel(rate, bins, lookback, lattice, qp, dtype, out_dtype)   # as given: the XLA form's promotions
    out = pl.pallas_call(body, grid=(npad // block,), in_specs=specs, out_specs=q2,
                         out_shape=jax.ShapeDtypeStruct((qp, npad), out_dtype), interpret=interpret)(*ops)
    return out[:nq, :n].T


def _make_kernel(rate, bins, lookback, lattice, qp, dtype, out_dtype):
    nb = int(bins)
    def kernel(lo_ref, hi_ref, t_ref, d_ref, k_ref, a_ref, b_ref, s_ref, v_ref, q_ref, org_ref, sc_ref, off_ref,
               tab_ref, o_ref):
        lo, hi = lo_ref[...], hi_ref[...]
        q = q_ref[...]                                   # [qp, block]
        if lattice is not None:
            j = lax.broadcasted_iota(jnp.int32, q.shape, 0)
            stride = (j + off_ref[...][None, :]) * lattice
            org = org_ref[...]

        def body(i, acc):
            ti, di = t_ref[i, :], d_ref[i, :]
            if lattice is None:
                u = ((q - ti[None, :]) * rate + bins / 2.).astype(jnp.float32)
                ix = jnp.clip(u, 0, bins - 1).astype(jnp.int32)
                ir = jnp.clip(u - (di * rate).astype(jnp.float32)[None, :], 0, bins - 1).astype(jnp.int32)
            else:
                u = (org - ti) * rate + bins / 2.
                ix = jnp.clip(jnp.floor(u)[None, :] + stride, 0, bins - 1).astype(jnp.int32)
                ir = jnp.clip(jnp.floor(u - di * rate)[None, :] + stride, 0, bins - 1).astype(jnp.int32)
            row = (k_ref[i, :] * nb)[None, :]
            si, ai, bi = s_ref[i, :][None, :], a_ref[i, :][None, :], b_ref[i, :][None, :]
            g = lambda idx: tab_ref[idx]
            v = ai * (g(row + ix) + si * g(row + ir)) + bi * (g(row + nb + ix) + si * g(row + nb + ir))
            use = (v_ref[i, :] != 0) & (i >= lo) & (i < hi)
            ok = use[None, :] & (ti[None, :] - lookback < q)
            return acc + jnp.where(ok, v, 0).astype(dtype)

        start = jnp.min(lo)
        stop = jnp.maximum(jnp.max(hi), start)
        acc = lax.fori_loop(start, stop, body, jnp.zeros(q.shape, dtype))
        o_ref[...] = (acc * sc_ref[...][None, :]).astype(o_ref.dtype)
    return kernel
