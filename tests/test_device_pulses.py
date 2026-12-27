"""device.pulses: the Pallas pulse-sum kernel (under the interpreter on CPU, as the Triton kernel on a CUDA GPU) equal
to the XLA form (to float64 rounding with a float64 sum, products included, on any backend; to float32 rounding with
a float32 sum), the float64 forms equal to a NumPy float64 reference (explicit queries), for explicit and lattice
queries, a first slot, a validity mask that is not a prefix, any row in invalid slots, a sample rate that is not a
power of two, mixed input dtypes, empty and single-slot or single-query shapes, NaN queries, a first slot outside the
slots, a reused layout and its checks; and the implementation setting."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
jax = pytest.importorskip("jax")
import jax.numpy as jnp                                                   # noqa: E402

from hepsimkernels.device import pulses as P                              # noqa: E402

jax.config.update("jax_enable_x64", True)
ROWS, BINS, RATE, LOOKBACK = 6, 256, 0.5, 20.0


def _lanes(dtype, n=200, cap=11, nq=5, seed=3, prefix=True):
    rng = np.random.default_rng(seed)
    count = rng.integers(0, cap + 1, n)
    slot = np.arange(cap)[None, :]
    valid = slot < count[:, None]
    if not prefix:
        valid &= rng.uniform(size=(n, cap)) < 0.8
    t = np.sort(rng.uniform(0, 300, (n, cap)), 1)
    q = np.sort(rng.uniform(-20, 400, (n, nq)), 1)
    J = lambda x, d: jnp.asarray(x, d)
    return dict(t=J(t, dtype), d=J(rng.uniform(1, 30, (n, cap)), dtype), k=J(rng.integers(0, ROWS - 1, (n, cap)), jnp.int64),
                a=J(rng.uniform(0, 1, (n, cap)), jnp.float32), b=J(rng.uniform(0, 1, (n, cap)), jnp.float32),
                s=J(rng.uniform(0, 0.5, (n, cap)), jnp.float32), valid=J(valid, bool), q=J(q, dtype),
                scale=J(rng.uniform(0.5, 2, n), dtype),
                table=J(rng.normal(0, 1, (ROWS, BINS)), jnp.float32)), rng


def _run(impl, x, rate=RATE, **kw):
    return np.asarray(P.pulse_sum(x["t"], x["d"], x["k"], x["a"], x["b"], x["s"], x["valid"], x["q"], x["scale"],
                                  x["table"], rate=rate, bins=BINS, lookback=LOOKBACK, impl=impl, **kw))


def _check(dtype, a, b):
    """a against the XLA result b. Float64: float64 rounding (the products are formed in float64, so fused or separate
    multiply-adds differ only there, and the sum order differs). Float32: float32 rounding."""
    assert a.shape == b.shape and a.dtype == b.dtype
    peak = max(1.0, float(np.abs(b).max())) if b.size else 1.0
    np.testing.assert_allclose(a, b, rtol=0, atol=(1e-13 if dtype == jnp.float64 else 1e-4) * peak)


def _sentinels(x, rng):
    """Invalid slots hold rows outside the table (-1, rows - 1, a large row): the kernel must not read them."""
    bad = jnp.asarray(rng.choice([-1, ROWS - 1, 10 ** 6], size=x["k"].shape))
    x["k"] = jnp.where(x["valid"], x["k"], bad)
    return x


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("prefix", [True, False])
def test_interpreted_kernel_matches_xla_explicit(dtype, prefix):
    x, _ = _lanes(dtype, prefix=prefix)
    _check(dtype, _run("interpret", x), _run("xla", x))


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_interpreted_kernel_matches_xla_first_slot(dtype):
    x, rng = _lanes(dtype)
    first = jnp.asarray(rng.integers(0, 6, x["t"].shape[0]))
    _check(dtype, _run("interpret", x, first=first), _run("xla", x, first=first))


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("offset", [0, 3])
def test_interpreted_kernel_matches_xla_lattice(dtype, offset):
    x, rng = _lanes(dtype, nq=7)
    lattice = 4
    origin = x["q"][:, 0]
    x["q"] = origin[:, None] + (jnp.arange(7) + offset) * lattice / RATE
    first = jnp.asarray(rng.integers(0, 3, x["t"].shape[0]))
    kw = dict(lattice=lattice, origin=origin, offset=jnp.int32(offset), first=first)
    _check(dtype, _run("interpret", x, **kw), _run("xla", x, **kw))


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_interpreted_kernel_matches_xla_rate_sentinels(dtype):
    x, rng = _lanes(dtype, prefix=False)
    x = _sentinels(x, rng)
    _check(dtype, _run("interpret", x, rate=0.37), _run("xla", x, rate=0.37))


@pytest.mark.parametrize("impl", ["xla", "interpret"])
def test_float64_products_match_a_float64_reference(impl):
    """With a float64 sum the products of the float32 table, weights and echo scale are float64 products: a NumPy
    float64 reference agrees to float64 rounding (float32 products would differ by about 1e-7 of the peak)."""
    x, _ = _lanes(jnp.float64, prefix=False)
    n = {k: np.asarray(v) for k, v in x.items()}
    u = ((n["q"][:, None, :] - n["t"][:, :, None]) * RATE + BINS / 2.).astype(np.float32)
    ix = np.clip(u, 0, BINS - 1).astype(np.int64)
    ir = np.clip(u - (n["d"] * RATE).astype(np.float32)[:, :, None], 0, BINS - 1).astype(np.int64)
    T, k = n["table"].astype(np.float64), n["k"][:, :, None]
    a, b, sc = (n[c].astype(np.float64)[:, :, None] for c in ("a", "b", "s"))
    v = a * (T[k, ix] + sc * T[k, ir]) + b * (T[k + 1, ix] + sc * T[k + 1, ir])
    ok = n["valid"][:, :, None] & (n["t"][:, :, None] - LOOKBACK < n["q"][:, None, :])
    expected = np.where(ok, v, 0).sum(1) * n["scale"][:, None]
    _check(jnp.float64, _run(impl, x), expected)
    T32, a32, b32, s32 = (y.astype(np.float32) for y in (T, a, b, sc))     # float32 products: outside the tolerance
    v32 = a32 * (T32[k, ix] + s32 * T32[k, ir]) + b32 * (T32[k + 1, ix] + s32 * T32[k + 1, ir])
    f32 = np.where(ok, v32.astype(np.float64), 0).sum(1) * n["scale"][:, None]
    assert np.abs(f32 - expected).max() > 1e-11 * np.abs(expected).max()


def test_mixed_dtypes():
    """float32 times with a float64 scale and origin, and a float64 sum of float32 times: the result dtype and values
    follow the XLA form's promotions."""
    x, rng = _lanes(jnp.float32, nq=6)
    x["scale"] = x["scale"].astype(jnp.float64)
    a, b = _run("interpret", x), _run("xla", x)
    assert b.dtype == np.float64
    _check(jnp.float32, a, b)
    _check(jnp.float64, _run("interpret", x, dtype=jnp.float64), _run("xla", x, dtype=jnp.float64))
    origin = x["q"][:, 0].astype(jnp.float64) + 0.3
    kw = dict(lattice=3, origin=origin)
    _check(jnp.float32, _run("interpret", x, **kw), _run("xla", x, **kw))
    kw = dict(lattice=3)          # default origin q[:, 0]
    _check(jnp.float32, _run("interpret", x, **kw), _run("xla", x, **kw))


@pytest.mark.parametrize("n,cap,nq", [(0, 11, 5), (40, 1, 5), (40, 11, 1), (40, 0, 5), (40, 11, 0)])
def test_small_and_empty_shapes(n, cap, nq):
    x, _ = _lanes(jnp.float64, n=max(n, 1), cap=max(cap, 1), nq=max(nq, 1))
    x = {k: (v[:n] if v.ndim and k != "table" else v) for k, v in x.items()}
    for key in ("t", "d", "k", "a", "b", "s", "valid"):
        x[key] = x[key][:, :cap]
    x["q"] = x["q"][:, :nq]
    a, b = _run("interpret", x), _run("xla", x)
    assert a.shape == b.shape == (n, nq)
    _check(jnp.float64, a, b)


def test_nan_query_keeps_the_other_queries():
    """A NaN query counts no pulse (value 0); a lane whose queries are all NaN gives zeros."""
    x, _ = _lanes(jnp.float64)
    x["q"] = x["q"].at[:, -1].set(jnp.nan).at[0, :].set(jnp.nan)
    a, b = _run("interpret", x), _run("xla", x)
    _check(jnp.float64, a, b)
    assert not np.any(a[:, -1]) and not np.any(a[0])


@pytest.mark.parametrize("shift", [-3, 0, 5, 50])
def test_first_outside_the_slots(shift):
    """first below 0 counts every slot; first at or past cap counts none."""
    x, rng = _lanes(jnp.float64)
    first = jnp.asarray(rng.integers(0, 3, x["t"].shape[0]) + shift)
    _check(jnp.float64, _run("interpret", x, first=first), _run("xla", x, first=first))


def test_kernel_needs_a_table_of_bins_columns():
    x, _ = _lanes(jnp.float64)
    for table in (jnp.zeros((ROWS, BINS + 1), jnp.float32), jnp.zeros((1, BINS), jnp.float32)):
        with pytest.raises(ValueError):
            _run("interpret", {**x, "table": table})


def test_empty_lanes_give_zero():
    x, _ = _lanes(jnp.float64)
    x["valid"] = jnp.zeros_like(x["valid"])
    assert not np.any(_run("interpret", x))


def test_setting(monkeypatch):
    monkeypatch.delenv(P.settings.name("PULSE_KERNEL"), raising=False)
    assert P.default_impl() == "xla"
    monkeypatch.setenv(P.settings.name("PULSE_KERNEL"), "pallas")
    assert P.default_impl() == "pallas"
    monkeypatch.setenv(P.settings.name("PULSE_KERNEL"), "auto")
    assert P.default_impl() == ("pallas" if P.cuda_backend() and P.pallas_available() else "xla")
    monkeypatch.setenv(P.settings.name("PULSE_KERNEL"), "nope")
    with pytest.raises(ValueError):
        P.default_impl()
    with pytest.raises(ValueError):
        _run("nope", _lanes(jnp.float64)[0])


@pytest.mark.skipif(not P.cuda_backend(), reason="the Triton kernel needs an NVIDIA CUDA GPU")
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_triton_kernel_matches_xla(dtype):
    assert P.pallas_available(), P.provenance()
    x, rng = _lanes(dtype, n=3000, cap=37, nq=9, prefix=False)
    x = _sentinels(x, rng)
    _check(dtype, _run("pallas", x), _run("xla", x))
    _check(dtype, _run("pallas", x, rate=0.37), _run("xla", x, rate=0.37))
    origin = x["q"][:, 0]
    x["q"] = origin[:, None] + jnp.arange(9) * 8 / RATE
    kw = dict(lattice=8, origin=origin, first=jnp.asarray(rng.integers(0, 4, 3000)))
    _check(dtype, _run("pallas", x, **kw), _run("xla", x, **kw))
    _check(dtype, _run("pallas", x, rate=0.37, **kw), _run("xla", x, rate=0.37, **kw))


def test_kernel_passes_the_device_audit():
    """The kernel's reads and writes of its own blocks are JAX state effects on device memory: device.audit accepts
    them (a chain that audits its program for host operations can use the kernel)."""
    from hepsimkernels.device import audit
    x, _ = _lanes(jnp.float64, n=40)
    names = ("t", "d", "k", "a", "b", "s", "valid", "q", "scale", "table")
    program = jax.make_jaxpr(lambda *v: P.pulse_sum(*v, rate=RATE, bins=BINS, lookback=LOOKBACK, impl="interpret"))(
        *(x[n] for n in names))
    audit.check_device_only(program)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_layout_reused(dtype):
    """A layout built once gives the same values as the call's own, for explicit and lattice queries."""
    x, rng = _lanes(dtype, prefix=False)
    x = _sentinels(x, rng)
    names = ("t", "d", "k", "a", "b", "s", "valid")
    laid = P.layout(*(x[n] for n in names), x["table"])
    np.testing.assert_array_equal(_run("interpret", x, laid=laid), _run("interpret", x))
    kw = dict(lattice=4, first=jnp.asarray(rng.integers(0, 3, x["t"].shape[0])))
    np.testing.assert_array_equal(_run("interpret", x, laid=laid, **kw), _run("interpret", x, **kw))
    for other in ({"t": x["t"][:5]}, {"t": x["t"][:, :5]}, {"table": jnp.zeros((ROWS - 1, BINS), jnp.float32)},
                  {"t": x["t"].astype(jnp.float32 if dtype == jnp.float64 else jnp.float64)}):
        with pytest.raises(ValueError):
            _run("interpret", {**x, **other}, laid=laid)
