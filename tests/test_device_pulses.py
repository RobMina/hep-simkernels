"""device.pulses: the Pallas pulse-sum kernel (under the interpreter on CPU, as the Triton kernel on a CUDA GPU) equal
to the XLA form, bit for bit with a float64 sum and to rounding with a float32 sum, for explicit and lattice queries,
a first slot, a validity mask that is not a prefix, and lane, slot and query counts that are not powers of two; and
the implementation setting."""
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


def _run(impl, x, **kw):
    return np.asarray(P.pulse_sum(x["t"], x["d"], x["k"], x["a"], x["b"], x["s"], x["valid"], x["q"], x["scale"],
                                  x["table"], rate=RATE, bins=BINS, lookback=LOOKBACK, impl=impl, **kw))


def _check(dtype, a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    if dtype == jnp.float64:
        np.testing.assert_array_equal(a, b)
    else:
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-4 * max(1.0, float(np.abs(b).max())))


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
    x, rng = _lanes(dtype, n=3000, cap=37, nq=9)
    _check(dtype, _run("pallas", x), _run("xla", x))
    origin = x["q"][:, 0]
    x["q"] = origin[:, None] + jnp.arange(9) * 8 / RATE
    kw = dict(lattice=8, origin=origin, first=jnp.asarray(rng.integers(0, 4, 3000)))
    _check(dtype, _run("pallas", x, **kw), _run("xla", x, **kw))
