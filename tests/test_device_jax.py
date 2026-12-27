"""hepsimkernels.device JAX pieces: the resident lane pool (pooled, compacted, warmed and tail runs give the same
lanes), slot selection, hoisting, CSR expansion against NumPy, recordable streams, chunked Poisson/gamma bit for bit
against jax.random, the unrolled CPU threefry lowering bit for bit against JAX's rolled one, exact sums, and the
persistent compile cache."""
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from hepsimkernels.device import compile_cache, csr, hoist, lanes, rng, sums  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


class S(NamedTuple):
    x: jnp.ndarray
    steps: jnp.ndarray
    t: jnp.ndarray
    live: jnp.ndarray


def _state(lifetimes):
    n = len(lifetimes)
    return S(jnp.arange(3.0 * n).reshape(n, 3), jnp.zeros(n, jnp.int64), jnp.asarray(lifetimes, jnp.int64),
             jnp.ones(n, bool))


@jax.jit
def _die_at_t(key, st):
    """A lane finishes once its step count reaches its t; x moves by a key-dependent amount while it lives."""
    steps = jnp.where(st.live, st.steps + 1, st.steps)
    dx = jax.random.uniform(key, st.x.shape[:1])[:, None] * st.live[:, None]
    return S(st.x + dx, steps, st.t, st.live & (steps < st.t))


def _live(s):
    return s.live


def _kill(s, pad):
    return s._replace(live=s.live & ~pad)


def _equal(a, b):
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_resident_every_lane_runs_to_its_end():
    r = np.random.default_rng(3)
    t = r.integers(1, 9, 100)
    for pool in (None, 16, 37):
        out, chunks = lanes.run_resident(_die_at_t, _state(t), _live, _kill, jax.random.key(2), min_bucket=4,
                                         pool=pool)
        np.testing.assert_array_equal(np.asarray(out.steps), t)
        assert not np.asarray(out.live).any() and chunks >= t.sum() / 100


def test_resident_warm_and_tail_are_exact_and_warm_compiles_nothing_later():
    r = np.random.default_rng(4)
    st = _state(np.r_[r.integers(1, 4, 90), [7, 9, 13, 21, 33, 50]])
    kw = dict(min_bucket=4, pool=32)
    ref, _ = lanes.run_resident(_die_at_t, st, _live, _kill, jax.random.key(2), **kw)
    warm, _ = lanes.run_resident(_die_at_t, st, _live, _kill, jax.random.key(2), warm_ladder=True, **kw)
    _equal(ref, warm)
    calls = []

    def tagged(tag):
        def run(key, s):
            calls.append((tag, s.x.shape[0]))
            return _die_at_t(key, s)
        return run

    out, _ = lanes.run_resident(tagged("main"), st, _live, _kill, jax.random.key(2), tail=(8, tagged("tail")), **kw)
    _equal(ref, out)
    assert all((tag == "tail") == (m <= 8) for tag, m in calls) and {t for t, _ in calls} == {"main", "tail"}
    compiles = []
    jax.monitoring.register_event_duration_secs_listener(
        lambda e, d, **k: compiles.append(e) if e == "/jax/core/compile/backend_compile_duration" else None)
    other = _state(np.r_[r.integers(1, 3, 90), [5, 8, 11, 17, 29, 44]])
    lanes.run_resident(_die_at_t, other, _live, _kill, jax.random.key(5), warm_ladder=True, **kw)
    assert compiles == []


def test_resident_chunk_limit():
    st = _state([1, 100])
    with pytest.raises(RuntimeError):
        lanes.run_resident(_die_at_t, st, _live, _kill, jax.random.key(0), max_chunks=3)
    out, _ = lanes.run_resident(_die_at_t, st, _live, _kill, jax.random.key(0), max_chunks=3, strict=False)
    assert np.asarray(out.live).tolist() == [False, True]


def test_ladder_rank_fit_gather():
    assert lanes.ladder(16, 4) == [16, 8, 4] and lanes.ladder(20, 4) == [20, 16, 8, 4] and lanes.ladder(3, 4) == [3]
    sel = jnp.array([0, 1, 1, 0, 1, 1], bool)
    assert np.asarray(lanes.rank_fit(sel, 2)).tolist() == [False, True, True, False, False, False]
    idx, safe, ok = lanes.gather(sel, 6)
    assert np.asarray(idx).tolist() == [1, 2, 4, 5, 6, 6]
    assert np.asarray(safe).tolist() == [1, 2, 4, 5, 5, 5] and np.asarray(ok).tolist() == [1, 1, 1, 1, 0, 0]


class Table:
    def __init__(self):
        self.a, self.meta, self.nested = jnp.arange(3.0), "m", {"b": jnp.ones(2), "c": [jnp.zeros(1), 4]}


def test_hoist_round_trip_and_jit():
    here = Table.__module__.split(".")[0]
    obj = (Table(), S(jnp.ones(1), jnp.zeros(1, jnp.int64), jnp.zeros(1, jnp.int64), jnp.ones(1, bool)))
    assert len(hoist.hoist(obj)[0]) == 4                      # Table's package not registered: left whole
    hoist.register_package(here)
    try:
        leaves, rebuild = hoist.hoist(obj)
        assert len(leaves) == 7
        new = rebuild(iter([x + 1 for x in leaves]))
        np.testing.assert_array_equal(np.asarray(new[0].a), [1, 2, 3])
        assert new[0].meta == "m" and new[0].nested["c"][1] == 4 and isinstance(new[1], S)
        assert new[0] is not obj[0] and float(obj[0].a[0]) == 0.0

        @jax.jit
        def f(*ls):
            t = rebuild(iter(ls))
            return t[0].a.sum() + t[0].nested["b"].sum()

        assert float(f(*leaves)) == 5.0
    finally:
        hoist.OWN_PACKAGES.remove(here)


def test_csr_expansion_matches_numpy():
    r = np.random.default_rng(1)
    keys = np.sort(r.integers(0, 12, 60))
    keep = r.random(60) < 0.8
    c = csr.prepare(keys, 14, keep)
    picks = jnp.asarray(r.integers(-1, 14, 25))
    valid = jnp.asarray(r.random(25) < 0.9)
    plan = csr.layout(c, picks, valid)
    rows = np.flatnonzero(keep)
    expect = [(i, row) for i, (p, v) in enumerate(zip(np.asarray(picks), np.asarray(valid))) if v and p >= 0
              for row in rows[keys[rows] == p]]
    got, offset = [], 0
    while offset < int(plan["total"]):
        ix, rr, ok = csr.block(c, plan, offset, jnp.arange(7))
        got += [(int(i), int(x)) for i, x, o in zip(ix, rr, ok) if o]
        offset += 7
    assert got == expect and int(plan["total"]) == len(expect)
    with pytest.raises(ValueError):
        csr.prepare([2, 1], 3)


def test_streams_record_and_replay():
    d = rng.DeviceRandom(7, record=True)
    a, b = d.random(5), d.random(3)
    rep = rng.ReplayRandom(d.draws)
    np.testing.assert_array_equal(np.asarray(rep.random(5)), np.asarray(a))
    np.testing.assert_array_equal(np.asarray(rep.random(3)), np.asarray(b))
    with pytest.raises(ValueError):
        rep.random(1)
    with pytest.raises(ValueError):
        rng.ReplayRandom(d.draws).random(4)
    rec = rng.RecordRandom(3)
    x = rec.random(4)
    np.testing.assert_array_equal(rng.ReplayRandom(rec.draws).random(4), x)
    assert d.random(2).dtype == np.float64                     # the test suite's device float
    k1 = rng.key_from(np.random.default_rng(5))
    k2 = jax.random.key(int(np.random.default_rng(5).integers(0, 2 ** 62)))
    np.testing.assert_array_equal(np.asarray(jax.random.key_data(k1)), np.asarray(jax.random.key_data(k2)))


@pytest.mark.parametrize("chunk", [1, 5, 64, 1000])
def test_poisson_chunks_bit_identical(chunk):
    if rng.poisson_parts() is None:
        pytest.skip("this JAX has no per-algorithm Poisson samplers")
    keys = jax.random.split(jax.random.key(3), 300)
    mean = jnp.asarray(np.r_[np.random.default_rng(2).exponential(8.0, 296), [0.0, 9.99, 10.0, 250.0]])
    ref = jax.vmap(lambda k, m: jax.random.poisson(k, m, dtype=jnp.int64))(keys, mean)
    out = jax.jit(rng.poisson_chunks, static_argnums=2)(keys, mean, chunk)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(ref))
    raw = jax.random.key_data(keys)
    np.testing.assert_array_equal(np.asarray(rng.poisson_chunks(raw, mean, chunk)), np.asarray(ref))


def _poisson_reference(key, lam):
    """One lane of jax.random.poisson's algorithms, decided on the host in float64 (math.log, math.lgamma) from the
    same float32 uniforms."""
    import math
    lam = float(np.float32(lam))
    if lam == 0:
        return 0
    if lam < 10:
        k, log_prod = 0, 0.0
        while log_prod > -lam:
            key, sub = jax.random.split(key)
            k += 1
            log_prod += math.log(float(jax.random.uniform(sub, (), np.float32)))
        return k - 1
    b = 0.931 + 2.53 * math.sqrt(lam)
    a = -0.059 + 0.02483 * b
    inv_alpha, v_r = 1.1239 + 1.1328 / (b - 3.4), 0.9277 - 3.6224 / (b - 2)
    while True:
        key, s0, s1 = jax.random.split(key, 3)
        u = float(jax.random.uniform(s0, (), np.float32)) - 0.5
        v = float(jax.random.uniform(s1, (), np.float32))
        us = 0.5 - abs(u)
        k = math.floor((2 * a / us + b) * u + lam + 0.43)
        if (us >= 0.07) & (v <= v_r):
            return k
        if k < 0 or (us < 0.013 and v > us):
            continue
        if math.log(v * inv_alpha / (a / (us * us) + b)) <= -lam + k * math.log(lam) - math.lgamma(k + 1):
            return k


def test_log_factorial_matches_lgamma():
    rng.key_from(np.random.default_rng(0))                      # rng's first use turns x64 on
    import math
    k = np.r_[np.arange(0, 3000), [1e4, 12345, 1e6, 3e7]]
    got = np.asarray(rng.log_factorial(jnp.asarray(k, jnp.float64)))
    ref = np.array([math.lgamma(x + 1) for x in k])
    np.testing.assert_allclose(got, ref, rtol=2e-15, atol=1e-15)


def test_poisson_stable_decides_in_float64():
    rng.key_from(np.random.default_rng(0))                      # rng's first use turns x64 on
    keys = jax.random.split(jax.random.key(11), 160)
    mean = np.r_[np.random.default_rng(4).exponential(12.0, 150), [0.0, 0.3, 9.99, 10.0, 10.01, 35.0, 250.0,
                                                                     2e3, 1e4, 1e5]]
    out = np.asarray(jax.jit(rng.poisson_stable)(keys, jnp.asarray(mean)))
    ref = [_poisson_reference(k, m) for k, m in zip(keys, mean)]
    np.testing.assert_array_equal(out, ref)
    for chunk in (1, 7, 64):
        np.testing.assert_array_equal(np.asarray(rng.poisson_chunks(keys, jnp.asarray(mean), chunk, stable=True)), out)
    np.testing.assert_array_equal(np.asarray(rng.poisson_stable(jax.random.key_data(keys), jnp.asarray(mean))), out)
    assert rng.poisson_stable(keys[:0], jnp.zeros(0)).shape == (0,)


def test_poisson_stable_draws_are_jax_poisson_s_but_a_few():
    rng.key_from(np.random.default_rng(0))                      # rng's first use turns x64 on
    n = 40000
    keys = jax.random.split(jax.random.key(5), n)
    mean = jnp.asarray(np.random.default_rng(6).exponential(15.0, n))
    ref = np.asarray(jax.vmap(lambda k, m: jax.random.poisson(k, m, dtype=jnp.int64))(keys, mean))
    out = np.asarray(jax.jit(rng.poisson_stable)(keys, mean))
    assert np.mean(out != ref) < 1e-3                  # float32 decisions within their rounding of the boundary
    assert abs(out.mean() - np.asarray(mean).mean()) < 4 * np.sqrt(np.asarray(mean).mean() / n)


def test_poisson_stable_array_is_jax_poisson_s_but_a_few():
    rng.key_from(np.random.default_rng(0))                      # rng's first use turns x64 on
    key = jax.random.key(13)
    lam = jnp.asarray(np.random.default_rng(7).exponential(15.0, (200, 40)))
    ref = np.asarray(jax.random.poisson(key, lam, dtype=jnp.int64))
    out = np.asarray(jax.jit(rng.poisson_stable_array)(key, lam))
    assert out.shape == lam.shape and out.dtype == np.int64
    assert np.mean(out != ref) < 1e-3
    np.testing.assert_array_equal(np.asarray(rng.poisson_stable_array(jax.random.key_data(key), lam)), out)
    assert np.all(np.asarray(rng.poisson_stable_array(key, jnp.zeros(5))) == 0)


def test_poisson_stable_is_the_same_in_the_float32_device_mode():
    """The float32 mode makes dtype-less creators float32 inside its kernels; the stable samplers decide in float64
    there too, so their draws do not depend on the device float."""
    import subprocess
    import sys
    rng.key_from(np.random.default_rng(0))                      # rng's first use turns x64 on
    keys = jax.random.key_data(jax.random.split(jax.random.key(21), 3000))
    mean = np.random.default_rng(22).exponential(15.0, 3000)
    lanes = np.asarray(rng.poisson_stable(keys, jnp.asarray(mean)))
    chunks = np.asarray(rng.poisson_chunks(keys, jnp.asarray(mean), 64, stable=True))
    array = np.asarray(rng.poisson_stable_array(keys[0], jnp.asarray(mean.reshape(30, 100))))
    code = ("import sys, numpy as np, jax.numpy as jnp; from hepsimkernels import precision as p; "
            "from hepsimkernels.device import rng; d = np.load(sys.argv[1]); "
            "k, m = jnp.asarray(d['k']), jnp.asarray(d['m']); "
            "a = p.jit(rng.poisson_stable)(k, m); b = p.jit(lambda k, m: rng.poisson_chunks(k, m, 64, stable=True))(k, m); "
            "c = p.jit(rng.poisson_stable_array)(k[0], m.reshape(30, 100)); "
            "np.savez(sys.argv[2], a=a, b=b, c=c, single=p.SINGLE)")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        np.savez(f"{tmp}/in.npz", k=np.asarray(keys), m=mean)
        env = dict(__import__("os").environ, HEPSIMK_DEVICE_FLOAT="float32")
        out = subprocess.run([sys.executable, "-c", code, f"{tmp}/in.npz", f"{tmp}/out.npz"], env=env,
                             capture_output=True, text=True, timeout=600)
        assert out.returncode == 0, out.stderr[-3000:]
        got = dict(np.load(f"{tmp}/out.npz"))
    assert bool(got["single"])
    np.testing.assert_array_equal(got["a"], lanes)
    np.testing.assert_array_equal(got["b"], chunks)
    np.testing.assert_array_equal(got["c"], array)


def test_poisson_stable_is_the_same_on_cpu_and_gpu():
    rng.key_from(np.random.default_rng(0))                      # rng's first use turns x64 on
    gpus = [d for d in jax.devices() if d.platform == "gpu"] if jax.default_backend() == "gpu" else []
    if not gpus:
        pytest.skip("needs a GPU backend next to the CPU")
    n = 200000
    keys = jax.random.key_data(jax.random.split(jax.random.key(9), n))
    mean = np.random.default_rng(8).exponential(15.0, n)
    run = jax.jit(rng.poisson_stable)
    on = lambda d: np.asarray(run(jax.device_put(keys, d), jax.device_put(mean, d)))
    np.testing.assert_array_equal(on(jax.devices("cpu")[0]), on(gpus[0]))
    lam = mean.reshape(400, 500)
    arr = jax.jit(rng.poisson_stable_array)
    on = lambda d: np.asarray(arr(jax.device_put(keys[0], d), jax.device_put(lam, d)))
    np.testing.assert_array_equal(on(jax.devices("cpu")[0]), on(gpus[0]))


def test_chunked_samplers_take_empty_batches():
    keys = jax.random.split(jax.random.key(3), 0)
    if rng.poisson_parts() is not None:
        out = rng.poisson_chunks(keys, jnp.zeros(0), 8)
        assert out.shape == (0,) and out.dtype == jnp.int64
    if rng.gamma_one() is not None:
        for dtype in (jnp.float32, jnp.float64):
            out = rng.gamma_kept(keys, jnp.zeros(0, dtype), jnp.zeros(0, bool), 8)
            assert out.shape == (0,) and out.dtype == dtype


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("chunk", [1, 7, 512])
def test_gamma_kept_bit_identical(dtype, chunk):
    if rng.gamma_one() is None:
        pytest.skip("this JAX has no per-element gamma sampler")
    n = 200
    r = np.random.default_rng(6)
    alpha = jnp.asarray(r.uniform(0.3, 30.0, n), dtype)
    use = jnp.asarray(r.random(n) < 0.6)
    k1 = jax.random.key(9)
    ref = jax.random.gamma(k1, alpha, dtype=dtype)               # per-element keys: split(k1, n)
    lanes_ = jax.random.split(k1, n)
    out = rng.gamma_kept(lanes_, alpha, use, chunk)
    assert out.dtype == dtype
    np.testing.assert_array_equal(np.asarray(out), np.where(np.asarray(use), np.asarray(ref), 0))


@pytest.fixture
def threefry_switch():
    """Runs a test with the threefry CPU lowering switchable, then puts JAX's rolled CPU lowering back."""
    if jax.default_backend() != "cpu":
        pytest.skip("the switch is for XLA:CPU")
    if not rng.unrolled_threefry_on_cpu(False):
        pytest.skip("this JAX has no threefry lowering rules")
    jax.clear_caches()
    yield
    rng.unrolled_threefry_on_cpu(False)
    jax.clear_caches()


def _draw_set(dtype):
    """bits, uniform, normal, gamma and Poisson draws behind split and fold_in, in a fresh jit."""
    @jax.jit
    def f(key):
        k1, k2 = jax.random.split(key)
        k3 = jax.random.fold_in(k1, 7)
        return (jax.random.bits(k2, (1000,), jnp.uint32), jax.random.uniform(k3, (1000,), dtype),
                jax.random.normal(k1, (1000,), dtype), jax.random.gamma(k2, 2.5, (64,), dtype),
                jax.random.poisson(k3, 3.0, (64,)), jax.random.key_data(jax.random.split(k3, 5)))
    return f


def _bits_hlo():
    """The lowered (pre-XLA) StableHLO of a bits draw: what the switch controls, whatever XLA later does to loops."""
    f = jax.jit(lambda key: jax.random.bits(key, (4096,), jnp.uint32))
    return f.lower(jax.random.PRNGKey(1)).as_text()


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_unrolled_threefry_draws_bit_identical(threefry_switch, dtype):
    key = jax.random.PRNGKey(20261225)
    rolled = [np.asarray(a) for a in _draw_set(dtype)(key)]
    assert rng.unrolled_threefry_on_cpu(True)
    jax.clear_caches()
    unrolled = [np.asarray(a) for a in _draw_set(dtype)(key)]
    for a, b in zip(rolled, unrolled):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert a.tobytes() == b.tobytes()


def test_unrolled_threefry_drops_the_cpu_loop_and_restores(threefry_switch):
    assert "stablehlo.while" in _bits_hlo()
    assert rng.unrolled_threefry_on_cpu(True)
    jax.clear_caches()
    assert "stablehlo.while" not in _bits_hlo()
    assert rng.unrolled_threefry_on_cpu(False)
    jax.clear_caches()
    assert "stablehlo.while" in _bits_hlo()


def test_sums_exact_and_order_independent():
    r = np.random.default_rng(8)
    x = jnp.asarray(r.normal(size=(50, 4)))
    q = sums.quantize(x, 2 ** 30)
    assert q.dtype == jnp.int64
    perm = r.permutation(50)
    oh = jnp.asarray(r.integers(0, 3, 50)[:, None] == np.arange(3))
    a = sums.onehot_sum(q[:, 0], oh, 0)
    b = sums.onehot_sum(q[perm, 0], oh[perm], 0)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    seg = sums.seg_reduce(q, jnp.array([0, 10, 10]), jnp.array([10, 25, 10]))
    np.testing.assert_array_equal(np.asarray(seg), np.stack([np.asarray(q[:10]).sum(0), np.asarray(q[10:25]).sum(0),
                                                             np.zeros(4, np.int64)]))
    w = jnp.asarray([1.0, 2.0, 3.0, 4.0])
    d = sums.ordered_dot(x, w)
    xs = np.asarray(x)
    np.testing.assert_array_equal(np.asarray(d), ((xs[:, 0] * 1 + xs[:, 1] * 2) + xs[:, 2] * 3) + xs[:, 3] * 4)


PROBE = """
import json, sys
import jax, jax.numpy as jnp
from hepsimkernels.device import compile_cache
hits = []
jax.monitoring.register_event_listener(lambda event, *a, **kw: hits.append(event))
path = compile_cache.enable(sys.argv[1])
y = jax.jit(lambda x: jnp.sin(x) * 3.0 + x.sum())(jnp.arange(17.0)).block_until_ready()
print(json.dumps({"path": path, "hit": "/jax/compilation_cache/cache_hits" in hits, "y": float(y[3])}))
"""


def test_compile_cache_off_without_directory():
    before = compile_cache.describe()
    assert compile_cache.enable(None) is None and compile_cache.enable("") is None
    assert compile_cache.describe() == before


ACCOUNT = """
import json, sys
import jax, jax.numpy as jnp
from hepsimkernels.device import compile_cache
mode = sys.argv[2]
path = compile_cache.enable(sys.argv[1], by_device=(mode == "by_device")) if mode != "env" else None
start = compile_cache.snapshot()
x = jnp.arange(19.0)                                   # helper arrays before the measured block
with compile_cache.measure() as m:
    jax.jit(lambda v: jnp.cos(v) * 2.0 - v.sum())(x).block_until_ready()
print(json.dumps({"path": path, "start": start, "m": m, "sub": compile_cache.device_subdir()}))
"""


def _account(cache, mode, extra_env=None):
    env = {k: v for k, v in os.environ.items() if k != "JAX_COMPILATION_CACHE_DIR"}
    env.update(PYTHONPATH=str(ROOT), **(extra_env or {}))
    out = subprocess.run([sys.executable, "-c", ACCOUNT, str(cache), mode], check=True, env=env, capture_output=True,
                         text=True).stdout.strip().splitlines()[-1]
    return json.loads(out)


def test_compile_cache_cold_then_warm_accounting(tmp_path):
    """snapshot() says cold then warm; measure() counts the miss and the entry written, then the hit."""
    cache = tmp_path / "cache"
    first, second = _account(cache, "dir"), _account(cache, "dir")
    assert first["start"]["source"] == "enable" and first["start"]["state"] == "cold"
    assert first["start"]["at_enable"]["entries"] == 0
    assert first["m"]["misses"] >= 1 and first["m"]["hits"] == 0 and first["m"]["compiles"] >= 1
    assert first["m"]["writes"] >= 1 and first["m"]["lookups"] == first["m"]["misses"]
    assert second["start"]["state"] == "warm" and second["start"]["at_enable"]["entries"] > 0
    assert second["start"]["entries"] == second["start"]["at_enable"]["entries"]
    assert second["m"]["hits"] >= 1 and second["m"]["misses"] == 0 and second["m"]["writes"] == 0
    assert second["m"]["cache_hit"] and not first["m"]["cache_hit"]


def test_compile_cache_by_device_subdirectory(tmp_path):
    r = _account(tmp_path / "cache", "by_device")
    assert r["path"] == str((tmp_path / "cache").resolve() / r["sub"])
    assert r["sub"].startswith(jax.default_backend() + "-")
    assert f"-jax{compile_cache._safe(jax.__version__)}-" in r["sub"]
    assert r["start"]["state"] == "cold" and r["m"]["misses"] >= 1


def test_compile_cache_from_the_environment_is_reported(tmp_path):
    """A directory set by JAX_COMPILATION_CACHE_DIR (no enable()) is reported with its source and state."""
    r = _account(tmp_path / "unused", "env", {"JAX_COMPILATION_CACHE_DIR": str(tmp_path / "envcache")})
    assert r["path"] is None and r["start"]["source"] == "env" and r["start"]["state"] == "cold"
    assert r["start"]["dir"] == str(tmp_path / "envcache") and r["start"]["at_enable"] is None


MOVE = """
import json, sys
import jax, jax.numpy as jnp
from hepsimkernels.device import compile_cache
if sys.argv[1] != "none":
    compile_cache.enable(sys.argv[1])
jax.jit(lambda x: jnp.sin(x) + 1.0)(jnp.arange(29.0)).block_until_ready()   # with no directory: JAX decides no cache
compile_cache.enable(sys.argv[2])                      # after the cache was set up on the first directory
with compile_cache.measure() as m:
    jax.jit(lambda x: jnp.cos(x) - 2.0)(jnp.arange(31.0)).block_until_ready()
print(json.dumps({"m": m, "a": compile_cache.contents(sys.argv[1]), "b": compile_cache.contents(sys.argv[2]),
                  "dir": compile_cache.describe()["dir"]}))
"""


@pytest.mark.parametrize("first", ["dir", "none"])
def test_compile_cache_enable_moves_an_initialized_cache(tmp_path, first):
    """A later enable() in one process takes effect: entries go to its directory, whether the cache was first set up
    on another directory or a kernel was compiled before any directory was set."""
    a, b = (tmp_path / "a", tmp_path / "b") if first == "dir" else ("none", tmp_path / "b")
    env = {k: v for k, v in os.environ.items() if k != "JAX_COMPILATION_CACHE_DIR"}
    env["PYTHONPATH"] = str(ROOT)
    r = json.loads(subprocess.run([sys.executable, "-c", MOVE, str(a), str(b)], check=True, env=env,
                                  capture_output=True, text=True).stdout.strip().splitlines()[-1])
    assert r["dir"] == str(b.resolve()) and r["m"]["writes"] >= 1 and r["b"][0] >= 1


AOT = """
import json, sys
import jax, jax.numpy as jnp
from hepsimkernels.device import compile_cache
compile_cache.enable(sys.argv[1])
x = jnp.arange(23.0)                                   # helper arrays before the logged compile
log = []
c = compile_cache.compile_logged(jax.jit(lambda v: jnp.tanh(v) * 4.0 + v.max()).lower(x), log, program="p")
print(json.dumps({"log": log, "y": float(c(x)[5])}))
"""


def test_compile_cache_ahead_of_time_compile_reads_the_cache(tmp_path):
    """jit(f).lower().compile() goes through the persistent cache: a second process reads the first one's executable
    and JAX reports it with the hit event compile_logged counts (a guard against a renamed event)."""
    env = {k: v for k, v in os.environ.items() if k != "JAX_COMPILATION_CACHE_DIR"}
    env["PYTHONPATH"] = str(ROOT)
    run = lambda: json.loads(subprocess.run([sys.executable, "-c", AOT, str(tmp_path / "cache")], check=True,  # noqa
                                            env=env, capture_output=True, text=True).stdout.strip().splitlines()[-1])
    first, second = run(), run()
    (a,), (b,) = first["log"], second["log"]
    assert a["program"] == "p" and not a["cache_hit"] and a["misses"] >= 1 and a["hits"] == 0
    assert b["cache_hit"] and b["hits"] >= 1 and b["misses"] == 0 and first["y"] == second["y"]


def test_compile_cache_second_process_hits(tmp_path):
    cache = tmp_path / "cache"
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    run = lambda: json.loads(subprocess.run([sys.executable, "-c", PROBE, str(cache)], check=True, env=env,
                                            capture_output=True, text=True).stdout.strip().splitlines()[-1])
    first, second = run(), run()
    assert first["path"] == str(cache.resolve()) and any(cache.iterdir())
    assert not first["hit"] and second["hit"] and first["y"] == second["y"]


LANES_ALONE = """
import json
from typing import NamedTuple
import jax, jax.numpy as jnp, numpy as np
from hepsimkernels.device import lanes
x64 = bool(jax.config.jax_enable_x64)


class S(NamedTuple):
    steps: jnp.ndarray
    t: jnp.ndarray
    live: jnp.ndarray


@jax.jit
def step(key, s):
    steps = jnp.where(s.live, s.steps + 1, s.steps)
    return S(steps, s.t, s.live & (steps < s.t))


def live(s):
    return s.live


def kill(s, pad):
    return s._replace(live=s.live & ~pad)


t = np.random.default_rng(1).integers(1, 9, 40)
ok = []
for on in (False, True):
    jax.config.update("jax_enable_x64", on)
    st = S(jnp.zeros(40, jnp.int32), jnp.asarray(t, jnp.int32), jnp.ones(40, bool))
    out, _ = lanes.run_resident(step, st, live, kill, jax.random.key(0), min_bucket=4, pool=16, warm_ladder=True)
    ok.append(np.asarray(out.steps).tolist() == t.tolist())
print(json.dumps({"x64_at_import": x64, "ok": ok, "warmed": len(lanes._WARMED)}))
"""


def test_lanes_alone_follow_the_callers_x64_and_warm_per_state():
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, "-c", LANES_ALONE], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out == {"x64_at_import": False, "ok": [True, True], "warmed": 2}


FLOAT32 = """
import json
import jax, jax.numpy as jnp, numpy as np
from hepsimkernels.device import rng, lanes, sums
d = rng.DeviceRandom(1)
u = d.random(4)
keys = jax.random.split(jax.random.key(3), 50)
mean = jnp.asarray(np.linspace(0.0, 40.0, 50), jnp.float32)
ok = True
if rng.poisson_parts() is not None:
    ref = jax.vmap(lambda k, m: jax.random.poisson(k, m, dtype=jnp.int64))(keys, mean)
    ok = bool((rng.poisson_chunks(keys, mean, 8) == ref).all())
print(json.dumps({"u": str(u.dtype), "poisson": ok, "x64": bool(jax.config.jax_enable_x64),
                  "q": str(sums.quantize(jnp.ones(2, jnp.float32), 8).dtype)}))
"""


def test_float32_mode():
    env = {**os.environ, "PYTHONPATH": str(ROOT), "HEPSIMK_DEVICE_FLOAT": "float32"}
    r = subprocess.run([sys.executable, "-c", FLOAT32], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out == {"u": "float32", "poisson": True, "x64": True, "q": "int64"}
