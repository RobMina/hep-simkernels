"""hepsimkernels.device.shapes, capacity and budget (host-side, no JAX): padded sizes equal the floating-point forms
they replace, capacity files size and record, memory budgets and whole-group batches."""
import json

import numpy as np
import pytest

from hepsimkernels.device import budget, capacity, shapes


def _float_bucket(n, lo=1):
    """The floating-point form most callers used: max(lo, 1 << ceil(log2(max(n, 1))))."""
    return max(lo, 1 << int(np.ceil(np.log2(max(n, 1)))))


def _growth_bucket(n, lo, growth, hi=None):
    """Geometric tiers as written before the move (integer n)."""
    n = max(int(n), 1)
    b = max(lo, 1 << (n - 1).bit_length())
    if growth == 2:
        return b
    t = lo
    while t < n:
        t *= growth
    if hi is not None:
        t = min(t, max(b, 1 << (max(int(hi), 1) - 1).bit_length()))
    return t


@pytest.mark.parametrize("lo", [1, 16, 64, 1024, 4096])
def test_bucket_equals_float_form_small(lo):
    for n in range(-3, 1 << 14):
        assert shapes.bucket(n, lo) == _float_bucket(n, lo), n


def test_bucket_equals_float_form_near_powers_of_two():
    for k in range(1, 46):
        for n in (2 ** k - 1, 2 ** k, 2 ** k + 1):
            assert shapes.bucket(n) == _float_bucket(n) == shapes.pow2(n), n
            assert shapes.bucket(np.int64(n)) == shapes.bucket(n)


def test_bucket_of_reals_rounds_up():
    for x in (0.2, 1.0, 1.5, 3.5, 4.0, 4.5, 1023.9, 1024.0, 1024.1):
        assert shapes.bucket(x) == _float_bucket(x), x
    assert shapes.bucket(np.float64(4.5)) == 8


@pytest.mark.parametrize("growth", [2, 4, 8])
@pytest.mark.parametrize("hi", [None, 100, 5000])
def test_growth_tiers(growth, hi):
    for n in range(0, 20000, 7):
        assert shapes.bucket(n, 64, growth, hi) == _growth_bucket(n, 64, growth, hi), n
        assert shapes.bucket(n, 64, growth, hi) >= max(n, 1)


def test_buckets_array_and_tier_and_pad():
    x = np.array([0, 1, 2, 3, 5, 1024, 1025])
    np.testing.assert_array_equal(shapes.buckets(x), [1, 1, 2, 4, 8, 1024, 2048])
    np.testing.assert_array_equal(shapes.buckets(x, lo=4), [4, 4, 4, 4, 8, 1024, 2048])
    assert shapes.buckets(x).dtype == np.int64
    total = 64
    assert [shapes.tier(n, total) for n in (0, 16, 17, 32, 33, 64)] == [16, 16, 32, 32, 64, 64]
    assert shapes.tier(0, 2) == 1
    p = shapes.pad_rows(np.ones((2, 3)), 4, -1)
    assert p.shape == (4, 3) and (p[2:] == -1).all() and (p[:2] == 1).all()


class Caps(capacity.Capacities):
    FORMAT = "toy-capacities-1"
    SCALARS = ("rows", "samples")
    KEYED = ("per_q",)


def test_capacities_size_overflow_and_record(tmp_path):
    c = Caps({"format": Caps.FORMAT, "rows": 100, "per_q": {"4": 10}})
    assert c.size("rows", 50, 64) == 100 and c.size("rows", 101, 128) == 128
    assert c.size("samples", 7, 8) == 8                       # no capacity: the bucket
    assert c.size("per_q", 9, 16, q=4) == 10 and c.size("per_q", 3, 4, q=8) == 4
    assert c.cap("per_q", 4) == 10 and c.cap("per_q", 8) is None and c.cap("rows") == 100
    c.overflowed("samples", 2)
    assert c.report()["overflow"] == {"rows": 1, "samples": 2}
    assert c.usage == {}                                       # a file given and record off
    r = Caps(record=True)
    assert r.record and Caps().record
    r.size("rows", 5, 8)
    r.size("rows", 3, 4)
    r.size("per_q", 9, 16, q=4)
    assert r.report()["usage"] == {"per_q/4": 9, "rows": 5}
    with pytest.raises(ValueError, match="format"):
        Caps({"format": "other"})
    with pytest.raises(ValueError, match="unknown"):
        Caps({"format": Caps.FORMAT, "bogus": 1})
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"format": Caps.FORMAT, "rows": 3}))
    assert Caps.load(path).cap("rows") == 3


def test_derive():
    usage = {"rows": 100, "samples": 9, "per_q/16": 3, "per_q/4": 10, "fixed": 5}
    out = capacity.derive(usage, 1.25, "census", {"fixed": 7}, format="f", scalars=("rows", "samples", "fixed"),
                          keyed=("per_q",), skip=("fixed",), clamp={"rows": 120}, steps={"samples": 8})
    assert out == {"format": "f", "margin": 1.25, "census": "census", "rows": 120, "samples": 16,
                   "per_q": {"4": 13, "16": 4}, "fixed": 7}
    assert list(out["per_q"]) == ["4", "16"]
    with pytest.raises(ValueError):
        capacity.derive(usage, 0.9, format="f", scalars=())
    assert capacity.grow(10, 1.25) == 13 and capacity.grow(10, 1.25, 8) == 16


class _Dev:
    def __init__(self, limit, used=0):
        self.ms = {"bytes_limit": limit, "bytes_in_use": used}

    def memory_stats(self):
        return self.ms


def test_memory_budget():
    b10 = budget.memory_budget(920, _Dev(7_650_410_496))
    p10 = round(b10 / 0.85)
    assert p10 & (p10 - 1) == 0 and p10 * 920 <= 0.6 * 7_650_410_496
    assert budget.memory_budget(920, _Dev(39_000_000_000)) > b10
    assert budget.memory_budget(920, _Dev(7_650_410_496), reserve=4_000_000_000) < b10
    assert budget.memory_budget(920, _Dev(1)) == int(0.85 * (1 << 18))
    assert budget.memory_budget(1, _Dev(1 << 40)) == int(0.85 * (1 << 24))
    assert budget.memory_budget(920, type("Cpu", (), {"memory_stats": lambda self: None})()) is None
    assert budget.memory_budget(920, object()) is None


def test_batch_bounds():
    ev = np.repeat(np.arange(10), [3, 1, 4, 2, 2, 5, 1, 1, 3, 2])
    est = np.ones(len(ev)) * 10.0
    b = budget.batch_bounds(ev, est, budget=60, max_items=10000)
    assert b[0][0] == 0 and b[-1][1] == len(ev)
    assert all(b1 == a2 for (_, b1), (a2, _) in zip(b[:-1], b[1:]))
    starts = set(np.flatnonzero(np.r_[True, ev[1:] != ev[:-1]]).tolist()) | {len(ev)}
    assert all(a in starts and c in starts for a, c in b)
    for a, c in b:
        assert est[a:c].sum() <= 60 or len(np.unique(ev[a:c])) == 1
    ev = np.repeat(np.arange(4), [2, 50, 2, 2])
    est = np.ones(len(ev))
    assert (2, 52) in budget.batch_bounds(ev, est, budget=10)
    assert budget.batch_bounds(ev, est) == [(0, len(ev))]
    assert budget.batch_bounds(ev, est, budget=1e9, max_items=4) == [(0, 2), (2, 52), (52, 56)]
    assert budget.batch_bounds(np.zeros(0, int), np.zeros(0)) == [(0, 0)]   # one empty batch, as the copies gave
    assert budget.batch_bounds(np.zeros(0, int), np.zeros(0), budget=5.0) == [(0, 0)]


def test_host_modules_import_without_jax():
    """shapes, capacity, compile_cache, budget, hoist, csr and rng import without loading JAX (host-only users and
    environments without JAX); JAX loads on first use."""
    import subprocess
    import sys
    from pathlib import Path
    code = ("import sys\nfrom hepsimkernels.device import shapes, capacity, compile_cache, budget, hoist, csr, rng\n"
            "print('jax' in sys.modules)")
    root = Path(__file__).resolve().parent.parent
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
                       env={"PATH": "", "PYTHONPATH": str(root), "HEPSIMK_DEVICE_FLOAT": "float32"})
    assert r.returncode == 0 and r.stdout.split() == ["False"], (r.stdout, r.stderr)
