"""cylinders (finite-cylinder crossing, exact chords per coaxial layer, containment, axis distance) in NumPy and JAX,
and crossings_jax.topk (device-resident nearest box crossings) against crossings.crossings."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hepsimkernels import crossings as CX, cylinders as CY                 # noqa: E402

RADII = np.array([0.0, 0.025, 2.47, 2.5, 2.52])       # wire, gas, wall layers of a straw-like tube


def tubes(n, seed):
    rng = np.random.default_rng(seed)
    c = rng.uniform(-50, 50, (n, 3))
    a = rng.normal(size=(n, 3)); a /= np.linalg.norm(a, axis=1)[:, None]               # noqa: E702
    a[:3] = np.eye(3)
    h = rng.uniform(5, 60, n)
    return c, a, h


def rays(n, seed, near=None):
    rng = np.random.default_rng(seed)
    o = rng.uniform(-200, 200, (n, 3))
    tgt = rng.uniform(-60, 60, (n, 3)) if near is None else near + rng.normal(0, 3.0, (n, 3))
    d = tgt - o
    d /= np.linalg.norm(d, axis=1)[:, None]
    return o, d


def brute(o, d, c, a, h, r, smax=600.0, n=600001):
    s = np.linspace(0, smax, n)
    x = o + s[:, None] * d
    return CY.contains(x, c, a, h, r).sum() * (s[1] - s[0])


def test_line_cylinder_against_sampling():
    c, a, h = tubes(8, 1)
    for k in range(8):
        o, d = rays(1, 10 + k, near=c[k])
        s_in, s_out, hit = CY.line_cylinder(o[0], d[0], c[k], a[k], h[k], 4.0)
        L = (s_out - s_in) if hit else 0.0
        assert abs(L - brute(o[0], d[0], c[k], a[k], h[k], 4.0)) < 0.01, k


def test_line_cylinder_parallel_and_perpendicular():
    c, a, h, r = np.zeros(3), np.array([0.0, 0.0, 1.0]), 10.0, 2.0
    s_in, s_out, hit = CY.line_cylinder(np.array([1.0, 0.0, -50.0]), a, c, a, h, r)       # along the axis, inside r
    assert hit and s_in == 40.0 and s_out == 60.0
    assert not CY.line_cylinder(np.array([3.0, 0.0, -50.0]), a, c, a, h, r)[2]          # along the axis, outside r
    s_in, s_out, hit = CY.line_cylinder(np.array([-10.0, 0.0, 5.0]), np.array([1.0, 0.0, 0.0]), c, a, h, r)
    assert hit and np.isclose(s_in, 8.0) and np.isclose(s_out, 12.0)
    assert not CY.line_cylinder(np.array([-10.0, 0.0, 11.0]), np.array([1.0, 0.0, 0.0]), c, a, h, r)[2]


def test_chord_layers_sum_and_outer():
    c, a, h = tubes(400, 2)
    o, d = rays(400, 3, near=c)
    x0, x1 = o, o + 400.0 * d
    L = CY.chord_layers(x0, x1, c, a, h, RADII)
    s_in, s_out, hit = CY.line_cylinder(o, d, c, a, h, RADII[-1])
    outer = np.where(hit, np.minimum(s_out, 400.0) - s_in, 0.0)
    assert hit.sum() > 50
    assert np.allclose(L.sum(-1), np.maximum(outer, 0.0), atol=1e-9)
    inner = CY.line_cylinder(o, d, c, a, h, RADII[2])
    gas_wire = np.where(inner[2], np.minimum(inner[1], 400.0) - inner[0], 0.0)
    assert np.allclose(L[:, :2].sum(-1), np.maximum(gas_wire, 0.0), atol=1e-9)


def test_contains_and_axis_distance():
    c, a, h = np.zeros(3), np.array([1.0, 0.0, 0.0]), 5.0
    x = np.array([[4.0, 1.0, 0.0], [6.0, 0.0, 0.0], [0.0, 3.0, 0.0], [8.0, 0.0, 4.0]])
    assert CY.contains(x, c, a, h, 2.0).tolist() == [True, False, False, False]
    assert np.allclose(CY.axis_distance(x, c, a, h), [1.0, 1.0, 3.0, 5.0])


def test_jax_twins_float64():
    jnp = pytest.importorskip("jax.numpy")
    import jax
    jax.config.update("jax_enable_x64", True)
    c, a, h = tubes(500, 4)
    o, d = rays(500, 5, near=c)
    ref = CY.line_cylinder(o, d, c, a, h, 2.5)
    got = jax.jit(lambda *x: CY.line_cylinder(*x, xp=jnp))(o, d, c, a, h, 2.5)
    assert np.array_equal(np.asarray(got[2]), ref[2])
    for g, r in zip(got[:2], ref[:2]):
        fin = np.isfinite(r)
        assert np.array_equal(np.isfinite(np.asarray(g)), fin) and np.allclose(np.asarray(g)[fin], r[fin], rtol=1e-12)
    ref = CY.chord_layers(o, o + 300.0 * d, c, a, h, RADII)
    got = jax.jit(lambda *x: CY.chord_layers(*x, xp=jnp))(o, o + 300.0 * d, c, a, h, RADII)
    # a chord grazing a layer radius takes sqrt of a near-zero discriminant: XLA's multiply-add contraction moves it by
    # ~sqrt(eps) relative (a few 1e-7 mm here); everywhere else the twins agree to rounding
    diff = np.abs(np.asarray(got) - ref)
    assert diff.max() < 1e-5 and np.median(diff[ref > 0]) < 1e-12, (diff.max(), np.median(diff[ref > 0]))
    x = o + 100.0 * d
    assert np.array_equal(np.asarray(CY.contains(x, c, a, h, 2.5, xp=jnp)), CY.contains(x, c, a, h, 2.5))


def test_jax_float32_inputs_stay_float32():
    """Float64 NumPy cylinder parameters (and Python floats) do not promote float32 JAX line points."""
    jnp = pytest.importorskip("jax.numpy")
    import jax
    jax.config.update("jax_enable_x64", True)
    c, a, h = tubes(50, 4)
    o, d = rays(50, 5, near=c)
    o32, d32 = jnp.asarray(o, jnp.float32), jnp.asarray(d, jnp.float32)
    assert all(x.dtype == jnp.float32 for x in CY.line_cylinder(o32, d32, c, a, h, 2.5, xp=jnp)[:2])
    assert CY.chord_layers(o32, o32 + 300.0 * d32, c, a, h, RADII, xp=jnp).dtype == jnp.float32
    assert CY.axis_distance(o32, c, a, h, xp=jnp).dtype == jnp.float32


def test_topk_against_host_crossings():
    pytest.importorskip("jax")
    from hepsimkernels import crossings_jax as CJ
    rng = np.random.default_rng(6)
    lo = rng.uniform(-100, 90, (40, 3)); hi = lo + rng.uniform(1, 20, (40, 3))           # noqa: E702
    o, d = rays(600, 7)
    host = CX.crossings(o, d, lo, hi, backend="numpy")
    res = CJ.topk(o, d, lo, hi, capacity=40)
    assert not bool(res.overflow)
    box, entry, valid = np.asarray(res.box), np.asarray(res.entry), np.asarray(res.valid)
    assert valid.sum() == len(host)
    for t in range(600):
        rows = host[host[:, 0] == t]
        rows = rows[np.lexsort((rows[:, 1], rows[:, 2]))]
        k = valid[t].sum()
        assert np.array_equal(box[t, :k], rows[:, 1].astype(int)) and np.array_equal(entry[t, :k], rows[:, 2])
        assert np.all(np.diff(entry[t, :k]) >= 0)
    most = int(np.bincount(host[:, 0].astype(int)).max())
    assert most > 1 and bool(CJ.topk(o, d, lo, hi, capacity=most - 1).overflow)
    assert not bool(CJ.topk(o, d, lo, hi, capacity=most).overflow)
    act = np.arange(600) % 2 == 0
    assert not np.asarray(CJ.topk(o, d, lo, hi, capacity=40, active=act).valid)[~act].any()


FLOAT32_CHECK = r'''
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import jax, jax.numpy as jnp
from hepsimkernels import precision as dprec, crossings as CX, crossings_jax as CJ, cylinders as CY
from test_cylinders import tubes, rays, RADII
assert dprec.SINGLE
c, a, h = tubes(500, 4)
o, d = rays(500, 5, near=c)
f = dprec.jit(lambda *x: CY.chord_layers(*x, xp=jnp))
got = np.asarray(f(o, o + 300.0 * d, c, a, h, RADII))
assert got.dtype == np.float32
ref = CY.chord_layers(o, o + 300.0 * d, c, a, h, RADII)
assert np.abs(got.sum(-1) - ref.sum(-1)).max() < 0.05, np.abs(got.sum(-1) - ref.sum(-1)).max()
# per layer, chords starting within ~10 mm of the straw (the float32 cancellation in C0 - r^2 grows with |w|^2)
rng = np.random.default_rng(8)
x0 = c + rng.normal(0, 6.0, (500, 3))
x1 = c + rng.normal(0, 1.5, (500, 3)) + 3.0 * (c - x0)
got = np.asarray(f(x0, x1, c, a, h, RADII))
ref = CY.chord_layers(x0, x1, c, a, h, RADII)
diff = np.abs(got - ref)
assert (ref > 0).sum() > 300
assert diff.max() < 2e-2 and np.median(diff[ref > 0]) < 1e-4, (diff.max(), np.median(diff[ref > 0]))
rng = np.random.default_rng(6)
lo = rng.uniform(-100, 90, (40, 3)); hi = lo + rng.uniform(1, 20, (40, 3))
o, d = rays(600, 7)
res = CJ.topk(o, d, lo, hi, capacity=40)
assert np.asarray(res.entry).dtype == np.float32
host = CX.crossings(o, d, lo, hi, backend="numpy")
assert abs(int(np.asarray(res.valid).sum()) - len(host)) <= 2
e = np.where(np.asarray(res.valid), np.asarray(res.entry), np.inf)
assert np.all(e[:, 1:] >= e[:, :-1])                       # nearest entry first, padding last
print("ok")
'''


def test_device_float32():
    pytest.importorskip("jax")
    env = dict(os.environ, HEPSIMK_DEVICE_FLOAT="float32", PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "tests")]))
    out = subprocess.run([sys.executable, "-c", FLOAT32_CHECK, str(ROOT / "tests")], env=env, capture_output=True,
                         text=True, timeout=900)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr[-3000:]
