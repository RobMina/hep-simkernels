"""Device field transport: field.FieldBank and its twin field_jax.FieldBank, field_jax.grid_field / first_containing,
ehelix_jax (helix, to_plane, rk4, propagate, propagate_to_planes) against ehelix, and the msc_jax kernels against
their NumPy references (exact where the arithmetic is the same, statistical for samplers). float64 here; float32 in a
subprocess below."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
jax = pytest.importorskip("jax")
import jax.numpy as jnp                                                    # noqa: E402

from hepsimkernels import ehelix as H, eloss, field as F, materials as M, transport as T   # noqa: E402
from hepsimkernels import ehelix_jax as HJ, field_jax as FJ, msc_jax as MJ, transport_jax as TJ   # noqa: E402

jax.config.update("jax_enable_x64", True)


def solenoid_grid(lo, d, n, b0=1.0, grad=-2e-4, seed=0):
    """A smooth solenoid-like field on a grid: B_z = b0 + grad z, B_r = -grad r / 2 (div B = 0), plus small noise so
    the interpolation is not exact."""
    lo, d, n = np.asarray(lo, float), np.asarray(d, float), np.asarray(n)
    ax = [lo[k] + d[k] * np.arange(n[k]) for k in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    g = np.stack([-grad * X / 2, -grad * Y / 2, b0 + grad * Z], -1)
    return g + 1e-3 * np.random.default_rng(seed).normal(size=g.shape)


MAPS = [  # (lo, spacing, n, grid, reflect_y): an inner map, a y-reflected map over it, and a coarse outer map
    ([-200.0, -200.0, -500.0], [20.0, 20.0, 25.0], [21, 21, 41], solenoid_grid([-200, -200, -500], [20, 20, 25], [21, 21, 41], 1.0), False),
    ([-400.0, 0.0, -800.0], [40.0, 40.0, 50.0], [21, 11, 33], solenoid_grid([-400, 0, -800], [40, 40, 50], [21, 11, 33], 0.8, seed=1), True),
    ([-1000.0, -1000.0, -2000.0], [100.0, 100.0, 100.0], [21, 21, 41], solenoid_grid([-1000, -1000, -2000], [100, 100, 100], [21, 21, 41], 0.5, seed=2), False),
]


def _points(n, rng, scale=(1100.0, 1100.0, 2100.0)):
    return rng.uniform(-1, 1, (n, 3)) * np.asarray(scale)


def _tracks(n, rng):
    u = rng.normal(size=(n, 3))
    u[:, 2] = np.abs(u[:, 2]) + 0.3
    return rng.normal(size=(n, 3)) * 30, u / np.linalg.norm(u, axis=1, keepdims=True)


# --------------------------------------------------------------------------------------------- field banks

def test_bank_device_twin_matches_numpy():
    bank = F.FieldBank(MAPS, scale=0.95)
    dev = bank.device()
    rng = np.random.default_rng(3)
    x = _points(20000, rng)
    x[:50, 1] = 0.0                                    # on the reflection plane
    x[50:60] = MAPS[0][0]                              # map corners and closed upper faces
    x[60:70] = np.asarray(MAPS[0][0]) + np.asarray(MAPS[0][1]) * (np.asarray(MAPS[0][2]) - 1)
    b, cov = bank.evaluate(x)
    bj, covj = dev.evaluate(jnp.asarray(x))
    assert np.array_equal(np.asarray(covj), cov)
    assert np.abs(np.asarray(bj) - b).max() < 1e-12
    assert dev.max_field_t <= bank.max_field_t and dev.max_field_t > 0.9 * bank.max_field_t
    assert (~cov).any() and cov.any()
    assert np.all(b[~cov] == 0)


def test_bank_precedence_reflection_and_safety():
    bank = F.FieldBank(MAPS)
    inner = H.grid_field(*MAPS[0][:4])
    rng = np.random.default_rng(4)
    x = rng.uniform(-150, 150, (500, 3))               # inside the first map: the first map wins
    b, cov = bank.evaluate(x)
    assert cov.all() and np.abs(b - inner(x)).max() < 1e-12
    refl = H.grid_field(*MAPS[1][:4])                  # the reflected map: below y = 0 it mirrors, B_y flips
    y = np.c_[rng.uniform(-380, 380, 500), rng.uniform(-390, -210, 500), rng.uniform(-780, -520, 500)]
    b, cov = bank.evaluate(y)
    mirror = refl(y * [1, -1, 1])
    assert cov.all() and np.abs(b - mirror * [1, -1, 1]).max() < 1e-12
    assert np.all(bank.safety(np.array([[5000.0, 0, 0]])) == 0)
    s = bank.safety(np.array([[0.0, 0.0, 0.0]]))[0]
    assert 900 < s <= 1000


def test_grid_field_and_first_containing():
    rng = np.random.default_rng(5)
    x = _points(5000, rng)
    maps = tuple(FJ.grid_map(*m[:4]) for m in MAPS)
    for m, gm in zip(MAPS, maps):
        assert np.abs(np.asarray(FJ.grid_field(gm, jnp.asarray(x))) - H.grid_field(*m[:4])(x)).max() < 1e-12
    got = np.asarray(FJ.first_containing(maps, jnp.asarray(x)))
    ref = np.zeros_like(x)
    todo = np.ones(len(x), bool)
    for m in MAPS:
        lo = np.asarray(m[0]); hi = lo + np.asarray(m[1]) * (np.asarray(m[2]) - 1)
        inside = todo & np.all((x >= lo) & (x < hi), axis=1)
        ref[inside] = H.grid_field(*m[:4])(x[inside])
        todo &= ~inside
    assert np.abs(got - ref).max() < 1e-12
    const = np.asarray(FJ.first_containing((), jnp.asarray(x[:3]), [0, 0, 1.0]))
    assert np.array_equal(const, np.tile([0, 0, 1.0], (3, 1)))


def test_with_grid_reads_the_given_values():
    dev = F.FieldBank(MAPS).device()
    x = jnp.asarray(_points(100, np.random.default_rng(6)))
    f = jax.jit(lambda g, x: dev.with_grid(g).evaluate(x)[0])
    ref = np.asarray(jax.jit(lambda x: dev.evaluate(x)[0])(x))   # both compiled: eager op-by-op may round differently
    assert np.array_equal(np.asarray(f(dev.grid, x)), ref)
    assert np.abs(np.asarray(f(2 * dev.grid, x)) - 2 * ref).max() < 1e-12


# --------------------------------------------------------------------------------------------- helix stepping

def test_helix_and_to_plane_match_numpy():
    rng = np.random.default_rng(7)
    x, u = _tracks(400, rng)
    p = rng.uniform(20, 200, 400)
    B = rng.normal(size=(400, 3)) * [0.2, 0.2, 1.0]
    s = rng.uniform(0, 800, 400)
    xn, un = H.helix(x, u, p, -1.0, B, s)
    xj, uj = HJ.helix(*map(jnp.asarray, (x, u, p)), -1.0, jnp.asarray(B), jnp.asarray(s))
    assert np.abs(np.asarray(xj) - xn).max() < 1e-9 and np.abs(np.asarray(uj) - un).max() < 1e-12
    zp = x[:, 2] + rng.uniform(-50, 400, 400)
    ref = H.to_plane(x, u, p, -1.0, B, zp, 2000.0)
    got = np.asarray(HJ.to_plane(*map(jnp.asarray, (x, u, p)), -1.0, jnp.asarray(B), jnp.asarray(zp),
                                 jnp.full(400, 2000.0)))
    fin = np.isfinite(ref)
    assert np.array_equal(np.isfinite(got), fin) and np.abs(got[fin] - ref[fin]).max() < 1e-7


def test_rk4_matches_numpy_and_its_modes_agree():
    bank = F.FieldBank(MAPS)
    dev = bank.device()
    rng = np.random.default_rng(8)
    x, u = _tracks(1000, rng)
    p = rng.uniform(30, 150, 1000)
    q = np.where(rng.random(1000) < 0.5, -1.0, 1.0)
    h = rng.uniform(1, 20, 1000)
    xn, un = H.rk4(x, u, p, q, bank, h)
    kq = jnp.asarray(H.K * q / p)
    xj, uj, ok = HJ.rk4(dev, jnp.asarray(x), jnp.asarray(u), kq, jnp.asarray(h))
    assert np.asarray(ok).all()
    assert np.abs(np.asarray(xj) - xn).max() < 1e-10 and np.abs(np.asarray(uj) - un).max() < 1e-12
    b0, _ = dev.evaluate(jnp.asarray(x))
    xb, ub, okb = HJ.rk4(dev, jnp.asarray(x), jnp.asarray(u), kq, jnp.asarray(h), b0=b0)
    assert np.array_equal(np.asarray(xb), np.asarray(xj)) and np.array_equal(np.asarray(ub), np.asarray(uj))
    inc, ui, _ = HJ.rk4(dev, jnp.asarray(x), jnp.asarray(u), kq, jnp.asarray(h), b0=b0, relative=True)
    assert np.array_equal(np.asarray(jnp.asarray(x) + inc), np.asarray(xb)) and np.array_equal(np.asarray(ui), np.asarray(ub))
    plain = HJ.rk4(dev, jnp.asarray(x), jnp.asarray(u), kq, jnp.asarray(h))
    callable_field = HJ.rk4(lambda y: dev.evaluate(y)[0], jnp.asarray(x), jnp.asarray(u), kq, jnp.asarray(h))
    assert callable_field[2] is None and np.array_equal(np.asarray(callable_field[0]), np.asarray(plain[0]))
    # a step that leaves every map is not covered
    far = np.tile([0.0, 0.0, 1990.0], (4, 1))
    _, _, okf = HJ.rk4(dev, jnp.asarray(far), jnp.asarray(np.tile([0, 0, 1.0], (4, 1))), kq[:4], jnp.full(4, 50.0))
    assert not np.asarray(okf).any()


def test_rk4_converges_to_the_helix_in_a_uniform_field():
    rng = np.random.default_rng(9)
    x, u = _tracks(50, rng)
    p = np.full(50, 80.0)
    Bv = np.array([0.0, 0.2, 1.0])
    xh, uh = H.helix(x, u, p, 1.0, np.tile(Bv, (50, 1)), 300.0)
    xr, ur = jnp.asarray(x), jnp.asarray(u)
    kq = jnp.full(50, H.K / 80.0)
    for _ in range(60):
        xr, ur, ok = HJ.rk4(Bv, xr, ur, kq, jnp.full(50, 5.0))
    assert ok is None and np.abs(np.asarray(xr) - xh).max() < 1e-4


def test_propagate_matches_numpy():
    bank = F.FieldBank(MAPS)
    rng = np.random.default_rng(10)
    x, u = _tracks(300, rng)
    p = rng.uniform(40, 120, 300)
    xs, us, ss, rs = H.propagate(x, u, p, -1.0, bank, 10.0, 400.0, 3000.0)
    xj, uj, sj, rj = HJ.propagate(bank.device(), jnp.asarray(x), jnp.asarray(u), jnp.asarray(p), -1.0, 10.0, 400.0,
                                  3000.0)
    assert np.array_equal(np.asarray(rj), rs)
    assert np.abs(np.asarray(xj) - xs).max() < 1e-6 and np.abs(np.asarray(sj) - ss).max() < 1e-6
    xc, _, sc, rc = HJ.propagate(np.array([0, 0, 1.0]), jnp.asarray(x), jnp.asarray(u), jnp.asarray(p), -1.0, 10.0,
                                 400.0, 3000.0)
    xn, _, sn, rn = H.propagate(x, u, p, -1.0, np.array([0, 0, 1.0]), 10.0, 400.0, 3000.0)
    assert np.array_equal(np.asarray(rc), rn) and np.abs(np.asarray(xc) - xn).max() < 1e-6


def test_propagate_to_planes_uniform_field():
    # uniform B_z: z is linear in the path, so the crossing of each plane and its radius are known exactly
    rng = np.random.default_rng(11)
    n = 2000
    x = np.c_[rng.normal(0, 20, n), rng.normal(0, 20, n), np.zeros(n)]
    ct = rng.uniform(0.3, 0.9, n)
    ph = rng.uniform(0, 2 * np.pi, n)
    u = np.c_[np.sqrt(1 - ct ** 2) * np.cos(ph), np.sqrt(1 - ct ** 2) * np.sin(ph), ct]
    p = rng.uniform(60, 110, n)
    z = np.array([500.0, 1200.0])
    inner, outer = np.array([300.0, 300.0]), np.array([650.0, 650.0])
    origin = np.zeros((2, 3))
    B = np.array([0.0, 0.0, 1.0])
    speed = np.full(n, 299.792458)
    out = HJ.propagate_to_planes(B, jnp.asarray(x), jnp.asarray(u), jnp.asarray(p), -1.0, z, origin, inner, outer,
                                 jnp.ones(n, bool), step_mm=10.0, path_limit_mm=5000.0, radius_limit_mm=1000.0,
                                 max_steps=600, speed=jnp.asarray(speed), t0=jnp.zeros(n))
    want = np.full(n, -1)
    for d in range(2):
        s = (z[d] - x[:, 2]) / u[:, 2]
        at, _ = H.helix(x, u, p, -1.0, np.tile(B, (n, 1)), s)
        r = np.hypot(at[:, 0], at[:, 1])
        want = np.where((want < 0) & (r >= inner[d]) & (r <= outer[d]) & (s <= 5000.0), d, want)
    got = np.asarray(out["plane"])
    agree = got == want
    assert agree.mean() > 0.999, agree.mean()
    f = np.asarray(out["found"])
    path = (z[np.maximum(got, 0)] - x[:, 2]) / u[:, 2]
    assert np.abs(np.asarray(out["path"])[f] - path[f]).max() < 1e-6
    assert np.abs(np.asarray(out["time"])[f] - path[f] / 299.792458).max() < 1e-8
    assert np.abs(np.asarray(out["position"])[f, 2] - z[got[f]]).max() < 1e-6


# --------------------------------------------------------------------------------------------- msc kernels

def test_highland_and_tail_threshold_match_numpy():
    rng = np.random.default_rng(12)
    p = rng.uniform(10, 5000, 1000)
    xx = 10 ** rng.uniform(-6, 1, 1000)
    for mass in (eloss.MMU, eloss.ME):
        assert np.abs(np.asarray(MJ.highland_theta0(jnp.asarray(p), jnp.asarray(xx), mass))
                      / eloss.highland_theta0(p, xx, mass) - 1).max() < 1e-13
    th0 = eloss.highland_theta0(p, xx)
    chi = th0 ** 2 * 10 ** rng.uniform(-4, 0, 1000)
    assert np.abs(np.asarray(MJ.tail_threshold(jnp.asarray(chi), jnp.asarray(th0))) / T.tail_threshold(chi, th0)
                  - 1).max() < 1e-12
    assert np.allclose(np.asarray(MJ.tail_threshold(jnp.asarray(chi), jnp.asarray(th0), k=3.0)), 3 * th0)
    big = th0 ** 2 * 10 ** rng.uniform(0, 3, 1000)          # many with no crossing (u = 2)
    tb = np.asarray(MJ.tail_threshold(jnp.asarray(big), jnp.asarray(th0)))
    assert np.all(np.isfinite(tb)) and np.abs(tb / T.tail_threshold(big, th0) - 1).max() < 1e-12
    t32 = np.asarray(MJ.tail_threshold(jnp.asarray(big, jnp.float32), jnp.asarray(th0, jnp.float32)))
    assert t32.dtype == np.float32 and np.all(np.isfinite(t32))
    assert np.abs(t32 / T.tail_threshold(big, th0) - 1).max() < 1e-3      # float32 Newton near u = 2
    v = np.asarray(TJ.highland_var_increment(jnp.asarray(p), 0.0, jnp.asarray(xx)))
    assert np.abs(v / T.highland_var_increment(p, 0.0, xx) - 1).max() < 1e-12


def test_poisson_small_is_the_inverse_cdf():
    from math import exp, factorial
    lam = np.array([0.01, 0.1, 0.5, 2.0])
    u = np.linspace(0.0005, 0.9995, 2000)
    L, U = np.meshgrid(lam, u, indexing="ij")
    k, capped = MJ.poisson_small(jnp.asarray(L), jnp.asarray(U), 4)
    k, capped = np.asarray(k), np.asarray(capped)
    for i, l in enumerate(lam):
        cdf = np.cumsum([exp(-l) * l ** j / factorial(j) for j in range(5)])
        want = np.minimum(np.searchsorted(cdf, u, side="left"), 4)
        assert np.array_equal(k[i], want)
        assert np.array_equal(capped[i], u > cdf[4])


def test_kink_core_covariance_and_kink_dir():
    n = 400000
    rng = np.random.default_rng(13)
    V, w1, w2 = np.full(n, 4e-6), np.full(n, 3.0), np.full(n, 12.0)
    z = jnp.asarray(rng.standard_normal((n, 4)))
    dth, dy, a = map(np.asarray, MJ.kink_core(z, jnp.asarray(V), jnp.asarray(w1), jnp.asarray(w2)))
    assert np.allclose(a, 2e-3)
    c = np.cov(dth[:, 0], dy[:, 0])
    assert abs(c[0, 0] / 4e-6 - 1) < 0.01 and abs(c[0, 1] / 12e-6 - 1) < 0.01 and abs(c[1, 1] / 48e-6 - 1) < 0.01
    d = rng.normal(size=(500, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    th = rng.normal(0, 0.05, (500, 2))
    pos = rng.normal(size=(500, 3))
    _, dk = TJ.kick(jnp.asarray(pos), jnp.asarray(d), jnp.asarray(th), jnp.zeros((500, 2)))
    assert np.abs(np.asarray(MJ.kink_dir(jnp.asarray(d), jnp.asarray(th))) - np.asarray(dk)).max() < 1e-15


def test_nuclear_tail_matches_numpy_statistically():
    n = 200000
    rng = np.random.default_rng(14)
    chi = np.full(n, 2e-6)
    thmin = np.full(n, 3e-3)
    thn = np.full(n, 0.05)
    ref = T.single_scatter_tail(rng, chi, thmin, thn)
    keys = jax.random.split(jax.random.PRNGKey(3), n)
    got = np.asarray(MJ.nuclear_tail(keys, jnp.asarray(chi), jnp.asarray(thmin), jnp.asarray(thn)))
    hit_r, hit_g = (np.abs(ref).sum(1) > 0).mean(), (np.abs(got).sum(1) > 0).mean()
    assert abs(hit_g / hit_r - 1) < 0.05, (hit_g, hit_r)
    th_r, th_g = np.hypot(*ref[np.abs(ref).sum(1) > 0].T), np.hypot(*got[np.abs(got).sum(1) > 0].T)
    assert abs(np.median(th_g) / np.median(th_r) - 1) < 0.05


def test_thin_layer_loss_and_width():
    n = 100000
    al = M.ALUMINIUM
    p = jnp.full(n, 300.0)
    u = jnp.tile(jnp.array([0.0, 0.0, 1.0]), (n, 1))
    L = 2.0
    pn, un, stopped = MJ.thin_layer(jax.random.PRNGKey(1), al, eloss.radiation_length_mm(al), p, u, jnp.full(n, L),
                                    jnp.ones(n, bool), n_slices=4, tcut=1.0)
    pn, un = np.asarray(pn), np.asarray(un)
    tk0 = np.sqrt(300.0 ** 2 + eloss.MMU ** 2) - eloss.MMU
    loss = tk0 - (np.sqrt(pn ** 2 + eloss.MMU ** 2) - eloss.MMU)
    mean = eloss.dedx_restricted(al, np.array([300.0]), 1.0)[0] * L
    assert not np.asarray(stopped).any() and abs(loss.mean() / mean - 1) < 0.03
    th0 = eloss.highland_theta0(300.0, L / eloss.radiation_length_mm(al))
    assert abs(np.std(np.arctan2(un[:, 0], un[:, 2])) / th0 - 1) < 0.02
    same_p, same_u, _ = MJ.thin_layer(jax.random.PRNGKey(1), al, eloss.radiation_length_mm(al), p, u, jnp.full(n, L),
                                      jnp.zeros(n, bool))
    assert np.array_equal(np.asarray(same_p), np.asarray(p)) and np.array_equal(np.asarray(same_u), np.asarray(u))


def test_eslab_jax_keeps_its_names():
    from hepsimkernels import eslab_jax as SJ
    assert SJ.helix is HJ.helix and SJ._helix is HJ.helix and SJ.to_plane is HJ.to_plane and SJ.K_FIELD == H.K
    assert SJ._sc is HJ._sc and SJ.SCAN_UNROLL == HJ.SCAN_UNROLL


# --------------------------------------------------------------------------------------------- float32

FLOAT32_CHECK = r'''
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import jax, jax.numpy as jnp
from hepsimkernels import precision as dprec, ehelix as H, field as F, ehelix_jax as HJ, msc_jax as MJ, eloss
from test_field_transport_jax import MAPS, _tracks
assert dprec.SINGLE
bank = F.FieldBank(MAPS)
f64 = bank.device(np.float64)
f32 = bank.device(np.float32)
assert f32.grid.dtype == jnp.float32 and f64.grid.dtype == jnp.float64
rng = np.random.default_rng(1)
x, u = _tracks(2000, rng)
p = rng.uniform(40, 150, 2000)
kq = H.K * -1.0 / p
b32, c32 = f32.evaluate(jnp.asarray(x, jnp.float32))
assert b32.dtype == jnp.float32
b64, c64 = f64.evaluate(jnp.asarray(x))
assert np.array_equal(np.asarray(c32), np.asarray(c64)) and np.abs(np.asarray(b32) - np.asarray(b64)).max() < 1e-5
@jax.jit
def run(x, u, kq):
    for _ in range(40):
        x, u, ok = HJ.rk4(f32, x, u, kq, jnp.full(x.shape[0], 5.0, x.dtype))
    return x, u
x32, u32 = run(jnp.asarray(x, jnp.float32), jnp.asarray(u, jnp.float32), jnp.asarray(kq, jnp.float32))
assert x32.dtype == jnp.float32
xr, ur = jnp.asarray(x), jnp.asarray(u)
for _ in range(40):
    xr, ur, _ = HJ.rk4(f64, xr, ur, jnp.asarray(kq), jnp.full(2000, 5.0))
assert np.abs(np.asarray(x32) - np.asarray(xr)).max() < 0.05, np.abs(np.asarray(x32) - np.asarray(xr)).max()
s32 = HJ.to_plane(jnp.asarray(x, jnp.float32), jnp.asarray(u, jnp.float32), jnp.asarray(p, jnp.float32), -1.0,
                  b32, jnp.asarray(x[:, 2] + 100, jnp.float32), jnp.full(2000, 1000.0, jnp.float32))
assert s32.dtype == jnp.float32
s64 = H.to_plane(x, u, p, -1.0, np.asarray(b64), x[:, 2] + 100, 1000.0)
s32 = np.asarray(s32)
both = np.isfinite(s32) & np.isfinite(s64)
assert (np.isfinite(s32) != np.isfinite(s64)).sum() <= 2 and both.sum() > 100
assert np.abs(s32[both] - s64[both]).max() < 1e-2
th = MJ.highland_theta0(jnp.asarray(p, jnp.float32), jnp.float32(0.01))
assert th.dtype == jnp.float32 and np.abs(np.asarray(th) / eloss.highland_theta0(p, 0.01) - 1).max() < 1e-5
thr = MJ.tail_threshold(jnp.asarray(1e-7 * np.ones(10), jnp.float32), jnp.asarray(1e-3 * np.ones(10), jnp.float32))
assert thr.dtype == jnp.float32 and np.isfinite(np.asarray(thr)).all()
keys = jax.random.split(jax.random.PRNGKey(0), 1000)
t = MJ.nuclear_tail(keys, jnp.full(1000, 2e-6, jnp.float32), jnp.full(1000, 3e-3, jnp.float32), jnp.full(1000, 0.05, jnp.float32))
assert t.dtype == jnp.float32
from hepsimkernels import materials as M
pn, un, st = MJ.thin_layer(jax.random.PRNGKey(1), M.ALUMINIUM, 89.0, jnp.full(100, 300.0, jnp.float32), jnp.tile(jnp.array([0, 0, 1.0], jnp.float32), (100, 1)),
                           jnp.full(100, 2.0, jnp.float32), jnp.ones(100, bool))
assert pn.dtype == jnp.float32 and un.dtype == jnp.float32
pn, un, st = MJ.thin_layer(jax.random.PRNGKey(1), M.ALUMINIUM, np.float64(89.0), jnp.full(100, 300.0, jnp.float32),
                           jnp.tile(jnp.array([0, 0, 1.0], jnp.float32), (100, 1)), np.full(100, 2.0), jnp.ones(100, bool))
assert pn.dtype == jnp.float32 and un.dtype == jnp.float32          # float64 length and x0 do not widen the layer
# the while-loop kernels in float32, fed float64 host p, q and speed (which must not widen the loop carry)
qv = np.where(np.arange(2000) % 2 == 0, -1.0, 1.0)
x32p, u32p, s32p, r32p = HJ.propagate(f32, jnp.asarray(x, jnp.float32), jnp.asarray(u, jnp.float32), p, qv, 10.0,
                                      400.0, 3000.0)
assert x32p.dtype == jnp.float32 and s32p.dtype == jnp.float32
x64p, _, s64p, r64p = HJ.propagate(f64, jnp.asarray(x), jnp.asarray(u), jnp.asarray(p), jnp.asarray(qv), 10.0, 400.0,
                                   3000.0)
both = np.asarray(r32p) & np.asarray(r64p)
assert (np.asarray(r32p) != np.asarray(r64p)).mean() < 1e-2 and both.sum() > 100
assert np.quantile(np.abs(np.asarray(x32p, float)[both] - np.asarray(x64p)[both]), 0.99) < 0.5
z, origin = np.array([200.0, 400.0]), np.zeros((2, 3))
kw = dict(step_mm=10.0, path_limit_mm=3000.0, radius_limit_mm=2000.0, max_steps=400)
o32 = HJ.propagate_to_planes(f32, jnp.asarray(x, jnp.float32), jnp.asarray(u, jnp.float32), p, qv, z, origin,
                             np.zeros(2), np.full(2, 1500.0), jnp.ones(2000, bool), speed=np.full(2000, 299.792458),
                             t0=np.zeros(2000), **kw)
assert o32["position"].dtype == jnp.float32 and o32["time"].dtype == jnp.float32 and o32["path"].dtype == jnp.float32
o64 = HJ.propagate_to_planes(f64, jnp.asarray(x), jnp.asarray(u), jnp.asarray(p), jnp.asarray(qv), z, origin,
                             np.zeros(2), np.full(2, 1500.0), jnp.ones(2000, bool), speed=np.full(2000, 299.792458),
                             t0=np.zeros(2000), **kw)
assert (np.asarray(o32["plane"]) == np.asarray(o64["plane"])).mean() > 0.99 and np.asarray(o64["found"]).sum() > 100
print("ok")
'''


def test_device_float32():
    env = dict(os.environ, HEPSIMK_DEVICE_FLOAT="float32", PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "tests")]))
    out = subprocess.run([sys.executable, "-c", FLOAT32_CHECK, str(ROOT / "tests")], env=env, capture_output=True,
                         text=True, timeout=900)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr[-3000:]
