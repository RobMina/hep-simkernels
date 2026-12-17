"""cosmicmu (cosmic-ray muons from a plane, a cylinder side or a half-sphere, the EcoMug method): the flux, the keyed
draws, the sampling bound, batch and padding independence, NumPy-JAX parity, geometry, rates against closed forms and
distributions against quadratures of the paper's equations that do not use the generator's tables."""
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hepsimkernels import cosmicmu as CM                     # noqa: E402
from hepsimkernels.device import rng as RNG                 # noqa: E402

SHAPES = {
    "plane": CM.Plane((4.0, 3.0), (1.0, -2.0, 5.0)),
    "cylinder": CM.Cylinder(2.0, 6.0, (0.5, 0.5, 3.0)),
    "hsphere": CM.HalfSphere(3.0, (-1.0, 2.0, 0.5)),
}


def gaisser(p, theta, xp):
    """A Gaisser-like custom flux (as the paper's example code 7)."""
    c = xp.cos(theta)
    return 0.14 * xp.power(p, -2.7) * (1.0 / (1.0 + 1.1 * p * c / 115.0) + 0.054 / (1.0 + 1.1 * p * c / 850.0))


def test_default_flux_formula():
    for p, th in [(0.05, 0.0), (1.0, 0.3), (10.0, 1.0), (67.0, 0.7), (500.0, 1.4)]:
        n = max(0.1, 2.856 - 0.655 * math.log(p))
        want = 1600.0 * (p + 2.68) ** -3.175 * p ** 0.279 * math.cos(th) ** n
        assert math.isclose(float(CM.default_flux(np.float64(p), np.float64(th))), want, rel_tol=1e-14)
    assert float(CM.default_flux(np.float64(3.0), np.float64(math.pi / 2))) < 1e-30      # cos(pi/2) rounds to 6e-17
    assert float(CM.default_flux(np.float64(3.0), np.float64(1.6))) == 0.0                # below the horizon


def test_draws_are_splitmix_streams():
    """draw(state, c) is output c of SplitMix64 from state; the 24-bit and 53-bit fields are uniform and the float32
    fields of one draw uncorrelated."""
    state = CM.stream_state(CM.particle_keys(7, np.arange(200_000)))
    for c in (0, 1, 9, 1000):
        want = RNG.splitmix64(state + np.uint64((c * int(RNG.GOLDEN)) % (1 << 64)))
        assert np.array_equal(CM.draw(state, c), want)
        assert np.array_equal(CM.draw(state, np.int64(c)), want)
    h = CM.draw(state, 3)
    us = [CM._u24(h, 40, np), CM._u24(h, 16, np), CM._u53(h, np)]
    assert us[0].dtype == np.float32 and us[2].dtype == np.float64
    for u in us:
        assert 0 < u.min() and u.max() < 1
        ok, chi2, k = _chi2_ok(np.histogram(u, np.linspace(0, 1, 101))[0], np.full(100, u.size / 100))
        assert ok, (chi2, k)
    assert abs(np.corrcoef(us[0], us[1])[0, 1]) < 5 / math.sqrt(us[0].size)


@pytest.mark.parametrize("bits,frac_bits", [(4, 31), (10, 30), (17, 23)])
def test_alias_table_is_exact(bits, frac_bits):
    """The table's slots give each cell exactly m units, and m is at least the cell's share except for one unit off
    the largest cells."""
    r = np.random.default_rng(bits)
    n = (1 << bits) - 3
    q = r.random(n) ** 8
    q[::7] = 0.0
    q[5] = 1e-15
    q /= q.sum()
    thr, alias, m = CM._alias_table(q, bits, frac_bits)
    S, T = 1 << frac_bits, 1 << (bits + frac_bits)
    assert m.sum() == T and np.all((thr >= 0) & (thr <= S))
    got = np.bincount(np.arange(1 << bits), weights=thr, minlength=1 << bits) + \
        np.bincount(alias, weights=S - thr, minlength=1 << bits)
    assert np.array_equal(got[:n].astype(np.int64), m) and np.all(got[n:] == 0)
    assert np.all(m[q == 0] == 0) and np.all(m >= np.ceil(q * T) - 1) and m[5] >= 1


def test_default_density_is_eq2():
    for name, shape in SHAPES.items():
        g = CM.Generator(shape)
        x = np.linspace(math.log(0.01), math.log(1000.0), 57)[:, None]
        t = np.linspace(0.0, math.pi / 2 - 1e-6, 41)[None, :]
        p = np.exp(x)
        want = CM.default_flux(p, t) * p * np.sin(t) * shape.weight(t, np)
        assert np.allclose(g.density(x, t), want, rtol=1e-12, atol=0)
        assert g.efficiency > 0.95, (name, g.efficiency)


@pytest.mark.parametrize("name", list(SHAPES))
@pytest.mark.parametrize("ranges", [{}, {"p_range": (5.0, 80.0), "theta_range": (0.2, 1.2)},
                                    {"p_range": (0.1, 3.0), "theta_range": (1.0, 1.5707963267948966)}])
def test_bound_covers_density(name, ranges):
    g = CM.Generator(SHAPES[name], **ranges)
    assert g.check_envelope(400_000, seed=3) < 1.0
    assert g.efficiency > 0.8


def test_bound_covers_custom_flux():
    for shape in SHAPES.values():
        g = CM.Generator(shape, flux=gaisser, p_range=(1.0, 1000.0))
        assert g.check_envelope(400_000, seed=4) < 1.0


@pytest.mark.parametrize("name", list(SHAPES))
def test_rate_closed_forms(name):
    """J = 1 over p in [1, 2]: rate = area dphi int sin(theta) A(theta) / area dtheta."""
    shape = SHAPES[name]
    g = CM.Generator(shape, p_range=(1.0, 2.0), flux=lambda p, t, xp: xp.ones_like(p * t), unit=0.5)
    ang = {"plane": 0.5, "cylinder": math.pi / 4, "hsphere": 0.75}[name]
    assert math.isclose(g.rate(), shape.area() * 0.25 * 2 * math.pi * ang, rel_tol=1e-9)
    g = CM.Generator(shape, p_range=(1.0, 2.0), theta_range=(0.0, 1.0), phi_range=(0.5, 2.0),
                     flux=lambda p, t, xp: xp.cos(t) ** 2 + 0 * p)
    plane = (1 - math.cos(1.0) ** 4) / 4
    cyl = 0.0
    for t, w in zip(*np.polynomial.legendre.leggauss(40)):
        th = 0.5 * (t + 1)
        cyl += 0.5 * w * math.cos(th) ** 2 * math.sin(th) ** 2
    hs = 0.5 * ((1 - math.cos(1.0) ** 3) / 3 + plane)
    assert math.isclose(g.rate(), shape.area() * 1.5 * {"plane": plane, "cylinder": cyl, "hsphere": hs}[name],
                        rel_tol=1e-9)
    with pytest.raises(ValueError):
        g.rate(horizontal_rate=129.0)


def test_horizontal_rate_scaling():
    g = CM.Generator(CM.Plane((1.0, 1.0)))
    assert math.isclose(g.rate(horizontal_rate=129.0), 129.0, rel_tol=1e-12)
    g = CM.Generator(CM.Plane((2.0, 1.0)), p_range=(1.0, 1000.0))
    assert math.isclose(g.rate(horizontal_rate=100.0), 100.0 * g.rate() / CM.reference_rate(), rel_tol=1e-12)


@pytest.mark.parametrize("name", list(SHAPES))
def test_subset_and_order_independent(name):
    g = CM.Generator(SHAPES[name])
    keys = CM.particle_keys(11, np.arange(3000))
    full = g.sample(keys)
    perm = np.random.default_rng(1).permutation(3000)[:700]
    part = g.sample(keys[perm])
    for a, b in zip(full, part):
        assert np.array_equal(np.asarray(a)[perm], np.asarray(b))
    assert full.ok.all()


def _jax():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    RNG._jax()
    return jax, jnp


@pytest.mark.parametrize("name", list(SHAPES))
def test_jax_matches_numpy_and_padding(name):
    jax, jnp = _jax()
    g = CM.Generator(SHAPES[name], p_range=(0.5, 1000.0))
    keys = CM.particle_keys(5, np.arange(4000))
    ref = g.sample(keys)
    dev = g.sampler(dtype=np.float64, pending_cap=16)(jnp.asarray(keys))
    pad = g.sampler(dtype=np.float64, first_round=1)(jnp.asarray(CM.particle_keys(5, np.arange(4100))))
    sch = g.sampler(dtype=np.float64, first_round=3, round_attempts=1, pending_cap=7)(jnp.asarray(keys))
    for a, b, c, d in zip(ref, dev, pad, sch):
        a, b, c, d = np.asarray(a), np.asarray(b), np.asarray(c)[:4000], np.asarray(d)
        if a.dtype.kind == "f":
            assert all(np.allclose(a, v, rtol=1e-12, atol=1e-12) for v in (b, c, d))
        else:
            assert all(np.array_equal(a, v) for v in (b, c, d))


def test_float32_host_matches_device_schedules():
    """float32 on NumPy and on JAX with two schedules: the same accepted attempts, so equal up to float32 rounding."""
    jax, jnp = _jax()
    g = CM.Generator(SHAPES["hsphere"])
    keys = CM.particle_keys(8, np.arange(5000))
    ref = g.sample(keys, dtype=np.float32)
    a = g.sampler(dtype=np.float32, first_round=1, pending_cap=32)(jnp.asarray(keys))
    b = g.sampler(dtype=np.float32, first_round=2)(jnp.asarray(keys))
    for m in (a, b):
        assert np.array_equal(np.asarray(m.charge), ref.charge)
        same = np.isclose(np.asarray(m.p), ref.p, rtol=1e-5) & np.isclose(np.asarray(m.theta), ref.theta, atol=1e-5)
        assert same.mean() > 0.999                                 # a float32 acceptance at the edge may differ
        assert np.allclose(np.asarray(m.phi), ref.phi, atol=1e-5)  # finishing draws: no acceptance involved
        assert np.allclose(np.asarray(m.position)[same], ref.position[same], atol=1e-4)


def test_not_accepted_matches_host():
    """max_attempts = 1 leaves about 3% of muons unaccepted: ok, p and theta agree between host and device schedules."""
    jax, jnp = _jax()
    g = CM.Generator(SHAPES["plane"])
    keys = CM.particle_keys(12, np.arange(20000))
    ref = g.sample(keys, max_attempts=1)
    assert 0 < (~ref.ok).sum() < 0.1 * len(keys)
    assert np.all(ref.p[~ref.ok] == 1.0) and np.all(ref.theta[~ref.ok] == 0.0)
    for kw in ({}, {"first_round": 3}, {"pending_cap": 8}):
        dev = g.sampler(dtype=np.float64, max_attempts=1, **kw)(jnp.asarray(keys))
        assert np.array_equal(np.asarray(dev.ok), ref.ok)
        assert np.allclose(np.asarray(dev.p), ref.p, rtol=1e-12) and np.allclose(np.asarray(dev.theta), ref.theta)


def test_zero_margin_builds():
    g = CM.Generator(SHAPES["cylinder"], margin=0.0)
    assert g.check_envelope(200_000, seed=5) <= 1.0 and g.efficiency > 0.95


def test_plane_and_cylinder_points():
    """Plane: x, y uniform. Cylinder: height uniform; the point's azimuth relative to phi, psi, has density cos(psi)/2
    on [-pi/2, pi/2] (eq. 8)."""
    n = 200_000
    sh = SHAPES["plane"]
    m = CM.Generator(sh).sample(CM.particle_keys(13, np.arange(n)))
    for k, L in ((0, sh.size[0]), (1, sh.size[1])):
        u = (m.position[:, k] - sh.center[k]) / L + 0.5
        assert _chi2_ok(np.histogram(u, np.linspace(0, 1, 41))[0], np.full(40, n / 40))[0]
    sh = SHAPES["cylinder"]
    m = CM.Generator(sh).sample(CM.particle_keys(14, np.arange(n)))
    pos = m.position - np.asarray(sh.center)
    u = pos[:, 2] / sh.height + 0.5
    assert _chi2_ok(np.histogram(u, np.linspace(0, 1, 41))[0], np.full(40, n / 40))[0]
    psi = np.angle(np.exp(1j * (np.arctan2(pos[:, 1], pos[:, 0]) - m.phi)))
    edges = np.linspace(-math.pi / 2, math.pi / 2, 37)
    expect = 0.5 * np.diff(np.sin(edges)) * n
    ok, chi2, k = _chi2_ok(np.histogram(psi, edges)[0], expect)
    assert ok, (chi2, k)


@pytest.mark.parametrize("name", list(SHAPES))
def test_points_on_surface_and_entering(name):
    shape = SHAPES[name]
    m = CM.Generator(shape).sample(CM.particle_keys(2, np.arange(20000)))
    c = np.asarray(shape.center)
    pos, d = m.position - c, -m.momentum / m.p[:, None]               # d: direction the muon comes from
    assert np.allclose(np.linalg.norm(d, axis=1), 1.0, atol=1e-12)
    assert np.all(d[:, 2] >= 0) and set(np.unique(m.charge)) == {-1, 1}
    if name == "plane":
        assert np.all(np.abs(pos[:, 0]) <= 2.0) and np.all(np.abs(pos[:, 1]) <= 1.5) and np.allclose(pos[:, 2], 0)
    elif name == "cylinder":
        assert np.allclose(np.hypot(pos[:, 0], pos[:, 1]), 2.0) and np.all(np.abs(pos[:, 2]) <= 3.0)
        assert np.all(np.sum(pos[:, :2] * d[:, :2], axis=1) >= -1e-12)
    else:
        assert np.allclose(np.linalg.norm(pos, axis=1), 3.0) and np.all(pos[:, 2] >= -1e-9)
        assert np.all(np.sum(pos * d, axis=1) >= -1e-9)


def _chi2_ok(counts, expect):
    """Pearson chi2 per degree of freedom within 5 sigma of 1."""
    keep = expect > 20
    k = keep.sum()
    chi2 = np.sum((counts[keep] - expect[keep]) ** 2 / expect[keep])
    return abs(chi2 - (k - 1)) < 5 * math.sqrt(2 * (k - 1)), chi2, k


def _gl(edges, k=32):
    """Gauss-Legendre nodes, weights and bin index for k points in each interval of edges."""
    edges = np.asarray(edges, float)
    t, w = np.polynomial.legendre.leggauss(k)
    half = 0.5 * np.diff(edges)
    x = (edges[:-1, None] + half[:, None] * (t[None, :] + 1)).reshape(-1)
    return x, (half[:, None] * w[None, :]).reshape(-1), np.repeat(np.arange(len(edges) - 1), k)


def _binned(J, idx, nb, axis):
    return np.array([np.take(J, np.nonzero(idx == b)[0], axis=axis).sum() for b in range(nb)])


@pytest.mark.parametrize("name", list(SHAPES))
def test_theta_and_momentum_distributions(name):
    """Histograms of theta and ln p against quadratures of J sin(theta) A(theta) (paper eqs. 5, 8, 11)."""
    shape = SHAPES[name]
    lo, hi = math.log(0.2), math.log(500.0)
    g = CM.Generator(shape, p_range=(0.2, 500.0))
    m = g.sample(CM.particle_keys(9, np.arange(300_000)))
    A = {"plane": np.cos, "cylinder": np.sin, "hsphere": lambda t: 0.5 * (1 + np.cos(t))}[name]

    def table(xe, te):
        xq, wx, ix = _gl(xe)
        tq, wt, it = _gl(te)
        P = np.exp(xq)
        J = CM.default_flux(P[:, None], tq[None, :]) * P[:, None] * (np.sin(tq) * A(tq))[None, :]
        return J * wx[:, None] * wt[None, :], ix, it

    tb = np.linspace(0, math.pi / 2, 46)
    J, _, it = table(np.linspace(lo, hi, 129), tb)
    exp_t = _binned(J.sum(0), it, 45, 0) / J.sum() * len(m.p)
    ok, chi2, k = _chi2_ok(np.histogram(m.theta, tb)[0], exp_t)
    assert ok, ("theta", chi2, k)
    xb = np.linspace(lo, hi, 41)
    J, ix, _ = table(xb, np.linspace(0, math.pi / 2, 65))
    exp_x = _binned(J.sum(1), ix, 40, 0) / J.sum() * len(m.p)
    ok, chi2, k = _chi2_ok(np.histogram(np.log(m.p), xb)[0], exp_x)
    assert ok, ("ln p", chi2, k)
    frac = np.mean(m.charge == 1)
    assert abs(frac - 1.28 / 2.28) < 5 * math.sqrt(0.25 / len(m.p))
    phi_c = np.histogram(m.phi, np.linspace(0, 2 * math.pi, 37))[0]
    assert _chi2_ok(phi_c, np.full(36, len(m.p) / 36))[0]


def test_half_sphere_entry_point_matches_eq11():
    """cos(theta0) of the entry point against eq. 11 integrated over p, theta and phi - phi0 with the position element
    d cos(theta0) dphi0 (the paper's 4D law), so the shadow construction is checked against the paper's form."""
    g = CM.Generator(CM.HalfSphere(1.0), p_range=(1.0, 100.0))
    m = g.sample(CM.particle_keys(4, np.arange(300_000)))
    c0 = m.position[:, 2]
    xq, wx, _ = _gl(np.linspace(0.0, math.log(100.0), 33))
    tq, wt, _ = _gl(np.linspace(0.0, math.pi / 2, 17))
    fq, wf, _ = _gl(np.linspace(-math.pi, math.pi, 33))
    P = np.exp(xq)
    pt = (CM.default_flux(P[:, None], tq[None, :]) * P[:, None] * wx[:, None]).sum(0) * np.sin(tq) * wt   # [theta]
    edges = np.linspace(0, 1, 26)
    cq, wc, ic = _gl(edges, 8)
    s0 = np.sqrt(1 - cq ** 2)
    expect = np.zeros(25)
    for j in range(len(tq)):
        br = s0[:, None] * math.sin(tq[j]) * np.cos(fq)[None, :] + cq[:, None] * math.cos(tq[j])
        expect += _binned(np.maximum(br, 0) @ wf * wc * pt[j], ic, 25, 0)
    expect = expect / expect.sum() * len(c0)
    ok, chi2, k = _chi2_ok(np.histogram(c0, edges)[0], expect)
    assert ok, (chi2, k)


def test_custom_flux_distribution():
    g = CM.Generator(CM.Plane((1.0, 1.0)), flux=gaisser, p_range=(2.0, 200.0), theta_range=(0.0, 1.2))
    m = g.sample(CM.particle_keys(6, np.arange(200_000)))
    xb = np.linspace(math.log(2.0), math.log(200.0), 31)
    xq, wx, ix = _gl(xb)
    tq, wt, _ = _gl(np.linspace(0.0, 1.2, 33))
    P = np.exp(xq)
    J = gaisser(P[:, None], tq[None, :], np) * P[:, None] * (np.sin(tq) * np.cos(tq))[None, :] * wx[:, None] * wt
    exp_x = _binned(J.sum(1), ix, 30, 0) / J.sum() * len(m.p)
    assert _chi2_ok(np.histogram(np.log(m.p), xb)[0], exp_x)[0]


def test_bad_arguments():
    with pytest.raises(ValueError):
        CM.Generator(CM.Plane((1.0, 1.0)), theta_range=(0.0, 2.0))
    with pytest.raises(ValueError):
        CM.Generator(CM.Plane((1.0, 1.0)), flux=lambda p, t, xp: -xp.ones_like(p * t))
    with pytest.raises(TypeError):
        CM.Generator("plane")


FLOAT32_SCRIPT = r"""
import sys, math, numpy as np
sys.path.insert(0, sys.argv[1])
import jax, jax.numpy as jnp
from hepsimkernels import cosmicmu as CM
for shape in (CM.Plane((2.0, 2.0)), CM.Cylinder(1.0, 2.0), CM.HalfSphere(1.0)):
    g = CM.Generator(shape)
    m = g.sampler()(jnp.asarray(CM.particle_keys(1, np.arange(200000))))
    assert m.p.dtype == jnp.float32 and m.position.dtype == jnp.float32, m.p.dtype
    assert bool(m.ok.all())
    ref = g.sample(CM.particle_keys(2, np.arange(200000)))
    for a, b in ((np.asarray(m.theta), ref.theta), (np.log(np.asarray(m.p)), np.log(ref.p))):
        edges = np.quantile(b, np.linspace(0, 1, 21))
        ca, cb = np.histogram(a, edges)[0], np.histogram(b, edges)[0]
        chi2 = np.sum((ca - cb) ** 2 / (ca + cb))
        assert chi2 < 19 + 5 * math.sqrt(38), chi2
print("ok")
"""


def test_float32_device():
    pytest.importorskip("jax")
    env = dict(os.environ, HEPSIMK_DEVICE_FLOAT="float32")
    out = subprocess.run([sys.executable, "-c", FLOAT32_SCRIPT, str(ROOT)], env=env, capture_output=True, text=True,
                         timeout=900)
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr[-3000:]
