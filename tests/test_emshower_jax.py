"""Parametric EM shower, JAX twin (emshower_jax) against the NumPy reference (emshower) in float64 and float32
(float32 inputs, and the float32 device mode in a subprocess): profile with every option, points, pieces; and the
gradients of the profile, of points at fixed uniforms and of the pieces against central finite differences
(hepsimlib.testing.gradcheck) in both floats. Synthetic showers only."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp                                                    # noqa: E402

from hepsimlib.testing import gradcheck as GC                              # noqa: E402

from hepsimkernels import emshower as S, emshower_jax as SJ               # noqa: E402

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
DTYPES = [pytest.param(np.float64, id="float64"), pytest.param(np.float32, id="float32")]
EC, Z = 50.0, 6.0
E = np.array([200.0, 2000.0, 20000.0])
PH = np.array([False, True, False])
OPTS = dict(tmax_shift=np.array([0.2, -0.1, 0.4]), head_x0=0.8, core_scale=1.1, tail_scale=0.9, core_frac_scale=0.95)
AXIS = np.array([[0.0, 0.0, 1.0], [0.6, 0.0, 0.8], [0.3, -0.2, 0.6]])
VERTEX = np.array([[0.0, 0.0, 0.0], [10.0, -5.0, 2.0], [1.0, 1.0, 1.0]])


def _ref_profile(containment=0.0, n_long=24):
    return S.shower_profile(E, EC, Z, n_long=n_long, photon=PH, containment=containment, **OPTS)


def _dev_profile(e, containment=0.0, n_long=24):
    return SJ.shower_profile(e, EC, Z, n_long=n_long, photon=PH, containment=containment, **OPTS)


def _uniforms(n, k, seed=5):
    rng = np.random.default_rng(seed)
    return [rng.uniform(1e-4, 1 - 1e-4, (3, n)) for _ in range(k)]


# ---------------------------------------------------------------------------------------------- twin parity

@pytest.mark.parametrize("containment", [0.0, 1e-2])
def test_profile_twin_float64(containment):
    ref = _ref_profile(containment)
    dev = jax.jit(lambda e: _dev_profile(e, containment))(E)
    for name, r, d in zip(ref._fields, ref, dev):
        d = np.asarray(d)
        assert d.dtype == np.float64, name
        np.testing.assert_allclose(d, r, rtol=1e-11, atol=1e-14, err_msg=name)


def test_profile_twin_float32_inputs():
    ref = _ref_profile()
    dev = jax.jit(_dev_profile)(E.astype(np.float32))
    for name, r, d in zip(ref._fields, ref, dev):
        d = np.asarray(d)
        assert d.dtype == np.float32, name
        np.testing.assert_allclose(d, r, rtol=2e-4, atol=2e-6, err_msg=name)


def _away_from_cuts(prof, u, tol):
    """Points whose depth uniform is not within tol of a bin edge's cumulative fraction and whose core uniform is
    not within tol of the bin's core fraction (there float32 may pick the neighbouring bin or component)."""
    cdf = np.concatenate([np.zeros((3, 1)), np.cumsum(prof.dF, -1)], -1)
    cdf = cdf / cdf[:, -1:]
    ok = np.all(np.abs(u[0][..., None] - cdf[:, None, :]) > tol, axis=-1)
    t, _, _ = S.profile_points(prof, *u[:4])
    k = np.clip(np.sum(prof.edges[:, None, :] <= t[..., None], -1) - 1, 0, prof.dF.shape[-1] - 1)
    pc = np.take_along_axis(prof.p_core, k, -1)
    return ok & (np.abs(u[1] - pc) > tol)


@pytest.mark.parametrize("dtype", DTYPES)
def test_points_and_pieces_twin(dtype):
    ref = _ref_profile()
    u = _uniforms(64, 7)
    energy = np.array([30.0, 700.0, 5000.0])
    kw = dict(length=np.array([3.0, 4.0, 5.0]), dedx=2.0, theta0=0.3, iso_frac=0.25, u_iso=u[6], q_max=0.96,
              r_cap=4.0, min_length=1.0, max_length=8.0)
    r_pts = S.profile_points(ref, *u[:4], q_max=0.96, r_cap=4.0)
    r_pc = S.track_length_pieces(ref, energy, VERTEX, AXIS, 36.0, 9.0, u[:6], **kw)

    def dev(e, u, energy, vertex, axis):
        prof = _dev_profile(e)
        pts = SJ.profile_points(prof, *u[:4], q_max=0.96, r_cap=4.0)
        pc = SJ.track_length_pieces(prof, energy, vertex, axis, 36.0, 9.0, u[:6], **dict(kw, u_iso=u[6]))
        return pts, pc

    cast = lambda a: np.asarray(a, dtype)                                                  # noqa: E731
    d_pts, d_pc = jax.jit(dev)(cast(E), [cast(x) for x in u], cast(energy), cast(VERTEX), cast(AXIS))
    if dtype == np.float64:
        ok, rtol, atol = np.ones((3, 64), bool), 1e-11, 1e-11
    else:
        ok, rtol, atol = _away_from_cuts(ref, u, 1e-4), 2e-4, 2e-4
        assert ok.mean() > 0.9
    for name, r, d in zip(("t", "r", "phi"), r_pts, d_pts):
        d = np.asarray(d)
        assert d.dtype == dtype, name
        np.testing.assert_allclose(d[ok], r[ok], rtol=rtol, atol=atol, err_msg=name)
    np.testing.assert_array_equal(np.asarray(d_pc.active), r_pc.active)
    for name in ("start", "end", "energy", "depth"):
        r, d = getattr(r_pc, name), np.asarray(getattr(d_pc, name))
        assert d.dtype == dtype, name
        scale = max(1.0, float(np.max(np.abs(r))))                                     # positions reach 1000s
        np.testing.assert_allclose(d[ok], r[ok], rtol=rtol, atol=atol * scale, err_msg=name)
    np.testing.assert_allclose(np.asarray(d_pc.energy).sum(-1), energy, rtol=10 * rtol)


def test_gammainc_twin():
    a = np.array([0.3, 1.2, 4.0, 15.0])[:, None]
    x = np.linspace(0.01, 50.0, 41)[None, :]
    np.testing.assert_allclose(np.asarray(SJ.gammainc(a, x)), S.gammainc(a, x), rtol=1e-12, atol=1e-15)
    assert np.asarray(SJ.gammainc(a.astype(np.float32), x.astype(np.float32))).dtype == np.float32


FLOAT32 = f"""
import numpy as np
from hepsimkernels import precision as dprec, emshower as S, emshower_jax as SJ
assert dprec.SINGLE
E = np.array([200.0, 2000.0, 20000.0])
PH = np.array([False, True, False])
ref = S.shower_profile(E, {EC}, {Z}, n_long=24, photon=PH, head_x0=0.8)
dev = dprec.jit(lambda e: SJ.shower_profile(e, {EC}, {Z}, n_long=24, photon=PH, head_x0=0.8))(E)
for name, r, d in zip(ref._fields, ref, dev):
    d = np.asarray(d)
    assert d.dtype == np.float32, (name, d.dtype)
    np.testing.assert_allclose(d, r, rtol=2e-4, atol=2e-6, err_msg=name)
print("ok")
"""


def test_twin_in_float32_device_mode():
    env = dict(os.environ, HEPSIMK_DEVICE_FLOAT="float32", PYTHONPATH=os.pathsep.join(
        [str(ROOT), os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, "-c", FLOAT32], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]


# ---------------------------------------------------------------------------------------------- gradients

@pytest.fixture
def check(capsys):
    """check(name, f, x, dtype): jit f, compare its gradient with central differences at x in dtype (every axis),
    print the largest relative error, assert the output keeps dtype and the check passed."""
    def run(name, f, x, dtype, **kw):
        f = jax.jit(f)
        x = np.asarray(x, dtype)
        rep = GC.check_gradient(f, x, **kw)
        out = f(jnp.asarray(x))
        with capsys.disabled():
            print(f"\n[gradcheck] {name} [{np.dtype(dtype).name}] max relative error {rep.max_rel_error:.3g}"
                  f" ({len(rep.step)} directions)")
        assert out.dtype == np.dtype(dtype), (name, out.dtype)
        rep.assert_ok()
        return rep
    return run


def _weights(shape, seed):
    return np.random.default_rng(seed).normal(size=shape)


PROFILE_X = [2000.0, 50.0, 0.55, 6.0, 0.2, 0.8, 1.1, 0.9, 0.95]   # E, E_c, b, Z, shift, head, three scales


def _profile_of(x, n_long=12):
    return SJ.shower_profile(x[0], x[1], x[3], n_long=n_long, b=x[2], tmax_shift=x[4], head_x0=x[5],
                             core_scale=x[6], tail_scale=x[7], core_frac_scale=x[8])


@pytest.mark.parametrize("dtype", DTYPES)
def test_gradient_of_profile(check, dtype):
    W = [_weights(12, s) for s in range(4)]

    def f(x):
        p = _profile_of(x)
        w = [jnp.asarray(v, x.dtype) for v in W]
        return (jnp.sum(w[0] * p.dF) + jnp.sum(w[1] * p.r_core) + jnp.sum(w[2] * p.r_tail)
                + jnp.sum(w[3] * p.p_core))
    check("emshower.shower_profile", f, PROFILE_X, dtype)


def _mid_bin_uniforms(n_long=12):
    """Depth uniforms at the middle of bins 1, 3, 6, 9 and core uniforms well inside the core and tail choices, from
    the reference profile at PROFILE_X (they stay inside under the finite-difference steps)."""
    x = PROFILE_X
    p = S.shower_profile(x[0], x[1], x[3], n_long=n_long, b=x[2], tmax_shift=x[4], head_x0=x[5], core_scale=x[6],
                         tail_scale=x[7], core_frac_scale=x[8])
    cdf = np.concatenate([[0.0], np.cumsum(p.dF)])
    k = np.array([1, 3, 6, 9, 1, 3, 6, 9])
    u_depth = 0.5 * (cdf[k] + cdf[k + 1])
    pc = p.p_core[k]
    u_core = np.where(np.arange(8) < 4, 0.5 * pc, 0.5 * (1.0 + pc))
    return u_depth, u_core, np.linspace(0.1, 0.8, 8), np.linspace(0.05, 0.9, 8)


@pytest.mark.parametrize("dtype", DTYPES)
def test_gradient_of_points(check, dtype):
    U = _mid_bin_uniforms()
    W = [_weights(8, s) for s in (11, 12, 13)]

    def f(x):
        p = _profile_of(x)
        t, r, phi = SJ.profile_points(p, *U, q_max=0.96)
        pos = SJ.place(jnp.zeros(3, x.dtype), jnp.asarray([0.0, 0.0, 1.0], x.dtype), t, r, phi,
                       jnp.asarray(36.0, x.dtype), jnp.asarray(9.0, x.dtype))
        w = [jnp.asarray(v, x.dtype) for v in W]
        return jnp.sum(w[0] * t) + jnp.sum(w[1] * r) + jnp.sum(w[2] * pos[:, 0])
    check("emshower.profile_points", f, PROFILE_X, dtype)


# energy, length, dE/dx, theta0, x0, rm, vertex (3), axis (3): n_f = 30 / (2 x 4) = 3.75 pieces of 6
PIECES_X = [30.0, 4.0, 2.0, 0.3, 36.0, 9.0, 1.0, -2.0, 0.5, 0.3, -0.2, 0.6]


@pytest.mark.parametrize("dtype", DTYPES)
def test_gradient_of_pieces(check, dtype):
    U = _uniforms(6, 6, seed=21)
    U = [u[:1] for u in U]
    W = [_weights((1, 6, 3), 31), _weights((1, 6, 3), 32), _weights((1, 6), 33)]

    def f(x):
        p = SJ.shower_profile(jnp.asarray([2000.0], x.dtype), EC, Z, n_long=12)
        pc = SJ.track_length_pieces(p, x[0:1], x[6:9][None], x[9:12][None], x[4], x[5], U, length=x[1],
                                    dedx=x[2], theta0=x[3])
        w = [jnp.asarray(v, x.dtype) for v in W]
        return jnp.sum(w[0] * pc.start) + jnp.sum(w[1] * pc.end) + jnp.sum(w[2] * pc.energy)
    check("emshower.track_length_pieces", f, PIECES_X, dtype)
