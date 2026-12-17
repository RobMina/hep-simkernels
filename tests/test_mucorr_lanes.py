"""Muon dE/dx corrections in mixed-material batches: mucorr_jax.Lanes(stack(plans), index).

1. stack pads each material's shell and Barkas terms with zero-weight terms; per lane, the bracket equals that
   material's own plan (float64 and float32), with charge None, a scalar or one per lane.
2. eloss_jax.dedx_restricted on stack_consts MatConsts with corrections=Lanes equals each material's corrected dE/dx;
   sample_loss with Lanes draws with that mean.
3. The float32 trace holds no float64 operation.
4. msc_jax.thin_layer takes corrections (a plan or Lanes): unchanged without them, each slice drawn with the corrected
   mean with them.
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from hepsimkernels import eloss as E, eloss_jax as EJ, materials as M, mucorr_jax as MJ

# different shell counts and Barkas forms: a compound, a gas, a low-Z and a high-Z element (W takes the power law)
NAMES = ("G4_POLYSTYRENE", "G4_AIR", "G4_Al", "G4_W")


def _batch(n=600, seed=3):
    rng = np.random.default_rng(seed)
    p = np.geomspace(8.0, 1.5e5, n)
    idx = rng.integers(0, len(NAMES), n)
    q = rng.choice([-1.0, 1.0], n)
    return p, idx, q


def test_stack_pads_with_zero_weight_terms():
    plans = [MJ.plan(M.BY_NAME[n]) for n in NAMES]
    st = MJ.stack(plans)
    for f in MJ.Plan._fields:
        a = getattr(st, f)
        assert a.shape[0] == len(NAMES) and a.shape[1] == max(np.shape(getattr(pl, f))[0] for pl in plans), f
    for i, pl in enumerate(plans):
        for f in MJ.Plan._fields:
            n = np.shape(getattr(pl, f))[0]
            np.testing.assert_array_equal(getattr(st, f)[i, :n], getattr(pl, f), err_msg=f)
        for f in ("k_w", "l_w", "b_w", "q_w"):
            assert not np.any(getattr(st, f)[i, np.shape(getattr(pl, f))[0]:]), f
    assert len({np.shape(pl.k_w)[0] for pl in plans} | {np.shape(pl.b_w)[0] for pl in plans}) > 1


@pytest.mark.parametrize("dt, rtol", [(jnp.float64, 1e-13), (jnp.float32, 2e-6)])
def test_lanes_bracket_is_each_materials_own(dt, rtol):
    p, idx, q = _batch()
    ln = MJ.Lanes(MJ.stack([MJ.plan(M.BY_NAME[n]) for n in NAMES]), jnp.asarray(idx))
    pj = jnp.asarray(p, dt)
    for cut in (1e9, 1.0):
        for charge in (None, -1.0, jnp.asarray(q, dt)):
            got = np.asarray(MJ.bracket(ln, pj, cut, charge), float)
            assert MJ.bracket(ln, pj, cut, charge).dtype == dt
            for i, n in enumerate(NAMES):
                k = idx == i
                qk = charge if charge is None or np.ndim(charge) == 0 else charge[k]
                ref = np.asarray(MJ.bracket(MJ.plan(M.BY_NAME[n]), pj[k], cut, qk), float)
                np.testing.assert_allclose(got[k], ref, rtol=rtol, atol=rtol * 1e-2, err_msg=f"{n} {cut} {charge}")


@pytest.mark.parametrize("dt, rtol", [(jnp.float64, 1e-12), (jnp.float32, 2e-6)])
def test_mixed_matconsts_take_lanes(dt, rtol):
    p, idx, q = _batch(seed=4)
    mats = [M.BY_NAME[n] for n in NAMES]
    c = EJ.stack_consts(mats, idx)
    ln = MJ.Lanes(MJ.stack([MJ.plan(m) for m in mats]), idx)
    pj, qj = jnp.asarray(p, dt), jnp.asarray(q, dt)
    for tc in (1e9, 1.0):
        got = np.asarray(EJ.dedx_restricted(c, pj, tc, corrections=ln, charge=qj), float)
        for i, m in enumerate(mats):
            k = idx == i
            ref = np.asarray(EJ.dedx_restricted(m, pj[k], tc, corrections=True, charge=qj[k]), float)
            np.testing.assert_allclose(got[k], ref, rtol=rtol, atol=0, err_msg=f"{m.name} {tc}")
            host = E.dedx_restricted(m, p[k], tc, corrections=True, charge=q[k])
            np.testing.assert_allclose(got[k], host, rtol=1e-9 if dt == jnp.float64 else 1e-4, atol=0)
    key, L = jax.random.PRNGKey(7), jnp.asarray(5.0, dt)
    mean = EJ.dedx_restricted(c, pj, 1.0, corrections=ln, charge=qj) * L
    np.testing.assert_array_equal(np.asarray(EJ.sample_loss(key, c, pj, L, 1.0, corrections=ln, charge=qj)),
                                  np.asarray(EJ.sample_loss(key, c, pj, L, 1.0, mean=mean)))
    # jit-able with the index as an argument
    f = jax.jit(lambda pp, ii: EJ.dedx_restricted(c, pp, 1e9, corrections=MJ.Lanes(ln.plans, ii), charge=None))
    np.testing.assert_allclose(np.asarray(f(pj, jnp.asarray(idx)), float),
                               np.asarray(EJ.dedx_restricted(c, pj, 1e9, corrections=ln), float), rtol=rtol)


def test_lanes_float32_trace_has_no_float64():
    from test_eloss_jax_float32 import float64_ops
    p, idx, q = _batch(n=64)
    mats = [M.BY_NAME[n] for n in NAMES]
    c = EJ.stack_consts(mats, idx)
    ln = MJ.Lanes(MJ.stack([MJ.plan(m) for m in mats]), jnp.asarray(idx))
    pj, qj = jnp.asarray(p, jnp.float32), jnp.asarray(q, jnp.float32)
    assert float64_ops(lambda x: EJ.dedx_restricted(c, x, 1.0, corrections=ln, charge=qj), pj) == []
    key, L = jax.random.PRNGKey(2), jnp.asarray(10.0, jnp.float32)
    assert float64_ops(lambda x: EJ.sample_loss(key, c, x, L, 1.0, corrections=ln), pj) == []


@pytest.mark.parametrize("dt", [jnp.float64, jnp.float32])
def test_thin_layer_takes_corrections(dt):
    from hepsimkernels import msc_jax as MS, eloss_jax as EJ2
    p, idx, q = _batch(n=256, seed=5)
    idx = idx % 2                                           # two materials per lane, as a target and its absorber
    mats = [M.BY_NAME["G4_Al"], M.BY_NAME["G4_POLYETHYLENE"]]
    c = EJ.stack_consts(mats, idx)
    ln = MJ.Lanes(MJ.stack([MJ.plan(m) for m in mats]), idx)
    pj, qj = jnp.asarray(np.clip(p, 20.0, 400.0), dt), jnp.asarray(q, dt)
    u = jnp.tile(jnp.asarray([0.0, 0.0, 1.0], dt), (len(p), 1))
    length, act = jnp.full(len(p), 0.4, dt), jnp.ones(len(p), bool)
    key = jax.random.PRNGKey(11)
    off = MS.thin_layer(key, c, 89.0, pj, u, length, act, 2, 1.0)
    same = MS.thin_layer(key, c, 89.0, pj, u, length, act, 2, 1.0, corrections=None)
    for a, b in zip(off, same):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    on = MS.thin_layer(key, c, 89.0, pj, u, length, act, 2, 1.0, msc=False, corrections=ln, charge=qj)
    # the same slices by hand: each drawn with the corrected mean
    kl, _ = jax.random.split(key)
    pk, m = pj, jnp.asarray(E.MMU, dt)
    for s in range(2):
        mean = EJ2.dedx_restricted(c, pk, 1.0, m, corrections=ln, charge=qj) * (length / 2)
        loss = EJ2._sample(jax.random.fold_in(kl, s), c, pk, length / 2, 1.0, m, mean=mean)
        tk = jnp.maximum(jnp.sqrt(pk * pk + E.MMU ** 2) - E.MMU - loss, 0.0)
        pk = jnp.sqrt(tk * (tk + 2 * E.MMU))
    np.testing.assert_array_equal(np.asarray(on[0]), np.asarray(pk))
    assert on[0].dtype == dt and np.all(np.isfinite(np.asarray(on[0])))
