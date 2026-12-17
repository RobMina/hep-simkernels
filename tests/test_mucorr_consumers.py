"""Muon dE/dx corrections where the kernels consume them: mixed-material batches (mucorr_jax.Lanes(stack(plans),
index)), msc_jax.thin_layer and transport.material_step.

1. stack pads each material's shell and Barkas terms with zero-weight terms; per lane, the bracket equals that
   material's own plan (float64 and float32), with charge None, a scalar or one per lane.
2. eloss_jax.dedx_restricted on stack_consts MatConsts with corrections=Lanes equals each material's corrected dE/dx;
   sample_loss with Lanes draws with that mean.
3. The float32 trace holds no float64 operation.
4. msc_jax.thin_layer takes corrections (a plan or Lanes): unchanged without them, each slice drawn with the corrected
   mean with them.
5. transport.material_step takes corrections (True or a mask per lane, charge per lane): unchanged without them, the
   corrected mean with eloss.sample_loss's fluctuation with them.
6. Plans of GDML materials (csg.gdml_material) read Z and A from the material's own elements.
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
    same = MS.thin_layer(key, c, 89.0, pj, u, length, act, 2, 1.0, corrections=False)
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
    # corrections=True on a Material is its own plan
    al = mats[0]
    a = MS.thin_layer(key, al, 89.0, pj, u, length, act, 2, 1.0, corrections=True, charge=qj)
    b = MS.thin_layer(key, al, 89.0, pj, u, length, act, 2, 1.0, corrections=MJ.plan(al), charge=qj)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_material_step_takes_corrections():
    from hepsimkernels import transport as T
    rng0 = np.random.default_rng(9)
    n = 400
    p = np.geomspace(30.0, 3000.0, n)
    pvec = np.stack([np.zeros(n), np.zeros(n), p], 1)
    mass = np.where(np.arange(n) % 3 == 0, 139.57, E.MMU)          # pions in every third lane
    mat, L = M.BY_NAME["G4_Al"], 2.0
    q = rng0.choice([-1.0, 1.0], n)
    seed = 21
    base = T.material_step(np.random.default_rng(seed), mat, pvec, mass, L)
    for corr in (False, np.zeros(n, bool)):
        same = T.material_step(np.random.default_rng(seed), mat, pvec, mass, L, corrections=corr, charge=q)
        for a, b in zip(base, same):
            np.testing.assert_array_equal(a, b)
    mu = mass == E.MMU
    for corr, charge in ((True, None), (mu, q)):
        got = T.material_step(np.random.default_rng(seed), mat, pvec, mass, L, corrections=corr, charge=charge)
        # by hand: the plain or corrected mean per lane, then eloss.sample_loss's fluctuation with that mean
        c = np.broadcast_to(np.asarray(corr, bool), (n,))
        dedx = np.where(c, E.dedx_restricted(mat, p, 1e9, mass, corrections=True, charge=charge),
                        E.dedx_restricted(mat, p, 1e9, mass))
        _, b2, _, gam, tmax = E.kinematics(p, mass)
        loss = E.fluctuate(np.random.default_rng(seed), mat, dedx * L, np.full(n, L), np.minimum(1e9, tmax), tmax,
                           b2, gam)
        tk = p * (p / (np.hypot(p, mass) + mass))
        loss = np.maximum(np.where(loss >= tk, dedx * L, loss), 0.0)
        rem = np.maximum(tk - loss, 0.0)
        live = rem > 0.2
        np.testing.assert_allclose(np.linalg.norm(got[0], axis=1)[live], np.sqrt(rem * (rem + 2 * mass))[live],
                                   rtol=1e-12)
        if corr is True:   # all lanes corrected: eloss.sample_loss with corrections draws the same
            ref = E.sample_loss(np.random.default_rng(seed), mat, p, L, 1e9, mass, corrections=True)
            np.testing.assert_array_equal(loss[ref < tk], ref[ref < tk])


def test_plan_of_gdml_materials_uses_their_own_elements():
    """csg.gdml_material keys elements by their GDML names (Boron), a single-element material by its own name
    (StoppingTarget_Al), and may hold elements ELEMENTS lacks (Ge): the plan reads Z and A from the material."""
    import xml.etree.ElementTree as ET
    from hepsimkernels import csg, mucorr as MC
    xml = """<materials>
      <element name="Boron" formula="B" Z="5"><atom value="10.811"/></element>
      <element name="Hydrogen" formula="H" Z="1"><atom value="1.00794"/></element>
      <element name="Germanium" formula="Ge" Z="32"><atom value="72.63"/></element>
      <material name="StoppingTarget_Al" Z="13"><D value="2.7" unit="g/cm3"/><MEE value="166" unit="eV"/>
        <atom value="26.981538"/></material>
      <material name="GeBH"><D value="3.1" unit="g/cm3"/><MEE value="250" unit="eV"/>
        <fraction n="0.9" ref="Germanium"/><fraction n="0.07" ref="Boron"/><fraction n="0.03" ref="Hydrogen"/></material>
    </materials>"""
    nodes = {e.get("name"): e for e in ET.fromstring(xml)}
    al = csg.gdml_material("StoppingTarget_Al", nodes)
    gebh = csg.gdml_material("GeBH", nodes)
    p = np.geomspace(10.0, 1e5, 300)
    ref = M.Material("al_table", 2.7, 166.0, {"Al": 1.0})       # the same aluminium from the ELEMENTS table
    np.testing.assert_allclose(MC.shell(MC.plan(al), p), MC.shell(MC.plan(ref), p), rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(MC.barkas(MC.plan(al), p), MC.barkas(MC.plan(ref), p), rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(MC.shell(MC.plan(gebh), p), MC.shell_exact(gebh, p), rtol=0, atol=1e-5)
    np.testing.assert_allclose(MC.barkas(MC.plan(gebh), p), MC.barkas_exact(gebh, p), rtol=0, atol=1e-5)
    assert np.all(np.isfinite(E.dedx_restricted(gebh, p, 1e9, corrections=True, charge=-1.0)))
    MJ.stack([MJ.plan(al), MJ.plan(gebh), MJ.plan(M.BY_NAME["G4_AIR"])])
