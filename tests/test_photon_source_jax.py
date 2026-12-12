"""Bounded brems source records (photon_source_jax): the buffer update against its NumPy reference (float32 and
float64), records that reproduce the primaries' emission totals, draws unchanged by recording (against a plain loop of
the lane step), and truncation that fails closed; float32 lanes record in float32, also in the float32 device mode (a
subprocess)."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp                                                     # noqa: E402

from hepsimkernels import eslab_jax as sj                                   # noqa: E402
from hepsimkernels import materials as M                                    # noqa: E402
from hepsimkernels import photon_source_jax as PS                           # noqa: E402

LAYER = (M.TUNGSTEN, 5.0, 0.0814923, 0.00770222, 0.5)      # material, thickness mm, tcut, kcut, max hard path
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def table():
    return sj.lane_tables([LAYER], msc=False)


def initial(n=16, energy=105.0, dtype=np.float64):
    return sj.lane_state(np.full(n, energy, dtype), np.tile([0., 0., 1.], (n, 1)).astype(dtype),
                         np.zeros(n, dtype), np.full(n, 5.0, dtype))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_write_births_matches_numpy_reference(dtype):
    rng = np.random.default_rng(1)
    n, cap = 9, 3
    rec = {k: np.asarray(v) for k, v in PS.empty_records(n, cap, dtype).items()}
    count = np.zeros(n, np.int32)
    jrec, jcount = PS.empty_records(n, cap, dtype), jnp.zeros(n, jnp.int32)
    step = jax.jit(PS.write_births, static_argnums=3)
    for _ in range(6):
        valid = rng.random(n) < 0.6
        z = lambda *s: np.where(valid.reshape((n,) + (1,) * (len(s) - 1)), rng.normal(size=s), 0).astype(dtype)
        emitted = sj.BremsPhotonRecord(z(n), z(n, 3), z(n, 3), z(n), valid)
        rec, count = PS.write_births_numpy(rec, count, emitted._asdict(), cap)
        jrec, jcount = step(jrec, jcount, sj.BremsPhotonRecord(*map(jnp.asarray, emitted)), cap)
    np.testing.assert_array_equal(np.asarray(jcount), count)
    assert count.max() > cap                                               # overflow exercised
    for k in PS.FIELDS:
        assert np.asarray(jrec[k]).dtype == rec[k].dtype
        np.testing.assert_array_equal(np.asarray(jrec[k]), rec[k])


def test_records_reproduce_primary_emission_totals(table):
    state = initial()
    result = PS.slab_source(jax.random.PRNGKey(2), table, np.zeros(16, np.int32), state, capacity=64,
                            max_steps=5000, msc=False)
    PS.validate_complete(result)
    np.testing.assert_array_equal(result["count"], result["state"]["nph"] - state["nph"])
    np.testing.assert_array_equal(np.asarray(result["records"]["valid"]).sum(axis=1), result["count"])
    np.testing.assert_allclose(np.asarray(result["records"]["energy"]).sum(axis=1), result["state"]["eph"], atol=1e-10)
    assert np.asarray(result["count"]).sum() > 0


def test_capacity_keeps_the_first_births_and_draws_are_unchanged(table):
    big = PS.slab_source(jax.random.PRNGKey(3), table, np.zeros(16, np.int32), initial(), capacity=64, msc=False)
    small = PS.slab_source(jax.random.PRNGKey(3), table, np.zeros(16, np.int32), initial(), capacity=2, msc=False)
    for k in ("T", "x", "d", "nph", "eph"):
        np.testing.assert_array_equal(np.asarray(small["state"][k]), np.asarray(big["state"][k]))
    np.testing.assert_array_equal(small["count"], big["count"])
    for k in PS.FIELDS:
        np.testing.assert_array_equal(np.asarray(small["records"][k]), np.asarray(big["records"][k])[:, :2])
    np.testing.assert_array_equal(small["overflow"], np.maximum(np.asarray(big["count"]) - 2, 0))


def test_recording_draws_nothing(table):
    # slab_source against a plain lax.while_loop of the same lane step (lane_step_photons, record discarded) from the
    # same key and state: the final lanes and step count are bit-identical. The tables go in as arguments, as in
    # slab_source, so both programs see them alike (no constant folding on one side only).
    key, state, mi = jax.random.PRNGKey(5), initial(), jnp.zeros(16, jnp.int32)
    result = PS.slab_source(key, table, np.zeros(16, np.int32), state, capacity=2, max_steps=5000, msc=False)
    assert np.asarray(result["overflow"]).sum() > 0                         # also while births are dropped

    def plain(key, arrays, mi, state, layout):
        tables = PS._join_tables(arrays, layout)

        def cond(carry):
            i, st = carry
            return (i < 5000) & jnp.any(~st["stopped"] & ~st["exited"])

        def body(carry):
            i, st = carry
            return i + 1, sj.lane_step_photons(key, tables, mi, st, B=None, positron=False, msc=False)[0]

        return jax.lax.while_loop(cond, body, (jnp.int32(0), state))

    arrays, layout = PS._split_tables(table)
    steps, final = jax.jit(plain, static_argnames="layout")(key, arrays, mi, state, layout=layout)
    assert int(steps) == int(result["steps"])
    for k in ("T", "x", "d", "nph", "eph", "it", "stopped", "exited"):
        np.testing.assert_array_equal(np.asarray(result["state"][k]), np.asarray(final[k]), err_msg=k)


def test_kernel_is_compiled_once_per_setting(table):
    # module-level jit: a second call with other tables of the same shapes and a new state reuses the program
    if not hasattr(PS._run, "_cache_size"):
        pytest.skip("this JAX has no jit cache-size introspection")
    PS.slab_source(jax.random.PRNGKey(6), table, np.zeros(4, np.int32), initial(4), capacity=3, msc=False)
    before = PS._run._cache_size()
    other = sj.lane_tables([(M.TUNGSTEN, 5.0, 0.0814923, 0.00770222, 0.5)], msc=False)
    PS.slab_source(jax.random.PRNGKey(7), other, np.zeros(4, np.int32), initial(4, energy=50.0), capacity=3, msc=False)
    assert PS._run._cache_size() == before


def test_truncation_fails_closed(table):
    result = PS.slab_source(jax.random.PRNGKey(2), table, np.zeros(16, np.int32), initial(), capacity=1,
                            max_steps=1000, msc=False)
    assert np.asarray(result["overflow"]).sum() > 0
    with pytest.raises(ValueError, match="Incomplete"):
        PS.validate_complete(result)
    capped = PS.slab_source(jax.random.PRNGKey(2), table, np.zeros(16, np.int32), initial(), capacity=1,
                            max_steps=1, msc=False)
    assert np.asarray(capped["capped"]).any()
    with pytest.raises(ValueError, match="capped"):
        PS.validate_complete(capped)


def test_inactive_parents_emit_nothing(table):
    result = PS.slab_source(jax.random.PRNGKey(4), table, np.zeros(4, np.int32), initial(4, energy=0.0), msc=False)
    PS.validate_complete(result)
    assert int(result["steps"]) == 0 and not np.asarray(result["records"]["valid"]).any()


def test_float32_lanes_record_in_float32(table):
    state = initial(dtype=np.float32)
    assert state["T"].dtype == np.float32
    result = PS.slab_source(jax.random.PRNGKey(2), table, np.zeros(16, np.int32), state, capacity=64, msc=False)
    PS.validate_complete(result)
    assert np.asarray(result["records"]["energy"]).dtype == np.float32
    np.testing.assert_array_equal(np.asarray(result["records"]["valid"]).sum(axis=1), result["count"])
    np.testing.assert_allclose(np.asarray(result["records"]["energy"], float).sum(axis=1),
                               np.asarray(result["state"]["eph"], float), rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("kw", [dict(capacity=0), dict(capacity=-1), dict(capacity=1.5), dict(capacity=True),
                                dict(max_steps=0)])
def test_invalid_arguments(table, kw):
    with pytest.raises(ValueError):
        PS.slab_source(jax.random.PRNGKey(2), table, np.zeros(16, np.int32), initial(), **kw)


def test_invalid_material_index_and_field(table):
    with pytest.raises(ValueError, match="material_index"):
        PS.slab_source(jax.random.PRNGKey(2), table, np.ones(16, np.int32), initial())
    with pytest.raises(ValueError, match="field"):
        PS.slab_source(jax.random.PRNGKey(2), table, np.zeros(16, np.int32), initial(), field=np.zeros((3, 3)))


FLOAT32 = """
import numpy as np, jax
from hepsimkernels import precision as dprec, eslab_jax as sj, materials as M, photon_source_jax as PS
assert dprec.SINGLE
table = sj.lane_tables([(M.TUNGSTEN, 5.0, 0.0814923, 0.00770222, 0.5)], msc=False)
n = 16
mi = np.zeros(n, np.int32)
run = dprec.jit(lambda key, T, d, z0: PS.slab_source(key, table, mi, sj.lane_state(T, d, z0, 5.0), capacity=64,
                                                     max_steps=5000, msc=False))
# float64 host inputs: the kernel runs in the device float, and so do the buffers (precision.float_of)
out = run(jax.random.PRNGKey(2), np.full(n, 105.0), np.tile([0., 0., 1.], (n, 1)), np.zeros(n))
assert out["state"]["T"].dtype == np.float32, out["state"]["T"].dtype
for k in ("energy", "position", "direction", "path"):
    assert out["records"][k].dtype == np.float32, (k, out["records"][k].dtype)
PS.validate_complete(out)
count = np.asarray(out["count"])
assert count.sum() > 0
assert np.array_equal(np.asarray(out["records"]["valid"]).sum(axis=1), count)
assert np.array_equal(count, np.asarray(out["state"]["nph"]))
np.testing.assert_allclose(np.asarray(out["records"]["energy"], float).sum(axis=1),
                           np.asarray(out["state"]["eph"], float), rtol=1e-5, atol=1e-4)
print("ok")
"""


def test_float32_device_mode():
    env = dict(os.environ, HEPSIMK_DEVICE_FLOAT="float32", PYTHONPATH=os.pathsep.join(
        [str(ROOT), os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, "-c", FLOAT32], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]
