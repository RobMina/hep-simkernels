"""Bounded brems source records (photon_source_jax): the buffer update against its NumPy reference (float32 and
float64), records that reproduce the primaries' emission totals, draws unchanged by recording, and truncation that
fails closed; float32 lanes record in float32."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp                                                     # noqa: E402

from hepsimkernels import eslab_jax as sj                                   # noqa: E402
from hepsimkernels import materials as M                                    # noqa: E402
from hepsimkernels import photon_source_jax as PS                           # noqa: E402

LAYER = (M.TUNGSTEN, 5.0, 0.0814923, 0.00770222, 0.5)      # material, thickness mm, tcut, kcut, max hard path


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
