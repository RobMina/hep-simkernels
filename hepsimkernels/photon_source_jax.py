"""Bounded, device-resident bremsstrahlung source records of charged primaries crossing slabs (eslab_jax lanes).

slab_source steps the supplied electron (or positron) lanes with eslab_jax.lane_step_photons until every lane has
stopped or exited, and writes each step's brems birth into a fixed-capacity buffer per parent lane: the first
`capacity` births of a parent, in step order. Recording draws nothing: the primaries' random draws, and so their final
state and emission totals, are those of lane_step_photons alone. No host callbacks, event loops or host-side lane
compaction.

This is a source diagnostic, not photon transport: photons, delta rays and annihilation photons are not transported,
the source is not attenuated, and records are births, never an exit flux. Records are complete only when overflow is
zero everywhere (births beyond capacity are counted, not stored) and no lane is capped (unfinished at max_steps):
validate_complete fails closed otherwise.

Precision: the buffers take the dtype of the lane state (state["T"]), as lane_state gives it; the kernel is a plain
jax.jit of the caller's dtype, so float32 and float64 lanes record in their own dtype. write_births is the per-step
buffer update (JAX); write_births_numpy is its NumPy reference.
"""
import numpy as np
import jax
import jax.numpy as jnp

from . import eslab_jax as sj

FIELDS = ("energy", "position", "direction", "path", "valid")


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def empty_records(n, capacity, dtype):
    """Zeroed buffers: energy (n, capacity), position and direction (n, capacity, 3), path (n, capacity), valid."""
    return dict(energy=jnp.zeros((n, capacity), dtype), position=jnp.zeros((n, capacity, 3), dtype),
                direction=jnp.zeros((n, capacity, 3), dtype), path=jnp.zeros((n, capacity), dtype),
                valid=jnp.zeros((n, capacity), bool))


def write_births(records, count, emitted, capacity):
    """One step's buffer update: a parent's birth (emitted.valid) goes to slot count[parent] while that is below
    capacity; otherwise the buffers are unchanged. Returns (records, count + emitted.valid); count keeps counting
    births beyond capacity. emitted has the fields of eslab_jax.BremsPhotonRecord (per lane)."""
    n = count.shape[0]
    write = emitted.valid & (count < capacity)
    row = jnp.arange(n)
    slot = jnp.minimum(count, capacity - 1)
    updated = {}
    for name in FIELDS:
        value = getattr(emitted, name)
        use = write[:, None] if value.ndim == 2 else write
        value = jnp.where(use, value, records[name][row, slot])
        updated[name] = records[name].at[row, slot].set(value)
    return updated, count + emitted.valid


def write_births_numpy(records, count, emitted, capacity):
    """NumPy reference of write_births (records: dict of arrays, emitted: mapping or object with the same fields);
    returns new arrays."""
    get = (lambda k: np.asarray(emitted[k])) if isinstance(emitted, dict) else (lambda k: np.asarray(getattr(emitted, k)))
    count = np.asarray(count)
    valid = get("valid").astype(bool)
    out = {k: np.array(v, copy=True) for k, v in records.items()}
    for i in np.flatnonzero(valid & (count < capacity)):
        for name in FIELDS:
            out[name][i, count[i]] = get(name)[i]
    return out, count + valid


def slab_source(key, tables, material_index, state, *, capacity=32, max_steps=10000,
                field=None, positron=False, msc=True):
    """Record brems births in a fixed per-parent buffer, without changing primary draws.

    tables: eslab_jax.lane_tables; material_index: one layer index per lane; state: eslab_jax.lane_state (slab frame,
    mm, MeV); field: per-lane (n, 3) tesla or None. Returns dict(state=final lane state, records=buffers (FIELDS),
    count=births per parent including those beyond capacity, overflow=max(count - capacity, 0), capped=unfinished at
    max_steps, steps=steps taken). Check validate_complete before using records.
    """
    capacity = _positive_integer(capacity, "capacity")
    max_steps = _positive_integer(max_steps, "max_steps")
    n = state["T"].shape[0]
    if n < 1:
        raise ValueError("At least one parent lane is required")
    mi = np.asarray(material_index)
    if mi.shape != (n,) or mi.dtype.kind not in "iu" or np.any(mi < 0) or np.any(mi >= len(tables.length)):
        raise ValueError("material_index must contain one valid layer index per parent")
    mi = jnp.asarray(mi, jnp.int32)
    dt = state["T"].dtype
    if field is not None and np.shape(field) != (n, 3):
        raise ValueError("field must have shape (parents, 3)")

    @jax.jit
    def run(key, state):
        record = empty_records(n, capacity, dt)
        count = jnp.zeros(n, jnp.int32)

        def cond(carry):
            i, st, _, _ = carry
            return (i < max_steps) & jnp.any(~st["stopped"] & ~st["exited"])

        def body(carry):
            i, st, rec, count = carry
            st, emitted = sj.lane_step_photons(key, tables, mi, st, B=field, positron=positron, msc=msc)
            rec, count = write_births(rec, count, emitted, capacity)
            return i + 1, st, rec, count

        steps, final, records, counts = jax.lax.while_loop(cond, body, (jnp.int32(0), state, record, count))
        return dict(state=final, records=records, count=counts,
                    overflow=jnp.maximum(counts - capacity, 0),
                    capped=~final["stopped"] & ~final["exited"], steps=steps)

    return run(key, state)


def validate_complete(result):
    """Fail closed (ValueError) if any emitted birth was dropped or a charged primary is unfinished; else result."""
    overflow, capped = np.asarray(result["overflow"]), np.asarray(result["capped"])
    if np.any(overflow) or np.any(capped):
        raise ValueError(f"Incomplete source: dropped births={int(overflow.sum())}, capped parents={int(capped.sum())}")
    return result
