"""Ragged-to-fixed expansion on the device: complete variable-length groups (e.g. the rows of each picked library
entry) expanded in fixed-size blocks, without a per-group cap and without truncation.

prepare() builds a row CSR of sorted group identities (empty groups included); layout() takes the groups picked by
each lane and their prefix sums; block() expands the flat rows [offset, offset + lanes) of that layout (an overflow
is drained by more blocks). Integer arithmetic only, so the result is exact in either device float. JAX is imported
on first use, with x64 on (64-bit indices: the precision contract keeps x64 on in both modes).
"""
import numpy as np

_X64 = []


def _jnp():
    import jax
    if not _X64:
        jax.config.update("jax_enable_x64", True)
        _X64.append(True)
    import jax.numpy as jnp
    return jnp


def prepare(keys, group_count, keep=None):
    """Row CSR from sorted group identities keys [rows] in [0, group_count): offsets [group_count + 1] and the kept
    row indices (keep: bool mask of rows, default all)."""
    jnp = _jnp()
    keys = np.asarray(keys, np.int64)
    if np.any(keys < 0) or np.any(keys >= group_count) or np.any(keys[1:] < keys[:-1]):
        raise ValueError("CSR requires sorted in-range group identities")
    rows = np.arange(len(keys), dtype=np.int64)
    if keep is not None:
        rows = rows[np.asarray(keep, bool)]
    counts = np.bincount(keys[rows], minlength=group_count)
    offsets = np.r_[0, np.cumsum(counts)]
    return dict(offsets=jnp.asarray(offsets), rows=jnp.asarray(rows if len(rows) else [0], dtype=jnp.int64))


def layout(csr, picks, valid):
    """Prefix sums of the complete rows of the picked groups (picks [m]; a pick < 0 or not valid takes none):
    starts, ends (inclusive cumulative counts) and total."""
    jnp = _jnp()
    safe = jnp.clip(picks, 0, len(csr["offsets"]) - 2)
    starts = csr["offsets"][safe]
    counts = jnp.where(valid & (picks >= 0), csr["offsets"][safe + 1] - starts, 0)
    ends = jnp.cumsum(counts)
    return dict(starts=starts, ends=ends, total=ends[-1])


def block(csr, plan, offset, lanes):
    """Expand flat rows offset + lanes (lanes: arange of the block size): (pick index, CSR row, valid)."""
    jnp = _jnp()
    pos = offset + lanes
    valid = pos < plan["total"]
    ix = jnp.minimum(jnp.searchsorted(plan["ends"], pos, side="right"), len(plan["ends"]) - 1)
    previous = jnp.where(ix > 0, plan["ends"][jnp.maximum(ix - 1, 0)], 0)
    loc = plan["starts"][ix] + pos - previous
    rows = csr["rows"][jnp.clip(loc, 0, len(csr["rows"]) - 1)]
    return ix, rows, valid
