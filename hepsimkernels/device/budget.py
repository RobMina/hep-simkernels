"""Batches sized from the device's free memory.

memory_budget() turns the free memory of a device into a number of work items (photons, steps, lanes) that fit,
given the measured memory per item; batch_bounds() cuts a sorted stream of items into whole-group batches (events)
under an item limit and, optionally, under that budget of estimated work. NumPy only (JAX only to find the default
device).
"""
import numpy as np


def memory_budget(bytes_per_item, device=None, fraction=0.6, reserve=0, lo=1 << 18, hi=1 << 24, margin=0.85):
    """Items per batch that fit `fraction` of the device's free memory less `reserve` bytes, or None when the device
    reports no memory (CPU). The kernel is assumed to round its slots up to a power of two, so the budget is the
    largest power of two that fits, clamped to [lo, hi], times `margin` (a batch slightly above a power of two would
    double the slots)."""
    if device is None:
        import jax
        device = jax.devices()[0]
    ms = device.memory_stats() if hasattr(device, "memory_stats") else None
    if not ms or "bytes_limit" not in ms:
        return None
    free = ms["bytes_limit"] - ms.get("bytes_in_use", 0) - reserve
    n = int(fraction * free / bytes_per_item)
    return int(margin * min(hi, max(lo, 1 << max(n, 1).bit_length() - 1)))


def batch_bounds(group_key, est, budget=None, max_items=10000):
    """Index cuts [a, b) of whole groups (group_key sorted, e.g. the event of each step): at most max_items items and,
    when budget is given, at most budget estimated work (sum of est) per batch. A group over either limit gets a batch
    of its own. No items: one empty batch [(0, 0)]."""
    if not len(group_key):
        return [(0, 0)]
    starts = np.flatnonzero(np.r_[True, group_key[1:] != group_key[:-1]])
    ends = np.r_[starts[1:], len(group_key)]
    cum_items = ends.astype(float)                             # items up to the end of each group
    cum_est = np.cumsum(np.add.reduceat(est, starts)) if budget is not None else None
    out, i = [], 0
    while i < len(starts):
        j = int(np.searchsorted(cum_items, starts[i] + max_items, side="right"))
        if cum_est is not None:
            base = cum_est[i - 1] if i else 0.0
            j = min(j, int(np.searchsorted(cum_est, base + budget, side="right")))
        j = max(j, i + 1)
        out.append((int(starts[i]), int(ends[j - 1])))
        i = j
    return out
