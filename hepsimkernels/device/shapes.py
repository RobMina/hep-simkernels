"""Padded device shapes: power-of-two buckets (optionally geometric tiers) and row padding.

A jitted kernel compiles once per input shape. Padding every call to a bucket of its size keeps the number of
compiled shapes small (a handful per buffer) while the padding stays below a factor of `growth`. Host-side,
standard library and NumPy only.
"""
import math
import numbers

import numpy as np


def _count(n):
    """n as an integer count: integers unchanged, other reals rounded up (a bucket must hold n entries)."""
    if isinstance(n, numbers.Integral):
        return int(n)
    return int(math.ceil(float(n)))


def pow2(n):
    """Smallest power of two >= n (n < 1 counts as 1). Exact for every integer (no floating-point log)."""
    return 1 << (max(_count(n), 1) - 1).bit_length()


def bucket(n, lo=1, growth=2, hi=None):
    """Padded size for n entries.

    growth == 2 (default): max(lo, smallest power of two >= n); `hi` is ignored.
    growth > 2: the smallest lo * growth**k >= n (lo a power of two), never above the power-of-two size of `hi` (the
    most entries the call can have) nor below the power-of-two size of n. Fewer compiled shapes for more padding.

    Same value as max(lo, 1 << ceil(log2(max(n, 1)))) for every n below 2**46, where the floating-point log2 is exact
    enough (the form most callers used before this function)."""
    n = max(_count(n), 1)
    b = max(lo, 1 << (n - 1).bit_length())
    if growth == 2:
        return b
    t = lo
    while t < n:
        t *= growth
    if hi is not None:
        t = min(t, max(b, pow2(hi)))
    return t


def buckets(x, lo=1):
    """bucket() of each element of an array (int64): max(lo, 2 ** ceil(log2(max(x, 1))))."""
    out = (2 ** np.ceil(np.log2(np.maximum(x, 1)))).astype(np.int64)
    return np.maximum(out, lo) if lo > 1 else out


def tier(n, total, fractions=(4, 2)):
    """Smallest of total // f (f in fractions, largest f first), then total, that holds n: at most len(fractions) + 1
    shapes per total (e.g. pairs of a batch's slots)."""
    for f in fractions:
        k = total // f
        if n <= k:
            return max(k, 1)
    return total


def pad_rows(a, size, value=0):
    """NumPy array padded along axis 0 to `size` rows with `value`."""
    a = np.asarray(a)
    return np.pad(a, [(0, size - len(a))] + [(0, 0)] * (a.ndim - 1), constant_values=value)
