"""Fixed device shapes from a capacity file: no recompiles on new inputs.

A chain that pads each device call to a power-of-two bucket of its own size (hepsimkernels.device.shapes) compiles a
new program whenever new inputs reach a new bucket combination. With a capacity file each buffer takes one shape from
the file instead, sized from measured demand (largest recorded demand x margin). A call whose demand exceeds its
capacity is never truncated: it falls back to its bucketed shape (exact, one compile) and is counted as an overflow,
so a file that is too small shows up in the report.

An experiment subclasses Capacities with its file format name and buffer names (scalars, and keyed buffers whose
capacity depends on a sub-key such as a padded group size), and calls derive() with the same names. Standard library
only.

File format (JSON)::

    {"format": FORMAT, "margin": 1.25, "census": "...", "note": "...",
     "<scalar>": N, ...,
     "<keyed>": {"<key>": N, ...}, ...}
"""
import json
import math
from pathlib import Path


class Capacities:
    """Shapes from a capacity spec plus a usage recorder (max demand per buffer) and overflow counts.

    Class attributes set by a subclass: FORMAT (the "format" entry a file must carry), SCALARS and KEYED (buffer
    names), META (other allowed entries). With no spec, every call records its demand (record mode)."""

    FORMAT = None
    SCALARS = ()
    KEYED = ()
    META = ("format", "margin", "census", "note")

    def __init__(self, spec=None, record=False):
        spec = dict(spec or {})
        if spec and spec.get("format") != self.FORMAT:
            raise ValueError(f"capacity file format {spec.get('format')!r}, expected {self.FORMAT!r}")
        unknown = set(spec) - set(self.SCALARS) - set(self.KEYED) - set(self.META)
        if unknown:
            raise ValueError(f"unknown capacity entries {sorted(unknown)}")
        self.spec = spec
        self.record = record or not spec
        self.usage = {}
        self.overflow = {}

    @classmethod
    def load(cls, path, record=False):
        """A capacity file (JSON)."""
        return cls(json.loads(Path(path).read_text()), record=record)

    @staticmethod
    def _key(name, q):
        return name if q is None else f"{name}/{q}"

    def note(self, name, demand):
        """Record a demand (record mode only): usage[name] = max(usage[name], demand)."""
        if self.record:
            self.usage[name] = max(self.usage.get(name, 0), int(demand))

    def cap(self, name, q=None):
        """The file's capacity for a buffer (per sub-key q for keyed buffers), or None."""
        cap = self.spec.get(name)
        if isinstance(cap, dict):
            cap = cap.get(str(q))
        return None if cap is None else int(cap)

    def overflowed(self, name, count=1, q=None):
        key = self._key(name, q)
        self.overflow[key] = self.overflow.get(key, 0) + int(count)

    def size(self, name, demand, bucket, q=None):
        """Shape for a call needing `demand`: the file's capacity, or `bucket` (the bucketed shape) when the file has
        none for this buffer or the demand exceeds it (counted as an overflow)."""
        key = self._key(name, q)
        self.note(key, demand)
        cap = self.spec.get(name)
        if isinstance(cap, dict):
            cap = cap.get(str(q))
        if cap is None:
            return bucket
        if demand > cap:
            self.overflow[key] = self.overflow.get(key, 0) + 1
            return bucket
        return int(cap)

    def report(self):
        return {"usage": dict(sorted(self.usage.items())), "overflow": dict(sorted(self.overflow.items()))}


def grow(value, margin, step=1):
    """ceil(margin x value), rounded up to a multiple of step."""
    return -(-int(math.ceil(margin * value)) // step) * step


def derive(usage, margin=1.25, census="", fixed=None, *, format, scalars, keyed=(), skip=(), clamp=None, steps=None):
    """Capacity spec from the largest recorded demand per buffer: ceil(margin x demand), rounded up to steps[name]
    (default 1) and at most clamp[name] for scalars. usage keys are "name" or "name/key" (keyed buffers); names in
    `skip` are left out (set by hand, e.g. through `fixed`, which is merged last). Keyed entries are sorted by their
    integer key."""
    if margin < 1:
        raise ValueError("margin must be at least 1")
    clamp, steps = clamp or {}, steps or {}
    out = {"format": format, "margin": margin, "census": census}
    for name, value in usage.items():
        base, _, q = name.partition("/")
        if base in skip:
            continue
        if base in scalars:
            out[base] = min(grow(value, margin, steps.get(base, 1)), clamp.get(base, 1 << 62))
        elif base in keyed:
            out.setdefault(base, {})[q] = grow(value, margin, steps.get(base, 1))
    out.update(fixed or {})
    for base in keyed:
        if base in out:
            out[base] = dict(sorted(out[base].items(), key=lambda kv: int(kv[0])))
    return out
