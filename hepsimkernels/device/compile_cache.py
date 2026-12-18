"""Opt-in JAX persistent compilation cache, with per-block compile accounting.

A fresh process compiles every device kernel again (one executable per padded shape). With a cache directory, XLA
executables are written there on first use and read back by later processes with the same JAX/jaxlib, device model,
kernel and shapes, so only the first job of a campaign pays the compile. The executables are the same, so outputs are
unchanged.

JAX caches only compiles slower than one second by default; most fast-simulation kernels compile faster than that, so
enable() lowers the threshold to zero and caches entries of any size. Nothing changes unless a directory is given.

Cold or warm: a cache directory may also come from the environment (JAX_COMPILATION_CACHE_DIR, with JAX's own
thresholds). describe() gives the settings and where the directory came from; snapshot() adds the directory's entries
now and whether the run started cold (call it before the first compile, or rely on the count enable() took). A cache
written on one device model or JAX/jaxlib version holds nothing another one can read; enable(by_device=True) keeps
one subdirectory per (backend, device kind, CPU model on the CPU backend, jax, jaxlib), so a cache shipped with a job
is one card type's and a mismatched restore is visibly empty.

measure() counts what a block of code compiled (one process-wide jax.monitoring listener, registered on first use):
lookups of the persistent cache, hits, misses (lookups that were not hits), writes, XLA compile steps and their
seconds (a cache read included). Counts are process-wide: every compile inside the block counts (other threads'
too), so create helper arrays and keys (jax.random.key(0) compiles a small program) before it. compile_logged()
compiles one ahead-of-time program (jit(f).lower(...)) inside measure() and logs it. A second call of the same jitted
function (or a second compile of the same lowering) in one process is served from memory and fires no cache event
(measure() then counts no lookup and cache_hit is None); a new function object (a new lambda or partial) is looked up
again. JAX looks the cache up even with no directory set: lookups and misses then equal the compiles, with no hit.
"""
import os
import re
import threading
import warnings
from contextlib import contextmanager
from pathlib import Path

REQUEST = "/jax/compilation_cache/compile_requests_use_cache"   # one per persistent-cache lookup
HIT = "/jax/compilation_cache/cache_hits"
WRITE = "/jax/compilation_cache/cache_misses"     # JAX records it when it goes to write an entry (not on every miss)
COMPILE = "/jax/core/compile/backend_compile_duration"
SAVED = "/jax/compilation_cache/compile_time_saved_sec"
_COUNTS = {REQUEST: "lookups", HIT: "hits", WRITE: "writes"}
_DURATIONS = {COMPILE: "compile_s", SAVED: "saved_s"}

_totals = dict(lookups=0, hits=0, writes=0, compiles=0, compile_s=0.0, saved_s=0.0)
_lock = threading.Lock()
_state = dict(listening=False, source=None, at_enable=None)


def _on_event(event, *args, **kwargs):
    k = _COUNTS.get(event)
    if k is not None:
        with _lock:
            _totals[k] += 1


def _on_duration(event, duration, *args, **kwargs):
    k = _DURATIONS.get(event)
    if k is not None:
        with _lock:
            _totals[k] += float(duration)
            if k == "compile_s":
                _totals["compiles"] += 1


def _listen():
    with _lock:
        if not _state["listening"]:
            import jax
            jax.monitoring.register_event_listener(_on_event)
            jax.monitoring.register_event_duration_secs_listener(_on_duration)
            _state["listening"] = True


def _safe(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s)).strip("_") or "unknown"


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    import platform
    return platform.processor() or platform.machine()


def device_key():
    """The parts a cache entry is only readable under: backend, device kind, CPU model (CPU backend; a coarse name on
    hosts without a model name, e.g. the architecture), jax, jaxlib."""
    import jax
    import jaxlib
    backend = jax.default_backend()
    key = dict(backend=backend, device_kind=jax.devices()[0].device_kind, jax=jax.__version__,
               jaxlib=getattr(jaxlib, "__version__", None) or jaxlib.version.__version__)
    if backend == "cpu":
        key["cpu_model"] = _cpu_model()
    return key


def device_subdir():
    """The by_device subdirectory name of this process: <backend>-<device kind>[-<cpu model>]-jax<v>-jaxlib<v>."""
    k = device_key()
    parts = [k["backend"], k["device_kind"]] + ([k["cpu_model"]] if "cpu_model" in k else [])
    return "-".join(_safe(p) for p in parts) + f"-jax{_safe(k['jax'])}-jaxlib{_safe(k['jaxlib'])}"


def contents(path):
    """(entries, bytes) of the cache directory ``path``: its top-level ``*-cache`` files (JAX's entries; lock and
    access-time files and subdirectories are not entries). (0, 0) for a missing directory."""
    n = b = 0
    if not path or not os.path.isdir(path):
        return 0, 0
    with os.scandir(path) as it:
        for e in it:
            if e.name.endswith("-cache") and e.is_file():
                n += 1
                try:
                    b += e.stat().st_size
                except OSError:
                    pass
    return n, b


def _reset_if_initialized_elsewhere(path):
    """JAX sets its cache object up once, at the first compile with a directory set (a compile with none leaves it
    unset); a later directory change is ignored unless the cache is reset. Reset it (warn if this JAX has no reset)
    when it is set up on another path."""
    try:
        from jax._src import compilation_cache as cc
    except ImportError:                                             # pragma: no cover
        return
    cur = getattr(getattr(cc, "_cache", None), "_path", None)
    if cur is not None and str(cur) != str(path):
        if hasattr(cc, "reset_cache"):
            cc.reset_cache()
        else:                                                       # pragma: no cover
            warnings.warn(f"compile cache already set up ({cur}); {path} takes effect in a new process")


def enable(directory, by_device=False):
    """Turn on the persistent compilation cache in ``directory`` (created if missing; with by_device, in its
    device_subdir()). Returns the resolved path, or None (and changes nothing) for an empty argument. Call before the
    first kernel compiles (a cache JAX already set up on another directory is reset)."""
    if not directory:
        return None
    path = Path(directory).expanduser().resolve()
    if by_device:
        path = path / device_subdir()
    path.mkdir(parents=True, exist_ok=True)
    import jax
    jax.config.update("jax_compilation_cache_dir", str(path))
    _reset_if_initialized_elsewhere(path)      # after the update: a reset before it would let a compile in between
    #                                            set the cache up again on the old directory
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    n, b = contents(str(path))
    with _lock:
        _state.update(source="enable", at_enable=dict(dir=str(path), entries=n, bytes=b, state="warm" if n else "cold"))
    _listen()
    return str(path)


def describe():
    """The cache settings in effect (provenance for an output's metadata): directory, thresholds, and where the
    directory came from: "enable", "env" (JAX_COMPILATION_CACHE_DIR, JAX's own thresholds unless set), "config"
    (set otherwise) or None. Settings only: the same answer while nothing changes them."""
    import jax
    d = jax.config.jax_compilation_cache_dir
    at = _state["at_enable"]
    env = os.environ.get("JAX_COMPILATION_CACHE_DIR")
    if not d:
        source = None
    elif _state["source"] == "enable" and at and at["dir"] == d:
        source = "enable"
    elif env and env == d:
        source = "env"
    else:
        source = "config"
    return {"dir": d,
            "min_compile_time_s": jax.config.jax_persistent_cache_min_compile_time_secs,
            "min_entry_size_bytes": jax.config.jax_persistent_cache_min_entry_size_bytes,
            "source": source}


def snapshot():
    """describe() plus the directory's entries and bytes now, and "state": "cold" (no entries) or "warm" at the
    start: enable()'s count when the cache came from enable(), else now (call before the first compile)."""
    out = describe()
    n, b = contents(out["dir"])
    at = dict(_state["at_enable"]) if out["source"] == "enable" else None
    out.update(entries=n if out["dir"] else None, bytes=b if out["dir"] else None,
               state=None if not out["dir"] else (at["state"] if at else ("warm" if n else "cold")),
               at_enable=at)
    return out


def _derived(t):
    t = dict(t)
    t["misses"] = t["lookups"] - t["hits"]
    return t


def totals():
    """This process's compile accounting so far (from the first enable(), measure() or totals()): lookups, hits,
    misses, writes, compiles, compile_s, saved_s (see measure())."""
    _listen()
    with _lock:
        return _derived(_totals)


@contextmanager
def measure():
    """Compile accounting of a block: ``with measure() as m: ...`` fills m on exit with the block's lookups of the
    persistent cache, hits, misses (lookups - hits), writes (entries JAX went to write: none for a compile under its
    min_compile_time_s; an entry another process wrote first counts but is not written again), compiles and
    compile_s (XLA compile steps and their seconds, a cache read included), saved_s (JAX's figure: each hit's
    recorded compile time in whole seconds minus the read time, so <= 0 for sub-second kernels) and cache_hit (True:
    at least one hit and no miss; False: a miss; None: no lookup, e.g. a program served from memory)."""
    _listen()
    with _lock:
        before = dict(_totals)
    out = {}
    try:
        yield out
    finally:
        with _lock:
            d = {k: _totals[k] - before[k] for k in _totals}
        out.update(_derived(d))
        out["cache_hit"] = None if out["lookups"] == 0 else (out["hits"] > 0 and out["misses"] == 0)


def compile_logged(lowered, log=None, **tags):
    """Compile an ahead-of-time program (``jax.jit(f).lower(...)``) under measure(); append to ``log`` (a list, if
    given) one entry: the tags, compile_s (wall seconds of the compile or cache read), cache_hit (as in measure():
    None when nothing was looked up), lookups, hits and misses. Returns the compiled executable."""
    import time
    t = time.perf_counter()
    with measure() as m:
        compiled = lowered.compile()
    if log is not None:
        log.append(dict(tags, compile_s=time.perf_counter() - t, cache_hit=m["cache_hit"],
                        lookups=m["lookups"], hits=m["hits"], misses=m["misses"]))
    return compiled
