"""Opt-in JAX persistent compilation cache, with per-block compile accounting.

A fresh process compiles every device kernel again (one executable per padded shape). With a cache directory, XLA
executables are written there on first use and read back by later processes with the same JAX/jaxlib, device model,
kernel and shapes, so only the first job of a campaign pays the compile. The executables are the same, so outputs are
unchanged.

JAX caches only compiles slower than one second by default; most fast-simulation kernels compile faster than that, so
enable() lowers the threshold to zero and caches entries of any size. Nothing changes unless a directory is given.

Cold or warm: a cache directory may also come from the environment (JAX_COMPILATION_CACHE_DIR, with JAX's own
thresholds). describe() says where the setting came from and how many entries the directory held (at enable(), and
now), so a run records whether it started cold. A cache written on one device model or JAX/jaxlib version holds
nothing another one can read; enable(by_device=True) keeps one subdirectory per (backend, device kind, CPU model on
the CPU backend, jax, jaxlib), so a cache shipped with a job is one card type's and a mismatched restore is visibly
empty.

measure() counts what a block of code compiled: JAX's cache hits and misses, the backend compile seconds and the
compile seconds the cache saved (one process-wide jax.monitoring listener, registered on first use). Every compile
inside the block counts, so create helper arrays and keys (jax.random.key(0) compiles a small program) before it.
compile_logged() compiles one ahead-of-time program (jit(f).lower(...)) inside measure() and logs it. A second
compile of the same program in one process is served from memory and fires no cache event: a hit shows only in a
later process.
"""
import os
import re
from contextlib import contextmanager
from pathlib import Path

HIT = "/jax/compilation_cache/cache_hits"
MISS = "/jax/compilation_cache/cache_misses"
COMPILE = "/jax/core/compile/backend_compile_duration"
SAVED = "/jax/compilation_cache/compile_time_saved_sec"
_COUNTS = {HIT: "hits", MISS: "misses"}
_DURATIONS = {COMPILE: "compile_s", SAVED: "saved_s"}

_totals = dict(hits=0, misses=0, compile_s=0.0, saved_s=0.0, compiles=0)
_state = dict(listening=False, source=None, at_enable=None)


def _on_event(event, *args, **kwargs):
    k = _COUNTS.get(event)
    if k is not None:
        _totals[k] += 1


def _on_duration(event, duration, *args, **kwargs):
    k = _DURATIONS.get(event)
    if k is not None:
        _totals[k] += float(duration)
        if k == "compile_s":
            _totals["compiles"] += 1


def _listen():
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
    """The parts a cache entry is only readable under: backend, device kind, CPU model (CPU backend), jax, jaxlib."""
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


def _contents(path):
    if not path or not os.path.isdir(path):
        return 0, 0
    n = b = 0
    for root, _, files in os.walk(path):
        for f in files:
            n += 1
            try:
                b += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return n, b


def enable(directory, by_device=False):
    """Turn on the persistent compilation cache in ``directory`` (created if missing; with by_device, in its
    device_subdir()). Returns the resolved path, or None (and changes nothing) for an empty argument. Call before the
    first kernel compiles."""
    if not directory:
        return None
    path = Path(directory).expanduser().resolve()
    if by_device:
        path = path / device_subdir()
    path.mkdir(parents=True, exist_ok=True)
    import jax
    jax.config.update("jax_compilation_cache_dir", str(path))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    n, b = _contents(str(path))
    _state.update(source="enable", at_enable=dict(entries=n, bytes=b, state="warm" if n else "cold"))
    _listen()
    return str(path)


def describe():
    """The cache settings in effect (provenance for an output's metadata): directory, thresholds, where the directory
    came from ("enable", "env": JAX_COMPILATION_CACHE_DIR, "config": set otherwise, or None), the directory's entries
    and bytes now and at enable(), and "state": "cold" (empty) or "warm", from enable() when it was called, else now
    (call describe() before the first compile to record a cold start)."""
    import jax
    d = jax.config.jax_compilation_cache_dir
    source = _state["source"] if d and _state["source"] else (
        ("env" if os.environ.get("JAX_COMPILATION_CACHE_DIR") else "config") if d else None)
    n, b = _contents(d)
    at = _state["at_enable"] if source == "enable" else None
    state = None if not d else (at["state"] if at else ("warm" if n else "cold"))
    return {"dir": d,
            "min_compile_time_s": jax.config.jax_persistent_cache_min_compile_time_secs,
            "min_entry_size_bytes": jax.config.jax_persistent_cache_min_entry_size_bytes,
            "source": source, "state": state, "entries": n if d else None, "bytes": b if d else None,
            "at_enable": at}


def totals():
    """This process's compile accounting so far (from the first enable() or measure()): hits, misses, compiles,
    compile_s, saved_s."""
    _listen()
    return dict(_totals)


@contextmanager
def measure():
    """Compile accounting of a block: ``with measure() as m: ...`` fills m on exit with the block's hits and misses
    (persistent-cache lookups), compiles and compile_s (XLA compile steps and their seconds, a cache read included)
    and saved_s (the compile seconds the cache hits saved)."""
    _listen()
    before = dict(_totals)
    out = {}
    try:
        yield out
    finally:
        out.update({k: _totals[k] - before[k] for k in _totals})
        out["cache_hit"] = out["hits"] > 0 and out["misses"] == 0       # every lookup of the block was a hit


def compile_logged(lowered, log=None, **tags):
    """Compile an ahead-of-time program (``jax.jit(f).lower(...)``) under measure(); append to ``log`` (a list, if
    given) one entry: the tags, compile_s (wall seconds of the compile or cache read), cache_hit (every lookup a
    hit), hits and misses. Returns the compiled executable."""
    import time
    t = time.perf_counter()
    with measure() as m:
        compiled = lowered.compile()
    if log is not None:
        log.append(dict(tags, compile_s=time.perf_counter() - t, cache_hit=m["cache_hit"], hits=m["hits"],
                        misses=m["misses"]))
    return compiled
