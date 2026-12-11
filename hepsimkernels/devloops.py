"""GPU command-buffer settings chosen per workflow: device-side loops (<PREFIX>_DEVICE_LOOPS) and concurrent graph
regions (<PREFIX>_GRAPH_CONCURRENCY), each auto (default), 1 or 0 (hepsimkernels.settings).

Device loops. XLA records most GPU kernels of a compiled program into command buffers (CUDA graphs), but by default it
runs a `lax.while_loop` or `lax.cond` from the host: after each iteration the predicate is copied to the host, which
then launches the next iteration. With device loops on, `--xla_gpu_enable_command_buffer=+CONDITIONAL,+WHILE` is
appended to XLA_FLAGS: XLA keeps its default command-buffer types and also records loops and conditionals, which then
run on the device (CUDA conditional nodes).

Concurrent graph regions. By default XLA records the kernels of a command buffer as a chain, one after another. With
them on, `--xla_gpu_graph_enable_concurrent_region=true` is appended: kernels that do not depend on each other become
parallel branches of the CUDA graph, so many small kernels share the GPU.

Both change how kernels are launched, not what they compute, and have no effect on CPU backends. Which is faster
depends on the workflow, so in auto each follows WORKFLOWS, a table the experiment fills with its measured choice per
workflow name: {name: (device loops, concurrency)}. A workflow not in the table, and a process that names none, gets
both off. EXCLUSIVE maps a workflow to the program that hangs with both settings on (e.g. a transport while loop on
some GPUs): for those the combination cannot be selected; when device loops are on, by any override, concurrency is
turned off with a warning.

Overrides, per setting: select's `loops` / `concurrency` argument (an entry point's command-line option), then
<PREFIX>_DEVICE_LOOPS / <PREFIX>_GRAPH_CONCURRENCY = 1 or 0, then the table. A value the user put in XLA_FLAGS for
either flag is left alone (except the EXCLUSIVE combination above). The tokens this module added are listed in
HEPSIMKERNELS_DEVLOOPS_OWN, which a child process inherits with XLA_FLAGS, so a child that selects another workflow
can still change them (they do not count as the user's).

XLA reads XLA_FLAGS when JAX creates its first backend. `apply()` runs once, before any backend (an experiment calls
it at package import, as for determinism): it appends a flag only when its setting is forced on (1). A workflow entry
point then calls `select(workflow)` before it creates a JAX backend. The first select of a process decides; a later
one changes a setting only with an explicit argument. A select after a JAX backend exists cannot change anything: it
is recorded as `late`, with a warning when it would have. `state()` and `concurrency_state()` give the setting, the
workflow, what decided it and the flag value XLA sees; the experiment records them through
settings.PROVENANCE_HOOKS. Standard library only.
"""
import os
import warnings

from . import settings
from .determinism import _backend_started

FLAG = "--xla_gpu_enable_command_buffer"
VALUE = "+CONDITIONAL,+WHILE"
CONCURRENCY_FLAG = "--xla_gpu_graph_enable_concurrent_region"
CONCURRENCY_VALUE = "true"
# auto mode, per workflow: (device loops, concurrent graph regions), filled by the experiment. Unlisted and None: off.
WORKFLOWS = {}
# workflows whose program hangs with device loops and concurrency both on: workflow -> what hangs (for the warnings)
EXCLUSIVE = {}
_STATE = {}
_CONCURRENCY = {}
_OWN = "HEPSIMKERNELS_DEVLOOPS_OWN"   # XLA_FLAGS tokens added here (inherited by child processes with XLA_FLAGS)


def register(workflows=None, exclusive=None):
    """Add workflow choices {name: (loops, concurrency)} and EXCLUSIVE entries {name: what hangs}."""
    WORKFLOWS.update(workflows or {})
    EXCLUSIVE.update(exclusive or {})


def _parse(name, value):
    value = value.strip().lower()
    if value in ("", "auto"):
        return "auto"
    if value in ("1", "true", "on", "yes"):
        return "on"
    if value in ("0", "false", "off", "no"):
        return "off"
    raise ValueError(f"{name} must be auto, 1 or 0, not {value!r}")


def setting():
    """<PREFIX>_DEVICE_LOOPS: "auto" (default or empty), "on" (1/true/on/yes) or "off" (0/false/off/no)."""
    return _parse(settings.name("DEVICE_LOOPS"), settings.get("DEVICE_LOOPS", "auto"))


def concurrency_setting():
    """<PREFIX>_GRAPH_CONCURRENCY: "auto" (default or empty), "on" or "off" (same spellings)."""
    return _parse(settings.name("GRAPH_CONCURRENCY"), settings.get("GRAPH_CONCURRENCY", "auto"))


def requested():
    """Device loops at import (before any workflow is named): on only when the setting forces them."""
    return setting() == "on"


def concurrency_requested():
    """Concurrency at import: on only when the setting forces it."""
    return concurrency_setting() == "on"


def _forced(name, value):
    if value in (None, "auto"):
        return None
    if value in (True, "on", "1", "true", "yes"):
        return True
    if value in (False, "off", "0", "false", "no"):
        return False
    raise ValueError(f"{name} must be on, off or auto, not {value!r}")


def wanted(workflow=None, loops=None):
    """Device loops for a workflow: loops ("on"/"off", True/False) first, then an explicit setting, then WORKFLOWS
    (unlisted or None: off)."""
    f = _forced("device loops", loops)
    if f is not None:
        return f
    s = setting()
    return s == "on" if s != "auto" else WORKFLOWS.get(workflow, (False, False))[0]


def concurrency_wanted(workflow=None, concurrency=None):
    """Concurrency for a workflow, before the EXCLUSIVE rule: the argument, then the setting, then WORKFLOWS
    (unlisted or None: off)."""
    f = _forced("graph concurrency", concurrency)
    if f is not None:
        return f
    s = concurrency_setting()
    return s == "on" if s != "auto" else WORKFLOWS.get(workflow, (False, False))[1]


def _flags():
    return os.environ.get("XLA_FLAGS", "")


def _value(flag):
    value = None
    for tok in _flags().split():
        if tok.startswith(flag + "="):
            value = tok.partition("=")[2]
    return value


def _owned():
    return set(os.environ.get(_OWN, "").split())


def _own(remove, add=()):
    own = (_owned() - set(remove)) | set(add)
    if own:
        os.environ[_OWN] = " ".join(sorted(own))
    else:
        os.environ.pop(_OWN, None)


def _user(flag):
    """Whether XLA_FLAGS has a token of this flag that this module did not add (in this process or a parent)."""
    own = _owned()
    return any(t.startswith(flag + "=") and t not in own for t in _flags().split())


def _put(flag, value, on):
    """Add or remove our own token of a flag (never a value the user set)."""
    tok = flag + "=" + value
    parts = [p for p in _flags().split() if p != tok]
    if on:
        parts.append(tok)
    os.environ["XLA_FLAGS"] = " ".join(parts)
    _own([tok], [tok] if on else ())


def _drop(flag):
    """Remove every token of a flag, ours or the user's."""
    gone = [p for p in _flags().split() if p.startswith(flag + "=")]
    os.environ["XLA_FLAGS"] = " ".join(p for p in _flags().split() if p not in gone)
    _own(gone)


def _loops_on():
    """Whether XLA_FLAGS records loops or conditionals in command buffers (our token or a user value)."""
    v = (_value(FLAG) or "").upper()
    return "WHILE" in v or "CONDITIONAL" in v


def _concurrency_on():
    return (_value(CONCURRENCY_FLAG) or "").lower() in ("true", "1")


def loops_with_concurrency():
    """Whether XLA_FLAGS has device loops and concurrent graph regions both on (the EXCLUSIVE combination); callers
    that never ran select can check it before compiling such a program."""
    return _loops_on() and _concurrency_on()


def _set(on):
    _put(FLAG, VALUE, on)


def apply():
    """Once per process, before any backend: append each flag only when its setting forces it on."""
    if _STATE:
        return dict(_STATE)
    for flag, value, on, rec in ((FLAG, VALUE, requested(), _STATE),
                                 (CONCURRENCY_FLAG, CONCURRENCY_VALUE, concurrency_requested(), _CONCURRENCY)):
        user, inherited = _user(flag), _value(flag) is not None
        if on and not user:
            _put(flag, value, True)
        rec.update(workflow=None, requested=on,
                   flag_source="user" if user else ("setting" if on else ("inherited" if inherited else "none")),
                   late=bool(on and not user and _backend_started()))
    _STATE.update(setting=setting())
    _CONCURRENCY.update(setting=concurrency_setting())
    return dict(_STATE)


def _source(arg, env):
    return "flag" if arg not in (None, "auto") else ("setting" if env != "auto" else "workflow")


def select(workflow=None, loops=None, concurrency=None):
    """The workflow's device-loop and concurrency settings, before the first JAX backend: adds or removes the flags.
    Returns the device-loop state. The first select of a process decides; a later one changes a setting only with an
    explicit argument for it. For an EXCLUSIVE workflow with device loops on, concurrency is turned off (it hangs).
    After a backend exists nothing changes (late; warnings when it would have, or when an EXCLUSIVE workflow runs
    with both)."""
    apply()
    redo_loops = _forced("device loops", loops) is not None or "decided_by" not in _STATE
    redo_conc = _forced("graph concurrency", concurrency) is not None or "decided_by" not in _CONCURRENCY
    if not (redo_loops or redo_conc):           # an earlier select (e.g. the entry point's) stands
        return dict(_STATE)
    on = wanted(workflow, loops) if redo_loops else _loops_on()
    conc = concurrency_wanted(workflow, concurrency) if redo_conc else _concurrency_on()
    if _backend_started():
        now_loops, now_conc = _loops_on(), _concurrency_on()
        if (on, conc) != (now_loops, now_conc):
            warnings.warn(f"device loops / graph concurrency for {workflow or 'this workflow'} would be "
                          f"{'on' if on else 'off'} / {'on' if conc else 'off'}, but a JAX backend already exists: "
                          "they stay as they are in this process (select before any JAX computation)",
                          RuntimeWarning, stacklevel=2)
        if workflow in EXCLUSIVE and now_loops and now_conc:
            warnings.warn(f"{workflow} runs with device loops and graph concurrency both on, which hangs "
                          f"{EXCLUSIVE[workflow]}: select before any JAX computation, or set "
                          f"{settings.name('GRAPH_CONCURRENCY')}=0", RuntimeWarning, stacklevel=2)
        if redo_loops:
            _STATE.update(workflow=workflow, late=on != now_loops)
        if redo_conc:
            _CONCURRENCY.update(workflow=workflow, late=conc != now_conc)
        return dict(_STATE)
    if redo_loops:
        if _STATE["flag_source"] != "user":
            _set(on)
            _STATE.update(requested=on, flag_source="setting" if on else "none")
        _STATE.update(workflow=workflow, late=False, decided_by="user" if _STATE["flag_source"] == "user"
                      else _source(loops, setting()))
    if redo_conc:
        if _CONCURRENCY["flag_source"] != "user":
            _put(CONCURRENCY_FLAG, CONCURRENCY_VALUE, conc)
            _CONCURRENCY.update(requested=conc, flag_source="setting" if conc else "none")
        _CONCURRENCY.update(workflow=workflow, late=False, decided_by="user" if _CONCURRENCY["flag_source"] == "user"
                            else _source(concurrency, concurrency_setting()))
        _CONCURRENCY.pop("dropped_for", None)
    if workflow in EXCLUSIVE and _loops_on() and _concurrency_on():
        warnings.warn(f"graph concurrency is off for {workflow} with device loops on ({EXCLUSIVE[workflow]} hangs "
                      "with both)", RuntimeWarning, stacklevel=2)
        _drop(CONCURRENCY_FLAG)
        _CONCURRENCY.update(requested=False, flag_source="none", dropped_for=workflow)
    return dict(_STATE)


def state():
    """Device-loop record for provenance: the setting (auto/on/off), the workflow named by select, whether loops are
    requested, where the flag came from (user, setting, none, or inherited: a parent process's select; and, after
    select, what decided it: workflow, setting, flag or user), the flag value XLA sees now, and `late` (the requested
    setting could not take effect because a JAX backend existed)."""
    s = dict(_STATE) if _STATE else {"setting": setting(), "workflow": None, "requested": requested(),
                                     "flag_source": "not applied", "late": False}
    s["xla_gpu_enable_command_buffer"] = _value(FLAG)
    return s


def concurrency_state():
    """Concurrency record for provenance, as state(), plus `dropped_for` when the EXCLUSIVE rule turned it off."""
    s = dict(_CONCURRENCY) if _CONCURRENCY else {"setting": concurrency_setting(), "workflow": None,
                                                 "requested": concurrency_requested(), "flag_source": "not applied",
                                                 "late": False}
    s["xla_gpu_graph_enable_concurrent_region"] = _value(CONCURRENCY_FLAG)
    return s
