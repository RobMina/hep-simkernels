"""Command-buffer settings (hepsimkernels.devloops): importing the package appends the device-loop and
concurrent-region flags only when their settings force them on (1); a workflow's select (auto by default) then sets
both from the registered per-workflow table, with explicit overrides, user XLA_FLAGS values left alone, and an
EXCLUSIVE workflow never running with both on. Each case runs in a subprocess because the settings act before the
first JAX backend."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
OWN = "HEPSIMKERNELS_DEVLOOPS_OWN"
CLEAR = ("XLA_FLAGS", "HEPSIMK_DEVICE_LOOPS", "HEPSIMK_GRAPH_CONCURRENCY", "HEPSIMK_DEVICE_DETERMINISTIC",
         "HEPSIMKERNELS_ENV_PREFIX", OWN)
LOOPS = "--xla_gpu_enable_command_buffer=+CONDITIONAL,+WHILE"
CONC = "--xla_gpu_graph_enable_concurrent_region=true"
TABLE = ("d.register({'A': (True, True), 'B': (False, True), 'C': (True, False), 'D': (False, False)}, "
         "{'B': 'the toy loop'})\n")


def run(code, **env):
    e = {k: v for k, v in os.environ.items() if k not in CLEAR}
    e.update({"PYTHONPATH": str(ROOT), "HEPSIMK_DEVICE_DETERMINISTIC": "0", **env})
    return subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True, timeout=300)


def probe(calls=(), jax_first=False, **env):
    code = ("import json, os, warnings, hepsimkernels\nfrom hepsimkernels import devloops as d\n" + TABLE
            + ("import jax\njax.devices()\n" if jax_first else "") +
            "with warnings.catch_warnings(record=True) as w:\n    warnings.simplefilter('always')\n    pass\n"
            + "".join(f"    d.select{c}\n" for c in calls) +
            "print(json.dumps({'flags': os.environ.get('XLA_FLAGS') or '', 'loops': d.state(),\n"
            f"                  'own': os.environ.get({OWN!r}, ''),\n"
            "                  'conc': d.concurrency_state(), 'warnings': [str(x.message) for x in w]}))")
    r = run(code, **env)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def toks(out):
    return out["flags"].split()


def test_import_appends_nothing_by_default():
    out = probe(XLA_FLAGS="--a=1")
    assert out["flags"] == "--a=1"
    assert out["loops"]["requested"] is False and out["loops"]["setting"] == "auto"
    assert out["conc"]["requested"] is False and out["conc"]["setting"] == "auto"


@pytest.mark.parametrize("on", ["1", "true", "on"])
def test_import_appends_forced_flags(on):
    out = probe(XLA_FLAGS="--a=1", HEPSIMK_DEVICE_LOOPS=on, HEPSIMK_GRAPH_CONCURRENCY=on)
    assert out["flags"] == f"--a=1 {LOOPS} {CONC}"
    assert out["loops"]["flag_source"] == "setting" and out["conc"]["flag_source"] == "setting"


@pytest.mark.parametrize("name", ["HEPSIMK_DEVICE_LOOPS", "HEPSIMK_GRAPH_CONCURRENCY"])
def test_bad_value_refused(name):
    r = run("import hepsimkernels", **{name: "maybe"})
    assert r.returncode != 0 and name in r.stderr


def test_prefix_and_determinism_order():
    out = probe(XLA_FLAGS="", HEPSIMKERNELS_ENV_PREFIX="EXP", EXP_DEVICE_LOOPS="1", EXP_DEVICE_DETERMINISTIC="1",
                HEPSIMK_DEVICE_LOOPS="0")
    assert out["flags"] == f"--xla_gpu_autotune_level=0 {LOOPS}"


@pytest.mark.parametrize("workflow, loops, conc", [("A", True, True), ("B", False, True), ("C", True, False),
                                                   ("D", False, False), ("other", False, False), (None, False, False)])
def test_auto_follows_the_table(workflow, loops, conc):
    out = probe([f"({workflow!r})"], XLA_FLAGS="--a=1")
    assert (LOOPS in toks(out)) is loops and (CONC in toks(out)) is conc and "--a=1" in toks(out)
    for rec, on in ((out["loops"], loops), (out["conc"], conc)):
        assert rec["workflow"] == workflow and rec["requested"] is on
        assert rec["decided_by"] == "workflow" and rec["late"] is False
    assert out["warnings"] == []


@pytest.mark.parametrize("env, arg, on", [("1", None, True), ("0", None, False), ("auto", "on", True),
                                          ("auto", "off", False), ("0", "on", True), ("1", "off", False)])
def test_explicit_setting_and_argument_override_the_table(env, arg, on):
    workflow = "D" if on else "A"
    out = probe([f"({workflow!r}, {arg!r}, {arg!r})"], HEPSIMK_DEVICE_LOOPS=env, HEPSIMK_GRAPH_CONCURRENCY=env)
    assert (LOOPS in toks(out)) is on and (CONC in toks(out)) is on
    assert out["loops"]["decided_by"] == out["conc"]["decided_by"] == ("flag" if arg else "setting")


def test_the_first_select_stands_unless_forced():
    out = probe(['("C", "on")', '("C")'])
    assert out["loops"]["requested"] is True and out["loops"]["decided_by"] == "flag"
    out = probe(['("B")', '("A")'])
    assert toks(out) == [CONC] and out["loops"]["workflow"] == "B" and out["conc"]["workflow"] == "B"
    out = probe(['("A")', '("A", None, "off")'])
    assert toks(out) == [LOOPS] and out["conc"]["decided_by"] == "flag"


def test_user_values_stay():
    flags = "--xla_gpu_enable_command_buffer=FUSION --xla_gpu_graph_enable_concurrent_region=false"
    for wf in ("A", "C"):
        out = probe([f"({wf!r})"], XLA_FLAGS=flags)
        assert out["flags"] == flags
        assert out["loops"]["flag_source"] == "user" and out["conc"]["flag_source"] == "user"


def test_user_values_are_decided_by_the_user():
    out = probe(['("C")', '("C", "off", "on")'], XLA_FLAGS=f"{LOOPS} {CONC}")
    assert toks(out) == [LOOPS, CONC] and out["own"] == ""
    assert out["loops"]["decided_by"] == out["conc"]["decided_by"] == "user"


def test_a_child_process_can_reselect_the_parents_flags():
    parent = probe(['("A")'])
    assert toks(parent) == [LOOPS, CONC] and sorted(parent["own"].split()) == sorted([LOOPS, CONC])
    idle = probe([], XLA_FLAGS=parent["flags"], **{OWN: parent["own"]})               # inherited, no select
    assert toks(idle) == [LOOPS, CONC] and idle["loops"]["flag_source"] == idle["conc"]["flag_source"] == "inherited"
    child = probe(['("C")'], XLA_FLAGS=parent["flags"], **{OWN: parent["own"]})
    assert toks(child) == [LOOPS] and child["own"] == LOOPS
    assert child["conc"]["flag_source"] == "none" and child["conc"]["decided_by"] == "workflow"
    child = probe(['("D")'], XLA_FLAGS=f"--a=1 {parent['flags']}", **{OWN: parent["own"]})
    assert toks(child) == ["--a=1"] and child["own"] == ""


def test_a_select_after_the_backend_exists_is_late_and_warned():
    pytest.importorskip("jax")
    out = probe(['("A")'], jax_first=True, JAX_PLATFORMS="cpu")
    assert any("already exists" in m for m in out["warnings"])
    assert out["loops"]["late"] is True and out["conc"]["late"] is True and toks(out) == []


@pytest.mark.parametrize("calls, env", [
    (['("B", "on", "on")'], {}),
    (['("B")'], {"HEPSIMK_DEVICE_LOOPS": "1", "HEPSIMK_GRAPH_CONCURRENCY": "1"}),
    (['("B")', '("B", "on", "on")'], {}),
])
def test_exclusive_with_loops_drops_concurrency_with_a_warning(calls, env):
    out = probe(calls, **env)
    assert LOOPS in toks(out) and CONC not in toks(out)
    assert out["conc"]["dropped_for"] == "B" and out["conc"]["requested"] is False
    assert any("the toy loop hangs with both" in m for m in out["warnings"])


def test_exclusive_user_values_are_not_exempt_and_others_keep_both():
    out = probe(['("B")'], XLA_FLAGS=f"--xla_gpu_enable_command_buffer=FUSION,+WHILE {CONC}")
    assert toks(out) == ["--xla_gpu_enable_command_buffer=FUSION,+WHILE"] and out["conc"]["dropped_for"] == "B"
    out = probe(['("A", "on", "on")'], HEPSIMK_GRAPH_CONCURRENCY="1")
    assert LOOPS in toks(out) and CONC in toks(out) and out["warnings"] == []


def test_late_exclusive_select_with_both_on_warns_of_the_hang():
    pytest.importorskip("jax")
    out = probe(['("B")'], jax_first=True, JAX_PLATFORMS="cpu", HEPSIMK_DEVICE_LOOPS="1", HEPSIMK_GRAPH_CONCURRENCY="1")
    assert any("hangs the toy loop" in m and "HEPSIMK_GRAPH_CONCURRENCY=0" in m for m in out["warnings"])


@pytest.mark.parametrize("flags, both", [(f"{LOOPS} {CONC}", True), (LOOPS, False), (CONC, False), ("", False),
                                         ("--xla_gpu_enable_command_buffer=FUSION", False)])
def test_loops_with_concurrency(monkeypatch, flags, both):
    from hepsimkernels import devloops
    monkeypatch.setenv("XLA_FLAGS", flags)
    assert devloops.loops_with_concurrency() is both
