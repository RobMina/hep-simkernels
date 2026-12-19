"""Test hooks: float64 device kernels (the suites check exact device-versus-NumPy parity, which holds in float64 only;
float32 has its own subprocess tests), no GPU memory preallocation, JAX caches released per module,
@pytest.mark.nightly / slow / weekly opt-in (--runnightly, --runslow, --runweekly), @pytest.mark.pr_params, the
pull-request CI tiers of ci_tiers.txt (nightly; floor, skipped under --floor-pins; current, skipped under
--current-pins); and the example experiment's
materials registered (example_materials)."""
import gc
import os
import re
import sys

import pytest

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("HEPSIMK_DEVICE_FLOAT", "float64")
if "hepsimkernels.precision" in sys.modules and sys.modules["hepsimkernels.precision"].NAME != os.environ["HEPSIMK_DEVICE_FLOAT"]:
    raise RuntimeError("hepsimkernels.precision was imported before the test hooks")

sys.path.insert(0, os.path.dirname(__file__))
import example_materials  # noqa: E402,F401  (registers the example experiment's materials)


def pytest_addoption(parser):
    parser.addoption("--runnightly", action="store_true", default=False,
                     help="also run @pytest.mark.nightly tests (moved out of pull-request CI for time; nightly.yml)")
    parser.addoption("--floor-pins", action="store_true", default=False,
                     help="floor-pins pull-request job: skip the 'floor' entries of ci_tiers.txt (unless --runnightly)")
    parser.addoption("--current-pins", action="store_true", default=False,
                     help="current-pins pull-request job: skip the 'current' entries of ci_tiers.txt "
                          "(unless --runnightly)")
    parser.addoption("--runslow", action="store_true", default=False,
                     help="also run @pytest.mark.slow statistical validations (large samples, GB-scale memory)")
    parser.addoption("--runweekly", action="store_true", default=False,
                     help="also run @pytest.mark.weekly validations (tens of minutes; not selected by --runslow)")


def pytest_configure(config):
    config.addinivalue_line("markers", "nightly: full test too long for pull-request CI; skipped unless --runnightly")
    config.addinivalue_line("markers",
                            "floor_deferred: ci_tiers.txt 'floor' entry; skipped under --floor-pins unless --runnightly")
    config.addinivalue_line("markers", "current_deferred: ci_tiers.txt 'current' entry; skipped under --current-pins "
                                       "unless --runnightly")
    config.addinivalue_line("markers", "slow: large-sample statistical validation; skipped unless --runslow")
    config.addinivalue_line("markers", "pr_params(*ids): parameter ids kept per PR; the other ids are slow")
    config.addinivalue_line("markers", "weekly: validation too long for the nightly run; skipped unless --runweekly")


CI_TIERS = os.path.join(os.path.dirname(__file__), "ci_tiers.txt")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _ci_tiers():
    """(tier, node id) entries of ci_tiers.txt."""
    entries = []
    with open(CI_TIERS) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                tier, _, node = line.partition(" ")
                if tier not in ("nightly", "floor", "current", "pr") or not node.strip():
                    raise pytest.UsageError(f"ci_tiers.txt: bad line {line!r}")
                entries.append((tier, node.strip()))
    return entries


def _repo_id(item):
    """The item's node id with its file relative to the repository (tests/...::name[params]), whatever the rootdir."""
    rel = os.path.relpath(str(item.path), REPO).replace(os.sep, "/")
    return rel + "::" + item.nodeid.split("::", 1)[1] if "::" in item.nodeid else rel


def _node_matcher(node):
    """Matcher of a ci_tiers.txt node id: "*" matches any run of characters, everything else is literal; an id without
    a [parameter id] also matches every parameter of the test."""
    rx = re.compile(re.escape(node).replace(r"\*", ".*") + (r"(\[.*)?" if not node.endswith("]") else ""))
    return lambda i: rx.fullmatch(i) is not None


def _apply_ci_tiers(items, check):
    """Mark the items listed in ci_tiers.txt nightly, floor_deferred or current_deferred ('pr' entries are exceptions to
    the nightly ones); with check, an entry of a collected file must match (off when the command line names single
    tests, which collects only part of a file). An item deferred in both pull-request jobs is an error: it would run
    in neither."""
    ids = [(_repo_id(item), item) for item in items]
    files = {i.split("::")[0] for i, _ in ids}
    marks, kept = [], set()
    for tier, node in _ci_tiers():
        match = _node_matcher(node)
        hits = [item for i, item in ids if match(i)]
        if check and not hits and node.split("::")[0] in files:
            raise pytest.UsageError(f"ci_tiers.txt: {node} matches no test (renamed?)")
        if tier == "pr":
            kept.update(id(item) for item in hits)
        else:
            mark = {"nightly": pytest.mark.nightly, "floor": pytest.mark.floor_deferred,
                    "current": pytest.mark.current_deferred}[tier]
            marks += [(item, mark) for item in hits]
    deferred = {}
    for item, mark in marks:
        if not (mark.name == "nightly" and id(item) in kept):
            item.add_marker(mark)
            if mark.name != "nightly":
                deferred.setdefault(id(item), set()).add(mark.name)
                if len(deferred[id(item)]) == 2:
                    raise pytest.UsageError(f"ci_tiers.txt: {_repo_id(item)} is both 'floor' and 'current'")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    _apply_ci_tiers(items, check=not any("::" in str(a) for a in config.args))
    for item in items:
        keep = item.get_closest_marker("pr_params")
        callspec = getattr(item, "callspec", None)
        if keep is not None and callspec is not None and callspec.id not in keep.args:
            item.add_marker(pytest.mark.slow)
    selected = config.getoption("-m") or ""
    runslow = config.getoption("--runslow") or "slow" in selected
    runweekly = config.getoption("--runweekly") or "weekly" in selected
    runnightly = config.getoption("--runnightly") or "nightly" in selected
    skip_slow = pytest.mark.skip(reason="slow validation: run with --runslow")
    skip_weekly = pytest.mark.skip(reason="weekly validation: run with --runweekly")
    skip_nightly = pytest.mark.skip(reason="nightly test: run with --runnightly")
    skip_floor = pytest.mark.skip(reason="deferred in the floor-pins PR job: run with --runnightly")
    skip_current = pytest.mark.skip(reason="deferred in the current-pins PR job: run with --runnightly")
    floor_pins = config.getoption("--floor-pins")
    current_pins = config.getoption("--current-pins")
    for item in items:
        if "weekly" in item.keywords:
            if not runweekly:
                item.add_marker(skip_weekly)
        elif "slow" in item.keywords and not runslow:
            item.add_marker(skip_slow)
        elif "nightly" in item.keywords and not runnightly:
            item.add_marker(skip_nightly)
        elif "floor_deferred" in item.keywords and floor_pins and not runnightly:
            item.add_marker(skip_floor)
        elif "current_deferred" in item.keywords and current_pins and not runnightly:
            item.add_marker(skip_current)


@pytest.fixture(autouse=True, scope="module")
def _release_jax_caches():
    """Drop compiled programs and their buffers when a test module finishes."""
    yield
    jax = sys.modules.get("jax")
    if jax is not None:
        jax.clear_caches()
    gc.collect()
