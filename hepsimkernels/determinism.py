"""Run-to-run determinism of the GPU (XLA) kernels: <PREFIX>_DEVICE_DETERMINISTIC=1 (default) or 0
(hepsimkernels.settings).

XLA autotunes each fused GPU kernel when it is compiled: it times candidate code generators and tile shapes and keeps
the fastest. On a shared or busy GPU the timings, and so the choices, change from process to process; different
choices sum in a different order, and float results then differ in the last bits (in float32 this can move a discrete
outcome, e.g. a threshold crossing). With the setting on, `--xla_gpu_autotune_level=0` is appended to XLA_FLAGS: XLA
uses its default kernel configuration for the device instead of timing candidates, so the same program gives the
same result in every process on one GPU model. It has no effect on CPU backends.

Turning autotuning off is enough for kernels without a floating-point scatter-add. A scatter-add on a GPU sums the
values that land on one element with atomics, in an order that is not fixed, so its float result may differ in the
last bits between runs. Three device paths use one, and a fourth used to:
- the CRV waveform synthesis in scatter mode (`mixing.device_crv._synth_scatter`, the W6 default): 24 same-seed pairs
  of W6 runs (240 batches, A100, autotuning off, float32 and float64) gave bit-identical outputs. That is a measured
  repeatability, not a guarantee;
- the calorimeter waveforms (`calofastsim.device_chain._waveforms`): not yet checked;
- the device navigator's per-label chord columns (`navigator_jax.DeviceNavigator.columns`, through `_labels`, a
  scatter-add with labels repeated within a lane): not checked (the step transport does not use it);
- the step transport's per-track material columns (`world_jax.column_grid` above `StepTransport.GRID_MIN` pieces,
  `world_jax.column` below) are no longer one: they sum in fixed point as int64 (world_jax module docstring), so they
  no longer depend on the summation order (measured: the same bits run to run, and on a V100 and a Blackwell card).
  As float scatter-adds they made two runs of the same code and seed differ by float rounding (a CRV cosmic design
  chain's entry transport: 8-15 of 29k muons a few ulps apart on one GPU, more between GPU models; downstream, a
  range-out point and a muon's miss probability moved).

`--xla_gpu_deterministic_ops=true` makes every scatter-add ordered, and so every run on one GPU model bit for bit. It is
off by default and this module never sets it: validation runs and paired A/B comparisons put it in XLA_FLAGS themselves
(a value there is left alone). Measured costs: the CRV cosmic design chain's below stage is 1.5x (float32) to 1.65x
(float64) slower warm on a V100, and its cold compile 10-13x longer (~4-5 min instead of ~23 s); the CRV SiPM stage,
with its integer scatters, 3.3x slower (the CRV device-precision doc).

Between GPU models, float64 results are the same bits (measured: 22 elementwise primitives, and a CRV cosmic design
chain with its entry transport, replicas and scores, on a V100 and a Blackwell card). float32 results can differ,
because the compiler can generate different code for each architecture. Two float32 cases were measured (JAX 0.11.2).
None of the XLA flags tried turns off the first; for the second, only disabling all ptxas optimization does:
- a row reduction with a broadcast consumer, such as `u / norm(u)`: on the Blackwell card XLA fuses it into a Triton
  kernel, while on the V100 (where XLA did not choose a Triton fusion) its result equals XLA's own loop emitter's.
  About 10% of float32 rows differ, by up to 4 ulps. `lax.optimization_barrier` on the norm keeps the loop emitter
  on both;
- a float32 `x * y + u` in a loop kernel: on the Blackwell card the results match a fused multiply-add on 2 of every
  4 elements (index mod 4 in {0, 1}), while the V100 rounds both operations on every element. Only ptxas -O0
  (`--xla_gpu_disable_gpuasm_optimizations=true`) removes it.
float32 runs on different GPU models are therefore equivalent, not bit for bit. Compare them with a tolerance of a few
float32 ulps per value. In the CRV cosmic design chain (float32, with `--xla_gpu_deterministic_ops=true`), 24 of ~29k
muons differed between the two cards, their directions by 1-2 ulps.

XLA reads XLA_FLAGS when JAX creates its first backend, so `apply()` runs when the `hepsimkernels` package is imported;
every device module of the fast simulation imports it before using JAX. A value the user already put in XLA_FLAGS for
the same flag is left alone. `state()` (recorded by `precision.provenance()`) says whether the flag is set and whether
a JAX backend existed already when it was appended (then it took no effect in this process). Standard library only.
"""
import os
import sys

FLAG = "--xla_gpu_autotune_level"
VALUE = "0"
_STATE = {}


def requested():
    """The setting: <PREFIX>_DEVICE_DETERMINISTIC, on unless "0" (or "false"/"off"/"no")."""
    from . import settings
    value = (settings.get("DEVICE_DETERMINISTIC", "1") or "").strip().lower()
    if value not in ("1", "0", "true", "false", "on", "off", "yes", "no", ""):
        raise ValueError(f"{settings.name('DEVICE_DETERMINISTIC')} must be 1 or 0, not {value!r}")
    return value not in ("0", "false", "off", "no")


def _backend_started():
    xb = sys.modules.get("jax._src.xla_bridge")
    check = getattr(xb, "backends_are_initialized", None)
    try:
        return bool(check()) if check else False
    except Exception:
        return False


def apply():
    """Append the XLA determinism flag to XLA_FLAGS when the setting is on (once per process)."""
    if _STATE:
        return dict(_STATE)
    flags = os.environ.get("XLA_FLAGS", "")
    user = FLAG in flags
    on = requested()
    if on and not user:
        os.environ["XLA_FLAGS"] = (flags + " " if flags.strip() else "") + FLAG + "=" + VALUE
    _STATE.update(requested=on, flag_source="user" if user else ("setting" if on else "none"),
                  late=bool(on and not user and _backend_started()))
    return dict(_STATE)


def state():
    """Determinism record for provenance: the setting, where the flag came from, the flag value XLA sees now, and
    `late` (appended after a JAX backend already existed, so not in effect for this process)."""
    s = dict(_STATE) if _STATE else {"requested": requested(), "flag_source": "not applied", "late": False}
    value = None
    for tok in os.environ.get("XLA_FLAGS", "").split():
        if tok.startswith(FLAG):
            value = tok.partition("=")[2]
    s["xla_gpu_autotune_level"] = value
    return s
