"""eloss_jax in float32.

1. No float64 operation in the traced kernels for float32 inputs: dE/dx, the Urban sampler (looped and unrolled), its
   round-batched form, the electron sampler, the delta-ray rate and sum, with a Material and with per-step MatConsts
   built in float64 (stack_consts). An operation counts if it produces a float64 value (narrowing casts of float64
   constants or weak-typed arguments to float32 do not); JAX's own Poisson sampler inside delta_sum is not inspected.
2. float32 against float64 agreement: dE/dx and the delta-ray rate to float32 rounding; the sampled losses (independent
   keys, N = 4e5 per dtype) by mean (within 5 standard errors), P(loss == 0) (5 binomial sigma), the float32 CDF at the
   float64 q05..q99 quantiles of the non-zero losses (5 binomial sigma) and a two-sample KS test (p > 1e-3); the
   delta-ray sums by mean (5 standard errors).
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp                                                   # noqa: E402
from scipy import stats as sst                                            # noqa: E402

from hepsimkernels import eloss as E                                        # noqa: E402
from hepsimkernels import eloss_jax as EJ                                   # noqa: E402
from hepsimkernels import materials as M                                    # noqa: E402

GAS = M.Material("StrawGas", 0.001696, 158.62097145526,
                 {"Ar": 0.784057035890315, "O": 0.15700963928136, "C": 0.0589333248283256})
N = 400_000
QS = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)


def _subjaxprs(params):
    for v in params.values():
        for x in (v if isinstance(v, (tuple, list)) else (v,)):
            if hasattr(x, "eqns"):
                yield x
            elif hasattr(getattr(x, "jaxpr", None), "eqns"):
                yield x.jaxpr


def float64_ops(fn, *args):
    """Primitives of fn's jaxpr (nested jaxprs included, JAX's Poisson sampler excluded) that produce a float64
    value: float64 arithmetic always does (a mixed operation promotes through a widening cast, which is counted)."""
    bad = []

    def walk(j):
        for eqn in j.eqns:
            if any(getattr(getattr(v, "aval", None), "dtype", None) == np.float64 for v in eqn.outvars):
                bad.append(str(eqn.primitive))
            if "poisson" not in str(eqn.params.get("name", "")):
                for sub in _subjaxprs(eqn.params):
                    walk(sub)

    walk(jax.make_jaxpr(fn)(*args).jaxpr)
    return sorted(set(bad))


def _f32(*xs):
    return [jnp.asarray(x, jnp.float32) for x in xs]


P32, L32 = _f32(np.geomspace(50.0, 1e4, 256), np.linspace(0.5, 20.0, 256))
T32 = jnp.asarray(np.geomspace(1.0, 1e3, 256), jnp.float32)
KEY = jax.random.key(11)
MIXED = EJ.stack_consts([GAS, M.POLYSTYRENE, M.ALUMINIUM], np.arange(256) % 3)   # float64 per-step arrays


@pytest.mark.parametrize("mat", [GAS, MIXED], ids=["material", "stacked_consts"])
@pytest.mark.parametrize("kernel", ["dedx", "sample", "sample_unrolled", "rounds", "electron", "delta_rate",
                                    "delta_sum"])
def test_float32_kernels_hold_no_float64_operation(kernel, mat):
    fns = {
        "dedx": lambda p: EJ.dedx_restricted(mat, p, 1e-3),
        "sample": lambda p, ln: EJ.sample_loss(KEY, mat, p, ln, 1e-3),
        "sample_unrolled": lambda p, ln: EJ._sample(KEY, EJ.consts(mat), p, ln, jnp.float32(1e-3),
                                                    jnp.float32(E.MMU), unroll=True),
        "rounds": lambda p, ln: EJ.sample_loss_rounds(KEY, mat, p, ln, 1e-3),
        "electron": lambda t, ln: EJ.sample_loss_electron(KEY, mat, t, ln, 0.1, ln * jnp.float32(1e-3)),
        "delta_rate": lambda p: EJ.delta_rate(mat, p, 0.1),
        "delta_sum": lambda p, ln: EJ.delta_sum(KEY, mat, p, ln, 0.1),
    }
    args = {"dedx": (P32,), "delta_rate": (P32,), "electron": (T32, L32)}.get(kernel, (P32, L32))
    assert float64_ops(fns[kernel], *args) == []
    assert fns[kernel](*args).dtype == jnp.float32


@pytest.mark.parametrize("mat", [GAS, M.POLYSTYRENE, M.ALUMINIUM, M.TUNGSTEN], ids=lambda m: m.name)
def test_dedx_and_delta_rate_float32_match_float64(mat):
    p = np.geomspace(30.0, 1e5, 2000)
    for tcut in (990e-6, 0.0872, 1e9):
        d64 = np.asarray(EJ.dedx_restricted(mat, jnp.asarray(p), tcut))
        d32 = np.asarray(EJ.dedx_restricted(mat, jnp.asarray(p, jnp.float32), tcut))
        np.testing.assert_allclose(d32, d64, rtol=2e-5)
    tcut = 0.1
    r64 = np.asarray(EJ.delta_rate(mat, jnp.asarray(p), tcut))
    r32 = np.asarray(EJ.delta_rate(mat, jnp.asarray(p, jnp.float32), tcut))
    _, _, _, _, tmax = (np.asarray(a) for a in EJ.kinematics(jnp.asarray(p)))
    away = tmax > 1.05 * tcut            # near the threshold the rate is a difference of nearly equal terms
    np.testing.assert_allclose(r32[away], r64[away], rtol=2e-4)
    assert np.all(r32[tmax < 0.999 * tcut] == 0)


# (label, material, p [MeV/c], length [mm], tcut [MeV]): the Urban and Gaussian regimes (every branch, Gamma
# included, is traced in the float64-operation test above)
POINTS = [
    ("gas 990eV 1mm 3GeV (Urban)", GAS, 3000.0, 1.0, 990e-6),
    ("gas 990eV 10mm 300MeV (Urban)", GAS, 300.0, 10.0, 990e-6),
    ("polystyrene 87keV 20mm 1GeV (Urban)", M.POLYSTYRENE, 1000.0, 20.0, 0.0872),
    ("aluminium no cut 0.05mm 1GeV (Urban)", M.ALUMINIUM, 1000.0, 0.05, 1e9),
    ("aluminium no cut 3mm 60MeV (Gauss)", M.ALUMINIUM, 60.0, 3.0, 1e9),
]


def _compare(x32, x64):
    x32, x64 = np.asarray(x32, float), np.asarray(x64, float)
    se = np.hypot(x32.std() / np.sqrt(x32.size), x64.std() / np.sqrt(x64.size))
    assert abs(x32.mean() - x64.mean()) <= 5 * se, (x32.mean(), x64.mean(), se)
    z32, z64 = np.mean(x32 == 0), np.mean(x64 == 0)
    pz = 0.5 * (z32 + z64)
    assert abs(z32 - z64) <= 5 * np.sqrt(max(pz * (1 - pz), 1e-12) * 2 / x32.size) + 1e-12, (z32, z64)
    nz32, nz64 = x32[x32 > 0], x64[x64 > 0]
    if nz64.size > 1000:
        q64 = np.quantile(nz64, QS)
        cdf32 = np.array([np.mean(nz32 <= q) for q in q64])
        qs = np.asarray(QS)
        tol = 5 * np.sqrt(qs * (1 - qs) * (1 / nz32.size + 1 / nz64.size))
        assert np.all(np.abs(cdf32 - qs) <= tol), (cdf32, qs)
        assert sst.ks_2samp(nz32, nz64).pvalue > 1e-3


@pytest.mark.parametrize("point", POINTS, ids=[p[0] for p in POINTS])
def test_sampled_loss_float32_agrees_with_float64(point):
    _, mat, p, length, tcut = point
    k32, k64 = jax.random.split(jax.random.key(2026))
    x64 = EJ.sample_loss(k64, mat, jnp.full(N, p), jnp.full(N, length), tcut)
    x32 = EJ.sample_loss(k32, mat, jnp.full(N, p, jnp.float32), jnp.full(N, length, jnp.float32), tcut)
    assert x32.dtype == jnp.float32
    _compare(x32, x64)
    r32 = EJ.sample_loss_rounds(k32, mat, jnp.full(N, p, jnp.float32), jnp.full(N, length, jnp.float32), tcut)
    _compare(r32, x64)


def test_electron_loss_float32_agrees_with_float64():
    k32, k64 = jax.random.split(jax.random.key(7))
    T, length = 100.0, 5.0
    mean = float(E.dedx_restricted(GAS, np.sqrt(T * (T + 2 * E.ME)), 0.1, E.ME)) * length
    x64 = EJ.sample_loss_electron(k64, GAS, jnp.full(N, T), jnp.full(N, length), 0.1, jnp.full(N, mean))
    x32 = EJ.sample_loss_electron(k32, GAS, jnp.full(N, T, jnp.float32), jnp.full(N, length, jnp.float32), 0.1,
                                  jnp.full(N, mean, jnp.float32))
    _compare(x32, x64)


def test_delta_sum_float32_agrees_with_float64():
    k32, k64 = jax.random.split(jax.random.key(5))
    n, p, length = 200_000, 1000.0, 20.0
    s64 = np.asarray(EJ.delta_sum(k64, M.POLYSTYRENE, jnp.full(n, p), jnp.full(n, length), 0.0872))
    s32 = np.asarray(EJ.delta_sum(k32, M.POLYSTYRENE, jnp.full(n, p, jnp.float32), jnp.full(n, length, jnp.float32),
                                  0.0872), float)
    se = np.hypot(s32.std(), s64.std()) / np.sqrt(n)
    assert abs(s32.mean() - s64.mean()) <= 5 * se
