"""ebrem_rel_jax against the NumPy reference ebrem_rel: the DCS, loss and cross sections to rounding in float64 and to
1e-4 (3e-4 for the DCS) in float32, also at the process level (ebrem above 1 GeV); sampled photon energies, element
shares and 2BS / Tsai angles by two-sample KS in both dtypes; no float64 operation in a float32 trace; nothing that
leaves the device; no lane left open."""
import numpy as np
import pytest
from scipy import stats as sst

jax = pytest.importorskip("jax")
import jax.numpy as jnp                                                   # noqa: E402

from hepsimkernels import ebrem as B                                       # noqa: E402
from hepsimkernels import ebrem_rel as R                                   # noqa: E402
from hepsimkernels import ebrem_rel_jax as RJ                              # noqa: E402
from hepsimkernels import materials as M                                   # noqa: E402
from hepsimkernels.device import audit                                     # noqa: E402

LAR = M.Material("G4_lAr", 1.396, 188.0, {"Ar": 1.0})
FE = M.Material("G4_Fe", 7.874, 286.0, {"Fe": 1.0})
W = M.TUNGSTEN
PS = M.POLYSTYRENE
KCUT = 1.0
MATS = [LAR, FE, W, PS]
TAB = RJ.table(MATS, KCUT)
TS = np.geomspace(1.5e3, 1e7, 24)
# Two-sample KS tests: 22 in this file at fixed seeds, 1e-3 each (a model or port error at 1e5 draws gives p far below
# this). The sampler seeds were changed once, from key 9 / rng 10, where the polystyrene 20 GeV float64 ln k test
# gave p = 1.5e-4: 5 fresh seeds x polystyrene at 2, 20 and 1000 GeV x both dtypes (ln k combined and per element)
# gave a smallest p of 0.05 in 90 tests, so the low value was a fluctuation. Do not change seeds to make a test pass.
P_MIN = 1e-3


def _lanes(imat):
    return np.full(TS.size, imat, np.int32)


@pytest.mark.parametrize("imat", range(len(MATS)), ids=[m.name for m in MATS])
def test_jax_dcs_loss_and_xsec_match_numpy(imat):
    mat = MATS[imat]
    for frac in (1e-4, 0.03, 0.5, 0.999):
        k = frac * TS
        ref = R.kdsdk(mat, k, TS)
        np.testing.assert_allclose(np.asarray(RJ.kdsdk(TAB, _lanes(imat), jnp.asarray(k), jnp.asarray(TS))), ref,
                                   rtol=1e-12)
        k32 = RJ.kdsdk(TAB, _lanes(imat), jnp.asarray(k, jnp.float32), jnp.asarray(TS, jnp.float32))
        assert k32.dtype == jnp.float32
        np.testing.assert_allclose(np.asarray(k32), ref, rtol=3e-4)
    for kc in (KCUT, 1e9):
        ref = R.dedx_restricted(mat, TS, kc)
        np.testing.assert_allclose(np.asarray(RJ.dedx_restricted(TAB, _lanes(imat), jnp.asarray(TS), kc)), ref,
                                   rtol=1e-11)
        np.testing.assert_allclose(np.asarray(RJ.dedx_restricted(TAB, _lanes(imat), jnp.asarray(TS, jnp.float32),
                                                                 kc)), ref, rtol=1e-4)
    ref = R.xsec_per_mm(mat, TS, KCUT)
    np.testing.assert_allclose(np.asarray(RJ.xsec_per_mm(TAB, _lanes(imat), jnp.asarray(TS))), ref, rtol=1e-11)
    np.testing.assert_allclose(np.asarray(RJ.xsec_per_mm(TAB, _lanes(imat), jnp.asarray(TS, jnp.float32))), ref,
                               rtol=1e-4)
    ref = R.xsec_per_mm(mat, TS, KCUT, kmax=0.1 * TS)
    np.testing.assert_allclose(np.asarray(RJ.xsec_per_mm(TAB, _lanes(imat), jnp.asarray(TS), kmax=0.1 * TS)), ref,
                               rtol=1e-10)
    # the process level above 1 GeV
    np.testing.assert_allclose(np.asarray(RJ.xsec_per_mm(TAB, _lanes(imat), jnp.asarray(TS), smooth=True)),
                               B.xsec_per_mm(mat, TS, KCUT), rtol=1e-11)
    np.testing.assert_allclose(np.asarray(RJ.dedx_restricted(TAB, _lanes(imat), jnp.asarray(TS), smooth=True)),
                               B.dedx_restricted(mat, TS, KCUT), rtol=1e-11)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32], ids=["f64", "f32"])
@pytest.mark.parametrize("imat,T", [(2, 1e4), (2, 1e6), (0, 5e3), (3, 2e4)], ids=["W-10GeV", "W-1TeV", "lAr-5GeV",
                                                                                   "PS-20GeV"])
def test_jax_sampler_matches_numpy(imat, T, dtype):
    n = 100_000
    out = RJ.interact(jax.random.key(3000), TAB, jnp.full(n, imat, jnp.int32), jnp.full(n, T, dtype),
                      jnp.tile(jnp.asarray([0.0, 0.0, 1.0], dtype), (n, 1)))
    assert not bool(jnp.any(out["open"])) and out["k"].dtype == dtype
    k_ref, z_ref = R.sample_k(np.random.default_rng(1000), MATS[imat], np.full(n, T), KCUT, return_z=True)
    k = np.asarray(out["k"], float)
    assert sst.ks_2samp(np.log(k), np.log(k_ref)).pvalue > P_MIN
    if imat == 3:                            # the compound: element shares, then ln k per element
        z = np.asarray(out["z"])
        assert abs(np.mean(z == 1) - np.mean(z_ref == 1)) < 5 * np.sqrt(0.25 * 2 / n)
        for zz in (1, 6):
            assert sst.ks_2samp(np.log(k[z == zz]), np.log(k_ref[z_ref == zz])).pvalue > P_MIN, zz
    omc_ref = R.angle_2bs(np.random.default_rng(1001), np.full(n, T), k_ref, z_ref)[1]
    omc = np.asarray(out["omc_gamma"], float)
    assert np.all(omc >= 0)                  # float32: a uniform draw at its minimum gives 1 - cos = 0 (p ~ 1e-7)
    assert sst.ks_2samp(np.log(np.maximum(omc, 1e-30)), np.log(omc_ref)).pvalue > P_MIN
    assert np.allclose(np.linalg.norm(np.asarray(out["dir_parent"], float), axis=1), 1, atol=1e-5)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32], ids=["f64", "f32"])
def test_jax_tsai_angle_matches_numpy(dtype):
    n, T = 100_000, 3e4
    from hepsimkernels.gammasec import tsai_angle
    _, omc, op = RJ.photon_angle(jax.random.key(1), jnp.full(n, T, dtype), jnp.full(n, 10.0, dtype),
                                 jnp.full(n, 74.0, dtype), "tsai")
    assert not bool(jnp.any(op))
    omc_ref = tsai_angle(np.random.default_rng(2), np.full(n, T))[1]
    assert sst.ks_2samp(np.log(np.maximum(np.asarray(omc, float), 1e-30)), np.log(omc_ref)).pvalue > P_MIN


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32], ids=["f64", "f32"])
def test_2bs_angle_accepts_up_to_100_tev_in_hydrogen(dtype):
    """Z = 1 at 100 TeV: the 2BS rejection must not underflow (fz / (1 + y)^2 is below FLT_MIN there)."""
    n = 4096
    _, omc, op = RJ.photon_angle(jax.random.key(3), jnp.full(n, 1e8, dtype), jnp.full(n, 1e6, dtype),
                                 jnp.full(n, 1.0, dtype), "2bs")
    assert not bool(jnp.any(op)) and bool(jnp.all(jnp.isfinite(omc)))


def _float64_ops(fn, *args):
    """Primitives of fn's jaxpr (nested jaxprs included) that produce a float64 value. Narrowing the float64 table to
    float32 is allowed; float64 arithmetic always produces float64 (a mixed operation promotes through a widening cast,
    which is counted)."""
    bad = []

    def walk(j):
        for eqn in j.eqns:
            if any(getattr(getattr(v, "aval", None), "dtype", None) == np.float64 for v in eqn.outvars):
                bad.append(str(eqn.primitive))
            for v in eqn.params.values():
                for x in (v if isinstance(v, (tuple, list)) else (v,)):
                    sub = x if hasattr(x, "eqns") else getattr(x, "jaxpr", None)
                    if hasattr(sub, "eqns"):
                        walk(sub)

    walk(jax.make_jaxpr(fn)(*args).jaxpr)
    return sorted(set(bad))


def test_float32_trace_has_no_float64_and_stays_on_device():
    n = 64
    imat = jnp.asarray(np.arange(n) % len(MATS), jnp.int32)
    T = jnp.asarray(np.geomspace(2e3, 1e6, n), jnp.float32)
    d = jnp.tile(jnp.asarray([0.0, 0.0, 1.0], jnp.float32), (n, 1))
    key = jax.random.key(0)
    fns = {
        "interact_2bs": lambda t: RJ.interact(key, TAB, imat, t, d)["k"],
        "interact_tsai": lambda t: RJ.interact(key, TAB, imat, t, d, angle="tsai")["dir_gamma"],
        "dedx": lambda t: RJ.dedx_restricted(TAB, imat, t, smooth=True),
        "xsec": lambda t: RJ.xsec_per_mm(TAB, imat, t, kmax=0.5 * t, smooth=True),
        "kdsdk": lambda t: RJ.kdsdk(TAB, imat, 0.1 * t, t),
    }
    for name, fn in fns.items():
        assert _float64_ops(fn, T) == [], name
        assert audit.host_operations(jax.make_jaxpr(fn)(T)) == [], name
        assert jax.jit(fn)(T).dtype == jnp.float32, name
