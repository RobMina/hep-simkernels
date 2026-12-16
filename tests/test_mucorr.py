"""Muon dE/dx corrections of G4MuBetheBlochModel (mucorr, mucorr_jax, eloss / eloss_jax corrections=True).

1. Against Geant4 11.3.2 (validation/g4mudedx/mudedx.json, QGSP_BERT, mu- and mu+): the shell, Barkas, Bloch and Mott
   terms of G4EmCorrections; the muIoni dE/dx (model value, smoothing off) for cut DBL_MAX and 1 MeV; the delta-ray
   cross section above 1 MeV. Limits as validation/g4mudedx/criteria.json.
2. The per-material plans of the shell and Barkas terms (mucorr.plan, NumPy and device) against Geant4's functions as
   written (shell_exact, barkas_exact).
3. The device twins in float64 and float32 against NumPy; no float64 operation in the float32 trace.
4. Delta rays with the radiative factor: NumPy sample_deltas and device delta_sum against the integral of the
   corrected spectrum.
5. corrections=False leaves the defaults as they were; charge=None is the mean of mu+ and mu-.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from hepsimkernels import eloss as E, materials as M, mucorr as MC

HERE = Path(__file__).resolve().parent.parent / "validation" / "g4mudedx"
CRIT = json.loads((HERE / "criteria.json").read_text())["criteria"]


def _ref():
    path = HERE / "mudedx.json"
    if not path.exists():
        pytest.skip("no Geant4 reference (validation/g4mudedx/mudedx.json)")
    g4 = json.loads(path.read_text())
    cols = g4["columns"]
    rows = [r for r in g4["rows"] if r[0] in M.BY_NAME]
    out = {c: [r[i] for r in rows] for i, c in enumerate(cols[:2])}
    out.update({c: np.array([r[i] for r in rows], float) for i, c in enumerate(cols) if i >= 2})
    out["cut"] = float(g4["cut_MeV"])
    return out


def _groups(ref):
    """(material, charge, row mask, |p|) per material and particle."""
    mat, part = np.array(ref["material"]), np.array(ref["particle"])
    p = np.sqrt(ref["T_MeV"] * (ref["T_MeV"] + 2 * E.MMU))
    for name in sorted(set(mat)):
        for q, pname in ((1.0, "mu+"), (-1.0, "mu-")):
            k = (mat == name) & (part == pname)
            if k.any():
                yield M.BY_NAME[name], q, k, p[k]


def test_terms_match_geant4():
    ref = _ref()
    lim = CRIT["terms"]["max_abs"]
    for m, q, k, p in _groups(ref):
        np.testing.assert_allclose(MC.shell_exact(m, p), ref["shell"][k], rtol=0, atol=lim, err_msg=m.name)
        np.testing.assert_allclose(q * MC.barkas_exact(m, p), ref["barkas"][k], rtol=0, atol=lim, err_msg=m.name)
        np.testing.assert_allclose(MC.bloch(p), ref["bloch"][k], rtol=0, atol=lim, err_msg=m.name)
        np.testing.assert_allclose(q * MC.mott(p), ref["mott"][k], rtol=0, atol=lim, err_msg=m.name)


def test_dedx_and_delta_rate_match_geant4():
    ref = _ref()
    lo, hi = CRIT["dedx"]["range_MeV"]
    cut = ref["cut"]
    for m, q, k, p in _groups(ref):
        T = ref["T_MeV"][k]
        band = (T >= lo * (1 - 1e-9)) & (T <= hi * (1 + 1e-9))
        for tc, col in ((1e9, "dedx_MeV_mm"), (cut, "dedx_cut_MeV_mm")):
            got = E.dedx_restricted(m, p, tc, corrections=True, charge=q)
            np.testing.assert_allclose(got[band], ref[col][k][band], rtol=CRIT["dedx"]["max_rel"], atol=0,
                                       err_msg=f"{m.name} q={q} cut={tc}")
        ok = E.kinematics(p)[4] > 1.01 * cut
        got = E.delta_rate_per_mm(m, p, cut, corrections=True)
        np.testing.assert_allclose(got[ok], ref["delta_xs_per_mm"][k][ok], rtol=CRIT["delta_rate"]["max_rel"], atol=0,
                                   err_msg=m.name)


@pytest.mark.parametrize("name", ["G4_AIR", "G4_Cu", "G4_Pb", "G4_POLYSTYRENE", "G4_CESIUM_IODIDE"])
def test_plan_matches_exact(name):
    m = M.BY_NAME[name]
    p = np.geomspace(4.0, 3e6, 30001)       # beta gamma 0.04 .. 3e4, dense below beta gamma 1 where the shell
    #                                         functions bend sharply
    for q in (1.0, -1.0):
        exact = -2 * MC.shell_exact(m, p) + 2 * MC.bloch(p) + q * (2 * MC.barkas_exact(m, p) + MC.mott(p))
        tab = MC.bracket(m, p, 1e9, q) - MC.kokoulin(p, E.kinematics(p)[4])
        np.testing.assert_allclose(tab, exact, rtol=0, atol=CRIT["bracket_table"]["max_abs"])
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from hepsimkernels import mucorr_jax as MJ
    pl = MJ.plan(m)
    pj = jnp.asarray(p)
    np.testing.assert_allclose(np.asarray(MJ.shell(MJ.cast(pl, pj.dtype), pj)), MC.shell_exact(m, p), rtol=0,
                               atol=1e-12)
    np.testing.assert_allclose(np.asarray(MJ.barkas(MJ.cast(pl, pj.dtype), pj)), MC.barkas_exact(m, p), rtol=0,
                               atol=1e-12)


def test_charge_none_and_defaults():
    m = M.BY_NAME["G4_Pb"]
    p = np.geomspace(10.0, 1e5, 200)
    for tc in (1e9, 0.5):
        mean = 0.5 * (E.dedx_restricted(m, p, tc, corrections=True, charge=1.0)
                      + E.dedx_restricted(m, p, tc, corrections=True, charge=-1.0))
        np.testing.assert_allclose(E.dedx_restricted(m, p, tc, corrections=True), mean, rtol=1e-13)
    # the radiative correction raises the loss above 250 MeV (a few tenths of a bracket unit at 10 GeV/c), none
    # below
    k = MC.kokoulin(np.array([1e4, 300.0]), E.kinematics(np.array([1e4, 300.0]))[4])
    assert 0 < k[0] < 0.5 and k[1] == 0.0


def test_defaults_match_main():
    """corrections off (the default) is bit-identical to the kernels before this change (frozen copies in
    _eloss_main_reference), NumPy and device, both dtypes."""
    import _eloss_main_reference as R
    p = np.geomspace(10.0, 1e5, 200)
    for name in ("G4_Pb", "G4_Cu", "G4_POLYSTYRENE"):
        m = M.BY_NAME[name]
        for tc in (1e9, 0.5):
            np.testing.assert_array_equal(E.dedx_restricted(m, p, tc), R.dedx_restricted(m, p, tc))
            np.testing.assert_array_equal(E.dedx_restricted(m, p, tc, corrections=False),
                                          R.dedx_restricted(m, p, tc))
        np.testing.assert_array_equal(E.delta_rate_per_mm(m, p, 1.0), R.delta_rate_per_mm(m, p, 1.0))
        a = E.sample_deltas(np.random.default_rng(1), m, p, 10.0, 1.0)
        b = R.sample_deltas(np.random.default_rng(1), m, p, 10.0, 1.0)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from hepsimkernels import eloss_jax as EJ
    rd, rr, rs = R.device_reference()
    m = M.BY_NAME["G4_Cu"]
    for dt in (jnp.float64, jnp.float32):
        q = jnp.asarray(p, dt)
        for tc in (1e9, 0.5):
            np.testing.assert_array_equal(np.asarray(EJ.dedx_restricted(m, q, tc)), np.asarray(rd(m, q, tc)))
        np.testing.assert_array_equal(np.asarray(EJ.delta_rate(m, q, 1.0)), np.asarray(rr(m, q, 1.0)))
        key = jax.random.PRNGKey(5)
        np.testing.assert_array_equal(np.asarray(EJ.delta_sum(key, m, q, jnp.asarray(10.0, dt), 1.0)),
                                      np.asarray(rs(key, m, q, jnp.asarray(10.0, dt), 1.0)))


def _spectrum_mean(m, p, tcut, corrections):
    """Mean number and summed energy of deltas above tcut per mm from the (corrected) spectrum, by quadrature."""
    tk, b2, _, _, tmax = E.kinematics(np.array([p]))
    tot = tk[0] + E.MMU
    T = np.geomspace(tcut, tmax[0], 20001)
    f = 1 / T ** 2 - b2[0] / (T * tmax[0]) + 1 / (2 * tot ** 2)
    if corrections:
        f = f * MC.delta_weight(T, tot, tmax[0])[0]
    k = E.TWOPI_MC2_RCL2 * m.electron_density_per_mm3 / b2[0]
    return k * np.trapezoid(f, T) if hasattr(np, "trapezoid") else k * np.trapz(f, T), \
        k * (np.trapezoid(f * T, T) if hasattr(np, "trapezoid") else np.trapz(f * T, T))


def test_delta_rays_with_the_radiative_factor():
    m, P, L, n, tcut = M.BY_NAME["G4_Cu"], 2.0e4, 10.0, 20000, 1.0
    rate, esum = _spectrum_mean(m, P, tcut, True)
    rate0, _ = _spectrum_mean(m, P, tcut, False)
    assert float(E.delta_rate_per_mm(m, np.array([P]), tcut, corrections=True)[0]) == pytest.approx(rate, rel=1e-4)
    assert rate / rate0 - 1 > 1e-3                      # the factor is visible
    idx, T = E.sample_deltas(np.random.default_rng(3), m, np.full(n, P), L, tcut, corrections=True)
    e = np.bincount(idx, T, minlength=n)
    assert len(T) / n == pytest.approx(rate * L, rel=5 / np.sqrt(len(T)))
    assert e.mean() == pytest.approx(esum * L, abs=5 * e.std() / np.sqrt(n))
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from hepsimkernels import eloss_jax as EJ
    for dt in (jnp.float64, jnp.float32):
        got = np.asarray(EJ.delta_sum(jax.random.PRNGKey(4), m, jnp.full(n, P, dt), jnp.asarray(L, dt), tcut,
                                      corrections=True), float)
        assert got.mean() == pytest.approx(esum * L, abs=5 * got.std() / np.sqrt(n)), dt


def test_delta_spectrum_shape_sees_the_radiative_factor():
    """The radiative factor grows with T, so it moves the fraction of deltas above 5 MeV by about 1%: with ~6M
    deltas that is many standard errors, so this statistic fails for the uncorrected spectrum (asserted below) and
    checks the corrected sampler's shape, not only its rate."""
    m, P, L, n, tcut, hi = M.BY_NAME["G4_Cu"], 2.0e4, 100.0, 1_000_000, 1.0, 5.0
    frac = {c: _spectrum_mean(m, P, hi, c)[0] / _spectrum_mean(m, P, tcut, c)[0] for c in (True, False)}
    idx, T = E.sample_deltas(np.random.default_rng(7), m, np.full(n, P), L, tcut, corrections=True)
    assert len(T) > 5_000_000
    sig = np.sqrt(frac[True] * (1 - frac[True]) / len(T))
    assert abs(frac[True] - frac[False]) > 8 * sig          # sensitive: the uncorrected spectrum is excluded
    assert np.mean(T > hi) == pytest.approx(frac[True], abs=4 * sig)


def test_delta_weight_twins_agree():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from hepsimkernels import mucorr_jax as MJ
    e = E.MMU + np.array([100.0, 300.0, 3e3, 1e5])[:, None]
    tmax = E.kinematics(np.sqrt((e - E.MMU) * (e + E.MMU)))[4]
    T = np.geomspace(0.01, 1.0, 50)[None, :] * tmax
    f, g = MC.delta_weight(T, e, tmax)
    for dt, rtol in ((jnp.float64, 1e-14), (jnp.float32, 1e-6)):
        fj, gj = MJ.delta_weight(jnp.asarray(T, dt), jnp.asarray(e, dt), jnp.asarray(tmax, dt))
        np.testing.assert_allclose(np.asarray(fj, float), f, rtol=rtol, err_msg=str(dt))
        np.testing.assert_allclose(np.asarray(gj, float), g, rtol=rtol, err_msg=str(dt))   # per muon, shape (4, 1)


def test_device_twins_both_dtypes():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from hepsimkernels import eloss_jax as EJ, mucorr_jax as MJ
    p = np.geomspace(8.0, 1.5e5, 777)
    for name in ("G4_AIR", "G4_Al", "G4_W", "G4_POLYETHYLENE"):
        m = M.BY_NAME[name]
        tab = MJ.plan(m)
        for dt, lim in ((jnp.float64, CRIT["device_float64"]["max_rel"]), (jnp.float32, CRIT["device_float32"]["max_rel"])):
            pj = jnp.asarray(p, dt)
            for tc in (1e9, 1.0):
                for q in (1.0, -1.0, None):
                    ref = E.dedx_restricted(m, p, tc, corrections=True, charge=q)
                    got = np.asarray(EJ.dedx_restricted(m, pj, tc, corrections=tab, charge=q), float)
                    np.testing.assert_allclose(got, ref, rtol=lim, atol=0, err_msg=f"{name} {dt} {tc} {q}")
                    assert np.asarray(EJ.dedx_restricted(m, pj, tc, corrections=True, charge=q)).dtype == dt
            ok = E.kinematics(p)[4] > 1.01
            ref = E.delta_rate_per_mm(m, p, 1.0, corrections=True)
            got = np.asarray(EJ.delta_rate(m, pj, 1.0, corrections=True), float)
            np.testing.assert_allclose(got[ok], ref[ok], rtol=lim, atol=0, err_msg=f"{name} {dt}")
    # MatConsts callers pass the plan; corrections=True needs the Material
    c = EJ.consts(M.BY_NAME["G4_Cu"])
    pj = jnp.asarray(p, jnp.float64)
    np.testing.assert_allclose(np.asarray(EJ.dedx_restricted(c, pj, 1e9, corrections=MJ.plan(M.BY_NAME["G4_Cu"]))),
                               E.dedx_restricted(M.BY_NAME["G4_Cu"], p, 1e9, corrections=True), rtol=1e-9)
    with pytest.raises(ValueError, match="Material"):
        EJ.dedx_restricted(c, pj, 1e9, corrections=True)
    # sample_loss: the corrected mean
    k = jax.random.PRNGKey(5)
    a = EJ.sample_loss(k, M.BY_NAME["G4_Cu"], pj, 5.0, 1.0, corrections=True, charge=-1.0)
    mean = EJ.dedx_restricted(M.BY_NAME["G4_Cu"], pj, 1.0, corrections=True, charge=-1.0) * 5.0
    np.testing.assert_array_equal(np.asarray(a), np.asarray(EJ.sample_loss(k, M.BY_NAME["G4_Cu"], pj, 5.0, 1.0,
                                                                           mean=mean)))


def test_float32_trace_has_no_float64():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from hepsimkernels import eloss_jax as EJ, mucorr_jax as MJ
    from test_eloss_jax_float32 import float64_ops
    m = M.BY_NAME["G4_Cu"]
    tab = MJ.plan(m)
    p = jnp.asarray(np.geomspace(50.0, 1e5, 64), jnp.float32)
    assert float64_ops(lambda x: EJ.dedx_restricted(m, x, 1.0, corrections=tab, charge=-1.0), p) == []
    assert float64_ops(lambda x: EJ.delta_rate(m, x, 1.0, corrections=True), p) == []
    key, L = jax.random.PRNGKey(2), jnp.asarray(10.0, jnp.float32)
    assert float64_ops(lambda x: EJ.delta_sum(key, m, x, L, 1.0, corrections=True), p) == []
    assert float64_ops(lambda x: EJ.sample_loss(key, m, x, L, 1.0, corrections=True, charge=1.0), p) == []
    assert float64_ops(lambda x: EJ.sample_loss_rounds(key, m, x, L, 1.0, corrections=True), p) == []
    c = EJ.consts(m)                                        # MatConsts take a plan
    assert float64_ops(lambda x: EJ.dedx_restricted(c, x, 1.0, corrections=tab), p) == []
    with pytest.raises(ValueError):
        EJ.dedx_restricted(c, p, 1.0, corrections=True)
    with pytest.raises(ValueError):
        EJ.sample_loss(key, m, p, L, 1.0, mean=jnp.ones_like(p), corrections=True)
