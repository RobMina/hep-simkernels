"""XCOM attenuation (xcom, xcom_jax): independent NIST anchors, the log-log rule, edge gaps, no clamp, the survival
weight, the data-file parser and the CSV round trip; the JAX twin against the NumPy reference in float64 and float32
(float32 inputs, and the float32 device mode in a subprocess). Fixture: the aluminium table converted from NIST XCOM
v3.1 MDATX3.013 (tests/data, public NIST data)."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hepsimkernels import xcom as X

ROOT = Path(__file__).resolve().parent.parent
AL_CSV = Path(__file__).resolve().parent / "data" / "xcom_al_MDATX3.013.csv"
AL_GAPS = [(0.0015595, 0.0015596)]                     # the K edge (written without a gaps line)
FACTOR = .60221367 / 26.981541


@pytest.fixture(scope="module")
def al():
    return X.read_csv(AL_CSV, gaps=AL_GAPS)


@pytest.mark.parametrize("energy,reference", [(0.1, 0.1704), (1., 0.06146), (20., 0.02168)])
def test_nist_public_table(al, energy, reference):
    # https://physics.nist.gov/PhysRefData/XrayMassCoef/ElemTab/z13.html (four significant digits)
    assert X.mu_rho(al, energy) == pytest.approx(reference, rel=3e-4)


def test_every_node_and_shapes(al):
    assert al.energy.shape == (82,) and al.energy[0] == .001 and al.energy[-1] == 1e5
    np.testing.assert_allclose(X.mu_rho(al, al.energy), al.mu_rho, rtol=3e-15)
    e = np.array([[.1, np.sqrt(.1 * .15), .15]])
    mu = X.mu_rho(al, e)
    assert mu.shape == (1, 3)
    assert mu[0, 1] == pytest.approx(np.sqrt(mu[0, 0] * mu[0, 2]), rel=2e-15)
    assert X.mu_rho(al, 1.).shape == () and X.mu_rho(al, []).shape == (0,)


def test_edge_gap_is_not_smoothed_or_crossed(al):
    low, high = AL_GAPS[0]
    mu = X.mu_rho(al, [low, (low + high) / 2, high])
    assert mu[0] == pytest.approx((90.26 + 1.162 + 16130) * FACTOR)
    assert np.isnan(mu[1])
    assert mu[2] == pytest.approx((90.26 + 1.162 + 177200) * FACTOR)
    assert np.isfinite(X.mu_rho(al, np.nextafter(low, 0))) and np.isfinite(X.mu_rho(al, np.nextafter(high, 1)))
    assert np.isnan(X.mu_rho(al, np.nextafter(low, high))) and np.isnan(X.mu_rho(al, np.nextafter(high, low)))
    no_gap = X.table(al.energy, al.mu_rho)
    assert np.isfinite(X.mu_rho(no_gap, (low + high) / 2))


def test_no_clamp_or_extrapolation(al):
    bad = [np.nan, np.inf, -np.inf, -1., 0., .00099, np.nextafter(.001, 0), np.nextafter(1e5, np.inf), .00155955]
    assert np.all(np.isnan(X.mu_rho(al, bad)))
    for distance in (0., 1.):
        r = X.uncollided_weight(al, bad, distance, 2.699)
        assert not np.any(r["supported"]) and np.all(np.isnan(r["weight"]))


def test_weight_units_broadcast_and_limits(al):
    mu = (.006443 + 2.746 + .001184) * FACTOR                         # independent 1 MeV channel sum
    r = X.uncollided_weight(al, 1., [1., 10.], 2.699)
    np.testing.assert_allclose(r["weight"], np.exp(-mu * 2.699 * np.array([.1, 1.])), rtol=2e-15)
    energies, lengths = np.array([[.1], [1.], [20.]]), [0., 1., 10., 1e8]
    r = X.uncollided_weight(al, energies, lengths, 2.699)
    assert r["weight"].shape == (3, 4) and np.all(r["supported"])
    np.testing.assert_array_equal(r["weight"][:, 0], 1.)
    np.testing.assert_array_equal(r["weight"][:, -1], 0.)
    assert np.all(np.diff(r["weight"], axis=1) <= 0)
    np.testing.assert_array_equal(X.uncollided_weight(al, energies, lengths, 0.)["weight"], 1.)
    assert X.uncollided_weight(al, .001, 0., 1e308)["weight"] == 1.


@pytest.mark.parametrize("bad", [-1., np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("field", ["distance_mm", "density_g_cm3"])
def test_invalid_lengths_and_densities_are_masked(al, bad, field):
    args = dict(energy=1., distance_mm=1., density_g_cm3=2.699)
    args[field] = [bad, 1.]
    r = X.uncollided_weight(al, **args)
    np.testing.assert_array_equal(r["supported"], [False, True])
    assert np.isnan(r["weight"][0]) and np.isfinite(r["weight"][1])


@pytest.mark.parametrize("energy,mu,gaps", [([1., 1.], [1., 2.], []), ([1., 2.], [1., -2.], []),
                                             ([2., 1.], [1., 2.], []), ([1., 2.], [1., 2.], [(1.5, 1.2)]),
                                             ([1.], [1.], [])])
def test_table_checks(energy, mu, gaps):
    with pytest.raises(ValueError):
        X.table(energy, mu, gaps)


def _xcom_file(tmp_path, z="13 26.981541", edges=(("4", "K", "1559.6"),), energies=(1000., 1500., 1559.5, 1559.6, 1e11)):
    n = len(energies)
    channels = np.arange(1., 5 * n + 1).reshape(5, n)
    lines = [z, f"{len(edges)} {n}"]
    for col in range(3):
        lines.append(" ".join(e[col] for e in edges))
    lines.append(" ".join(f"{e:13.5E}" for e in energies))
    lines += [" ".join(f"{c:10.3E}" for c in ch) for ch in channels]
    lines += ["1", "3", "1.0E-3 1.5E-3 1.5596E-3", "53000 17930 16130"]       # subshell data: not read
    path = tmp_path / "MDATX3.test"
    path.write_text("\n".join(lines) + "\n")
    return path, np.asarray(energies), channels


def test_parser_units_edges_and_channels(tmp_path):
    path, energies, channels = _xcom_file(tmp_path)
    d = X.parse_xcom(path)
    assert d["z"] == 13 and d["edges"] == [("K", 4, 1559.6)]
    np.testing.assert_array_equal(d["table"].energy, energies / 1e6)
    np.testing.assert_allclose(d["table"].mu_rho, channels.sum(0) * FACTOR, rtol=3e-15)
    np.testing.assert_array_equal(d["table"].gaps, [[1559.5e-6, 1559.6e-6]])


def test_parser_several_edges(tmp_path):
    e = (1000., 2000., 2999.9, 3000., 5000., 7999.9, 8000., 1e6)
    path, _, _ = _xcom_file(tmp_path, z="29 63.546", edges=(("4", "L1", "3000"), ("7", "K", "8000")), energies=e)
    d = X.parse_xcom(path)
    np.testing.assert_allclose(d["table"].gaps, [[2999.9e-6, 3e-3], [7999.9e-6, 8e-3]], rtol=1e-15)
    assert np.isnan(X.mu_rho(d["table"], 7999.95e-6)) and np.isfinite(X.mu_rho(d["table"], 5e-3))
    assert d["atomic_weight"] == 63.546


@pytest.mark.parametrize("old,new", [("1 5", "2 5"), ("1 5", "1 500"), ("1.000E+00", "-1.00E+00"),
                                     ("1559.6\n", "1559.7\n"), ("1559.6\n", "x\n"), ("4\nK", "9\nK")])
def test_parser_rejects_malformed_files(tmp_path, old, new):
    path, _, _ = _xcom_file(tmp_path)
    path.write_text(path.read_text().replace(old, new, 1))
    with pytest.raises(ValueError):
        X.parse_xcom(path)


def test_csv_round_trip_with_and_without_gaps_line(tmp_path, al):
    out = tmp_path / "nested" / "al.csv"
    X.write_csv(al, out)
    back = X.read_csv(out)
    np.testing.assert_array_equal(back.gaps, al.gaps)
    np.testing.assert_allclose(back.energy, al.energy, rtol=1e-12)
    np.testing.assert_allclose(back.mu_rho, al.mu_rho, rtol=1e-15)
    header = ["# a header", "# energy_mev,mu_rho_cm2_g"]
    X.write_csv(al, out, header)
    assert out.read_text().splitlines()[:2] == header
    assert X.read_csv(out).gaps.shape == (0, 2)
    # the fixture's rows are exactly what write_csv writes
    rows = [l for l in AL_CSV.read_text().splitlines() if not l.startswith("#")]
    assert X.csv_lines(al, header=[]) == rows


# ---- JAX twin ----

def _energies(n=40000, seed=5):
    rng = np.random.default_rng(seed)
    e = np.exp(rng.uniform(np.log(1e-4), np.log(1e6), n))
    e[:6] = [np.nan, np.inf, 0.0015595, 0.0015596, 0.00155955, 1e-3]
    return e


def test_twin_float64_matches_reference(al):
    jax = pytest.importorskip("jax")
    from hepsimkernels import xcom_jax as XJ
    dt = XJ.device_table(al)
    e = _energies()
    d = np.full(e.shape, 3.0)
    got = jax.jit(XJ.uncollided_weight)(dt, e, d, 2.699)
    ref = X.uncollided_weight(al, e, d, 2.699)
    np.testing.assert_array_equal(np.asarray(got["supported"]), ref["supported"])
    w, wr = np.asarray(got["weight"]), ref["weight"]
    # Compare the optical depth -log(weight), the quantity the twin computes: exp() multiplies a depth's relative
    # rounding by the depth itself (condition number), so weights near 1e-250 (depth ~575) differ by ~1e-13 relative
    # while their depths agree to a few ulp. XLA on CPU flushes subnormal results to zero: reference weights below the
    # smallest normal float64 may come back as 0.
    tiny = np.finfo(np.float64).tiny
    normal = ref["supported"] & (wr >= tiny)
    np.testing.assert_allclose(-np.log(w[normal]), -np.log(wr[normal]), rtol=1e-13, atol=1e-15)
    assert np.all(w[ref["supported"] & (wr < tiny)] < tiny)
    assert np.all(np.isnan(w[~ref["supported"]]))
    mu = np.asarray(jax.jit(XJ.mu_rho)(dt, e))
    assert mu.dtype == np.float64
    np.testing.assert_allclose(mu, X.mu_rho(al, e), rtol=1e-13)


def test_twin_float32_inputs_compute_in_float32(al):
    jax = pytest.importorskip("jax")
    from hepsimkernels import xcom_jax as XJ
    dt = XJ.device_table(al)
    e = _energies().astype(np.float32)
    mu = np.asarray(jax.jit(XJ.mu_rho)(dt, e))
    assert mu.dtype == np.float32
    ref = X.mu_rho(al, e.astype(float))
    ok = np.isfinite(ref) & np.isfinite(mu)
    assert (np.isfinite(ref) != np.isfinite(mu)).sum() <= 4              # planted bounds, compared in float32
    np.testing.assert_allclose(mu[ok], ref[ok], rtol=2e-5)
    w = jax.jit(XJ.uncollided_weight)(dt, e, np.float32(3.0), np.float32(2.699))
    assert np.asarray(w["weight"]).dtype == np.float32


FLOAT32 = f"""
import numpy as np
from hepsimkernels import precision as dprec, xcom as X, xcom_jax as XJ
assert dprec.SINGLE
al = X.read_csv({str(AL_CSV)!r}, gaps={AL_GAPS!r})
dt = XJ.device_table(al)
e = np.exp(np.random.default_rng(2).uniform(np.log(1e-3), np.log(1e5), 20000))
w = dprec.jit(lambda e, d: XJ.uncollided_weight(dt, e, d, 2.699))(e, np.full(e.shape, 3.0))
assert w["weight"].dtype == np.float32, w["weight"].dtype
ref = X.uncollided_weight(al, e.astype(np.float32).astype(float), 3.0, 2.699)
ok = np.asarray(w["supported"]) & ref["supported"]
assert ok.sum() >= e.size - 2
np.testing.assert_allclose(np.asarray(w["weight"], float)[ok], ref["weight"][ok], rtol=1e-4, atol=1e-6)
print("ok")
"""


def test_twin_in_float32_device_mode():
    pytest.importorskip("jax")
    env = dict(os.environ, HEPSIMK_DEVICE_FLOAT="float32", PYTHONPATH=os.pathsep.join(
        [str(ROOT), os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, "-c", FLOAT32], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]
