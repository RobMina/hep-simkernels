"""Unit tests: the NumPy photoelectric reference (G4LivermorePhotoElectricModel, option 0) on the Livermore
phot_epics2014 data: reader and errors, the cross section per atom against the tabulated data, shell probabilities,
energy conservation, element choice. Data: $G4LEDATA/livermore/phot_epics2014 when set, else the argon fixture in
tests/data/phot_epics2014/ (_phot_data)."""
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hepsimkernels import photoelectric as P                               # noqa: E402
from _phot_data import DATA, Z_AR, needs_data                              # noqa: E402


@pytest.fixture(scope="module")
def ar():
    return P.load([Z_AR], DATA)[Z_AR]


def _raw_vector(path):
    """The (E, value) pairs of a pe-cs / pe-le-cs file, read independently of the module."""
    tok = Path(path).read_text().split()
    n = int(tok[3])
    xy = np.array(tok[4:4 + 2 * n], float).reshape(n, 2)
    return xy[:, 0], xy[:, 1]


def _shell_sum(el, e):
    """sum over the shells open at e of the tabulated pe-ss-cs sigma E^3, over E^3 [barn]."""
    tot = np.zeros(e.shape)
    for sid, v in zip(el.shell_ids, el.shells):
        tot += np.where(e > el.high[7 * sid + 1], P.vector_value(v, e), 0.0)
    return tot / e ** 3


# --- reader and errors -----------------------------------------------------------------------------------------------

def test_missing_directory_and_element_are_clear_errors(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        P.load([Z_AR], tmp_path / "nowhere")
    with pytest.raises(FileNotFoundError, match="Z=18"):
        P.load([Z_AR], tmp_path)
    with pytest.raises(ValueError, match="Z must be"):
        P.load([0], tmp_path)
    with pytest.raises(ValueError, match="Z must be"):
        P.load([101], tmp_path)
    monkeypatch.delenv("G4LEDATA", raising=False)
    with pytest.raises(FileNotFoundError, match="G4LEDATA"):
        P.load([Z_AR])


@needs_data
def test_missing_shell_file_is_named(tmp_path):
    for k in ("pe-cs", "pe-high", "pe-low"):
        shutil.copy(DATA / f"{k}-{Z_AR}.dat", tmp_path)
    with pytest.raises(FileNotFoundError, match=f"pe-ss-cs-{Z_AR}.dat"):
        P.load([Z_AR], tmp_path)
    if not (DATA / "pe-cs-19.dat").is_file():                                  # the argon-only fixture
        with pytest.raises(FileNotFoundError, match="Z=19.*pe-cs-19.dat"):
            P.load([Z_AR, 19], DATA)


@needs_data
def test_g4ledata_default_directory(monkeypatch):
    if DATA.parent.name != "livermore":
        pytest.skip("data found outside $G4LEDATA")
    monkeypatch.setenv("G4LEDATA", str(DATA.parent.parent))
    el = P.load(Z_AR)[Z_AR]
    assert el.Z == Z_AR and el.cs.d2 is not None


@needs_data
def test_argon_tables(ar):
    assert (ar.n_shells, ar.n_used) == (7, 7)
    np.testing.assert_array_equal(ar.shell_ids, np.arange(7))
    b = P.binding_energies(ar)
    assert b[0] == pytest.approx(3.1776e-3) and b[-1] == pytest.approx(1.443e-5)
    assert np.all(np.diff(b) <= 0)
    assert ar.high.size == ar.low.size == 1 + 7 * 7
    np.testing.assert_array_equal(ar.high[1::7], ar.low[1::7])                # same binding energies
    assert ar.cs.d2 is not None                                                  # spline: phot_epics2014 ("livermore")
    assert ar.cs_le.d2 is None and all(v.d2 is None for v in ar.shells)
    assert P.load([Z_AR], DATA, spline=False)[Z_AR].cs.d2 is None


# --- cross section ---------------------------------------------------------------------------------------------------

@needs_data
def test_xs_equals_the_tabulated_values_at_their_nodes(ar):
    """Below the low-energy fit threshold the cross section is the tabulated sigma E^3 over E^3: at a node exactly
    (the spline adds nothing there); on a repeated node (an absorption edge) the value listed first (below the
    edge), as Geant4's bin search gives."""
    for name, lo, hi in (("pe-cs", ar.high[1], ar.low[0]), ("pe-le-cs", ar.high[-7], ar.high[1])):
        x, y = _raw_vector(DATA / f"{name}-{Z_AR}.dat")
        first = np.concatenate([[True], np.diff(x) > 0])
        keep = first & (x >= lo) & (x < hi)
        assert keep.sum() > 10
        got = P.xs_per_atom(ar, x[keep]) / P.BARN_MM2 * x[keep] ** 3
        np.testing.assert_allclose(got, y[keep], rtol=1e-12)


@needs_data
def test_xs_fits_agree_with_the_shell_sum(ar):
    """In the two fit ranges (up to the end of the shell tables) the fits are the EPICS2014 shell sum within 3 %
    (largest deviation in the argon files 1 %), and continuous across the fit thresholds within 3 %."""
    e = np.geomspace(ar.low[0], 0.06, 300)
    np.testing.assert_allclose(P.xs_per_atom(ar, e) / P.BARN_MM2, _shell_sum(ar, e), rtol=0.03)
    for thr in (ar.low[0], ar.high[0]):
        below, above = P.xs_per_atom(ar, np.array([thr * (1 - 1e-9), thr]))
        assert above == pytest.approx(below, rel=0.03)


@needs_data
def test_xs_below_the_last_shell_is_held_and_falls_at_high_energy(ar):
    b_last = P.binding_energies(ar)[-1]
    held = P.xs_per_atom(ar, np.array([1e-9, 1e-6, b_last]))
    np.testing.assert_array_equal(held, held[-1])
    e = np.geomspace(0.07, 100.0, 200)
    xs = P.xs_per_atom(ar, e)
    assert np.all(xs > 0) and np.all(np.diff(xs) < 0)


@needs_data
def test_spline_interpolation_stays_between_neighbouring_linear_bounds(ar):
    """The spline is used between pe-cs nodes: it must reproduce the nodes and differ from the linear interpolation
    by less than the local change of the table (a sanity bound; the spline's own algorithm is Geant4's)."""
    x, y = ar.cs.x, ar.cs.y
    mid = 0.5 * (x[:-1] + x[1:])
    lin = P.vector_value(P.Vector(x, y, None), mid)
    spl = P.vector_value(ar.cs, mid)
    assert np.all(np.abs(spl - lin) <= np.abs(np.diff(y)) + 1e-12 * np.abs(y[1:]))
    np.testing.assert_allclose(P.vector_value(ar.cs, x), y, rtol=1e-13)


# --- shells and final state ------------------------------------------------------------------------------------------

def _energies(el):
    b = P.binding_energies(el)
    base = np.geomspace(b[-1] * 1.000001, 50.0, 500)
    marks = np.concatenate([b, [el.low[0], el.high[0]]])
    return np.sort(np.concatenate([base, marks, marks * (1 + 1e-9), marks * (1 - 1e-9)]))


@needs_data
def test_shell_probabilities_sum_to_one_and_skip_closed_shells(ar):
    e = _energies(ar)
    p = P.shell_probabilities(ar, e)
    assert np.all(p >= 0)
    np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-12)
    closed = e[:, None] <= P.binding_energies(ar)[None, :]
    assert np.all(p[closed & (e[:, None] > P.binding_energies(ar)[-1])] == 0)
    k = e > 0.01                                                                 # well above the K edge: K dominates
    assert np.all(p[k, 0] > 0.75)


@needs_data
@pytest.mark.parametrize("e0", [2e-4, 2e-3, 5e-3, 0.02, 1.0])
def test_select_shell_follows_the_probabilities(ar, e0):
    """Stratified uniforms: each shell takes at most two intervals of u, so its count is N p within 2."""
    n = 100000
    u = (np.arange(n) + 0.5) / n
    shell = P.select_shell(ar, np.full(n, e0), u)
    p = P.shell_probabilities(ar, [e0])[0]
    counts = np.bincount(shell, minlength=ar.n_shells)
    assert np.all(np.abs(counts - n * p) <= 2.0), (counts, n * p)


@needs_data
def test_energy_is_conserved_and_binding_is_deposited(ar):
    rng = np.random.default_rng(1)
    e = 10 ** rng.uniform(-5.5, 2.5, 20000)
    out = P.sample(rng, {Z_AR: ar}, Z_AR, e)
    b = ar.high[out["shell"] * 7 + 1]
    np.testing.assert_allclose(out["ke_e"] + out["edep"], e, rtol=2 * np.finfo(float).eps)
    assert np.all(out["ke_e"] >= 0) and np.all(out["edep"] >= 0)
    np.testing.assert_array_equal(out["emitted"], e >= b)
    np.testing.assert_array_equal(out["edep"], np.where(out["emitted"], b, e))
    np.testing.assert_allclose(np.linalg.norm(out["dir_e"], axis=1), 1.0, atol=1e-14)
    np.testing.assert_allclose(out["dir_e"][:, 2], 1.0 - out["omc_e"], atol=1e-14)   # photons along +z
    assert np.all((out["omc_e"] >= 0) & (out["omc_e"] <= 2))
    np.testing.assert_array_equal(out["omc_e"][e > P.SG_EMAX], 0.0)


@needs_data
def test_explicit_uniforms_flag_open_lanes(ar):
    rng = np.random.default_rng(2)
    n = 4000
    e = np.full(n, 0.01)
    out = P.sample_from_uniforms({Z_AR: ar}, Z_AR, e, rng.random(n), rng.random((1, 2, n)), rng.random(n))
    assert 0.1 < out["open"].mean() < 0.9                                         # one round: about a third accept
    full = P.sample_from_uniforms({Z_AR: ar}, Z_AR, e, rng.random(n), rng.random((P.SG_ROUNDS, 2, n)),
                                  rng.random(n))
    assert not full["open"].any()


@needs_data
def test_select_element_by_share_of_the_macroscopic_cross_section(ar):
    tables = {Z_AR: ar}
    n = 30000
    u = (np.arange(n) + 0.5) / n
    e = np.full(n, 0.05)
    idx = P.select_element(tables, u, e, [Z_AR, Z_AR], [1.0, 3.0])
    assert abs(np.mean(idx == 0) - 0.25) <= 1.0 / n
    tot = P.xs_per_volume(tables, e[:3], [Z_AR], [2.0])
    np.testing.assert_allclose(tot, 2.0 * P.xs_per_atom(ar, e[:3]), rtol=1e-15)
