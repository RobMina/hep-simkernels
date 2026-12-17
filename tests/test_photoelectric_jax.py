"""Unit tests: the JAX twin of photoelectric against the NumPy reference: cross section, shell choice and final state
given the same draws in float64 (to rounding) and float32 (tolerances from the float32 epsilon and the arithmetic),
energy conservation, the photoelectron's angular distribution against the Sauter-Gavrila density (KS), shell
frequencies, vmap, the pe-cs spline path. Data as in test_photoelectric ($G4LEDATA/epics2017/phot, else the argon
fixture in tests/data/epics2017_phot)."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
from scipy import stats                                                    # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax.numpy as jnp                                                    # noqa: E402

jax.config.update("jax_enable_x64", True)                                  # as the library: float dtypes are explicit
from hepsimkernels import photoelectric as P                               # noqa: E402
from hepsimkernels import photoelectric_jax as PJ                          # noqa: E402
from hepsimkernels.eloss import ME                                         # noqa: E402
from _phot_data import DATA, EPICS2014, Z_AR, needs_data, needs_epics2014  # noqa: E402

EPS32 = float(np.finfo(np.float32).eps)
EPS64 = float(np.finfo(np.float64).eps)
OTHER_Z = (1, 6, 8, 26, 82)                                                 # also checked where the data has them


@pytest.fixture(scope="module")
def els():
    return P.load([Z_AR], DATA)


@pytest.fixture(scope="module")
def tab(els):
    return PJ.table(els)


def _f32_grid(rng, shape):
    """Uniforms in [0, 1) on the float32 grid (the same numbers in both dtypes)."""
    return rng.integers(0, 2 ** 24, size=shape) / 2.0 ** 24


def _energies(el):
    b = P.binding_energies(el)
    x = np.concatenate([el.cs.x] + ([el.cs_le.x] if el.cs_le is not None else []))
    marks = np.concatenate([b, [el.low[0], el.high[0], P.SG_EMAX], x])
    e = np.concatenate([np.geomspace(1e-6, 1e3, 3000), marks, marks * (1 + 1e-9), marks * (1 - 1e-9)])
    return np.sort(e)


def _fit_cond(el, e):
    """Condition number sum |terms| / |sum| of the fit a lane's cross section uses (1 off the fits)."""
    idx = el.n_shells * 7 - 5
    e = np.maximum(e, el.high[idx - 1])
    cond = np.ones(e.shape)
    for p, br in ((el.high, e >= el.high[0]), (el.low, (e < el.high[0]) & (e >= el.low[0]))):
        terms = np.stack([p[idx + k] / e ** (k + 1) for k in range(6)])
        cond = np.where(br, np.abs(terms).sum(0) / np.abs(terms.sum(0)), cond)
    return cond


# --- cross section ---------------------------------------------------------------------------------------------------

@needs_data
def test_xs_matches_the_reference_float64(els, tab):
    el = els[Z_AR]
    e = _energies(el)
    got = PJ.xs_per_atom(tab, jnp.asarray(e, jnp.float64), jnp.zeros(e.size, jnp.int64))
    assert got.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(got), P.xs_per_atom(el, e), rtol=1e-13)


@needs_data
def test_xs_float32_within_its_rounding(els, tab):
    """Per lane: 64 eps32 times the fit's condition number (the evaluation's own rounding), plus the change of the
    reference over an energy shift of 8 eps32 (the table nodes and branch thresholds rounded to float32 act as
    such a shift; it also covers lanes next to a threshold or an absorption edge)."""
    el = els[Z_AR]
    e = _energies(el).astype(np.float32).astype(np.float64)
    got = np.asarray(PJ.xs_per_atom(tab, jnp.asarray(e, jnp.float32), jnp.zeros(e.size, jnp.int64)), np.float64)
    _check_xs_f32(el, e, got)


def _check_xs_f32(el, e, got):
    """test_xs_float32_within_its_rounding's bound, for float32 results got at the float32 energies e."""
    ref = P.xs_per_atom(el, e)
    shift = np.abs(P.xs_per_atom(el, e * (1 + 8 * EPS32)) - P.xs_per_atom(el, e * (1 - 8 * EPS32)))
    shift = np.maximum(shift, np.abs(P.xs_per_atom(el, e * (1 + 8 * EPS32)) - ref))
    shift = np.maximum(shift, np.abs(P.xs_per_atom(el, e * (1 - 8 * EPS32)) - ref))
    bound = 64 * EPS32 * _fit_cond(el, e) * np.abs(ref) + shift
    assert np.all(np.abs(got - ref) <= bound), np.max(np.abs(got - ref) / bound)


# --- shell choice ----------------------------------------------------------------------------------------------------

@needs_data
def test_select_shell_matches_the_reference(els, tab):
    el = els[Z_AR]
    rng = np.random.default_rng(3)
    e = np.repeat(_energies(el), 4)
    u = _f32_grid(rng, e.size)
    ref = P.select_shell(el, e, u)
    zero = jnp.zeros(e.size, jnp.int64)
    got = np.asarray(PJ.select_shell(tab, jnp.asarray(e, jnp.float64), zero, jnp.asarray(u, jnp.float64)))
    np.testing.assert_array_equal(got, ref)
    # float32: a lane may differ only where its choice sits on a rounding edge, so every differing lane is the
    # reference's choice for a uniform or an energy moved by 8 eps32 (the uniform's move times the fit's condition
    # number). They are rare: lanes at (1 +- 1e-9) times an absorption edge round onto the edge in float32.
    e32 = e.astype(np.float32).astype(np.float64)
    ref32 = P.select_shell(el, e32, u)
    got32 = np.asarray(PJ.select_shell(tab, jnp.asarray(e32, jnp.float32), zero, jnp.asarray(u, jnp.float32)))
    bad = np.flatnonzero(got32 != ref32)
    assert bad.size <= 0.01 * e.size, bad.size
    explained = np.zeros(bad.size, bool)
    du = 8 * EPS32 * _fit_cond(el, e32[bad])
    for su in (-1, 0, 1):
        for se in (-1, 0, 1):
            alt = P.select_shell(el, e32[bad] * (1 + se * 8 * EPS32), np.clip(u[bad] * (1 + su * du), 0.0, 1.0))
            explained |= alt == got32[bad]
    assert explained.all(), (e32[bad][~explained], u[bad][~explained])


@needs_data
@pytest.mark.parametrize("e0", [2e-4, 2e-3, 5e-3, 0.02, 1.0])
def test_sampled_shells_follow_the_probabilities(els, tab, e0):
    el = els[Z_AR]
    n = 50000
    out = PJ.sample(jax.random.PRNGKey(7), tab, jnp.full(n, e0, jnp.float64), jnp.zeros(n, jnp.int64))
    counts = np.bincount(np.asarray(out["shell"]), minlength=el.n_shells)
    p = P.shell_probabilities(el, [e0])[0]
    sd = np.sqrt(n * p * (1 - p)) + 1.0
    assert np.all(np.abs(counts - n * p) <= 5 * sd), (counts, n * p)


# --- final state -----------------------------------------------------------------------------------------------------

def _draws(seed, n, rounds=PJ.SG_ROUNDS):
    rng = np.random.default_rng(seed)
    e = (10 ** rng.uniform(-5.2, 2.3, n)).astype(np.float32).astype(np.float64)
    d = rng.normal(size=(n, 3))
    d = (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32).astype(np.float64)
    return e, d, _f32_grid(rng, n), _f32_grid(rng, (rounds, 2, n)), _f32_grid(rng, n)


def _jax_final(tab, dtype, e, d, us, usg, uphi):
    f = lambda a: jnp.asarray(a, dtype)                                                 # noqa: E731
    out = PJ.sample_from_uniforms(tab, f(e), jnp.zeros(e.size, jnp.int64), f(us), f(usg), f(uphi), f(d))
    assert out["ke_e"].dtype == dtype and out["dir_e"].dtype == dtype and out["omc_e"].dtype == dtype
    return {k: np.asarray(v).astype(np.float64) if v.dtype == dtype else np.asarray(v) for k, v in out.items()}


def _omc_rtol(e, r, eps):
    """Rounding of 1 - cos theta in the reference's literal expressions: (1 - beta) / beta loses 1 / (1 - beta) and
    (A + 2)^2 - 4 r loses (A + 2)^2 / (4 (1 - r) + A (A + 4)) of eps (r: the accepted proposal's uniform)."""
    tau = np.maximum(e, P.SG_EMIN) / ME
    gam = 1 + tau
    beta = np.sqrt(tau * (tau + 2)) / gam
    omb = 1 / (gam * gam * (1 + beta))
    ac = omb / beta
    return 16 * eps * (1 + 1 / omb + (ac + 2) ** 2 / (4 * (1 - r) + ac * (ac + 4)))


def _dir_tol(t, rt, eps):
    """Direction tolerance per lane for 1 - cos theta t known to relative rt: 64 eps for the turn and azimuth, plus
    the sine's change |1 - t| rt t / sin and the rounding of 2 - t (2 eps / sin) where t > 1."""
    sint = np.sqrt(t * (2 - t))
    with np.errstate(divide="ignore", invalid="ignore"):
        extra = np.where(sint > 0, (np.abs(1 - t) * rt * t + 2 * eps * (t > 1)) / sint, 0.0)
    return 64 * eps + extra


@needs_data
def test_final_state_matches_the_reference_float64(els, tab):
    n = 20000
    e, d, us, usg, uphi = _draws(11, n)
    ref = P.sample_from_uniforms(els, Z_AR, e, us, usg, uphi, d)
    got = _jax_final(tab, jnp.float64, e, d, us, usg, uphi)
    for k in ("shell", "emitted", "sg_round", "open"):
        np.testing.assert_array_equal(got[k], ref[k], err_msg=k)
    assert not ref["open"].any()
    np.testing.assert_allclose(got["edep"], ref["edep"], rtol=0, atol=0)
    np.testing.assert_allclose(got["ke_e"], ref["ke_e"], rtol=0, atol=0)
    rnd = np.minimum(ref["sg_round"], usg.shape[0] - 1)
    rtol = _omc_rtol(e, usg[rnd, 0, np.arange(n)], EPS64)
    assert np.all(np.abs(got["omc_e"] - ref["omc_e"]) <= rtol * ref["omc_e"] + 1e-300)
    assert np.all(np.abs(got["dir_e"] - ref["dir_e"]) <= _dir_tol(ref["omc_e"], rtol, EPS64)[:, None])


@needs_data
def test_final_state_float32_within_its_rounding(els, tab):
    """Lanes whose discrete choices (shell, accepted round) agree: ke within eps32 (E + binding) (the binding energy
    is rounded to float32), edep within eps32 E, 1 - cos theta within 64 eps32 relative (about 30 roundings in
    the cancellation-free form, each at most eps32 / 2, A entering numerator and denominator), directions as
    _dir_tol. Lanes whose choices differ: at most the expected number of uniforms that
    fall within a rounding band (relative 64 eps32 per comparison) plus 5."""
    e, d, us, usg, uphi = _draws(12, 20000)
    _check_final_f32(els, e, d, us, usg, uphi, _jax_final(tab, jnp.float32, e, d, us, usg, uphi))


def _check_final_f32(els, e, d, us, usg, uphi, got):
    """test_final_state_float32_within_its_rounding's bounds, for float32 results got (as float64) of these draws."""
    el = els[Z_AR]
    n = e.size
    ref = P.sample_from_uniforms(els, Z_AR, e, us, usg, uphi, d)
    same = (got["shell"] == ref["shell"]) & (got["sg_round"] == ref["sg_round"])
    rounds = np.minimum(ref["sg_round"], usg.shape[0] - 1)
    allowed = n * (2 * el.n_used * _fit_cond(el, e).max() + 2 * (rounds.mean() + 1)) * 64 * EPS32 + 5
    assert np.sum(~same) <= allowed
    s = same
    b = el.high[ref["shell"] * 7 + 1]
    assert np.all(np.abs(got["ke_e"] - ref["ke_e"])[s] <= (EPS32 * (e + b))[s])
    assert np.all(np.abs(got["edep"] - ref["edep"])[s] <= (EPS32 * e)[s])
    t = ref["omc_e"]
    rt = 64 * EPS32 + _omc_rtol(e, usg[rounds, 0, np.arange(n)], EPS64)
    assert np.all(np.abs(got["omc_e"] - t)[s] <= (rt * t)[s])
    assert np.all(np.abs(got["dir_e"] - ref["dir_e"])[s] <= _dir_tol(t, rt, EPS32)[s][:, None])


@needs_data
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_energy_is_conserved(els, tab, dtype):
    n = 20000
    rng = np.random.default_rng(5)
    e = 10 ** rng.uniform(-5.5, 2.5, n)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    out = PJ.sample(jax.random.PRNGKey(1), tab, jnp.asarray(e, dtype), jnp.zeros(n, jnp.int64), jnp.asarray(d, dtype))
    assert out["ke_e"].dtype == dtype and out["edep"].dtype == dtype and out["dir_e"].dtype == dtype
    eps = float(jnp.finfo(dtype).eps)
    e_in = np.asarray(jnp.asarray(e, dtype), np.float64)
    ke, edep = np.asarray(out["ke_e"], np.float64), np.asarray(out["edep"], np.float64)
    assert np.all(np.abs(ke + edep - e_in) <= 2 * eps * e_in)
    assert np.all(ke >= 0) and np.all(edep >= 0)
    assert not np.asarray(out["open"]).any()
    dirs = np.asarray(out["dir_e"], np.float64)
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1.0, atol=16 * eps)
    em = np.asarray(out["emitted"])
    b = els[Z_AR].high[np.asarray(out["shell"]) * 7 + 1]
    np.testing.assert_allclose(np.asarray(out["edep"], np.float64)[em], b[em], rtol=eps)


# --- angular distribution --------------------------------------------------------------------------------------------

def _sauter_cdf(e_gamma):
    """CDF of 1 - cos theta under the Sauter-Gavrila density (Penelope 2014 eq. 2.28, as G4SauterGavrila samples it):
    p(t) ~ t (2 - t) / (A + t)^3 (1 / (A + t) + a1), A = 1 / beta - 1, a1 = beta gamma (gamma - 1) (gamma - 2) / 2,
    for the photon energy; trapezoid on a geometric grid of 400001 points (relative error below 1e-8)."""
    tau = max(e_gamma, P.SG_EMIN) / ME
    gam = 1 + tau
    beta = np.sqrt(tau * (tau + 2)) / gam
    A = 1 / beta - 1
    a1 = 0.5 * beta * gam * tau * (gam - 2)
    t = np.concatenate([[0.0], np.geomspace(min(A, 1.0) * 1e-6, 2.0, 400001)])
    p = t * (2 - t) / (A + t) ** 3 * (1 / (A + t) + a1)
    c = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(t))])
    return lambda x: np.interp(x, t, c / c[-1])


@needs_data
@pytest.mark.parametrize("e0", [0.005, 0.1, 1.0, 20.0])
def test_angular_distribution_is_sauter_gavrila(tab, e0):
    n = 20000
    cdf = _sauter_cdf(e0)
    for dtype, seed in ((jnp.float64, 1), (jnp.float32, 2)):
        out = PJ.sample(jax.random.PRNGKey(seed), tab, jnp.full(n, e0, dtype), jnp.zeros(n, jnp.int64))
        assert stats.kstest(np.asarray(out["omc_e"], np.float64), cdf).pvalue > 1e-3, dtype
    ref = P.sauter_gavrila_omc_rng(np.random.default_rng(3), np.full(n, e0))
    assert stats.kstest(ref, cdf).pvalue > 1e-3


@needs_data
def test_electron_follows_the_photon_above_100_mev(tab):
    n = 100
    out = PJ.sample(jax.random.PRNGKey(0), tab, jnp.full(n, 150.0, jnp.float64), jnp.zeros(n, jnp.int64))
    np.testing.assert_array_equal(np.asarray(out["omc_e"]), 0.0)
    np.testing.assert_allclose(np.asarray(out["dir_e"]), np.tile([0.0, 0.0, 1.0], (n, 1)), atol=0)


# --- vmap, mixtures, other elements ----------------------------------------------------------------------------------

@needs_data
def test_vmap_and_jit_match_the_unbatched_call(tab):
    nb, n = 3, 500
    rng = np.random.default_rng(9)
    e = jnp.asarray(10 ** rng.uniform(-5, 2, (nb, n)), jnp.float64)
    el = jnp.zeros((nb, n), jnp.int64)
    keys = jax.random.split(jax.random.PRNGKey(4), nb)
    batched = jax.jit(jax.vmap(lambda k, x, z: PJ.sample(k, tab, x, z)))(keys, e, el)
    for i in range(nb):
        one = PJ.sample(keys[i], tab, e[i], el[i])
        for k in ("shell", "sg_round", "emitted"):
            np.testing.assert_array_equal(np.asarray(batched[k][i]), np.asarray(one[k]), err_msg=k)
        for k in ("ke_e", "edep", "omc_e", "dir_e"):
            np.testing.assert_allclose(np.asarray(batched[k][i]), np.asarray(one[k]), rtol=1e-13, atol=1e-15,
                                       err_msg=k)
    xs = jax.vmap(lambda x, z: PJ.xs_per_atom(tab, x, z))(e, el)
    np.testing.assert_allclose(np.asarray(xs[1]), np.asarray(PJ.xs_per_atom(tab, e[1], el[1])), rtol=1e-13)


def _available(zs):
    return [z for z in zs if all((DATA / f"{k}-{z}.dat").is_file() for k in ("pe-cs", "pe-high", "pe-low"))]


@needs_data
def test_select_element_matches_the_reference():
    zs = [Z_AR] + _available(OTHER_Z)[:2]
    if len(zs) == 1:
        zs = [Z_AR, Z_AR]
    els = P.load(zs, DATA)
    order = list(els)
    tab = PJ.table(els)
    n = 4000
    rng = np.random.default_rng(6)
    e = 10 ** rng.uniform(-4, 1, n)
    u = rng.random(n)
    na = rng.uniform(0.5, 2.0, (n, len(zs)))
    ref = P.select_element(els, u, e, zs, na)
    elems = jnp.asarray(np.tile([order.index(z) for z in zs], (n, 1)), jnp.int64)
    got = PJ.select_element(tab, jnp.asarray(u, jnp.float64), jnp.asarray(e, jnp.float64), elems,
                            jnp.asarray(na, jnp.float64))
    np.testing.assert_array_equal(np.asarray(got), ref)
    np.testing.assert_allclose(np.asarray(PJ.xs_per_volume(tab, jnp.asarray(e, jnp.float64), elems,
                                                           jnp.asarray(na, jnp.float64))),
                               P.xs_per_volume(els, e, zs, na), rtol=1e-13)


@needs_data
@pytest.mark.parametrize("z", OTHER_Z)
def test_other_elements_where_the_data_has_them(z):
    if not _available([z]):
        pytest.skip(f"no photoelectric files for Z={z} in {DATA}")
    els = P.load([z, Z_AR], DATA)
    tab = PJ.table(els)
    el = els[z]
    e = _energies(el)
    zero = jnp.zeros(e.size, jnp.int64)
    np.testing.assert_allclose(np.asarray(PJ.xs_per_atom(tab, jnp.asarray(e, jnp.float64), zero)),
                               P.xs_per_atom(el, e), rtol=1e-13)
    np.testing.assert_allclose(P.shell_probabilities(el, e).sum(1), 1.0, atol=1e-12)
    u = np.random.default_rng(z).random(e.size)
    np.testing.assert_array_equal(
        np.asarray(PJ.select_shell(tab, jnp.asarray(e, jnp.float64), zero, jnp.asarray(u, jnp.float64))),
        P.select_shell(el, e, u))
    out = PJ.sample(jax.random.PRNGKey(z), tab, jnp.asarray(e, jnp.float64), zero)
    np.testing.assert_allclose(np.asarray(out["ke_e"] + out["edep"]), e, rtol=2 * EPS64)


def test_spline_vector_matches_the_reference():
    """The pe-cs spline path (the non-default phot_epics2014 directory) on a synthetic table, no data needed: float64
    to rounding; float32 within 64 eps32 of the value plus the reference's change over an energy shift of 8 eps32
    (the nodes rounded to float32)."""
    x = 0.003 * 2.0 ** (np.arange(25) / 8.0)
    v = P._spline_vector(x, 1e-6 * x ** -2.5, True)
    assert v.d2 is not None
    high = np.array([10.0, x[0], 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    el = P.Element(1, 1, 1, high, high.copy(), v, None, np.zeros(0, np.int64), ())
    tab = PJ.table([el])
    e = np.concatenate([x, np.geomspace(x[0] * 0.9, x[-1] * 1.1, 2001)])
    vec = jnp.full(e.size, int(tab.cs_vec[0]), jnp.int64)
    got = np.asarray(PJ.vector_value(tab, vec, jnp.asarray(e, jnp.float64)))
    np.testing.assert_allclose(got, P.vector_value(v, e), rtol=1e-13)
    e32 = e.astype(np.float32).astype(np.float64)
    ref = P.vector_value(v, e32)
    got = np.asarray(PJ.vector_value(tab, vec, jnp.asarray(e32, jnp.float32)), np.float64)
    shift = np.maximum(np.abs(P.vector_value(v, e32 * (1 + 8 * EPS32)) - ref),
                       np.abs(P.vector_value(v, e32 * (1 - 8 * EPS32)) - ref))
    assert np.all(np.abs(got - ref) <= 64 * EPS32 * np.abs(ref) + shift)


@needs_epics2014
def test_epics2014_xs_matches_the_reference():
    els = P.load([Z_AR], EPICS2014)
    assert els[Z_AR].cs.d2 is not None
    tab = PJ.table(els)
    e = _energies(els[Z_AR])
    got = PJ.xs_per_atom(tab, jnp.asarray(e, jnp.float64), jnp.zeros(e.size, jnp.int64))
    np.testing.assert_allclose(np.asarray(got), P.xs_per_atom(els[Z_AR], e), rtol=1e-13)


FLOAT32 = r'''
import numpy as np, jax.numpy as jnp
from hepsimkernels import precision as dprec, photoelectric as P, photoelectric_jax as PJ
assert dprec.SINGLE
tab = PJ.table(P.load([18], DATA))
assert tab.vx.dtype == np.float32 and tab.high.dtype == np.float32, tab.vx.dtype   # registered module: float32 tables
a = np.load(IN)
xs = dprec.jit(lambda e, z: PJ.xs_per_atom(tab, e, z))(a["e_xs"], np.zeros(a["e_xs"].size, np.int64))
fs = dprec.jit(lambda e, z, us, usg, uphi, d: PJ.sample_from_uniforms(tab, e, z, us, usg, uphi, d))(
    a["e"], np.zeros(a["e"].size, np.int64), a["us"], a["usg"], a["uphi"], a["d"])
for v in (xs, fs["ke_e"], fs["edep"], fs["omc_e"], fs["dir_e"]):
    assert v.dtype == np.float32, v.dtype
np.savez(OUT, xs=np.asarray(xs), **{k: np.asarray(v) for k, v in fs.items()})
print("ok")
'''


@needs_data
def test_float32_mode_matches_float64(els, tmp_path):
    """The library's default device float (float32 mode, in a subprocess: the mode is read at import): float32
    tables from the registered module and kernels under dprec.jit, which casts the float64 inputs; the results
    are held to the in-process float32 bounds against the float64 reference."""
    el = els[Z_AR]
    e_xs = _energies(el)
    e, d, us, usg, uphi = _draws(14, 20000)
    np.savez(tmp_path / "in.npz", e_xs=e_xs, e=e, d=d, us=us, usg=usg, uphi=uphi)
    env = {k: v for k, v in os.environ.items() if k != "HEPSIMK_DEVICE_FLOAT"}
    env["PYTHONPATH"] = str(ROOT)
    head = f"DATA = {str(DATA)!r}\nIN = {str(tmp_path / 'in.npz')!r}\nOUT = {str(tmp_path / 'out.npz')!r}\n"
    r = subprocess.run([sys.executable, "-c", head + FLOAT32], env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]
    a = np.load(tmp_path / "out.npz")
    _check_xs_f32(el, e_xs.astype(np.float32).astype(np.float64), a["xs"].astype(np.float64))
    got = {k: (a[k].astype(np.float64) if a[k].dtype == np.float32 else a[k]) for k in a.files if k != "xs"}
    _check_final_f32(els, e, d, us, usg, uphi, got)
