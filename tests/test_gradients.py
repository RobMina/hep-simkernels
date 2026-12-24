"""Gradients of the deterministic device kernels against central finite differences (hepsimlib.testing.gradcheck), in
float64 and float32, and the field bank as a traced jit argument (pytree, no recompilation when its values change).

A differentiable fast-simulation path (an expected response, a likelihood, a calibration objective) needs correct
gradients of the deterministic pieces it is built from. Each check below compares jax.grad / jax.jacfwd of a kernel
with central differences along every input axis (gradcheck's tolerance per dtype: rtol 1e-6 in float64, 1e-2 in
float32, plus the rounding floor of the difference quotient), at test points away from kinks: positions inside a field
cell (not on a face), momenta away from the density-effect breakpoints X0 and X1, energies and ranges midway between
table knots (the interpolations are piecewise linear or log-log), cuts below Tmax, and inputs on the smooth side of
every clamp. Scale-free positive inputs (momenta, cuts, x/X0, variances) are differentiated in their logarithm, so the
float32 step (eps^(1/3) ~ 5e-3 of max(1, |x|)) stays inside the domain. Each check prints its largest relative error
(visible in the CI log without -s).

float32 runs in-process: the kernels compute in the dtype of their inputs (hepsimkernels.precision.float_of outside a
dprec.jit kernel, and dprec.jit is jax.jit in the float64 mode the suite pins), so float32 inputs and tables give a
float32 program; each check also asserts that the output dtype is the input dtype. No global JAX setting is changed
(x64 stays on, as every device module sets it at import).

Covered:
  * field_jax: FieldBank.evaluate in the position (plain and y-reflected map), in the scale (with_scale) and in the
    field values (with_grid; the gradient is also checked to vanish off the cell's corners); grid_field in the
    position;
  * ehelix_jax: helix (in x, u, |p|, B, s), to_plane (forward mode: it holds while loops; in |p|, B, z of the plane),
    rk4 in a FieldBank (in the start point, the bank's scale and |p|), axis_circle, to_z_uniform_bz;
  * eloss_jax: dedx_restricted (restricted and full mean, in |p| and the cut), delta_rate (in |p| and the cut);
  * msc_jax: highland_theta0, tail_threshold (Newton solution), kink_core, kink_dir, to_plane, band_scatter (the
    crossing scattered at once, at fixed normals: in |p| and the band x/X0);
  * xcom_jax: mu_rho (log-log interpolation, in the energy between knots), uncollided_weight (energy, distance,
    density);
  * transport_jax: csda_range, range_loss (in |p| and the length), p_after, highland_var_increment, box_exit, kick
    (float64 only: kick builds its reference axes without a dtype, so a float32 input is promoted to float64);
  * reach_jax: equivalent_length, ke_after (between table knots);
  * decays_jax: boost, two_body_momentum;
  * fitmaterial_jax: energy_loss (Moyal mean), energy_loss_var, scatter_angle_var (in |p| and the path length).

Skipped, and why:
  * samplers: eloss_jax.sample_loss / sample_loss_electron / sample_loss_rounds / delta_sum, transport_jax.slab_loss
    and msc_sample, msc_jax.thin_layer / nuclear_tail / poisson_small, muradiative_jax, munuclear_jax, gammasec_jax,
    musecondaries_jax, decays_jax.isotropic / two_body_massless, variance_reduction_jax, eslab_jax and slab_jax lane
    steps, photon_source_jax.slab_source: random draws (their gradients need a reparametrisation or a score-function
    estimator, not a finite-difference check of a fixed-key output);
  * photon_source_jax.write_births / empty_records: buffer bookkeeping (integer slots; values are copied unchanged);
  * ehelix_jax.propagate / propagate_to_planes, transport_jax.StepTransport: the number of steps and the plane hit
    are discrete functions of the inputs, and reverse mode does not pass their while loops;
  * geometry (world_jax, csg_jax, navigator_jax, crossings_jax, reach_jax margins and entries, transport_jax
    box_exit_gap): material columns and crossings are piecewise in the inputs (a path length jumps where a line
    starts or stops touching a piece; minima over faces and envelopes switch), so they are only differentiable
    between those events and are not a fitting target here;
  * field_jax.first_containing: grid_field per map with a first-containing switch (covered through grid_field and
    FieldBank.evaluate);
  * the per-material rate tables of gammasec_jax / musecondaries_jax / munuclear_jax (rates, rate_per_mm): deterministic
    and linear in ln E between nodes like xcom_jax.mu_rho, but their tables are built from the process models'
    cross sections; left for the process-level gradient work.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
jax = pytest.importorskip("jax")
import jax.numpy as jnp                                                    # noqa: E402

from hepsimlib.testing import gradcheck as GC                              # noqa: E402

from hepsimkernels import eloss as E, materials as M, reach as R, transport as T, xcom as X   # noqa: E402
from hepsimkernels import decays_jax as DJ, ehelix_jax as HJ, eloss_jax as EJ, field_jax as FJ   # noqa: E402
from hepsimkernels import fitmaterial as FM, fitmaterial_jax as FMJ, msc_jax as MJ        # noqa: E402
from hepsimkernels import reach_jax as RJ, transport_jax as TJ, xcom_jax as XJ            # noqa: E402

jax.config.update("jax_enable_x64", True)

DTYPES = [pytest.param(np.float64, id="float64"), pytest.param(np.float32, id="float32")]
AL_CSV = ROOT / "tests" / "data" / "xcom_al_MDATX3.013.csv"
AL_GAPS = [(0.0015595, 0.0015596)]


@pytest.fixture
def check(capsys):
    """check(name, f, x, dtype, jacobian=False, **gradcheck kwargs): jit f, compare its gradient (scalar f) or
    Jacobian (vector f) with central differences at x in dtype, print the largest relative error past the capture,
    assert the output keeps dtype, and assert the check passed. Returns the GradientReport."""
    def run(name, f, x, dtype, jacobian=False, **kw):
        f = jax.jit(f)
        x = np.asarray(x, dtype)
        rep = (GC.check_jacobian if jacobian else GC.check_gradient)(f, x, **kw)
        out = f(jnp.asarray(x))
        with capsys.disabled():
            print(f"\n[gradcheck] {name} [{np.dtype(dtype).name}] max relative error {rep.max_rel_error:.3g}"
                  f" ({len(rep.step)} directions)")
        assert out.dtype == np.dtype(dtype), (name, out.dtype)
        rep.assert_ok()
        return rep
    return run


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# --------------------------------------------------------------------------------------------- field maps

def solenoid_grid(lo, d, n, b0=1.0, grad=-2e-4, seed=0):
    """A smooth solenoid-like field on a grid (B_z = b0 + grad z, B_r = -grad r / 2) plus small noise, so the
    trilinear interpolation is not exact."""
    lo, d, n = np.asarray(lo, float), np.asarray(d, float), np.asarray(n)
    ax = [lo[k] + d[k] * np.arange(n[k]) for k in range(3)]
    X_, Y_, Z_ = np.meshgrid(*ax, indexing="ij")
    g = np.stack([-grad * X_ / 2, -grad * Y_ / 2, b0 + grad * Z_], -1)
    return g + 1e-3 * np.random.default_rng(seed).normal(size=g.shape)


MAPS = [  # (lo, spacing, n, grid, reflect_y): an inner map and a coarser y-reflected map around it
    ([-200.0, -200.0, -500.0], [40.0, 40.0, 50.0], [11, 11, 21],
     solenoid_grid([-200, -200, -500], [40, 40, 50], [11, 11, 21], 1.0), False),
    ([-400.0, 0.0, -800.0], [80.0, 80.0, 100.0], [11, 6, 17],
     solenoid_grid([-400, 0, -800], [80, 80, 100], [11, 6, 17], 0.8, seed=1), True),
]
# P1 in the inner map at cell coordinates (5.625, 3.625, 12.6); P2 only in the reflected map (y < 0) at
# (8.625, 3.375, 14.4): every coordinate at least 0.375 cells (15 mm) from a cell face.
POINTS = np.array([[25.0, -55.0, 130.0], [290.0, -270.0, 640.0]])
W = np.array([[0.3, -0.5, 1.0], [-0.7, 0.4, 0.6]])      # weights of a scalar summary of B at POINTS


def _corner_entries(x):
    """Indices into the raveled concatenated grid (points, 3) of the 8 corners x 3 components of the cell that holds x
    in its first containing map (|y| in a reflected map)."""
    base = 0
    for lo, d, n, _, refl in MAPS:
        lo, d, n = np.asarray(lo), np.asarray(d), np.asarray(n)
        pos = np.array([x[0], abs(x[1]) if refl else x[1], x[2]])
        if np.all((pos >= lo) & (pos <= lo + d * (n - 1))):
            i = np.floor((pos - lo) / d).astype(int)
            return [3 * (base + ((i[0] + a) * n[1] + i[1] + b) * n[2] + i[2] + c) + k
                    for a in (0, 1) for b in (0, 1) for c in (0, 1) for k in range(3)]
        base += int(np.prod(n))
    raise ValueError("point outside every map")


@pytest.mark.parametrize("dtype", DTYPES)
def test_bank_evaluate_in_position(check, dtype):
    bank = FJ.FieldBank(MAPS, 0.9, dtype)
    check("field_jax.FieldBank.evaluate d/dx", lambda v: bank.evaluate(v.reshape(2, 3))[0].ravel(), POINTS.ravel(),
          dtype, jacobian=True)


@pytest.mark.parametrize("dtype", DTYPES)
def test_bank_evaluate_in_scale(check, dtype):
    bank = FJ.FieldBank(MAPS, 0.9, dtype)
    x, w = jnp.asarray(POINTS, dtype), jnp.asarray(W, dtype)
    check("field_jax.FieldBank.with_scale d/dscale", lambda v: jnp.sum(w * bank.with_scale(v[0]).evaluate(x)[0]),
          [0.9], dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_bank_evaluate_in_grid_values(check, dtype):
    """Along each of the 48 field values the two points read (8 corners x 3 components each) and 4 random
    combinations of them; the gradient vanishes on every other grid value."""
    bank = FJ.FieldBank(MAPS, 0.9, dtype)
    x, w = jnp.asarray(POINTS, dtype), jnp.asarray(W, dtype)
    shape = bank.grid.shape
    f = lambda g: jnp.sum(w * bank.with_grid(g.reshape(shape)).evaluate(x)[0])       # noqa: E731
    idx = np.array(_corner_entries(POINTS[0]) + _corner_entries(POINTS[1]))
    g0 = np.asarray(bank.grid, np.float64).ravel()
    dirs = np.zeros((len(idx) + 4, g0.size))
    dirs[np.arange(len(idx)), idx] = 1.0
    dirs[len(idx):, idx] = np.random.default_rng(5).normal(size=(4, len(idx)))
    check("field_jax.FieldBank.with_grid d/dgrid", f, g0, dtype, directions=dirs)
    g = np.asarray(jax.grad(f)(jnp.asarray(g0, dtype)))
    off = np.ones(g.size, bool)
    off[idx] = False
    assert np.all(g[off] == 0) and np.count_nonzero(g[idx]) > 0.9 * len(idx)


@pytest.mark.parametrize("dtype", DTYPES)
def test_grid_field_in_position(check, dtype):
    lo, d, n, B, _ = MAPS[0]
    fm = FJ.grid_map(lo, d, n, B, dtype)
    check("field_jax.grid_field d/dx", lambda v: FJ.grid_field(fm, v[None, :])[0], POINTS[0], dtype, jacobian=True)


# --------------------------------------------------------------------------------------------- helix and RK4

U0 = _unit([0.4, 0.3, 0.866])
X0 = np.array([10.0, 20.0, 30.0])
B0 = np.array([0.1, -0.2, 1.0])


@pytest.mark.parametrize("dtype", DTYPES)
def test_helix(check, dtype):
    """Exact helix over 150 mm at 100 MeV/c in about 1 T (a 0.46 rad turn): positions and directions in x, u, |p|,
    B and s."""
    def f(v):
        xn, un = HJ.helix(v[None, 0:3], v[None, 3:6], v[6:7], -1.0, v[None, 7:10], v[10:11])
        return jnp.concatenate([xn[0], un[0]])
    check("ehelix_jax.helix", f, np.r_[X0, U0, 100.0, B0, 150.0], dtype, jacobian=True)


@pytest.mark.parametrize("dtype", DTYPES)
def test_helix_to_plane(check, dtype):
    """Path to the plane z = 150 mm (about 140 mm of helix), forward mode through the scan and bisection loops: the
    two closing Newton steps carry the implicit derivative."""
    x, u = jnp.asarray(X0[None], dtype), jnp.asarray(U0[None], dtype)
    smax = jnp.full(1, 400.0, dtype)

    def f(v):
        return HJ.to_plane(x, u, jnp.exp(v[0:1]), -1.0, v[None, 1:4], v[4], smax)
    check("ehelix_jax.to_plane", f, np.r_[np.log(100.0), B0, 150.0], dtype, jacobian=True)


@pytest.mark.parametrize("dtype", DTYPES)
def test_rk4_in_bank(check, dtype):
    """One 4 mm RK4 step at 20 MeV/c from P1 in the bank (all four field evaluations stay inside P1's cell): end
    point and direction in the start point, the bank's scale (with_scale) and ln |p|."""
    bank = FJ.FieldBank(MAPS, 0.9, dtype)
    u = jnp.asarray(_unit([0.3, -0.2, 0.93])[None], dtype)
    h = jnp.full(1, 4.0, dtype)

    def f(v):
        xe, ue, _ = HJ.rk4(bank.with_scale(v[3]), v[None, 0:3], u, -HJ.K / jnp.exp(v[4:5]), h)
        return jnp.concatenate([xe[0], ue[0]])
    check("ehelix_jax.rk4 (FieldBank, scale)", f, np.r_[POINTS[0], 0.9, np.log(20.0)], dtype, jacobian=True)


@pytest.mark.parametrize("dtype", DTYPES)
def test_axis_circle(check, dtype):
    """Transverse circle (radius, centre distance from the axis point (5, -3) mm) in the position, the transverse
    momentum and Bz."""
    def f(v):
        zero = jnp.zeros_like(v[0])
        R_, rc = HJ.axis_circle(jnp.stack([v[0], v[1], zero])[None], jnp.stack([v[2], v[3], zero + 100.0])[None],
                                (5.0, -3.0), v[4])
        return jnp.concatenate([R_, rc])
    check("ehelix_jax.axis_circle", f, [30.0, -40.0, 60.0, 80.0, 1.0], dtype, jacobian=True)


@pytest.mark.parametrize("dtype", DTYPES)
def test_to_z_uniform_bz(check, dtype):
    def f(v):
        xn, un = HJ.to_z_uniform_bz(v[None, 0:3], v[None, 3:6], jnp.exp(v[6:7]), v[7], v[8])
        return jnp.concatenate([xn[0], un[0]])
    check("ehelix_jax.to_z_uniform_bz", f, np.r_[X0, U0, np.log(100.0), 1.0, 200.0], dtype, jacobian=True)


# --------------------------------------------------------------------------------------------- energy loss

def _away_from_density_breaks(mat, p):
    """log10(beta gamma) of a muon at p is at least 0.05 from the density-effect breakpoints X0 and X1."""
    _, X0_, X1_, *_ = mat.density_params()
    x = np.log10(p / E.MMU)
    assert min(abs(x - X0_), abs(x - X1_)) > 0.05, (p, x, X0_, X1_)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("p,tcut", [(200.0, 1e-3), (300.0, 0.05), (3000.0, 0.1)])
def test_dedx_restricted(check, dtype, p, tcut):
    """Restricted mean dE/dx in Al in ln |p| and ln Tcut (Tcut well below Tmax)."""
    _away_from_density_breaks(M.ALUMINIUM, p)
    f = lambda v: EJ.dedx_restricted(M.ALUMINIUM, jnp.exp(v[0:1]), jnp.exp(v[1]))[0]    # noqa: E731
    check(f"eloss_jax.dedx_restricted p={p:g} tcut={tcut:g}", f, np.log([p, tcut]), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("p", [200.0, 3000.0])
def test_dedx_full_mean(check, dtype, p):
    """Unrestricted mean dE/dx (cut at Tmax) in ln |p|."""
    _away_from_density_breaks(M.ALUMINIUM, p)
    f = lambda v: EJ.dedx_restricted(M.ALUMINIUM, jnp.exp(v), 1e9)[0]                  # noqa: E731
    check(f"eloss_jax.dedx_restricted p={p:g} full", f, [np.log(p)], dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("p,tcut", [(300.0, 1.0), (3000.0, 10.0)])
def test_delta_rate(check, dtype, p, tcut):
    f = lambda v: EJ.delta_rate(M.ALUMINIUM, jnp.exp(v[0:1]), jnp.exp(v[1]))[0]        # noqa: E731
    check(f"eloss_jax.delta_rate p={p:g} tcut={tcut:g}", f, np.log([p, tcut]), dtype)


# --------------------------------------------------------------------------------------------- multiple scattering

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("p,xx0", [(300.0, 0.01), (100.0, 0.3)])
def test_highland_theta0(check, dtype, p, xx0):
    f = lambda v: MJ.highland_theta0(jnp.exp(v[0]), jnp.exp(v[1]))                     # noqa: E731
    check(f"msc_jax.highland_theta0 p={p:g} x/X0={xx0:g}", f, np.log([p, xx0]), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_tail_threshold(check, dtype):
    """Newton solution of u^4 exp(-u^2/2) = 2 chi_c^2 / theta0^2 (u ~ 5.0 here) in ln chi_c^2 and ln theta0; and
    without a crossing (2 theta0 there: no dependence on chi_c^2, finite)."""
    f = lambda v: MJ.tail_threshold(jnp.exp(v[0:1]), jnp.exp(v[1:2]))[0]               # noqa: E731
    check("msc_jax.tail_threshold", f, np.log([1e-7, 0.01]), dtype)
    check("msc_jax.tail_threshold (no crossing)", f, np.log([2e-6, 1e-3]), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_kink_core(check, dtype):
    z = jnp.asarray([[0.3, -1.2, 0.7, 0.5]], dtype)

    def f(v):
        dth, dy, a = MJ.kink_core(z, jnp.exp(v[0:1]), v[1:2], v[2:3])
        return jnp.concatenate([dth[0], dy[0], a])
    check("msc_jax.kink_core", f, [np.log(1e-4), 0.5, 0.4], dtype, jacobian=True)


@pytest.mark.parametrize("dtype", DTYPES)
def test_kink_dir(check, dtype):
    f = lambda v: MJ.kink_dir(v[None, 0:3], v[None, 3:5])[0]                           # noqa: E731
    check("msc_jax.kink_dir", f, np.r_[_unit([0.3, 0.5, 0.81]), 0.01, -0.02], dtype, jacobian=True)


O_MSC = np.array([10.0, -500.0, 20.0])
D_MSC = _unit([0.2, 0.9, 0.3])


@pytest.mark.parametrize("dtype", DTYPES)
def test_msc_to_plane(check, dtype):
    def f(v):
        pt, dn, length = MJ.to_plane(v[None, 0:3], v[None, 3:6], v[None, 6:8], v[None, 8:10], 0.0)
        return jnp.concatenate([pt[0], dn[0], length])
    check("msc_jax.to_plane", f, np.r_[O_MSC, D_MSC, 0.01, -0.02, 0.3, -0.1], dtype, jacobian=True)


@pytest.mark.parametrize("dtype", DTYPES)
def test_band_scatter(check, dtype):
    """Three bands (x/X0 2e-3, 5e-3, 3e-3; lever arms 300, 200, 100 mm) scattered at once onto y = 0 at fixed normals:
    the point, direction and path in ln |p| and ln x/X0 of each band."""
    zt, zy = jnp.asarray([[0.5, -0.8]], dtype), jnp.asarray([[1.1, 0.3]], dtype)
    o, d = jnp.asarray(O_MSC[None], dtype), jnp.asarray(D_MSC[None], dtype)
    bh = jnp.asarray([[300.0, 200.0, 100.0]], dtype)

    def f(v):
        pt, dn, length = MJ.band_scatter(zt, zy, o, d, jnp.exp(v[0:1]), 0.0, jnp.exp(v[None, 1:4]), bh)
        return jnp.concatenate([pt[0], dn[0], length])
    check("msc_jax.band_scatter", f, np.log([300.0, 2e-3, 5e-3, 3e-3]), dtype, jacobian=True)


# --------------------------------------------------------------------------------------------- photon attenuation

@pytest.fixture(scope="module")
def al_table():
    tab = X.read_csv(AL_CSV, gaps=AL_GAPS)
    return tab, XJ.device_table(tab)


def _log_midpoints(grid, targets):
    """Geometric midpoints of the knot intervals of grid that hold the targets."""
    grid = np.asarray(grid)
    i = np.searchsorted(grid, targets) - 1
    assert np.all(grid[i + 1] > grid[i] * 1.05)
    return np.sqrt(grid[i] * grid[i + 1])


@pytest.mark.parametrize("dtype", DTYPES)
def test_xcom_mu_rho(check, dtype, al_table):
    tab, dt = al_table
    e = _log_midpoints(tab.energy, [0.1, 1.0, 20.0])
    check("xcom_jax.mu_rho", lambda v: XJ.mu_rho(dt, jnp.exp(v)), np.log(e), dtype, jacobian=True)


@pytest.mark.parametrize("dtype", DTYPES)
def test_xcom_uncollided_weight(check, dtype, al_table):
    tab, dt = al_table
    e = _log_midpoints(tab.energy, [1.0])[0]
    f = lambda v: XJ.uncollided_weight(dt, jnp.exp(v[0:1]), v[1:2], v[2:3])["weight"][0]   # noqa: E731
    check("xcom_jax.uncollided_weight", f, [np.log(e), 50.0, 2.7], dtype)


# --------------------------------------------------------------------------------------------- transport pieces

def _mid(grid, target):
    """Midpoint of the knot interval of grid that holds target."""
    i = int(np.searchsorted(grid, target))
    return 0.5 * (grid[i - 1] + grid[i])


def _p_of_tk(tk):
    return np.sqrt((tk + E.MMU) ** 2 - E.MMU ** 2)


@pytest.fixture(scope="module")
def al_range():
    return T.range_table(M.ALUMINIUM)


@pytest.mark.parametrize("dtype", DTYPES)
def test_csda_range(check, dtype, al_range):
    tg, rg = (jnp.asarray(a, dtype) for a in al_range)
    p = _p_of_tk(_mid(al_range[0], 200.0))
    check("transport_jax.csda_range", lambda v: TJ.csda_range(tg, rg, jnp.exp(v))[0], [np.log(p)], dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_range_loss(check, dtype, al_range):
    """Loss over a length that leaves half the range, both interpolations between knots, in ln |p| and the length."""
    tg64, rg64 = al_range
    tk = _mid(tg64, 200.0)
    r0 = np.interp(tk, tg64, rg64)
    length = r0 - _mid(rg64, 0.5 * r0)
    tg, rg = jnp.asarray(tg64, dtype), jnp.asarray(rg64, dtype)
    f = lambda v: TJ.range_loss(tg, rg, jnp.exp(v[0:1]), v[1:2])[0]                     # noqa: E731
    check("transport_jax.range_loss", f, [np.log(_p_of_tk(tk)), length], dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_p_after(check, dtype):
    check("transport_jax.p_after", lambda v: TJ.p_after(jnp.exp(v[0]), v[1]), [np.log(300.0), 5.0], dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_highland_var_increment(check, dtype):
    f = lambda v: TJ.highland_var_increment(jnp.exp(v[0]), jnp.exp(v[1]), jnp.exp(v[2]))   # noqa: E731
    check("transport_jax.highland_var_increment", f, np.log([300.0, 0.01, 0.03]), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_box_exit(check, dtype):
    """Exit distance from inside a 200 mm cube through its +z face (the next face is 150 mm further on)."""
    lo, hi = jnp.full(3, -100.0, dtype), jnp.full(3, 100.0, dtype)
    f = lambda v: TJ.box_exit(v[None, 0:3], v[None, 3:6], lo, hi)[0]                   # noqa: E731
    check("transport_jax.box_exit", f, np.r_[10.0, -20.0, 30.0, _unit([0.3, 0.5, 0.81])], dtype)


def test_kick(check):
    def f(v):
        pos, dn = TJ.kick(v[None, 0:3], v[None, 3:6], v[None, 6:8], v[None, 8:10])
        return jnp.concatenate([pos[0], dn[0]])
    check("transport_jax.kick", f, np.r_[O_MSC, D_MSC, 0.01, -0.02, 0.3, -0.1], np.float64, jacobian=True)


# --------------------------------------------------------------------------------------------- reach

@pytest.mark.parametrize("dtype", DTYPES)
def test_equivalent_length(check, dtype):
    scales = jnp.asarray([1.0, 0.6], dtype)
    f = lambda v: RJ.equivalent_length(v[None, 0:2], scales, v[2:3], 0.002)[0]          # noqa: E731
    check("reach_jax.equivalent_length", f, [120.0, 80.0, 500.0], dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_ke_after(check, dtype):
    rt = R.RangeTable(M.ALUMINIUM)
    tk = _mid(rt.tk, 1000.0)
    r0 = np.interp(tk, rt.tk, rt.r)
    length = r0 - _mid(rt.r, 0.5 * r0)
    tab_tk, tab_r = jnp.asarray(rt.tk, dtype), jnp.asarray(rt.r, dtype)
    f = lambda v: RJ.ke_after(jnp.exp(v[0:1]), v[1:2], tab_tk, tab_r)[0]               # noqa: E731
    check("reach_jax.ke_after", f, [np.log(tk), length], dtype)


# --------------------------------------------------------------------------------------------- decays

MPI = 139.57039


@pytest.mark.parametrize("dtype", DTYPES)
def test_boost(check, dtype):
    """Lab momentum of a muon (rest-frame momentum pv) from a pion of momentum P, in pv and P."""
    def f(v):
        pv, P = v[None, 0:3], v[None, 3:6]
        e = jnp.sqrt(jnp.sum(pv * pv, 1) + E.MMU ** 2)
        En = jnp.sqrt(jnp.sum(P * P, 1) + MPI ** 2)
        return DJ.boost(e, pv, P, En, jnp.full(1, MPI, v.dtype))[0]
    check("decays_jax.boost", f, [10.0, -20.0, 25.0, 50.0, 30.0, 200.0], dtype, jacobian=True)


@pytest.mark.parametrize("dtype", DTYPES)
def test_two_body_momentum(check, dtype):
    check("decays_jax.two_body_momentum", lambda v: DJ.two_body_momentum(v[0], E.MMU, 0.0), [MPI], dtype)


# --------------------------------------------------------------------------------------------- track-fit material

FIT_ELEMENTS = "Elements_list\nAluminium Al 13 26.9815 0\n"
FIT_MATERIALS = "Materials_list\nAluminum 2.699 13 26.98 1 1.0 Aluminium 0 -1 0 0 0 1 solid\n"


def _host_floats(v):
    if isinstance(v, (list, tuple)):
        return [_host_floats(a) for a in v]
    return float(v) if isinstance(v, (float, np.floating)) else v


@pytest.fixture(scope="module")
def fit_al(tmp_path_factory):
    d = tmp_path_factory.mktemp("matenv")
    (d / "ElementsList.data").write_text(FIT_ELEMENTS)
    (d / "MaterialsList.data").write_text(FIT_MATERIALS)
    m = FM.det_material(FM.MatEnv.from_dir(str(d)).material("Aluminum"), elossmode=1, solid=0.999999,
                        gas=0.9999999, ebrems=0.03)
    return {k: _host_floats(v) for k, v in m.items()}


@pytest.mark.parametrize("dtype", DTYPES)
def test_fitmaterial(check, dtype, fit_al):
    """Moyal-mean energy loss, its variance and the scattering-angle variance of a 300 MeV/c muon over 2 mm of Al, in
    ln |p| and ln path."""
    x = np.log10(300.0 / E.MMU)
    assert min(abs(x - fit_al["x0"]), abs(x - fit_al["x1"])) > 0.05

    def f(v):
        mom, path = jnp.exp(v[0:1]), jnp.exp(v[1:2])
        return jnp.concatenate([FMJ.energy_loss(fit_al, mom, path, E.MMU),
                                FMJ.energy_loss_var(fit_al, mom, path, E.MMU),
                                FMJ.scatter_angle_var(fit_al, mom, path, E.MMU)])
    check("fitmaterial_jax.energy_loss/energy_loss_var/scatter_angle_var", f, np.log([300.0, 2.0]), dtype,
          jacobian=True)


# --------------------------------------------------------------------------------------------- the bank as a pytree

class _SubBank(FJ.FieldBank):
    """A downstream-style subclass: only an extra constructor."""

    @classmethod
    def doubled(cls, maps, dtype=None):
        return cls(maps, 2.0, dtype)


def _trace_count(f):
    size = getattr(f, "_cache_size", None)
    return size() if callable(size) else None


@pytest.mark.parametrize("cls", [FJ.FieldBank, _SubBank], ids=["FieldBank", "subclass"])
def test_bank_pytree_round_trip(cls):
    bank = cls(MAPS, 0.9)
    leaves, tdef = jax.tree_util.tree_flatten(bank)
    assert len(leaves) == 9 and all(isinstance(a, jax.Array) for a in leaves)
    assert leaves[-1] is bank.scale and leaves[-2] is bank.grid
    back = jax.tree_util.tree_unflatten(tdef, leaves)
    assert type(back) is cls and back.max_field_t == bank.max_field_t
    assert back.max_field_unscaled_t == bank.max_field_unscaled_t
    x = jnp.asarray(POINTS)
    np.testing.assert_array_equal(back.evaluate(x)[0], bank.evaluate(x)[0])
    assert type(jax.tree_util.tree_map(lambda a: a, bank)) is cls
    assert jax.tree_util.tree_structure(bank.with_grid(bank.grid * 2)) == tdef
    assert jax.tree_util.tree_structure(bank.with_scale(jnp.asarray(0.9))) == tdef
    if cls is _SubBank:
        assert type(cls.doubled(MAPS)) is cls


def test_subclass_extra_attributes_are_leaves_or_aux():
    bank = _SubBank.doubled(MAPS)
    bank.offset = jnp.asarray([0.0, 0.0, 0.25])      # an array attribute: a leaf
    bank.label = "ds"                               # anything else: auxiliary data
    leaves, tdef = jax.tree_util.tree_flatten(bank)
    assert len(leaves) == 10 and leaves[-1] is bank.offset
    back = jax.tree_util.tree_unflatten(tdef, leaves)
    assert type(back) is _SubBank and back.label == "ds"
    x = jnp.asarray(POINTS)
    out = jax.jit(lambda b, x: b(x) + b.offset)(bank, x)
    np.testing.assert_allclose(out, bank(x) + bank.offset, rtol=1e-12, atol=1e-15)


def test_new_values_do_not_recompile():
    """A jitted function of the bank (and of a traced scale through with_scale, or of a traced grid through
    with_grid) traces once for any values of the scale and the grid, and so does a bank built at another scale (the
    scale is a leaf, max_field_t a property of it)."""
    bank = FJ.FieldBank(MAPS, 0.9)
    x = jnp.asarray(POINTS)
    g2 = bank.grid * 1.1
    traces = []

    @jax.jit
    def f(b, s, x):
        traces.append(1)
        return b.with_scale(s).evaluate(x)[0]

    for b, s in ((bank, 0.9), (bank, 0.5), (bank.with_grid(g2), 0.5), (bank.with_grid(g2), -1.2)):
        np.testing.assert_allclose(f(b, s, x), b.with_scale(s).evaluate(x)[0], rtol=1e-12, atol=1e-15)
    assert len(traces) == 1
    assert _trace_count(f) in (None, 1)

    closed = []

    @jax.jit
    def h(g, s, x):
        closed.append(1)
        return bank.with_grid(g).with_scale(s).evaluate(x)[0]

    for g, s in ((bank.grid, 0.9), (g2, 0.3), (g2 * 0.5, 2.0)):
        np.testing.assert_allclose(h(g, s, x), bank.with_grid(g).with_scale(s).evaluate(x)[0], rtol=1e-12,
                                   atol=1e-15)
    assert len(closed) == 1

    direct = []

    @jax.jit
    def k(b, x):
        direct.append(1)
        return b.evaluate(x)[0]

    k(bank, x)
    k(bank.with_grid(g2), x)
    assert len(direct) == 1
    k(FJ.FieldBank(MAPS, 0.5), x)                  # another construction scale: the same program
    k(bank.with_scale(0.6), x)
    assert len(direct) == 1


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["float64", "float32"])
def test_scale_dtype_and_existing_behaviour(dtype):
    """scale is a 0-d array in the bank's float; a float32 bank given a float64 (traced or concrete) scale stays
    float32; outputs equal those of the bank built at that scale; max_field_t follows the scale as the bank holds it
    and is inf (unknown) while the scale is traced."""
    bank = FJ.FieldBank(MAPS, 0.9, dtype)
    unit = FJ.FieldBank(MAPS, 1.0, dtype)
    assert bank.scale.shape == () and bank.scale.dtype == dtype and float(bank.scale) == np.float64(dtype(0.9))
    assert bank.max_field_t == abs(float(bank.scale)) * bank.max_field_unscaled_t
    assert bank.max_field_t == pytest.approx(0.9 * bank.max_field_unscaled_t, rel=1e-6)
    x = jnp.asarray(POINTS, dtype)
    b, cov = bank.evaluate(x)
    assert b.dtype == dtype and bool(cov.all())
    np.testing.assert_array_equal(unit.with_scale(0.9).evaluate(x)[0], b)
    np.testing.assert_array_equal(unit.with_scale(np.float64(0.9)).evaluate(x)[0], b)
    concrete = unit.with_scale(jnp.asarray(-0.45, jnp.float64))
    assert concrete.scale.dtype == dtype
    assert concrete.max_field_t == abs(float(concrete.scale)) * unit.max_field_unscaled_t
    assert unit.with_scale(0.9).max_field_t == bank.max_field_t

    seen = []

    def f(s, x):
        traced = unit.with_scale(s)
        seen.append((traced.scale.dtype, traced.max_field_t))
        return traced.evaluate(x)[0]

    out = jax.jit(f)(jnp.asarray(0.9, jnp.float64), x)
    assert out.dtype == dtype and seen == [(np.dtype(dtype), np.inf)]
    eps = np.finfo(dtype).eps
    np.testing.assert_allclose(out, b, rtol=100 * eps, atol=10 * eps)


def test_non_finite_grid_bound_is_inf_and_cacheable():
    """A grid with a NaN has no bound (inf, as field.FieldBank); fresh banks of it still share one program."""
    maps = [(m[0], m[1], m[2], np.where(np.arange(np.asarray(m[3]).size).reshape(np.shape(m[3])) == 0, np.nan,
                                        np.asarray(m[3], float)), m[4]) for m in MAPS]
    traces = []

    @jax.jit
    def f(b, x):
        traces.append(1)
        return b.evaluate(x)[0]

    x = jnp.asarray(POINTS)
    for s in (0.9, 0.5):
        bank = FJ.FieldBank(maps, s)
        assert bank.max_field_unscaled_t == np.inf and bank.max_field_t == np.inf
        f(bank, x)
    assert len(traces) == 1


def test_with_grid_follows_the_grid_float():
    """A float32 grid in a float64 bank evaluates in float32 and equals the float32 bank; gmax stays below n - 1."""
    bank = FJ.FieldBank(MAPS, 0.9, np.float64)
    b32 = FJ.FieldBank(MAPS, 0.9, np.float32)
    conv = bank.with_grid(bank.grid.astype(jnp.float32))
    x = jnp.asarray(POINTS, jnp.float32)
    out = conv.evaluate(x)[0]
    assert out.dtype == jnp.float32
    assert all(a.dtype == jnp.float32 for a in (conv.lo, conv.sp, conv.hi, conv.gmax, conv.scale))
    assert bool(jnp.all(conv.gmax < (conv.n - 1))) and bool(jnp.all(b32.gmax < (b32.n - 1)))
    np.testing.assert_array_equal(out, b32.evaluate(x)[0])


def test_container_of_arrays_is_refused():
    bank = _SubBank.doubled(MAPS)
    bank.pair = (jnp.zeros(3), jnp.ones(3))
    with pytest.raises(TypeError, match="container"):
        jax.tree_util.tree_flatten(bank)


class _OffsetBank(FJ.FieldBank):
    """A subclass with an array of its own, declared as a leaf."""
    _LEAVES = FJ.FieldBank._LEAVES + ("offset",)

    def __init__(self, maps, scale=1.0, dtype=None):
        super().__init__(maps, scale, dtype)
        self.offset = jnp.asarray([0.0, 0.0, 0.25], self.grid.dtype)

    def __call__(self, x):
        return self.evaluate(x)[0] + self.offset


@pytest.mark.parametrize("declared", [True, False], ids=["declared", "undeclared"])
def test_subclass_arrays_survive_placeholder_reflattening(declared):
    """vmap (in_axes re-flattens the tree with placeholder leaves) and eval_shape (ShapeDtypeStruct leaves) keep a
    subclass's own arrays as leaves, declared in _LEAVES or not."""
    if declared:
        bank = _OffsetBank(MAPS, 0.9)
    else:
        bank = _SubBank.doubled(MAPS)
        bank.offset = jnp.asarray([0.0, 0.0, 0.25])
    xs = jnp.asarray(np.stack([POINTS, POINTS * 0.5]))
    out = jax.vmap(lambda b, x: b.evaluate(x)[0] + b.offset, in_axes=(None, 0))(bank, xs)
    ref = jnp.stack([bank.evaluate(x)[0] + bank.offset for x in xs])
    np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-15)
    shapes = jax.eval_shape(lambda b: b, bank)
    assert len(jax.tree_util.tree_leaves(shapes)) == len(jax.tree_util.tree_leaves(bank)) == 10
    leaves, tdef = jax.tree_util.tree_flatten(bank)
    back = jax.tree_util.tree_unflatten(tdef, [object()] * len(leaves))
    assert jax.tree_util.tree_structure(back) == tdef
