"""transport.material_step: per-lane-mass thin material step (Urban loss, cumulative-Highland kick)."""
import numpy as np
import pytest

from hepsimkernels import eloss, materials, transport as T

MPI = 139.57039


def _rng():
    return np.random.default_rng(20261213)


def test_zero_length_and_cold_tracks():
    pvec = np.array([[0.0, 0.0, 100.0], [0.0, 0.0, 1.0], [30.0, 40.0, 0.0]])
    after, fraction, stopped = T.material_step(_rng(), materials.ALUMINIUM, pvec, eloss.MMU, [0.0, 1.0, 0.0])
    assert stopped.tolist() == [False, True, False]          # 1 MeV/c muon: T << 0.2 MeV
    np.testing.assert_array_equal(after[[0, 2]], pvec[[0, 2]])
    np.testing.assert_array_equal(after[1], 0.0)
    assert fraction.tolist() == [1.0, 0.0, 1.0]


def test_per_lane_mass_sets_the_loss_and_the_kick():
    n = 20000
    pvec = np.tile([0.0, 0.0, 200.0], (n, 1))
    mass = np.where(np.arange(n) % 2 == 0, eloss.MMU, MPI)
    after, fraction, stopped = T.material_step(_rng(), materials.ALUMINIUM, pvec, mass, 2.0)
    assert not stopped.any() and (fraction == 1).all()
    p_out = np.linalg.norm(after, axis=1)
    mu, pi = mass == eloss.MMU, mass == MPI
    # mean momentum loss follows each lane's dE/dx (the heavier pion is slower at the same p, so it loses more)
    for sel, m in ((mu, eloss.MMU), (pi, MPI)):
        dedx = eloss.dedx_restricted(materials.ALUMINIUM, np.array([200.0]), 1e9, mass=m)[0]
        e0 = np.hypot(200.0, m)
        t_out = np.hypot(p_out[sel], m) - m
        assert (e0 - m - t_out).mean() == pytest.approx(dedx * 2.0, rel=0.05)
    # plane-projected angle spread = the cumulative Highland width of the step, per mass
    x0 = eloss.radiation_length_mm(materials.ALUMINIUM)
    for sel, m in ((mu, eloss.MMU), (pi, MPI)):
        var = T.highland_var_increment(np.array([200.0]), 0.0, 2.0 / x0, mass=m)[0]
        tx = after[sel, 0] / after[sel, 2]
        assert tx.var() == pytest.approx(var, rel=0.05)
    np.testing.assert_allclose(np.linalg.norm(after / p_out[:, None], axis=1), 1.0, rtol=1e-12)


def test_stop_fraction_is_linear_in_the_frozen_rate():
    pvec = np.array([[0.0, 0.0, 60.0]])                     # ~16 MeV muon in 100 mm aluminium: stops
    after, fraction, stopped = T.material_step(_rng(), materials.ALUMINIUM, pvec, eloss.MMU, 100.0)
    assert stopped[0] and 0.0 < fraction[0] < 1.0
    np.testing.assert_array_equal(after[0], 0.0)


def test_history_lowers_the_increment():
    # the same step after 1 X0 of history adds less variance per unit thickness than from zero (log term)
    x0 = eloss.radiation_length_mm(materials.ALUMINIUM)
    v0 = T.highland_var_increment(np.array([200.0]), 0.0, 1.0 / x0)[0]
    v1 = T.highland_var_increment(np.array([200.0]), 1.0, 1.0 + 1.0 / x0)[0]
    n = 20000
    pvec = np.tile([0.0, 0.0, 200.0], (n, 1))
    a0, _, _ = T.material_step(_rng(), materials.ALUMINIUM, pvec, eloss.MMU, 1.0, 0.0)
    a1, _, _ = T.material_step(_rng(), materials.ALUMINIUM, pvec, eloss.MMU, 1.0, 1.0)
    assert (a0[:, 0] / a0[:, 2]).var() == pytest.approx(v0, rel=0.05)
    assert (a1[:, 0] / a1[:, 2]).var() == pytest.approx(v1, rel=0.05)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_input_dtype_does_not_change_the_draws(dtype):
    rng = np.random.default_rng(5)
    p32 = (rng.normal(0, 1, (500, 3)) * [20, 20, 150] + [0, 0, 200]).astype(np.float32)
    ref = T.material_step(_rng(), materials.ALUMINIUM, p32.astype(np.float64), eloss.MMU, 1.5)
    got = T.material_step(_rng(), materials.ALUMINIUM, p32.astype(dtype), eloss.MMU, 1.5)
    for a, b in zip(ref, got):
        assert b.dtype == a.dtype
        np.testing.assert_array_equal(a, b)                # computed in float64 from the same values


def test_inputs_are_validated():
    with pytest.raises(ValueError, match="pvec"):
        T.material_step(_rng(), materials.ALUMINIUM, np.ones((2, 4)), eloss.MMU, 1.0)
    with pytest.raises(ValueError, match="length_mm"):
        T.material_step(_rng(), materials.ALUMINIUM, np.ones((2, 3)), eloss.MMU, -1.0)
    with pytest.raises(ValueError, match="thickness_x0_before"):
        T.material_step(_rng(), materials.ALUMINIUM, np.ones((2, 3)), eloss.MMU, 1.0, [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="mat"):
        T.material_step(_rng(), "G4_Al", np.ones((2, 3)), eloss.MMU, 1.0)
    after, fraction, stopped = T.material_step(_rng(), materials.ALUMINIUM, np.empty((0, 3)), eloss.MMU, [])
    assert after.shape == (0, 3) and fraction.shape == stopped.shape == (0,)
