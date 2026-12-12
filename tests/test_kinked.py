"""hepsimkernels.kinked: kink_core's law, slab_group, replace_rows, and KinkedTransport over an analytic slab column
(split lengths, kink count, loss and angle against slab_loss / Highland, stopping, seeding)."""
import numpy as np
import pytest

from hepsimkernels import eloss, kinked, materials as M, transport as tr

AL = M.ALUMINIUM


def _slab_column(z0, z1, name="G4_Al"):
    """Column callable of one slab z0 < z < z1 (infinite in x, y): path, and int s ds, int s^2 ds along each line."""
    def column(o, d, seg, moments):
        seg = np.broadcast_to(np.asarray(seg, float), (len(o),))
        with np.errstate(divide="ignore", invalid="ignore"):
            ta, tb = (z0 - o[:, 2]) / d[:, 2], (z1 - o[:, 2]) / d[:, 2]
        inside = (o[:, 2] > z0) & (o[:, 2] < z1)
        lo = np.where(np.isfinite(ta), np.minimum(ta, tb), np.where(inside, -np.inf, np.inf))
        hi = np.where(np.isfinite(ta), np.maximum(ta, tb), np.where(inside, np.inf, -np.inf))
        s0, s1 = np.clip(lo, 0, seg), np.clip(hi, 0, seg)
        L = np.maximum(s1 - s0, 0.0)
        if not moments:
            return {name: L}
        return {name: (L, np.where(L > 0, (s1 ** 2 - s0 ** 2) / 2, 0.0), np.where(L > 0, (s1 ** 3 - s0 ** 3) / 3, 0.0))}
    return column


def test_kink_core_moments():
    rng = np.random.default_rng(1)
    n = 200_000
    V, w1, w2 = np.full(n, 4e-6), np.full(n, 30.0), np.full(n, 1200.0)
    dth, dy, a = kinked.kink_core(rng, V, w1, w2)
    assert dth.shape == dy.shape == (n, 2) and np.allclose(a, 2e-3)
    for k in range(2):
        c = np.cov(dth[:, k], dy[:, k])
        np.testing.assert_allclose(c[0, 0], 4e-6, rtol=0.02)
        np.testing.assert_allclose(c[0, 1], 4e-6 * 30.0, rtol=0.02)
        np.testing.assert_allclose(c[1, 1], 4e-6 * 1200.0, rtol=0.02)
    # same draws, same law as transport.msc_sample (e1 = w1, e2 = w2), to rounding
    t2, y2 = tr.msc_sample(np.random.default_rng(1), V, w1, w2)
    np.testing.assert_allclose(dth, t2, rtol=1e-12)
    np.testing.assert_allclose(dy, y2, rtol=1e-9, atol=1e-12)


def test_p_of_t_and_replace_rows():
    p = np.array([100.0, 300.0])
    tk = np.sqrt(p ** 2 + eloss.MMU ** 2) - eloss.MMU
    np.testing.assert_allclose(kinked.p_of_t(tk), p, rtol=1e-12)
    assert kinked.p_of_t(np.array([0.0]))[0] == pytest.approx(np.sqrt((0.5 + eloss.MMU) ** 2 - eloss.MMU ** 2))
    col = {"A": np.array([1.0, 2.0, 3.0]), "B": np.array([0.0, 5.0, 0.0])}
    mom = {m: (v, v * 2, v * 3) for m, v in col.items()}
    out, outm = kinked.replace_rows(col, mom, np.array([1]), {"C": np.array([7.0]), "A": np.array([0.5])},
                                    {"C": (np.array([7.0]), np.array([1.0]), np.array([2.0])),
                                     "A": (np.array([0.5]), np.array([0.1]), np.array([0.2]))}, 3)
    assert list(out) == ["A", "B", "C"]
    np.testing.assert_array_equal(out["A"], [1.0, 0.5, 3.0])
    np.testing.assert_array_equal(out["B"], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(out["C"], [0.0, 7.0, 0.0])
    np.testing.assert_array_equal(outm["C"][2], [0.0, 2.0, 0.0])
    assert col["A"][1] == 2.0                                     # inputs untouched


def test_slab_group_width_and_loss():
    rng = np.random.default_rng(2)
    n = 40_000
    p = np.full(n, 500.0)
    alive, pk, dth, dy = kinked.slab_group(rng, AL, 20.0, p, tail=False)
    assert alive.all() and (pk < p).all()
    th0 = eloss.highland_theta0(np.median(pk), 20.0 / eloss.radiation_length_mm(AL))
    np.testing.assert_allclose(dth.std(0), th0, rtol=0.03)
    np.testing.assert_allclose(dy.std(0), th0 * 20.0 / np.sqrt(4), rtol=0.03)   # var(dy) = V w2, w2 = L^2 / 4
    tk = np.sqrt(500.0 ** 2 + eloss.MMU ** 2) - eloss.MMU
    loss = tk - (np.sqrt(pk ** 2 + eloss.MMU ** 2) - eloss.MMU)
    ref = tr.slab_loss(np.random.default_rng(3), AL, np.full(n, 500.0), np.full(n, 20.0))
    se = np.hypot(loss.std(), ref.std()) / np.sqrt(n)
    assert abs(loss.mean() - ref.mean()) < 5 * se
    _, _, dtt, _ = kinked.slab_group(np.random.default_rng(2), AL, 20.0, p, tail=True)
    assert np.mean(np.hypot(*dtt.T) > 5 * th0) > np.mean(np.hypot(*dth.T) > 5 * th0)   # the tail adds large angles


def _beams(n, p, rng=None):
    o = np.zeros((n, 3))
    if rng is not None:
        o[:, :2] = rng.uniform(-10, 10, (n, 2))
    d = np.tile([0.0, 0.0, 1.0], (n, 1))
    return o, d, np.full(n, float(p))


def test_split_length_and_kink_step():
    kt = kinked.KinkedTransport(_slab_column(100.0, 200.0))
    o, d, _ = _beams(3, 1000.0)
    seg = np.array([300.0, 300.0, 50.0])
    target = np.array([0.2, 5.0, 0.1])
    s = kt.split_length(o, d, seg, target)
    x0 = eloss.radiation_length_mm(AL)
    # 16 equal fractions of 300 mm: the first holding >= 0.2 X0 of Al reaches 100 + 0.2 X0; row 1 never: whole; row 2
    # holds no Al at all: whole
    k = np.ceil((100 + 0.2 * x0) / (300 / 16))
    np.testing.assert_allclose(s, [300 * k / 16, 300.0, 50.0])
    rng = np.random.default_rng(4)
    o, d, p = _beams(500, 1000.0)
    tk = np.sqrt(p ** 2 + eloss.MMU ** 2) - eloss.MMU
    o[:250, 2] = 250.0                                            # half start behind the slab: no material ahead
    st = kt.kink_step(rng, o, d, np.full(500, 300.0), p, tk, np.zeros(500), 0.25)
    np.testing.assert_array_equal(st["rows"], np.arange(250, 500))
    assert np.all(st["X"] <= 0.25 + 300 / 16 / x0) and np.all(st["X"] > 0.2)   # within one probe of the target
    np.testing.assert_allclose(st["end"], o[250:] + d[250:] * st["seg"][:, None])
    assert np.all(np.hypot(*st["dth"].T) <= kinked.KINK_MAX + 1e-12)
    np.testing.assert_allclose(np.linalg.norm(st["dir"], axis=1), 1.0)


@pytest.mark.parametrize("tail", [False, True])
def test_exit_scatter_through_a_slab(tail):
    x0 = eloss.radiation_length_mm(AL)
    thick = 1.2 * x0
    kt = kinked.KinkedTransport(_slab_column(10.0, 10.0 + thick))
    n = 20_000
    rng = np.random.default_rng(5)
    o, d, p = _beams(n, 2000.0, rng)
    out = kt.exit_scatter(rng, o, d, p, np.zeros(n), 10.0 + thick + 50.0, kink_xx0=0.25, tail=tail)
    counts = np.bincount(out["it"], minlength=n)
    assert counts.min() >= 5 and counts.max() <= 7                # 1.2 X0 in kinks of 0.25 X0 to one probe more
    order = np.argsort(out["it"], kind="stable")
    it, dirs, pk = out["it"][order], out["dir"][order], out["p"][order]
    last = np.r_[np.flatnonzero(np.diff(it) != 0), len(it) - 1]
    assert np.all(np.diff(out["path"][order])[np.diff(it) == 0] > 0)
    angle = np.arctan2(dirs[last, 0], dirs[last, 2])
    th0 = eloss.highland_theta0(0.5 * (2000.0 + np.median(pk[last])), thick / x0)     # at the mean |p| in the slab
    if not tail:
        np.testing.assert_allclose(angle.std(), th0, rtol=0.05)
    else:
        core = np.abs(angle) < 3 * th0
        np.testing.assert_allclose(angle[core].std(), th0, rtol=0.1)
    loss = (np.sqrt(2000.0 ** 2 + eloss.MMU ** 2) - np.sqrt(pk[last] ** 2 + eloss.MMU ** 2))
    ref = tr.slab_loss(np.random.default_rng(6), AL, np.full(n, 2000.0), np.full(n, thick))
    se = np.hypot(loss.std(), ref.std()) / np.sqrt(n)
    assert abs(loss.mean() - ref.mean()) < 5 * se                 # the kinks' losses add up to the slab's
    np.testing.assert_allclose(np.median(loss), np.median(ref), rtol=0.05)
    rng2 = np.random.default_rng(5)
    again = kt.exit_scatter(rng2, *_beams(n, 2000.0, rng2), np.zeros(n), 10.0 + thick + 50.0, kink_xx0=0.25,
                            tail=tail)
    for k in out:
        np.testing.assert_array_equal(again[k], out[k])           # seeded


def test_exit_scatter_stops_slow_tracks_and_skips_short_paths():
    kt = kinked.KinkedTransport(_slab_column(10.0, 1000.0))
    rng = np.random.default_rng(7)
    o, d, p = _beams(200, 150.0)
    # 12.5 mm probes: the first kink holds ~27.5 mm of Al, inside the ~75 mm range of a 150 MeV/c muon
    out = kt.exit_scatter(rng, o, d, p, np.zeros(200), 200.0, kink_xx0=0.25)
    assert len(out["it"]) > 0
    assert np.all(out["path"] < 10.0 + 1.2 * tr.csda_range(AL, 150.0))   # every muon stops near its range
    none = kt.exit_scatter(rng, o, d, p, np.zeros(200), 0.5, kink_xx0=0.25)
    assert len(none["it"]) == 0 and none["pos"].shape == (0, 3)


def test_subclass_column_override():
    class Slab(kinked.KinkedTransport):
        def _column(self, o, d, seg, moments):
            return _slab_column(0.0, 50.0)(o, d, seg, moments)

    o, d, p = _beams(10, 800.0)
    o[:, 2] = -5.0
    col, mom = Slab().support(o, d, np.full(10, 100.0), True)
    np.testing.assert_allclose(col["G4_Al"], 50.0)
    np.testing.assert_allclose(mom["G4_Al"][1], (55.0 ** 2 - 5.0 ** 2) / 2)


def test_kink_step_without_material_draws_nothing():
    kt = kinked.KinkedTransport(_slab_column(100.0, 200.0))
    o, d, p = _beams(4, 500.0)
    o[:, 2] = 300.0
    rng = np.random.default_rng(9)
    st = kt.kink_step(rng, o, d, np.full(4, 100.0), p, np.sqrt(p ** 2 + eloss.MMU ** 2) - eloss.MMU, np.zeros(4), 0.25)
    assert len(st["rows"]) == 0 and st["pos"].shape == (0, 3) and st["dth"].shape == (0, 2)
    assert rng.random() == np.random.default_rng(9).random()     # the stream did not move


def test_lever_arms_from_the_material_moments():
    # from z = 0 toward a slab at 100-200 mm: the first kink (131.25 mm) holds Al over s in [100, 131.25] only, so the
    # lever arms are those of that interval, not of the whole segment
    kt = kinked.KinkedTransport(_slab_column(100.0, 200.0))
    n = 200_000
    o, d, p = _beams(n, 1000.0)
    tk = np.sqrt(p ** 2 + eloss.MMU ** 2) - eloss.MMU
    st = kt.kink_step(np.random.default_rng(10), o, d, np.full(n, 300.0), p, tk, np.zeros(n), 0.25, tail=False)
    seg, s0, s1 = 131.25, 100.0, 131.25
    np.testing.assert_allclose(st["seg"], seg)
    w1 = seg - (s0 + s1) / 2
    w2 = seg ** 2 - 2 * seg * (s0 + s1) / 2 + (s0 ** 2 + s0 * s1 + s1 ** 2) / 3
    V = tr.highland_var_increment(np.maximum(0.5 * (p + st["p"]), 1.0), np.zeros(n), st["X"])
    for k in range(2):
        np.testing.assert_allclose(np.mean(st["dth"][:, k] * st["dy"][:, k]) / V.mean(), w1, rtol=0.02)
        np.testing.assert_allclose(np.mean(st["dy"][:, k] ** 2) / V.mean(), w2, rtol=0.02)


def test_world_coaxial_shells_as_the_column():
    from hepsimkernels import world as W
    # a full Al ring r 100-120 about z, |z| < 500; lines along -y from y = 300: Al over s in [180, 200] and [400, 420]
    tube = [("G4_Al", np.eye(3), np.zeros(3), 100.0, 120.0, 500.0, 0.0, 2 * np.pi)]
    kt = kinked.KinkedTransport(W.CoaxialShells(tube, axis_point=(0, 0, 0)).column)
    n = 2000
    o = np.c_[np.zeros(n), np.full(n, 300.0), np.zeros(n)]
    d = np.tile([0.0, -1.0, 0.0], (n, 1))
    col, mom = kt.support(o, d, np.full(n, 600.0), True)
    np.testing.assert_allclose(col["G4_Al"], 40.0, atol=1e-9)
    np.testing.assert_allclose(mom["G4_Al"][1], (200 ** 2 - 180 ** 2 + 420 ** 2 - 400 ** 2) / 2, rtol=1e-12)
    out = kt.exit_scatter(np.random.default_rng(11), o, d, np.full(n, 1000.0), np.zeros(n), 600.0, kink_xx0=0.25)
    assert np.all(np.bincount(out["it"], minlength=n) >= 2)        # both wall crossings kink
    assert np.all(np.isfinite(out["pos"])) and np.all(out["p"] < 1000.0)
