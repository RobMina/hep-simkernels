"""Unit tests: per-track slab thickness in eslab.electron_slab (a scalar gives the same draws as before), the convex
piece world of estep (locate, exit, next piece), stepped transport through one slab-shaped piece against one
electron_slab crossing of that slab, energy closure, and the track polylines across an air gap."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hepsimkernels import eslab, estep, materials as M  # noqa: E402
from hepsimkernels.eloss import ME  # noqa: E402

TCUT, KCUT = 0.1, 0.1


def _box(mat, lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    planes = []
    for k in range(3):
        n = np.zeros(3)
        n[k] = 1.0
        planes += [(*n, hi[k]), (*(-n), -lo[k])]
    return (mat, np.array(planes), lo, hi)


def test_electron_slab_scalar_and_array_length_agree_exactly():
    n = 2000
    d = np.tile([0.0, 0.0, 1.0], (n, 1))
    a = eslab.electron_slab(np.random.default_rng(1), M.ALUMINIUM, np.full(n, 30.0), d, 5.0, TCUT, KCUT, msc=True)
    b = eslab.electron_slab(np.random.default_rng(1), M.ALUMINIUM, np.full(n, 30.0), d, np.full(n, 5.0), TCUT, KCUT,
                            msc=True)
    for f in ("T", "direction", "position", "path", "continuous"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))


def test_electron_slab_mixed_lengths_match_separate_calls():
    n = 20000
    d = np.tile([0.0, 0.0, 1.0], (n, 1))
    L = np.where(np.arange(n) % 2 == 0, 2.0, 8.0)
    mix = eslab.electron_slab(np.random.default_rng(2), M.ALUMINIUM, np.full(n, 20.0), d, L, TCUT, KCUT, msc=True)
    for Lv in (2.0, 8.0):
        sep = eslab.electron_slab(np.random.default_rng(3), M.ALUMINIUM, np.full(n // 2, 20.0), d[: n // 2], Lv,
                                  TCUT, KCUT, msc=True)
        m = mix.T[L == Lv]
        assert abs(m.mean() - sep.T.mean()) < 4 * np.hypot(m.std() / np.sqrt(m.size), sep.T.std() / np.sqrt(sep.T.size))
        assert np.all(mix.position[L == Lv, 2] <= Lv + 1e-9)


def test_piece_world_geometry():
    w = estep.PieceWorld([_box("G4_Al", (-1, -1, -1), (1, 1, 1)), _box("G4_POLYSTYRENE", (-1, -1, 3), (1, 1, 5))])
    np.testing.assert_array_equal(w.locate(np.array([[0, 0, 0], [0, 0, 4], [0, 0, 2], [5, 0, 0]])), [0, 1, -1, -1])
    t = w.exit_distance(np.array([[0.0, 0, 0], [0.5, 0, 0]]), np.array([[0, 0, 1.0], [1.0, 0, 0]]), np.array([0, 0]))
    np.testing.assert_allclose(t, [1.0, 0.5])
    t, j = w.next_piece(np.array([[0.0, 0, -5], [0, 0, 2], [0, 0, 2], [3, 3, 0]]),
                        np.array([[0, 0, 1.0], [0, 0, 1.0], [0, 0, -1.0], [0, 0, 1.0]]))
    np.testing.assert_allclose(t[:3], [4.0, 1.0, 1.0])
    np.testing.assert_array_equal(j, [0, 1, 0, -1])


def test_stepped_slab_matches_one_slab_crossing():
    """Stepping 5 mm slabs through a wide 19.05 mm Al piece gives the transmission, exit energy and exit angle of one
    19.05 mm electron_slab crossing (normal incidence, 40 MeV e-)."""
    D, n, T0 = 19.05, 20000, 40.0
    world = estep.PieceWorld([_box("G4_Al", (-1e4, -1e4, 0.0), (1e4, 1e4, D))])
    x = np.tile([0.0, 0.0, 0.0], (n, 1))
    u = np.tile([0.0, 0.0, 1.0], (n, 1))
    r = estep.transport(np.random.default_rng(4), world, {"G4_Al": M.ALUMINIUM}, x, u, T0, TCUT, KCUT,
                        lo=(-2e4, -2e4, -1.0), hi=(2e4, 2e4, D + 1.0), air=None)
    fwd = r.escaped & (r.position[:, 2] > D)
    ref = eslab.electron_slab(np.random.default_rng(5), M.ALUMINIUM, np.full(n, T0), u, D, TCUT, KCUT, msc=True)
    rfwd = (~ref.stopped) & ~ref.reflected
    f, g = fwd.mean(), rfwd.mean()
    assert abs(f - g) < 4 * np.sqrt(2 * g * (1 - g) / n) + 0.005
    a, b = r.T[fwd], ref.T[rfwd]
    assert abs(a.mean() / b.mean() - 1) < 0.02
    ca, cb = r.direction[fwd, 2], ref.direction[rfwd, 2]
    assert abs(ca.mean() - cb.mean()) < 4 * np.hypot(ca.std(), cb.std()) / np.sqrt(min(len(ca), len(cb))) + 0.01


def test_energy_closes_and_polylines_cross_the_gap():
    pieces = [_box("G4_Al", (-500, -500, 0), (500, 500, 10)), _box("G4_POLYSTYRENE", (-500, -500, 20), (500, 500, 40))]
    world = estep.PieceWorld(pieces)
    mats = {"G4_Al": M.ALUMINIUM, "G4_POLYSTYRENE": M.POLYSTYRENE}
    n = 3000
    rng = np.random.default_rng(6)
    T0 = rng.uniform(5, 50, n)
    x = np.tile([0.0, 0.0, 5.0], (n, 1))                           # born inside the Al
    c = rng.uniform(-1, 1, n)
    ph = rng.uniform(0, 2 * np.pi, n)
    s = np.sqrt(1 - c * c)
    u = np.stack([s * np.cos(ph), s * np.sin(ph), c], 1)
    r = estep.transport(rng, world, mats, x, u, T0, TCUT, KCUT, lo=(-600, -600, -50), hi=(600, 600, 100), air=None,
                        segments=True)
    assert np.all(r.stopped | r.escaped) and not np.any(r.stopped & r.escaped)
    dep = sum(r.edep.values())
    sec = np.zeros(n)
    for part in (r.photons, r.deltas):
        np.add.at(sec, part.track, part.energy)
    np.testing.assert_allclose(T0, r.T + dep + r.air + sec, rtol=1e-9, atol=1e-9)
    assert not r.air.any()                                         # vacuum between the pieces
    tr, a, b, _ = r.segments
    for k in np.unique(tr)[:200]:
        sk = tr == k
        np.testing.assert_allclose(a[sk][1:], b[sk][:-1], atol=2e-6)   # contiguous up to the nudge past a face
    went = r.escaped & (r.position[:, 2] > 40)
    assert went.any() and (r.edep.get(1, np.zeros(n))[went] > 0).mean() > 0.99   # through gap and scintillator


def test_positron_energy_closes_with_annihilation_apart():
    pieces = [_box("G4_Al", (-500, -500, 0), (500, 500, 10)), _box("G4_POLYSTYRENE", (-500, -500, 20), (500, 500, 40))]
    world = estep.PieceWorld(pieces)
    mats = {"G4_Al": M.ALUMINIUM, "G4_POLYSTYRENE": M.POLYSTYRENE}
    n = 2000
    rng = np.random.default_rng(9)
    T0 = rng.uniform(1, 50, n)
    x = np.tile([0.0, 0.0, 5.0], (n, 1))
    c = rng.uniform(-1, 1, n)
    ph = rng.uniform(0, 2 * np.pi, n)
    s = np.sqrt(1 - c * c)
    u = np.stack([s * np.cos(ph), s * np.sin(ph), c], 1)
    r = estep.transport(rng, world, mats, x, u, T0, TCUT, KCUT, lo=(-600, -600, -50), hi=(600, 600, 100), air=None,
                        positron=True)
    assert len(r.annihilation.track) > 0 and len(r.annihilation.track) % 2 == 0
    sec = np.zeros(n)
    for part in (r.photons, r.deltas, r.annihilation):
        np.add.at(sec, part.track, part.energy)
    pairs = np.bincount(r.annihilation.track, minlength=n) // 2
    np.testing.assert_allclose(T0, r.T + sum(r.edep.values()) + r.air + sec - 2 * ME * pairs, rtol=1e-9, atol=1e-9)


def _iso(rng, n):
    c = rng.uniform(-1, 1, n)
    ph = rng.uniform(0, 2 * np.pi, n)
    s = np.sqrt(1 - c * c)
    return np.stack([s * np.cos(ph), s * np.sin(ph), c], 1)


def test_energy_closes_with_air_low_energies_and_air_stops():
    """Air on, e- and e+ mixed, some born below T_STOP, some ranging out in air: the balance closes exactly and a
    positron that stops anywhere annihilates (two photons)."""
    pieces = [_box("G4_Al", (-500, -500, 0), (500, 500, 10)), _box("G4_POLYSTYRENE", (-500, -500, 30), (500, 500, 50))]
    world = estep.PieceWorld(pieces)
    mats = {"G4_Al": M.ALUMINIUM, "G4_POLYSTYRENE": M.POLYSTYRENE}
    n = 1500
    rng = np.random.default_rng(11)
    T0 = np.concatenate([rng.uniform(0.02, 30, n - 100), np.full(50, 0.5 * eslab.T_STOP), rng.uniform(0.02, 0.1, 50)])
    x = np.tile([0.0, 0.0, 5.0], (n, 1))
    x[-50:] = [0.0, 0.0, 20.0]                                     # slow tracks born in the air gap
    pos = rng.random(n) < 0.5
    r = estep.transport(rng, world, mats, x, _iso(rng, n), T0, TCUT, KCUT, lo=(-600, -600, -50), hi=(600, 600, 100),
                        positron=pos, segments=True)
    assert np.all(r.stopped | r.escaped) and not np.any(r.stopped & r.escaped)
    assert np.all(r.T[r.stopped] == 0)
    sec = np.zeros(n)
    for part in (r.photons, r.deltas, r.annihilation):
        np.add.at(sec, part.track, part.energy)
    pairs = np.bincount(r.annihilation.track, minlength=n) // 2
    np.testing.assert_allclose(T0, r.T + sum(r.edep.values()) + r.air + sec - 2 * ME * pairs, rtol=1e-9, atol=1e-9)
    born_low = np.arange(n - 100, n - 50)
    assert r.stopped[born_low].all() and (pairs[born_low] == pos[born_low]).all()
    slow_air = np.arange(n - 50, n)
    assert (r.air[slow_air] > 0).all() and r.stopped[slow_air].any()
    inside_box = ((r.position >= (-600, -600, -50)) & (r.position <= (600, 600, 100))).all(1)
    assert inside_box[r.stopped].all()
    in_air_stop = r.stopped[slow_air] & (world.locate(r.position[slow_air]) < 0)
    assert in_air_stop.any() and (pairs[slow_air][in_air_stop] == pos[slow_air][in_air_stop]).all()
    tr, a, b, Ts = r.segments
    for k in np.unique(tr)[:300]:
        sk = tr == k
        assert Ts[sk][0] == pytest.approx(T0[k]) and np.all(np.diff(Ts[sk]) <= 1e-12)   # T at each segment start


def test_oblique_track_does_not_jump_a_thin_neighbour():
    """20 MeV e- leaving Al at 60 degrees through a 0.2 mm Mylar foil into scintillator: the foil gets its share (the
    mean loss of its 0.4 mm chord), not less because slab steps ended beyond it."""
    pieces = [_box("G4_Al", (-500, -500, 0), (500, 500, 10)), _box("G4_MYLAR", (-500, -500, 10), (500, 500, 10.2)),
              _box("G4_POLYSTYRENE", (-500, -500, 10.2), (500, 500, 30))]
    world = estep.PieceWorld(pieces)
    mats = {"G4_Al": M.ALUMINIUM, "G4_MYLAR": M.MYLAR, "G4_POLYSTYRENE": M.POLYSTYRENE}
    n = 3000
    rng = np.random.default_rng(12)
    th = np.radians(60)
    x = np.tile([0.0, 0.0, 9.0], (n, 1))
    u = np.tile([np.sin(th), 0.0, np.cos(th)], (n, 1))
    r = estep.transport(rng, world, mats, x, u, 20.0, TCUT, KCUT, lo=(-600, -600, -50), hi=(600, 600, 100),
                        air=None, max_step=1.0)
    foil = r.edep.get(1, np.zeros(n))
    crossed = r.edep.get(2, np.zeros(n)) > 0
    assert crossed.mean() > 0.9 and (foil[crossed] > 0).mean() > 0.99
    m = 20000
    ref = eslab.electron_slab(np.random.default_rng(13), M.MYLAR, np.full(m, 19.0), np.tile([0, 0, 1.0], (m, 1)),
                              0.2 / np.cos(th), TCUT, KCUT)
    assert foil[crossed].mean() == pytest.approx(ref.continuous.mean(), rel=0.15)


def test_last_iteration_finishing_every_track_does_not_raise():
    world = estep.PieceWorld([_box("G4_Al", (0, 0, 0), (1, 1, 1))])
    r = estep.transport(np.random.default_rng(1), world, {"G4_Al": M.ALUMINIUM}, [[5.0, 5.0, 5.0]], [[0, 0, 1.0]],
                        10.0, TCUT, KCUT, lo=(-10, -10, -10), hi=(10, 10, 10), max_iter=1)
    assert r.escaped.all()


@pytest.mark.parametrize("positron", [False, True])
def test_track_dying_in_air_at_the_box_face_stops_inside_the_box(monkeypatch, positron):
    """A track whose air loss over the whole gap to the box face leaves it below T_STOP stops in the air on or inside
    the face (not EPS_MM beyond it), deposits what it has in the air, and an e+ annihilates there."""
    def loss_to_just_below_stop(rng, mat, p, length, positron=False):
        T = np.sqrt(p * p + eslab._ME ** 2) - eslab._ME
        return T - 0.5 * eslab.T_STOP

    monkeypatch.setattr(eslab, "electron_length_loss", loss_to_just_below_stop)
    world = estep.PieceWorld([_box("G4_Al", (-1, -1, -1), (0, 0, 0))])
    n = 64
    rng = np.random.default_rng(3)
    x = np.tile([3.0, 3.0, 3.0], (n, 1))
    u = np.tile(np.ones(3) / np.sqrt(3.0), (n, 1))                  # away from the piece; meets the x face first
    T0 = rng.uniform(0.01, 0.5, n)
    lo, hi = (-10.0, -10.0, -10.0), (10.0 / 3, 7.0, 7.0)
    r = estep.transport(rng, world, {"G4_Al": M.ALUMINIUM}, x, u, T0, TCUT, KCUT, lo=lo, hi=hi, positron=positron)
    assert r.stopped.all() and not r.escaped.any()
    assert ((r.position >= lo) & (r.position <= hi)).all()
    assert np.isclose(r.position[:, 0], hi[0]).all()                  # it ends on the face it was heading to
    pairs = np.bincount(r.annihilation.track, minlength=n) // 2
    assert (pairs == int(positron)).all()
    np.testing.assert_allclose(r.air, T0, rtol=0, atol=1e-12)
