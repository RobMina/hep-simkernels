"""Unit tests: per-track slab thickness in eslab.electron_slab (a scalar gives the same draws as before), the convex
piece world of estep (locate, exit, next piece), stepped transport through one slab-shaped piece against one
electron_slab crossing of that slab, energy closure, the track polylines across an air gap, the slab of a step on
the piece's own faces (a track born inside a plate: one crossing from its depth, draw for draw), eslab's path budget
(chains of paused restarts against one crossing), the msc safety to the side faces, the pull-back of a step that
drifted out through a side face, and a track ranging out part way across an air gap."""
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
    n = 4000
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
    """estep through a wide 19.05 mm Al piece (one slab step per track: the side faces are far beyond the path) gives
    the transmission, exit energy and exit angle of one 19.05 mm electron_slab crossing (normal incidence, 40 MeV e-;
    paused and restarted steps: test_paused_restarts_reproduce_one_crossing)."""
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
    n = 800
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
    n = 600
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
    n = 700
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


@pytest.mark.parametrize("positron", [False, True])
def test_track_born_inside_a_plate_is_one_slab_crossing_on_its_faces(positron):
    """e+- of 10 MeV born at mid-depth of a wide 19.05 mm Al plate at 80 degrees to its normal: the step is one
    electron_slab crossing between the plate's own faces from that depth, draw for draw (a slab built along the
    direction, with its far face perpendicular to it and faces inside the plate, kept more of these tracks in the
    plate: ~7 % more of 30 MeV e+ at 80 degrees)."""
    D, n, T0 = 19.05, 200, 10.0
    world = estep.PieceWorld([_box("G4_Al", (-1e4, -1e4, 0.0), (1e4, 1e4, D))])
    th = np.radians(80)
    x = np.tile([0.0, 0.0, D / 2], (n, 1))
    u = np.tile([np.sin(th), 0.0, np.cos(th)], (n, 1))
    u /= np.linalg.norm(u, axis=1, keepdims=True)                   # as transport does
    r = estep.transport(np.random.default_rng(21), world, {"G4_Al": M.ALUMINIUM}, x, u, T0, TCUT, KCUT,
                        lo=(-2e4, -2e4, -1.0), hi=(2e4, 2e4, D + 1.0), air=None, positron=positron)
    nrm = np.tile([0.0, 0.0, 1.0], (n, 1))
    e1, e2 = estep._frame(nrm)
    d0 = np.stack([(u * e1).sum(1), (u * e2).sum(1), u[:, 2]], axis=1)
    ref = eslab.electron_slab(np.random.default_rng(21), M.ALUMINIUM, np.full(n, T0), d0, D, TCUT, KCUT,
                              positron=positron, msc=True, z0=D / 2, max_path=1e4)
    np.testing.assert_array_equal(r.escaped, ~ref.stopped)
    np.testing.assert_array_equal(r.T, ref.T)
    np.testing.assert_allclose(r.edep[0], ref.continuous, rtol=0, atol=1e-12)
    out = r.escaped & (r.position[:, 2] > D / 2)
    np.testing.assert_array_equal(out, ~ref.stopped & ~ref.reflected)
    assert 0.05 < r.escaped.mean() < 0.95 and r.stopped.any()


def test_slab_frame_is_the_face_pair_ahead_and_the_side_safety():
    w = estep.PieceWorld([_box("G4_Al", (-10, -2, 0), (10, 2, 5))])
    x = np.array([[0.0, 0.0, 1.0], [9.0, 0.0, 4.0], [0.0, 1.5, 2.5]])
    u = np.array([[0.0, 0.6, 0.8], [0.6, 0.0, -0.8], [0.0, 1.0, 0.0]])
    f = w.slab_frame(x, u, np.zeros(3, int), 0.5)
    np.testing.assert_allclose(f.n, [[0, 1, 0], [1, 0, 0], [0, 1, 0]], atol=1e-15)   # first face ahead: y+, x+, y+
    np.testing.assert_allclose(f.thickness, [4.0, 20.0, 4.0])                        # across that face and its opposite
    np.testing.assert_allclose(f.z0, [2.0, 19.0, 3.5])
    np.testing.assert_allclose(f.budget, [1.0, 1.0, 2.5])                           # nearest side face (>= 0.5)
    g = w.slab_frame(x[:1], u[:1], np.zeros(1, int), 3.0)
    np.testing.assert_allclose(g.budget, [3.0])


def test_electron_slab_path_budget_pauses_moving_tracks_and_closes_energy():
    n = 600
    d = np.tile([0.0, 0.0, 1.0], (n, 1))
    r = eslab.electron_slab(np.random.default_rng(5), M.ALUMINIUM, np.full(n, 20.0), d, 50.0, TCUT, KCUT, msc=True,
                            z0=25.0, max_path=3.0)
    assert r.paused.mean() > 0.9 and not (r.paused & r.stopped).any()
    np.testing.assert_allclose(r.path[r.paused], 3.0, atol=1e-6)
    assert (r.T[r.paused] > 0).all()
    sec = (np.bincount(r.photons.track, r.photons.energy, minlength=n)
           + np.bincount(r.deltas.track, r.deltas.energy, minlength=n))
    np.testing.assert_allclose(r.T + r.continuous + sec, 20.0, rtol=1e-10)
    assert eslab.electron_slab(np.random.default_rng(5), M.ALUMINIUM, np.full(4, 20.0), d[:4], 5.0, TCUT,
                               KCUT).paused is None


def _chain(rng, mat, T0, d, L, budget, z0=0.0):
    """Cross a slab as a chain of electron_slab calls of path budget `budget`, each paused track restarted where it
    paused, in its direction and with its energy: (fate 0 stopped / 1 through / 2 back, T, continuous, secondaries,
    number of calls)."""
    n = T0.size
    T, dd, z = T0.astype(float).copy(), d.astype(float).copy(), np.full(n, float(z0))
    cont, sec, fate = np.zeros(n), np.zeros(n), np.zeros(n, int)
    live, calls = np.arange(n), 0
    while live.size:
        r = eslab.electron_slab(rng, mat, T[live], dd[live], L, TCUT, KCUT, msc=True, z0=z[live], max_path=budget)
        calls += 1
        cont[live] += r.continuous
        for part in (r.photons, r.deltas):
            np.add.at(sec, live[part.track], part.energy)
        T[live], dd[live], z[live] = r.T, r.direction, np.clip(r.position[:, 2], 0.0, L)
        out = ~r.stopped & ~r.paused
        fate[live[out]] = np.where(r.reflected[out], 2, 1)
        live = live[r.paused]
    return fate, T, cont, sec, calls


def test_paused_restarts_reproduce_one_crossing():
    """1 MeV e- through 0.5 mm Al as chains of 0.1 mm path budgets (each pause restarted from where it stopped, as
    estep does at a piece's side faces) against single crossings: the same transmission, backscatter, exit energy and
    deposit within statistics, and the energy closes along every chain."""
    n, L, T0 = 4000, 0.5, 1.0
    d = np.tile([0.0, 0.0, 1.0], (n, 1))
    fate, T, cont, sec, calls = _chain(np.random.default_rng(31), M.ALUMINIUM, np.full(n, T0), d, L, 0.1)
    assert calls >= 5                                                   # the budget did pause the tracks
    np.testing.assert_allclose(T + cont + sec, T0, rtol=1e-10)
    ref = eslab.electron_slab(np.random.default_rng(32), M.ALUMINIUM, np.full(n, T0), d, L, TCUT, KCUT, msc=True)
    rfate = np.where(ref.stopped, 0, np.where(ref.reflected, 2, 1))
    for k in (1, 2):
        f, g = (fate == k).mean(), (rfate == k).mean()
        assert abs(f - g) < 4.5 * np.sqrt(2 * g * (1 - g) / n), (k, f, g)
    a, b = T[fate == 1], ref.T[rfate == 1]
    assert abs(a.mean() - b.mean()) < 4.5 * np.hypot(a.std() / np.sqrt(a.size), b.std() / np.sqrt(b.size))
    assert abs(cont.mean() - ref.continuous.mean()) < 4.5 * np.hypot(cont.std(), ref.continuous.std()) / np.sqrt(n)


def test_msc_safety_includes_the_side_planes(monkeypatch):
    """eslab's GS step limit sees the distance to the nearest side plane when it is nearer than the slab faces, and
    side planes that never bind (padding) give the same draws as none."""
    from hepsimkernels import emsc_gs
    seen = []
    orig = emsc_gs.step_limit

    def spy(rng, mat, T, phys, rng_mm, safety, *a, **k):
        seen.append(np.array(safety, float))
        return orig(rng, mat, T, phys, rng_mm, safety, *a, **k)

    monkeypatch.setattr(emsc_gs, "step_limit", spy)
    n, L = 50, 10.0
    d = np.tile([0.0, 0.0, 1.0], (n, 1))
    side = np.tile([[1.0, 0.0, 0.0, 0.2], [0.0, 0.0, 0.0, 1e30]], (n, 1, 1))     # a face 0.2 mm away in x
    eslab.electron_slab(np.random.default_rng(1), M.ALUMINIUM, np.full(n, 5.0), d, L, TCUT, KCUT, msc=True, z0=5.0,
                        side_planes=side, max_path=0.5)
    np.testing.assert_allclose(seen[0], 0.2)
    seen.clear()
    a = eslab.electron_slab(np.random.default_rng(1), M.ALUMINIUM, np.full(n, 5.0), d, L, TCUT, KCUT, msc=True,
                            z0=5.0, max_path=0.5)
    np.testing.assert_allclose(seen[0], 5.0)
    pad = np.tile([[0.0, 0.0, 0.0, 1e30]], (n, 1, 1))
    b = eslab.electron_slab(np.random.default_rng(1), M.ALUMINIUM, np.full(n, 5.0), d, L, TCUT, KCUT, msc=True,
                            z0=5.0, side_planes=pad, max_path=0.5)
    for f in ("T", "direction", "position", "path", "continuous"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))


def test_slab_frame_side_planes_are_the_side_faces_in_slab_coordinates():
    w = estep.PieceWorld([_box("G4_Al", (-10, -2, 0), (10, 2, 5))])
    x = np.array([[0.0, 0.0, 1.0], [9.0, 0.0, 4.0], [0.0, 1.5, 2.5]])
    u = np.array([[0.0, 0.6, 0.8], [0.6, 0.0, -0.8], [0.0, 1.0, 0.0]])
    f = w.slab_frame(x, u, np.zeros(3, int), 0.5)
    rng = np.random.default_rng(2)
    for i in range(3):
        p = rng.uniform(-12, 12, (500, 3))
        X = x[i] + p[:, :1] * f.e1[i] + p[:, 1:2] * f.e2[i] + (p[:, 2:3] - f.z0[i]) * f.n[i]
        S = f.side[i]
        real = S[:, 3] < 1e29
        assert real.sum() == 4                                        # six faces less the slab's pair
        local = S[real, :3] @ p.T - S[real, 3:4]
        world_side = w.P[0][:, :3] @ X.T - w.P[0][:, 3:4]
        # each local side plane is one of the piece's faces: same signed distance for every point
        hits = [np.flatnonzero(np.isclose(world_side, row, atol=1e-9).all(1)) for row in local]
        assert all(len(h) == 1 for h in hits)
        safety = np.clip(S[real, 3] - S[real, :3] @ np.array([0.0, 0.0, f.z0[i]]), 0, None).min()
        assert max(safety, 0.5) == pytest.approx(f.budget[i])          # the track sits at (0, 0, z0)


def test_step_drifting_out_through_a_side_face_is_pulled_back_into_the_thin_neighbour(monkeypatch):
    """10 MeV e- along a narrow Al bar (x in [-1, 0]) next to a 20 um Mylar foil and scintillator: steps whose end
    drifts out through the bar's side face are pulled back to where their chord leaves it, so every track that goes
    from the Al to the scintillator has a step starting in the foil."""
    pieces = [_box("G4_Al", (-1, -500, 0), (0, 500, 10)), _box("G4_MYLAR", (0, -500, 0), (0.02, 500, 10)),
              _box("G4_POLYSTYRENE", (0.02, -500, 0), (20, 500, 10))]
    world = estep.PieceWorld(pieces)
    mats = {"G4_Al": M.ALUMINIUM, "G4_MYLAR": M.MYLAR, "G4_POLYSTYRENE": M.POLYSTYRENE}
    calls = []
    orig = estep.PieceWorld.exit_face

    def spy(self, x, u, idx):
        calls.append(len(x))
        return orig(self, x, u, idx)

    monkeypatch.setattr(estep.PieceWorld, "exit_face", spy)
    n = 200
    x = np.tile([-0.3, 0.0, 0.5], (n, 1))
    u = np.tile([0.02, 0.0, 1.0], (n, 1))
    r = estep.transport(np.random.default_rng(41), world, mats, x, u, 10.0, TCUT, KCUT, lo=(-50, -600, -50),
                        hi=(50, 600, 50), air=None, segments=True)
    assert sum(calls) > 10                                             # the pull-back ran
    tr, a, _, _ = r.segments
    where = world.locate(a)
    jumps = 0
    reached = 0
    for k in np.unique(tr):
        w_k = where[tr == k]
        jumps += int(((w_k[:-1] == 0) & (w_k[1:] == 2)).sum() + ((w_k[:-1] == 2) & (w_k[1:] == 0)).sum())
        reached += int((w_k == 2).any())
    assert reached > 10 and jumps == 0
    assert np.all(r.stopped | r.escaped)


@pytest.mark.parametrize("positron", [False, True])
def test_track_ranging_out_in_air_stops_part_way_after_its_range(positron):
    """20-50 keV e+- crossing a 100 mm air gap toward a plate (no monkeypatch: the real fluctuated loss): each stops
    in the gap after its restricted CSDA range in air, short of the plate, leaves its energy in the air, and an e+
    annihilates where it stopped."""
    world = estep.PieceWorld([_box("G4_Al", (100, -50, -50), (110, 50, 50))])
    n = 64
    rng = np.random.default_rng(51)
    T0 = rng.uniform(0.02, 0.05, n)
    x = np.zeros((n, 3))
    u = np.tile([1.0, 0.0, 0.0], (n, 1))
    r = estep.transport(rng, world, {"G4_Al": M.ALUMINIUM}, x, u, T0, TCUT, KCUT, lo=(-200, -200, -200),
                        hi=(200, 200, 200), positron=positron)
    assert r.stopped.all() and not r.escaped.any()
    reach = eslab.csda_range(M.AIR, T0, eslab.LENGTH_CUT_MEV, eslab.LENGTH_CUT_MEV, positron)
    assert (reach > 5).all() and (reach < 90).all()
    np.testing.assert_allclose(r.position[:, 0], reach, rtol=1e-12)
    np.testing.assert_allclose(r.air, T0, rtol=0, atol=1e-12)
    pairs = np.bincount(r.annihilation.track, minlength=n) // 2
    assert (pairs == int(positron)).all()
    if positron:
        np.testing.assert_allclose(r.annihilation.position[::2, 0], reach[r.annihilation.track[::2]], rtol=1e-12)
