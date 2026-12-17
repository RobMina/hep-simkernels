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
    np.testing.assert_allclose(T0, r.T + dep + sec, rtol=1e-9, atol=1e-9)
    assert set(r.edep) <= {0, 1}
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
    np.testing.assert_allclose(T0, r.T + sum(r.edep.values()) + sec - 2 * ME * pairs, rtol=1e-9, atol=1e-9)
