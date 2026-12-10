"""world_loss draw order: an opt-in world.mat_order fixes the order in which a band's materials draw (no data files)."""
import numpy as np

from hepsimkernels import materials, transport as T


def _piece(name, bottom, top, x0=-10.0, x1=10.0):
    planes = np.array([[1, 0, 0, x1], [-1, 0, 0, -x0], [0, 1, 0, top],
                       [0, -1, 0, -bottom], [0, 0, 1, 10], [0, 0, -1, 10]], float)
    return name, planes, np.array([x0, bottom, -10.]), np.array([x1, top, 10.])


# first appearance (CONCRETE_MARS, then G4_Al) differs from the sorted order of a PieceSet (CONCRETE_MARS < G4_Al
# by code point; G4_W after both), so the band and the piece-list paths draw in different orders without mat_order
PIECES = [_piece("G4_W", 2.0, 2.5), _piece(materials.CONCRETE_MARS.name, 2.5, 3.0), _piece(materials.ALUMINIUM.name, 1.0, 2.0)]
EDGES = [3.0, 0.0]


def _first_appearance(pieces, edges):
    return [list(dict.fromkeys(q[0] for q in pieces if q[3][1] >= edges[k + 1] and q[2][1] <= edges[k]))
            for k in range(len(edges) - 1)]


def _record(monkeypatch):
    seen = []

    def slab(rng, mat, momentum, length):
        seen.append(mat.name)
        return np.zeros_like(momentum)
    monkeypatch.setattr(T, "slab_loss", slab)
    return seen


def _tracks(n=3):
    return np.tile([0., 3., 0.], (n, 1)), np.tile([0., -1., 0.], (n, 1)), np.full(n, 3000.0)


def test_mat_order_sets_the_draw_order(monkeypatch):
    seen = _record(monkeypatch)
    bw = T.BandedWorld(PIECES, EDGES)
    bw.mat_order = [["G4_Al", "G4_W", "CONCRETE_MARS"]]
    T.world_loss(np.random.default_rng(1), *_tracks(), bw, EDGES)
    assert seen == ["G4_Al", "G4_W", "CONCRETE_MARS"]


def test_materials_missing_from_mat_order_draw_after_the_named(monkeypatch):
    seen = _record(monkeypatch)
    bw = T.BandedWorld(PIECES, EDGES)
    bw.mat_order = [["G4_W"]]
    T.world_loss(np.random.default_rng(1), *_tracks(), bw, EDGES)
    assert seen[0] == "G4_W" and sorted(seen[1:]) == ["CONCRETE_MARS", "G4_Al"]


def test_without_mat_order_the_column_order_is_kept(monkeypatch):
    seen = _record(monkeypatch)
    T.world_loss(np.random.default_rng(1), *_tracks(), T.BandedWorld(PIECES, EDGES), EDGES)
    banded = list(seen)
    seen.clear()
    T.world_loss(np.random.default_rng(1), *_tracks(), PIECES, EDGES)
    assert banded == sorted(banded) and seen == ["G4_W", "CONCRETE_MARS", "G4_Al"]


def test_banded_world_with_first_appearance_order_repeats_the_piece_list_draws():
    """Real draws: a BandedWorld carrying the first-appearance mat_order gives the piece-list path's output bit for bit
    for a seed (the identity a caller needs to switch between the two)."""
    n = 2000
    o = np.tile([0., 3., 0.], (n, 1))
    d = np.tile([0., -1., 0.], (n, 1))
    p = np.linspace(200.0, 5000.0, n)
    a = T.world_loss(np.random.default_rng(5), o, d, p, PIECES, EDGES)
    bw = T.BandedWorld(PIECES, EDGES)
    bw.mat_order = _first_appearance(PIECES, EDGES)
    b = T.world_loss(np.random.default_rng(5), o, d, p, bw, EDGES)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
