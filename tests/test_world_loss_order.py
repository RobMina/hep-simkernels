"""world_loss draw order: an opt-in world.mat_order fixes the order in which a band's materials draw (no data files)."""
import numpy as np
import pytest

from hepsimkernels import materials, transport as T

W, AL, CONC = "G4_W", materials.ALUMINIUM.name, materials.CONCRETE_MARS.name


def _piece(name, bottom, top, x0=-10.0, x1=10.0):
    planes = np.array([[1, 0, 0, x1], [-1, 0, 0, -x0], [0, 1, 0, top],
                       [0, -1, 0, -bottom], [0, 0, 1, 10], [0, 0, -1, 10]], float)
    return name, planes, np.array([x0, bottom, -10.]), np.array([x1, top, 10.])


# Two bands, [2, 3] and [0, 2]. Tracks go straight down at x = 0 from y = 3. First appearance in the piece list is
# (W, CONC, Al) in the upper band and (Al, W, CONC) in the lower one; a PieceSet band sorts the names (CONCRETE_MARS <
# G4_Al < G4_W), so the two paths draw in different orders in both bands. The Al piece at x = 20-30 lies in the upper
# band but off the tracks: a zero column, which draws nothing.
PIECES = [_piece(AL, 0.5, 1.0), _piece(W, 2.5, 3.0), _piece(W, 1.0, 2.0), _piece(CONC, 2.0, 2.5),
          _piece(CONC, 0.0, 0.5), _piece(AL, 2.2, 2.8, 20.0, 30.0)]
EDGES = [3.0, 2.0, 0.0]


def _record(monkeypatch):
    seen = []

    def slab(rng, mat, momentum, length):
        seen.append(mat.name)
        return np.zeros_like(momentum)
    monkeypatch.setattr(T, "slab_loss", slab)
    return seen


def _tracks(n=3):
    return np.tile([0., 3., 0.], (n, 1)), np.tile([0., -1., 0.], (n, 1)), np.full(n, 3000.0)


def _banded(mat_order):
    bw = T.BandedWorld(PIECES, EDGES)
    bw.mat_order = mat_order
    return bw


def test_first_appearance_order():
    assert T.first_appearance_order(PIECES, EDGES) == [[W, CONC, AL], [AL, W, CONC]]


def test_without_mat_order_the_column_order_is_kept(monkeypatch):
    seen = _record(monkeypatch)
    T.world_loss(np.random.default_rng(1), *_tracks(), T.BandedWorld(PIECES, EDGES), EDGES)
    assert seen == [CONC, W, CONC, AL, W]
    seen.clear()
    T.world_loss(np.random.default_rng(1), *_tracks(), _banded(None), EDGES)
    assert seen == [CONC, W, CONC, AL, W]
    seen.clear()
    T.world_loss(np.random.default_rng(1), *_tracks(), PIECES, EDGES)
    assert seen == [W, CONC, AL, W, CONC]


def test_mat_order_sets_the_draw_order_per_band(monkeypatch):
    seen = _record(monkeypatch)
    T.world_loss(np.random.default_rng(1), *_tracks(), _banded([[W, CONC, AL], [W, CONC, AL]]), EDGES)
    assert seen == [W, CONC, W, CONC, AL]


def test_unnamed_materials_draw_after_the_named_in_column_order(monkeypatch):
    seen = _record(monkeypatch)
    T.world_loss(np.random.default_rng(1), *_tracks(), _banded([[], [W]]), EDGES)
    assert seen == [CONC, W, W, CONC, AL]


def test_repeated_absent_and_zero_column_names_draw_once_or_not_at_all(monkeypatch):
    seen = _record(monkeypatch)
    T.world_loss(np.random.default_rng(1), *_tracks(), _banded([[AL, "NOT_IN_WORLD", W, W], [AL, AL, CONC, AL]]), EDGES)
    assert seen == [W, CONC, AL, CONC, W]


def test_mat_order_must_have_one_list_per_band():
    with pytest.raises(ValueError, match="mat_order"):
        T.world_loss(np.random.default_rng(1), *_tracks(), _banded([[W, CONC, AL]]), EDGES)


def test_banded_world_with_first_appearance_order_repeats_the_piece_list_draws():
    """Real draws: a BandedWorld carrying first_appearance_order gives the piece-list path's output bit for bit and the
    same generator state for a seed (the identity a caller needs to switch between the two); without it the output
    differs, so the check is not vacuous."""
    n = 2000
    o = np.tile([0., 3., 0.], (n, 1))
    d = np.tile([0., -1., 0.], (n, 1))
    p = np.linspace(200.0, 5000.0, n)
    ra = np.random.default_rng(5)
    a = T.world_loss(ra, o, d, p, PIECES, EDGES)
    rb = np.random.default_rng(5)
    b = T.world_loss(rb, o, d, p, _banded(T.first_appearance_order(PIECES, EDGES)), EDGES)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    assert ra.bit_generator.state == rb.bit_generator.state
    c = T.world_loss(np.random.default_rng(5), o, d, p, T.BandedWorld(PIECES, EDGES), EDGES)
    assert not np.array_equal(a[0], c[0])
