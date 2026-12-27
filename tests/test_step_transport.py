"""transport.step_transport (NumPy reference) and its device twin transport_jax.StepTransport: CSDA range-out,
Highland scattering, the line-material summary, world_jax.column against world.PieceSet.column, and the device
transport's distributions against the NumPy one (RNG streams differ, so the comparison is statistical)."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hepsimkernels import eloss, transport as T, world as W                 # noqa: E402
import example_materials as EM                                              # noqa: E402

LO, HI = np.array([-5000.0, -4000.0, -5000.0]), np.array([5000.0, 1.0, 5000.0])


def box(mat, lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    planes = [[1, 0, 0, hi[0]], [-1, 0, 0, -lo[0]], [0, 1, 0, hi[1]], [0, -1, 0, -lo[1]], [0, 0, 1, hi[2]],
              [0, 0, -1, -lo[2]]]
    return (mat.name, planes, lo, hi)


def slab_world(*layers):
    """PieceSet of horizontal slabs (material, y_bottom, y_top) spanning the test box in x and z."""
    return W.PieceSet([box(m, [-1e5, ya, -1e5], [1e5, yb, 1e5]) for m, ya, yb in layers])


def column_of(ps):
    return lambda o, d, t: ps.column(o, d, t, moments=True)


def mats_of(*ms):
    return {m.name: m for m in ms}


def vertical(n, p, x=0.0):
    return np.tile([x, 0.0, 0.0], (n, 1)), np.tile([0.0, -1.0, 0.0], (n, 1)), np.full(n, float(p))


def spread(n, seed):
    """Downward tracks with a spread of angles and momenta (some range out in the slabs, some cross)."""
    rng = np.random.default_rng(seed)
    o = np.c_[rng.uniform(-2000, 2000, n), np.zeros(n), rng.uniform(-2000, 2000, n)]
    ct = rng.uniform(0.6, 1.0, n)
    ph = rng.uniform(0, 2 * np.pi, n)
    st = np.sqrt(1 - ct ** 2)
    d = np.c_[st * np.cos(ph), -ct, st * np.sin(ph)]
    return o, d, rng.uniform(150.0, 3000.0, n)


def contiguous(seg, tracks):
    for k in tracks:
        s = np.flatnonzero(seg[0] == k)
        np.testing.assert_allclose(seg[5][s][1:], (seg[5] + seg[3])[s][:-1], atol=1e-3)


# ---------------------------------------------------------------------------------------------------------------------
# NumPy reference

def test_range_tables_invert():
    m = EM.CONCRETE_MARS
    p = np.array([120.0, 300.0, 1000.0, 5000.0])
    tk = np.sqrt(p ** 2 + eloss.MMU ** 2) - eloss.MMU
    np.testing.assert_allclose(T.range_loss(m, p, T.csda_range(m, p)), tk, rtol=1e-9)
    np.testing.assert_allclose(T.range_loss(m, p, np.zeros(4)), 0.0, atol=1e-9)
    assert (np.diff(T.csda_range(m, p)) > 0).all()


def test_step_transport_ranges_out_at_the_csda_range():
    ps = slab_world((EM.CONCRETE_MARS, -3000.0, -1000.0))
    o, d, p = vertical(400, 300.0)
    seg, dist, pc, stopped = T.step_transport(np.random.default_rng(3), column_of(ps), mats_of(EM.CONCRETE_MARS),
                                              o, d, p, LO, HI, step=200.0)
    assert stopped.all() and (pc == 0).all()
    r = T.csda_range(EM.CONCRETE_MARS, np.array([300.0]), T.CORRECTIONS)[0]
    depth = dist - 1000.0
    assert np.mean(depth) == pytest.approx(r, rel=0.03)
    assert 0.01 < np.std(depth) / np.mean(depth) < 0.08
    contiguous(seg, range(0, 400, 97))


def test_step_transport_scatters_as_highland():
    ps = slab_world((EM.CONCRETE_MARS, -1500.0, -1000.0))
    o, d, p = vertical(4000, 5000.0)
    lo = np.array([-5000.0, -2000.0, -5000.0])
    seg, dist, pc, stopped = T.step_transport(np.random.default_rng(4), column_of(ps), mats_of(EM.CONCRETE_MARS),
                                              o, d, p, lo, HI, step=600.0)
    assert not stopped.any()
    last = np.r_[seg[0][1:] != seg[0][:-1], True]
    x = 500.0 / eloss.radiation_length_mm(EM.CONCRETE_MARS)
    th0 = 13.6 / 5000.0 * np.sqrt(x) * (1 + 0.038 * np.log(x))
    assert np.std(seg[2][last][:, 0]) == pytest.approx(th0, rel=0.1)
    assert np.mean(pc) < 5000.0


def test_line_material_is_range_fraction_and_highland():
    ps = slab_world((EM.CONCRETE_MARS, -1500.0, -1000.0))
    o, d, p = vertical(3, 2000.0)
    t = np.full(3, 3000.0)
    f, th, sy = T.line_material(column_of(ps), mats_of(EM.CONCRETE_MARS), o, d, p, t)
    x = 500.0 / eloss.radiation_length_mm(EM.CONCRETE_MARS)
    np.testing.assert_allclose(f, 500.0 / T.csda_range(EM.CONCRETE_MARS, p), rtol=1e-12)
    np.testing.assert_allclose(th, np.sqrt(T.highland_var_increment(p, 0.0, x)), rtol=1e-12)
    # lever from the slab (centred 1250 mm down) to s = 3000: 1750 mm, plus the slab's own spread
    lev2 = (3000.0 ** 2 * 500 - 2 * 3000.0 * (1500 ** 2 - 1000 ** 2) / 2 + (1500 ** 3 - 1000 ** 3) / 3) / 500
    np.testing.assert_allclose(sy, th * np.sqrt(lev2), rtol=1e-9)


def _exit_in_two_steps():
    """Air-only box 1000 mm deep below a vertical track: it leaves after exactly two 500 mm steps."""
    ps = slab_world((EM.CONCRETE_MARS, -3000.0, -2000.0))          # below the box: no material on the path
    lo = np.array([-5000.0, -1000.0, -5000.0])
    o, d, p = vertical(4, 2000.0)
    return ps, mats_of(EM.CONCRETE_MARS), lo, o, d, p


def test_step_transport_max_iter_is_exact():
    ps, mats, lo, o, d, p = _exit_in_two_steps()
    seg, dist, pc, stopped = T.step_transport(np.random.default_rng(1), column_of(ps), mats, o, d, p, lo, HI,
                                              step=500.0, max_iter=2)
    np.testing.assert_allclose(dist, 1000.0)
    assert not stopped.any()
    with pytest.raises(RuntimeError, match="after 1 steps"):
        T.step_transport(np.random.default_rng(1), column_of(ps), mats, o, d, p, lo, HI, step=500.0, max_iter=1)


def test_step_transport_unfinished_tracks_stop_where_they_are_on_request():
    """unfinished="return": tracks still inside after max_iter steps are marked, not raised, and end where they are;
    finished tracks get the same output as without the option."""
    ps, mats, lo, o, d, p = _exit_in_two_steps()
    out = T.step_transport(np.random.default_rng(1), column_of(ps), mats, o, d, p, lo, HI, step=500.0, max_iter=1,
                           return_end=True, unfinished="return")
    seg, dist, pc, stopped, end, dirn, unf = out
    assert unf.all() and not stopped.any()
    np.testing.assert_allclose(dist, 500.0)
    np.testing.assert_allclose(end, o + 500.0 * d)                    # the last segment ends where the track is
    np.testing.assert_allclose(np.bincount(seg[0], weights=seg[3], minlength=len(o)), 500.0)
    a = T.step_transport(np.random.default_rng(1), column_of(ps), mats, o, d, p, lo, HI, step=500.0, max_iter=2)
    b = T.step_transport(np.random.default_rng(1), column_of(ps), mats, o, d, p, lo, HI, step=500.0, max_iter=2,
                         unfinished="return")
    assert len(b) == 5 and not b[4].any()
    for x, y in zip(a[0] + a[1:], b[0] + b[1:4]):
        np.testing.assert_array_equal(x, y)
    with pytest.raises(ValueError, match="unfinished"):
        T.step_transport(np.random.default_rng(1), column_of(ps), mats, o, d, p, lo, HI, unfinished="drop")
    z = T.step_transport(np.random.default_rng(1), column_of(ps), mats, o, d, p, lo, HI, step=500.0, max_iter=0,
                         return_end=True, unfinished="return")
    assert z[-1].all() and not len(z[0][0])                           # max_iter=0: no zero-length segments
    np.testing.assert_array_equal(z[4], o)


def test_step_transport_unfinished_is_the_start_of_the_longer_run():
    """A mixed batch through material (kinks, range-outs, exits): with unfinished="return" and a small max_iter the
    tracks that finished are the longer run's, and the unfinished ones have the longer run's segments up to where
    they were left (same RNG stream through the first max_iter steps); lengths add up and offsets are contiguous."""
    ps = slab_world((EM.CONCRETE_MARS, -1500.0, -1000.0), (EM.CONCRETE_MARS, -3000.0, -2800.0))
    mats = mats_of(EM.CONCRETE_MARS)
    o, d, p = spread(400, 3)
    o[:, 1] = np.random.default_rng(4).uniform(-3900.0, 0.0, len(o))
    seg, dist, pc, stopped, end, dirn, unf = T.step_transport(
        np.random.default_rng(5), column_of(ps), mats, o, d, p, LO, HI, step=500.0, max_iter=3, return_end=True,
        unfinished="return")
    lseg, ldist, lpc, lstopped, lend, ldirn = T.step_transport(
        np.random.default_rng(5), column_of(ps), mats, o, d, p, LO, HI, step=500.0, return_end=True)
    assert unf.any() and (stopped & ~unf).any() and (~stopped & ~unf).any() and not (stopped & unf).any()
    fin = ~unf
    for x, y in ((dist, ldist), (pc, lpc), (end, lend), (dirn, ldirn)):
        np.testing.assert_allclose(x[fin], y[fin], rtol=1e-12, atol=1e-9)
    np.testing.assert_array_equal(stopped[fin], lstopped[fin])
    assert (dist[unf] < ldist[unf]).all()
    np.testing.assert_allclose(np.bincount(seg[0], weights=seg[3], minlength=len(o)), dist, rtol=1e-12)
    contiguous(seg, range(len(o)))
    for k in range(len(o)):
        s, t = np.flatnonzero(seg[0] == k), np.flatnonzero(lseg[0] == k)
        if fin[k]:
            assert len(s) == len(t)
            for j in range(1, 6):
                np.testing.assert_allclose(seg[j][s], lseg[j][t], rtol=1e-12, atol=1e-9)
            continue
        m = len(s)
        assert 1 <= m <= len(t)
        for j in (1, 2, 4, 5):                                        # same start, direction, |p|, offset
            np.testing.assert_allclose(seg[j][s], lseg[j][t[:m]], rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(seg[3][s[:-1]], lseg[3][t[:m - 1]], rtol=1e-12, atol=1e-9)
        assert seg[3][s[-1]] <= lseg[3][t[m - 1]] + 1e-9              # the open segment, cut where it was left
        np.testing.assert_allclose(seg[1][s[-1]] + seg[2][s[-1]] * seg[3][s[-1]], end[k], atol=1e-6)


# ---------------------------------------------------------------------------------------------------------------------
# device twin (float64 suite; float32 in a subprocess below)

def _rotated_box(mat, c, h, R):
    planes = []
    for k in range(3):
        n = R[:, k]
        planes += [list(n) + [n @ c + h[k]], list(-n) + [-(n @ c) + h[k]]]
    ext = np.abs(R) @ h
    return (mat.name, planes, c - ext, c + ext)


def _random_world(seed):
    rng = np.random.default_rng(seed)
    pieces = []
    for i in range(12):
        m = (EM.CONCRETE_MARS, EM.MILD_STEEL, EM.ALUMINIUM_6061)[i % 3]
        c = rng.uniform(-1500, 1500, 3) + np.array([0.0, -2000.0, 0.0])
        h = rng.uniform(50, 600, 3)
        a = rng.uniform(0, np.pi, 3)
        Rz = np.array([[np.cos(a[0]), -np.sin(a[0]), 0], [np.sin(a[0]), np.cos(a[0]), 0], [0, 0, 1]])
        Rx = np.array([[1, 0, 0], [0, np.cos(a[1]), -np.sin(a[1])], [0, np.sin(a[1]), np.cos(a[1])]])
        pieces.append(_rotated_box(m, c, h, Rz @ Rx) if i % 2 else box(m, c - h, c + h))
    return W.PieceSet(pieces)


def test_device_column_is_the_pieceset_column():
    pytest.importorskip("jax")
    from hepsimkernels import world_jax as WJ
    ps = _random_world(1)
    o, d, _ = spread(3000, 2)
    t = np.random.default_rng(3).uniform(0, 6000, 3000)
    ref = ps.column(o, d, t, moments=True)
    (data, names) = WJ.pack(ps)
    got = WJ.column(o, d, t, *data, len(names), moments=True)
    for j, m in enumerate(names):
        for k in range(3):
            np.testing.assert_allclose(np.asarray(got[k])[:, j], ref[m][k], rtol=1e-9, atol=1e-6 * 10 ** (2 * k))


def _crowded_world(seed, n=400):
    """Many small pieces (some spanning several grid cells, some rotated) plus one large slab under them all."""
    rng = np.random.default_rng(seed)
    pieces = [box(EM.CONCRETE_MARS, np.array([-5000.0, -3900.0, -5000.0]), np.array([5000.0, -3500.0, 5000.0]))]
    for i in range(n):
        m = (EM.CONCRETE_MARS, EM.MILD_STEEL, EM.ALUMINIUM_6061)[i % 3]
        c = rng.uniform(-3000, 3000, 3) * np.array([1.0, 0.5, 1.0]) + np.array([0.0, -2000.0, 0.0])
        h = rng.uniform(5, 700, 3)
        a = rng.uniform(0, np.pi, 2)
        Rz = np.array([[np.cos(a[0]), -np.sin(a[0]), 0], [np.sin(a[0]), np.cos(a[0]), 0], [0, 0, 1]])
        Rx = np.array([[1, 0, 0], [0, np.cos(a[1]), -np.sin(a[1])], [0, np.sin(a[1]), np.cos(a[1])]])
        pieces.append(_rotated_box(m, c, h, Rz @ Rx) if i % 3 == 1 else box(m, c - h, c + h))
    return W.PieceSet(pieces)


def test_device_grid_column_is_the_pieceset_column():
    pytest.importorskip("jax")
    from hepsimkernels import world_jax as WJ
    ps = _crowded_world(7)
    rng = np.random.default_rng(8)
    n, cell = 4000, 505.0
    o = rng.uniform(LO, HI, (n, 3))
    d = rng.normal(size=(n, 3))
    d[:5] = [[1, 0, 0], [0, 0, 1], [0, -1, 0], [1, -1, 0], [0, 0, -1]]             # axis-parallel and in-plane
    d /= np.linalg.norm(d, axis=1)[:, None]
    t = rng.uniform(0, 500.0, n)
    t[:50] = 0.0
    ref = ps.column(o, d, t, moments=True)
    (data, names) = WJ.pack(ps)
    grid = WJ.pack_grid(data[2], data[3], LO, HI, cell)
    dense = WJ.column(o, d, t, *data, len(names), moments=True)
    for chunk in (1 << 12, 1 << 18):                      # several chunks per call, and one
        got = WJ.column_grid(o, d, t, *data, *grid, len(names), cell, moments=True, chunk=chunk)
        for j, m in enumerate(names):
            for k in range(3):
                tol = 1e-6 * 10 ** (2 * k)
                np.testing.assert_allclose(np.asarray(got[k])[:, j], ref[m][k], rtol=1e-9, atol=tol)
                np.testing.assert_allclose(np.asarray(got[k])[:, j], np.asarray(dense[k])[:, j], rtol=1e-9, atol=tol)
    assert (np.asarray(got[0]).sum(1) > 0).mean() > 0.3    # the test world is actually crossed


def column_order_check():
    """world_jax sums each material column exactly (int64 fixed point): the same pieces in another order (another
    summation order in every column), and the grid in another chunk size, give the same bits. A float sum would not
    (here, on CPU, it rounds in the order of the pieces)."""
    from hepsimkernels import world_jax as WJ
    ps = _crowded_world(7)
    rng = np.random.default_rng(9)
    n, cell = 2000, 505.0
    o = rng.uniform(LO, HI, (n, 3))
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    t = rng.uniform(0, 500.0, n)
    data, names = WJ.pack(ps)
    perm = rng.permutation(len(data[1]))
    pdata = tuple(np.asarray(x)[perm] for x in data)
    runs = []
    for dat in (data, pdata):
        runs.append(WJ.column(o, d, t, *dat, len(names), moments=True))
        grid = WJ.pack_grid(dat[2], dat[3], LO, HI, cell)
        for chunk in (1 << 12, 1 << 18):
            runs.append(WJ.column_grid(o, d, t, *dat, *grid, len(names), cell, moments=True, chunk=chunk))
    dense, grids = runs[0::3], runs[1::3] + runs[2::3]
    for group in (dense, grids):
        for other in group[1:]:
            for a, b in zip(group[0], other):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert (np.asarray(dense[0][0]).sum(1) > 0).mean() > 0.3      # the test world is actually crossed


def test_device_columns_are_independent_of_the_piece_order():
    pytest.importorskip("jax")
    column_order_check()


def test_device_line_material_is_the_numpy_one():
    pytest.importorskip("jax")
    from hepsimkernels import transport_jax as TJ
    ps = _random_world(4)
    mats = mats_of(EM.CONCRETE_MARS, EM.MILD_STEEL, EM.ALUMINIUM_6061)
    o, d, p = spread(2000, 5)
    t = T.box_exit(o, d, LO, HI)
    ref = T.line_material(column_of(ps), mats, o, d, p, t)
    got = TJ.StepTransport(ps, mats, LO, HI, batch_size=1024).line_material(o, d, p, t)
    for a, b in zip(got, ref):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)


def _device(ps, mats, lo=LO, **kw):
    from hepsimkernels import transport_jax as TJ
    return TJ.StepTransport(ps, mats, lo, HI, **kw)


def test_device_ranges_out_at_the_csda_range():
    pytest.importorskip("jax")
    ps = slab_world((EM.CONCRETE_MARS, -3000.0, -1000.0))
    o, d, p = vertical(400, 300.0)
    seg, dist, pc, stopped = _device(ps, mats_of(EM.CONCRETE_MARS), step=200.0, batch_size=256).run(o, d, p, 3)
    assert stopped.all() and (pc == 0).all()
    depth = dist - 1000.0
    assert np.mean(depth) == pytest.approx(T.csda_range(EM.CONCRETE_MARS, np.array([300.0]), T.CORRECTIONS)[0], rel=0.03)
    assert 0.01 < np.std(depth) / np.mean(depth) < 0.08
    contiguous(seg, range(0, 400, 97))


def test_device_scatters_as_highland():
    pytest.importorskip("jax")
    ps = slab_world((EM.CONCRETE_MARS, -1500.0, -1000.0))
    o, d, p = vertical(4000, 5000.0)
    seg, dist, pc, stopped = _device(ps, mats_of(EM.CONCRETE_MARS), lo=np.array([-5000.0, -2000.0, -5000.0]),
                                     step=600.0, batch_size=2048).run(o, d, p, 4)
    assert not stopped.any()
    last = np.r_[seg[0][1:] != seg[0][:-1], True]
    x = 500.0 / eloss.radiation_length_mm(EM.CONCRETE_MARS)
    th0 = 13.6 / 5000.0 * np.sqrt(x) * (1 + 0.038 * np.log(x))
    assert np.std(seg[2][last][:, 0]) == pytest.approx(th0, rel=0.1)


@pytest.mark.parametrize("keyed", [False, True])
def test_device_transport_has_the_numpy_distributions(keyed):
    pytest.importorskip("jax")
    ps = slab_world((EM.CONCRETE_MARS, -1800.0, -1000.0), (EM.MILD_STEEL, -2600.0, -2400.0))
    mats = mats_of(EM.CONCRETE_MARS, EM.MILD_STEEL)
    o, d, p = spread(6000, 7)
    ref = T.step_transport(np.random.default_rng(8), column_of(ps), mats, o, d, p, LO, HI, step=300.0)
    got = _device(ps, mats, step=300.0, batch_size=2048).run(o, d, p, 8, ids=np.arange(len(p)) if keyed else None)
    n = len(p)
    for seg, dist, pc, stopped in (ref, got):
        contiguous(seg, range(0, n, 509))
        assert np.array_equal(np.unique(seg[0]), np.arange(n))      # every track has its segments, in track order
        assert (np.diff(seg[0]) >= 0).all()
    (sr, dr, pr, str_), (sg, dg, pg, stg) = ref, got
    f_r, f_g = str_.mean(), stg.mean()
    assert 0.1 < f_r < 0.9
    assert abs(f_r - f_g) < 4 * np.sqrt(2 * f_r * (1 - f_r) / n)                 # stopped fraction
    assert np.mean(dr[str_]) == pytest.approx(np.mean(dg[stg]), rel=0.03)         # where they stop
    assert np.mean(pr[~str_]) == pytest.approx(np.mean(pg[~stg]), rel=0.02)       # what the survivors keep
    last_r = np.r_[sr[0][1:] != sr[0][:-1], True]
    last_g = np.r_[sg[0][1:] != sg[0][:-1], True]
    dx_r = sr[2][last_r][~str_, 0] - d[~str_, 0]
    dx_g = sg[2][last_g][~stg, 0] - d[~stg, 0]
    assert np.std(dx_g) == pytest.approx(np.std(dx_r), rel=0.08)                  # scattering width
    assert len(sg[0]) / n == pytest.approx(len(sr[0]) / n, abs=0.1)              # segments per track


def test_device_grid_and_dense_steps_agree():
    pytest.importorskip("jax")
    ps = _crowded_world(9, n=150)
    mats = mats_of(EM.CONCRETE_MARS, EM.MILD_STEEL, EM.ALUMINIUM_6061)
    o, d, p = spread(3000, 10)
    g = _device(ps, mats, step=400.0, batch_size=1024, grid=True)
    assert g.use_grid and not _device(ps, mats, step=400.0, grid=False).use_grid
    rg_ = g.run(o, d, p, 11)
    rd_ = _device(ps, mats, step=400.0, batch_size=1024, grid=False).run(o, d, p, 11)
    # same draws; the column sums differ only in summation order, so the results agree track by track
    same = np.isclose(rg_[1], rd_[1], rtol=1e-6, atol=1e-6)
    assert same.mean() > 0.99, same.mean()
    assert abs(rg_[3].mean() - rd_[3].mean()) < 0.005


def test_device_is_reproducible_and_fails_closed():
    pytest.importorskip("jax")
    ps = slab_world((EM.CONCRETE_MARS, -1800.0, -1000.0), (EM.MILD_STEEL, -2600.0, -2400.0))
    mats = mats_of(EM.CONCRETE_MARS, EM.MILD_STEEL)
    o, d, p = spread(300, 9)
    st = _device(ps, mats, step=300.0, batch_size=128)
    a, b = st.run(o, d, p, 5), st.run(o, d, p, 5)
    for x, y in zip(a[0] + a[1:], b[0] + b[1:]):
        np.testing.assert_array_equal(x, y)
    with pytest.raises(RuntimeError, match="seg_cap"):
        _device(ps, mats, step=300.0, batch_size=128, seg_cap=1).run(o, d, np.full(len(p), 5000.0), 5)
    with pytest.raises(ValueError, match="no Material"):
        _device(ps, mats_of(EM.CONCRETE_MARS))
    # max_iter is exact: a track that leaves on the last allowed step is done, one step fewer raises
    ps2, mats2, lo2, o2, d2, p2 = _exit_in_two_steps()
    _, dist2, _, stopped2 = _device(ps2, mats2, lo=lo2, step=500.0, max_iter=2).run(o2, d2, p2, 1)
    np.testing.assert_allclose(dist2, 1000.0)
    assert not stopped2.any()
    with pytest.raises(RuntimeError, match="after 1 steps"):
        _device(ps2, mats2, lo=lo2, step=500.0, max_iter=1).run(o2, d2, p2, 1)
    # the default buffer never exceeds what max_iter steps can fill (one segment per step plus the exit)
    huge = _device(ps, mats, lo=np.array([-1e5, -1e5, -1e5]), step=5.0, max_iter=50)
    assert huge.seg_cap == 51


def per_track(seg, dist, pc, stopped, order=None):
    """Per track (in order[t] -> t, the tracks' run order undone): (stopped, nseg, dist, |p| end, its segments)."""
    n = len(dist)
    inv = np.arange(n) if order is None else np.argsort(order)
    nseg = np.bincount(seg[0], minlength=n)
    first = np.r_[0, np.cumsum(nseg)[:-1]]
    rows = [np.arange(first[k], first[k] + nseg[k]) for k in range(n)]
    segs = [np.concatenate([seg[1][r], seg[2][r], np.c_[seg[3][r], seg[4][r], seg[5][r]]], 1) for r in rows]
    return stopped[inv], nseg[inv], dist[inv], pc[inv], [segs[k] for k in inv]


def track_fate_check(rtol):
    """run(ids=...): a track's fate (stopped, segment count) and numbers do not depend on the batch size, on the
    order of the tracks or on its batch's other tracks (here to rtol: the slab world's dense columns round alike at
    every batch shape); other ids, other numbers; equal ids, equal numbers; the batch streams of the same seed are
    other numbers too."""
    ps = slab_world((EM.CONCRETE_MARS, -1800.0, -1000.0), (EM.MILD_STEEL, -2600.0, -2400.0))
    mats = mats_of(EM.CONCRETE_MARS, EM.MILD_STEEL)
    o, d, p = spread(700, 12)
    n = len(p)
    ids = np.arange(n) * 7 + 3
    from hepsimkernels import transport_jax as TJ
    run = lambda b, order: TJ.StepTransport(ps, mats, LO, HI, step=300.0, batch_size=b).run(
        o[order], d[order], p[order], 21, ids=ids[order])
    base = per_track(*run(64, np.arange(n)))
    assert 0.1 < base[0].mean() < 0.9                                       # some stop, some cross
    perm = np.random.default_rng(3).permutation(n)
    rev = np.arange(n)[::-1]
    for b, order in ((256, perm), (1000, rev), (37, perm[::-1])):
        got = per_track(*run(b, order), order=order)
        np.testing.assert_array_equal(got[0], base[0])
        np.testing.assert_array_equal(got[1], base[1])
        for x, y in zip(got[2:4], base[2:4]):
            np.testing.assert_allclose(x, y, rtol=rtol, atol=rtol)
        for x, y in zip(got[4], base[4]):
            np.testing.assert_allclose(x, y, rtol=rtol, atol=1e3 * rtol)
    other = TJ.StepTransport(ps, mats, LO, HI, step=300.0, batch_size=64).run(o, d, p, 21, ids=ids + 1)
    assert np.mean(other[1] != base[2]) > 0.5                               # other streams
    twin = TJ.StepTransport(ps, mats, LO, HI, step=300.0, batch_size=64).run(
        np.r_[o[:1], o[:1]], np.r_[d[:1], d[:1]], np.r_[p[:1], p[:1]], 21, ids=np.r_[ids[:1], ids[:1]])
    assert twin[1][0] == twin[1][1] and twin[2][0] == twin[2][1]
    batch = TJ.StepTransport(ps, mats, LO, HI, step=300.0, batch_size=64).run(o, d, p, 21)
    assert np.mean(batch[1] != base[2]) > 0.5                               # apart from the batch streams


def test_device_track_keys_fate_is_batch_independent():
    pytest.importorskip("jax")
    track_fate_check(1e-12)


def test_device_track_keys_are_checked():
    pytest.importorskip("jax")
    ps = slab_world((EM.CONCRETE_MARS, -1800.0, -1000.0))
    st = _device(ps, mats_of(EM.CONCRETE_MARS), step=300.0, batch_size=64)
    o, d, p = spread(10, 1)
    for bad in (np.arange(9), -np.arange(10), np.arange(10, dtype=np.int64) + 2 ** 32,
                np.arange(10, dtype=np.uint64) + 2 ** 32, np.arange(10) * 1.0):
        with pytest.raises(ValueError, match="ids"):
            st.run(o, d, p, 1, ids=bad)
    with pytest.raises(ValueError, match="first_batch"):
        st.run(o, d, p, 1, first_batch=2, ids=np.arange(10))
    seg, dist, _, _ = st.run(o[:0], d[:0], p[:0], 1, ids=[])                 # no tracks: any empty ids
    assert len(dist) == 0 and len(seg[0]) == 0
    np.testing.assert_array_equal(st.run(o, d, p, 1, ids=np.arange(10, dtype=np.uint32) + (2 ** 32 - 10))[1],
                                  st.run(o, d, p, 1, ids=np.arange(10, dtype=np.int64) + (2 ** 32 - 10))[1])


FLOAT32_CHECK = r'''
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from hepsimkernels import precision as dprec, eloss, transport as T, transport_jax as TJ
import example_materials as EM
from test_step_transport import slab_world, mats_of, vertical, LO, HI
assert dprec.SINGLE
ps = slab_world((EM.CONCRETE_MARS, -3000.0, -1000.0))
o, d, p = vertical(400, 300.0)
seg, dist, pc, stopped = TJ.StepTransport(ps, mats_of(EM.CONCRETE_MARS), LO, HI, step=200.0, batch_size=256).run(o, d, p, 3)
r = T.csda_range(EM.CONCRETE_MARS, np.array([300.0]), T.CORRECTIONS)[0]
assert stopped.all() and abs(np.mean(dist - 1000.0) / r - 1) < 0.03, np.mean(dist - 1000.0) / r
ps = slab_world((EM.CONCRETE_MARS, -1500.0, -1000.0))
o, d, p = vertical(4000, 5000.0)
seg, dist, pc, stopped = TJ.StepTransport(ps, mats_of(EM.CONCRETE_MARS), np.array([-5000.0, -2000.0, -5000.0]), HI,
                                          step=600.0, batch_size=2048).run(o, d, p, 4)
last = np.r_[seg[0][1:] != seg[0][:-1], True]
x = 500.0 / eloss.radiation_length_mm(EM.CONCRETE_MARS)
th0 = 13.6 / 5000.0 * np.sqrt(x) * (1 + 0.038 * np.log(x))
assert not stopped.any() and abs(np.std(seg[2][last][:, 0]) / th0 - 1) < 0.1
# a track a few float32 ulps above the box bottom, in material, heading out: it must leave, not step in place
blo, bhi = np.array([-8228.225, -2999.47, -3409.65]), np.array([1543.42, 4250.92, 19682.15])
ps = slab_world((EM.CONCRETE_MARS, -3500.0, -2500.0))
rng = np.random.default_rng(12)
n = 512
y = np.float32(blo[1]) + np.float32(2.44140625e-04) * rng.integers(1, 9, n)
o = np.c_[rng.uniform(-6000, 0, n), y.astype(float), rng.uniform(0, 15000, n)]
d = np.c_[rng.normal(0, 0.05, n), -rng.uniform(0.01, 0.9, n), -rng.uniform(0.3, 1.0, n)]
d[0] = [-0.0342390313744545, -0.5151676535606384, -0.8564052581787109]
d /= np.linalg.norm(d, axis=1)[:, None]
seg, dist, pc, stopped = TJ.StepTransport(ps, mats_of(EM.CONCRETE_MARS), blo, bhi, step=500.0, batch_size=512,
                                          max_iter=20).run(o, d, np.full(n, 12000.0), 6)
assert not stopped.any() and dist.max() < 5.0, dist.max()
# the line summary in float32: a thin skin just before the end of a 10 m line (the lever term must not cancel)
ps = slab_world((EM.CONCRETE_MARS, -9950.0, -9940.0))
mats = mats_of(EM.CONCRETE_MARS)
o, d, p = vertical(64, 5000.0)
o[:, 0] = np.linspace(-3000.0, 3000.0, 64)
t = np.full(64, 10000.0)
llo, lhi = np.array([-5000.0, -12000.0, -5000.0]), HI
got = TJ.StepTransport(ps, mats, llo, lhi, batch_size=64).line_material(o, d, p, t)
ref = T.line_material(lambda a, b, c: ps.column(a, b, c, moments=True), mats, o, d, p, t)
for g, r in zip(got, ref):
    assert np.isfinite(g).all() and np.abs(g / r - 1).max() < 1e-3, np.abs(g / r - 1).max()
# the grid column in float32: no pair lost to the rounding of the cell it counts in
from hepsimkernels import world_jax as WJ
from test_step_transport import _crowded_world
ps = _crowded_world(7)
rng = np.random.default_rng(8)
o = rng.uniform(LO, HI, (4000, 3))
d = rng.normal(size=(4000, 3)); d /= np.linalg.norm(d, axis=1)[:, None]
t = rng.uniform(0, 500.0, 4000)
data, names = WJ.pack(ps)
got = np.asarray(WJ.column_grid(o, d, t, *data, *WJ.pack_grid(data[2], data[3], LO, HI, 505.0), len(names), 505.0))
ref = ps.column(o, d, t)
assert max(np.abs(got[:, j] - ref[m]).max() for j, m in enumerate(names)) < 0.05
from test_step_transport import column_order_check
column_order_check()
print("ok")
'''


FLOAT32_FATE = r'''
import sys
sys.path.insert(0, sys.argv[1])
from hepsimkernels import precision as dprec
from test_step_transport import track_fate_check
assert dprec.SINGLE
track_fate_check(1e-5)
print("ok")
'''


def test_device_track_keys_fate_is_batch_independent_float32():
    pytest.importorskip("jax")
    env = dict(os.environ, HEPSIMK_DEVICE_FLOAT="float32", PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "tests")]))
    out = subprocess.run([sys.executable, "-c", FLOAT32_FATE, str(ROOT / "tests")], env=env, capture_output=True,
                         text=True, timeout=900)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr[-3000:]


def test_device_float32():
    pytest.importorskip("jax")
    env = dict(os.environ, HEPSIMK_DEVICE_FLOAT="float32", PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "tests")]))
    out = subprocess.run([sys.executable, "-c", FLOAT32_CHECK, str(ROOT / "tests")], env=env, capture_output=True,
                         text=True, timeout=900)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr[-3000:]


# ---------------------------------------------------------------------------------------------------------------------
# Geant4's mean rule per slice on straight lines (range_mean, opt-in)

def _fe():
    from hepsimkernels import materials as M
    return M.BY_NAME["G4_Fe"]


def _np_mean_only(rng, mat, pp, ln, tc, mass=eloss.MMU, corrections=False, charge=None, mean=None):
    return eloss.dedx_restricted(mat, pp, tc, mass, corrections, charge) * ln if mean is None else mean


def _iron_plate():
    """15 mm of iron from y = -1015 to -1000 [mm]: a vertical 200 MeV/c muon loses ~15 % of its kinetic energy there,
    well below transport.RANGE_NEAR (30 %), so every slice of the plate goes through slab_loss."""
    return slab_world((_fe(), -1015.0, -1000.0)), {"G4_Fe": _fe()}


def test_straight_range_mean_is_opt_in(monkeypatch):
    """step_transport passes range_mean and delta_cut (as tcut) to slab_loss on straight lines (default off and no
    cut: the draws and output of a seed unchanged); a field refuses range_mean=False, as does StepTransport, whose
    straight path takes the same cuts. That the default output is main's, bit for
    bit, in NumPy and both device floats, is the parity check of validation/g4straightslab."""
    ps, mats = _iron_plate()
    o, d, p = vertical(50, 200.0)
    seen, cut = [], []
    orig = T.slab_loss

    def spy(*a, **kw):
        seen.append(kw.get("range_mean", False))
        cut.append(kw.get("tcut", 1e9))
        return orig(*a, **kw)

    monkeypatch.setattr(T, "slab_loss", spy)
    base = T.step_transport(np.random.default_rng(5), column_of(ps), mats, o, d, p, LO, HI)
    off = T.step_transport(np.random.default_rng(5), column_of(ps), mats, o, d, p, LO, HI, range_mean=False)
    assert seen and not any(seen) and set(cut) == {1e9}
    for a, b in zip([*base[0], *base[1:]], [*off[0], *off[1:]]):
        np.testing.assert_array_equal(a, b)
    seen.clear()
    T.step_transport(np.random.default_rng(5), column_of(ps), mats, o, d, p, LO, HI, range_mean=True)
    assert seen and all(seen)
    cut.clear()
    T.step_transport(np.random.default_rng(5), column_of(ps), mats, o, d, p, LO, HI, delta_cut={"G4_Fe": 0.5})
    assert cut and set(cut) == {0.5}
    with pytest.raises(ValueError, match="range_mean"):
        T.step_transport(np.random.default_rng(5), column_of(ps), mats, o, d, p, LO, HI, field=[0.0, 0.0, 1.0],
                         charge=-1.0, range_mean=False)
    pytest.importorskip("jax")
    with pytest.raises(ValueError, match="range_mean"):
        _device(ps, mats, field=[0.0, 0.0, 1.0], range_mean=False)
    assert _device(ps, mats).cuts == [1e9] and _device(ps, mats, delta_cut=0.5).cuts == [0.5]


def _straight_rule_check(single):
    """With mean-only loss samplers (no fluctuation draws, so both settings scatter alike track by track), the rule
    takes more energy from a 200 MeV/c muon in 15 mm of iron than dE/dx at each slice's start (-0.5 to -1 % of the
    plate's loss, transport_jax / transport mean_loss_rule): per track on the NumPy and the device transport, and the
    device's mean shift equals the NumPy one."""
    from hepsimkernels import eloss_jax as EJX, precision as dprec
    assert dprec.SINGLE == single
    ps, mats = _iron_plate()
    o, d, p = vertical(256, 200.0)
    tk0 = np.sqrt(200.0 ** 2 + eloss.MMU ** 2) - eloss.MMU
    tk = lambda pc: np.sqrt(np.asarray(pc, float) ** 2 + eloss.MMU ** 2) - eloss.MMU
    shifts = {}
    mean_only = lambda k, cc, pp, ss, tc, mean=None: EJX.dedx_restricted(cc, pp, tc) * ss if mean is None else mean
    for name in ("numpy", "device"):
        out = {}
        for rule in (False, True):
            if name == "numpy":
                if single:
                    continue
                eloss_sample = eloss.sample_loss
                eloss.sample_loss = _np_mean_only
                try:
                    _, _, pc, stopped = T.step_transport(np.random.default_rng(6), column_of(ps), mats, o, d, p, LO,
                                                         HI, radiative=False, range_mean=rule)
                finally:
                    eloss.sample_loss = eloss_sample
            else:
                _, _, pc, stopped = _device(ps, mats, batch_size=256, radiative=False, sampler=mean_only,
                                            range_mean=rule).run(o, d, p, 6)
            assert not np.asarray(stopped).any()
            out[rule] = tk(pc)
        if out:
            shift = out[False] - out[True]                   # the extra loss the rule takes
            loss = tk0 - out[False]
            assert (shift > 0).all() and np.all((shift / loss > 2e-3) & (shift / loss < 2e-2)), shift / loss
            shifts[name] = shift.mean()
    if not single:
        assert shifts["device"] == pytest.approx(shifts["numpy"], rel=0.02)


STRAIGHT_RULE_CHECK = r'''
import sys
sys.path.insert(0, sys.argv[1])
from hepsimkernels import precision as dprec
from test_step_transport import _straight_rule_check
_straight_rule_check(dprec.SINGLE)
print("ok")
'''


def test_straight_range_mean_takes_the_range_table_loss():
    """_straight_rule_check in this process's device float and, in a subprocess, the other one."""
    pytest.importorskip("jax")
    from hepsimkernels import precision as dprec
    _straight_rule_check(dprec.SINGLE)
    other = "float64" if dprec.SINGLE else "float32"
    env = dict(os.environ, HEPSIMK_DEVICE_FLOAT=other, PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "tests")]))
    out = subprocess.run([sys.executable, "-c", STRAIGHT_RULE_CHECK, str(ROOT / "tests")], env=env,
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr[-3000:]
