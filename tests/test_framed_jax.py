"""framed_jax.windowed_crossings: the rows of a NumPy reference (lines through boxes in rotated frames, exact float64
slab, window on the entry), the (frame, line, box) order, capacity overflow and the rerun with next_caps."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
jax = pytest.importorskip("jax")
from hepsimkernels import framed_jax as FJ                                  # noqa: E402


def _rot(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def _case(seed=3, n=1500, nf=4, per=12):
    rng = np.random.default_rng(seed)
    axes = np.stack([_rot(rng) for _ in range(nf + 1)])          # frame nf holds no box
    box_frame = np.repeat(np.arange(nf), per)
    c = rng.uniform(-300, 300, (len(box_frame), 3))
    h = rng.uniform(10, 100, (len(box_frame), 3))
    o = rng.uniform(-800, 800, (n, 3))
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    o -= 900 * d                                                 # start outside, heading in
    t0 = rng.uniform(0, 900, n)
    t1 = np.where(rng.random(n) < 0.2, np.inf, t0 + rng.uniform(50, 1200, n))
    return axes, box_frame, c - h, c + h, o, d, t0, t1


def _reference(axes, box_frame, lo, hi, o, d, t0, t1):
    rows = []
    for f in np.unique(box_frame):
        boxes = np.flatnonzero(box_frame == f)
        O, D = o @ axes[f].T, d @ axes[f].T
        inv = 1.0 / np.where(D == 0, 1e-300, D)
        for j, b in enumerate(boxes):
            a_, b_ = (lo[b] - O) * inv, (hi[b] - O) * inv
            tin = np.maximum(np.minimum(a_, b_).max(1), 0.0)
            tout = np.maximum(a_, b_).min(1)
            for i in np.flatnonzero((tout > tin) & (tin >= t0) & (tin < t1)):
                rows.append((f, i, b, tin[i], tout[i]))
    return sorted(rows, key=lambda r: (r[0], r[1], r[2]))


def _rows(fr, fid, bid, o, d, t0, t1, caps, search="float64"):
    r = jax.device_get(FJ.windowed_crossings(fr, o, d, t0, t1, np.ones(len(o), bool), search=search,
                                             capacity=caps[0], pair_cap=caps[1], row_cap=caps[2], chunk=256))
    m = int(r.count)
    keep = (r.t_in[:m] >= t0[r.line[:m]]) & (r.t_in[:m] < t1[r.line[:m]])
    out = [(int(fid[f]), int(i), int(bid[f, b]), ti, to) for f, i, b, ti, to, k in
           zip(r.frame[:m], r.line[:m], r.box[:m], r.t_in[:m], r.t_out[:m], keep) if k]
    return r, out


@pytest.mark.parametrize("search", ["float64", "float32"])
def test_rows_are_the_reference_rows(search):
    axes, bf, lo, hi, o, d, t0, t1 = _case()
    fr, fid, bid = FJ.frames(axes, bf, lo, hi)
    assert list(fid) == [0, 1, 2, 3]                             # the empty frame gets no slot
    r, got = _rows(fr, fid, bid, o, d, t0, t1, (16, 8192, 16384), search)
    ref = _reference(axes, bf, lo, hi, o, d, t0, t1)
    assert not bool(r.overflow) and len(ref) > 50
    assert [g[:3] for g in got] == [x[:3] for x in ref]
    np.testing.assert_allclose([g[3:] for g in got], [x[3:] for x in ref], rtol=1e-12, atol=1e-9)
    m = int(r.count)                                             # every row in (frame, line, box) order
    key = np.stack([r.frame[:m], r.line[:m], r.box[:m]], 1)
    assert (np.lexsort(key.T[::-1]) == np.arange(m)).all()


def test_overflow_and_rerun():
    axes, bf, lo, hi, o, d, t0, t1 = _case(seed=5, n=400)
    fr, fid, bid = FJ.frames(axes, bf, lo, hi)
    ref = _reference(axes, bf, lo, hi, o, d, t0, t1)
    caps = (1, 256, 256)
    for _ in range(6):
        r, got = _rows(fr, fid, bid, o, d, t0, t1, caps)
        if not bool(r.overflow):
            break
        caps = FJ.next_caps(r, *caps, 256)
    else:
        pytest.fail("capacities did not settle")
    assert caps[0] > 1 and caps[1] % 256 == 0
    assert [g[:3] for g in got] == [x[:3] for x in ref]
    with pytest.raises(ValueError, match="multiple of chunk"):
        FJ.windowed_crossings(fr, o, d, t0, t1, np.ones(len(o), bool), pair_cap=300, chunk=256)


def test_invalid_lines_and_no_hits():
    axes, bf, lo, hi, o, d, t0, t1 = _case(seed=7, n=50)
    fr, fid, bid = FJ.frames(axes, bf, lo, hi)
    r = jax.device_get(FJ.windowed_crossings(fr, o, d, t0, t1, np.zeros(len(o), bool), pair_cap=256, row_cap=256,
                                             chunk=256))
    assert int(r.count) == 0 and int(r.n_pairs) == 0 and not bool(r.overflow)
