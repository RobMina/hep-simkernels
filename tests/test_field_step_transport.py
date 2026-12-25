"""step_transport / StepTransport in a magnetic field (field=...): UniformRegions (NumPy and device), the field=None
path left as it was, vacuum helices against ehelix.propagate, the bending and range-out in magnetised iron, the delta
cut (restricted loss + single delta rays) and the single-scattering tail, the device twin against the NumPy reference,
and float32."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hepsimkernels import ehelix, eloss, field as F, materials as M, transport as T, world as W   # noqa: E402

FE, VT = M.BY_NAME["G4_Fe"], M.BY_NAME["G4_PLASTIC_SC_VINYLTOLUENE"]
HALF = 5000.0
K = ehelix.K


def zbox(mat, z0, z1):
    """A plate spanning the transverse box between z0 and z1 [mm] (world.PieceSet piece)."""
    lo, hi = np.array([-HALF, -HALF, z0]), np.array([HALF, HALF, z1])
    planes = [[1, 0, 0, hi[0]], [-1, 0, 0, -lo[0]], [0, 1, 0, hi[1]], [0, -1, 0, -lo[1]], [0, 0, 1, hi[2]],
              [0, 0, -1, -lo[2]]]
    return (mat.name, planes, lo, hi)


def stack(n=6, fe=40.0, sc=10.0, air=25.0):
    """Fe / vinyltoluene / air layers from z = 0: (PieceSet, pieces, z_end)."""
    pieces, z = [], 0.0
    for _ in range(n):
        pieces += [zbox(FE, z, z + fe), zbox(VT, z + fe, z + fe + sc)]
        z += fe + sc + air
    return W.PieceSet(pieces), pieces, z


def column_of(ps):
    return lambda o, d, t: ps.column(o, d, t, moments=True)


def box(z_end):
    return np.array([-HALF, -HALF, -2.0]), np.array([HALF, HALF, z_end])


def gun(n, p, x0=0.0, cone=0.0, seed=0):
    rng = np.random.default_rng(seed)
    o = np.tile([x0, 0.0, -1.0], (n, 1))
    th, ph = cone * np.sqrt(rng.random(n)), rng.uniform(0, 2 * np.pi, n)
    d = np.c_[np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]
    return o, d, np.broadcast_to(np.asarray(p, float), (n,)).copy()


def tms3(b=1.0, half_x=1000.0):
    """The TMS simulation's layout: +b along y for |x| <= half_x, -b outside."""
    big = 1e5
    return F.UniformRegions([[-half_x, -big, -big], [-big, -big, -big]], [[half_x, big, big], [big, big, big]],
                            [[0, b, 0], [0, -b, 0]])


def thx(v):
    return np.arctan2(v[:, 0], v[:, 2])


# -- UniformRegions -------------------------------------------------------------------------------------------------

def test_uniform_regions_first_containing_and_coverage():
    f = F.UniformRegions([[0, 0, 0], [-1, -1, -1]], [[1, 1, 1], [2, 2, 2]], [[0, 1, 0], [0, 0, 3]], scale=2.0)
    b, cov = f.evaluate(np.array([[0.5, 0.5, 0.5], [1.5, 0, 0], [1.0, 1.0, 1.0], [5, 0, 0]]))
    np.testing.assert_array_equal(b, [[0, 2, 0], [0, 0, 6], [0, 2, 0], [0, 0, 0]])     # closed boxes, first wins
    np.testing.assert_array_equal(cov, [True, True, True, False])
    np.testing.assert_array_equal(f(np.array([[5.0, 0, 0]])), [[0, 0, 0]])
    assert f.max_field_t == pytest.approx(6.0)
    np.testing.assert_allclose(f.safety(np.array([[0.5, 0.25, 0.5], [5, 0, 0]])), [0.25, 0.0], rtol=1e-12)
    for bad in (dict(lo=[[0, 0, 0]], hi=[[-1, 1, 1]], b=[[0, 0, 0]]), dict(lo=[[0, 0]], hi=[[1, 1]], b=[[0, 0]]),
                dict(lo=[[0, 0, np.nan]], hi=[[1, 1, 1]], b=[[0, 0, 0]])):
        with pytest.raises(ValueError):
            F.UniformRegions(bad["lo"], bad["hi"], bad["b"])


def test_uniform_regions_device_twin():
    jax = pytest.importorskip("jax")
    f = tms3(1.3)
    x = np.random.default_rng(1).uniform(-3000, 3000, (5000, 3))
    x[:10, 0] = [1000.0, -1000.0, 999.999, 1000.001, 0, 2999, -2999, 1e3, -1e3, 0]
    b, cov = f.evaluate(x)
    fd = f.device()
    bd, cd = jax.jit(lambda ff, xx: ff.evaluate(xx))(fd, x)
    np.testing.assert_array_equal(np.asarray(bd), b)
    np.testing.assert_array_equal(np.asarray(cd), cov)
    leaves, tree = jax.tree_util.tree_flatten(fd)
    g = jax.grad(lambda s: jax.tree_util.tree_unflatten(tree, leaves[:3] + [s]).evaluate(x[:3])[0].sum())(1.0)
    assert g == pytest.approx(b[:3].sum() / 1.0)              # the scale is a differentiable leaf


# -- the field=None path ----------------------------------------------------------------------------------------------

def test_straight_transport_without_corrections_is_main():
    """field=None with corrections=False against main before the field option (3a70890, the parity commit of
    validation/g4fieldslab): copper then polystyrene, 200 muons at 150-600 MeV/c in a 0.3 rad cone, step 100 mm, the
    sampled physics; the counts exactly, the sums and three lanes to 1e-9 (NumPy's SIMD transcendental functions may
    round differently by CPU)."""
    ps = W.PieceSet([zbox(M.COPPER, 0.0, 150.0), zbox(M.POLYSTYRENE, 150.0, 400.0)])
    mats = {M.COPPER.name: M.COPPER, M.POLYSTYRENE.name: M.POLYSTYRENE}
    lo, hi = box(400.0)
    rng = np.random.default_rng(3)
    n = 200
    o = np.tile([0.0, 0.0, -1.0], (n, 1))
    th, ph = 0.3 * np.sqrt(rng.random(n)), rng.uniform(0, 2 * np.pi, n)
    d = np.c_[np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]
    p = rng.uniform(150.0, 600.0, n)
    seg, dist, pend, stopped = T.step_transport(np.random.default_rng(11), column_of(ps), mats, o, d, p, lo, hi,
                                                step=100.0, corrections=False)
    assert (len(seg[0]), int(np.sum(stopped))) == (781, 113)
    np.testing.assert_allclose([np.sum(dist), np.sum(pend)], [51077.60002747423, 19416.372682598565], rtol=1e-9)
    np.testing.assert_allclose(dist[[0, 7, 99]], [147.10027940165486, 405.3667936024242, 407.9531607782915],
                               rtol=1e-9)
    np.testing.assert_allclose(pend[[0, 7, 99]], [0.0, 228.7555719723463, 218.42733523678893], rtol=1e-9)


def test_field_none_is_the_straight_transport():
    ps, _, z_end = stack(3)
    lo, hi = box(z_end)
    o, d, p = gun(500, 700.0, cone=0.2, seed=2)
    mats = {FE.name: FE, VT.name: VT}
    a = T.step_transport(np.random.default_rng(3), column_of(ps), mats, o, d, p, lo, hi, step=300.0)
    b = T.step_transport(np.random.default_rng(3), column_of(ps), mats, o, d, p, lo, hi, step=300.0, field=None)
    c = T._step_transport_straight(np.random.default_rng(3), column_of(ps), mats, o, d, p, lo, hi, 300.0,
                                   corrections=T.CORRECTIONS)
    assert not c[4].any()                                             # unfinished: none
    c = c[:4]
    for x, y, z in zip(a[0] + a[1:], b[0] + b[1:], c[0] + c[1:]):
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(x, z)
    e = T.step_transport(np.random.default_rng(3), column_of(ps), mats, o, d, p, lo, hi, step=300.0, return_end=True)
    seg = a[0]
    last = np.r_[seg[0][1:] != seg[0][:-1], True]
    np.testing.assert_array_equal(e[4][seg[0][last]], seg[1][last] + seg[2][last] * seg[3][last][:, None])
    for kw in (dict(charge=-1.0), dict(substep=5.0), dict(ambient=None), dict(tail=False), dict(displacement=False)):
        with pytest.raises(ValueError, match="only with a field"):
            T.step_transport(np.random.default_rng(3), column_of(ps), mats, o, d, p, lo, hi, **kw)
    with pytest.raises(ValueError, match="charge"):
        T.step_transport(np.random.default_rng(3), column_of(ps), mats, o, d, p, lo, hi, field=[0, 1.0, 0])
    for q in (0.0, np.where(np.arange(len(p)) == 3, 0.0, -1.0)):       # a muon's charge is nonzero
        with pytest.raises(ValueError, match="nonzero"):
            T.step_transport(np.random.default_rng(3), column_of(ps), mats, o, d, p, lo, hi, field=[0, 1.0, 0],
                             charge=q)


def test_log_mean():
    a, b = np.array([1000.0, 900.0, 3.0]), np.array([900.0, 1000.0, 1.0])
    np.testing.assert_allclose(T._log_mean(a, b), (a - b) / np.log(a / b), rtol=1e-13)
    # close values: log(a / b) cancels there, so the reference is (2 sqrt(ab) + (a + b) / 2) / 3, the log mean to
    # fourth order in (a - b) / b
    a, b = np.array([500.0, 1.0, 2000.0]), np.array([499.9999999, 1.0 + 3e-9, 2000.0 * (1 - 1e-5)])
    np.testing.assert_allclose(T._log_mean(a, b), (2 * np.sqrt(a * b) + (a + b) / 2) / 3, rtol=1e-14)
    assert T._log_mean(np.array([7.0]), np.array([7.0]))[0] == 7.0


# -- vacuum: the stepper is ehelix.propagate ---------------------------------------------------------------------------

def _vacuum(fld, n=600, seed=4):
    z_end = 2400.0
    lo, hi = box(z_end)
    o, d, p = gun(n, 0.0, x0=900.0, cone=0.3, seed=seed)
    p = np.random.default_rng(seed + 1).uniform(1500.0, 3000.0, n)      # every track reaches z_end
    q = np.where(np.arange(n) % 2 == 0, -1.0, 1.0)
    return o, d, p, q, lo, hi, z_end


def _propagate(fld, o, d, p, q, z_end):
    x, r = np.zeros_like(o), np.zeros(len(o), bool)
    for c in (-1.0, 1.0):
        m = q == c
        xx, _, _, rr = ehelix.propagate(o[m], d[m], p[m], c, fld, 10.0, z_end, 4 * z_end)
        x[m], r[m] = xx, rr
    return x, r


@pytest.mark.parametrize("fld", ["uniform", "tms3"])
def test_vacuum_is_ehelix_propagate(fld):
    fld = F.UniformRegions([[-1e5] * 3], [[1e5] * 3], [[0, 1.0, 0]]) if fld == "uniform" else tms3()
    o, d, p, q, lo, hi, z_end = _vacuum(fld)
    seg, dist, pend, stopped, end, dend = T.step_transport(np.random.default_rng(5), lambda *a: {}, {}, o, d, p, lo, hi,
                                                           field=fld, charge=q, ambient=None, return_end=True)
    assert not stopped.any() and np.array_equal(pend, p)
    ref, reached = _propagate(fld, o, d, p, q, z_end)
    got = np.isclose(end[:, 2], z_end, rtol=0, atol=1e-6)
    assert reached.all() and got.all()
    np.testing.assert_allclose(end[got], ref[got], rtol=0, atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(dend, axis=1), 1.0, rtol=1e-12)
    # one segment per arc, contiguous in path, ending where the track ends
    for k in range(0, len(p), 97):
        s = np.flatnonzero(seg[0] == k)
        np.testing.assert_allclose(seg[5][s][1:], (seg[5] + seg[3])[s][:-1], rtol=0, atol=1e-9)
        assert dist[k] == pytest.approx(seg[5][s][-1] + seg[3][s][-1])


def test_device_vacuum_is_ehelix_propagate():
    pytest.importorskip("jax")
    from hepsimkernels import transport_jax as TJ
    fld = tms3()
    o, d, p, q, lo, hi, z_end = _vacuum(fld, n=400, seed=6)
    st = TJ.StepTransport(None, {}, lo, hi, batch_size=256, field=fld, ambient=None)
    seg, dist, pend, stopped, end, dend = st.run(o, d, p, 1, charge=q, return_end=True)
    ref, reached = _propagate(fld, o, d, p, q, z_end)
    got = np.isclose(end[:, 2], z_end, rtol=0, atol=1e-6)
    assert np.array_equal(got, reached) and not stopped.any()
    np.testing.assert_allclose(end[got], ref[got], rtol=0, atol=1e-7)
    # a constant field vector and the NumPy field object's twin give the same helices in a uniform field
    c1 = TJ.StepTransport(None, {}, lo, hi, batch_size=256, field=np.array([0, 1.0, 0]), ambient=None)
    c2 = TJ.StepTransport(None, {}, lo, hi, batch_size=256, ambient=None,
                          field=F.UniformRegions([[-1e5] * 3], [[1e5] * 3], [[0, 1.0, 0]]))
    e1 = c1.run(o, d, p, 1, charge=q, return_end=True)[4]
    e2 = c2.run(o, d, p, 1, charge=q, return_end=True)[4]
    np.testing.assert_allclose(e1, e2, rtol=0, atol=1e-7)


# -- magnetised iron -------------------------------------------------------------------------------------------------

def test_bending_in_a_thin_plate_follows_the_charge():
    ps = W.PieceSet([zbox(FE, 0.0, 40.0)])
    lo, hi = box(40.0)
    fld = F.UniformRegions([[-1e5] * 3], [[1e5] * 3], [[0, 1.0, 0]])
    n, P = 4000, 3000.0
    o, d, p = gun(n, P)
    th = {}
    for q in (-1.0, 1.0):
        seg, dist, pend, stopped, end, dend = T.step_transport(np.random.default_rng(7), column_of(ps), {FE.name: FE},
                                                               o, d, p, lo, hi, field=fld, charge=q, return_end=True)
        assert not stopped.any() and np.allclose(end[:, 2], 40.0)
        th[q] = thx(dend)
    pm = T._log_mean(np.array([P]), np.array([P - 50.0]))[0]
    expect = K * 1.0 * 40.0 / pm                               # -q B_y: mu- bends to +x in +B_y
    for q, sign in ((-1.0, 1.0), (1.0, -1.0)):
        assert abs(np.mean(th[q]) - sign * expect) < 5 * np.std(th[q]) / np.sqrt(n)
    # without a field (and without the single-scattering tail) the same transport has no mean bending and the
    # straight transport's scattering width. The comparison needs a full-width Gaussian scheme: the mixed scheme's
    # core stops at theta_c by construction (the tail carries the rest), so its core-only width is narrower; the
    # mixed widths are tested against their own law in test_mixed_scheme_law.
    seg0, _, _, _, _, d0 = T.step_transport(np.random.default_rng(8), column_of(ps), {FE.name: FE}, o, d, p, lo, hi,
                                            field=[0, 0, 0.0], charge=-1.0, return_end=True, tail=False,
                                            msc_width="lynch_dahl")
    s = T.step_transport(np.random.default_rng(8), column_of(ps), {FE.name: FE}, o, d, p, lo, hi, step=100.0,
                         return_end=True)
    assert abs(np.mean(thx(d0))) < 5 * np.std(thx(d0)) / np.sqrt(n)
    assert np.std(thx(d0)) == pytest.approx(np.std(thx(s[5])), rel=0.08)


def test_range_out_in_a_field_is_the_csda_range():
    ps = W.PieceSet([zbox(FE, 0.0, 3000.0)])
    lo, hi = box(3000.0)
    o, d, p = gun(800, 500.0)
    seg, dist, pend, stopped, end, dend = T.step_transport(np.random.default_rng(9), column_of(ps), {FE.name: FE},
                                                           o, d, p, lo, hi, field=tms3(), charge=-1.0,
                                                           return_end=True)
    assert stopped.all() and (pend == 0).all()
    r = T.csda_range(FE, np.array([500.0]), T.CORRECTIONS)[0]
    assert np.mean(dist - 1.0) == pytest.approx(r, rel=0.03)
    assert 0.01 < np.std(dist) / np.mean(dist) < 0.08
    assert np.mean(end[:, 0]) > 0.0                            # bent to +x (mu- in +B_y), and stopped short of r in z
    assert np.mean(end[:, 2]) < r


# -- the device twin ---------------------------------------------------------------------------------------------------

def _stack_case(n=3000, seed=10):
    ps, pieces, z_end = stack(8)
    lo, hi = box(z_end)
    o, d, p = gun(n, 0.0, x0=950.0, cone=0.05, seed=seed)
    p = np.random.default_rng(seed).uniform(400.0, 1400.0, n)
    q = np.where(np.arange(n) % 3 == 0, 1.0, -1.0)
    return ps, pieces, lo, hi, o, d, p, q


def test_device_has_the_numpy_distributions():
    pytest.importorskip("jax")
    from hepsimkernels import transport_jax as TJ
    ps, pieces, lo, hi, o, d, p, q = _stack_case()
    mats = {FE.name: FE, VT.name: VT}
    fld = tms3()
    ref = T.step_transport(np.random.default_rng(11), column_of(ps), mats, o, d, p, lo, hi, field=fld, charge=q,
                           return_end=True)
    got = TJ.StepTransport(pieces, mats, lo, hi, batch_size=1024, field=fld).run(o, d, p, 11, charge=q,
                                                                               return_end=True)
    n = len(p)
    (_, dr, pr, sr, er, ur), (_, dg, pg, sg, eg, ug) = ref, got
    fr, fg = sr.mean(), sg.mean()
    assert 0.1 < fr < 0.9
    assert abs(fr - fg) < 4 * np.sqrt(2 * fr * (1 - fr) / n)
    assert np.mean(er[sr, 2]) == pytest.approx(np.mean(eg[sg, 2]), rel=0.03)          # stop depth
    assert np.mean(pr[~sr]) == pytest.approx(np.mean(pg[~sg]), rel=0.03)              # survivors' |p|
    for sel_r, sel_g in ((sr, sg), (~sr, ~sg)):                                       # bend-plane position
        assert np.mean(er[sel_r, 0]) == pytest.approx(np.mean(eg[sel_g, 0]), abs=0.05 * np.std(er[sel_r, 0]) + 1.0)
    assert np.std(eg[~sg, 1]) == pytest.approx(np.std(er[~sr, 1]), rel=0.1)           # non-bend spread
    for seg, dist in ((ref[0], dr), (got[0], dg)):
        assert np.array_equal(np.unique(seg[0]), np.arange(n)) and (np.diff(seg[0]) >= 0).all()
        for k in range(0, n, 401):
            s = np.flatnonzero(seg[0] == k)
            np.testing.assert_allclose(seg[5][s][1:], (seg[5] + seg[3])[s][:-1], rtol=0, atol=1e-6)


def test_device_field_is_reproducible_and_fails_closed():
    pytest.importorskip("jax")
    from hepsimkernels import transport_jax as TJ
    ps, pieces, lo, hi, o, d, p, q = _stack_case(n=200, seed=12)
    mats = {FE.name: FE, VT.name: VT}
    st = TJ.StepTransport(pieces, mats, lo, hi, batch_size=128, field=tms3())
    a, b = st.run(o, d, p, 5, charge=q), st.run(o, d, p, 5, charge=q)
    for x, y in zip(a[0] + a[1:], b[0] + b[1:]):
        np.testing.assert_array_equal(x, y)
    with pytest.raises(ValueError, match="charge"):
        st.run(o, d, p, 5)
    with pytest.raises(RuntimeError, match="seg_cap"):
        TJ.StepTransport(pieces, mats, lo, hi, batch_size=128, field=tms3(), seg_cap=3).run(o, d, p, 5, charge=q)
    with pytest.raises(RuntimeError, match="still inside"):
        TJ.StepTransport(pieces, mats, lo, hi, batch_size=128, field=tms3(), step=10.0, max_iter=5).run(
            o, d, p, 5, charge=q)
    for kw in (dict(ambient=None), dict(tail=True), dict(displacement=False)):
        with pytest.raises(ValueError, match="only with a field"):
            TJ.StepTransport(pieces, mats, lo, hi, **kw)
    with pytest.raises(ValueError, match="only with a field"):
        TJ.StepTransport(pieces, mats, lo, hi).run(o, d, p, 5, charge=q)
    with pytest.raises(RuntimeError, match="still inside"):
        T.step_transport(np.random.default_rng(1), column_of(ps), mats, o, d, p, lo, hi, step=10.0, max_iter=5,
                         field=tms3(), charge=q)
    # the straight device transport's end state from its segments
    s = TJ.StepTransport(pieces, mats, lo, hi, batch_size=128).run(o, d, p, 5, return_end=True)
    seg = s[0]
    last = np.r_[seg[0][1:] != seg[0][:-1], True]
    np.testing.assert_array_equal(s[4][seg[0][last]], seg[1][last] + seg[2][last] * seg[3][last][:, None])


def test_field_unfinished_is_the_start_of_the_longer_run():
    """unfinished="return" in a field: with max_iter = the median arc count of the full run, the tracks that finished
    are the full run's, and each unfinished track has exactly max_iter arcs, the first ones of the full run (same RNG
    stream), ends inside the box where its last arc ends, and is not stopped."""
    ps, pieces, lo, hi, o, d, p, q = _stack_case(n=200, seed=12)
    mats = {FE.name: FE, VT.name: VT}
    kw = dict(step=10.0, field=tms3(), charge=q, return_end=True)
    lseg, ldist, lpc, lstopped, lend, ldirn = T.step_transport(np.random.default_rng(1), column_of(ps), mats, o, d,
                                                               p, lo, hi, **kw)
    arcs = np.bincount(lseg[0], minlength=len(o))
    k = int(np.median(arcs))
    seg, dist, pc, stopped, end, dirn, unf = T.step_transport(np.random.default_rng(1), column_of(ps), mats, o, d,
                                                              p, lo, hi, max_iter=k, unfinished="return", **kw)
    with pytest.raises(RuntimeError, match="still inside"):
        T.step_transport(np.random.default_rng(1), column_of(ps), mats, o, d, p, lo, hi, max_iter=k, **kw)
    assert unf.any() and (~unf).any() and not (stopped & unf).any()
    np.testing.assert_array_equal(unf, arcs > k)
    n = np.bincount(seg[0], minlength=len(o))
    assert (n[unf] == k).all() and (n[~unf] == arcs[~unf]).all()
    np.testing.assert_allclose(np.bincount(seg[0], weights=seg[3], minlength=len(o)), dist, rtol=1e-12)
    assert ((end[unf] >= lo - 1e-9) & (end[unf] <= hi + 1e-9)).all()
    fin = ~unf
    for x, y in ((dist, ldist), (pc, lpc), (end, lend), (dirn, ldirn)):
        np.testing.assert_allclose(x[fin], y[fin], rtol=1e-12, atol=1e-9)
    np.testing.assert_array_equal(stopped[fin], lstopped[fin])
    for t in range(len(o)):
        s, u = np.flatnonzero(seg[0] == t), np.flatnonzero(lseg[0] == t)[:len(np.flatnonzero(seg[0] == t))]
        for j in range(1, 6):                                         # every arc is closed: the full run's first ones
            np.testing.assert_allclose(seg[j][s], lseg[j][u], rtol=1e-12, atol=1e-9)
        if len(s) > 1:
            np.testing.assert_allclose(seg[5][s][1:], (seg[5] + seg[3])[s][:-1], rtol=0, atol=1e-6)


# -- delta cut and single-scattering tail -----------------------------------------------------------------------------

def bohr_sigma(mat, p, length):
    """Bohr energy-loss width [MeV] of a muon over `length` [mm]: (2 pi r_e^2 m_e c^2 n_e / beta^2) x T_max
    (1 - beta^2 / 2) x length (the variance of the spin-1/2 delta spectrum up to T_max)."""
    _, beta2, _, _, tmax = eloss.kinematics(np.array([p]))
    return float(np.sqrt(eloss.TWOPI_MC2_RCL2 * mat.electron_density_per_mm3 / beta2 * tmax * (1 - beta2 / 2)
                         * length)[0])


def test_delta_cuts():
    names = [FE.name, VT.name]
    assert T.delta_cuts(None, names) == {FE.name: T.DELTA_CUT, VT.name: T.DELTA_CUT}
    assert T.delta_cuts(0.5, names) == {FE.name: 0.5, VT.name: 0.5}
    assert T.delta_cuts({FE.name: 0.95}, names) == {FE.name: 0.95, VT.name: T.DELTA_CUT}
    assert T.delta_cuts(np.inf, names) == {FE.name: 1e9, VT.name: 1e9}
    with pytest.raises(ValueError, match="positive"):
        T.delta_cuts({VT.name: 0.0}, names)
    k, c = T.tail_constants(FE)
    p = np.array([700.0, 3000.0])
    pb = p * p / np.sqrt(p * p + eloss.MMU ** 2)
    np.testing.assert_allclose(k * 12.5 / pb ** 2, T.chi_c2(FE, 12.5, p, electrons=False), rtol=1e-12)
    np.testing.assert_allclose(c / p, T.theta_nuclear(FE, p), rtol=1e-12)


def test_slab_loss_with_a_delta_cut():
    """Restricted Urban loss + single delta rays: the mean of the unrestricted loss, the Bohr width (the full delta
    spectrum's variance, which Geant4's restricted loss + deltas reproduce), and independent of the cut."""
    n, P, L = 20000, 500.0, 40.0
    p = np.full(n, P)
    full = T.slab_loss(np.random.default_rng(1), FE, p, np.full(n, L), radiative=False)
    np.testing.assert_array_equal(full, T.slab_loss(np.random.default_rng(1), FE, p, np.full(n, L), radiative=False,
                                                    tcut=1e9))
    sig = bohr_sigma(FE, P - 24.0, L)               # at the mid-slab |p| (47 MeV lost over the 40 mm)
    for cut in (0.3, 0.95, 3.0):
        got = T.slab_loss(np.random.default_rng(2), FE, p, np.full(n, L), radiative=False, tcut=cut)
        assert abs(got.mean() - full.mean()) < 4 * np.hypot(got.std(), full.std()) / np.sqrt(n), cut
        assert got.std() == pytest.approx(sig, rel=0.06), (cut, got.std(), sig)
    with pytest.raises(ValueError, match="positive"):
        T.slab_loss(np.random.default_rng(2), FE, p, np.full(n, L), tcut=0.0)


def test_delta_cut_in_the_field_transport():
    """Exit |p| width through 40 mm iron at 0.5 GeV/c: the Bohr width with the delta cut (default and Geant4's)."""
    ps = W.PieceSet([zbox(FE, 0.0, 40.0)])
    lo, hi = box(40.0)
    n, P = 8000, 500.0
    o, d, p = gun(n, P)
    sig = bohr_sigma(FE, P - 25.0, 40.0) * np.sqrt((P - 25.0) ** 2 + eloss.MMU ** 2) / (P - 25.0)   # dp = dE / beta
    for cut in (None, {FE.name: 0.955}):
        _, _, pend, stopped = T.step_transport(np.random.default_rng(4), column_of(ps), {FE.name: FE}, o, d, p, lo,
                                               hi, field=[0, 1.0, 0], charge=-1.0, delta_cut=cut, tail=False)
        assert not stopped.any()
        assert np.std(pend) == pytest.approx(sig, rel=0.08), (cut, np.std(pend), sig)


def _tail_counts(th, theta0, k=5.0):
    return int(np.sum(np.abs(th) > k * theta0))


def test_single_scattering_tail():
    """3 GeV/c through 40 mm iron, no field, msc_width "lynch_dahl": the tail adds the single scatters beyond the
    Gaussian core (counts beyond 5 theta0 against the screened-Rutherford estimate with the form factor, convolved with
    the core) and leaves the core width; the device draws the same tail."""
    ps = W.PieceSet([zbox(FE, 0.0, 40.0)])
    lo, hi = box(40.0)
    n, P = 20000, 3000.0
    o, d, p = gun(n, P)
    th0 = T.lynch_dahl_theta0(FE, 40.0, P - 25.0)[0]
    out = {}
    for tail in (False, True):
        r = T.step_transport(np.random.default_rng(5), column_of(ps), {FE.name: FE}, o, d, p, lo, hi,
                             field=[0, 0, 0.0], charge=-1.0, return_end=True, tail=tail, msc_width="lynch_dahl")
        out[tail] = thx(r[5])
    q = lambda v: np.subtract(*np.quantile(v, [0.8413, 0.1587])) / 2           # core width (68 % half range)
    assert q(out[True]) == pytest.approx(q(out[False]), rel=0.05)
    assert q(out[False]) == pytest.approx(th0, rel=0.06)
    chi = T.chi_c2(FE, 40.0, np.array([P - 25.0]), electrons=False)[0]
    tn = T.theta_nuclear(FE, np.array([P - 25.0]))[0]
    # projected angle beyond 5 theta0 from single scatters above the tail threshold (3.6 theta0 here), each added to
    # the Gaussian core: rate of space angles t with the form factor, 2 chi_c^2 / t^3 (1 + t^2/tn^2)^-4, times the
    # probability that t cos(phi) plus the core (plane width theta0) lands beyond 5 theta0, integrated numerically
    # over t and the azimuth. The core shift matters near the threshold: without it the estimate is 35 % lower.
    from math import erfc
    t = np.geomspace(T.tail_threshold(chi, th0), 1.0, 2000)
    rate = 2 * chi / t ** 3 * (1 + (t / tn) ** 2) ** -4
    phi = (np.arange(256) + 0.5) * np.pi / 256
    xp = np.outer(t, np.cos(phi)) / th0
    tail = np.frompyfunc(lambda z: 0.5 * erfc(z / np.sqrt(2)), 1, 1)
    frac = (tail(5 - xp) + tail(5 + xp)).astype(float).mean(axis=1)
    expect = n * (np.trapezoid(rate * frac, t) if hasattr(np, "trapezoid") else np.trapz(rate * frac, t))
    c0, c1 = _tail_counts(out[False], th0), _tail_counts(out[True], th0)
    assert c0 <= 3, c0
    assert 0.5 * expect < c1 < 2.0 * expect, (c1, expect)
    pytest.importorskip("jax")
    from hepsimkernels import transport_jax as TJ
    g = TJ.StepTransport([zbox(FE, 0.0, 40.0)], {FE.name: FE}, lo, hi, batch_size=2048, seg_cap=16,
                         field=[0, 0, 0.0], msc_width="lynch_dahl").run(o, d, p, 3, charge=-1.0, return_end=True)
    cg = _tail_counts(thx(g[5]), th0)
    assert abs(cg - c1) < 5 * np.sqrt(cg + c1 + 1), (cg, c1)
    assert q(thx(g[5])) == pytest.approx(q(out[True]), rel=0.05)


def test_lateral_displacement_switch():
    """One 41 mm arc through 40 mm iron, no field, msc_width "lynch_dahl": with the displacement (default) the exit
    spread is the PDG slab value theta0 L / sqrt(3); displacement=False leaves the track where the helix ends (x = 0)
    with the same angle; the device follows."""
    ps = W.PieceSet([zbox(FE, 0.0, 40.0)])
    lo, hi = box(40.0)
    n, P = 4000, 3000.0
    o, d, p = gun(n, P)
    th0 = T.lynch_dahl_theta0(FE, 40.0, P - 25.0)[0]
    r = {}
    for disp in (None, False):
        r[disp] = T.step_transport(np.random.default_rng(7), column_of(ps), {FE.name: FE}, o, d, p, lo, hi,
                                   field=[0, 0, 0.0], charge=-1.0, substep=50.0, return_end=True, tail=False,
                                   displacement=disp, msc_width="lynch_dahl")
    assert np.std(r[None][4][:, 0]) == pytest.approx(th0 * 40.0 / np.sqrt(3), rel=0.06)
    assert np.max(np.abs(r[False][4][:, :2])) < 1e-6     # the exit-face snap moves along the new direction
    np.testing.assert_allclose(r[False][5], r[None][5], rtol=0, atol=1e-12)
    pytest.importorskip("jax")
    from hepsimkernels import transport_jax as TJ
    g = TJ.StepTransport([zbox(FE, 0.0, 40.0)], {FE.name: FE}, lo, hi, batch_size=1024, seg_cap=8,
                         field=[0, 0, 0.0], substep=50.0, tail=False, displacement=False,
                         msc_width="lynch_dahl").run(
        o, d, p, 3, charge=-1.0, return_end=True)
    assert np.max(np.abs(g[4][:, :2])) < 1e-6
    assert np.std(thx(g[5])) == pytest.approx(np.std(thx(r[False][5])), rel=0.06)


def _ld_single_element(z, a_mol, rho, length_mm, p, mass=eloss.MMU):
    """Lynch-Dahl theta0 of one element written out (NIM B58 (1991) 6, eq. 7), independent of transport.py."""
    e2 = p * p + mass * mass
    pb = p * p / np.sqrt(e2)
    beta2 = p * p / e2
    chic2 = 0.157 * z * (z + 1) / a_mol * rho * length_mm / 10.0 / pb ** 2
    chia2 = 2.007e-5 * z ** (2 / 3) * (1 + 3.34 * (z / 137.035999) ** 2 / beta2) / p ** 2
    v = 0.5 * (chic2 / chia2) / (1 - 0.98)
    return np.sqrt(chic2 / (1 + 0.98 ** 2) * ((1 + v) / v * np.log1p(v) - 1))


def test_lynch_dahl_width():
    """The Lynch-Dahl width: the formula for iron, within Highland's accuracy at 0.1-10 X0, additive along a path
    (thin layers at one momentum sum to the slab; a compound is the sum of its elements), and the device twin."""
    p = np.array([200.0, 500.0, 1000.0, 3000.0, 10000.0])
    for L in (1.0, 40.0, 400.0):
        np.testing.assert_allclose(T.lynch_dahl_theta0(FE, L, p), _ld_single_element(26, 55.845, FE.rho, L, p),
                                   rtol=1e-3)                    # ELEMENTS' A for Fe and the fraction 1 of G4_Fe
    x0 = eloss.radiation_length_mm(FE)
    for xx in (0.1, 1.0, 10.0):                                  # within Highland's stated 11 % (PDG eq. 34.15)
        hl = eloss.highland_theta0(p, np.full(len(p), xx))
        assert np.all(np.abs(T.lynch_dahl_theta0(FE, xx * x0, p) / hl - 1) < 0.11), (xx, T.lynch_dahl_theta0(
            FE, xx * x0, p) / hl)
    z, k, a, b = T.lynch_dahl_elements({FE.name: FE, VT.name: VT})
    one = T.lynch_dahl_theta0_sq(*T.lynch_dahl_cumulants(np.outer(np.full(5, 40.0), k[FE.name]), a, b, p))
    c = l = 0.0
    for _ in range(10):
        dc, dl = T.lynch_dahl_cumulants(np.outer(np.full(5, 4.0), k[FE.name]), a, b, p)
        c, l = c + dc, l + dl
    np.testing.assert_allclose(T.lynch_dahl_theta0_sq(c, l), one, rtol=1e-12)
    assert np.all(T.lynch_dahl_theta0_sq(c, l) > 0) and T.lynch_dahl_theta0_sq(np.zeros(2), np.zeros(2)).tolist() == [
        0.0, 0.0]
    ks = sorted(VT.fractions)
    assert sum(T.lynch_dahl_cumulants(np.outer([10.0], k[VT.name]), a, b, np.array([1000.0]))[0]) == pytest.approx(
        T.chi_c2(VT, 10.0, np.array([1000.0]))[0], rel=1e-12), ks
    # a falling momentum along the path: the width is between the widths at the entry and exit momenta
    pp = np.geomspace(1000.0, 300.0, 50)
    c = l = np.zeros(1)
    for q in pp:
        dc, dl = T.lynch_dahl_cumulants(np.outer([20.0], k[FE.name]), a, b, np.array([q]))
        c, l = c + dc, l + dl
    w = np.sqrt(T.lynch_dahl_theta0_sq(c, l))[0]
    assert T.lynch_dahl_theta0(FE, 1000.0, 1000.0)[0] < w < T.lynch_dahl_theta0(FE, 1000.0, 300.0)[0]
    pytest.importorskip("jax")
    from hepsimkernels import transport_jax as TJ
    ke = np.outer([0.5, 4.0, 40.0, 400.0, 2000.0], k[FE.name]) + np.outer([0.0, 1.0, 0.0, 10.0, 0.0], k[VT.name])
    dc, dl = T.lynch_dahl_cumulants(ke, a, b, p)
    gc, gl = (np.asarray(v) for v in TJ.lynch_dahl_cumulants(ke, a, b, p))
    np.testing.assert_allclose(gc, dc, rtol=1e-12)
    np.testing.assert_allclose(gl, dl, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(TJ.lynch_dahl_theta0_sq(dc, dl)), T.lynch_dahl_theta0_sq(dc, dl), rtol=1e-12)


def _mixed_core_expect(mat, length, p, n_arcs):
    """Plane width of the mixed scheme's Gaussian cores over n_arcs equal arcs at fixed p (no tail)."""
    wv = T.wentzel_elements([mat])
    pb2 = (p * p / np.sqrt(p * p + eloss.MMU ** 2)) ** 2
    pp = np.array([p])
    var, _ = T.mixed_core_var(wv["kn"][mat.name][None, :] * length / n_arcs / pb2,
                              wv["ke"][mat.name][None, :] * length / n_arcs / pb2,
                              T.wentzel_ln_chia2(wv["z"], wv["lns"], pp), wv["ff"][None, :] * p * p)
    return float(np.sqrt(n_arcs * var[0]))


def test_msc_width_option():
    """msc_width: "mixed" (default), "lynch_dahl" and "highland" give their own core width (tail off) through 40 mm
    iron at 3 GeV/c (NumPy and device); the option applies only with a field."""
    ps = W.PieceSet([zbox(FE, 0.0, 40.0)])
    lo, hi = box(40.0)
    n, P = 20000, 3000.0
    o, d, p = gun(n, P)
    expect = {"mixed": _mixed_core_expect(FE, 40.0, P - 25.0, 4),
              "lynch_dahl": T.lynch_dahl_theta0(FE, 40.0, P - 25.0)[0],
              "highland": eloss.highland_theta0(np.array([P - 25.0]), 40.0 / eloss.radiation_length_mm(FE))[0]}
    for u, v in (("lynch_dahl", "highland"), ("lynch_dahl", "mixed")):
        assert abs(expect[u] / expect[v] - 1) > 0.015       # the widths differ by more than the test's noise
    got = {}
    for w in (None, "mixed", "lynch_dahl", "highland"):
        r = T.step_transport(np.random.default_rng(9), column_of(ps), {FE.name: FE}, o, d, p, lo, hi,
                             field=[0, 0, 0.0], charge=-1.0, return_end=True, tail=False, msc_width=w)
        got[w] = thx(r[5])
    np.testing.assert_array_equal(got[None], got["mixed"])
    for w in ("mixed", "lynch_dahl", "highland"):
        assert np.std(got[w]) == pytest.approx(expect[w], rel=0.02), (w, np.std(got[w]), expect[w])
    with pytest.raises(ValueError):
        T.step_transport(np.random.default_rng(9), column_of(ps), {FE.name: FE}, o, d, p, lo, hi, msc_width="highland")
    with pytest.raises(ValueError):
        T.step_transport(np.random.default_rng(9), column_of(ps), {FE.name: FE}, o, d, p, lo, hi, field=[0, 0, 0.0],
                         charge=-1.0, msc_width="moliere")
    pytest.importorskip("jax")
    from hepsimkernels import transport_jax as TJ
    for w in ("mixed", "lynch_dahl", "highland"):
        g = TJ.StepTransport([zbox(FE, 0.0, 40.0)], {FE.name: FE}, lo, hi, batch_size=4096, seg_cap=16,
                             field=[0, 0, 0.0], tail=False, msc_width=w).run(o, d, p, 4, charge=-1.0, return_end=True)
        assert np.std(thx(g[5])) == pytest.approx(expect[w], rel=0.02), (w, np.std(thx(g[5])), expect[w])
    with pytest.raises(ValueError):
        TJ.StepTransport([zbox(FE, 0.0, 40.0)], {FE.name: FE}, lo, hi, msc_width="highland")


def _wvi_law(z, a_mol, p, x):
    """Geant4 11.3 G4WentzelOKandVIxSection for a muon on element (Z, A), written out independently of transport.py:
    screening chi_a^2 = 2 screenZ and formfactA at momentum p, and the single-scattering weight at 1 - cos = x."""
    alpha = 1 / 137.035999
    e2 = p * p + eloss.MMU ** 2
    ib2 = e2 / (p * p)
    a0 = eloss.ME / 0.88534
    if z == 1:
        chia2 = alpha ** 2 * a0 ** 2 / p ** 2
    else:
        chia2 = (alpha ** 2 * a0 ** 2 * (1 + np.exp(-z * z * 0.001)) * z ** (2 / 3)
                 * min(1.13 * z, 1.13 + 3.76 * z * z * ib2 * alpha ** 2) / p ** 2)
    ff = 6.937e-6 * a_mol ** 0.54 * p * p
    fb = 0.5 / ib2
    w = np.minimum((1 - x * fb + 0.5 * np.pi * alpha * z * np.sqrt(x * fb) * (2 - x)) / (1 + ff * x) ** 2
                   / (1 + x * p / (a_mol * 931.49410242)), 1.0)
    return chia2, ff, w


def test_mixed_scheme_law():
    """The mixed scheme's pieces against the Geant4 law written out: the screening angle; the core variance (the
    screened Rutherford law with the form factor integrated numerically below theta_c, the electrons below m_e/m_mu);
    the weight; the tail's mean count above an angle against the integral of 2 chi_c^2 / theta^3 x weight over a
    two-element material (element choice); and the device twins."""
    wv = T.wentzel_elements([FE, VT])
    sym_a = {26: 55.845, 6: 12.0107, 1: 1.00794}
    for p in (60.0, 300.0, 3000.0):
        pp = np.array([p])
        lnc = T.wentzel_ln_chia2(wv["z"], wv["lns"], pp)[0]
        for j, z in enumerate(wv["z"]):
            chia2, ff, _ = _wvi_law(int(z), sym_a[int(z)], p, 0.0)
            assert np.exp(lnc[j]) == pytest.approx(chia2, rel=1e-6), (z, p)
            assert wv["ff"][j] * p * p == pytest.approx(ff, rel=1e-6)
        pb2 = (p * p / np.sqrt(p * p + eloss.MMU ** 2)) ** 2
        for length, n_tail in ((10.0, 1.0), (2.0, 3.0)):
            chin = wv["kn"][FE.name] * length / pb2
            chie = wv["ke"][FE.name] * length / pb2
            var, thc = T.mixed_core_var(chin[None, :], chie[None, :], lnc[None, :], (wv["ff"] * p * p)[None, :],
                                        n_tail=n_tail)
            j = int(np.flatnonzero(wv["z"] == 26)[0])
            chia2, ff, _ = _wvi_law(26, 55.845, p, 0.0)
            s = chin[j] / n_tail
            assert thc[0] == pytest.approx(np.sqrt(s), rel=1e-12)
            lx = np.linspace(np.log(chia2 * 1e-9), np.log(s), 40001)
            x = np.exp(lx)
            integ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
            core_n = integ(x * x / (x + chia2) ** 2 * (1 + ff * x / 2) ** -2, lx)
            le = np.linspace(np.log(chia2 * 1e-9), np.log(T.ME_OVER_MMU ** 2), 40001)
            xe = np.exp(le)
            core_e = integ(xe * xe / (xe + chia2) ** 2, le)
            assert var[0] == pytest.approx(0.5 * (chin[j] * core_n + chie[j] * core_e), rel=1e-4), (p, length)
    x = np.geomspace(1e-8, 1.9, 50)
    for z, amol in ((26, 55.845), (1, 1.00794)):
        j = int(np.flatnonzero(wv["z"] == z)[0])
        for p in (60.0, 3000.0):
            np.testing.assert_allclose(T.wentzel_weight(x, float(z), wv["ff"][j] * p * p, p, wv["mass"][j]),
                                       _wvi_law(z, amol, p, x)[2], rtol=1e-12)
    # tail: mean count above theta_min per lane on vinyltoluene (C and H) at 150 MeV/c
    p = 150.0
    pb2 = (p * p / np.sqrt(p * p + eloss.MMU ** 2)) ** 2
    chin = wv["kn"][VT.name] * 30.0 / pb2
    n = 200000
    thmin = 0.05
    integ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    th = np.geomspace(thmin, T.THETA_TAIL_MAX, 20001)
    expect = 0.0
    for j, z in enumerate(wv["z"]):
        if chin[j] > 0:
            expect += chin[j] * integ(2 / th ** 3 * _wvi_law(int(z), sym_a[int(z)], p, 1 - np.cos(th))[2], th)
    ffp2 = np.broadcast_to(wv["ff"] * p * p, (n, len(wv["z"])))
    tt = T.wentzel_tail(np.random.default_rng(3), np.broadcast_to(chin, (n, len(chin))), np.full(n, thmin), wv["z"],
                        ffp2, np.full(n, p), wv["mass"])
    kept = np.count_nonzero(np.hypot(tt[:, 0], tt[:, 1]) > 0)
    assert expect * n < 0.1 * n                              # mostly zero or one scatter per lane: kept lanes ~ count
    assert abs(kept - n * (1 - np.exp(-expect))) < 5 * np.sqrt(n * expect), (kept, n * (1 - np.exp(-expect)))
    pytest.importorskip("jax")
    import jax
    from hepsimkernels import msc_jax as MJ, transport_jax as TJ
    pp = np.array([60.0, 300.0, 3000.0])
    lnc = T.wentzel_ln_chia2(wv["z"], wv["lns"], pp)
    np.testing.assert_allclose(np.asarray(TJ.wentzel_ln_chia2(wv["z"], wv["lns"], pp)), lnc, rtol=1e-12)
    pb2 = ((pp * pp / np.sqrt(pp * pp + eloss.MMU ** 2)) ** 2)[:, None]
    args = (np.outer([10.0, 3.0, 40.0], wv["kn"][FE.name]) / pb2, np.outer([10.0, 3.0, 40.0], wv["ke"][FE.name]) / pb2,
            lnc, wv["ff"][None, :] * (pp * pp)[:, None])
    for a, b in zip(TJ.mixed_core_var(*args), T.mixed_core_var(*args)):
        np.testing.assert_allclose(np.asarray(a), b, rtol=1e-12)
    keys = jax.random.split(jax.random.PRNGKey(4), n)
    gt = np.asarray(MJ.wentzel_tail(keys, np.broadcast_to(chin, (n, len(chin))), np.full(n, thmin), wv["z"], ffp2,
                                    np.full(n, p), wv["mass"]))
    kg = np.count_nonzero(np.hypot(gt[:, 0], gt[:, 1]) > 0)
    assert abs(kg - kept) < 5 * np.sqrt(kg + kept + 1), (kg, kept)


def test_mixed_scheme_is_independent_of_the_split():
    """3 GeV/c and 400 MeV/c through 40 mm iron, no field, mixed scheme with the tail: arcs of 10 mm and 2.5 mm and
    MIXED_TAIL_N 1 and 4 give the same angle distribution (68 % and 95 % half ranges); the device matches."""
    ps = W.PieceSet([zbox(FE, 0.0, 40.0)])
    lo, hi = box(40.0)
    n = 40000
    q = lambda v, c: np.subtract(*np.quantile(v, [0.5 + c / 2, 0.5 - c / 2])) / 2
    for P in (3000.0, 400.0):
        o, d, p = gun(n, P)
        runs = {}
        for name, sub, nt in (("10", 10.0, 1.0), ("2.5", 2.5, 1.0), ("nt4", 10.0, 4.0)):
            old = T.MIXED_TAIL_N
            T.MIXED_TAIL_N = nt
            try:
                r = T.step_transport(np.random.default_rng(21), column_of(ps), {FE.name: FE}, o, d, p, lo, hi,
                                     field=[0, 0, 0.0], charge=-1.0, substep=sub, return_end=True)
            finally:
                T.MIXED_TAIL_N = old
            runs[name] = np.r_[thx(r[5]), np.arctan2(r[5][:, 1], r[5][:, 2])]
        for name in ("2.5", "nt4"):
            assert q(runs[name], 0.68) == pytest.approx(q(runs["10"], 0.68), rel=0.025), (P, name)
            assert q(runs[name], 0.95) == pytest.approx(q(runs["10"], 0.95), rel=0.035), (P, name)
    pytest.importorskip("jax")
    from hepsimkernels import transport_jax as TJ
    g = TJ.StepTransport([zbox(FE, 0.0, 40.0)], {FE.name: FE}, lo, hi, batch_size=8192, seg_cap=16,
                         field=[0, 0, 0.0]).run(o, d, p, 4, charge=-1.0, return_end=True)
    gv = np.r_[thx(g[5]), np.arctan2(g[5][:, 1], g[5][:, 2])]
    assert q(gv, 0.68) == pytest.approx(q(runs["10"], 0.68), rel=0.025)
    assert q(gv, 0.95) == pytest.approx(q(runs["10"], 0.95), rel=0.035)


def test_range_step_limit():
    """Geant4's step function near the end of the range: values; the arcs of a stopping muon shrink towards the
    final range and the device's default segment buffer holds them."""
    np.testing.assert_allclose(T.range_step_limit(np.array([100.0, 1.0, 0.1, 0.05])),
                               [20.0 + 0.1 * 0.8 * (2 - 0.001), 0.2 + 0.1 * 0.8 * 1.9, 0.1, 0.1], rtol=1e-12)
    old = T.RANGE_STEP
    T.RANGE_STEP = None
    try:
        assert np.isinf(T.range_step_limit(np.array([1.0]))).all() and T.range_step_arcs(10.0) == 0
    finally:
        T.RANGE_STEP = old
    ps = W.PieceSet([zbox(FE, 0.0, 3000.0)])
    lo, hi = box(3000.0)
    o, d, p = gun(200, 300.0)
    seg, dist, pend, stopped = T.step_transport(np.random.default_rng(2), column_of(ps), {FE.name: FE}, o, d, p, lo,
                                                hi, field=[0, 1.0, 0], charge=-1.0)
    assert stopped.all()
    tr, L = np.asarray(seg[0]), np.asarray(seg[3])
    last = np.r_[tr[1:] != tr[:-1], True]
    first_arc = np.r_[True, tr[1:] != tr[:-1]]
    assert np.all(L[~last & ~first_arc] >= 0.1 - 1e-9)
    tail_len = np.array([L[np.flatnonzero(tr == k)][-6:-1] for k in range(200)])
    assert np.all(tail_len < 10.0) and np.all(np.diff(tail_len, axis=1) <= 1e-9)     # shrinking near the stop
    counts = np.bincount(tr)
    assert counts.max() <= np.ceil(T.csda_range(FE, np.array([300.0]), True)[0] * 1.2 / 10.0) + T.range_step_arcs(10.0)
    pytest.importorskip("jax")
    from hepsimkernels import transport_jax as TJ
    g = TJ.StepTransport([zbox(FE, 0.0, 3000.0)], {FE.name: FE}, lo, hi, batch_size=256,
                         field=[0, 1.0, 0]).run(o, d, p, 2, charge=-1.0)
    assert g[3].all()
    assert np.mean(g[1]) == pytest.approx(np.mean(dist), rel=0.03)


def _stretch(*spans):
    """(length, int s ds, int s^2 ds) of a material over the chord stretches spans [(s0, s1), ...]."""
    return tuple(sum((b ** k - a ** k) / k for a, b in spans) for k in (1, 2, 3))


FIRST_BOUNDARY_ROWS = (    # (chord, materials' stretches, first boundary, exact)
    (10.0, [[(0, 3)], [(3, 10)]], 3.0, True),
    (10.0, [[(0, 10)], []], np.inf, True),
    (10.0, [[(2.5, 4)], []], 2.5, True),                     # a plate inside the chord, void around it
    (10.0, [[(0, 2), (5, 7)], [(2, 5)]], 1.5, False),        # not one stretch: an early cut, then another pass
    (10.0, [[(0, 0.004)], [(0.004, 10)]], np.inf, True),     # within BOUNDARY_EPS of the start
    (10.0, [[(0, 9.996)], [(9.996, 10)]], np.inf, True),     # within BOUNDARY_EPS of the end
    (400.0, [[(0, 123.25)], [(123.25, 400)]], 123.25, True),
)


def _first_boundary_args(dtype=float):
    cl = np.array([r[0] for r in FIRST_BOUNDARY_ROWS], dtype)
    mom = np.array([[_stretch(*m) if m else (0.0, 0.0, 0.0) for m in r[1]] for r in FIRST_BOUNDARY_ROWS], dtype)
    return mom[..., 0], mom[..., 1], mom[..., 2], cl


def test_first_boundary():
    """The first material boundary along a chord from the column's moments: contiguous stretches exactly, a material
    in two stretches flagged for another pass, nothing within BOUNDARY_EPS of either end; the device twin agrees in
    float32 and float64."""
    b, exact = T.first_boundary(*_first_boundary_args())
    np.testing.assert_allclose(b, [r[2] for r in FIRST_BOUNDARY_ROWS], rtol=1e-12)
    assert list(exact) == [r[3] for r in FIRST_BOUNDARY_ROWS]
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from hepsimkernels import transport_jax as TJ
    for dt, rel in ((np.float32, 1e-5), (np.float64, 1e-12)):
        if dt is np.float64 and not jnp.zeros(1, dt).dtype == np.float64:
            continue
        args = [jnp.asarray(v, dt) for v in _first_boundary_args(dt)]
        bg, eg = TJ.first_boundary(*args, jnp.full(len(FIRST_BOUNDARY_ROWS), T.BOUNDARY_EPS, dt))
        np.testing.assert_allclose(np.asarray(bg, float), b, rtol=rel)
        assert list(np.asarray(eg)) == list(exact)


START_RANGE_ROWS = (    # (materials' stretches on a 10 mm chord [FE, VT], start range, known), ranges FE 1, VT 5
    ([[(0, 10)], []], 1.0, True),
    ([[(0, 3)], [(3, 10)]], 1.0, True),
    ([[(3, 10)], [(0, 3)]], 5.0, True),                      # starts in VT: VT's range, though FE's is shorter
    ([[(2.5, 4)], []], np.inf, False),                       # starts in the ambient: no limit
    ([[(4, 6), (8, 10)], []], 1.0, False),                   # ambient start, a material in two stretches
    ([[(0, 2), (5, 7)], [(2, 5)]], 1.0, False),              # not one stretch: the shortest of the chord's ranges
    ([[], []], np.inf, False),                               # ambient only: no limit
    ([[(0, 0.004)], [(0.004, 10)]], 5.0, True),              # a sliver within BOUNDARY_EPS of the start is left out
    ([[(9.996, 10)], []], np.inf, False),                    # as is one at the end of an ambient chord
)


def _start_range_args(dtype=float):
    mom = np.array([[_stretch(*m) if m else (0.0, 0.0, 0.0) for m in r[0]] for r in START_RANGE_ROWS], dtype)
    rng = np.tile(np.array([1.0, 5.0], dtype), (len(START_RANGE_ROWS), 1))
    eps = np.full(len(START_RANGE_ROWS), T.BOUNDARY_EPS, dtype)
    exact = T.first_boundary(mom[..., 0], mom[..., 1], mom[..., 2], np.full(len(START_RANGE_ROWS), 10.0), eps)[1]
    return mom[..., 0], mom[..., 1], rng, eps, exact


def test_start_range():
    """The range of the material where a chord starts (the RANGE_STEP arc limit): the start material's even where
    another material on the chord has a shorter range, none in the ambient, the chord's shortest where a material on it
    is not one stretch, rounding slivers left out; NumPy and the device in float32 and float64."""
    r, start = T.start_range(*_start_range_args())
    np.testing.assert_array_equal(r, [row[1] for row in START_RANGE_ROWS])
    known = start.any(axis=1)
    assert list(known) == [row[2] for row in START_RANGE_ROWS]
    pytest.importorskip("jax")
    import jax.numpy as jnp
    for dt in (np.float32, np.float64):
        if dt is np.float64 and not jnp.zeros(1, dt).dtype == np.float64:
            continue
        *args, exact = _start_range_args(dt)
        rg, sg = T.start_range(*(jnp.asarray(v, dt) for v in args), jnp.asarray(exact), jnp)
        np.testing.assert_array_equal(np.asarray(rg, float), r)
        np.testing.assert_array_equal(np.asarray(sg), start)


def _gap_case(n=64):
    """Slow muons (60 MeV/c) started in the ambient gap behind a 40 mm iron plate: in 1 T they curl back into it."""
    pieces = [zbox(FE, 0.0, 40.0)]
    lo, hi = box(1000.0)
    o, d, p = gun(n, 60.0, cone=0.2, seed=3)
    o[:, 2] = 100.0
    return W.PieceSet(pieces), pieces, lo, hi, o, d, p


def _gap_arcs(seg):
    """Path lengths of the arcs that start and end in the gap, more than 0.1 mm from the plate."""
    z0 = np.asarray(seg[1], float)[:, 2]
    z1 = z0 + np.asarray(seg[2], float)[:, 2] * np.asarray(seg[3], float)
    return np.asarray(seg[3], float)[(z0 > 40.1) & (z1 > 40.1)]


def test_range_step_limit_from_the_start_material():
    """A slow muon in the gap behind an iron plate takes full substep arcs there (the ambient sets no limit; the
    shortest range of the world's materials, iron's, would cut them below 5 mm) and still ranges out in the plate."""
    ps, pieces, lo, hi, o, d, p = _gap_case()
    assert T.range_step_limit(T.csda_range(FE, np.array([60.0]), True))[0] < 5.0
    seg, dist, pend, stopped = T.step_transport(np.random.default_rng(5), column_of(ps), {FE.name: FE}, o, d, p, lo,
                                                hi, field=[0, 1.0, 0], charge=-1.0)
    gap = _gap_arcs(seg)
    assert len(gap) > 20 * len(p) and np.mean(np.abs(gap - 10.0) < 1e-6) > 0.95
    assert stopped.mean() > 0.9
    assert np.bincount(np.asarray(seg[0])).max() < 200


def test_device_range_step_limit_from_the_start_material():
    """The device twin of test_range_step_limit_from_the_start_material: full substep arcs in the gap, the stops,
    a segment buffer of 200 is enough, and the segment count is NumPy's within 5 % (the gap's slivers at the plate
    face are left out in both)."""
    pytest.importorskip("jax")
    from hepsimkernels import transport_jax as TJ
    ps, pieces, lo, hi, o, d, p = _gap_case()
    ref = T.step_transport(np.random.default_rng(5), column_of(ps), {FE.name: FE}, o, d, p, lo, hi,
                           field=[0, 1.0, 0], charge=-1.0)
    g = TJ.StepTransport(pieces, {FE.name: FE}, lo, hi, batch_size=64, seg_cap=200, field=[0, 1.0, 0]).run(
        o, d, p, 5, charge=-1.0)
    gap = _gap_arcs(g[0])
    assert len(gap) > 20 * len(p) and np.mean(np.abs(gap - 10.0) < 1e-4) > 0.95
    assert g[3].mean() > 0.9
    assert len(g[0][0]) == pytest.approx(len(ref[0][0]), rel=0.05)


def _straddles(seg, faces, tol):
    """Arcs whose chord holds a face z strictly inside (by more than tol at both ends)."""
    z0 = np.asarray(seg[1], float)[:, 2]
    z1 = z0 + np.asarray(seg[2], float)[:, 2] * np.asarray(seg[3], float)
    lo, hi = np.minimum(z0, z1), np.maximum(z0, z1)
    return ((faces[None] > lo[:, None] + tol) & (faces[None] < hi[:, None] - tol)).any(axis=1)


def test_field_arcs_end_on_material_boundaries():
    """BOUNDARY_ARCS: no field arc straddles a material face (NumPy and device), and every face a track crosses ends
    an arc; without it 10 mm arcs straddle the faces of a 40 / 10 / 25 mm stack."""
    ps, pieces, z_end = stack(n=3)
    lo, hi = box(z_end)
    mats = {FE.name: FE, VT.name: VT}
    o, d, p = gun(300, 1500.0, cone=0.3)
    faces = np.unique([z for pc_ in pieces for z in (pc_[2][2], pc_[3][2])])
    kw = dict(field=[0, 1.0, 0], charge=-1.0)
    seg = T.step_transport(np.random.default_rng(4), column_of(ps), mats, o, d, p, lo, hi, **kw)[0]
    assert not _straddles(seg, faces, 0.02).any()
    z1 = np.asarray(seg[1])[:, 2] + np.asarray(seg[2])[:, 2] * np.asarray(seg[3])
    on = np.abs(z1[:, None] - faces[None]).min(axis=1) < 0.02
    assert on.sum() >= 0.9 * 300 * len(faces)
    old = T.BOUNDARY_ARCS
    T.BOUNDARY_ARCS = False
    try:
        seg_off = T.step_transport(np.random.default_rng(4), column_of(ps), mats, o, d, p, lo, hi, **kw)[0]
    finally:
        T.BOUNDARY_ARCS = old
    assert _straddles(seg_off, faces, 0.02).mean() > 0.2
    pytest.importorskip("jax")
    from hepsimkernels import transport_jax as TJ
    g = TJ.StepTransport(pieces, mats, lo, hi, batch_size=128, field=[0, 1.0, 0]).run(o, d, p, 4, charge=-1.0)
    assert not _straddles(g[0], faces, 0.02).any()
    assert len(g[0][0]) == pytest.approx(len(seg[0]), rel=0.05)


def test_dedx_corrections_in_the_transport(monkeypatch):
    """The G4MuBetheBlochModel corrections (mucorr) are on by default in step_transport, off by default in the
    slab_loss building block: with the fluctuations replaced by the mean (deterministic), their shift of the slab loss
    is the corrected minus the plain dE/dx (NumPy and device); off ignores the charge; the device slab_loss with them
    has the NumPy distribution."""
    n, P, L = 20000, 500.0, 40.0
    p = np.full(n, P)
    off = T.slab_loss(np.random.default_rng(1), FE, p, np.full(n, L), radiative=False, tcut=0.95)
    np.testing.assert_array_equal(off, T.slab_loss(np.random.default_rng(1), FE, p, np.full(n, L), radiative=False,
                                                   tcut=0.95, corrections=False, charge=-1.0))
    on = T.slab_loss(np.random.default_rng(2), FE, p, np.full(n, L), radiative=False, tcut=0.95, corrections=True,
                     charge=-1.0)
    pm = np.array([P - 24.0])                         # mid-slab |p|
    shift = float((eloss.dedx_restricted(FE, pm, 1e9, corrections=True, charge=-1.0)
                   - eloss.dedx_restricted(FE, pm, 1e9))[0]) * L
    with monkeypatch.context() as mp:                 # mean loss per slice: the shift without fluctuations
        mp.setattr(eloss, "sample_loss", lambda rng, mat, pp, ln, tc, mass=eloss.MMU, corrections=False, charge=None:
                   eloss.dedx_restricted(mat, pp, tc, mass, corrections, charge) * ln)
        m_off, m_on = (T.slab_loss(None, FE, p[:4], np.full(4, L), radiative=False, corrections=k, charge=-1.0)
                       for k in (False, True))
    assert shift != 0.0
    np.testing.assert_allclose(m_on - m_off, shift, rtol=0.05)
    ps = W.PieceSet([zbox(FE, 0.0, 3000.0)])
    lo, hi = box(3000.0)
    o, d, pp = gun(300, 500.0)
    run = lambda **kw: T.step_transport(np.random.default_rng(9), column_of(ps), {FE.name: FE}, o, d, pp, lo, hi,
                                        field=tms3(), charge=-1.0, **kw)
    a, b, c = run(), run(corrections=True), run(corrections=False)
    assert T.CORRECTIONS is True
    for x, y in zip(a[0] + a[1:], b[0] + b[1:]):
        np.testing.assert_array_equal(x, y)
    assert not np.array_equal(a[1], c[1])
    assert T.csda_range(FE, np.array([500.0]), True)[0] != T.csda_range(FE, np.array([500.0]), False)[0]
    jax = pytest.importorskip("jax")
    from hepsimkernels import eloss_jax as EJX, mucorr_jax as MCJ, transport_jax as TJ
    c0, pl = EJX.consts(FE), MCJ.plan(FE)
    got = np.asarray(TJ.slab_loss(jax.random.PRNGKey(6), c0, p, np.full(n, L), tcut=0.95, corr=pl, charge=-1.0))
    assert abs(got.mean() - on.mean()) < 4 * np.hypot(got.std(), on.std()) / np.sqrt(n)
    assert got.std() == pytest.approx(on.std(), rel=0.06)
    mean_only = lambda k, cc, pp, ss, tc, mean=None: EJX.dedx_restricted(cc, pp, tc) * ss if mean is None else mean
    d_off, d_on = (np.asarray(TJ.slab_loss(jax.random.PRNGKey(0), c0, p[:4], np.full(4, L), mean_only, corr=k,
                                           charge=-1.0)) for k in (None, pl))
    np.testing.assert_allclose(d_on - d_off, m_on - m_off, rtol=1e-3)
    st = TJ.StepTransport(ps, {FE.name: FE}, lo, hi, batch_size=64, field=tms3())
    assert st.corrections and st.plans[0] is not None
    st0 = TJ.StepTransport(ps, {FE.name: FE}, lo, hi, batch_size=64, field=tms3(), corrections=False)
    assert st0.plans == [None]


def test_charge_reaches_the_field_transport_loss(monkeypatch):
    """The charge-odd terms of the corrections (Barkas, Mott) reach the field transport's loss, NumPy and device: with
    the fluctuations replaced by the mean, no field (mu+ and mu- on the same line with the same scattering), no
    ambient material, no single deltas and no radiative draws, mu+ minus mu- at the exit of a 20 mm iron plate is the
    difference of the two corrected dE/dx times E/p and the plate's thickness at the mid-plate |p|."""
    n, P, L = 64, 300.0, 20.0
    ps = W.PieceSet([zbox(FE, 0.0, L)])
    lo, hi = box(L)
    o, d, p = gun(n, P)
    kw = dict(field=[0, 0, 0.0], ambient=None, delta_cut=1e9, tail=False, radiative=False)
    with monkeypatch.context() as mp:                 # mean loss per slice (the field transport passes the slice mean)
        mp.setattr(eloss, "sample_loss", lambda rng, mat, pp, ln, tc, mass=eloss.MMU, corrections=False, charge=None,
                   mean=None: eloss.dedx_restricted(mat, pp, tc, mass, corrections, charge) * ln if mean is None
                   else mean)
        end = {q: T.step_transport(np.random.default_rng(4), column_of(ps), {FE.name: FE}, o, d, p, lo, hi, charge=q,
                                   **kw)[2] for q in (-1.0, 1.0)}
        off = {q: T.step_transport(np.random.default_rng(4), column_of(ps), {FE.name: FE}, o, d, p, lo, hi, charge=q,
                                   corrections=False, **kw)[2] for q in (-1.0, 1.0)}
    np.testing.assert_array_equal(off[1.0], off[-1.0])          # without the corrections the loss is charge-even
    pm = np.array([0.5 * (P + float(np.mean(end[-1.0])))])
    dd = (eloss.dedx_restricted(FE, pm, 1e9, corrections=True, charge=1.0)
          - eloss.dedx_restricted(FE, pm, 1e9, corrections=True, charge=-1.0))
    want = -float(dd[0] * np.hypot(pm[0], eloss.MMU) / pm[0]) * L        # mu+ loses more: ends lower
    got = end[1.0] - end[-1.0]
    assert abs(want) > 1e-3
    np.testing.assert_allclose(got, want, rtol=0.02)
    pytest.importorskip("jax")
    from hepsimkernels import eloss_jax as EJX, precision as dprec, transport_jax as TJ
    mean_only = lambda k, cc, pp, ss, tc, mean=None: EJX.dedx_restricted(cc, pp, tc) * ss if mean is None else mean
    st = TJ.StepTransport([zbox(FE, 0.0, L)], {FE.name: FE}, lo, hi, batch_size=64, sampler=mean_only, **kw)
    dev = {q: np.asarray(st.run(o, d, p, 4, charge=q)[2], float) for q in (-1.0, 1.0)}
    tol = 64 * float(np.spacing(np.float32(P))) if dprec.SINGLE else 1e-9
    assert np.max(np.abs((dev[1.0] - dev[-1.0]) - got)) < 0.02 * abs(want) + tol


def test_device_slab_loss_with_a_delta_cut():
    pytest.importorskip("jax")
    import jax
    from hepsimkernels import eloss_jax as EJX, transport_jax as TJ
    n, P, L = 20000, 500.0, 40.0
    p = np.full(n, P)
    c = EJX.consts(FE)
    ref = T.slab_loss(np.random.default_rng(6), FE, p, np.full(n, L), radiative=False, tcut=0.95)
    got = np.asarray(TJ.slab_loss(jax.random.PRNGKey(6), c, p, np.full(n, L), tcut=0.95))
    assert abs(got.mean() - ref.mean()) < 4 * np.hypot(got.std(), ref.std()) / np.sqrt(n)
    assert got.std() == pytest.approx(ref.std(), rel=0.06)
    full = np.asarray(TJ.slab_loss(jax.random.PRNGKey(6), c, p, np.full(n, L)))
    np.testing.assert_array_equal(full, np.asarray(TJ.slab_loss(jax.random.PRNGKey(6), c, p, np.full(n, L),
                                                                tcut=1e9)))


@pytest.mark.parametrize("charge", [-1.0, 1.0])
def test_device_slab_loss_near_the_end_of_the_range(charge):
    """The device slab loss against NumPy where the stop depth is set: 90-250 MeV/c in iron, below and above where
    T_max falls under the 0.955 MeV delta cut, with the dE/dx corrections and the muon's charge (the field
    transport's configuration): the mean loss within 4 sigma and the width within 6 %."""
    pytest.importorskip("jax")
    import jax
    from hepsimkernels import eloss_jax as EJX, mucorr_jax as MC, transport_jax as TJ
    n, L = 40000, 2.0
    c, plan = EJX.consts(FE), MC.plan(FE)
    for P in (90.0, 150.0, 250.0):
        p = np.full(n, P)
        ref = T.slab_loss(np.random.default_rng(7), FE, p, np.full(n, L), radiative=False, tcut=0.955,
                          corrections=True, charge=charge)
        got = np.asarray(TJ.slab_loss(jax.random.PRNGKey(7), c, p, np.full(n, L), tcut=0.955, corr=plan,
                                      charge=charge), float)
        assert abs(got.mean() - ref.mean()) < 4 * np.hypot(got.std(), ref.std()) / np.sqrt(n), (P, got.mean(),
                                                                                                 ref.mean())
        assert got.std() == pytest.approx(ref.std(), rel=0.06), P


def _integrated_loss(mat, P, L, q, ns=2000):
    """Mean kinetic-energy loss [MeV] over L [mm]: the full mean dE/dx (corrections, charge q) integrated along the
    slowing muon (midpoint rule, ns slices)."""
    T0 = np.sqrt(P * P + eloss.MMU ** 2) - eloss.MMU
    tk, dx = T0, L / ns

    def dedx(t):
        return eloss.dedx_restricted(mat, np.array([np.sqrt(t * (t + 2 * eloss.MMU))]), 1e9, corrections=True,
                                     charge=q)[0]
    for _ in range(ns):
        tk -= dx * dedx(tk - 0.5 * dx * dedx(tk))
    return T0 - tk


def test_mean_loss_rule():
    """Geant4's mean rule: dE/dx x step up to LIN_LOSS_LIMIT of T, the range table of the muon's charge beyond (the
    whole T past the range); a 10 mm iron slice at 200 MeV/c then loses the integrated dE/dx, which dE/dx x step
    misses by ~0.5 %; the charge-odd terms give mu- the longer range at low energy."""
    for q in (-1.0, 1.0):
        P = np.array([200.0, 2000.0, 60.0])
        tk = np.sqrt(P ** 2 + eloss.MMU ** 2) - eloss.MMU
        dd = eloss.dedx_restricted(FE, P, 1e9, corrections=True, charge=q)
        got = T.mean_loss_rule(FE, P, np.array([10.0, 1.0, 500.0]), dd, True, q)
        assert got[0] == pytest.approx(_integrated_loss(FE, 200.0, 10.0, q), rel=2e-4)
        assert abs(dd[0] * 10.0 / got[0] - 1) > 3e-3                 # what the rule corrects
        assert dd[1] * 1.0 < T.LIN_LOSS_LIMIT * tk[1] and got[1] == dd[1] * 1.0
        assert got[2] == tk[2]                                       # 500 mm of iron is past a 60 MeV/c range
    r = {q: np.interp(5.0, *T.range_table(FE, True, q)) for q in (-1.0, None, 1.0)}
    assert r[-1.0] > r[None] > r[1.0]
    assert T.range_table(FE, False, -1.0) is T.range_table(FE, False)  # no corrections: no charge-odd terms


@pytest.mark.parametrize("mat,L,P,q", [(FE, 10.0, 150.0, -1.0), (FE, 10.0, 200.0, -1.0), (FE, 10.0, 500.0, -1.0),
                                       (VT, 10.0, 200.0, -1.0), (FE, 10.0, 150.0, 1.0), (FE, 10.0, 200.0, 1.0)])
def test_slab_loss_keeps_the_mean_by_geant4s_rule(mat, L, P, q):
    """slab_loss(range_mean=True), as the field transport calls it (the material's delta cut, the corrections, the
    muon's charge): the sampled mean within 4 sigma of the integrated dE/dx (dE/dx at the slice start misses it by
    -0.2 to -1 % at 150-200 MeV/c and +0.07 % at 500 MeV/c; only the iron cases at 150-200 MeV/c resolve that, the
    others check that the rule does no harm there)."""
    n = 100000
    cut = {FE.name: 0.954641944798, VT.name: 0.281883387323}[mat.name]
    got = T.slab_loss(np.random.default_rng(21), mat, np.full(n, P), np.full(n, L), radiative=False, tcut=cut,
                      corrections=True, charge=q, range_mean=True)
    ref = _integrated_loss(mat, P, L, q)
    assert abs(got.mean() - ref) < 4 * got.std() / np.sqrt(n), (got.mean(), ref)


def test_device_slab_loss_keeps_the_mean_by_geant4s_rule():
    """The device slab loss with the field transport's per-charge tables (charge_tables, rtab): each lane's mean
    within 4 sigma of the integrated dE/dx of its own charge (lanes of both signs in one call), in iron at 150 and
    200 MeV/c."""
    pytest.importorskip("jax")
    import jax
    from hepsimkernels import eloss_jax as EJX, mucorr_jax as MC, transport_jax as TJ
    n = 80000
    q = np.where(np.arange(n) % 2 == 0, -1.0, 1.0)
    rtab = TJ.charge_tables(FE, True)
    for P in (150.0, 200.0):
        got = np.asarray(TJ.slab_loss(jax.random.PRNGKey(22), EJX.consts(FE), np.full(n, P), np.full(n, 10.0),
                                      tcut=0.954641944798, corr=MC.plan(FE), charge=q, rtab=rtab), float)
        for s in (-1.0, 1.0):
            g = got[q == s]
            ref = _integrated_loss(FE, P, 10.0, s)
            assert abs(g.mean() - ref) < 4 * g.std() / np.sqrt(len(g)), (P, s, g.mean(), ref)



def _range_loss_exact(mat, P, L, q):
    """tk - T(R(tk) - L) from the CSDA table of charge q (range_table, corrections): the mean loss over L that
    composing the rule's range-table slices gives (the inverse of a piecewise-linear table on the same nodes)."""
    tg, rg = T.range_table(mat, True, q)
    tk = np.sqrt(np.asarray(P, float) ** 2 + eloss.MMU ** 2) - eloss.MMU
    return tk - np.interp(np.interp(tk, tg, rg) - L, rg, tg)


def test_mean_loss_rule_switches_at_the_limit():
    """The rule's switch sits at LIN_LOSS_LIMIT of T on the dE/dx it is given: just under it the mean is dE/dx x step
    exactly, just over it the range-table inversion of the muon's charge (computed here from range_table)."""
    P = np.geomspace(80.0, 3000.0, 9)
    tk = np.sqrt(P ** 2 + eloss.MMU ** 2) - eloss.MMU
    for q in (-1.0, 1.0):
        dd = eloss.dedx_restricted(FE, P, 1e9, corrections=True, charge=q)
        s0 = T.LIN_LOSS_LIMIT * tk / dd
        under = T.mean_loss_rule(FE, P, s0 * (1 - 1e-6), dd, True, q)
        np.testing.assert_array_equal(under, dd * (s0 * (1 - 1e-6)))
        over = T.mean_loss_rule(FE, P, s0 * (1 + 1e-6), dd, True, q)
        np.testing.assert_allclose(over, _range_loss_exact(FE, P, s0 * (1 + 1e-6), q), rtol=1e-12)


def test_slab_loss_composes_the_rule(monkeypatch):
    """slab_loss(range_mean=True) with the fluctuations replaced by the mean and no delta cut: the loss over the slab
    is the range-table loss of the muon's charge (tk - T(R(tk) - L)) to 1e-4, where dE/dx at each slice's start
    misses it by -0.5 to -1 % (iron, 150-200 MeV/c)."""
    mp_mean = (lambda rng, mat, pp, ln, tc, mass=eloss.MMU, corrections=False, charge=None, mean=None:
               eloss.dedx_restricted(mat, pp, tc, mass, corrections, charge) * ln if mean is None else mean)
    monkeypatch.setattr(eloss, "sample_loss", mp_mean)
    for P, L in ((150.0, 10.0), (200.0, 20.0)):
        for q in (-1.0, 1.0):
            got = T.slab_loss(np.random.default_rng(0), FE, np.full(4, P), np.full(4, L), radiative=False,
                              corrections=True, charge=q, range_mean=True)
            old = T.slab_loss(np.random.default_rng(0), FE, np.full(4, P), np.full(4, L), radiative=False,
                              corrections=True, charge=q)
            want = _range_loss_exact(FE, P, L, q)
            np.testing.assert_allclose(got, want, rtol=1e-4)
            assert np.all(np.abs(old / want - 1) > 1e-3), old / want - 1        # what the rule corrects


def _device_rule_check(single):
    """transport_jax.mean_loss_rule and the device slab_loss (rtab) against NumPy in the current device float, both
    charges in one call: the rule over 60-3000 MeV/c at 0.3-30 x the switch's step and past the range, with the
    per-charge and the charge-even tables; the slab loss with a mean-only sampler and no cut against the range-table
    loss of each lane's charge."""
    import jax
    import jax.numpy as jnp
    from hepsimkernels import eloss_jax as EJX, mucorr_jax as MC, precision as dprec, transport_jax as TJ
    assert dprec.SINGLE == single
    f = dprec.FLOAT
    rtol, srtol = (2e-4, 1e-3) if single else (1e-9, 1e-4)
    P = np.repeat(np.geomspace(60.0, 3000.0, 13), 6)
    q = np.where(np.arange(len(P)) % 2 == 0, -1.0, 1.0)
    tk = np.sqrt(P ** 2 + eloss.MMU ** 2) - eloss.MMU
    for corr in (True, False):
        dd = np.where(q < 0, eloss.dedx_restricted(FE, P, 1e9, corrections=corr, charge=-1.0),
                      eloss.dedx_restricted(FE, P, 1e9, corrections=corr, charge=1.0))
        frac = np.tile([0.3, 0.9, 1.1, 3.0, 30.0, np.nan], 13)
        step = np.where(np.isnan(frac), 1e5, np.nan_to_num(frac) * T.LIN_LOSS_LIMIT * tk / dd)
        ref = T.mean_loss_rule(FE, P, step, dd, corr, q if corr else None)
        got = np.asarray(TJ.mean_loss_rule(jnp.asarray(tk, f), jnp.asarray(step, f), jnp.asarray(dd, f),
                                           TJ.charge_tables(FE, corr), jnp.asarray(q, f)), float)
        np.testing.assert_allclose(got, ref, rtol=rtol)
        np.testing.assert_array_equal(np.isnan(frac), ref == tk)                 # past the range: the whole T
    with pytest.raises(ValueError, match="charge"):
        TJ.mean_loss_rule(jnp.asarray(tk, f), jnp.asarray(step, f), jnp.asarray(dd, f), TJ.charge_tables(FE, True))
    mean_only = lambda k, cc, pp, ss, tc, mean=None: EJX.dedx_restricted(cc, pp, tc) * ss if mean is None else mean
    for P0, L in ((150.0, 10.0), (200.0, 20.0)):
        qs = np.array([-1.0, 1.0, -1.0, 1.0])
        got = np.asarray(TJ.slab_loss(jax.random.PRNGKey(0), EJX.consts(FE), jnp.full(4, P0, f), jnp.full(4, L, f),
                                      sampler=mean_only, corr=MC.plan(FE), charge=jnp.asarray(qs, f),
                                      rtab=TJ.charge_tables(FE, True)), float)
        want = np.array([_range_loss_exact(FE, P0, L, s) for s in qs])
        np.testing.assert_allclose(got, want, rtol=srtol)


DEVICE_RULE_CHECK = r'''
import sys
sys.path.insert(0, sys.argv[1])
from hepsimkernels import precision as dprec
from test_field_step_transport import _device_rule_check
_device_rule_check(dprec.SINGLE)
print("ok")
'''


def test_device_mean_loss_rule_in_both_floats():
    """_device_rule_check in this process's device float and, in a subprocess, the other one."""
    pytest.importorskip("jax")
    from hepsimkernels import precision as dprec
    _device_rule_check(dprec.SINGLE)
    other = "float64" if dprec.SINGLE else "float32"
    env = dict(os.environ, HEPSIMK_DEVICE_FLOAT=other, PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "tests")]))
    out = subprocess.run([sys.executable, "-c", DEVICE_RULE_CHECK, str(ROOT / "tests")], env=env,
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr[-3000:]


def test_sample_loss_mean_argument():
    """eloss.sample_loss(mean=): the default mean passed explicitly gives the same draws; mean and corrections
    together (scalar or per lane) are refused."""
    p, L = np.geomspace(100.0, 3000.0, 500), np.full(500, 5.0)
    a = eloss.sample_loss(np.random.default_rng(8), FE, p, L, 1.0)
    b = eloss.sample_loss(np.random.default_rng(8), FE, p, L, 1.0, mean=eloss.dedx_restricted(FE, p, 1.0) * L)
    np.testing.assert_array_equal(a, b)
    for corr in (True, np.arange(500) % 2 == 0):
        with pytest.raises(ValueError, match="corrections or mean"):
            eloss.sample_loss(np.random.default_rng(8), FE, p, L, 1.0, corrections=corr, mean=b)

def test_new_nist_materials():
    for name, rho, I in (("G4_Fe", 7.874, 286.0), ("G4_STAINLESS-STEEL", 8.00, 282.977),
                         ("G4_PLASTIC_SC_VINYLTOLUENE", 1.032, 64.7)):
        m = M.get(name)
        assert m.rho == rho and m.I_eV == pytest.approx(I, abs=1e-3)
        assert sum(m.fractions.values()) == pytest.approx(1.0, abs=1e-12)
        assert 1.0 < eloss.dedx_restricted(m, np.array([1000.0]), 1e9)[0] / m.rho / 0.1 < 2.5   # MeV cm2/g near min.


FLOAT32_CHECK = r'''
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from hepsimkernels import precision as dprec, transport as T, transport_jax as TJ
from test_field_step_transport import tms3, _vacuum, _propagate, _stack_case, FE, VT, zbox, box, gun
from hepsimkernels import world as W
assert dprec.SINGLE
fld = tms3()
o, d, p, q, lo, hi, z_end = _vacuum(fld, n=400, seed=6)
seg, dist, pend, stopped, end, dend = TJ.StepTransport(None, {}, lo, hi, batch_size=256, field=fld,
                                                       ambient=None).run(o, d, p, 1, charge=q, return_end=True)
ref, reached = _propagate(fld, o, d, p, q, z_end)
got = np.abs(end[:, 2] - z_end) < 1e-2
assert (got == reached).mean() >= 0.99, (got == reached).mean()
both = got & reached
dr = np.linalg.norm(end[both] - ref[both], axis=1)
assert np.quantile(dr, 0.99) < 0.1, np.quantile(dr, 0.99)
pieces = [zbox(FE, 0.0, 3000.0)]
lo, hi = box(3000.0)
o, d, p = gun(800, 500.0)
seg, dist, pend, stopped = TJ.StepTransport(pieces, {FE.name: FE}, lo, hi, batch_size=256, field=fld).run(
    o, d, p, 9, charge=-1.0)
r = T.csda_range(FE, np.array([500.0]), T.CORRECTIONS)[0]
assert stopped.all() and abs(np.mean(dist - 1.0) / r - 1) < 0.03, np.mean(dist - 1.0) / r
z, k, a, b = T.lynch_dahl_elements({FE.name: FE, VT.name: VT})
pl = np.array([200.0, 500.0, 1000.0, 3000.0, 10000.0])
ke = np.outer([0.5, 4.0, 40.0, 400.0, 2000.0], k[FE.name]) + np.outer([0.0, 1.0, 0.0, 10.0, 0.0], k[VT.name])
ref = T.lynch_dahl_theta0_sq(*T.lynch_dahl_cumulants(ke, a, b, pl))
f32 = lambda v: np.asarray(v, np.float32)
got = np.asarray(TJ.lynch_dahl_theta0_sq(*TJ.lynch_dahl_cumulants(f32(ke), f32(a), f32(b), f32(pl))), float)
assert np.all(np.abs(got / ref - 1) < 1e-4), got / ref - 1
wv = T.wentzel_elements({FE.name: FE, VT.name: VT})
lnc = T.wentzel_ln_chia2(wv["z"], wv["lns"], pl)
pb2 = ((pl * pl / np.sqrt(pl * pl + T.eloss.MMU ** 2)) ** 2)[:, None]
L = np.array([0.5, 4.0, 10.0, 10.0, 40.0])[:, None]
args = (L * wv["kn"][FE.name] / pb2, L * wv["ke"][FE.name] / pb2, lnc, wv["ff"][None, :] * (pl * pl)[:, None])
ref = T.mixed_core_var(*args)
lg = np.asarray(TJ.wentzel_ln_chia2(f32(wv["z"]), f32(wv["lns"]), f32(pl)), float)
assert np.all(np.abs(lg - lnc) < 1e-4 * np.abs(lnc)), lg - lnc
got = TJ.mixed_core_var(*(f32(a) for a in args))
for g_, r_ in zip(got, ref):
    assert np.all(np.abs(np.asarray(g_, float) / r_ - 1) < 1e-4), np.asarray(g_, float) / r_ - 1
from test_field_step_transport import stack, _straddles
ps, pieces, z_end = stack(n=3)
lo, hi = box(z_end)
o, d, p = gun(300, 1500.0, cone=0.3)
faces = np.unique([z for pc_ in pieces for z in (pc_[2][2], pc_[3][2])])
g = TJ.StepTransport(pieces, {FE.name: FE, VT.name: VT}, lo, hi, batch_size=128, field=[0, 1.0, 0]).run(
    o, d, p, 4, charge=-1.0)
assert not _straddles(g[0], faces, 0.05).any(), _straddles(g[0], faces, 0.05).sum()
print("ok")
'''


def test_device_field_float32():
    pytest.importorskip("jax")
    env = dict(os.environ, HEPSIMK_DEVICE_FLOAT="float32", PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "tests")]))
    out = subprocess.run([sys.executable, "-c", FLOAT32_CHECK, str(ROOT / "tests")], env=env, capture_output=True,
                         text=True, timeout=900)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr[-3000:]
