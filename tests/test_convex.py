"""convex: pieces, separating-axis tests, prism clipping, box chords and half-space cuts (analytic cases)."""
import numpy as np
import pytest

from hepsimkernels import convex as C
from hepsimkernels import crossings as XC
from hepsimkernels import world as W

L_SHAPE = np.array([[0, 0], [4, 0], [4, 1], [1, 1], [1, 3], [0, 3]], float)   # area 6, one reflex corner


def _area(poly, tris):
    return sum(abs(C._area2(poly[list(t)])) / 2 for t in tris)


@pytest.mark.parametrize("poly", [L_SHAPE, L_SHAPE[::-1].copy()])
def test_triangulate_covers_the_polygon(poly):
    tris = C.triangulate(poly)
    assert len(tris) == len(poly) - 2
    assert _area(poly, tris) == pytest.approx(6.0)


def test_prism_pieces_are_convex_and_fill_the_extrusion():
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])           # 90 degrees about z
    pieces = C.prism_pieces("L", L_SHAPE, 2.5, [10.0, 0.0, 0.0], R)
    assert len(pieces) == 4
    vol = 0.0
    for p in pieces:
        assert p.verts.shape == (6, 3) and p.normals.shape == (4, 3)
        np.testing.assert_allclose(np.linalg.norm(p.normals, axis=1), 1.0)
        c = p.verts.mean(0)
        for n in p.normals:                    # each normal is an outward face normal: a face of >= 3 vertices at the
            pr = p.verts @ n                   # largest projection, beyond the centroid
            assert pr.max() > c @ n and (pr >= pr.max() - 1e-9).sum() >= 3
        tri = p.verts[:3] - p.verts[0]
        vol += 0.5 * np.linalg.norm(np.cross(tri[1], tri[2])) * 5.0
    assert vol == pytest.approx(6.0 * 5.0)


def test_pieceset_packing_and_take_cat():
    a = C.box_piece("A", [0.0, 0.0, 0.0], [1.0, 2.0, 3.0])
    b = C.box_piece("B", [10.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    ps = C.PieceSet.of([a, b], kind=["x", "y"])
    assert len(ps) == 2 and ps.normals.shape == (2, C.K, 3)
    np.testing.assert_allclose(ps.lo[0], [-1, -2, -3])
    np.testing.assert_allclose(ps.hi[1], [11, 1, 1])
    assert not ps.normals[0, 3:].any()                       # zero padding beyond the three box normals
    both = C.PieceSet.cat([ps.take([1]), ps.take([0])])
    assert both.volume == ["B", "A"] and both.kind == ["y", "x"]
    assert len(C.PieceSet.cat([])) == 0


def test_separation_and_sweep_of_boxes():
    ps = C.PieceSet.of([C.box_piece("P", [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])])
    gap = C.separation([[11.0, -1, -1]], [[13.0, 1, 1]], ps)                 # 10 mm apart along x
    assert gap.shape == (1, 1) and gap[0, 0] == pytest.approx(10.0)
    pen = C.separation([[0.0, -1, -1]], [[2.0, 1, 1]], ps)                   # 1 mm overlap
    assert pen[0, 0] == pytest.approx(-1.0)
    t0, t1 = C.sweep([[11.0, -1, -1]], [[13.0, 1, 1]], ps, [-1.0, 0.0, 0.0], 0.0)
    assert (t0[0, 0], t1[0, 0]) == pytest.approx((10.0, 14.0))
    t0, t1 = C.sweep([[11.0, 5, -1]], [[13.0, 7, 1]], ps, [-1.0, 0.0, 0.0], 0.5)   # passes beside it
    assert np.isnan(t0[0, 0]) and np.isnan(t1[0, 0])


def test_cut_back_moves_one_face():
    ps = C.PieceSet.of([C.box_piece("A", [0.0, 0.0, 0.0], [5.0, 1.0, 1.0]), C.box_piece("B", [0.0, 5.0, 0.0], [1.0] * 3)])
    faces = C.cut_faces(ps, [("A", 3.0, 0, 1)])
    assert faces == [("A", 3.0, 0, 1, 2.0)]
    cut = C.cut_back(ps, [("A", 3.0, 0, 1)])
    assert cut.hi[0, 0] == pytest.approx(2.0) and cut.lo[0, 0] == pytest.approx(-5.0)
    kx = int(np.argmax(ps.normals[0, :, 0]))
    assert cut.phi[0, kx] == pytest.approx(ps.phi[0, kx] - 3.0)
    np.testing.assert_array_equal(cut.hi[1], ps.hi[1])
    neg = C.cut_back(ps, [("A", 3.0, 0, -1)])            # the -x face moved back: lo 5 -> 2 from the centre
    assert C.cut_faces(ps, [("A", 3.0, 0, -1)]) == [("A", 3.0, 0, -1, 2.0)]
    assert neg.lo[0, 0] == pytest.approx(-2.0) and neg.hi[0, 0] == pytest.approx(5.0)
    with pytest.raises(ValueError):
        C.cut_back(ps, [("A", 11.0, 0, 1)])
    with pytest.raises(ValueError):
        C.cut_faces(ps, [("Z", 1.0, 0, 1)])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_clip_prisms_matches_the_inside_test(dtype):
    rng = np.random.default_rng(3)
    m = 2000
    half = np.tile(np.array([[5.0, 10.0, 50.0]], dtype), (m, 1))            # thickness 10 (u), base 20 (v)
    a = rng.uniform(-1, 1, (m, 3)).astype(dtype) * half
    b = rng.uniform(-1, 1, (m, 3)).astype(dtype) * half
    orient = rng.choice([-1, 0, 1], m)
    a2, b2, keep = C.clip_prisms(a, b, half, orient)
    assert a2.dtype == dtype and b2.dtype == dtype
    t, w = 2 * half[:, 0], 2 * half[:, 1]
    tol = 1e-3 if dtype == np.float32 else 1e-9
    tri = orient != 0
    kt = keep & tri                                         # kept prism chords: both clipped ends inside the prism
    for p in (a2[kt], b2[kt]):
        o = orient[kt].astype(float)
        inside = np.abs(p[:, 1]) <= (w[kt] / 2) * (t[kt] / 2 - o * p[:, 0]) / t[kt] + tol
        assert inside.all()
    assert keep[tri].any() and not keep[tri].all()          # some chords cross the prism, some miss it
    o = orient.astype(float)
    def inside(p):
        return np.abs(p[:, 1]) <= (w / 2) * (t / 2 - o * p[:, 0]) / t - 1e-2
    both = tri & inside(a) & inside(b)                      # chords inside the prism come back unchanged
    assert both.any() and keep[both].all()
    np.testing.assert_allclose(a2[both], a[both], atol=tol)
    np.testing.assert_allclose(b2[both], b[both], atol=tol)
    rect = orient == 0
    assert keep[rect].all()
    np.testing.assert_array_equal(a2[rect], a[rect])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_box_hits_and_framed_box_paths(dtype):
    o = np.array([[-10.0, 0.0, 0.0], [-10.0, 5.0, 0.0], [0.0, 0.0, 0.0]], dtype)
    d = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype)
    lo, hi = np.array([-1.0, -1, -1], dtype), np.array([1.0, 1, 1], dtype)
    t_in, hit = C.box_hits(o, d, lo, hi)
    assert hit.tolist() == [True, False, True]
    assert t_in[0] == pytest.approx(9.0) and t_in[2] == 0.0
    # identity frame: the same rows as crossings.crossings; a rotated frame gives the same path parameters
    center = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    halflen = np.array([[1.0, 1.0, 1.0], [0.5, 2.0, 1.0]])
    rows = C.framed_box_paths(np.eye(3)[None], np.zeros(2, int), center, halflen, o.astype(float), d.astype(float))
    ref = XC.crossings(o.astype(float), d.astype(float), center - halflen, center + halflen)[:, :4]
    np.testing.assert_allclose(rows[np.lexsort((rows[:, 1], rows[:, 0]))], ref[np.lexsort((ref[:, 1], ref[:, 0]))])
    th = 0.3
    A = np.array([[np.cos(th), np.sin(th), 0.0], [-np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]])
    rot = C.framed_box_paths(A[None], np.zeros(2, int), center @ A, halflen, o.astype(float) @ A, d.astype(float) @ A)
    np.testing.assert_allclose(rot[np.lexsort((rot[:, 1], rot[:, 0]))], ref[np.lexsort((ref[:, 1], ref[:, 0]))],
                               atol=1e-9)


def test_ray_chord_and_classify_faces():
    center, half = np.zeros(3), np.array([1.0, 2.0, 3.0])
    entry = np.array([[-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [-5.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    dirs = np.array([[2.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    dist = C.ray_chord(entry, dirs, center, half)
    assert dist[0] == pytest.approx(2.0) and dist[1] == pytest.approx(2.0 * np.sqrt(2.0))
    assert np.isnan(dist[2]) and np.isnan(dist[3])          # outside beyond tolerance; zero direction
    ex = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [1.0, 2.0, 0.0]])
    en = np.array([[-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    cls = C.classify_faces(en, ex, center, half, np.zeros(4, int))
    assert cls.tolist() == ["thickness_through", "edge_clipped", "ambiguous", "ambiguous"]


def _box(mat, lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    planes = np.array([[1, 0, 0, hi[0]], [-1, 0, 0, -lo[0]], [0, 1, 0, hi[1]], [0, -1, 0, -lo[1]],
                       [0, 0, 1, hi[2]], [0, 0, -1, -lo[2]]], float)
    return (mat, planes, lo, hi)


def test_halfspace_cut_grown_and_meets():
    pieces = [_box("Fe", [-2, -1, -1], [2, 1, 1]), _box("Al", [5, -1, -1], [6, 1, 1])]
    kept, removed = C.halfspace_cut(pieces, ["wall", "post"], {"wall": [("wall", 2.0, 0, 1, 0.0)]})
    assert [i for i, _ in kept] == [0, 1] and [i for i, _ in removed] == [0]
    k = kept[0][1]
    assert k[3][0] == 0.0 and k[2][0] == -2.0 and len(k[1]) == 7
    r = removed[0][1]
    assert r[2][0] == 0.0 and r[3][0] == 2.0 and len(r[1]) == 7
    gone, _ = C.halfspace_cut(pieces, ["wall", "post"], {"wall": [("wall", 9.0, 0, 1, -3.0)]})
    assert [i for i, _ in gone] == [1]                      # cut through: nothing of the wall is left
    ps = W.PieceSet(pieces).build_grid(250.0)
    o = np.array([[-10.0, 1.2, 0.0], [-10.0, 0.0, 0.0]])
    d = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert C.meets(ps, o, d, np.full(2, 30.0)).tolist() == [False, True]
    big = C.grown(ps, 0.5)
    assert C.meets(big, o, d, np.full(2, 30.0)).tolist() == [True, True]
    np.testing.assert_allclose(big.lo, ps.lo - 0.5)
