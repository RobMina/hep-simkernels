"""boxchord_jax: exact chords of lines through oriented boxes and the candidate boxes of a line.

Checked against the existing slab and chord code (world_jax.slab for axis-aligned boxes; csg_jax.chord_intervals with
traced box parameters, PR #50, for rotated boxes and clipped segments), gradients against central finite differences
(hepsimlib.testing.gradcheck: rtol 1e-6 in float64, 1e-2 in float32) at pairs away from edges, corners and grazing
incidence, reverse mode against forward mode, finite zero derivatives for parallel and missing lines, float32 against
float64, and the candidate set against a brute-force scan under moves within the margin.
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp                                                    # noqa: E402

from hepsimlib.testing import gradcheck as GC                              # noqa: E402

from hepsimkernels import boxchord_jax as BC, csg_jax, world_jax           # noqa: E402

jax.config.update("jax_enable_x64", True)

DTYPES = [pytest.param(np.float64, id="float64"), pytest.param(np.float32, id="float32")]
NORMALS = np.array([[-1.0, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]])


def _rot(w):
    """Rotation matrix exp([w]x) (NumPy, float64)."""
    w = np.asarray(w, float)
    t = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if t < 1e-12:
        return np.eye(3) + K
    return np.eye(3) + np.sin(t) / t * K + (1 - np.cos(t)) / t ** 2 * K @ K


def _boxes(rng, n, spread=300.0, tilt=0.3):
    centre = rng.uniform(-spread, spread, (n, 3))
    axes = np.stack([_rot(rng.normal(0, tilt, 3)) for _ in range(n)])
    half = rng.uniform([5, 10, 40], [15, 30, 400], (n, 3))
    return centre, axes, half


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def test_axis_aligned_boxes_match_world_slab():
    rng = np.random.default_rng(1)
    nb, nl = 40, 300
    centre, _, half = _boxes(rng, nb)
    axes = np.broadcast_to(np.eye(3), (nb, 3, 3))
    o = rng.uniform(-400, 400, (nl, 3))
    u = _unit(rng.normal(size=(nl, 3)))
    c = BC.box_chords(o[:, None], u[:, None], centre[None], axes[None], half[None])
    ti, to = world_jax.slab(jnp.asarray(o), jnp.asarray(u), jnp.asarray(centre - half), jnp.asarray(centre + half))
    ti, to = np.asarray(ti), np.asarray(to)
    hit = to > ti
    assert hit.sum() > 50
    np.testing.assert_array_equal(np.asarray(c.hit), hit)
    np.testing.assert_allclose(np.asarray(c.lam_in)[hit], ti[hit], rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(np.asarray(c.lam_out)[hit], to[hit], rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(np.asarray(c.length)[hit], (to - ti)[hit], rtol=1e-12, atol=1e-9)
    assert np.all(np.asarray(c.length)[~hit] == 0)


def _csg_length(o, d, centre, axes, half):
    """Chord length of the segments o + s d, s in [0, 1], through one oriented box each, by csg_jax.chord_intervals
    with traced box parameters (normals in the box frame, offsets the half-widths)."""
    ol = np.einsum("nij,nj->ni", axes, o - centre)
    dl = np.einsum("nij,nj->ni", axes, d)
    out = []
    for i in range(len(o)):
        offs = jnp.asarray(np.repeat(half[i], 2))
        cs, nxt, valid, inside = csg_jax.chord_intervals(None, jnp.asarray(ol[i:i + 1]), jnp.asarray(dl[i:i + 1]),
                                                         box=(NORMALS, offs))
        seg = jnp.where(valid & inside, nxt - cs, 0.0).sum()
        out.append(float(seg) * np.linalg.norm(d[i]))
    return np.array(out)


def test_rotated_boxes_and_clipped_segments_match_csg_chord_intervals():
    rng = np.random.default_rng(2)
    n = 400
    centre, axes, half = _boxes(rng, n, spread=0.0)
    # segments around each box: some cross it, some start or end inside it, some miss
    o = np.einsum("nji,nj->ni", axes, rng.uniform(-1.3, 1.3, (n, 3)) * half)   # near each box, in its frame
    d = _unit(rng.normal(size=(n, 3))) * rng.uniform(5, 800, (n, 1))
    c = BC.box_chords(o, d, centre, axes, half, lam_lo=0.0, lam_hi=1.0)
    ref = _csg_length(o, d, centre, axes, half)
    hit = np.asarray(c.hit)
    assert hit.sum() > 50 and (~hit).sum() > 5
    assert np.sum((np.asarray(c.face_in) == -1) & hit) > 5        # segments starting inside a box
    np.testing.assert_allclose(np.asarray(c.length), ref, rtol=1e-10, atol=1e-8)
    # entry and exit points: on the line, in the box frame; on their face exactly
    for lam, loc, face in ((c.lam_in, c.local_in, c.face_in), (c.lam_out, c.local_out, c.face_out)):
        lam, loc, face = np.asarray(lam), np.asarray(loc), np.asarray(face)
        world = centre + np.einsum("nji,nj->ni", axes, loc)
        np.testing.assert_allclose(world[hit], (o + lam[:, None] * d)[hit], rtol=1e-10, atol=1e-8)
        f = hit & (face >= 0)
        k, plus = face[f] // 2, face[f] % 2
        np.testing.assert_array_equal(loc[f][np.arange(f.sum()), k],
                                      np.where(plus == 1, 1.0, -1.0) * half[f][np.arange(f.sum()), k])
        assert np.all(np.abs(loc[hit]) <= half[hit] * (1 + 1e-12) + 1e-9)


def _smooth_pairs(rng, n, margin=2.0):
    """(o, u, centre, axes, half) of n line-box pairs whose entry and exit points lie at least margin from every edge of
    their faces, and whose direction is not near any face plane (no kink within finite-difference reach)."""
    out = []
    while len(out) < n:
        centre, axes, half = (x[0] for x in _boxes(rng, 1, spread=50.0, tilt=0.2))
        inner = rng.uniform(-0.6, 0.6, 3) * half
        u = _unit(rng.normal(size=3))
        o = centre + axes.T @ inner - rng.uniform(100, 500) * u
        c = BC.box_chords(o, u, centre, axes, half)
        if not bool(c.hit):
            continue
        b = axes @ u
        if np.min(np.abs(b)) < 0.05:
            continue
        ok = True
        for loc, face in ((np.asarray(c.local_in), int(c.face_in)), (np.asarray(c.local_out), int(c.face_out))):
            others = [j for j in range(3) if j != face // 2]
            ok &= all(abs(loc[j]) <= half[j] - margin for j in others)
        if ok:
            out.append((o, u, centre, axes, half))
    return [np.stack(x) for x in zip(*out)]


def _expm_skew(w):
    """exp([w]x) for a traced w [3] (jax.scipy.linalg.expm)."""
    from jax.scipy.linalg import expm
    zero = jnp.zeros((), w.dtype)
    K = jnp.stack([jnp.stack([zero, -w[2], w[1]]), jnp.stack([w[2], zero, -w[0]]), jnp.stack([-w[1], w[0], zero])])
    return expm(K)


def _perturbed(pairs, dt, clip=None):
    """F(x) [n * 15 outputs] of x [15] = (d o, d u, d centre, rotation w, d half) applied to every pair, or x [17] with
    (d lam_lo, d lam_hi) when ``clip`` = (lam_lo, lam_hi) [n] is given. Direction and rotation are in milliradians, so
    that a float32 finite-difference step (~5e-3) moves the entry and exit points by microns, far less than their
    distance to any kink, rather than millimetres."""
    o, u, centre, axes, half = (jnp.asarray(v, dt) for v in pairs)

    def F(x):
        R = _expm_skew(x[9:12] * 1e-3)
        kw = {} if clip is None else dict(lam_lo=jnp.asarray(clip[0], dt) + x[15],
                                          lam_hi=jnp.asarray(clip[1], dt) + x[16])
        c = BC.box_chords(o + x[0:3], u + x[3:6] * 1e-3, centre + x[6:9], jnp.einsum("nij,jk->nik", axes, R.T),
                          half + x[12:15], **kw)
        return jnp.concatenate([c.lam_in, c.lam_out, c.length, c.local_in.ravel(), c.local_out.ravel()])
    return F


@pytest.mark.parametrize("dtype", DTYPES)
def test_gradients_match_finite_differences(dtype, capsys):
    pairs = _smooth_pairs(np.random.default_rng(3), 6)
    F = jax.jit(_perturbed(pairs, dtype))
    x = np.zeros(15, dtype)
    out = F(jnp.asarray(x))
    assert out.dtype == np.dtype(dtype)
    rep = GC.check_jacobian(F, x)
    with capsys.disabled():
        print(f"\n[gradcheck] box_chords [{np.dtype(dtype).name}] max relative error {rep.max_rel_error:.3g}")
    rep.assert_ok()


@pytest.mark.parametrize("dtype", DTYPES)
def test_gradients_of_clipped_segments_match_finite_differences(dtype):
    """Segments that start and end inside their box (both ends clipped, faces -1, points not snapped): derivatives in
    the line, the box and the clip parameters."""
    pairs = _smooth_pairs(np.random.default_rng(7), 6)
    o, u, centre, axes, half = pairs
    c = BC.box_chords(o, u, centre, axes, half)
    lin, lout = np.asarray(c.lam_in), np.asarray(c.lam_out)
    clip = (lin + 0.3 * (lout - lin), lout - 0.3 * (lout - lin))
    F = jax.jit(_perturbed(pairs, dtype, clip))
    cc = BC.box_chords(o, u, centre, axes, half, lam_lo=clip[0], lam_hi=clip[1])
    assert np.all(np.asarray(cc.face_in) == -1) and np.all(np.asarray(cc.face_out) == -1)
    np.testing.assert_allclose(np.asarray(cc.length), 0.4 * (lout - lin), rtol=1e-12)
    x = np.zeros(17, dtype)
    assert F(jnp.asarray(x)).dtype == np.dtype(dtype)
    GC.check_jacobian(F, x).assert_ok()


def test_reverse_mode_equals_forward_mode():
    pairs = _smooth_pairs(np.random.default_rng(4), 6)
    F = _perturbed(pairs, np.float64)
    x = jnp.zeros(15)
    jf, jr = np.asarray(jax.jacfwd(F)(x)), np.asarray(jax.jacrev(F)(x))
    np.testing.assert_allclose(jr, jf, rtol=1e-10, atol=1e-10 * np.abs(jf).max())


@pytest.mark.parametrize("dtype", DTYPES)
def test_parallel_and_missing_lines_have_finite_derivatives(dtype):
    """A line along a box axis (two local direction components exactly 0) through the box, the same line clipped to a
    segment inside the box, and a line beside the box: finite derivatives in every input (line, box centre,
    half-widths, direction, box rotation) in both modes, and the known derivatives of the length."""
    centre, axes, half = np.zeros(3), np.eye(3), np.array([10.0, 25.0, 300.0])
    o_hit = np.array([3.0, 100.0, 50.0])          # vertical line through the box
    o_miss = np.array([30.0, 100.0, 50.0])        # vertical line beside it
    u = np.array([0.0, -1.0, 0.0])

    def F(x, o, clip):
        R = _expm_skew(x[12:15])
        kw = {} if clip is None else dict(lam_lo=clip[0], lam_hi=clip[1])
        c = BC.box_chords(jnp.asarray(o, dtype) + x[:3], jnp.asarray(u, dtype) + x[9:12],
                          jnp.asarray(centre, dtype) + x[3:6], jnp.asarray(axes, dtype) @ R.T,
                          jnp.asarray(half, dtype) + x[6:9], **kw)
        return jnp.concatenate([c.length[None], c.lam_in[None], c.lam_out[None], c.local_in, c.local_out])

    # length = (lam_out - lam_in) |u|: through the box 2 h_y |u| / |u_y| (d/dh_y = 2, d/du_y = 0 at u_y = -1); clipped
    # to lam in [90, 110], 20 |u| (d/du_y = -20); beside the box 0. Tilts change it only at second order.
    cases = ((o_hit, None, 50.0, np.r_[0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]),
             (o_hit, (90.0, 110.0), 20.0, np.r_[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -20, 0, 0, 0, 0]),
             (o_miss, None, 0.0, np.zeros(15)))
    tol = 1e-12 if dtype is np.float64 else 1e-5
    for o, clip, want, g_want in cases:
        x = jnp.zeros(15, dtype)
        v = F(x, o, clip)
        assert v.dtype == np.dtype(dtype) and float(v[0]) == want
        for J in (jax.jacfwd(F)(x, o, clip), jax.jacrev(F)(x, o, clip)):
            J = np.asarray(J)
            assert np.all(np.isfinite(J))
            np.testing.assert_allclose(J[0], g_want, atol=tol)


def test_float32_matches_float64():
    pairs = _smooth_pairs(np.random.default_rng(5), 20)
    o, u, centre, axes, half = pairs
    rel = o - centre                       # positions relative to the box: the float32 usage of the module docstring
    c64 = BC.box_chords(rel, u, np.zeros(3), axes, half)
    c32 = BC.box_chords(*(np.asarray(v, np.float32) for v in (rel, u, np.zeros(3), axes, half)))
    assert c32.length.dtype == np.float32
    np.testing.assert_array_equal(np.asarray(c32.hit), np.asarray(c64.hit))
    np.testing.assert_array_equal(np.asarray(c32.face_in), np.asarray(c64.face_in))
    np.testing.assert_array_equal(np.asarray(c32.face_out), np.asarray(c64.face_out))
    np.testing.assert_allclose(np.asarray(c32.length), np.asarray(c64.length), rtol=2e-5, atol=1e-4)
    for f in ("lam_in", "lam_out"):
        np.testing.assert_allclose(np.asarray(getattr(c32, f)), np.asarray(getattr(c64, f)), rtol=2e-5, atol=1e-3)
    for f in ("local_in", "local_out"):
        np.testing.assert_allclose(np.asarray(getattr(c32, f)), np.asarray(getattr(c64, f)), atol=1e-3)


def _brute_candidates(o, u, lo, hi):
    ti, to = world_jax.slab(jnp.asarray(o), jnp.asarray(u), jnp.asarray(lo), jnp.asarray(hi))
    ti, to = np.asarray(ti), np.asarray(to)
    return to >= ti


def test_candidates_cover_every_box_a_moved_line_crosses():
    rng = np.random.default_rng(6)
    nb, nl, margin = 60, 400, 3.0
    centre, axes, half = _boxes(rng, nb, spread=400.0, tilt=0.1)
    o = rng.uniform(-500, 500, (nl, 3))
    u = _unit(rng.normal(size=(nl, 3)))
    lo, hi = BC.aabb(jnp.asarray(centre), jnp.asarray(axes), jnp.asarray(half), margin)
    cand = BC.candidates(o, u, lo, hi, capacity=nb)
    want = _brute_candidates(o, u, np.asarray(lo), np.asarray(hi))
    got = np.zeros((nl, nb), bool)
    rows = np.repeat(np.arange(nl), nb)
    got[rows[np.asarray(cand.valid).ravel()], np.asarray(cand.box).ravel()[np.asarray(cand.valid).ravel()]] = True
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(np.asarray(cand.count), want.sum(1))
    assert not np.any(np.asarray(cand.overflow))
    # every box crossed after a move within the margin (translation + rotation about the box centre) is a candidate
    for _ in range(5):
        w = rng.normal(0, 1, (nb, 3))
        w *= (0.5 * margin / np.linalg.norm(half, axis=1))[:, None] / np.linalg.norm(w, axis=1, keepdims=True)
        moved_axes = np.einsum("nij,njk->nik", axes, np.stack([_rot(x).T for x in w]))
        t = _unit(rng.normal(size=(nb, 3))) * rng.uniform(0, 0.5 * margin, (nb, 1))
        c = BC.box_chords(o[:, None], u[:, None], (centre + t)[None], moved_axes[None], half[None])
        moved_hit = np.asarray(c.hit)
        assert moved_hit.sum() > 20
        assert np.all(got | ~moved_hit)
    # the margin itself: lines parallel to a face of an axis-aligned box, 1 mm outside it (inside the 3 mm margin),
    # cross the box once it moves 2 mm towards them; they are candidates with the margin and not without it
    c0, a0, h0 = np.zeros((1, 3)), np.eye(3)[None], np.array([[10.0, 25.0, 300.0]])
    ol = np.array([[11.0, 0.0, 0.0], [0.0, -26.0, 0.0], [-11.0, 5.0, 0.0]])
    ul = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    shift = np.array([[2.0, 0, 0], [0, -2.0, 0], [-2.0, 0, 0]])
    for m, want_c in ((margin, True), (0.0, False)):
        cl = BC.candidates(ol, ul, *BC.aabb(jnp.asarray(c0), jnp.asarray(a0), jnp.asarray(h0), m), capacity=1)
        np.testing.assert_array_equal(np.asarray(cl.valid)[:, 0], want_c)
    for i in range(3):
        assert not bool(BC.box_chords(ol[i], ul[i], c0[0], a0[0], h0[0]).hit)
        assert bool(BC.box_chords(ol[i], ul[i], c0[0] + shift[i], a0[0], h0[0]).hit)
    # capacity: the overflow flag
    small = BC.candidates(o, u, lo, hi, capacity=1)
    np.testing.assert_array_equal(np.asarray(small.overflow), want.sum(1) > 1)
    # entries in ascending order
    ti = np.asarray(world_jax.slab(jnp.asarray(o), jnp.asarray(u), lo, hi)[0])
    tsel = np.take_along_axis(ti, np.asarray(cand.box), 1)
    v = np.asarray(cand.valid)
    assert np.all(np.diff(np.where(v, tsel, np.inf), axis=1)[v[:, 1:]] >= 0)
