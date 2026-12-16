"""csg_jax.DeviceNestedNavigator box parameters: box half-widths and centres as (traced) arrays.

The parameters as read give the navigator's own results; changed parameters give the results of the nest rebuilt
with those dimensions from GDML; jax gradients of column lengths and boundary distances with respect to them equal
central finite differences on the lanes where the function is linear over +-h (lengths and distances are piecewise
linear in the dimensions). Each check runs in float64 and in float32 (the kernels compute in the positions' dtype).
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp                                                    # noqa: E402

import test_csg_nested as T                                                # noqa: E402
from hepsimkernels import csg, csg_jax                                     # noqa: E402

DTYPES = [np.float64, np.float32]


@pytest.fixture(scope="module")
def nest(tmp_path_factory):
    nav = csg.NestedNavigator.from_gdml(T.write(tmp_path_factory.mktemp("box") / "n.gdml"), ("Hall",))
    return nav, csg_jax.DeviceNestedNavigator(nav)


def rows(nav, dn):
    """{volume name: row in box_params()}."""
    return {nav.volumes[i][5]: j for j, i in enumerate(dn.box_volumes)}


def chords(n, seed):
    """Chords over the cryostat nest (short ones near the daughters, long ones through the walls) and the floor."""
    rng = np.random.default_rng(seed)
    a, b = T.random_chords(n // 2, seed, scale=300.0)
    o = T.CRYO_C + rng.uniform(-1100, 1100, (n - n // 2, 3)) * [1, 1, 1.4]
    o[: len(o) // 4, 1] = rng.uniform(-3900, -3000, len(o) // 4)                       # some through the floor
    d = T.unit(rng.normal(size=o.shape)) * rng.uniform(100, 3000, len(o))[:, None]
    return np.r_[a, o], np.r_[b - a, d]


def test_box_volumes_and_params(nest):
    nav, dn = nest
    assert sorted(rows(nav, dn)) == sorted(["Cryo", "Gap", "Cage", "Argon", "Cell", "Seed", "Crate", "Floor"])
    p = dn.box_params()
    r = rows(nav, dn)
    np.testing.assert_array_equal(p["half"][r["Argon"]], [920, 920, 1420])
    np.testing.assert_array_equal(p["t"][r["Seed"]], T.CRYO_C + [-300 + 20, -400, 800])
    np.testing.assert_array_equal(p["t"][r["Crate"]], [0, 50, 2800])
    with pytest.raises(ValueError, match="box params"):
        dn.locate(np.zeros((2, 3)), params={"half": p["half"][:-1], "t": p["t"][:-1]})


@pytest.mark.parametrize("dt", DTYPES)
def test_params_as_read_give_the_navigators_results(nest, dt):
    nav, dn = nest
    p = dn.box_params()
    a, delta = (v.astype(dt) for v in chords(3000, 1))
    u = T.unit(delta.astype(float)).astype(dt)
    tol = dict(rtol=0, atol=8 * np.finfo(dt).eps * 4000)          # a few ulps (XLA may fold constants and inputs apart)
    with_p = jax.jit(lambda q: (dn.locate(a, params=q), dn.columns_d(a, delta, params=q),
                                *dn.next_boundary(a, u, 500.0, params=q),
                                *dn.column_moments(a, u, jnp.linalg.norm(delta, axis=1), params=q)))(p)
    without = jax.jit(lambda: (dn.locate(a), dn.columns_d(a, delta), *dn.next_boundary(a, u, 500.0),
                               *dn.column_moments(a, u, jnp.linalg.norm(delta, axis=1))))()
    np.testing.assert_array_equal(with_p[0], without[0])
    np.testing.assert_array_equal(with_p[2], without[2])
    for x, y, scale in zip(with_p, without, (1, 1, 1, 1, 1, 3000, 3000 ** 2)):
        assert x.dtype == dt or x.dtype == np.int64
        np.testing.assert_allclose(np.asarray(x, float), np.asarray(y, float), rtol=tol["rtol"],
                                   atol=tol["atol"] * scale)


def changed(dn, r):
    """Box params with the argon resized, the seed moved and the floor thinned and moved (no overlaps), and the same
    nest as GDML."""
    p = {k: v.copy() for k, v in dn.box_params().items()}
    p["half"][r["Argon"]] = [925, 915, 1420]
    p["t"][r["Seed"]] += [5, 3, 0]
    p["half"][r["Floor"]][1] = 290
    p["t"][r["Floor"]][1] = -3490
    nest = []
    for e in T.NEST:
        name, mat, shape, pos, rot, mother = e
        if name == "Argon":
            shape = ("box", 925, 915, 1420)
        elif name == "Seed":
            pos = (25, 3, 0)
        elif name == "Floor":
            shape, pos = ("box", 3900, 290, 3900), (0, -3490, 0)
        nest.append((name, mat, shape, pos, rot, mother))
    return p, nest


@pytest.mark.parametrize("dt", DTYPES)
def test_changed_params_equal_the_rebuilt_nest(nest, dt, tmp_path):
    nav, dn = nest
    p, nest2 = changed(dn, rows(nav, dn))
    nav2 = csg.NestedNavigator.from_gdml(T.write(tmp_path / "changed.gdml", nest2), ("Hall",))
    dn2 = csg_jax.DeviceNestedNavigator(nav2)
    assert dn2.labels == dn.labels and dn2.names == dn.names
    a, delta = (v.astype(dt) for v in chords(4000, 2))
    u = T.unit(delta.astype(float)).astype(dt)
    eps = np.finfo(dt).eps
    np.testing.assert_array_equal(dn.locate(a, params=p), dn2.locate(a))
    np.testing.assert_allclose(dn.columns_d(a, delta, params=p), dn2.columns_d(a, delta), rtol=0,
                               atol=16 * eps * 4000)
    lab, dist = dn.next_boundary(a, u, 800.0, params=p)
    lab2, dist2 = dn2.next_boundary(a, u, 800.0)
    np.testing.assert_array_equal(lab, lab2)
    np.testing.assert_allclose(dist, dist2, rtol=0, atol=16 * eps * 4000)
    # and the change shows: the argon's length differs from the nest as read on some chords
    k = dn.names.index("LAr")
    assert np.mean(np.abs(np.asarray(dn.columns_d(a, delta, params=p) - dn.columns_d(a, delta))[:, k]) > 1) > 0.01


# (volume, "half" | "t", axis) parameters the gradients are taken with respect to
PARAMS = [("Argon", "half", 0), ("Cage", "half", 2), ("Cryo", "half", 1), ("Cell", "t", 1), ("Floor", "t", 1),
          ("Cell", "half", 0)]
# h [mm]; lin: |f(h) + f(-h) - 2 f(0)| below it makes a lane linear over +-h (a kink of slope change s shows as h s);
# the tolerances cover the rounding of lengths of ~3 m over 2 h
FD = {np.float64: dict(h=1e-3, lin=1e-8, atol=1e-6, rtol=1e-6), np.float32: dict(h=0.5, lin=2e-3, atol=1e-2, rtol=1e-3)}


def _shifted(p, j, key, k, e):
    return {kk: (v.at[j, k].add(e) if kk == key else v) for kk, v in p.items()}


def _fd_check(f, p, j, key, k, fd):
    """jax.jacfwd of f (params -> [N, ...]) in the scalar shift of params[key][j, k], against central differences on
    the lanes linear over +-h; returns (the fraction of linear lanes, the number with a non-zero derivative)."""
    g = jax.jacfwd(lambda e: f(_shifted(p, j, key, k, e)))(jnp.zeros((), p["half"].dtype))
    h = fd["h"]
    fp, f0, fm = (np.asarray(f(_shifted(p, j, key, k, e)), float) for e in (h, 0.0, -h))
    lin = np.abs(fp + fm - 2 * f0) <= fd["lin"]
    lane = np.all(lin.reshape(len(lin), -1), axis=1)
    fdg = (fp - fm) / (2 * h)
    g = np.asarray(g, float)
    np.testing.assert_allclose(g[lane], fdg[lane], rtol=fd["rtol"], atol=fd["atol"])
    return lane.mean(), int(np.sum(np.any(np.abs(g[lane].reshape(lane.sum(), -1)) > 0.1, axis=1)))


@pytest.mark.parametrize("dt", DTYPES)
@pytest.mark.parametrize("name,key,k", PARAMS)
def test_column_gradients_equal_finite_differences(nest, dt, name, key, k):
    nav, dn = nest
    j = rows(nav, dn)[name]
    p = {kk: jnp.asarray(v, dt) for kk, v in dn.box_params().items()}
    a, delta = (jnp.asarray(v, dt) for v in chords(3000, 3))
    f = jax.jit(lambda q: dn.columns_d(a, delta, params=q))
    linear, moving = _fd_check(f, p, j, key, k, FD[dt])
    assert linear > 0.9 and moving >= 5, (linear, moving)        # most lanes linear over +-h, the gradient not idle
    # and the moments (StepTransport's column): polynomial in the parameters, so lanes where they curve over +-h
    # (steep crossings) count as not linear and are left out
    length = jnp.linalg.norm(delta, axis=1)
    u = delta / length[:, None]
    scale = jnp.array([1.0, 3e3, 1e7], dt)                     # each moment of order 1e3 at chords of ~3 m
    m = jax.jit(lambda q: jnp.stack(dn.column_moments(a, u, length, params=q), axis=-1) / scale)
    linear, moving = _fd_check(m, p, j, key, k, FD[dt])
    assert linear > 0.9 and moving >= 5, (linear, moving)


@pytest.mark.parametrize("dt", DTYPES)
@pytest.mark.parametrize("name,key,k", PARAMS)
def test_boundary_distance_gradients_equal_finite_differences(nest, dt, name, key, k):
    nav, dn = nest
    j = rows(nav, dn)[name]
    p = {kk: jnp.asarray(v, dt) for kk, v in dn.box_params().items()}
    a, delta = chords(6000, 4)                                  # more lanes: few points sit by the small boxes
    a, u = jnp.asarray(a, dt), jnp.asarray(T.unit(delta), dt)
    f = jax.jit(lambda q: dn.next_boundary(a, u, 3000.0, params=q)[1])
    labels = [np.asarray(dn.next_boundary(a, u, 3000.0, params=_shifted(p, j, key, k, e))[0])
              for e in (-FD[dt]["h"], FD[dt]["h"])]
    linear, moving = _fd_check(f, p, j, key, k, FD[dt])
    assert linear > 0.9 and moving >= 5, (linear, moving)
    assert np.mean(labels[0] == labels[1]) > 0.99


def test_gradient_is_device_only(nest):
    from hepsimkernels.device import audit
    nav, dn = nest
    p = {kk: jnp.asarray(v) for kk, v in dn.box_params().items()}
    a, delta = (jnp.asarray(v) for v in chords(256, 5))
    u = delta / jnp.linalg.norm(delta, axis=1)[:, None]

    def loss(q):
        return jnp.sum(dn.columns_d(a, delta, params=q)) + jnp.sum(dn.next_boundary(a, u, 500.0, params=q)[1])

    audit.check_device_only(jax.make_jaxpr(jax.grad(loss))(p))
    g = jax.grad(loss)(p)
    assert np.all(np.isfinite(np.asarray(g["half"]))) and np.all(np.isfinite(np.asarray(g["t"])))
    assert np.any(np.asarray(g["half"]) != 0) and np.any(np.asarray(g["t"]) != 0)


# a rotated detector box holding a cage flush with it on every face, argon in the cage and a rotated iron slab in
# the argon (a rotated box inside a rotated box)
DET_C = np.array([100.0, -50.0, 30.0])
FLUSH = [
    ("Hall", "G4_Galactic", ("box", 4000, 4000, 4000), (0, 0, 0), None, None),
    ("Det", "G10", ("box", 600, 500, 700), tuple(DET_C), (0, 0, 30), "Hall"),
    ("Cage", "Alu", ("box", 600, 500, 700), (0, 0, 0), None, "Det"),
    ("Argon", "LAr", ("box", 560, 460, 660), (10, 0, 0), None, "Cage"),
    ("Slab", "Iron", ("box", 100, 20, 300), (0, -200, 0), (0, 20, 0), "Argon"),
]
FLUSH_PARAMS = [("Argon", "half", 1), ("Slab", "half", 1), ("Slab", "t", 0)]
# parameters of the flush pair: any change of them is a kink on the chords crossing the flush faces
FLUSH_KINKS = [("Cage", "half", 0), ("Cage", "half", 2), ("Det", "half", 1), ("Det", "t", 2)]


def _resized(nest, halves):
    return [(n, m, ("box", *halves[n]) if n in halves else s, p, r, mo) for n, m, s, p, r, mo in nest]


@pytest.fixture(scope="module")
def flush(tmp_path_factory):
    nav = csg.NestedNavigator.from_gdml(T.write(tmp_path_factory.mktemp("flush") / "f.gdml", FLUSH), ("Hall",))
    return nav, csg_jax.DeviceNestedNavigator(nav)


def flush_chords(n, seed, axis_aligned=False):
    """Chords from points over the detector box and 100 mm around it: random directions, or along +-x, +-y, +-z."""
    rng = np.random.default_rng(seed)
    a = DET_C + rng.uniform(-900, 900, (n, 3))
    if axis_aligned:
        u = np.zeros((n, 3))
        u[np.arange(n), rng.integers(0, 3, n)] = rng.choice([-1.0, 1.0], n)
    else:
        u = T.unit(rng.normal(size=(n, 3)))
    return a, u * rng.uniform(50, 2500, n)[:, None]


@pytest.mark.parametrize("dt", DTYPES)
@pytest.mark.parametrize("axis_aligned", [False, True])
def test_rotated_and_flush_boxes(flush, tmp_path, dt, axis_aligned):
    """Rotated boxes (global centres), a cage flush with its mother on every face, random and axis-aligned
    directions: the params as read give the host navigator's columns and the device navigator's results, and
    resized boxes give the nest rebuilt from GDML."""
    nav, dn = flush
    r = rows(nav, dn)
    a, delta = flush_chords(3000, 21, axis_aligned)
    a32, d32 = a.astype(dt), delta.astype(dt)
    u32 = T.unit(d32.astype(float)).astype(dt)
    eps = np.finfo(dt).eps
    p = dn.box_params()
    host = nav.columns(a32.astype(float), (a32 + d32).astype(float))
    got = np.asarray(dn.columns_d(a32, d32, params=p), float)
    for i, m in enumerate(dn.names):
        np.testing.assert_allclose(got[:, i], host[m], rtol=0, atol=64 * eps * 3000, err_msg=m)
    np.testing.assert_array_equal(dn.locate(a32, params=p), dn.locate(a32))
    lab, dist = dn.next_boundary(a32, u32, 800.0, params=p)
    lab0, dist0 = dn.next_boundary(a32, u32, 800.0)
    np.testing.assert_array_equal(lab, lab0)
    np.testing.assert_allclose(dist, dist0, rtol=0, atol=16 * eps * 3000)
    # resized: the cage no longer flush in x and y, the argon and the slab resized
    halves = {"Cage": (590, 495, 700), "Argon": (550, 450, 660), "Slab": (100, 25, 300)}
    q = {k: v.copy() for k, v in p.items()}
    for n_, h in halves.items():
        q["half"][r[n_]] = h
    nav2 = csg.NestedNavigator.from_gdml(T.write(tmp_path / "resized.gdml", _resized(FLUSH, halves)), ("Hall",))
    dn2 = csg_jax.DeviceNestedNavigator(nav2)
    np.testing.assert_array_equal(dn.locate(a32, params=q), dn2.locate(a32))
    np.testing.assert_allclose(dn.columns_d(a32, d32, params=q), dn2.columns_d(a32, d32), rtol=0,
                               atol=16 * eps * 3000)
    lab, dist = dn.next_boundary(a32, u32, 800.0, params=q)
    lab2, dist2 = dn2.next_boundary(a32, u32, 800.0)
    np.testing.assert_array_equal(lab, lab2)
    np.testing.assert_allclose(dist, dist2, rtol=0, atol=16 * eps * 3000)
    k = dn.names.index("G10")                 # flush, the detector's own region is empty; resized, it shows
    assert np.max(np.abs(got[:, k])) < 64 * eps * 3000
    assert np.mean(np.asarray(dn.columns_d(a32, d32, params=q))[:, k] > 1) > 0.01


@pytest.mark.parametrize("dt", DTYPES)
@pytest.mark.parametrize("axis_aligned", [False, True])
@pytest.mark.parametrize("name,key,k", FLUSH_PARAMS)
def test_rotated_gradients_equal_finite_differences(flush, dt, axis_aligned, name, key, k):
    """Column and boundary-distance gradients in the rotated nest: boxes inside a rotated box, a rotated box, random
    and axis-aligned directions."""
    nav, dn = flush
    j = rows(nav, dn)[name]
    p = {kk: jnp.asarray(v, dt) for kk, v in dn.box_params().items()}
    a, delta = (jnp.asarray(v, dt) for v in flush_chords(3000, 22, axis_aligned))
    u = jnp.asarray(T.unit(np.asarray(delta, float)), dt)
    for f in (jax.jit(lambda q: dn.columns_d(a, delta, params=q)),
              jax.jit(lambda q: dn.next_boundary(a, u, 2500.0, params=q)[1])):
        linear, moving = _fd_check(f, p, j, key, k, FD[dt])
        assert linear > 0.9 and moving >= 5, (linear, moving)


def _kink_check(f, p, j, key, k, fd):
    """At a kink in params[key][j, k] (a flush pair of faces): jax.jacfwd of f equals the left or the right one-sided
    difference, or their mean, on the lanes linear on each side over 2 h; returns (the fraction of such lanes, the
    number whose two sides differ)."""
    g = np.asarray(jax.jacfwd(lambda e: f(_shifted(p, j, key, k, e)))(jnp.zeros((), p["half"].dtype)), float)
    h = fd["h"]
    fm2, fm, f0, fp, fp2 = (np.asarray(f(_shifted(p, j, key, k, e)), float) for e in (-2 * h, -h, 0.0, h, 2 * h))
    flat = lambda v: v.reshape(len(v), -1)
    side = (np.abs(f0 - 2 * fm + fm2) <= fd["lin"]) & (np.abs(fp2 - 2 * fp + f0) <= fd["lin"])
    lane = np.all(flat(side), axis=1)
    gl, gr = (f0 - fm) / h, (fp - f0) / h
    close = lambda a, b: np.abs(a - b) <= fd["atol"] + fd["rtol"] * np.abs(b)
    ok = close(g, gl) | close(g, gr) | close(g, 0.5 * (gl + gr))
    bad = lane & ~np.all(flat(ok), axis=1)
    assert not bad.any(), (np.flatnonzero(bad)[:5], flat(g)[bad][:3], flat(gl)[bad][:3], flat(gr)[bad][:3])
    kinked = lane & np.any(flat(np.abs(gl - gr) > 0.1), axis=1)
    return lane.mean(), int(kinked.sum())


@pytest.mark.parametrize("dt", DTYPES)
@pytest.mark.parametrize("axis_aligned", [False, True])
@pytest.mark.parametrize("name,key,k", FLUSH_KINKS)
def test_flush_gradients_are_one_sided_differences(flush, dt, axis_aligned, name, key, k):
    """The cage flush with its mother on every face: growing the cage or shrinking the mother makes them overlap, so
    every chord crossing a flush face has a kink there. The gradient is then one side's derivative or, at an exact
    tie, the mean of the two (csg_jax.DeviceNestedNavigator); away from the flush faces, the finite difference."""
    nav, dn = flush
    j = rows(nav, dn)[name]
    p = {kk: jnp.asarray(v, dt) for kk, v in dn.box_params().items()}
    a, delta = (jnp.asarray(v, dt) for v in flush_chords(3000, 22, axis_aligned))
    u = jnp.asarray(T.unit(np.asarray(delta, float)), dt)
    linear, kinked = _kink_check(jax.jit(lambda q: dn.columns_d(a, delta, params=q)), p, j, key, k, FD[dt])
    assert linear > 0.9 and kinked >= 5, (linear, kinked)            # the columns do cross the kink
    linear, _ = _kink_check(jax.jit(lambda q: dn.next_boundary(a, u, 2500.0, params=q)[1]), p, j, key, k, FD[dt])
    assert linear > 0.9, linear


@pytest.mark.parametrize("dt", DTYPES)
def test_reverse_mode_equals_forward_mode(nest, flush, dt):
    """jax.grad (reverse mode) of a weighted sum of columns and boundary distances equals jax.jacfwd (forward mode,
    checked against finite differences above), on both nests."""
    for nav, dn in (nest, flush):
        p = {kk: jnp.asarray(v, dt) for kk, v in dn.box_params().items()}
        a, delta = chords(2000, 6) if dn is nest[1] else flush_chords(2000, 23)
        a, delta = jnp.asarray(a, dt), jnp.asarray(delta, dt)
        u = jnp.asarray(T.unit(np.asarray(delta, float)), dt)
        rng = np.random.default_rng(8)
        wc = jnp.asarray(rng.normal(size=(len(a), len(dn.names))), dt)
        wd = jnp.asarray(rng.normal(size=len(a)), dt)

        def loss(q):
            return (jnp.sum(wc * dn.columns_d(a, delta, params=q))
                    + jnp.sum(wd * dn.next_boundary(a, u, 2500.0, params=q)[1]))

        rev = jax.jit(jax.grad(loss))(p)
        fwd = jax.jit(jax.jacfwd(loss))(p)
        scale = max(float(jnp.max(jnp.abs(fwd[kk]))) for kk in fwd)
        for kk in ("half", "t"):
            assert rev[kk].dtype == dt
            np.testing.assert_allclose(np.asarray(rev[kk], float), np.asarray(fwd[kk], float), rtol=0,
                                       atol=(1e-10 if dt == np.float64 else 2e-4) * scale)
        assert scale > 1


def test_zero_length_chords_have_finite_tangents(nest):
    """A zero-length chord carrying a tangent: finite (zero-safe) derivatives of its columns, volume columns and
    moments with respect to the increment and the params."""
    nav, dn = nest
    a, delta = chords(64, 9)
    delta[::4] = 0.0
    a, delta = jnp.asarray(a), jnp.asarray(delta)
    p = {kk: jnp.asarray(v) for kk, v in dn.box_params().items()}
    t = jnp.asarray(np.random.default_rng(10).normal(size=delta.shape))
    for f in (lambda d: dn.columns_d(a, d, params=p), lambda d: dn.volume_columns_d(a, d, params=p),
              lambda d: dn.volume_columns_d(a, d, moments=True, params=p)[2]):
        val, tan = jax.jvp(f, (delta,), (t,))
        assert np.all(np.isfinite(np.asarray(tan))) and np.all(np.asarray(val)[::4] == 0)
    g = jax.grad(lambda q: jnp.sum(dn.columns_d(a, delta, params=q)))(p)
    assert all(np.all(np.isfinite(np.asarray(v))) for v in g.values())
    # reverse mode in the increment too (a chord along a tube's axis has the same zero discriminant)
    delta = delta.at[1::4].set(jnp.array([0.0, 0.0, 700.0]))
    gd = jax.grad(lambda d: jnp.sum(dn.columns_d(a, d, params=p)))(delta)
    assert np.all(np.isfinite(np.asarray(gd)))
