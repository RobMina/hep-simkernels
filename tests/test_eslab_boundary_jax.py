"""Finite-material boundary and safety hooks of the lane step; synthetic rates isolate transport from fluctuation
statistics."""
import inspect
from functools import partial

import numpy as np
import pytest

jax = pytest.importorskip('jax')
import jax.numpy as jnp

from hepsimkernels import eslab_jax as SJ
from hepsimkernels import materials as M


N = 8
KEY = jax.random.PRNGKey(19)


def _tables(n=N, range_per_mev=2.0, sigma1=40.0, **changes):
    """Synthetic lane tables: range T / dedx (range_per_mev [mm/MeV]), the GS first transport cross section sigma1
    [mm-1] all soft below u_c = 1e-3. The GS default lambda_0 = 1e12 mm puts every msc step in single-scattering mode
    with no collision: msc steps are straight, of the length of the other processes."""
    def grid(value):
        return np.broadcast_to(np.asarray(value)[:, None] if np.ndim(value) else value, (n, SJ.NT)).copy()

    values = {name: grid(0.0) for name in SJ.Tables._fields}
    nr, ng, nu = SJ.emsc._LNRATE.size, SJ.emsc._TGRID.size, SJ.emsc._LNU.size
    values.update(lnt0=float(SJ._grid()[0][0]), dlnt=float(np.diff(SJ._grid()[0])[0]),
                  dedx=grid(0.5), lam1=grid(1e6), rng=np.tile(SJ._grid()[1] * range_per_mev, (n, 1)), lna=grid(np.log(0.005)), gs_rej=np.ones((n, 31, 32)),
                  gs_spl=np.tile([1.0, 0.0, 0.0, 0.0], (n, 31, 1)),
                  brem_cum=np.ones((n, 1, SJ.NT)), brem_x=np.full((n, SJ.NT, SJ.NX), 0.25),
                  z=np.full((n, 1), 13.0), ffa=np.zeros((n, 1)), mott=np.zeros((n, 1, 5, 6)),
                  el_n=np.zeros((n, 1)), el_mass=np.ones((n, 1)), inva23=np.full(n, 0.1), radlen=np.full(n, 89.0),
                  gs_lnuc=np.full((n, nr, ng), np.log(1e-3)), gs_lsig1=np.full((n, ng), np.log(sigma1)),
                  gs_soft=np.zeros((n, ng, nu)), gs_lnl0=grid(np.log(1e12)), gs_lsn=grid(0.0), gs_q1=grid(1.0),
                  gs_g2=grid(1.0), gs_dfac=np.ones(n))
    values.update({name: grid(value) for name, value in changes.items()})
    mc = SJ.eloss_jax.consts(M.BY_NAME["G4_Al"])
    mc = SJ.eloss_jax.MatConsts(*(np.full(n, v) for v in mc))
    return SJ.LaneTables(SJ.Tables(**values), mc, np.full(n, 20.0), np.full(n, 0.05),
                         np.full(n, 0.01), np.ones(n))


DIRECTIONS = {"x": [1.0, 0.0, 0.0], "oblique": [0.6, 0.0, 0.8], "z": [0.0, 0.0, 1.0]}
PLAN = max(SJ.eslab.STEP_FRACTION * 100 / 0.5, SJ.eslab.FINAL_RANGE) - 0.3     # the step function's step in _state


def _state(n=N, direction="z", dtype=np.float64, positron=False):
    d = np.tile(DIRECTIONS[direction], (n, 1)).astype(dtype)
    st = SJ.lane_state(np.full(n, 100.0, dtype), d, np.full(n, 10.0, dtype), 20.0, positron=positron)
    st.update(pend=jnp.full(n, 0.3, dtype), path=jnp.full(n, 4.0, dtype))
    return st


def _field(field, n=N, dtype=np.float64):
    return jnp.tile(jnp.array([0.0, 0.0, 2.0], dtype), (n, 1)) if field else None


def _keys(st):
    return jax.random.split(jax.random.fold_in(KEY, st["it"]), 24)


def _expo(key, n=N, dtype=jnp.float64):
    return -jnp.log(jax.random.uniform(key, (n,), dtype, minval=SJ.dprec.tiny_of(dtype)))


def _advance(x, d, p, q, B, s):
    return (x + s[:, None] * d, d) if B is None else SJ.helix(x, d, p, q, B, s)


def _wall_boundary(wall, side, calls=None):
    """Complete exit for z in [0,20] and side*x <= side*wall, on these short monotone test arcs."""
    def boundary(x, d, p, q, B, smax):
        if calls is not None:
            jax.debug.callback(lambda *args: calls.append(tuple(np.asarray(a) for a in args)),
                               x, d, p, q, smax, ordered=True)
        endpoint, _ = _advance(x, d, p, q, B, smax)
        outside = side * (x[:, 0] - wall) >= 0
        cross = side * (endpoint[:, 0] - wall) >= 0

        def bisect(_, bounds):
            lo, hi = bounds
            mid = (lo + hi) * 0.5
            xm, _ = _advance(x, d, p, q, B, mid)
            beyond = side * (xm[:, 0] - wall) >= 0
            return jnp.where(beyond, lo, mid), jnp.where(beyond, mid, hi)

        lo, hi = jax.lax.fori_loop(0, 48, bisect, (jnp.zeros_like(smax), smax))
        lateral = jnp.where(outside, 0.0, jnp.where(cross, (lo + hi) * 0.5, jnp.inf))
        dz = d[:, 2]
        axial = jnp.where(dz > 0, (20 - x[:, 2]) / jnp.where(dz > 0, dz, 1.0),
                          jnp.where(dz < 0, -x[:, 2] / jnp.where(dz < 0, dz, -1.0), jnp.inf))
        axial = jnp.where((axial >= 0) & (axial <= smax), axial, jnp.inf)
        return jnp.minimum(lateral, axial)
    return boundary


def _exit_case(st, B, positron=False, distance=0.4, calls=None):
    """A lateral wall crossed at `distance` along the straight (or helical) step."""
    n = st["T"].size
    p = jnp.sqrt(st["T"] * (st["T"] + 2 * SJ.ME))
    q = 1.0 if positron else -1.0
    distance = jnp.full(n, distance, st["T"].dtype)
    xn, dn = _advance(st["x"], st["d"], p, q, B, distance)
    wall = xn[:, 0]
    side = jnp.where(wall >= 0, 1.0, -1.0)
    safety = lambda x: jnp.maximum(jnp.minimum(side * (wall - x[:, 0]), jnp.minimum(x[:, 2], 20 - x[:, 2])), 0.0)
    return _wall_boundary(wall, side, calls), safety, distance, xn, dn, (p, q)


@pytest.fixture
def mean_loss(monkeypatch):
    def loss(key, mc, T, length, tcut, mean, positron, **kwargs):
        return mean
    monkeypatch.setattr(SJ.eloss_jax, "sample_loss_electron", loss)


def _step(lt, st, **kwargs):
    fn = partial(SJ.lane_step_photons, KEY, lt, jnp.arange(st["T"].size), mott=False, **kwargs)
    return jax.jit(fn)(st)


def _no_records(photons):
    for value in photons:
        assert np.isfinite(value).all()
        assert not np.asarray(value).any()


def _bytes(a, b):
    for av, bv in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b), strict=True):
        av, bv = np.asarray(av), np.asarray(bv)
        assert av.shape == bv.shape and av.dtype == bv.dtype
        assert av.tobytes() == bv.tobytes()


@pytest.mark.pr_params("x-False-False")
@pytest.mark.parametrize("field", [False, True])
@pytest.mark.parametrize("positron", [False, True])
@pytest.mark.parametrize("direction", ["x", "oblique"])
def test_forced_msc_exit_uses_the_whole_step_and_flushes_pending(mean_loss, field, positron, direction):
    st, B, calls = _state(direction=direction, positron=positron), _field(field), []
    boundary, safety, distance, xn, dn, (p, q) = _exit_case(st, B, positron, calls=calls)
    result, photons = _step(_tables(), st, B=B, positron=positron, boundary=boundary, safety=safety)
    jax.block_until_ready(result)
    assert len(calls) == 1                      # one query per msc step: its whole geometric length
    np.testing.assert_allclose(calls[0][0], st["x"], atol=1e-13)
    np.testing.assert_allclose(calls[0][1], st["d"], atol=1e-13)
    np.testing.assert_allclose(calls[0][2], p, atol=1e-13)
    assert calls[0][3] == q
    np.testing.assert_allclose(calls[0][4], PLAN, atol=1e-12)
    np.testing.assert_allclose(result["x"], xn, atol=1e-12)
    np.testing.assert_allclose(result["d"], dn, atol=1e-12)
    np.testing.assert_allclose(result["path"] - st["path"], distance, atol=1e-12)
    np.testing.assert_allclose(result["cont"], 0.5 * (st["pend"] + distance), atol=1e-12)
    np.testing.assert_allclose(result["T"] + result["cont"], st["T"], atol=1e-12)
    assert np.asarray(result["exited"]).all()
    assert not np.asarray(result["stopped"]).any()
    assert not np.asarray(result["pend"]).any()
    _no_records(photons)


@pytest.mark.pr_params("annih-oblique-True")
@pytest.mark.parametrize("field", [False, True])
@pytest.mark.parametrize("direction", ["x", "oblique"])
@pytest.mark.parametrize("interaction", ["brems", "delta", "single", "annih"])
def test_exit_suppresses_endpoint_interactions(mean_loss, field, direction, interaction):
    """Each interaction is placed at the end of a step of length 1 (single: a GS single-scattering collision at
    lambda_0 Exp = 1); the wall at 0.4 ends the step first and nothing happens."""
    st, B = _state(direction=direction, positron=True), _field(field)
    ks = _keys(st)
    if interaction == "single":
        lt = _tables(gs_lnl0=np.log(1.0 / np.asarray(jax.random.exponential(ks[3], (N,), jnp.float64))))
    else:
        index, name = {"brems": (0, "sig_b"), "delta": (0, "sig_d"), "annih": (1, "sig_a")}[interaction]
        lt = _tables(**{name: np.asarray(_expo(ks[index]))})
    boundary, safety, distance, xn, dn, (p, q) = _exit_case(st, B, True)
    result, photons = _step(lt, st, B=B, positron=True, boundary=boundary, safety=safety)
    if interaction == "single":                 # on a boundary: single-scattering mode, the collision at 1 turns d
        control, cp = _step(lt, st, B=B, positron=True, boundary=lambda x, d, p, q, B, s: jnp.full_like(s, jnp.inf),
                            safety=lambda x: jnp.zeros(x.shape[0], x.dtype))
        _, straight = _advance(st["x"], st["d"], p, q, B, jnp.ones(N))
        np.testing.assert_allclose(control["path"] - st["path"], 1.0, atol=1e-12)
        assert (np.max(np.abs(np.asarray(control["d"] - straight)), axis=1) > 1e-6).all()   # every lane turned
    else:
        control, cp = _step(lt, st, B=B, positron=True)
        assert np.asarray(control[{"brems": "nph", "delta": "nde", "annih": "nan"}[interaction]]).all()
    if interaction == "brems":
        assert np.asarray(cp.valid).all()
    for name in ("nph", "eph", "nde", "ede", "nan", "ean", "annih"):
        assert not np.asarray(result[name]).any(), name
    assert np.asarray(result["exited"]).all()
    np.testing.assert_allclose(result["d"], dn, atol=1e-12)
    np.testing.assert_allclose(result["x"], xn, atol=1e-12)
    np.testing.assert_allclose(result["path"], st["path"] + distance, atol=1e-12)
    np.testing.assert_allclose(result["cont"], 0.5 * (st["pend"] + distance), atol=1e-12)
    assert not np.asarray(result["pend"]).any()
    _no_records(photons)


@pytest.mark.pr_params("oblique-True")
@pytest.mark.parametrize("field", [False, True])
@pytest.mark.parametrize("direction", ["x", "oblique"])
def test_stopping_precedes_boundary_exit(monkeypatch, field, direction):
    monkeypatch.setattr(SJ.eloss_jax, "sample_loss_electron", lambda key, mc, T, *args, **kwargs: T)
    st, B = _state(direction=direction, positron=True), _field(field)
    boundary, safety, distance, _, _, _ = _exit_case(st, B, True)
    result, photons = _step(_tables(), st, B=B, positron=True, boundary=boundary, safety=safety)
    assert np.asarray(result["stopped"]).all()
    assert not np.asarray(result["exited"]).any()
    assert not np.asarray(result["annih"]).any()
    np.testing.assert_array_equal(result["T"], 0.0)
    np.testing.assert_array_equal(result["cont"], st["T"])
    np.testing.assert_array_equal(result["nan"], 2)
    np.testing.assert_allclose(result["ean"], 2 * SJ.ME)
    np.testing.assert_allclose(result["path"], st["path"] + distance, atol=1e-12)
    _no_records(photons)


@pytest.mark.pr_params("False")
@pytest.mark.parametrize("field", [False, True])
def test_lateral_safety_prevents_planar_range_trapping(mean_loss, field):
    """Range 0.2 mm: with the planar safety (10 mm) the track is trapped and steps by the step function alone; with
    a lateral wall at 0.1 mm it takes GS msc steps (lambda_0 = 1e-3 mm: t = lambda_1 / 2 < 0.08 range)."""
    st, B, calls = _state(direction="x"), _field(field), []
    lt = _tables(range_per_mev=0.002, gs_lnl0=np.log(1e-3))
    boundary = _wall_boundary(jnp.full(N, 0.1), jnp.ones(N), calls)
    safety = lambda x: jnp.maximum(jnp.minimum(0.1 - x[:, 0], jnp.minimum(x[:, 2], 20 - x[:, 2])), 0.0)
    result, _ = _step(lt, st, B=B, boundary=boundary, safety=safety)
    jax.block_until_ready(result)
    A = 0.005
    lam1 = 1e-3 / (2 * A * ((1 + A) * np.log(1 / A + 1) - 1))
    np.testing.assert_allclose(result["path"] - st["path"], 0.5 * lam1, rtol=1e-9)
    assert (calls[0][4] <= 0.5 * lam1 * (1 + 1e-12)).all()
    assert not np.asarray(result["exited"]).any()
    planar, _ = _step(lt, st, B=B, boundary=_wall_boundary(jnp.full(N, 0.1), jnp.ones(N)),
                      safety=lambda x: jnp.minimum(x[:, 2], 20 - x[:, 2]))
    np.testing.assert_allclose(planar["path"] - st["path"], PLAN, rtol=1e-12)


@pytest.mark.pr_params("True")
@pytest.mark.parametrize("field", [False, True])
def test_msc_steps_stay_inside_the_lateral_safety(mean_loss, field):
    """GS msc steps end inside the safety sphere and their displacement is capped by the post-step safety: a track
    reaches the lateral wall only on a single-scattering step, through the boundary query."""
    st, B = _state(direction="x"), _field(field)
    lt = _tables(range_per_mev=10.0, gs_lnl0=np.log(1e-3))
    wall = 0.05
    boundary = _wall_boundary(jnp.full(N, wall), jnp.ones(N))
    safety = lambda x: jnp.maximum(jnp.minimum(wall - x[:, 0], jnp.minimum(x[:, 2], 20 - x[:, 2])), 0.0)
    step = jax.jit(partial(SJ.lane_step, KEY, lt, jnp.arange(N), B=B, mott=False, boundary=boundary, safety=safety))
    for _ in range(60):
        st = step(st)
        assert (np.asarray(st["x"][:, 0]) <= wall + 1e-12).all()
    ex = np.asarray(st["exited"])
    assert ex.any()
    np.testing.assert_allclose(np.asarray(st["x"][ex, 0]), wall, atol=1e-9)


def test_interaction_lengths_left_carry_over_steps(mean_loss):
    """The numbers of interaction lengths left are kept in the state: used up at sigma * step, -1 (a new draw) after
    the interaction point, and the next step's free path is the rest of the old one; a state without them draws
    every step."""
    sig = 0.02
    st = _state(direction="x")
    lt = _tables(sig_b=sig)
    nb = np.asarray(_expo(_keys(st)[0]))                 # lane_state asks for a new draw (-1): the step's own key
    one, _ = _step(lt, st)
    s1 = np.asarray(one["path"] - st["path"])
    hit = nb / sig <= PLAN
    np.testing.assert_allclose(s1, np.where(hit, nb / sig, PLAN), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(one["nlb"]), np.where(hit, -1.0, nb - sig * PLAN), rtol=1e-12, atol=1e-15)
    two, _ = _step(lt, one)
    s2 = np.asarray(two["path"] - one["path"])
    kept = np.asarray(one["nlb"]) >= 0
    assert kept.any()
    nl1, nl2 = np.asarray(one["nlb"])[kept], np.asarray(two["nlb"])[kept]
    at = nl2 < 0
    np.testing.assert_allclose(s2[kept][at], nl1[at] / sig, rtol=1e-12)
    np.testing.assert_allclose(nl2[~at], nl1[~at] - sig * s2[kept][~at], rtol=1e-12, atol=1e-15)
    assert (s2[kept][~at] < nl1[~at] / sig).all()
    old = {k: v for k, v in st.items() if k not in ("nlb", "nla", "nlh")}
    res, _ = _step(lt, old)
    assert "nlb" not in res
    np.testing.assert_allclose(np.asarray(res["path"]), np.asarray(one["path"]), rtol=1e-12)


@pytest.mark.pr_params("True-float32")
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("field", [False, True])
def test_msc_step_to_the_safety_keeps_its_angle_and_leaves(mean_loss, field, dtype):
    """An msc step planned to the safety at normal incidence (t = 10 mm from mid-slab, lambda_1 = 1e9 mm: angles of
    about 1e-4) ends at the face at most. Its sampled path rounds to t in float32 and ends on the face, where the lane
    leaves with its angle; in float64 it ends 4e-8 mm short and leaves on the next step. With a field the face query
    cannot see a face at s = 0, so a lane left on the face would never leave."""
    st, B = _state(direction="z", dtype=dtype), _field(field, dtype=dtype)
    lt = _tables(sigma1=1e-9, lna=np.log(1e-9), gs_lnl0=0.0)
    first, _ = _step(lt, st, B=B)
    np.testing.assert_allclose(np.asarray(first["path"] - st["path"], float), 10.0, rtol=1e-6)
    d = np.asarray(first["d"], float)
    assert (np.hypot(d[:, 0], d[:, 1]) > 1e-5).all()       # every lane keeps its angle
    second, _ = _step(lt, first, B=B)
    assert np.asarray(second["exited"]).all() and not np.asarray(second["stopped"]).any()
    np.testing.assert_allclose(np.asarray(second["x"][:, 2], float), 20.0, rtol=1e-6)


@pytest.mark.pr_params("float32")
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_msc_step_to_a_hook_face_keeps_its_angle_and_leaves(mean_loss, dtype):
    """The same msc step to the safety with boundary and safety hooks and a field: the step whose face query finds
    the hook's face within it (float32 rounding) leaves there with its angle; in float64 it leaves on the next step."""
    st, B = _state(direction="z", dtype=dtype), _field(True, dtype=dtype)
    lt = _tables(sigma1=1e-9, lna=np.log(1e-9), gs_lnl0=0.0)
    hooks = dict(boundary=_wall_boundary(jnp.full(N, 1e6, dtype), jnp.ones(N, dtype)),
                 safety=lambda x: jnp.clip(jnp.minimum(x[:, 2], 20 - x[:, 2]), 0.0, None))
    first, _ = _step(lt, st, B=B, **hooks)
    np.testing.assert_allclose(np.asarray(first["path"] - st["path"], float), 10.0, rtol=1e-6)
    d = np.asarray(first["d"], float)
    assert (np.hypot(d[:, 0], d[:, 1]) > 1e-5).all()
    second, _ = _step(lt, first, B=B, **hooks)
    assert np.asarray(second["exited"]).all() and not np.asarray(second["stopped"]).any()
    np.testing.assert_allclose(np.asarray(second["x"][:, 2], float), 20.0, rtol=1e-6)


@pytest.mark.pr_params("True-True")
@pytest.mark.parametrize("field", [False, True])
@pytest.mark.parametrize("msc", [False, True])
def test_inactive_rows_receive_zero_proposals_and_remain_inert(mean_loss, field, msc):
    st, B, calls = _state(), _field(field), []
    st["stopped"] = st["stopped"].at[0].set(True)
    st["exited"] = st["exited"].at[1].set(True)
    st["pend"] = st["pend"].at[:2].set(1000.0)

    def boundary(x, d, p, q, B, smax):
        jax.debug.callback(lambda s: calls.append(np.asarray(s)), smax, ordered=True)
        return jnp.zeros_like(smax)

    result, photons = _step(_tables(), st, B=B, msc=msc, boundary=boundary,
                            safety=lambda x: jnp.zeros(x.shape[0], x.dtype))
    jax.block_until_ready(result)
    assert len(calls) == 1
    assert all((s >= 0).all() and (s[:2] == 0).all() for s in calls)
    for name in st:
        if name != "it":
            _bytes(st[name][:2], result[name][:2])
    np.testing.assert_array_equal(result["path"], st["path"])
    _no_records(photons)


@pytest.mark.pr_params("float32-True-True")
@pytest.mark.parametrize("field", [False, True])
@pytest.mark.parametrize("msc", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_null_hooks_and_far_boundary_preserve_exact_state_and_records(field, msc, dtype):
    st, B, lt = _state(dtype=dtype), _field(field, dtype=dtype), _tables(sig_b=3.0)
    # Passing boundary=None, safety=None explicitly is the same call as omitting them (keyword-only, default None).
    for step in (SJ.lane_step, SJ.lane_step_photons):
        params = inspect.signature(step).parameters
        assert params["boundary"].default is None and params["safety"].default is None
    omitted = _step(lt, st, B=B, msc=msc)
    far = _step(lt, st, B=B, msc=msc,
                boundary=lambda x, d, p, q, B, smax: jnp.full_like(smax, jnp.inf),
                safety=lambda x: jnp.minimum(x[:, 2], 20 - x[:, 2]))
    _bytes(omitted, far)
    plain = jax.jit(partial(SJ.lane_step, KEY, lt, jnp.arange(N), B=B, msc=msc, mott=False))(st)
    _state_close(plain, omitted[0])
    assert np.asarray(omitted[1].valid).any()


@pytest.mark.parametrize("step", [SJ.lane_step, SJ.lane_step_photons])
@pytest.mark.parametrize("hook", ["boundary", "safety"])
def test_hooks_must_be_paired_before_any_state_or_table_tracing(step, hook):
    with pytest.raises(ValueError, match="boundary and safety must be supplied together"):
        step(None, None, None, None, **{hook: lambda *args: None})


@pytest.mark.pr_params("True")
@pytest.mark.parametrize("field", [False, True])
def test_unscattered_exit_replaces_legacy_faces(mean_loss, monkeypatch, field):
    def forbidden(*args, **kwargs):
        raise AssertionError("opt-in transport must not call the legacy helical face query")

    monkeypatch.setattr(SJ, "_to_plane", forbidden)
    st, B = _state(direction="x"), _field(field)
    p = jnp.sqrt(st["T"] * (st["T"] + 2 * SJ.ME))
    distance = jnp.full(N, 0.25)
    xn, dn = _advance(st["x"], st["d"], p, -1.0, B, distance)
    boundary = _wall_boundary(xn[:, 0], jnp.ones(N))
    result, photons = _step(_tables(), st, B=B, msc=False, boundary=boundary,
                            safety=lambda x: jnp.maximum(xn[:, 0] - x[:, 0], 0.0))
    np.testing.assert_allclose(result["x"], xn, atol=1e-12)
    np.testing.assert_allclose(result["d"], dn, atol=1e-12)
    np.testing.assert_allclose(result["path"], st["path"] + distance, atol=1e-12)
    np.testing.assert_allclose(result["cont"], 0.5 * (st["pend"] + distance), atol=1e-12)
    assert np.asarray(result["exited"]).all()
    _no_records(photons)


@pytest.mark.pr_params("True-True")
@pytest.mark.parametrize("field", [False, True])
@pytest.mark.parametrize("msc", [False, True])
def test_complete_boundary_still_handles_axial_exit(mean_loss, field, msc):
    st, B = _state(direction="z"), _field(field)
    st["x"] = st["x"].at[:, 2].set(20 - 1e-6)
    boundary = _wall_boundary(jnp.full(N, 1e6), jnp.ones(N))
    result, photons = _step(_tables(), st, B=B, msc=msc, boundary=boundary,
                            safety=lambda x: jnp.minimum(x[:, 2], 20 - x[:, 2]))
    np.testing.assert_allclose(result["x"][:, 2], 20.0, atol=1e-13)
    np.testing.assert_allclose(result["path"] - st["path"], 1e-6, atol=1e-13)
    assert np.asarray(result["exited"]).all()
    _no_records(photons)


@pytest.mark.pr_params("True-True")
@pytest.mark.parametrize("field", [False, True])
@pytest.mark.parametrize("msc", [False, True])
def test_overdue_pending_loss_cannot_propose_negative_path(mean_loss, field, msc):
    st, B, calls = _state(), _field(field), []
    st["pend"] = jnp.full(N, 1000.0)

    def boundary(x, d, p, q, B, smax):
        jax.debug.callback(lambda s: calls.append(np.asarray(s)), smax, ordered=True)
        return jnp.full_like(smax, jnp.inf)

    result, photons = _step(_tables(), st, B=B, msc=msc, boundary=boundary,
                            safety=lambda x: jnp.zeros(x.shape[0], x.dtype))
    jax.block_until_ready(result)
    assert calls and all((s == 0).all() for s in calls)
    np.testing.assert_array_equal(result["x"], st["x"])
    np.testing.assert_array_equal(result["path"], st["path"])
    assert np.asarray(result["stopped"]).all()
    assert not np.asarray(result["exited"]).any()
    _no_records(photons)


def _state_close(a, b):
    assert a.keys() == b.keys()
    for name in a:
        av, bv = np.asarray(a[name]), np.asarray(b[name])
        assert av.shape == bv.shape and av.dtype == bv.dtype, name
        if np.issubdtype(av.dtype, np.inexact):
            tol = 8 * np.finfo(av.dtype).eps
            np.testing.assert_allclose(av, bv, rtol=tol, atol=tol, err_msg=name)
        else:
            np.testing.assert_array_equal(av, bv, err_msg=name)


@pytest.mark.pr_params("oblique-True-True")
@pytest.mark.parametrize("field", [False, True])
@pytest.mark.parametrize("positron", [False, True])
@pytest.mark.parametrize("direction", ["x", "oblique"])
def test_state_only_finite_hooks_match_recorded_msc_exit(mean_loss, field, positron, direction):
    st, B, lt = _state(direction=direction, positron=positron), _field(field), _tables()
    boundary, safety, distance, _, _, _ = _exit_case(st, B, positron)
    kw = dict(B=B, positron=positron, boundary=boundary, safety=safety, mott=False)
    plain = jax.jit(partial(SJ.lane_step, KEY, lt, jnp.arange(N), **kw))(st)
    recorded, photons = _step(lt, st, B=B, positron=positron, boundary=boundary, safety=safety)
    _state_close(plain, recorded)
    np.testing.assert_allclose(plain["path"], st["path"] + distance, atol=2e-12)
    assert np.asarray(plain["exited"]).all()
    _no_records(photons)


@pytest.mark.pr_params("True")
@pytest.mark.parametrize("hooks", [False, True])
def test_state_only_does_not_construct_photon_records(monkeypatch, mean_loss, hooks):
    def forbidden(*args, **kwargs):
        raise AssertionError("state-only steps must not construct a photon record")

    st, lt = _state(), _tables(sig_b=3.0)
    kw = {}
    if hooks:
        boundary, safety, *_ = _exit_case(_state(direction="oblique"), None)
        kw = dict(boundary=boundary, safety=safety)
    monkeypatch.setattr(SJ, "BremsPhotonRecord", forbidden)
    result = jax.jit(partial(SJ.lane_step, KEY, lt, jnp.arange(N), mott=False, **kw))(st)
    assert isinstance(result, dict)
    assert result["it"] == st["it"] + 1
