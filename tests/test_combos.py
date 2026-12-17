"""hepsimkernels.combos / combos_jax: the layered combination search (NumPy reference against a scalar brute force;
the JAX twin against the NumPy reference, float64 exactly and float32 up to slopes within a few ulp of a cut), the
compacted chunk loop (device.compact), the ordered scatter sums (device.sums) and the windowed k-of-N kernel
(coincidence_jax)."""
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from hepsimkernels import combos

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from hepsimkernels import precision  # noqa: E402,F401  (x64 on)
from hepsimkernels import coincidence_jax as CJ  # noqa: E402
from hepsimkernels import combos_jax  # noqa: E402
from hepsimkernels.device import compact, sums  # noqa: E402


def _hits(seed, ng=400, nmax=4, max_per=4, spread=0.6):
    """Random layered hits: per group a straight-ish line through nmax layers, a few hits per layer near it."""
    rng = np.random.default_rng(seed)
    gid, lay, x, y = [], [], [], []
    for g in range(ng):
        a, b = rng.uniform(-100, 100), rng.normal(0, 1.5)
        for l_ in range(nmax):
            if rng.random() < 0.15:
                continue
            for _ in range(rng.integers(1, max_per + 1)):
                yy = 40.0 * l_ + rng.normal(0, 2)
                gid.append(g)
                lay.append(l_)
                y.append(yy)
                x.append(a + b * yy + rng.normal(0, 25 * spread))
    gid, lay, x, y = map(np.asarray, (gid, lay, x, y))
    o = rng.permutation(len(gid))                       # rows in any order: the order is the hits' priority
    lo = np.full(ng, -2.0) + rng.normal(0, 0.3, ng)
    hi = np.full(ng, 2.0) + rng.normal(0, 0.3, ng)
    msd = rng.uniform(0.1, 1.5, ng)
    m = rng.integers(1, nmax + 1, ng)
    return gid[o], lay[o], x[o], y[o], lo, hi, msd, m, ng, nmax


def _scalar(gid, lay, x, y, lo, hi, msd, m, ng, nmax, max_hits=combos.MAX_HITS):
    out = np.zeros(ng, bool)
    for g in range(ng):
        xs, ys = [], []
        for l_ in range(nmax):
            r = np.flatnonzero((gid == g) & (lay == l_))[:max_hits]
            if len(r):
                xs.append(list(x[r]))
                ys.append(list(y[r]))
        if len(xs) < max(int(m[g]), 1):
            continue
        # exactly m layers (a larger passing set implies a passing m-subset)
        res = combos.any_combination(xs, ys, m[g], lo[g], hi[g], msd[g], limit=10 ** 7) if m[g] >= 2 else True
        assert res is not None                                         # the scalar search finished
        out[g] = bool(res)
    return out


def test_numpy_reference_matches_the_scalar_search():
    a = _hits(1, ng=150)
    got = combos.combination_ok(*a)
    want = _scalar(*a)
    assert got.sum() > 20 and (~got).sum() > 20
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("nmax,max_per", [(4, 4), (5, 3), (6, 2), (3, 9)])
def test_device_matches_numpy_float64(nmax, max_per):
    a = _hits(nmax * 10 + max_per, ng=600, nmax=nmax, max_per=max_per)
    want = combos.combination_ok(*a)
    got = combos_jax.combination_ok_np(*a)
    assert want.sum() > 30 and (~want).sum() > 30
    np.testing.assert_array_equal(got, want)


def test_device_hit_caps_and_chunks():
    """More hits than max_hits per layer, and a tiny chunk (few hits per layer per search, one group per call)."""
    a = _hits(7, ng=200, nmax=4, max_per=12)
    for mh, ch in ((8, combos.CHUNK), (3, 64), (12, 1 << 12)):
        want = combos.combination_ok(*a, max_hits=mh, chunk=ch)
        got = combos_jax.combination_ok_np(*a, max_hits=mh, chunk=ch)
        np.testing.assert_array_equal(got, want)



def test_device_ignores_invalid_rows_and_checks_inputs():
    """valid False rows: the decisions of the valid rows alone; empty input, max_hits < 1 and out-of-range layers."""
    gid, lay, x, y, lo, hi, msd, m, ng, nmax = _hits(5, ng=300)
    keep = np.random.default_rng(3).random(len(gid)) < 0.7
    want = combos.combination_ok(gid[keep], lay[keep], x[keep], y[keep], lo, hi, msd, m, ng, nmax)
    f = combos_jax._jitted(ng, nmax, combos.MAX_HITS, combos.CHUNK)
    got = np.asarray(f(*(jnp.asarray(v) for v in (gid, lay, x, y, keep, lo, hi, msd, m))))
    assert want.sum() > 20 and (~want).sum() > 20
    np.testing.assert_array_equal(got, want)
    e = np.zeros(0, np.int64)
    assert not combos_jax.combination_ok_np(e, e, e * 1.0, e * 1.0, lo, hi, msd, m, ng, nmax).any()
    for mod in (combos.combination_ok, combos_jax.combination_ok_np):
        with pytest.raises(ValueError):
            mod(gid, lay, x, y, lo, hi, msd, m, ng, nmax, max_hits=0)
        with pytest.raises(ValueError):
            mod(gid, lay + nmax, x, y, lo, hi, msd, m, ng, nmax)

FLOAT32 = textwrap.dedent("""
    import numpy as np, sys
    sys.path.insert(0, {tests!r})
    from test_combos import _hits
    from hepsimkernels import combos, combos_jax
    a = list(_hits(11, ng=800))
    for i in (2, 3, 4, 5, 6):
        a[i] = np.asarray(a[i], np.float32)
    want = combos.combination_ok(*a, dtype=np.float32)
    got = combos_jax.combination_ok_np(*a)
    print(int(want.sum()), int((got != want).sum()))
""")


def test_device_matches_numpy_float32():
    """float32 hits: the device divides in float32 (XLA's division, which may differ from IEEE by an ulp or two), so
    a decision may differ where a slope is within a few ulp of a cut: at most a few of 800 random groups."""
    env = dict(os.environ, HEPSIMK_DEVICE_FLOAT="float32")
    out = subprocess.run([sys.executable, "-c", FLOAT32.format(tests=os.path.dirname(__file__))], env=env,
                         capture_output=True, text=True, check=True).stdout.split()
    n_pass, n_diff = int(out[-2]), int(out[-1])
    assert n_pass > 50 and n_diff <= 4


def test_foreach_chunk_visits_the_selected_rows_once():
    mask = jnp.asarray(np.random.default_rng(2).random(1000) < 0.3)

    def body(acc, idx, live):
        return acc.at[jnp.where(live, idx, 1000)].add(1, mode="drop")
    for chunk in (1, 7, 64, 5000):
        got = compact.foreach_chunk(mask, chunk, body, jnp.zeros(1000, jnp.int32))
        np.testing.assert_array_equal(np.asarray(got), np.asarray(mask).astype(np.int32))
    none = compact.foreach_chunk(jnp.zeros(10, bool), 4, body, jnp.zeros(1000, jnp.int32))
    assert int(none.sum()) == 0
    with pytest.raises(ValueError):
        compact.foreach_chunk(mask, 0, body, jnp.zeros(1000, jnp.int32))


def test_ordered_sums_are_numpys():
    rng = np.random.default_rng(4)
    idx = rng.integers(0, 50, 4000)
    v = rng.normal(0, 1, (4000, 2)) * 10.0 ** rng.uniform(-8, 8, (4000, 1))
    valid = rng.random(4000) < 0.9
    ref = np.zeros((50, 2))
    np.add.at(ref, idx[valid], v[valid])
    got = sums.add_at_ordered(jnp.zeros((50, 2)), jnp.asarray(idx), jnp.asarray(v), jnp.asarray(valid))
    np.testing.assert_array_equal(np.asarray(got), ref)
    w = rng.uniform(0.5, 1.0, 4000)
    ref = np.ones(50)
    np.multiply.at(ref, idx, w)
    np.testing.assert_array_equal(np.asarray(sums.multiply_at_ordered(jnp.ones(50), jnp.asarray(idx),
                                                                      jnp.asarray(w))), ref)
    r = np.asarray(sums.ranks(jnp.asarray(idx), jnp.ones(4000, bool), 50))
    for g in (0, 7, 49):
        np.testing.assert_array_equal(r[idx == g], np.arange((idx == g).sum()))


def _window_numpy(ts, lay, valid, W, k, pb, nmax):
    """Brute force of coincidence_jax.window_q: a pattern passes in a sample if some anchor of a pattern layer has
    >= k of the pattern's layers within [t_a, t_a + W]."""
    G, S, K = ts.shape
    P = 1 << nmax
    q = np.zeros((G, S))
    for g in range(G):
        for s in range(S):
            for pat in range(P):
                ok = False
                for a in range(K):
                    if not valid[g, a] or not (pat >> lay[g, a]) & 1:
                        continue
                    inw = valid[g] & (ts[g, s] >= ts[g, s, a]) & (ts[g, s] <= ts[g, s, a] + W[g])
                    layers = {int(lay[g, j]) for j in np.flatnonzero(inw)} & {i for i in range(nmax) if pat >> i & 1}
                    if len(layers) >= k[g]:
                        ok = True
                        break
                q[g, s] += pb[g, pat] * ok
    return q


def test_window_q_matches_a_brute_force():
    rng = np.random.default_rng(8)
    G, S, K, nmax = 12, 5, 6, 4
    ts = rng.normal(0, 4, (G, S, K))
    lay = rng.integers(0, nmax, (G, K))
    valid = rng.random((G, K)) < 0.85
    ts = np.where(valid[:, None, :], ts, np.nan)
    W = rng.uniform(2, 8, G)
    k = rng.integers(1, 4, G).astype(np.int32)
    p = rng.uniform(0.2, 1.0, (G, nmax))
    pb = np.asarray(CJ.pattern_probs(jnp.asarray(p), nmax))
    want_pb = np.where(((np.arange(1 << nmax)[:, None] >> np.arange(nmax)) & 1).astype(bool)[None],
                       p[:, None, :], 1.0 - p[:, None, :]).prod(2)
    np.testing.assert_array_equal(pb, want_pb)
    got = np.asarray(CJ.window_q_jit(jnp.asarray(ts), jnp.asarray(lay), jnp.asarray(valid), jnp.asarray(W),
                                     jnp.asarray(k), jnp.asarray(pb), nmax))
    np.testing.assert_allclose(got, _window_numpy(ts, lay, valid, W, k, pb, nmax), rtol=1e-13, atol=1e-15)
    pop = np.array([bin(i).count("1") for i in range(1 << nmax)])
    np.testing.assert_allclose(np.asarray(CJ.p_at_least(jnp.asarray(pb), jnp.asarray(k), nmax)),
                               (pb * (pop[None] >= k[:, None])).sum(1), rtol=1e-14)
    assert CJ.window_chunk(64, 16, 8) == 1 << 11
