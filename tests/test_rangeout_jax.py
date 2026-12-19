"""rangeout_jax.chain: the per-rank NumPy range-out loop (crv design stack_reach's) on random tracks and elements,
float64 to rounding; range_of / energy_of invert each other."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
jax = pytest.importorskip("jax")
from hepsimkernels import rangeout_jax as RJ                                # noqa: E402


def _tabs():
    tg = np.r_[0.0, np.geomspace(1.0, 1e5, 300)]
    return [(tg, s * (0.4 * tg + 2e-3 * tg ** 1.7)) for s in (1.0, 0.45, 0.6)]


def _numpy(tabs, start, count, ke, L, code, rho, rho_code, t, t_gate):
    tb = RJ.tables(tabs)
    tg, rg, flat, off = (np.asarray(x) for x in tb)
    G = len(tg)

    def rng_(T, c):
        T = np.clip(T, 0.0, tg[-1])
        j = np.clip(np.searchsorted(tg, T) - 1, 0, G - 2)
        f = (T - tg[j]) / (tg[j + 1] - tg[j])
        return rg[c, j] + f * (rg[c, j + 1] - rg[c, j])

    def en_(R, c):
        R = np.clip(R, 0.0, rg[c, -1])
        k = np.searchsorted(flat, R + off[c]) - 1
        j = np.clip(k - c * G, 0, G - 2)
        r0, r1 = rg[c, j], rg[c, j + 1]
        f = np.where(r1 > r0, (R - r0) / np.where(r1 > r0, r1 - r0, 1.0), 0.0)
        return tg[j] + f * (tg[j + 1] - tg[j])

    n, E = len(start), len(ke)
    rep = np.repeat(np.arange(n), count)
    rank = np.arange(E) - np.repeat(start, count)
    cum, mcum, m_in, R_in = np.zeros(n), np.zeros(n), np.zeros(E), np.zeros(E)
    m_stop, T_last, c_last = np.full(n, np.inf), np.full(n, np.nan), np.zeros(n, np.int64)
    for k in range(int(count.max()) if n else 0):
        sel = np.flatnonzero(rank == k)
        r_, cs = rep[sel], code[sel]
        T_in = np.maximum(ke[sel] - cum[r_], 0.0)
        R = rng_(T_in, cs)
        ro = R - L[sel]
        T_out = np.where(ro > 0, en_(np.maximum(ro, 0.0), cs), 0.0)
        m_in[sel], R_in[sel] = mcum[r_], R
        new = np.isinf(m_stop[r_]) & (R <= L[sel]) & (L[sel] > 0)
        m_stop[r_[new]] = mcum[r_[new]] + R[new] * rho[sel][new] / 10.0
        cum[r_] += T_in - T_out
        mcum[r_] += L[sel] * rho[sel] / 10.0
        T_last[r_], c_last[r_] = T_out, cs
    go = np.flatnonzero(np.isinf(m_stop) & np.isfinite(T_last))
    m_stop[go] = mcum[go] + rng_(T_last[go], c_last[go]) * rho_code[c_last[go]] / 10.0
    w = t < t_gate[rep]
    m_gate = np.bincount(rep[w], weights=L[w] * rho[w] / 10.0, minlength=n)
    return m_in, R_in, m_stop, mcum, m_gate


def test_chain_is_the_numpy_loop():
    rng = np.random.default_rng(11)
    n = 600
    count = rng.integers(0, 9, n)
    start = np.cumsum(count) - count
    E = int(count.sum())
    code = rng.integers(0, 3, E)
    rho_code = np.array([1.03, 2.7, 2.7])
    rho = rho_code[code]
    L = rng.uniform(0, 60, E) * (rng.random(E) > 0.05)
    ke = np.repeat(rng.uniform(5, 400, n), count) + rng.uniform(0, 1, E)
    t = np.concatenate([np.sort(rng.uniform(0, 3000, c)) for c in count]) if E else np.zeros(0)
    t_gate = np.where(rng.random(n) < 0.3, np.inf, rng.uniform(0, 3000, n))
    tabs = _tabs()
    ref = _numpy(tabs, start, count, ke, L, code, rho, rho_code, t, t_gate)
    got = jax.device_get(RJ.chain(RJ.tables(tabs), start, count, ke, L, code, rho, rho_code, t=t, t_gate=t_gate))
    for name, a, b in zip(("m_in", "r_in", "m_stop", "m_total", "m_gate"), got, ref):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12, err_msg=name)
    stops = np.isfinite(ref[2])
    assert 0 < stops.sum() < n                                   # some stop, some go through
    nog = jax.device_get(RJ.chain(RJ.tables(tabs), start, count, ke, L, code, rho, rho_code))
    assert (np.asarray(nog.m_gate) == 0).all()


def test_range_and_energy_invert():
    tb = RJ.tables(_tabs())
    T = np.geomspace(0.5, 5e4, 200)
    for c in range(3):
        cc = np.full(len(T), c)
        np.testing.assert_allclose(RJ.energy_of(tb, RJ.range_of(tb, T, cc), cc), T, rtol=1e-9)
    big = RJ.tables(_tabs(), code_offset=1e15)                   # a coarse offset: the inverse within its rounding
    cc = np.full(len(T), 2)
    R = np.asarray(RJ.range_of(big, T, cc))
    assert np.isclose(float(big.off[1]), 1e15) and float(tb.off[1]) < 1e15
    np.testing.assert_allclose(RJ.range_of(big, RJ.energy_of(big, R, cc), cc), R, atol=0.5)
    with pytest.raises(ValueError, match="grids"):
        RJ.tables([(np.arange(3.0), np.arange(3.0)), (np.arange(4.0), np.arange(4.0))])
