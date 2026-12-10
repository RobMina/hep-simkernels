"""Unit tests: decay kinematics (NumPy reference): tables, lifetimes, isotropic directions, boosts, two- and
three-body decays at rest, pi -> mu nu in flight, and the table-driven decay of a batch of parents."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hepsimkernels import decays as D                                     # noqa: E402

M = D.PDG_MASS_MEV
MPI, MMU, MK, MPI0 = M[211], M[13], M[321], M[111]
K_CHANNELS = ((0.6356, (-13,)), (0.2067, (211, 111)), (0.05583, (211, 211, -211)), (0.01760, (211, 111, 111)),
              (0.03352, (111, -13)), (0.0507, ()))
CHANNELS = {211: ((1.0, (-13,)),), 321: K_CHANNELS}


def _rng(seed=7):
    return np.random.default_rng(seed)


def test_tables_and_lookups():
    np.testing.assert_array_equal(D.mass_mev([211, -211, 13, -13]), [MPI, MPI, MMU, MMU])
    assert np.ndim(D.mass_mev(211)) == 0 and float(D.mass_mev(-321)) == MK
    np.testing.assert_array_equal(D.lifetime_ns([[211], [13]]), [[26.033], [2196.9811]])
    own = {211: 139.0, -211: 139.0}
    assert float(D.mass_mev(-211, own)) == 139.0
    for bad in (0, 22, 211.5, np.nan, [211, 2212]):
        with pytest.raises(ValueError, match="pdg"):
            D.mass_mev(bad)
        with pytest.raises(ValueError, match="pdg"):
            D.sample_proper_lifetime(_rng(), bad)
    assert D.sample_proper_lifetime(_rng(), []).shape == (0,)


def test_proper_lifetime_is_one_exponential_call():
    pdg = np.array([211, 13, -321] * 1000)
    a = D.sample_proper_lifetime(_rng(), pdg)
    b = _rng().exponential(D.lifetime_ns(pdg))
    np.testing.assert_array_equal(a, b)
    for code in (211, 13, -321):
        x = D.sample_proper_lifetime(_rng(1), np.full(200_000, code))
        tau = float(D.lifetime_ns(code))
        assert abs(x.mean() / tau - 1) < 5 / np.sqrt(x.size)


def test_isotropic_bit_identical_to_the_random_form():
    # the two spellings of the isotropic draw in the callers: uniform(-1, 1) / uniform(0, 2 pi) and 2 r - 1 / 2 pi r
    n = 100_000
    a = D.isotropic(_rng(3), n)
    r = _rng(3)
    c = 2 * r.random(n) - 1
    s = np.sqrt(1 - c * c)
    ph = 2 * np.pi * r.random(n)
    np.testing.assert_array_equal(a, np.stack([s * np.cos(ph), s * np.sin(ph), c], 1))
    np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1.0, rtol=1e-14)
    assert np.all(np.abs(a.mean(0)) < 5 / np.sqrt(n))
    np.testing.assert_allclose((a ** 2).mean(0), 1 / 3, atol=5 / np.sqrt(n))


def test_boost_at_rest_is_identity_and_preserves_mass():
    rng = _rng()
    pv = rng.normal(size=(50, 3)) * 100
    m = 50.0
    e = np.sqrt((pv ** 2).sum(1) + m * m)
    np.testing.assert_array_equal(D.boost(e, pv, np.zeros((50, 3)), np.full(50, 400.0), np.full(50, 400.0)), pv)
    P = rng.normal(size=(50, 3)) * 300
    E = np.sqrt((P ** 2).sum(1) + 400.0 ** 2)
    q = D.boost(e, pv, P, E, np.full(50, 400.0))
    # invariant mass of (e, pv) is kept and the energy follows from the boost
    g = E / 400.0
    e_lab = g * (e + np.sum(P / E[:, None] * pv, 1))
    np.testing.assert_allclose(e_lab ** 2 - (q ** 2).sum(1), m * m, rtol=1e-9)


def test_two_and_three_body_at_rest_conserve_four_momentum():
    m = D.two_body(MK, MPI, MPI0, 1000, _rng())
    np.testing.assert_allclose(m.sum(1), 0.0, atol=1e-9)
    p = np.linalg.norm(m[:, 0], axis=1)
    np.testing.assert_allclose(np.hypot(p, MPI) + np.hypot(p, MPI0), MK, rtol=1e-12)
    assert D.two_body_momentum(MK, MPI, MPI) == pytest.approx(np.sqrt(MK ** 2 - 4 * MPI ** 2) / 2, rel=1e-14)
    t = D.three_body(MK, [MPI, MPI, MPI], 500, _rng(2))
    np.testing.assert_allclose(t.sum(axis=1), 0.0, atol=1e-6)
    e = np.sqrt((t ** 2).sum(-1) + MPI ** 2).sum(1)
    np.testing.assert_allclose(e, MK, rtol=1e-9)
    with pytest.raises(ValueError):
        D.at_rest(MK, [], 3, _rng())


def test_three_body_dalitz_is_flat():
    n = 200_000
    t = D.three_body(MK, [MPI, MPI0, MPI0], n, _rng(4))
    e1 = np.hypot(np.linalg.norm(t[:, 0], axis=1), MPI)
    e3 = np.hypot(np.linalg.norm(t[:, 2], axis=1), MPI0)
    # uniform phase space: the Dalitz density in (E1, E3) is flat inside the boundary; compare two equal-area cells
    # around the centre of the kinematic range
    c1, c3 = np.median(e1), np.median(e3)
    a = np.sum((np.abs(e1 - c1) < 2) & (np.abs(e3 - c3 - 3) < 2))
    b = np.sum((np.abs(e1 - c1) < 2) & (np.abs(e3 - c3 + 3) < 2))
    assert abs(a - b) < 5 * np.sqrt(a + b)


def test_two_body_massless_in_flight():
    rng = _rng()
    n = 100_000
    parent = np.zeros((n, 3))
    parent[:, 2] = 300.0
    mu, nu = D.two_body_massless(rng, parent, MPI, MMU)
    np.testing.assert_allclose(mu + nu, parent, atol=1e-9)
    e = np.hypot(np.linalg.norm(mu, axis=1), MMU) + np.linalg.norm(nu, axis=1)
    np.testing.assert_allclose(e, np.hypot(300.0, MPI), rtol=1e-12)
    pst = (MPI ** 2 - MMU ** 2) / (2 * MPI)
    g, b = np.hypot(300.0, MPI) / MPI, 300.0 / np.hypot(300.0, MPI)
    est = np.hypot(pst, MMU)
    e_mu = np.hypot(np.linalg.norm(mu, axis=1), MMU)
    assert e_mu.min() >= g * (est - b * pst) - 1e-6 and e_mu.max() <= g * (est + b * pst) + 1e-6
    assert abs(e_mu.mean() - g * est) < 0.5
    at_rest, _ = D.two_body_massless(_rng(), np.zeros((10, 3)), MPI, MMU)
    np.testing.assert_allclose(np.linalg.norm(at_rest, axis=1), pst, rtol=1e-12)
    assert D.two_body_massless(_rng(), np.empty((0, 3)), MPI, MMU)[0].shape == (0, 3)
    for bad in ([1.0, 2.0, 3.0], np.ones((2, 4)), [[np.nan, 0, 0]]):
        with pytest.raises(ValueError, match="pvec"):
            D.two_body_massless(_rng(), bad, MPI, MMU)


def test_decay_table_driven_order_and_kinematics():
    rng = _rng(5)
    n = 4000
    pdg = np.r_[np.full(n, 211), np.full(n, -321), np.full(n, 2212), np.full(n, 321), np.full(n, -211)]
    u = np.tile([0.0, 0.0, 1.0], (pdg.size, 1))
    p = np.full(pdg.size, 500.0)
    keep = lambda c: c in (13, -13) or abs(c) in (211, 321)                  # noqa: E731
    d = D.decay(rng, pdg, u, p, CHANNELS, M, keep=keep)
    assert d["pvec"].shape == (d["pdg"].size, 3) and d["parent"].dtype == np.int64
    assert not np.isin(d["pdg"], (111, 0)).any() and not np.isin(d["parent"], np.arange(2 * n, 3 * n)).any()
    # pions first, both signs, one muon each, charge conjugated
    pi = np.isin(d["parent"], np.r_[np.arange(n), np.arange(4 * n, 5 * n)])
    assert pi[: 2 * n].all() and np.sum(pi) == 2 * n
    np.testing.assert_array_equal(d["pdg"][:n], -13)
    np.testing.assert_array_equal(d["pdg"][n:2 * n], 13)
    # K mu nu fraction among K decays (BR normalised over the table)
    br = K_CHANNELS[0][0] / sum(b for b, _ in K_CHANNELS)
    kmu = np.isin(d["parent"], np.r_[np.arange(n, 2 * n), np.arange(3 * n, 4 * n)]) & (np.abs(d["pdg"]) == 13)
    # the single-muon channels: mu nu and pi0 mu nu
    f = np.sum(kmu) / (2 * n)
    br2 = br + K_CHANNELS[4][0] / sum(b for b, _ in K_CHANNELS)
    assert abs(f - br2) < 5 * np.sqrt(br2 * (1 - br2) / (2 * n))
    # daughters of a K- carry the conjugate charges
    neg = np.isin(d["parent"], np.arange(n, 2 * n))
    assert np.all(np.isin(d["pdg"][neg], (13, -211, 211)))
    # energy of a two-body daughter in the lab is within the boost limits
    emu = np.hypot(np.linalg.norm(d["pvec"][:n], axis=1), MMU)
    e_pi = np.hypot(500.0, MPI)
    g, b = e_pi / MPI, 500.0 / e_pi
    pst = D.two_body_momentum(MPI, MMU, 0.0)
    est = np.hypot(pst, MMU)
    assert emu.min() >= g * (est - b * pst) - 1e-6 and emu.max() <= g * (est + b * pst) + 1e-6
    empty = D.decay(_rng(), np.array([2212]), np.array([[0.0, 0, 1]]), np.array([100.0]), CHANNELS, M)
    assert empty["pvec"].shape == (0, 3) and empty["pdg"].dtype == np.int64


def test_decay_draw_order_matches_the_documented_sequence():
    # replay the documented draws by hand for one pion and one kaon block
    pdg = np.array([211, -211, 211, 321, 321, -321])
    u = np.tile([0.0, 0.6, 0.8], (6, 1))
    p = np.array([100.0, 200.0, 300.0, 400.0, 500.0, 600.0])
    d = D.decay(_rng(9), pdg, u, p, CHANNELS, M)
    r = _rng(9)
    mom_pi = D.at_rest(MPI, [MMU], 3, r)
    ch = np.searchsorted(np.cumsum([b for b, _ in K_CHANNELS]) / sum(b for b, _ in K_CHANNELS), r.random(3),
                         side="right")
    E = np.hypot(p, D.mass_mev(pdg))
    P = u * p[:, None]
    want = [D.boost(np.hypot(np.linalg.norm(mom_pi[[0, 2], 0], axis=1), MMU), mom_pi[[0, 2], 0], P[[0, 2]], E[[0, 2]],
                    np.full(2, MPI)),
            D.boost(np.hypot(np.linalg.norm(mom_pi[[1], 0], axis=1), MMU), mom_pi[[1], 0], P[[1]], E[[1]],
                    np.full(1, MPI))]
    np.testing.assert_array_equal(d["pvec"][:3], np.concatenate(want))
    np.testing.assert_array_equal(d["parent"][:3], [0, 2, 1])
    # the kaon block follows: channel by channel, + before -
    order = [i for c in range(len(K_CHANNELS)) for s in (1, -1) for i in (3, 4, 5)
             if ch[i - 3] == c and np.sign(pdg[i]) == s and K_CHANNELS[c][1]]
    kpar = list(dict.fromkeys(d["parent"][3:].tolist()))
    assert kpar == order
