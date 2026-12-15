"""Parametric EM shower, NumPy reference (emshower): the incomplete gamma function against SciPy, the longitudinal
maximum and shape, normalisation and containment of the binned profile (default end, quantile end, head), the
Grindhammer-Peters coefficients at points where they are read off directly, the radial quantiles and quadrature,
points drawn from the profile (bin occupancy, radii, cap and cut), the frame, and the track-length pieces (energy
sum, count, length, tilt, isotropic slots). Synthetic showers only."""
import numpy as np
import pytest

from hepsimkernels import emshower as S

EC, Z = 50.0, 6.0                                     # a low-Z medium: E_c (MeV) and Z


def _profile(energy=(200.0, 2000.0, 20000.0), photon=(False, True, False), **kw):
    return S.shower_profile(np.asarray(energy), EC, Z, n_long=kw.pop("n_long", 24), photon=np.asarray(photon), **kw)


# ---------------------------------------------------------------------------------------------- gamma function

def test_gammainc_against_scipy():
    sp = pytest.importorskip("scipy.special")
    a = np.array([0.05, 0.3, 1.0, 1.2, 2.5, 4.0, 8.7, 15.0, 40.0])[:, None]
    x = np.concatenate([[0.0, 1e-8, 1e-3], np.linspace(0.05, 60.0, 97), [120.0, 400.0]])[None, :]
    np.testing.assert_allclose(S.gammainc(a, x), sp.gammainc(a, x), rtol=2e-13, atol=1e-15)


def test_gammainc_edges():
    assert S.gammainc(2.0, 0.0) == 0.0 and S.gammainc(2.0, np.inf) == 1.0
    assert np.all(np.isnan(S.gammainc([0.0, -1.0, 2.0, np.nan], [1.0, 1.0, -1.0, 1.0])))
    assert S.gammainc(1.0, 2.0) == pytest.approx(1.0 - np.exp(-2.0), rel=1e-15)     # P(1, x) = 1 - e^-x


# ---------------------------------------------------------------------------------------------- longitudinal

def test_longitudinal_maximum_and_shape():
    E = np.array([300.0, 1000.0, 1e4])
    a, tmax = S.longitudinal(E, EC, photon=False)
    np.testing.assert_allclose(tmax, np.log(E / EC) - 0.5, rtol=1e-15)
    np.testing.assert_allclose(a, 0.5 * tmax + 1.0, rtol=1e-15)
    a_g, tmax_g = S.longitudinal(E, EC, photon=True)
    np.testing.assert_allclose(tmax_g - tmax, 1.0, rtol=1e-14)                    # photons peak one X0 later
    _, t_shift = S.longitudinal(E, EC, photon=False, b=0.6, shift=0.3)
    np.testing.assert_allclose(t_shift - tmax, 0.3, rtol=1e-14)
    a_lo, t_lo = S.longitudinal(1.0, EC)                                          # below E_c: the floors
    assert t_lo == pytest.approx(np.log(1.0001) - 0.5) and a_lo == 1.2
    assert np.all(np.diff(tmax) > 0)


# ---------------------------------------------------------------------------------------------- binned profile

def test_profile_normalised_and_matches_gamma_cdf():
    sp = pytest.importorskip("scipy.special")
    p = _profile()
    assert p.edges.shape == (3, 25) and p.dF.shape == p.r_core.shape == p.p_core.shape == (3, 24)
    np.testing.assert_allclose(p.dF.sum(-1), 1.0, rtol=0, atol=1e-14)
    assert np.all(p.dF >= 0) and np.all(np.diff(p.edges, axis=-1) > 0)
    np.testing.assert_array_equal(p.edges[:, 0], 0.0)
    G = sp.gammainc(p.a[:, None], 0.5 * p.edges)
    np.testing.assert_allclose(p.dF[:, :-1], np.diff(G, axis=-1)[:, :-1], rtol=1e-12, atol=1e-16)
    tail = 1.0 - G[:, -1]
    assert np.all(tail < 3e-3)                                                    # the default end holds the shower
    np.testing.assert_allclose(p.dF[:, -1], np.diff(G, axis=-1)[:, -1] + tail, rtol=1e-12)


def test_profile_mean_depth():
    p = _profile(n_long=400)
    mid = 0.5 * (p.edges[:, 1:] + p.edges[:, :-1])
    mean = (p.dF * mid).sum(-1)
    np.testing.assert_allclose(mean, p.a / 0.5, rtol=5e-3)                       # gamma mean a / b


@pytest.mark.parametrize("eps", [1e-3, 1e-2, 5e-2])
def test_containment_quantile_end(eps):
    sp = pytest.importorskip("scipy.special")
    p0, p = _profile(), _profile(containment=eps)
    assert np.all(p.edges[:, -1] <= p0.edges[:, -1])
    np.testing.assert_allclose(p.dF.sum(-1), 1.0, atol=1e-14)
    lost = 1.0 - sp.gammainc(p.a, 0.5 * p.edges[:, -1])
    assert np.all(lost > 0.5 * eps) and np.all(lost < 1.6 * eps)                  # Wilson-Hilferty quantile
    G = sp.gammainc(p.a[:, None], 0.5 * p.edges)
    np.testing.assert_allclose(p.dF, np.diff(G, axis=-1) / G[:, -1:], rtol=1e-12, atol=1e-16)
    with pytest.raises(ValueError):
        _profile(containment=0.7)


def test_head_is_on_axis_core_and_photons_have_none():
    th = 1.0
    p0, p = _profile(n_long=60), _profile(head_x0=th, n_long=60)
    np.testing.assert_allclose(p.dF.sum(-1), 1.0, atol=1e-14)
    np.testing.assert_array_equal(p.edges, p0.edges)                              # 1.5 head_x0 is inside the end
    np.testing.assert_array_equal(p.dF[1], p0.dF[1])                              # the photon has no head
    np.testing.assert_allclose(p.p_core[1], p0.p_core[1], rtol=1e-15)
    E = np.array([200.0, 20000.0])
    fh = np.minimum(EC * th, 0.5 * E) / E
    for row, f in zip((0, 2), fh):
        inside = p.edges[row, 1:] <= th                                           # bins wholly inside the head
        assert np.any(inside)
        w = np.diff(p.edges[row])[inside] / th
        np.testing.assert_allclose(p.dF[row, inside], (1 - f) * p0.dF[row, inside] + f * w, rtol=1e-13)
        core = ((1 - f) * p0.dF[row, inside] * p0.p_core[row, inside] + f * w) / p.dF[row, inside]
        np.testing.assert_allclose(p.p_core[row, inside], core, rtol=1e-13)
        assert np.all(p.p_core[row, inside] >= p0.p_core[row, inside])
    assert fh[0] == 0.25                                                          # 50 MeV of 200
    big = _profile(energy=(60.0, 60.0, 60.0), head_x0=th)                         # head capped at half the energy
    p_nohead = _profile(energy=(60.0, 60.0, 60.0))
    assert big.dF[0, 0] > p_nohead.dF[0, 0]


@pytest.mark.parametrize("n_long", [4, 24])                                    # 4: as many bins as showers
def test_per_shower_arguments_match_scalar_calls(n_long):
    E, ph = np.array([200.0, 2000.0, 20000.0, 700.0]), np.array([False, True, False, True])
    per = dict(b=np.array([0.5, 0.55, 0.6, 0.45]), z=np.array([6.0, 26.0, 82.0, 13.0]),
               tmax_shift=np.array([0.1, -0.2, 0.3, 0.0]), head_x0=np.array([0.5, 0.0, 1.0, 0.2]),
               core_scale=np.array([1.0, 1.2, 0.8, 1.1]), tail_scale=np.array([0.9, 1.0, 1.3, 1.0]),
               core_frac_scale=np.array([1.0, 0.9, 1.1, 0.7]))
    z = per.pop("z")
    p = S.shower_profile(E, EC, z, n_long=n_long, photon=ph, containment=1e-2, **per)
    for i in range(4):
        q = S.shower_profile(E[i], EC, z[i], n_long=n_long, photon=ph[i], containment=1e-2,
                             **{k: v[i] for k, v in per.items()})
        for name, a, b in zip(p._fields, p, q):
            np.testing.assert_allclose(a[i], b, rtol=1e-14, atol=1e-15, err_msg=f"{name} row {i}")


# ---------------------------------------------------------------------------------------------- lateral

def test_lateral_coefficients():
    E, z, tmax = 5000.0, 26.0, 4.0
    lnE = np.log(5.0)
    rc0, rt0, _ = S.lateral(0.0, tmax, E, z)
    assert rc0 == pytest.approx(0.0251 + 0.00319 * lnE, rel=1e-14)               # core at tau = 0
    _, rt, _ = S.lateral(0.645 * tmax, tmax, E, z)
    assert rt == pytest.approx(2 * (0.659 - 0.00309 * z), rel=1e-14)              # tail at tau = k2
    tau = 0.401 + 0.00187 * z                                                     # q = 0: p = p1 / e
    _, _, pc = S.lateral(tau * tmax, tmax, E, z)
    assert pc == pytest.approx((2.632 - 0.00094 * z) / np.e, rel=1e-14)
    t = np.linspace(0.0, 3 * tmax, 31)
    rc, rt, pc = S.lateral(t, tmax, E, z)
    assert np.all(np.diff(rc) > 0) and np.all(rt > rc) and np.all((pc >= 0) & (pc <= 1))


def test_radial_quantile_and_containment():
    q = np.array([0.01, 0.25, 0.5, 0.9, 0.999])
    R = 0.7
    np.testing.assert_allclose(S.radial_containment(R * S.radial_quantile(q), R), q, rtol=1e-13)
    assert S.radial_quantile(0.5) == 1.0                                          # half inside the scale


def test_radial_quadrature():
    p = _profile()
    radius, w = S.radial_quadrature(p, 3)
    assert radius.shape == w.shape == (3, 24, 6)
    np.testing.assert_allclose(w.sum(-1), 1.0, rtol=1e-14)
    np.testing.assert_allclose(w[..., :3].sum(-1), p.p_core, rtol=1e-14)
    np.testing.assert_allclose(radius[..., 1], p.r_core, rtol=1e-14)             # the middle node is the median
    np.testing.assert_allclose(radius[..., 4], p.r_tail, rtol=1e-14)
    p2 = _profile(core_scale=1.5, tail_scale=0.5, core_frac_scale=0.5)
    np.testing.assert_allclose(p2.r_core, 1.5 * p.r_core, rtol=1e-14)
    np.testing.assert_allclose(p2.r_tail, 0.5 * p.r_tail, rtol=1e-14)
    np.testing.assert_allclose(p2.p_core, 0.5 * p.p_core, rtol=1e-14)


# ---------------------------------------------------------------------------------------------- points

def _uniforms(shape, n, seed=1, k=4):
    rng = np.random.default_rng(seed)
    return [rng.uniform(1e-6, 1 - 1e-6, shape + (n,)) for _ in range(k)]


def test_points_fill_the_bins_like_the_profile():
    p = _profile()
    n = 4000
    u = (np.arange(n) + 0.5) / n                                                  # stratified depth uniforms
    _, u1, u2, u3 = _uniforms((3,), n)
    t, r, phi = S.profile_points(p, np.broadcast_to(u, (3, n)), u1, u2, u3)
    for row in range(3):
        counts = np.histogram(t[row], bins=p.edges[row])[0]
        assert np.all(np.abs(counts - n * p.dF[row]) <= 1.0 + 1e-9)
    assert np.all(r >= 0) and np.all((phi > 0) & (phi < 2 * np.pi))


def test_point_radius_from_its_bin():
    p = _profile()
    cdf = np.concatenate([np.zeros((3, 1)), np.cumsum(p.dF, -1)], -1)
    k = np.array([2, 7, 15])
    u_depth = (0.5 * (cdf[np.arange(3), k] + cdf[np.arange(3), k + 1]))[:, None]   # the middle of bin k
    pc = p.p_core[np.arange(3), k][:, None]
    u_core = np.concatenate([0.5 * pc, 0.5 * (1 + pc)], axis=1)                   # core, then tail
    u_radius = np.array([[0.3, 0.8]])
    t, r, _ = S.profile_points(p, np.repeat(u_depth, 2, 1), u_core, np.broadcast_to(u_radius, (3, 2)),
                               np.full((3, 2), 0.25))
    rows = np.arange(3)
    assert np.all((t[:, 0] > p.edges[rows, k]) & (t[:, 0] < p.edges[rows, k + 1]))
    np.testing.assert_allclose(r[:, 0], p.r_core[rows, k] * S.radial_quantile(0.3), rtol=1e-14)
    np.testing.assert_allclose(r[:, 1], p.r_tail[rows, k] * S.radial_quantile(0.8), rtol=1e-14)
    _, r_cut, _ = S.profile_points(p, np.repeat(u_depth, 2, 1), u_core, np.broadcast_to(u_radius, (3, 2)),
                                   np.full((3, 2), 0.25), q_max=0.5, r_cap=0.2)
    np.testing.assert_allclose(r_cut[:, 1], np.minimum(p.r_tail[rows, k] * S.radial_quantile(0.4), 0.2),
                               rtol=1e-14)


def test_basis_and_place():
    axis = np.array([[0.0, 0.0, 2.0], [1.0, 1.0, 0.0], [0.3, -0.2, 0.9]])
    d, e1, e2 = S.basis(axis)
    for v in (d, e1, e2):
        np.testing.assert_allclose(np.linalg.norm(v, axis=-1), 1.0, rtol=1e-14)
    np.testing.assert_allclose(np.einsum("ij,ij->i", d, e1), 0.0, atol=1e-15)
    np.testing.assert_allclose(np.einsum("ij,ij->i", d, e2), 0.0, atol=1e-15)
    np.testing.assert_allclose(np.cross(e1, e2), d, atol=1e-15)
    vertex = np.array([1.0, 2.0, 3.0])
    pos = S.place(np.broadcast_to(vertex, (3, 3)), axis, np.array([[2.0, 2.0]] * 3), np.array([[0.0, 1.0]] * 3),
                  np.array([[0.0, 0.5 * np.pi]] * 3), 40.0, 10.0)
    np.testing.assert_allclose(pos[:, 0], vertex + 80.0 * d, rtol=1e-14)
    np.testing.assert_allclose(pos[:, 1], vertex + 80.0 * d + 10.0 * e2, rtol=1e-14, atol=1e-13)


# ---------------------------------------------------------------------------------------------- pieces

def _pieces(energy, n=8, seed=3, **kw):
    p = _profile()
    rng = np.random.default_rng(seed)
    u = [rng.uniform(1e-6, 1 - 1e-6, (3, n)) for _ in range(6)]
    axis = np.array([[0.0, 0.0, 1.0], [0.6, 0.0, 0.8], [0.0, 1.0, 0.0]])
    vertex = np.zeros((3, 3))
    kw = dict(dict(length=4.0, dedx=2.0, theta0=0.3), **kw)
    return p, u, axis, vertex, S.track_length_pieces(p, np.asarray(energy, float), vertex, axis, 40.0, 10.0, u, **kw)


def test_pieces_energy_count_and_geometry():
    energy = np.array([20.0, 44.0, 500.0])                                        # 2.5, 5.5 and 62.5 pieces' worth
    p, u, axis, vertex, pc = _pieces(energy)
    np.testing.assert_allclose(pc.energy.sum(-1), energy, rtol=1e-14)
    np.testing.assert_array_equal(pc.active.sum(-1), [3, 6, 8])
    np.testing.assert_allclose(pc.energy[0], [8.0, 8.0, 4.0, 0, 0, 0, 0, 0], rtol=1e-14)   # 2 dE/dx L, then the rest
    np.testing.assert_allclose(pc.energy[2], 62.5, rtol=1e-14)                    # more energy than slots: each grows
    np.testing.assert_allclose(np.linalg.norm(pc.end - pc.start, axis=-1), 4.0, rtol=1e-13)
    t, r, phi = S.profile_points(p, *u[:4])
    np.testing.assert_allclose(0.5 * (pc.start + pc.end), S.place(vertex, axis, t, r, phi, 40.0, 10.0),
                               rtol=1e-13, atol=1e-12)
    np.testing.assert_array_equal(pc.depth, t)
    d = S.basis(axis)[0]
    cos = np.einsum("knj,kj->kn", (pc.end - pc.start) / 4.0, d)
    np.testing.assert_allclose(np.arccos(np.clip(cos, -1, 1)), 0.3 * np.sqrt(-2 * np.log(u[4])), rtol=1e-6,
                               atol=1e-7)
    _, _, _, _, z = _pieces(np.zeros(3))
    assert not z.active.any() and np.all(z.energy == 0)


def test_pieces_length_options_and_isotropic_slots():
    energy = np.array([20.0, 44.0, 500.0])
    _, _, _, _, pc = _pieces(energy, length=np.array([1.0, 4.0, 50.0]), min_length=2.0, max_length=10.0)
    np.testing.assert_allclose(np.linalg.norm(pc.end - pc.start, axis=-1),
                               np.broadcast_to([[2.0], [4.0], [10.0]], (3, 8)), rtol=1e-13)
    np.testing.assert_allclose(pc.energy.sum(-1), energy, rtol=1e-14)
    n = 8
    u_iso = np.tile(np.linspace(0.05, 0.95, n), (3, 1))
    p, u, axis, _, pc = _pieces(energy, n=n, iso_frac=0.5, u_iso=u_iso)
    d = S.basis(axis)[0]
    cos = np.einsum("knj,kj->kn", (pc.end - pc.start) / 4.0, d)
    iso = u_iso < 0.5
    np.testing.assert_allclose(cos[iso], (1.0 - 2.0 * u[4])[iso], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.arccos(np.clip(cos[~iso], -1, 1)), (0.3 * np.sqrt(-2 * np.log(u[4])))[~iso],
                               rtol=1e-6, atol=1e-7)
    with pytest.raises(ValueError):
        _pieces(energy, iso_frac=0.5)
