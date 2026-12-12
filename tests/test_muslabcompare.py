"""muslabcompare: muons through one slab, the world arm and the interior-arm row (no data files)."""
import numpy as np
import pytest

from hepsimkernels import materials, muslabcompare as MS


def test_slab_world_box():
    (name, P, lo, hi), = MS.slab_world(500.0)
    assert name == "G4_CONCRETE" and lo[1] == -500.0 and hi[1] == 0.0 and P.shape == (6, 4)


@pytest.mark.parametrize("sliced,tail", [(True, True), (False, True), (True, False)])
def test_fast_exits_on_the_face_and_loses_energy(sliced, tail):
    thick = 1000.0                                              # 1 m G4_CONCRETE, 230 g/cm2
    ok, p, d, pos = MS.fast(np.random.default_rng(1), 3000.0, thick, 3000, sliced=sliced, tail=tail)
    assert "G4_CONCRETE" in materials.BY_NAME
    assert ok.mean() > 0.99
    np.testing.assert_allclose(pos[ok, 1], -thick, atol=1e-6)
    assert 380.0 < np.median(3000.0 - p[ok]) < 560.0             # ~2 MeV cm2/g x 230 g/cm2, minus the momentum/energy gap
    np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0, rtol=1e-12)
    s = MS.summarise(ok, p, d, pos)
    assert s["survival"] == pytest.approx(ok.mean()) and len(s["angle_mrad_q50_q90_q99"]) == 3
    assert 5.0 < s["angle_mrad_q50_q90_q99"][0] < 40.0   # Highland ~16 mrad projected


def test_fast_repeats_for_a_seed():
    a = MS.fast(np.random.default_rng([1, 230, 3000]), 3000.0, 1000.0, 500)
    b = MS.fast(np.random.default_rng([1, 230, 3000]), 3000.0, 1000.0, 500)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_project_and_projected_width():
    pos = np.array([[0.0, -1200.0, 0.0]])
    d = np.array([[0.6, -0.8, 0.0]])
    np.testing.assert_allclose(MS.project(pos, d, 1000.0), [[-150.0, -1000.0, 0.0]])
    th = np.random.default_rng(3).normal(0.0, 1e-3, (200_000, 2))
    w, q90, q99 = MS.projected_width(th)
    assert w == pytest.approx(1.0, rel=0.01) and q90 == pytest.approx(1.645, rel=0.02)


def test_interior_row_with_a_kink_model():
    def slab_group(rng, mat, length, p, tail=True, tail_k=None):
        th = rng.normal(0.0, 2e-3, (len(p), 2))
        return np.ones(len(p), bool), p * 0.9, th, None
    g4 = np.random.default_rng(4).normal(0.0, 2e-3, (5000, 2))
    row, why = MS.interior_row(slab_group, "G4_Al", materials.ALUMINIUM, 10.0, 1000, g4, 5000,
                               np.random.default_rng(5), 20000)
    assert why is None and row["material"] == "G4_Al" and row["p_exit_frac"] == pytest.approx(0.9)
    assert row["ratio"][0] == pytest.approx(1.0, abs=0.05) and row["ratio_err"] > 0
    assert list(row)[-2:] == ["ratio", "ratio_err"]
    assert MS.interior_row(slab_group, "G4_Al", materials.ALUMINIUM, 10.0, 1000, g4[:10], 5000,
                           np.random.default_rng(5), 20000) == (None, "g4_stops")
    dead = lambda rng, mat, L, p, tail=True, tail_k=None: (np.zeros(len(p), bool), p, np.zeros((len(p), 2)), None)
    assert MS.interior_row(dead, "G4_Al", materials.ALUMINIUM, 10.0, 1000, g4, 5000,
                           np.random.default_rng(5), 20000) == (None, "fast_stops")


def test_tail_and_slicing_change_the_arm():
    """The flags reach msc_to_plane: same seed, different exit angles (q99 for the tail, |p| per band for slicing)."""
    run = lambda **kw: MS.summarise(*MS.fast(np.random.default_rng(7), 3000.0, 1000.0, 4000, **kw))
    base, notail, noslice = run(), run(tail=False), run(sliced=False)
    assert base["angle_mrad_q50_q90_q99"][2] != notail["angle_mrad_q50_q90_q99"][2]
    assert base["angle_mrad_q50_q90_q99"] != noslice["angle_mrad_q50_q90_q99"]


def test_fast_refuses_a_second_material_of_the_same_name():
    m = materials.Material("TEST_SLAB_CONC", 2.3, 135.2, {"O": 0.5, "Si": 0.5})
    MS.fast(np.random.default_rng(1), 3000.0, 10.0, 10, material=m)
    other = materials.Material("TEST_SLAB_CONC", 2.4, 135.2, {"O": 0.5, "Si": 0.5})
    with pytest.raises(ValueError, match="registered already"):
        MS.fast(np.random.default_rng(1), 3000.0, 10.0, 10, material=other)


def test_interior_row_ratio_error_uses_the_exiting_fast_muons():
    """ratio_err: relative error 0.964 / sqrt(N) per width, N = 2 projections per exiting muon, both arms."""
    def half_dead(rng, mat, length, p, tail=True, tail_k=None):
        ok = np.arange(len(p)) % 2 == 0
        return ok, p, rng.normal(0.0, 2e-3, (len(p), 2))
    g4 = np.random.default_rng(4).normal(0.0, 2e-3, (5000, 2))
    row, _ = MS.interior_row(half_dead, "G4_Al", materials.ALUMINIUM, 10.0, 1000, g4, 5000,
                             np.random.default_rng(5), 20000)
    want = row["ratio"][0] * MS.WIDTH_REL_ERR * np.sqrt(1 / 10000 + 1 / 20000)
    assert row["ratio_err"] == pytest.approx(want, rel=1e-12)
