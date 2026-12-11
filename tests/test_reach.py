"""reach (required margins, entries, range table) and its device twin reach_jax: analytic cases, the margin/entry
consistency that defines the margin, and float64 agreement of the twin with the NumPy reference (float32 in a
subprocess)."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hepsimkernels import reach as R                                        # noqa: E402
import example_materials as EM                                              # noqa: E402

BOX = (np.array([-100.0, -50.0, -200.0]), np.array([100.0, 50.0, 200.0]))
CYL = dict(center=np.array([10.0, -20.0, 300.0]), axis=2, radius=80.0, half=150.0)


def lines(n, seed, spread=2000.0):
    rng = np.random.default_rng(seed)
    o = rng.uniform(-spread, spread, (n, 3))
    tgt = rng.uniform(-300.0, 300.0, (n, 3))
    d = tgt - o + rng.normal(0, 200.0, (n, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    d[:5] = [[1, 0, 0], [0, -1, 0], [0, 0, 1], [0, 1, 0], [-1, 0, 0]]      # axis-parallel lines (flat slabs)
    return o, d


def test_box_margin_analytic():
    o = np.array([[0.0, 500.0, 0.0], [130.0, 500.0, 0.0], [0.0, 500.0, 0.0], [0.0, 500.0, 0.0]])
    d = np.array([[0.0, -1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    m = R.box_required_margin(o, d, *BOX)
    # straight through the middle: the box shrunk by 50 loses its y thickness (the slab the line runs along)
    assert m[0] == -50.0 and m[1] == 30.0
    assert m[2] == 450.0                   # pointing away: the start point's distance to the box
    assert m[3] == 450.0                   # parallel to x above the box: its y distance


def test_cylinder_margin_analytic():
    c = CYL["center"]
    o = np.array([c + [0.0, 1000.0, 0.0], c + [120.0, 1000.0, 0.0], c + [0.0, 0.0, 400.0]])
    d = np.array([[0.0, -1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    m = R.cylinder_required_margin(o, d, **CYL)
    assert np.allclose(m, [-80.0, 40.0, 250.0], atol=1e-6)


@pytest.mark.parametrize("kind", ["box", "cylinder"])
def test_margin_is_the_entry_threshold(kind):
    """The segment meets the grown envelope (finite entry) exactly when the margin is at least m*."""
    o, d = lines(3000, 1)
    if kind == "box":
        m = R.box_required_margin(o, d, *BOX)
        ent = lambda mm: R.box_entry(o, d, *BOX, mm)                                   # noqa: E731
    else:
        m = R.cylinder_required_margin(o, d, **CYL)
        ent = lambda mm: R.cylinder_entry(o, d, **CYL, m=mm)                            # noqa: E731
    assert np.all(np.isfinite(ent(m + 1e-3)))
    assert not np.any(np.isfinite(ent(m - 1e-3)))


def test_bounded_cylinder_margin():
    o, d = lines(2000, 2, spread=3e4)
    exact = R.cylinder_required_margin(o, d, **CYL)
    got = R.cylinder_required_margin_bounded(o, d, **CYL, exact_up_to=1e4)
    lo, hi = R.cylinder_bounds(**CYL)
    box = R.box_required_margin(o, d, lo, hi)
    near = box <= 1e4
    assert near.any() and (~near).any()
    assert np.array_equal(got[near], exact[near]) and np.array_equal(got[~near], box[~near])
    assert np.all(box <= exact + 1e-6)                                     # the box margin is a lower bound


def test_range_table():
    rt = R.RangeTable(EM.CONCRETE_MARS, densities={"Unknown": 2 * EM.CONCRETE_MARS.rho, "Vacuum": 0.0})
    tk = np.array([10.0, 100.0, 1000.0, 1e4])
    r = rt.range_of(tk)
    assert np.all(np.diff(r) > 0)
    assert np.allclose(rt.ke_after(tk, np.zeros(4)), tk, rtol=1e-9)
    assert np.all(rt.ke_after(tk, r * 1.0001) == -1.0)
    assert rt.scale(EM.CONCRETE_MARS.name) == 1.0 and rt.scale("Unknown") == 2.0 and rt.unknown == {"Unknown"}
    assert rt.scale("Vacuum") == 0.0 and rt.unknown == {"Unknown", "Vacuum"}       # a known zero density is kept
    # range of a 1 GeV muon in concrete: about 1 GeV / 2 MeV cm^2/g ~ 5e2 g/cm^2, / 2.35 g/cm3 ~ 2 m
    assert 1500.0 < rt.range_of(1000.0) < 2500.0


def test_empty_batch():
    z = np.zeros((0, 3))
    assert R.box_required_margin(z, z, *BOX).shape == (0,) and R.box_entry(z, z, *BOX, 1.0).shape == (0,)
    assert R.cylinder_required_margin(z, z, **CYL).shape == (0,) and R.cylinder_entry(z, z, **CYL, m=1.0).shape == (0,)


def test_cylinder_shrunk_below_zero():
    """A margin that makes the radius or the half length negative leaves nothing to enter."""
    o, d = lines(2000, 7)
    c = CYL["center"]
    o[:5] = c + [[0.0, 0.0, -400.0], [1.0, 0.0, -400.0], [0.0, 400.0, 0.0], [0.0, 0.0, 0.0], [5.0, 5.0, 5.0]]
    d[:5] = [[0, 0, 1], [0, 0, 1], [0, -1, 0], [1, 0, 0], [0, 0, 1]]
    assert np.isfinite(R.cylinder_entry(o, d, **CYL, m=-79.0)[:2]).all()
    assert np.isinf(R.cylinder_entry(o, d, **CYL, m=-100.0)).all()            # radius -20, half length 50
    assert np.isinf(R.cylinder_entry(o, d, **dict(CYL, half=30.0), m=-40.0)).all()   # radius 40, half length -10


def same(got, ref):
    """float64 twin agreement: the same infinities and close values (XLA may contract a multiply-add, and the
    cylinder's ternary search may then take the other branch once: 1e-5 mm)."""
    got, ref = np.asarray(got), np.asarray(ref)
    fin = np.isfinite(ref)
    return (got.shape == ref.shape and np.array_equal(np.isfinite(got), fin) and np.array_equal(got[~fin], ref[~fin])
            and np.allclose(got[fin], ref[fin], rtol=1e-12, atol=1e-5))


# --------------------------------------------------------------------------------------------- device twin
def _cyl_pack():
    from hepsimkernels import reach_jax as RJ
    cyls = [CYL, dict(center=np.array([0.0, 0.0, -500.0]), axis=0, radius=40.0, half=600.0),
            dict(center=np.array([-300.0, 200.0, 0.0]), axis=1, radius=120.0, half=30.0)]
    return cyls, RJ.pack_cylinders([c["center"] for c in cyls], [c["axis"] for c in cyls],
                                   [c["radius"] for c in cyls], [c["half"] for c in cyls])


def test_device_twin_float64():
    pytest.importorskip("jax")
    from hepsimkernels import reach_jax as RJ
    o, d = lines(2500, 3)
    lo = np.stack([BOX[0], BOX[0] + 1000.0]); hi = np.stack([BOX[1], BOX[1] + 1200.0])   # noqa: E702
    got = np.asarray(RJ.box_required_margin(o, d, lo, hi))
    ref = np.stack([R.box_required_margin(o, d, lo[e], hi[e]) for e in range(2)], 1)
    assert same(got, ref)
    mvec = np.abs(ref[:, 0]) + 10.0
    got = np.asarray(RJ.box_entry(o, d, lo, hi, mvec))
    ref = np.stack([R.box_entry(o, d, lo[e], hi[e], mvec) for e in range(2)], 1)
    assert same(got, ref)
    cyls, pk = _cyl_pack()
    center, tr, axis, radius, half, clo, chi = pk
    got = np.asarray(RJ.cylinder_required_margin(o, d, center, tr, axis, radius, half))
    ref = np.stack([R.cylinder_required_margin(o, d, **c) for c in cyls], 1)
    assert same(got, ref)
    got = np.asarray(RJ.cylinder_required_margin_bounded(o, d, center, tr, axis, radius, half, clo, chi, 500.0))
    ref = np.stack([R.cylinder_required_margin_bounded(o, d, **c, exact_up_to=500.0) for c in cyls], 1)
    assert same(got, ref)
    got = np.asarray(RJ.cylinder_entry(o, d, center, tr, axis, radius, half, 25.0))
    ref = np.stack([R.cylinder_entry(o, d, **c, m=25.0) for c in cyls], 1)
    assert same(got, ref)
    gm = np.asarray(RJ.group_min(np.asarray(got), np.array([1, 0, 1]), 3))
    assert np.array_equal(gm[:, 1], np.minimum(got[:, 0], got[:, 2])) and np.array_equal(gm[:, 0], got[:, 1])
    assert np.all(np.isinf(gm[:, 2]))
    with pytest.raises(ValueError):
        RJ.group_min(np.asarray(got), np.array([1, 0, 3]), 3)


def test_device_edge_cases_float64():
    pytest.importorskip("jax")
    from hepsimkernels import reach_jax as RJ
    z = np.zeros((0, 3))
    lo, hi = BOX[0][None], BOX[1][None]
    assert np.asarray(RJ.box_required_margin(z, z, lo, hi)).shape == (0, 1)
    cyls, pk = _cyl_pack()
    o, d = lines(2000, 7)
    for m in (-100.0, -45.0):          # radius or half length of each cylinder below zero for one of the two
        got = np.asarray(RJ.cylinder_entry(o, d, *pk[:5], m))
        ref = np.stack([R.cylinder_entry(o, d, **c, m=m) for c in cyls], 1)
        assert same(got, ref)
    per_env = np.array([[25.0, 5.0, 60.0]])                              # [1, E]: one margin per envelope
    got = np.asarray(RJ.cylinder_entry(o, d, *pk[:5], per_env))
    ref = np.stack([R.cylinder_entry(o, d, **c, m=per_env[0, e]) for e, c in enumerate(cyls)], 1)
    assert same(got, ref)


def test_device_range_float64():
    pytest.importorskip("jax")
    from hepsimkernels import reach_jax as RJ
    rt = R.RangeTable(EM.CONCRETE_MARS)
    rng = np.random.default_rng(4)
    tk = rng.uniform(0.5, 5e4, 3000)
    L = rng.uniform(0, 4e3, (3000, 3)); t = L.sum(1) + rng.uniform(0, 1e4, 3000)
    sc = rt.scales([EM.CONCRETE_MARS.name, EM.MILD_STEEL.name, "G4_AIR"])
    assert not rt.unknown
    eq_loop = np.zeros(3000)
    solid = np.zeros(3000)
    for j in range(3):
        solid += L[:, j]
        eq_loop += sc[j] * L[:, j]
    eq_loop = eq_loop + rt.scale("G4_AIR") * np.clip(t - solid, 0, None)
    eq_ref = R.equivalent_length(L, sc, t, rt.scale("G4_AIR"))
    assert np.array_equal(eq_ref, eq_loop)
    eq = np.asarray(RJ.equivalent_length(L, sc, t, rt.scale("G4_AIR")))
    assert same(eq, eq_ref)
    assert same(RJ.ke_after(tk, eq, rt.tk, rt.r), rt.ke_after(tk, eq_ref))


FLOAT32_CHECK = r'''
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from hepsimkernels import precision as dprec, reach as R, reach_jax as RJ
import example_materials as EM
from test_reach import lines, BOX, CYL, _cyl_pack
assert dprec.SINGLE
o, d = lines(2500, 5)
o32, d32 = o.astype(np.float32), d.astype(np.float32)
got = np.asarray(RJ.box_required_margin(o, d, BOX[0][None], BOX[1][None]))[:, 0]
assert got.dtype == np.float32
ref = R.box_required_margin(o32, d32, *BOX)
err = np.abs(got - ref) - (5e-3 + 1e-5 * np.abs(ref))
assert err.max() <= 0, err.max()
cyls, pk = _cyl_pack()
center, tr, axis, radius, half, clo, chi = pk
got = np.asarray(RJ.cylinder_required_margin(o, d, *pk[:5]))
ref = np.stack([R.cylinder_required_margin(o, d, **c) for c in cyls], 1)
# the float32 ternary search resolves t to ulp(t_max) ~ 0.06 mm
assert got.dtype == np.float32 and np.abs(got - ref).max() < 0.05, np.abs(got - ref).max()
got = np.asarray(RJ.cylinder_required_margin_bounded(o, d, *pk[:5], clo, chi, 500.0))
ref = np.stack([R.cylinder_required_margin_bounded(o, d, **c, exact_up_to=500.0) for c in cyls], 1)
boxm = np.stack([R.box_required_margin(o, d, clo[e], chi[e]) for e in range(len(cyls))], 1)
keep = np.abs(boxm - 500.0) > 0.1                       # the exact/box selection may flip right at the threshold
assert got.dtype == np.float32 and np.abs(got - ref)[keep].max() < 0.05, np.abs(got - ref)[keep].max()
got = np.asarray(RJ.cylinder_entry(o, d, *pk[:5], 25.0))
ref = np.stack([R.cylinder_entry(o, d, **c, m=25.0) for c in cyls], 1)
assert got.dtype == np.float32
fin = np.isfinite(got) & np.isfinite(ref)
assert (np.isfinite(got) != np.isfinite(ref)).mean() <= 1e-3      # grazing lines may flip
diff = np.abs(got - ref)[fin]
assert np.quantile(diff, 0.999) < 1e-2 and diff.max() < 1.0, (np.quantile(diff, 0.999), diff.max())
gm = np.asarray(RJ.group_min(got, np.array([1, 0, 1]), 2))
assert gm.dtype == np.float32 and np.array_equal(gm[:, 1], np.minimum(got[:, 0], got[:, 2]))
rng = np.random.default_rng(4)
L = rng.uniform(0, 4e3, (3000, 3)); t = L.sum(1) + rng.uniform(0, 1e4, 3000)
rt = R.RangeTable(EM.CONCRETE_MARS)
sc = rt.scales([EM.CONCRETE_MARS.name, EM.MILD_STEEL.name, "G4_AIR"])
eq = np.asarray(RJ.equivalent_length(L, sc, t, rt.scale("G4_AIR")))
eq_ref = R.equivalent_length(L, sc, t, rt.scale("G4_AIR"))
assert eq.dtype == np.float32 and np.allclose(eq, eq_ref, rtol=1e-5, atol=1e-2), np.abs(eq - eq_ref).max()
m = np.asarray(RJ.box_required_margin(o, d, BOX[0][None], BOX[1][None]))[:, 0]
assert np.all(np.isfinite(np.asarray(RJ.box_entry(o, d, BOX[0][None], BOX[1][None], m + 0.05))))
tk = np.array([10.0, 100.0, 1000.0])
assert np.allclose(np.asarray(RJ.ke_after(tk, np.array([1.0, 10.0, 100.0]), rt.tk, rt.r)),
                   rt.ke_after(tk, np.array([1.0, 10.0, 100.0])), rtol=1e-4)
print("ok")
'''


def test_device_float32():
    pytest.importorskip("jax")
    env = dict(os.environ, HEPSIMK_DEVICE_FLOAT="float32", PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "tests")]))
    out = subprocess.run([sys.executable, "-c", FLOAT32_CHECK, str(ROOT / "tests")], env=env, capture_output=True,
                         text=True, timeout=900)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr[-3000:]
