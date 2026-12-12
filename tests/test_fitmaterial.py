"""fitmaterial (MatEnv / DetMaterial deterministic material effects): the MatEnv list reader on synthetic lists, the
derived constants against independent formulas and the Geant4-matched eloss model, and the NumPy reference against
the JAX twin (float64 here, float32 in a subprocess: the device float is read at import)."""
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hepsimkernels import eloss as E                                       # noqa: E402
from hepsimkernels import fitmaterial as F                                 # noqa: E402
from hepsimkernels import materials as MAT                                 # noqa: E402

# Synthetic MatEnv lists in the MatEnv text formats (element values from the PDG tables; no experiment's file).
ELEMENTS = """\
# synthetic element list for the tests
Elements_list
Hydrogen H 1 1.00794 2 H1 0.99985 H2 0.00015
Carbon C 6 12.0107 0
Oxygen O 8 15.9994 0
Aluminium Al 13 26.9815 0
Argon Ar 18 39.948 0
Tungsten W 74 183.84 0
"""
MATERIALS = """\
# synthetic material list for the tests
Materials_list
# name density zeff aeff ncomp [w comp flag] radlen intlen refidx temp press state [tcut] [elossmode]
Aluminum 2.699 13 26.98 1 1.0 Aluminium 0 -1 0 0 0 1 solid
Mylar 1.40 0 0 -3 5 Carbon 0 4 Hydrogen 0 2 Oxygen 0 -1 0 0 0 1 solid
Polystyrene 1.06 0 0 -2 8 Carbon 0 8 Hydrogen 0 43.79 0 0 0 1 solid 0.001 mpv
ArCO2 0.0017 0 0 3 0.8 Argon 0 0.1455 Oxygen 0 0.0545 Carbon 0 -1 0 0 20 1 gas moyalmean
WMylar 19.0 0 0 2 0.99 Tungsten 0 0.01 Mylar 1 -1 0 0 0 1 solid
Hgas 0.0000899 0 0 1 1.0 Hydrogen 0 -1 0 0 0 1 gas
"""
CFG = dict(elossmode=1, solid=0.999999, gas=0.9999999, ebrems=0.03)
MMU = 105.6583755


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    d = tmp_path_factory.mktemp("matenv")
    (d / "ElementsList.data").write_text(ELEMENTS)
    (d / "MaterialsList.data").write_text(MATERIALS)
    return F.MatEnv.from_dir(str(d))


def test_reader(db):
    assert set(db.elements) == {"Hydrogen", "Carbon", "Oxygen", "Aluminium", "Argon", "Tungsten"}
    assert db.elements["Hydrogen"] == (1, 1.00794)                    # isotope tokens skipped
    assert set(db.materials) == {"Aluminum", "Mylar", "Polystyrene", "ArCO2", "WMylar", "Hgas"}
    assert db.materials["Aluminum"]["elossmode"] == -1
    assert db.materials["Polystyrene"]["elossmode"] == 0               # tcut token skipped, mode read
    assert db.materials["ArCO2"]["elossmode"] == 1
    assert db.material("Aluminum") is db.material("Aluminum")          # cached


def test_compositions(db):
    my = db.material("Mylar")                                           # atom counts -> mass fractions
    a = np.array([5 * 12.0107, 4 * 1.00794, 2 * 15.9994])
    np.testing.assert_allclose(my.fractions, a / a.sum(), rtol=1e-15)
    w = db.material("WMylar")                                           # a material component expands to elements
    assert [e.Z for e in w.elements] == [74.0, 6.0, 1.0, 8.0]
    np.testing.assert_allclose(sum(w.fractions), 1.0, rtol=1e-14)
    np.testing.assert_allclose(w.fractions[1:], 0.01 * np.asarray(my.fractions), rtol=1e-15)
    with pytest.raises(ValueError):
        db.material("Hgas")                                             # H / He gas special case not provided


def test_derived_constants(db):
    al = db.material("Aluminum")
    assert al.meanExciEnergy == pytest.approx(16e-6 * 13 ** 0.9, rel=1e-14)      # 16 Z^0.9 eV
    x0_mm = F.det_material(al, **CFG)
    x0_mm = x0_mm["radthick"] / x0_mm["density"]
    assert x0_mm == pytest.approx(E.radiation_length_mm(MAT.ALUMINIUM), rel=5e-3)  # Tsai vs Dahl: same X0
    ps = F.det_material(db.material("Polystyrene"), **CFG)
    assert ps["radthick"] / ps["density"] == pytest.approx(437.9 / 1.06, rel=1e-12)  # explicit radlen (g/cm2)
    assert ps["elossmode"] == 0 and F.det_material(al, **CFG)["elossmode"] == 1       # list mode wins
    gas = F.det_material(db.material("ArCO2"), **CFG)
    assert gas["scatterfrac"] == CFG["gas"] and F.det_material(al, **CFG)["scatterfrac"] == CFG["solid"]


def test_density_effect_vs_eloss(db):
    """Far above x1 both parametrisations are 2 ln10 x - C; C differs only through I (MatEnv 16 Z^0.9 eV vs the
    NIST 166 eV of G4_Al), here by 2 ln(166 / 160.8) = 0.064."""
    M = F.det_material(db.material("Aluminum"), **CFG)
    bg2 = np.array([1e8, 1e10])
    np.testing.assert_allclose(F.density_correction(M, bg2), E.density_correction(MAT.ALUMINIUM, bg2), atol=0.1)


def test_mpv_vs_formula_and_eloss(db):
    """The MPV equals the PDG Landau-Vavilov expression (independent transcription) and lies below the mean
    restricted loss of eloss for a thin layer (MPV < mean); the Moyal mean lies between them for 1 mm Al."""
    M = F.det_material(db.material("Aluminum"), **CFG)
    p = np.array([200.0, 1000.0, 1e4])
    L = 1.0
    b = p / np.sqrt(p * p + MMU * MMU)
    g = np.sqrt(p * p + MMU * MMU) / MMU
    xi = 0.153536e2 * M["za"] * M["density"] * L / b ** 2
    sh = F.shell_correction(M, b * b * g * g, g - 1)
    ref = xi * (np.log(2 * F.ME * b * b * g * g / M["eexc"]) + np.log(xi / M["eexc"]) + 0.2 - b * b
                - F.density_correction(M, b * b * g * g) - sh)
    np.testing.assert_allclose(-F.mpv(M, p, L, MMU), ref, rtol=1e-13)
    mean = E.dedx_restricted(MAT.ALUMINIUM, p, 1e9) * L
    moyal = -F.energy_loss(M, p, L, MMU)                                # elossmode 1: Moyal mean
    assert np.all(-F.mpv(M, p, L, MMU) < moyal) and np.all(moyal < mean)
    assert np.all(-F.mpv(M, p, L, MMU) > 0.5 * mean)


def test_edges_and_electrons(db):
    M = F.det_material(db.material("Mylar"), **CFG)
    assert F.energy_loss(M, 0.0, 1.0, MMU) == 0.0
    assert F.energy_loss_var(M, -1.0, 1.0, MMU) == 0.0
    assert F.scatter_angle_var(M, 0.0, 1.0, MMU) == 1.0
    p, L = 100.0, 0.5
    rad = F.energy_loss(M, p, L, F.ME) - F.energy_loss(M, p, L, F.ME + 2e-3)   # radiative part only for electrons
    assert F.energy_loss(M, p, L, F.ME + 2e-3) < 0
    assert rad < 0
    assert F.radiation_fraction(M, 10.0) == pytest.approx(10.0 * M["density"] / M["radthick"])


def test_scatter_vs_highland(db):
    """The Lynch-Dahl width with scatterfrac 0.98 (their recommended core fraction) is within 15 % of Highland for a
    few % X0 (muons, Al)."""
    M = F.det_material(db.material("Aluminum"), **{**CFG, "solid": 0.98})
    p = np.array([100.0, 300.0, 1000.0])
    L = 0.03 * M["radthick"] / M["density"]
    th = np.sqrt(F.scatter_angle_var(M, p, L, MMU))
    np.testing.assert_allclose(th, E.highland_theta0(p, 0.03), rtol=0.15)


def _tol(M, fn, P, L, mass, rtol):
    """Allowed |difference|: rtol of the value, and for the MPV-based losses rtol of 30 xi as well (the MPV's
    bracket, a sum of logs of size ~20, can cancel to near zero for thin layers)."""
    ref = getattr(F, fn)(M, P, L, mass)
    tol = rtol * np.abs(ref)
    if fn in ("energy_loss", "mpv"):
        tol = tol + rtol * 30 * F.xi(M, F.beta(P, mass), L)
    return ref, tol


def _grid():
    p = np.geomspace(2.0, 5e4, 41)
    L = np.array([0.01, 0.3, 2.0, 25.0])
    P, LL = np.meshgrid(p, L, indexing="ij")
    return P.ravel(), LL.ravel()


NAMES = ("Aluminum", "Mylar", "Polystyrene", "ArCO2", "WMylar")
FUNCS = ("energy_loss", "energy_loss_var", "scatter_angle_var", "mpv")


def test_jax_float64_matches_numpy(db):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from hepsimkernels import fitmaterial_jax as FJ
    P, L = _grid()
    for name in NAMES:
        M = F.det_material(db.material(name), **CFG)
        for mass in (MMU, F.ME, 139.57):
            for fn in FUNCS:
                ref, tol = _tol(M, fn, P, L, mass, 1e-12)
                got = jax.jit(lambda p, l, fn=fn, mass=mass: getattr(FJ, fn)(M, p, l, mass))(jnp.asarray(P),
                                                                                                jnp.asarray(L))
                assert got.dtype == jnp.float64
                bad = ~(np.abs(np.asarray(got) - ref) <= tol)
                assert not bad.any(), (name, fn, mass, P[bad][:3], L[bad][:3], np.asarray(got)[bad][:3], ref[bad][:3])
        np.testing.assert_allclose(np.asarray(FJ.radiation_fraction(M, jnp.asarray(L))),
                                   F.radiation_fraction(M, L), rtol=1e-15)


# ops each function routes through (muons at 300 and 1000 MeV/c in Al: x0 < x < x1, so the density term's pow runs)
USES = {"mpv": {"g", "m", "dv", "pow", "sqrt", "log"}, "energy_loss": {"g", "m", "dv", "pow", "sqrt", "log"},
        "energy_loss_var": {"g", "m", "dv", "sqrt"}, "scatter_angle_var": {"g", "m", "dv", "sqrt", "log"}}


def test_jax_ops_hook(db):
    """Every product, quotient, power, sqrt and log goes through the ops namespace: perturbing one Ops field at a
    time by a factor 1 + 1e-6 changes the output of every function that uses that operation (a bypassed operation
    would leave it unchanged) and leaves the others bit for bit."""
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from hepsimkernels import fitmaterial_jax as FJ
    M = F.det_material(db.material("Aluminum"), **CFG)
    assert FJ.Ops(*FJ.PLAIN[:5]).log is jnp.log                         # five-field Ops keep jnp.log
    p, L = jnp.asarray([300.0, 1000.0]), jnp.asarray([1.0, 2.0])
    k = 1 + 1e-6

    def bumped(name):
        f = getattr(FJ.PLAIN, name)
        return FJ.PLAIN._replace(**{name: lambda *a: f(*a) * k})
    for op in FJ.Ops._fields:
        ops = bumped(op)
        for fn, uses in USES.items():
            a = np.asarray(getattr(FJ, fn)(M, p, L, MMU, ops))
            b = np.asarray(getattr(FJ, fn)(M, p, L, MMU))
            if op in uses:
                assert np.all(a != b), (op, fn)
            else:
                np.testing.assert_array_equal(a, b, err_msg=f"{op} {fn}")
        r = np.asarray(FJ.radiation_fraction(M, L, ops)) != np.asarray(FJ.radiation_fraction(M, L))
        assert bool(np.all(r)) == (op in ("g", "dv")), op


def test_scatter_angle_var_at_zero_path(db):
    """pathlen 0 with mom > 0: (1 + v) log(1 + v) / v is 0 / 0; DetMaterial's std::max(0.0, NaN) gives 0."""
    for name in ("Aluminum", "ArCO2"):
        M = F.det_material(db.material(name), **CFG)
        np.testing.assert_array_equal(F.scatter_angle_var(M, np.array([50.0, 300.0]), 0.0, MMU), [0.0, 0.0])
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from hepsimkernels import fitmaterial_jax as FJ
    jax.config.update("jax_enable_x64", True)
    M = F.det_material(db.material("Aluminum"), **CFG)
    out = jax.jit(lambda p, l: FJ.scatter_angle_var(M, p, l, MMU))(jnp.asarray([50.0, 300.0]), jnp.zeros(2))
    np.testing.assert_array_equal(np.asarray(out), [0.0, 0.0])


def _integral(f, y, n=20001):
    """Composite Simpson integral of f over [0, y] (exact for the polynomials here up to rounding)."""
    t = np.linspace(0.0, y, n)
    w = np.ones(n)
    w[1:-1:2], w[2:-1:2] = 4.0, 2.0
    return float(np.sum(w * f(t)) * (y / (n - 1)) / 3.0)


def test_erad_models(db):
    """Electron radiative loss per radiation length against the brems spectrum k dsigma/dk ~ 4/3 - 4/3 y + y^2
    that eradvar integrates: default (KinKal v3.10.0) erad = int_0^ymax of it, eradvar = int of y times it; the
    legacy model (KinKal before v3.10.0) is 4y - 2y^2 + y^3, three times the default."""
    spec = lambda y: 4.0 / 3.0 - 4.0 * y / 3.0 + y * y
    mp = db.material("Mylar")
    for ymax in (0.03, 0.2, 0.5, 1.0):
        cfg = {**CFG, "ebrems": ymax}
        d, leg = F.det_material(mp, **cfg), F.det_material(mp, **cfg, erad_model="legacy")
        inv = d["density"] / d["radthick"]
        assert d["erad"] / inv == pytest.approx(_integral(spec, ymax), rel=1e-12)
        assert d["eradvar"] / inv ** 2 == pytest.approx(_integral(lambda y: y * spec(y), ymax), rel=1e-12)
        assert leg["erad"] / inv == pytest.approx(4 * ymax - 2 * ymax ** 2 + ymax ** 3, rel=1e-15)
        assert leg["erad"] == pytest.approx(3 * d["erad"], rel=1e-14)
        assert leg["eradvar"] == d["eradvar"]
        assert F.det_material(mp, **cfg, erad_model="kinkal_v3_10")["erad"] == d["erad"]
    p, L = 100.0, 0.5
    for model in ("kinkal_v3_10", "legacy"):
        M = F.det_material(mp, **CFG, erad_model=model)
        rad = F.energy_loss(M, p, L, F.ME) - F.energy_loss({**M, "erad": 0.0}, p, L, F.ME)
        assert rad == pytest.approx(-p * L * M["erad"], rel=1e-9)
    with pytest.raises(ValueError):
        F.det_material(mp, **CFG, erad_model="v3_09")


def test_validation_errors(db, tmp_path):
    for bad in (2, 3, -1, "1"):
        with pytest.raises(ValueError):
            F.det_material(db.material("Aluminum"), **{**CFG, "elossmode": bad})
    (tmp_path / "e.data").write_text(ELEMENTS)
    (tmp_path / "m.data").write_text("Materials_list\nAl2 2.7 0 0 1 1.0 Aluminium 0 -1 0 0 0 1 solid bogus\n")
    with pytest.raises(ValueError, match="bogus"):
        F.MatEnv(str(tmp_path / "e.data"), str(tmp_path / "m.data"))
    (tmp_path / "m2.data").write_text("Materials_list\nAl3 2.7 0 0 1 1.0 Aluminium 0 -1 0 0 0 1 solid bethemean\n")
    db2 = F.MatEnv(str(tmp_path / "e.data"), str(tmp_path / "m2.data"))
    with pytest.raises(ValueError, match="bethemean"):
        F.det_material(db2.material("Al3"), **CFG)


FLOAT32 = r'''
import os, sys
import numpy as np
sys.path.insert(0, os.environ["PYTHONPATH"])
from hepsimkernels import precision as dprec
assert dprec.NAME == "float32"
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from hepsimkernels import fitmaterial as F, fitmaterial_jax as FJ
db = F.MatEnv.from_dir(DIR)
out = {}
p = np.geomspace(2.0, 5e4, 41)
L = np.array([0.01, 0.3, 2.0, 25.0])
P, LL = [a.ravel() for a in np.meshgrid(p, L, indexing="ij")]
for name in ("Aluminum", "Mylar", "Polystyrene", "ArCO2", "WMylar"):
    M = F.det_material(db.material(name), elossmode=1, solid=0.999999, gas=0.9999999, ebrems=0.03)
    for mass in (105.6583755, 0.51099891):
        for fn in ("energy_loss", "energy_loss_var", "scatter_angle_var"):
            k = dprec.jit(lambda p, l, fn=fn, M=M, mass=mass: getattr(FJ, fn)(M, p, l, mass))
            r = k(dprec.dev(jnp.asarray(P)), dprec.dev(jnp.asarray(LL)))
            assert r.dtype == jnp.float32, r.dtype
            out[f"{name}|{fn}|{mass}"] = np.asarray(r)
np.savez(OUT, **out)
print("ok")
'''


def test_float32_mode_matches_float64(db, tmp_path):
    pytest.importorskip("jax")
    d = tmp_path / "lists"
    d.mkdir()
    (d / "ElementsList.data").write_text(ELEMENTS)
    (d / "MaterialsList.data").write_text(MATERIALS)
    env = {k: v for k, v in os.environ.items() if k != "HEPSIMK_DEVICE_FLOAT"}
    env["PYTHONPATH"] = str(ROOT)
    env["HEPSIMK_DEVICE_FLOAT"] = "float32"
    out = tmp_path / "f32.npz"
    r = subprocess.run([sys.executable, "-c", f"OUT = {str(out)!r}\nDIR = {str(d)!r}\n" + FLOAT32], env=env,
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]
    a = np.load(out)
    P, L = _grid()
    for key in a.files:
        name, fn, mass = key.split("|")
        M = F.det_material(db.material(name), **CFG)
        ref, tol = _tol(M, fn, P, L, float(mass), 3e-5)
        bad = ~(np.abs(a[key].astype(np.float64) - ref) <= tol)
        assert not bad.any(), (key, P[bad][:3], L[bad][:3], a[key][bad][:3], ref[bad][:3])
