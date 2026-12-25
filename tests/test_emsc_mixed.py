"""Unit tests: the mixed multiple-scattering model (hepsimkernels.emsc_mixed), emsc before EM option 4.

The model's tests as they were for emsc, and its values frozen: GOLDEN, CONSTANTS, PARTS, MOTT_SHA256 and DRAWS hold
what emsc printed at the commit before option 4 replaced it (c1606ea), which emsc_mixed must keep. The comparisons are
to rtol 1e-13 (a near-freeze that tolerates libm differences between machines), the constants, the Mott table bytes
and the accept flags exactly; the fixed-seed draws also depend on NumPy's Generator streams."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hepsimkernels import emsc_mixed as E                                  # noqa: E402
from hepsimkernels import materials as M                                   # noqa: E402

AL, W = M.BY_NAME["G4_Al"], M.BY_NAME["G4_W"]
TCUT = 0.0341


def test_screening_is_twice_moliere_at_high_energy():
    # light-particle screening of G4WentzelOKandVIxSection: 2 A_Moliere (the 3.76 term times sqrt(tau/(tau+Z^2/3)))
    T, z = 1000.0, 13
    p2 = T * (T + 2 * E.ME)
    a_mol = 0.25 * (E.ALPHA * E.ME * z ** (1 / 3) / 0.88534) ** 2 / p2 * (1.13 + 3.76 * (E.ALPHA * z) ** 2)
    assert E.screening([z], [T])[0, 0] == pytest.approx(2 * a_mol, rel=2e-3)


def test_transport_xsec_splits_into_soft_and_hard():
    T = np.array([0.5, 5.0, 105.0])
    uc = E.u_cut(AL, T, TCUT)
    full = E.transport_xsec(AL, T, 2.0, TCUT)
    soft = E.transport_xsec(AL, T, uc, TCUT)
    assert np.all((0 < soft) & (soft < full))
    # hard (Rutherford) rate at u_c is Sigma_1 / C1 by construction
    z, n, a = E.elements(AL)
    s = E.screening(z, T)[0]
    k = n[0] * E.COEFF * z[0] * (T + E.ME) ** 2 / (T * (T + 2 * E.ME)) ** 2
    ue = E.u_electron(T, TCUT)
    rate = k * z[0] * (1 / (uc + s) - 1 / (2 + s)) + np.where(ue > uc, k * (1 / (uc + s) - 1 / (ue + s)), 0)
    assert rate == pytest.approx(full / E.C1, rel=0.02)


def test_lambda1_against_highland_scale():
    # Lewis: <theta^2> ~ 2 L / lambda_1 exceeds the Highland core (13.6 / p)^2 x / X0 by the single-scattering tail
    L, p = 1.0, np.sqrt(105.0 * (105.0 + 2 * E.ME))
    th2 = 2 * L / E.lambda1(AL, 105.0, TCUT)[0]
    hl = 2 * (13.6 / p) ** 2 * (L / 88.97) * (1 + 0.038 * np.log(L / 88.97)) ** 2
    assert 1.0 < th2 / hl < 2.0


def test_mean_cosine_follows_lewis():
    # fixed energy, no loss: soft steps plus Poisson hard collisions give <cos theta> = exp(-s Sigma_1) up to Mott
    rng = np.random.default_rng(3)
    n, T, h, nstep = 100_000, 20.0, 0.05, 20
    uc = E.u_cut(AL, np.full(n, T), TCUT)
    d = np.tile([0.0, 0.0, 1.0], (n, 1))
    rate = E.hard_xsec(AL, np.full(n, T), uc, TCUT)
    for _ in range(nstep):
        d = E.deflect(rng, d, E.sample_soft(rng, AL, np.full(n, T), h, uc, TCUT))
        k = rng.poisson(rate * h)
        for j in range(1, k.max() + 1):
            m = np.flatnonzero(k >= j)
            u, acc = E.sample_hard(rng, AL, np.full(m.size, T), uc[m], TCUT)
            d[m[acc]] = E.deflect(rng, d[m[acc]], u[acc])
    # Sigma_1 with the Mott and form factors on the hard part, integrated numerically above u_c
    z, na, a = E.elements(AL)
    s, ue = E.screening(z, [T])[0, 0], E.u_electron(T, TCUT)
    p2, invb2, _ = E.kinematics(T)
    k = na[0] * E.COEFF * z[0] * invb2 / p2
    u = np.geomspace(uc[0], 2.0, 20001)
    dens = k * (z[0] / (1 + E.FORM_FACTOR * a[0] ** 0.54 * p2 * u) ** 2 + (u < ue)) / (u + s) ** 2
    dens *= E.mott_factor(z[0], u, invb2)
    f = u * dens
    hard = (0.5 * (f[1:] + f[:-1]) * np.diff(u)).sum()
    expect = np.exp(-h * nstep * (E.transport_xsec(AL, T, uc[0], TCUT)[0] + hard))
    assert d[:, 2].mean() == pytest.approx(expect, abs=4 * d[:, 2].std() / np.sqrt(n))


def test_hard_collisions_follow_screened_rutherford():
    rng = np.random.default_rng(5)
    n, T = 400_000, 105.0
    uc = E.u_cut(W, np.full(n, T), 0.0815)
    u, acc = E.sample_hard(rng, W, np.full(n, T), uc, 0.0815)
    u = u[acc]
    assert acc.mean() > 0.5 and (u >= uc[0]).all()
    s = E.screening([74], [T])[0, 0]
    edges = np.geomspace(uc[0], 2.0, 21)
    w = 1 / (edges[:-1] + s) - 1 / (edges[1:] + s)       # Rutherford; Mott and form factor are small below u ~ 0.02
    h = np.histogram(u, edges)[0]
    m = edges[1:] < 0.02
    ratio = h[m] / w[m]
    assert ratio / ratio[0] == pytest.approx(1.0, rel=0.06)


def test_tabulated_mott_ratio_limits_and_envelope():
    rng = np.random.default_rng(9)
    c = E.mott_coefficients()
    assert c.shape == (93, 5, 6) and c[1, 0, 0] == 1.0
    # forward limit is Rutherford; the electron enhancement at intermediate angles grows with Z
    b = np.sqrt(1 - (E.ME / (105.0 + E.ME)) ** 2)
    assert E.mott_ratio_table(74, 1e-8, b) == pytest.approx(1.0, abs=5e-3)
    assert E.mott_ratio_table(74, 0.5, b) > E.mott_ratio_table(13, 0.5, b) + 0.5
    for z in (1, 6, 8, 13, 26, 74, 82):
        T = np.geomspace(1e-3, 1e3, 400)
        env = E.mott_envelope([z], T)[0]
        u = rng.uniform(0, 2, (2000, T.size))
        r = E.mott_factor(np.full(u.shape, z), u, (T + E.ME) ** 2 / (T * (T + 2 * E.ME)))
        assert (r <= env[None, :] + 1e-12).all() and (r >= 0).all()


def test_form_factor_threshold_accepts_more_large_angle_collisions_below_it(monkeypatch):
    W = M.BY_NAME["G4_W"]
    n, T, uc = 200_000, 50.0, 0.5
    assert E.FF_TMIN == 100.0                       # Geant4 option 4: form factor only in the WentzelVI range
    acc = {}
    for tmin in (0.0, 100.0):
        monkeypatch.setattr(E, "FF_TMIN", tmin)
        u, a = E.sample_hard(np.random.default_rng(3), W, np.full(n, T), uc, TCUT)
        acc[tmin] = a.mean()
    assert acc[100.0] > acc[0.0] * 1.1            # no nuclear form factor below 100 MeV
    monkeypatch.setattr(E, "FF_TMIN", 0.0)
    u0, a0 = E.sample_hard(np.random.default_rng(3), W, np.full(n, 150.0), uc, TCUT)
    monkeypatch.setattr(E, "FF_TMIN", 100.0)
    u1, a1 = E.sample_hard(np.random.default_rng(3), W, np.full(n, 150.0), uc, TCUT)
    assert np.array_equal(a0, a1) and np.array_equal(u0, u1)   # above the threshold: unchanged


# emsc at c1606ea: per material, species (positron?): sum_i k_i, s of the first element, u_e, Mott envelope of the
# last element, full and soft Sigma_1, u_c and the hard rate, at T = 0.01, 0.5, 5, 105, 1000 MeV
GOLDEN_T = np.array([0.01, 0.5, 5.0, 105.0, 1000.0])
GOLDEN_TCUT = {"G4_Al": 0.0341, "G4_W": 0.0341, "G4_POLYSTYRENE": 0.1}
GOLDEN = {
    ('G4_Al', False): {
        'k': [
            26.003390298015916, 0.018007241937009418, 0.0003417852795465435, 9.165133796021506e-07,
            1.0192257739888772e-08,
        ],
        's': [
            0.005620864315734465, 7.395454775781284e-05, 1.8848569230826995e-06, 5.12495921229e-09,
            5.701387237885171e-11,
        ],
        'ue': [
            0.2911740131994557, 0.023703315942982695, 0.0005821788619317925, 1.5657742585828416e-06,
            1.740786714776732e-08,
        ],
        'env': [1.0350685595667966, 1.0395468672229022, 1.039923752327514, 1.048311160473969, 1.0484095908727475],
        'full': [
            1727.2968651356514, 2.240907586819623, 0.05882530890540549, 0.0002281186397857723, 3.1328887957243824e-06,
        ],
        'uc': [
            0.004817605168950973, 0.005443050091806564, 0.0037675960740186777, 0.002608097427552001,
            0.0021124135047452227,
        ],
        'soft': [
            57.41694517971945, 0.8430960381453445, 0.031056652343886704, 0.00014922441946644985, 2.2273464746598675e-06,
        ],
        'hard': [
            35833.449591040466, 46.59349307057153, 1.2234813385339207, 0.004782786502917532, 6.569114637839406e-05,
        ],
    },
    ('G4_Al', True): {
        'k': [
            26.003390298015916, 0.018007241937009418, 0.0003417852795465435, 9.165133796021506e-07,
            1.0192257739888772e-08,
        ],
        's': [
            0.005620864315734465, 7.395454775781284e-05, 1.8848569230826995e-06, 5.12495921229e-09,
            5.701387237885171e-11,
        ],
        'ue': [1.0, 0.023703315942982695, 0.0005821788619317925, 1.5657742585828416e-06, 1.740786714776732e-08],
        'env': [1.0, 1.0, 1.0, 1.0, 1.0],
        'full': [
            1758.682178448077, 2.240907586819623, 0.05882530890540549, 0.0002281186397857723, 3.1328887957243824e-06,
        ],
        'uc': [
            0.0046551029593066276, 0.005443050091806564, 0.0037675960740186777, 0.002608097427552001,
            0.0021124135047452227,
        ],
        'soft': [
            54.603217246223984, 0.8328331032153266, 0.030831161356136005, 0.00014870659656500456, 2.222155919530292e-06,
        ],
        'hard': [
            35232.668690988095, 44.820964344824326, 1.1765106199330246, 0.004562372970211543, 6.265790293248798e-05,
        ],
    },
    ('G4_W', False): {
        'k': [
            155.34577882814733, 0.10757631951803778, 0.0020418453068869655, 5.475304686388411e-06,
            6.088914554888033e-08,
        ],
        's': [
            0.031668241659494605, 0.000301533860376318, 9.298281618520277e-06, 3.0647518820489214e-08,
            3.4696303815022243e-10,
        ],
        'ue': [
            0.2911740131994557, 0.023703315942982695, 0.0005821788619317925, 1.5657742585828416e-06,
            1.740786714776732e-08,
        ],
        'env': [2.0643441889711185, 1.7558176831867356, 1.8134292683426656, 1.8148584782500765, 1.8148584782500765],
        'full': [36740.74757843868, 62.458314373297, 1.7106630688023816, 0.00690171959350588, 9.694167192534267e-05],
        'uc': [
            1.0000000000000058e-14, 0.006113782539017255, 0.004397258739330694, 0.002930968395846126,
            0.002321274792141575,
        ],
        'soft': [
            5.809495607508811e-22, 17.12643131756885, 0.7937911418540573, 0.004274499543111958, 6.665344669942795e-05,
        ],
        'hard': [746810.6376081588, 2193.3482005597607, 62.04372434319645, 0.2505129458835984, 0.0035187093310714472],
    },
    ('G4_W', True): {
        'k': [
            155.34577882814733, 0.10757631951803778, 0.0020418453068869655, 5.475304686388411e-06,
            6.088914554888033e-08,
        ],
        's': [
            0.031668241659494605, 0.000301533860376318, 9.298281618520277e-06, 3.0647518820489214e-08,
            3.4696303815022243e-10,
        ],
        'ue': [1.0, 0.023703315942982695, 0.0005821788619317925, 1.5657742585828416e-06, 1.740786714776732e-08],
        'env': [1.0, 1.0, 1.0, 1.0, 1.0],
        'full': [36910.75376488832, 62.458314373297, 1.7106630688023816, 0.00690171959350588, 9.694167192534267e-05],
        'uc': [
            1.0000000000000058e-14, 0.006113782539017255, 0.004397258739330694, 0.002930968395846126,
            0.002321274792141575,
        ],
        'soft': [
            5.808751740758408e-22, 16.21908270227757, 0.7647658108377456, 0.004204937532609701, 6.596252928167134e-05,
        ],
        'hard': [362097.13618159306, 1249.1890368588415, 34.21347908424332, 0.1380344246594633, 0.0019388340045468772],
    },
    ('G4_POLYSTYRENE', False): {
        'k': [
            11.396950500373439, 0.007892341831288213, 0.0001498000786861039, 4.0169599042832044e-07,
            4.467135078052632e-09,
        ],
        's': [
            0.003248216209594481, 4.3667443130062504e-05, 1.1052623433489457e-06, 2.9917195476874453e-09,
            3.3272237915468266e-11,
        ],
        'ue': [
            0.2911740131994557, 0.0746574291005897, 0.0017272570959249167, 4.594577088345986e-06, 5.105282574469072e-08,
        ],
        'env': [1.020125616622005, 1.0201268187600223, 1.0201197119087726, 1.0201199009713642, 1.0201199009713642],
        'full': [
            370.86654660068393, 0.4595605819854701, 0.011620314431713349, 4.370615321213402e-05, 5.922660865248992e-07,
        ],
        'uc': [
            0.006447111716694696, 0.005281707215820216, 0.0034000773483277165, 0.0024260541543061347,
            0.0019913736486140594,
        ],
        'soft': [
            33.12719769082736, 0.19215496679182345, 0.006579384474740673, 2.9466832280020024e-05, 4.292365352213752e-07,
        ],
        'hard': [
            7597.561980103718, 9.414471079673776, 0.2380721632602614, 0.0008971387984544063, 1.2157482772819906e-05,
        ],
    },
    ('G4_POLYSTYRENE', True): {
        'k': [
            11.396950500373439, 0.007892341831288213, 0.0001498000786861039, 4.0169599042832044e-07,
            4.467135078052632e-09,
        ],
        's': [
            0.003248216209594481, 4.3667443130062504e-05, 1.1052623433489457e-06, 2.9917195476874453e-09,
            3.3272237915468266e-11,
        ],
        'ue': [1.0, 0.0746574291005897, 0.0017272570959249167, 4.594577088345986e-06, 5.105282574469072e-08],
        'env': [1.0, 1.0, 1.0, 1.0, 1.0],
        'full': [
            384.7679801252529, 0.4595605819854701, 0.011620314431713349, 4.370615321213402e-05, 5.922660865248992e-07,
        ],
        'uc': [
            0.00613739034839418, 0.005281707215820216, 0.0034000773483277165, 0.0024260541543061347,
            0.0019913736486140594,
        ],
        'soft': [
            31.48026845234777, 0.1912205514812777, 0.006560595039317761, 2.9426759000378853e-05, 4.28834153348713e-07,
        ],
        'hard': [
            7702.444455737006, 9.191514347241586, 0.23240709131138643, 0.0008741242082715594, 1.1845338721973636e-05,
        ],
    },
}


@pytest.mark.parametrize("key", list(GOLDEN))
def test_values_frozen_at_emsc_before_option_4(key):
    name, pos = key
    m, T, tcut = M.BY_NAME[name], GOLDEN_T, GOLDEN_TCUT[name]
    z, a, s, k, ue = E._parts(m, T, tcut, pos)
    uc = E.u_cut(m, T, tcut, pos)
    got = dict(k=k.sum(axis=0), s=s[0], ue=ue, env=E.mott_envelope(z, T, pos)[-1],
               full=E.transport_xsec(m, T, 2.0, tcut, pos), uc=uc,
               soft=E.soft_transport_xsec(m, T, uc, tcut, pos), hard=E.hard_xsec(m, T, uc, tcut, pos))
    for q, v in GOLDEN[key].items():
        np.testing.assert_allclose(got[q], v, rtol=1e-13, atol=0, err_msg=q)


# emsc at c1606ea: the module constants, the sha256 of the Mott coefficient table as float64 bytes, per-element _parts
# of polystyrene (C, H) and fixed-seed draws of the samplers in tungsten (default_rng(11): soft over 0.3 mm, one hard
# trial, then deflect of (0, 0.6, 0.8) by the hard u)
MOTT_SHA256 = '4018fe19bdc5e91cb070f645318664604e757f12573955f9644bd2b30634c484'
CONSTANTS = {
    'ALPHA': 0.007297352573756914,
    'COEFF': 1.3028171533887552e-23,
    'SCREEN_A0': 8.86993642350435e-06,
    'FORM_FACTOR': 6.937e-06,
    'FF_TMIN': 100.0,
    'MF_MAX': 0.769800358919501,
    'C1': 0.05,
    'STEP_LAMBDA1': 0.1,
    'U_MAX': 2.0,
    'U_FLOOR': 1e-14,
    'MOTT_BETA_SHIFT': 0.7181228,
}
PARTS = {
    ('G4_POLYSTYRENE', False): {
        'z': [6.0, 1.0],
        'a': [12.0107, 1.00794],
        's0': [
            0.003248216209594481, 4.3667443130062504e-05, 1.1052623433489457e-06, 2.9917195476874453e-09,
            3.3272237915468266e-11,
        ],
        's1': [
            0.0009712256351064198, 1.317088303283456e-05, 3.3288049331800384e-07, 9.003547652812526e-10,
            1.0012795102991527e-11,
        ],
        'k0': [
            9.768817899551465, 0.0067648666323803725, 0.0001284001093077556, 3.4431096119489607e-07,
            3.8289741724126026e-09,
        ],
        'k1': [
            1.628132600821975, 0.0011274751989078394, 2.139996937834829e-05, 5.738502923342438e-08,
            6.381609056400301e-10,
        ],
    },
    ('G4_POLYSTYRENE', True): {
        'z': [6.0, 1.0],
        'a': [12.0107, 1.00794],
        's0': [
            0.003248216209594481, 4.3667443130062504e-05, 1.1052623433489457e-06, 2.9917195476874453e-09,
            3.3272237915468266e-11,
        ],
        's1': [
            0.0009712256351064198, 1.317088303283456e-05, 3.3288049331800384e-07, 9.003547652812526e-10,
            1.0012795102991527e-11,
        ],
        'k0': [
            9.768817899551465, 0.0067648666323803725, 0.0001284001093077556, 3.4431096119489607e-07,
            3.8289741724126026e-09,
        ],
        'k1': [
            1.628132600821975, 0.0011274751989078394, 2.139996937834829e-05, 5.738502923342438e-08,
            6.381609056400301e-10,
        ],
    },
}
DRAWS = {
    False: {
        'soft': [
            0.229592431317439, 0.5351472365514123, 0.23784442289607693, 0.00022265333671578786, 7.806034469439348e-05,
            7.580143650732608e-05,
        ],
        'hard': [
            0.024281902962509573, 0.008540176417961962, 0.005100725528175977, 0.01502608153790024, 0.008514459949003078,
            0.004754641792368344,
        ],
        'acc': [False, True, False, True, False, False],
        'dir': [
            -0.17451269179264248, 0.4795418128458941, 0.8599912616624426, 0.07097868569230185, 0.5073519293393308,
            0.8588108324730495, -0.1004434625187492, 0.6043819080853425, 0.7903376620257732, 0.16349614579484203,
            0.6354933363069306, 0.7545973958474268, 0.09640402038135434, 0.6649207520121293, 0.7406663610546491,
            -0.07047947325604981, 0.650927930074679, 0.7558607502035303,
        ],
    },
    True: {
        'soft': [
            0.22959243131743723, 0.5341586845225548, 0.2301083681307682, 0.00021833748125195976, 7.688784648134011e-05,
            7.501570047752954e-05,
        ],
        'hard': [
            0.0242567979220965, 0.008540176417961962, 0.005100725528175977, 0.01502608153790024, 0.008514459949003078,
            0.004754641792368344,
        ],
        'acc': [True, True, False, True, True, False],
        'dir': [
            -0.17442356236640297, 0.4796109569215687, 0.8599707849062029, 0.07097868569230185, 0.5073519293393308,
            0.8588108324730495, -0.1004434625187492, 0.6043819080853425, 0.7903376620257732, 0.16349614579484203,
            0.6354933363069306, 0.7545973958474268, 0.09640402038135434, 0.6649207520121293, 0.7406663610546491,
            -0.07047947325604981, 0.650927930074679, 0.7558607502035303,
        ],
    },
}



def test_constants_and_mott_table_frozen():
    for name, v in CONSTANTS.items():
        assert float(getattr(E, name)) == v, name
    c = np.ascontiguousarray(E.mott_coefficients(), dtype=np.float64)
    assert hashlib.sha256(c.tobytes()).hexdigest() == MOTT_SHA256


@pytest.mark.parametrize("key", list(PARTS))
def test_parts_per_element_frozen(key):
    name, pos = key
    z, a, s, k, ue = E._parts(M.BY_NAME[name], GOLDEN_T, GOLDEN_TCUT[name], pos)
    got = {"z": z, "a": a, **{f"s{i}": r for i, r in enumerate(s)}, **{f"k{i}": r for i, r in enumerate(k)}}
    assert set(got) == set(PARTS[key])
    for q, v in PARTS[key].items():
        np.testing.assert_allclose(got[q], v, rtol=1e-13, atol=0, err_msg=q)


@pytest.mark.parametrize("pos", [False, True])
def test_sampler_draws_frozen(pos):
    T = np.array([0.05, 0.5, 5.0, 50.0, 150.0, 1000.0])
    uc = E.u_cut(W, T, TCUT, pos)
    rng = np.random.default_rng(11)
    us = E.sample_soft(rng, W, T, 0.3, uc, TCUT, pos)
    uh, acc = E.sample_hard(rng, W, T, uc, TCUT, pos)
    d = E.deflect(rng, np.tile([0.0, 0.6, 0.8], (T.size, 1)), uh)
    ref = DRAWS[pos]
    np.testing.assert_allclose(us, ref["soft"], rtol=1e-12, atol=0)
    np.testing.assert_allclose(uh, ref["hard"], rtol=1e-12, atol=0)
    assert acc.tolist() == ref["acc"]
    np.testing.assert_allclose(d.ravel(), ref["dir"], rtol=1e-12, atol=1e-15)
