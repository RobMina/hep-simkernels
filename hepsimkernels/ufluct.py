"""Energy-loss fluctuations of e+- as Geant4's EM option 0 samples them: G4UniversalFluctuation's own one-level
SampleGlandz (NumPy reference; the JAX twin is ufluct_jax).

Since Geant4 11.0, G4EmStandardPhysics (option 0, the default of QGSP_BERT, FTFP_BERT and similar lists) uses
G4UniversalFluctuation with a one-level ``SampleGlandz``: one excitation level at the mean excitation energy I, with
the width factor ``0.1 + (fw - 0.1) sqrt(a1 / a0)`` for few excitations, plus the 1/E^2 ionisation part. ``eloss``
samples the two-level G4UrbanFluctuation variant (EM options 3 and 4, with f1, f2, e1, e2 from G4IonisParamMat).
Transcribed from ``source/processes/electromagnetic/standard/src/G4UniversalFluctuation.cc``, Geant4 11.3.2 (the file
is unchanged in 11.4.0).

For e+- Geant4 never takes the Gaussian/Gamma (Bohr) branch (it requires a particle heavier than the electron), so
only the Glandz branch is here. ``cut`` is min(production cut, Tmax) as G4VEnergyLossProcess passes it; I and e0 (the
lowest ionisation energy, ``eloss_jax.consts(mat).e0``) in MeV. ``sample_universal`` is the literal scalar
transcription with Geant4's rejection loops: the reference for the JAX twin's tests, not a fast path.
"""
import numpy as np

__all__ = ["RATE", "FW", "A0", "NMAXCONT", "MINLOSS", "params", "ion_split", "sample_gauss", "sample_universal"]

# G4UniversalFluctuation constants (G4UniversalFluctuation.hh)
RATE, FW, A0, NMAXCONT, MINLOSS = 0.56, 4.0, 42.0, 8.0, 10e-6     # MINLOSS 10 eV in MeV


def params(ml, tc, I, e0, xp=np):
    """One-level Glandz parameters (a1, e1, a3, w1) for mean loss ml (already divided by the scaling) and cut tc;
    vectorised for NumPy or jax.numpy (``xp``)."""
    ex = tc > I
    a1 = xp.where(ex, ml * (1.0 - RATE) / I, 0.0)
    fwnow = xp.where(a1 < A0, 0.1 + (FW - 0.1) * xp.sqrt(xp.clip(a1, 0.0, None) / A0), FW)
    a1 = xp.where(ex, a1 / fwnow, 0.0)
    e1 = xp.where(ex, I * fwnow, I)
    w1 = tc / e0
    lw1 = xp.log(xp.where(w1 > 1.0, w1, 2.0))
    a3 = RATE * ml * (tc - e0) / (e0 * tc * lw1)
    a3 = xp.where(a1 <= 0.0, a3 / RATE, a3)
    return a1, e1, a3, w1


def ion_split(a3, w1, xp=np):
    """Continuous/Poisson split of the ionisation part for a3 > NMAXCONT: (alfa, alfa1, namean, p3).

    Geant4 writes namean = a3 w1 (alfa - 1) / ((w1 - 1) alfa) and p3 = a3 - namean, algebraically
    p3 = NMAXCONT a3 / (NMAXCONT + a3); the closed form avoids the cancellation for w1 -> 1."""
    cont = a3 > NMAXCONT
    alfa = xp.where(cont, w1 * (NMAXCONT + a3) / (w1 * NMAXCONT + a3), 1.0)
    am1 = xp.where(cont, a3 * (w1 - 1.0) / (w1 * NMAXCONT + a3), 1.0)     # alfa - 1
    am1 = xp.where(am1 > 0.0, am1, 1.0)
    alfa1 = xp.where(cont, xp.where(am1 < 1e-8, 1.0 + 0.5 * am1, alfa * xp.log1p(am1) / am1), 0.0)
    p3 = xp.where(cont, NMAXCONT * a3 / (NMAXCONT + a3), a3)
    namean = xp.where(cont, a3 - p3, 0.0)
    return alfa, alfa1, namean, p3


def sample_gauss(rng, eav, sig2):
    """G4UniversalFluctuation::SampleGauss (scalar): uniform in [0, 2 eav] when eav < sig/4, else the Gauss
    truncated to [0, 2 eav] by rejection."""
    sig = np.sqrt(sig2)
    if eav < 0.25 * sig:
        return eav + (2.0 * rng.random() - 1.0) * eav
    while True:
        x = rng.normal(eav, sig)
        if 0.0 <= x <= 2.0 * eav:
            return x


def sample_universal(rng, mean, cut, I, e0):
    """Sampled e+- continuous loss [MeV]: SampleFluctuations + SampleGlandz line by line (arrays in, array out)."""
    mean, cut = np.broadcast_arrays(np.asarray(mean, float), np.asarray(cut, float))
    out = np.empty(mean.shape)
    for i, (m, tc) in enumerate(zip(mean.ravel(), cut.ravel())):
        if m < MINLOSS or tc <= e0:
            out.flat[i] = m
            continue
        scaling = min(1.0 + 0.5e-3 / tc, 1.5)
        ml = m / scaling
        a1, e1 = 0.0, I
        if tc > e1:
            a1 = ml * (1.0 - RATE) / e1
            if a1 < A0:
                fwnow = 0.1 + (FW - 0.1) * np.sqrt(a1 / A0)
                a1 /= fwnow
                e1 *= fwnow
            else:
                a1 /= FW
                e1 *= FW
        w1 = tc / e0
        a3 = RATE * ml * (tc - e0) / (e0 * tc * np.log(w1))
        if a1 <= 0.0:
            a3 /= RATE
        loss, emean, sig2e = 0.0, 0.0, 0.0
        if a1 > 0.0:
            if a1 > NMAXCONT:
                emean += a1 * e1
                sig2e += a1 * e1 * e1
            else:
                p = rng.poisson(a1)
                if p > 0:
                    loss += ((p + 1) - 2.0 * rng.random()) * e1
        if sig2e > 0.0:
            loss += sample_gauss(rng, emean, sig2e)
        if a3 > 0.0:
            emean, sig2e, p3, alfa = 0.0, 0.0, a3, 1.0
            if a3 > NMAXCONT:
                alfa = w1 * (NMAXCONT + a3) / (w1 * NMAXCONT + a3)
                alfa1 = alfa * np.log(alfa) / (alfa - 1.0)
                namean = a3 * w1 * (alfa - 1.0) / ((w1 - 1.0) * alfa)
                emean += namean * e0 * alfa1
                sig2e += e0 * e0 * namean * (alfa - alfa1 * alfa1)
                p3 = a3 - namean
            w3 = alfa * e0
            if tc > w3:
                w = (tc - w3) / tc
                nnb = rng.poisson(p3)
                if nnb > 0:
                    loss += np.sum(w3 / (1.0 - w * rng.random(nnb)))
            if sig2e > 0.0:
                loss += sample_gauss(rng, emean, sig2e)
        out.flat[i] = loss * scaling
    return out
