# Muon hard secondaries and photon interactions against Geant4

Public inputs only: a gun at normal incidence on one slab of a NIST material in vacuum, and Geant4 11.3.2 (the
conda-forge build of the [hep-simlib](https://github.com/RobMina/hep-simlib) Geant4 image) through `musec.cc`, built
from source in the job (`CMakeLists.txt`). The reference configuration: `ShieldingM` (EM option 0) at its defaults,
range cut 1 mm. `musec` records the primary's direct children only. Every secondary is killed at birth, because the
primary's own physics does not depend on them and they would only cost time.

- **muon** (`musecondaries`): mu- on G4_Al, G4_Cu and G4_STAINLESS-STEEL at 1, 5, 30 and 300 GeV kinetic energy.
  - Recorded: every vertex that makes a child with p >= 80 MeV/c. For each child: creator process, energy, angle to
    the muon's direction just before the interaction (from momentum balance), the muon's energy at the interaction
    and the target element.
  - Also recorded: the muon's path in the slab, binned in its kinetic energy.
  - The slabs (10, 50, 200, 500 mm at the four energies) keep the muon's mean loss near 1 %. The kernel's
    expectation is the integral of its rate over Geant4's own muon path, so the loss is accounted for exactly.
- **gamma** (`gammasec`): photons of 0.1, 1 and 10 GeV on 0.1 X0 of each material.
  - Recorded: the first conversion or Compton scatter. The photon is stopped there.
  - Compared with N (1 - exp(-mu L)) mu_i / mu.
- **decay** (`musecondaries` decay in flight): mu+ and mu- at the four energies in 10 m of vacuum.
  - The lifetime is shortened so that the mean decay length equals the slab. This leaves the G4MuonDecayChannel
    kinematics unchanged and lets about 63 % decay inside the slab.
  - Compared: the decay electron's energy and angle, the fraction above 80 MeV/c, and the fraction decaying inside
    the slab against the truncated exponential of `proper_time_before`.

Where the analog rate of photons or pairs above 80 MeV/c is small (muons at 1, 5 and 30 GeV), Geant4's own
cross-section biasing raises it (`/process/em/setBiasingFactor <process> <f> false`). This multiplies the process's
lambda (and its restricted loss) and leaves the final-state sampling untouched. The kernel's expectation is
multiplied by the same factor. Factors: muBrems x100 and muPairProd x1000 at 1 GeV; x100 and x100 at 5 GeV; muBrems
x10 at 30 GeV; 300 GeV is analog.

Arms (`analyze.py`):
- Geant4 half B against half A: the null, which measures the tests' own false-failure rate.
- The NumPy references `musecondaries` and `gammasec` (float64).
- The JAX twins `musecondaries_jax` and `gammasec_jax` in float64 and float32.
- Optionally the same kernel arms on a second hep-simkernels tree. Here that tree is the float32 angle fix (#9).

Every arm uses the material as Geant4 built it (density, I, mass fractions from the run) and 400k kernel draws per
process and case.

## Criteria (`criteria.json`)

Declared before any capture:
- a z test of each count against the kernel's expectation (pair vertices, not leptons: the two legs are correlated);
- two-sample chi2 on 20 equal-probability bins, and two-sample KS, for every spectrum;
- chi2 of the element shares of brems and pair vertices in stainless steel;
- Bonferroni over every test of an arm; pass if the corrected minimum p is at least 0.001.

## Result (2026-12-04, kernels at `42fb224`; 1 − cos arms at `7f7b76b`)

Kernels: `musecondaries` and `gammasec` as merged in #7 (`42fb224`). The arms marked "1 − cos" run the same harness on
the float32 angle fix (#9, `7f7b76b`).

The null passes. Every kernel arm fails on one observable: **pairs from 1 GeV muons**, kernel / Geant4 = 1.54-1.56 in
all three materials. Without those three tests, the float64 arms pass, and so does the float32 arm with the 1 − cos
fix. The float32 arm at `42fb224` also fails the small-angle spectra.

| Arm | tests | Bonferroni min p | verdict | without the three 1 GeV pair rates |
|---|---|---|---|---|
| Geant4 B vs A (null) | 428 | 1.00 | pass | 1.00, pass |
| NumPy f64 | 428 | < 1e-300 | fail | 0.75, pass |
| JAX f64 | 428 | < 1e-300 | fail | 0.78, pass |
| JAX f32 | 428 | < 1e-300 | fail | < 1e-300, fail (angle floor) |
| NumPy f64, 1 − cos | 428 | < 1e-300 | fail | 0.75, pass (every p identical to NumPy f64) |
| JAX f64, 1 − cos | 428 | < 1e-300 | fail | 0.78, pass (every p as JAX f64 to within 3e-4) |
| JAX f32, 1 − cos | 428 | < 1e-300 | fail | 0.24, pass |

How to read the tables below:
- Rates: kernel / Geant4 counts in the NumPy arm, ± stat. For muons, a count is the number of vertices with a child
  of at least 80 MeV/c.
- Min spectrum p: the smallest chi2 or KS p of the case's spectra, before the Bonferroni correction.
- Max bin dev: the largest kernel / Geant4 − 1 in a bin of the NumPy arm's spectra.
- Element-share p: the brems and pair element shares, tested in steel only.

| Case | Geant4 events | delta: kernel / G4 | brems: kernel / G4 | pair: kernel / G4 | min spectrum p, NumPy f64 / JAX f64 / JAX f32 / JAX f32 1 - cos | max bin dev | element-share p |
|---|---|---|---|---|---|---|---|
| mu- 1 GeV, Al | 1.6e+08 | 1.018 ± 0.010 | 0.994 ± 0.004 | 1.537 ± 0.015 | 0.01 / 0.02 / 0.0083 / 0.0083 | -0.14 | - |
| mu- 5 GeV, Al | 1e+07 | 0.998 ± 0.003 | 0.998 ± 0.004 | 1.005 ± 0.005 | 0.07 / 0.03 / 0.0053 / 0.0055 | -0.09 | - |
| mu- 30 GeV, Al | 1e+07 | 1.000 ± 0.001 | 1.003 ± 0.004 | 1.002 ± 0.005 | 0.23 / 0.27 / 0.0045 / 0.08 | -0.06 | - |
| mu- 300 GeV, Al | 2e+06 | 1.000 ± 0.002 | 1.007 ± 0.014 | 0.996 ± 0.002 | 0.07 / 0.02 / < 1e-300 / 0.06 | +0.12 | - |
| mu- 1 GeV, Cu | 1.6e+08 | 1.006 ± 0.006 | 1.001 ± 0.002 | 1.560 ± 0.007 | 0.002 / 0.0018 / 0.00055 / 0.00056 | +0.08 | - |
| mu- 5 GeV, Cu | 1e+07 | 0.998 ± 0.002 | 0.998 ± 0.002 | 0.999 ± 0.002 | 0.02 / 0.0047 / 0.04 / 0.04 | +0.04 | - |
| mu- 30 GeV, Cu | 1e+07 | 1.000 ± 0.001 | 0.999 ± 0.002 | 1.000 ± 0.002 | 0.10 / 0.23 / 2.6e-47 / 0.10 | -0.03 | - |
| mu- 300 GeV, Cu | 2e+06 | 1.000 ± 0.001 | 0.994 ± 0.006 | 0.999 ± 0.001 | 0.14 / 0.27 / < 1e-300 / 0.05 | -0.06 | - |
| mu- 1 GeV, steel | 1.6e+08 | 0.998 ± 0.006 | 1.001 ± 0.002 | 1.559 ± 0.007 | 0.006 / 0.0023 / 0.0048 / 0.0048 | -0.09 | 0.60 |
| mu- 5 GeV, steel | 1e+07 | 1.000 ± 0.002 | 1.001 ± 0.002 | 0.999 ± 0.002 | 0.01 / 0.03 / 0.03 / 0.03 | -0.04 | 0.01 |
| mu- 30 GeV, steel | 1e+07 | 1.000 ± 0.001 | 1.001 ± 0.002 | 0.999 ± 0.002 | 0.08 / 0.32 / 1.1e-26 / 0.27 | +0.05 | 0.66 |
| mu- 300 GeV, steel | 2e+06 | 1.002 ± 0.001 | 0.993 ± 0.006 | 1.001 ± 0.001 | 0.10 / 0.23 / < 1e-300 / 0.02 | -0.07 | 0.47 |

| Case | Geant4 events | conversion: kernel / G4 | Compton: kernel / G4 | min spectrum p, NumPy f64 / JAX f64 / JAX f32 / JAX f32 1 - cos | max bin dev | element-share p |
|---|---|---|---|---|---|---|
| gamma 0.1 GeV, Al | 2e+07 | 1.001 ± 0.001 | 1.005 ± 0.003 | 0.02 / 0.13 / 0.25 / 0.20 | -0.02 | - |
| gamma 1 GeV, Al | 2e+07 | 1.001 ± 0.001 | 0.992 ± 0.008 | 0.15 / 0.23 / < 1e-300 / 0.04 | -0.07 | - |
| gamma 10 GeV, Al | 2e+07 | 1.000 ± 0.001 | 1.012 ± 0.023 | 0.66 / 0.21 / < 1e-300 / 0.05 | +0.16 | - |
| gamma 0.1 GeV, Cu | 2e+07 | 1.001 ± 0.001 | 1.010 ± 0.004 | 0.24 / 0.08 / 0.10 / 0.13 | +0.04 | - |
| gamma 1 GeV, Cu | 2e+07 | 1.000 ± 0.001 | 1.010 ± 0.011 | 0.06 / 0.08 / < 1e-300 / 0.02 | -0.08 | - |
| gamma 10 GeV, Cu | 2e+07 | 1.000 ± 0.001 | 0.975 ± 0.030 | 0.0018 / 0.28 / < 1e-300 / 0.02 | +0.24 | - |
| gamma 0.1 GeV, steel | 2e+07 | 0.999 ± 0.001 | 0.999 ± 0.004 | 0.10 / 0.22 / 0.10 / 0.11 | +0.03 | - |
| gamma 1 GeV, steel | 2e+07 | 0.999 ± 0.001 | 1.003 ± 0.011 | 0.07 / 0.06 / < 1e-300 / 0.07 | -0.10 | - |
| gamma 10 GeV, steel | 2e+07 | 1.000 ± 0.001 | 1.022 ± 0.031 | 0.16 / 0.14 / < 1e-300 / 0.16 | +0.30 | - |

| Case | Geant4 events | e above 80 MeV/c: kernel / G4 | decays inside: kernel / G4 | min spectrum p, NumPy f64 / JAX f64 / JAX f32 / JAX f32 1 - cos | max bin dev | element-share p |
|---|---|---|---|---|---|---|
| mu+ 1 GeV, vacuum | 2e+06 | 1.000 ± 0.001 | 0.999 ± 0.001 | 0.05 / 0.43 / 0.40 / 0.40 | +0.02 | - |
| mu+ 5 GeV, vacuum | 2e+06 | 1.000 ± 0.001 | 1.000 ± 0.001 | 0.19 / 0.36 / 0.23 / 0.23 | -0.02 | - |
| mu+ 30 GeV, vacuum | 2e+06 | 1.000 ± 0.001 | 1.000 ± 0.001 | 0.59 / 0.27 / 0.01 / 0.01 | -0.01 | - |
| mu+ 300 GeV, vacuum | 2e+06 | 1.000 ± 0.001 | 1.001 ± 0.001 | 0.11 / 0.18 / 0.22 / 0.22 | -0.02 | - |
| mu- 1 GeV, vacuum | 2e+06 | 1.000 ± 0.001 | 1.000 ± 0.001 | 0.04 / 0.27 / 0.05 / 0.05 | +0.02 | - |
| mu- 5 GeV, vacuum | 2e+06 | 1.000 ± 0.001 | 1.000 ± 0.001 | 0.02 / 0.26 / 0.73 / 0.73 | +0.02 | - |
| mu- 30 GeV, vacuum | 2e+06 | 1.000 ± 0.001 | 1.000 ± 0.001 | 0.34 / 0.20 / 0.18 / 0.18 | +0.02 | - |
| mu- 300 GeV, vacuum | 2e+06 | 1.000 ± 0.001 | 1.000 ± 0.001 | 0.22 / 0.13 / 0.16 / 0.16 | -0.02 | - |

### Finding 1: Geant4's muPairProd table in its first bin (0.85-1.19 GeV)

This is a Geant4 approximation, not a kernel error.

What Geant4 does:
- `G4VEnergyLossProcess` builds the muPairProd lambda table from the model's threshold (`lowestKinEnergy`,
  0.85 GeV). Its first node is set to zero.
- The table has 7 bins per decade and is interpolated by spline. Its first bin, 850-1188 MeV, spans the steep rise
  of the cross section from that threshold.
- Tracking uses the table. The kernel uses the model's cross section at the muon's energy (`G4MuPairProductionModel`,
  matched to within 2e-4).

Evidence:
- `musec mode=xs` dumps Geant4's own two numbers. Model / table is 8.8 at 869 MeV, 1.66 at 983 MeV, 1.39 at
  1024 MeV and 1.04 at 1158 MeV, the same in all three materials.
  - Above 1.2 GeV the two agree to within 1 % (0.990-1.008).
  - muBrems: within 0.07 % at all energies.
- `pair_threshold.py` folds Geant4's table with each run's muon path and with the kernel's sampled hard-pair
  fractions. It predicts kernel / Geant4 = 1.51 (Al), 1.58 (Cu) and 1.58 (steel) at 1 GeV, against 1.537 ± 0.015,
  1.560 ± 0.007 and 1.559 ± 0.007 measured. The prediction's own sampling noise is about 1 %.
- At 5 GeV the same calculation gives 0.99-1.01, and the data agree there.

Consequence: Geant4 makes fewer pairs than its own model from muons between 0.85 and 1.2 GeV. The deficit ranges
from a factor 9 near 0.87 GeV to 4 % at 1.16 GeV. A kernel that is to reproduce Geant4 there needs Geant4's table
(the nodes and the spline from zero) rather than the model's cross section. That is a modelling choice and is not
made here.

### Finding 2: the float32 angle floor

In float32 a cosine rounds to exactly 1 below about 3.5e-4 rad. At `42fb224` the device kernels build directions from
that cosine, so a share of lanes gets a zero angle. The table gives that share, the largest over the three
materials:

| Primary | process | theta = 0, JAX f32 | theta = 0, JAX f32 1 - cos | min angle p, f32 / f32 1 - cos |
|---|---|---|---|---|
| gamma 0.1 GeV | conv | 0.10% | 0.00% | 0.10 / 0.18 |
| gamma 1 GeV | conv | 6.94% | 0.00% | < 1e-300 / 0.02 |
| gamma 10 GeV | conv | 67.24% | 0.00% | < 1e-300 / 0.02 |
| mu- 5 GeV | muBrems | 0.02% | 0.00% | 0.06 / 0.07 |
| mu- 5 GeV | muPairProd | 0.02% | 0.00% | 0.13 / 0.12 |
| mu- 30 GeV | muBrems | 0.48% | 0.00% | 2.6e-47 / 0.15 |
| mu- 30 GeV | muPairProd | 0.50% | 0.00% | 1.3e-12 / 0.10 |
| mu- 300 GeV | muBrems | 32.50% | 0.00% | < 1e-300 / 0.32 |
| mu- 300 GeV | muPairProd | 32.50% | 0.00% | < 1e-300 / 0.05 |

#9 (`7f7b76b`) carries 1 − cos θ through the direction step. With it no lane has a zero angle and the float32 angle
spectra pass.

### Everything else agrees

- Rates, kernel / Geant4 (NumPy arm):
  - delta rays: within 0.2 % at 5 GeV and above;
  - brems: within 0.7 %;
  - pairs at 5 GeV and above: within 0.2 %;
  - conversion: within 0.1 %;
  - Compton: within its statistics (1-3 %);
  - decay in flight, both the fraction above 80 MeV/c and the decays inside the slab: within 0.1 %.
  All of these are within their statistics.
- Spectra: every spectrum passes chi2 and KS in the float64 arms, and so do the steel element shares (p 0.01-0.66).

## Running

```bash
sbatch -A <account> -p standard -c 8 --mem 8G -t 1:00:00 -o <log> run_g4.sbatch WORK SIMKERNELS G4_IMAGE 1
sbatch -A <account> -p standard -c 1 --mem 6G -t 0:15:00 --array=0-86 -o <log> run_analysis.sbatch WORK SIMKERNELS ANA_IMAGE [SIMKERNELS_2]
python validation/g4musec/analyze.py --combine WORK/rec_*.json --output record.json
python validation/g4musec/table.py record.json                              # the tables above
musec mode=xs material=G4_Cu out=xs_G4_Cu                                   # Geant4's pair table vs model
python validation/g4musec/pair_threshold.py WORK/run XS_DIR
```

The fourth argument of `run_analysis.sbatch` (optional) is a second hep-simkernels tree; each task then also runs the
kernel arms on it (the "1 − cos" arms above).

Cost of this campaign:
- Geant4: 1.6 core-h (100 shards on 8 cores, 12 min).
- Comparison: 1.3 core-h (87 tasks, each running its arms on both kernel trees).
- Diagnostics: 0.3 core-h (`pair_threshold.py` and `musec mode=xs`).
- Pilots and tests: 0.7 core-h.
- Total: 3.9 core-h.

The captures are not kept in the repository. The records hold summary statistics only.
