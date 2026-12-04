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

## Result (2026-12-04): the current kernel passes

Three kernel trees went through the same harness:
- `42fb224`: the kernels as merged in #7, with the model's pair cross section.
- `7f7b76b`: #9, which adds the float32 angle fix (1 − cos θ).
- `6343381`: #11, which adds Geant4's muPairProd lambda table as the default pair rate.

The photon and decay kernels are the same in `7f7b76b` and `6343381`, so for photon and decay cases the
`6343381` rows use the `7f7b76b` arms.

The null passes. At `6343381` every arm passes all 428 tests, in float64 and in float32. The earlier trees fail on
the two findings below.

| Kernel | arm | tests | Bonferroni min p | verdict |
|---|---|---|---|---|
| - | Geant4 B vs A (null) | 428 | 1.00 | pass |
| 42fb224, model pair cross section | NumPy f64 | 428 | < 1e-300 | fail |
| 42fb224, model pair cross section | JAX f64 | 428 | < 1e-300 | fail |
| 42fb224, model pair cross section | JAX f32 | 428 | < 1e-300 | fail |
| 7f7b76b, 1 − cos | NumPy f64 | 428 | < 1e-300 | fail |
| 7f7b76b, 1 − cos | JAX f64 | 428 | < 1e-300 | fail |
| 7f7b76b, 1 − cos | JAX f32 | 428 | < 1e-300 | fail |
| 6343381, 1 − cos and Geant4's pair table | NumPy f64 | 428 | 0.76 | pass |
| 6343381, 1 − cos and Geant4's pair table | JAX f64 | 428 | 0.25 | pass |
| 6343381, 1 − cos and Geant4's pair table | JAX f32 | 428 | 0.24 | pass |

How to read the tables below:
- Rates: kernel / Geant4 counts in the NumPy arm at `6343381`, ± stat. For muons, a count is the number of vertices
  with a child of at least 80 MeV/c. The muon table also gives the pair rate at `42fb224`, with the model's cross
  section.
- Min spectrum p: the smallest chi2 or KS p of the case's spectra in each arm at `6343381`, before the Bonferroni
  correction.
- Max bin dev: the largest kernel / Geant4 − 1 in a bin of the NumPy arm's spectra.
- Element-share p: the brems and pair element shares, tested in steel only.

| Case | Geant4 events | delta: kernel / G4 | brems: kernel / G4 | pair: kernel / G4 | pair at 42fb224 (model) | min spectrum p, NumPy f64 / JAX f64 / JAX f32 | max bin dev | element-share p |
|---|---|---|---|---|---|---|---|---|
| mu- 1 GeV, Al | 1.6e+08 | 1.018 ± 0.010 | 0.994 ± 0.004 | 0.997 ± 0.010 | 1.537 ± 0.015 | 0.01 / 0.02 / 0.0083 | -0.14 | - |
| mu- 5 GeV, Al | 1e+07 | 0.998 ± 0.003 | 0.998 ± 0.004 | 1.005 ± 0.005 | 1.005 ± 0.005 | 0.07 / 0.03 / 0.0055 | -0.09 | - |
| mu- 30 GeV, Al | 1e+07 | 1.000 ± 0.001 | 1.003 ± 0.004 | 1.002 ± 0.005 | 1.002 ± 0.005 | 0.23 / 0.27 / 0.08 | -0.06 | - |
| mu- 300 GeV, Al | 2e+06 | 1.000 ± 0.002 | 1.007 ± 0.014 | 0.996 ± 0.002 | 0.996 ± 0.002 | 0.07 / 0.02 / 0.06 | +0.12 | - |
| mu- 1 GeV, Cu | 1.6e+08 | 1.006 ± 0.006 | 1.001 ± 0.002 | 0.989 ± 0.004 | 1.560 ± 0.007 | 0.002 / 0.0018 / 0.00056 | +0.08 | - |
| mu- 5 GeV, Cu | 1e+07 | 0.998 ± 0.002 | 0.998 ± 0.002 | 1.000 ± 0.002 | 0.999 ± 0.002 | 0.02 / 0.0047 / 0.04 | +0.04 | - |
| mu- 30 GeV, Cu | 1e+07 | 1.000 ± 0.001 | 0.999 ± 0.002 | 1.000 ± 0.002 | 1.000 ± 0.002 | 0.10 / 0.23 / 0.10 | -0.03 | - |
| mu- 300 GeV, Cu | 2e+06 | 1.000 ± 0.001 | 0.994 ± 0.006 | 0.999 ± 0.001 | 0.999 ± 0.001 | 0.14 / 0.27 / 0.05 | -0.06 | - |
| mu- 1 GeV, steel | 1.6e+08 | 0.998 ± 0.006 | 1.001 ± 0.002 | 0.989 ± 0.005 | 1.559 ± 0.007 | 0.006 / 0.0023 / 0.0048 | -0.10 | 0.59 |
| mu- 5 GeV, steel | 1e+07 | 1.000 ± 0.002 | 1.001 ± 0.002 | 0.999 ± 0.002 | 0.999 ± 0.002 | 0.01 / 0.03 / 0.03 | -0.04 | 0.01 |
| mu- 30 GeV, steel | 1e+07 | 1.000 ± 0.001 | 1.001 ± 0.002 | 0.999 ± 0.002 | 0.999 ± 0.002 | 0.08 / 0.32 / 0.27 | +0.05 | 0.66 |
| mu- 300 GeV, steel | 2e+06 | 1.002 ± 0.001 | 0.993 ± 0.006 | 1.001 ± 0.001 | 1.001 ± 0.001 | 0.10 / 0.23 / 0.02 | -0.07 | 0.47 |

| Case | Geant4 events | conversion: kernel / G4 | Compton: kernel / G4 | min spectrum p, NumPy f64 / JAX f64 / JAX f32 | max bin dev | element-share p |
|---|---|---|---|---|---|---|
| gamma 0.1 GeV, Al | 2e+07 | 1.001 ± 0.001 | 1.005 ± 0.003 | 0.02 / 0.13 / 0.20 | -0.02 | - |
| gamma 1 GeV, Al | 2e+07 | 1.001 ± 0.001 | 0.992 ± 0.008 | 0.15 / 0.23 / 0.04 | -0.07 | - |
| gamma 10 GeV, Al | 2e+07 | 1.000 ± 0.001 | 1.012 ± 0.023 | 0.66 / 0.21 / 0.05 | +0.16 | - |
| gamma 0.1 GeV, Cu | 2e+07 | 1.001 ± 0.001 | 1.010 ± 0.004 | 0.24 / 0.08 / 0.13 | +0.04 | - |
| gamma 1 GeV, Cu | 2e+07 | 1.000 ± 0.001 | 1.010 ± 0.011 | 0.06 / 0.08 / 0.02 | -0.08 | - |
| gamma 10 GeV, Cu | 2e+07 | 1.000 ± 0.001 | 0.975 ± 0.030 | 0.0018 / 0.28 / 0.02 | +0.24 | - |
| gamma 0.1 GeV, steel | 2e+07 | 0.999 ± 0.001 | 0.999 ± 0.004 | 0.10 / 0.22 / 0.11 | +0.03 | - |
| gamma 1 GeV, steel | 2e+07 | 0.999 ± 0.001 | 1.003 ± 0.011 | 0.07 / 0.06 / 0.07 | -0.10 | - |
| gamma 10 GeV, steel | 2e+07 | 1.000 ± 0.001 | 1.022 ± 0.031 | 0.16 / 0.14 / 0.16 | +0.30 | - |

| Case | Geant4 events | e above 80 MeV/c: kernel / G4 | decays inside: kernel / G4 | min spectrum p, NumPy f64 / JAX f64 / JAX f32 | max bin dev | element-share p |
|---|---|---|---|---|---|---|
| mu+ 1 GeV, vacuum | 2e+06 | 1.000 ± 0.001 | 0.999 ± 0.001 | 0.05 / 0.43 / 0.40 | +0.02 | - |
| mu+ 5 GeV, vacuum | 2e+06 | 1.000 ± 0.001 | 1.000 ± 0.001 | 0.19 / 0.36 / 0.23 | -0.02 | - |
| mu+ 30 GeV, vacuum | 2e+06 | 1.000 ± 0.001 | 1.000 ± 0.001 | 0.59 / 0.27 / 0.01 | -0.01 | - |
| mu+ 300 GeV, vacuum | 2e+06 | 1.000 ± 0.001 | 1.001 ± 0.001 | 0.11 / 0.18 / 0.22 | -0.02 | - |
| mu- 1 GeV, vacuum | 2e+06 | 1.000 ± 0.001 | 1.000 ± 0.001 | 0.04 / 0.27 / 0.05 | +0.02 | - |
| mu- 5 GeV, vacuum | 2e+06 | 1.000 ± 0.001 | 1.000 ± 0.001 | 0.02 / 0.26 / 0.73 | +0.02 | - |
| mu- 30 GeV, vacuum | 2e+06 | 1.000 ± 0.001 | 1.000 ± 0.001 | 0.34 / 0.20 / 0.18 | +0.02 | - |
| mu- 300 GeV, vacuum | 2e+06 | 1.000 ± 0.001 | 1.000 ± 0.001 | 0.22 / 0.13 / 0.16 | -0.02 | - |

### Finding 1: pairs from muons below 1.2 GeV follow Geant4's lambda table, not its model

With the model's cross section (`42fb224`), the kernel made 1.54-1.56 times Geant4's pairs from 1 GeV muons. The
cause is how Geant4 tracks muPairProd:
- `G4VEnergyLossProcess` builds the process's lambda table from the model's threshold (`lowestKinEnergy`,
  0.85 GeV), with its first node set to zero.
- The table has 7 nodes per decade and is interpolated by spline (`G4PhysicsVector::ComputeSecDerivative1`).
- Its first bin, 850-1188 MeV, lies well below the model's cross section.

Geant4's own numbers (`musec mode=xs`), the same in all three materials:
- model / table is 8.8 at 869 MeV, 1.66 at 983 MeV, 1.39 at 1024 MeV and 1.04 at 1158 MeV;
- above 1.2 GeV the two agree to within 1 % (0.990-1.008);
- for muBrems they agree to within 0.07 % at all energies.

`pair_threshold.py` folded that table with each run's muon path and predicted the size of the excess.

The fix (`6343381`): Geant4 selects the pair from its table above the e+ production cut and then samples the
pair's energy from the model. So the kernel's default rate is the model's rate above its cut times Geant4's
table / model factor. The factor is taken at the production cut, which the model raises to 4 m_e when the cut is
lower. The table is reproduced line for line and matches Geant4's to within 1.4e-4. `xs="model"` keeps the old
behaviour.

The 1 GeV pair rate closes: 0.997 ± 0.010, 0.989 ± 0.004 and 0.989 ± 0.005. The JAX arms agree within 0.3 %.

### Finding 2: the float32 angle floor

In float32 a cosine rounds to exactly 1 below about 3.5e-4 rad. At `42fb224` the device kernels build directions from
that cosine, so a share of lanes gets a zero angle. The table gives that share, the largest over the three
materials:

| Primary | process | theta = 0, JAX f32 at 42fb224 | theta = 0, JAX f32 with 1 − cos | min angle p, 42fb224 / 1 − cos |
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

- Rates, kernel / Geant4 (NumPy arm), all within their statistics:
  - delta rays: within 0.2 % at 5 GeV and above;
  - brems: within 0.7 %;
  - pairs: within 1.1 % at 1 GeV and 0.5 % above;
  - conversion: within 0.1 %;
  - Compton: within its statistics (1-3 %);
  - decay in flight, both the fraction above 80 MeV/c and the decays inside the slab: within 0.1 %.
- Spectra: every spectrum and the steel element shares (p 0.01-0.66) pass in every arm at `6343381`.

## Running

```bash
sbatch -A <account> -p standard -c 8 --mem 8G -t 1:00:00 -o <log> run_g4.sbatch WORK SIMKERNELS G4_IMAGE 1
sbatch -A <account> -p standard -c 1 --mem 6G -t 0:15:00 --array=0-86 -o <log> run_analysis.sbatch WORK SIMKERNELS ANA_IMAGE [SIMKERNELS_2]
python validation/g4musec/analyze.py --combine WORK/rec_*.json --output record.json
python validation/g4musec/table.py record.json                              # the tables above
musec mode=xs material=G4_Cu out=xs_G4_Cu                                   # Geant4's pair table vs model
python validation/g4musec/pair_threshold.py WORK/run XS_DIR
```

The fourth argument of `run_analysis.sbatch` (optional) is a second hep-simkernels tree. Each task then also runs the
kernel arms on it, with the suffix `_fix`. Any other tree runs through `analyze.py --arm-suffix` with that tree on
`PYTHONPATH`; the `_g4tab` arms above (the muon cases at `6343381`) ran that way.

Cost of this campaign:
- Geant4: 1.6 core-h (100 shards on 8 cores, 12 min).
- Comparison: 1.3 core-h (87 tasks, each running its arms on two kernel trees), plus 0.3 core-h for the muon arms at
  `6343381` (36 tasks).
- Diagnostics: 0.3 core-h (`pair_threshold.py` and `musec mode=xs`).
- Pilots and tests: 0.8 core-h.
- Total: 4.3 core-h.

The captures are not kept in the repository. The records hold summary statistics only.
