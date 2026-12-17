# Muons at rest against Geant4

Public inputs only. `mustop.cc` (built from source in the job, `CMakeLists.txt`) runs Geant4 11.3.2, the
conda-forge build in the [hep-simlib](https://github.com/RobMina/hep-simlib) Geant4 image, with `ShieldingM` at its
defaults:
- mu+ stops and decays through G4Decay with G4MuonDecayChannel;
- mu- stops in G4MuonMinusCapture: G4ElementSelector, G4EmCaptureCascade, then G4MuonMinusBoundDecay or nuclear
  capture.

## Setup

- A mu+ or mu- with 1 keV kinetic energy starts at the centre of a 1 m cube of the material, so it stops within
  microns.
- Materials: G4_Al, G4_C (graphite), G4_POLYSTYRENE and G4_MYLAR.
- Each (material, sign) runs as two halves of 5 × 10^5 stops with independent seeds.
- Every secondary is killed at birth.
- One row per stop:
  - the at-rest process;
  - the target Z and A (`G4HadronicProcess::GetTargetNucleus`);
  - decay or capture;
  - the time after the stop, from the neutrino or positron;
  - the kinetic energy and direction of the most energetic e±.
- The JSON beside each CSV records:
  - the material as Geant4 built it (elements, isotopes, mass fractions);
  - the counts of each process;
  - the secondary species of each branch.

## Arms (`compare.py`)

- The null: Geant4 half A against half B. It measures the tests' own false-failure rate.
- The NumPy reference `mustop` (float64).
- The JAX twin `mustop_jax`, in float64 and in float32.

Each arm makes 10^6 draws per case, on the material as Geant4 built it, and is compared with halves A + B.

## Criteria (`criteria.json`)

Declared before any Geant4 output:
- **C1:** the mu- decay fraction, per material and per selected element: |z| < 2 (binomial, combined sigma).
- **C2:** the lifetime, the exponential MLE (the mean time):
  - mu+; mu- per element: |z| < 2;
  - a two-sample KS test on the times: p > 0.01.
- **C3:** the electron kinetic-energy spectrum:
  - a two-sample chi2 on 40 bins over 0–56 MeV plus overflow, merging bins under 10 entries: p > 0.01;
  - for mu-, the electrons per stop: |z| < 2.
- **C4:** the fraction of each selected nucleus (Z, A): |z| < 2.
- **C5:** the electron direction:
  - cos θ and φ against uniform, chi2 on 20 bins: p > 0.01;
  - a two-sample test against Geant4: p > 0.01.

An arm passes, and so must the null, if:
- its number of failures is at most the 99 % Poisson quantile of the failures expected by chance (the sum of its
  tests' alphas: 0.0455 per |z| < 2 test, 0.01 per p > 0.01 test);
- no test has p < 1e-4;
- no JAX lane fails to accept.

Tests that would duplicate another (per element in a one-element material, per nucleus with one nucleus) are not
run. This rule replaced a first one ("no more failures than the null's plus 2 √ of them") before any Geant4 output:
a dry run with a "Geant4" sample drawn from mustop itself failed two arms under it, because a single noisy null
count set the threshold.

A single failing test is rerun with a fresh seed and reported, not tuned away.

## Out of scope

mustop does not produce these, so they are not compared:
- the cascade's X-rays and Auger electrons (the K-shell energy, once per stop at the stop time);
- the neutrinos;
- the nuclear-capture products (neutrons, photons, protons, the residual nucleus).

## Running

```bash
sbatch -A <account> -p standard -c 1 --mem 16G -t 1:00:00 run_g4.sbatch PILOT <hep-simkernels> <g4.sif> 20000 # own dir
sbatch -A <account> -p standard -c 8 --mem 32G -t 1:00:00 run_g4.sbatch RUN <hep-simkernels> <g4.sif>         # 16 shards
sbatch -A <account> -p standard -c 1 --mem 16G -t 1:00:00 run_compare.sbatch RUN <hep-simkernels> <py.sif>
```

The dry run (`dry_run.py`) feeds compare.py a "Geant4" sample drawn from mustop itself, to check the harness and
the pass rule before any Geant4 output.

## Result (2026-12-17): mustop and mustop_jax pass

Geant4 11.3.2 (geant4-11-03-patch-02), 10^6 stops per (material, sign); every arm with 10^6 draws per case. 85
tests per arm; by chance about 2.2 failures are expected and up to 6 are allowed.

| arm | C1 decay fraction | C2 lifetime + KS | C3 spectrum | C4 nuclei | C5 isotropy | failures / 85 | min p | pass |
|---|---|---|---|---|---|---:|---:|---|
| null (Geant4 A vs B) | 0 / 9 | 1 / 19 | 0 / 12 | 0 / 13 | 0 / 32 | 1 | 0.035 | yes |
| NumPy float64 | 0 / 9 | 0 / 19 | 0 / 12 | 1 / 13 | 1 / 32 | 2 | 0.0064 | yes |
| JAX float64 | 0 / 9 | 0 / 19 | 0 / 12 | 2 / 13 | 0 / 32 | 2 | 0.011 | yes |
| JAX float32 | 0 / 9 | 0 / 19 | 0 / 12 | 0 / 13 | 0 / 32 | 0 | 0.035 | yes |

No JAX lane failed to accept. The failures are single 2-sigma tests (C-13 or deuterium fractions, one cos θ
two-sample at p = 0.006), as many as chance predicts.

Geant4 and the NumPy reference, mu- decay fraction and mean time (Geant4 ± stat):

| material | Geant4 decay fraction | NumPy | Geant4 mean time [ns] | NumPy |
|---|---|---|---|---|
| G4_Al | 0.3933 ± 0.0005 | 0.3945 | 868.9 ± 0.9 | 869.1 |
| G4_C | 0.9229 ± 0.0003 | 0.9226 | 2027.9 ± 2.0 | 2027.8 |
| G4_POLYSTYRENE | 0.9334 ± 0.0002 | 0.9340 | 2052.7 ± 2.1 | 2052.9 |
| G4_MYLAR | 0.9076 ± 0.0003 | 0.9079 | 1997.6 ± 2.0 | 1993.9 |

The mu+ mean time in Al is 2195.1 ± 2.2 ns in Geant4 and 2198.5 ns in NumPy.

Cost on UVA (CPU, standard): pilot 66 s at billing 4, the 16 Geant4 shards 34 s on 8 cores at billing 18, the arms
and comparison 415 s at billing 4: 0.7 billed core-h in all.
