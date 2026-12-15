# Relativistic bremsstrahlung (G4eBremsstrahlungRelModel with LPM) against Geant4

Public inputs only: Geant4 11.3.2 (the conda-forge build of the [hep-simlib](https://github.com/RobMina/hep-simlib)
Geant4 image) through `g4brem.cc`, built from source in the job (`CMakeLists.txt`). The program builds the physics
list, runs zero events so the tables exist, then calls the eBrem process's `eBremLPM` model directly:

- the cross section above k and the restricted loss below k on 33 log-spaced k from 1 MeV to 0.99 T (the binned
  dsigma/dk is the difference of the cross section between grid points), and the total loss;
- the process: `G4EmCalculator::GetCrossSectionPerVolume` (the lambda table, which carries the continuity factor at
  the 1 GeV switch from G4SeltzerBergerModel) and `ComputeDEDX` at the couple's gamma cut (1 mm range cut);
- 400k calls of `SampleSecondaries` for an electron along +z (cut 1 MeV): the photon energy and 1 - cos of its angle.

Cases: liquid argon, iron and tungsten (NIST materials) at 2, 10, 100, 1000 and 10000 GeV kinetic energy, in three
configurations: `FTFP_BERT_EMZ` (EM option 4: G4Generator2BS angles), `FTFP_BERT` (option 0: G4ModifiedTsai) and
`FTFP_BERT_EMZ` with LPM off. The LPM flag is set after the physics list is built (its EM constructor resets the EM
parameters to their defaults) and the flag Geant4 actually used is what `summary.json` records. The materials are single
elements: `SampleSecondaries` picks the target atom with the couple's own element selectors, not ones at the 1 MeV cut,
which would matter only for compounds.

Arms (`compare.py`): Geant4 half B against half A (the null, samples only), the NumPy reference `ebrem_rel` / `ebrem`
(float64), and the JAX twin `ebrem_rel_jax` in float64 and float32, each with 400k draws per case and the material
as Geant4 built it (density, composition).

Criteria (`criteria.json`, declared before the capture): grid deviations within 2e-3 (binned dsigma/dk 5e-3, float32
5e-4 more); process table within 5e-3 and `ComputeDEDX` within 2e-3; two-sample chi2 on 40 equal-probability bins and
KS of ln k and (up to 1 TeV) of ln(1 - cos), Bonferroni over the arm, pass if the corrected minimum p >= 0.001.

Run: `run_g4.sbatch WORK SIMKERNELS G4_SIF`, then `run_compare.sbatch WORK SIMKERNELS PYLIBS SIF`.

## Result

Geant4 11.3.2 (`geant4-11-03-patch-02`), 3 configurations x 3 materials x 5 energies = 45 cases, 400k draws per arm
and case; criteria file SHA-256 `72e91b23...`. Every arm passes every criterion.

| arm | max rel. dev. cross section / restricted loss / total loss (33-point grid) | binned dsigma/dk | sample tests (162, Bonferroni min p) | open lanes |
|---|---|---|---|---|
| Geant4 half B vs half A (null) | | | 1.0 | |
| NumPy `ebrem_rel` (float64) | 8.6e-6 / 8.6e-6 / 8.6e-6 | 1.7e-5 | 1.0 | 0 |
| JAX `ebrem_rel_jax` float64 | 8.6e-6 / 8.6e-6 / 8.6e-6 | 1.7e-5 | 0.64 | 0 |
| JAX `ebrem_rel_jax` float32 | 1.4e-5 / 9.2e-6 / 9.1e-6 | 3.3e-4 | 0.39 | 0 |

Process level (both models with the continuity factor at 1 GeV): `GetCrossSectionPerVolume` (lambda table) within
5.0e-5 (its interpolation), `ComputeDEDX` within 6.9e-7. The kernels' material constants match Geant4's to 1e-5
(radiation length, electron density). With LPM off Geant4's cross section above 1 MeV in tungsten is 4.1 times the LPM
value at 10 TeV (1.4 times at 100 GeV), and the kernels follow both settings to 1e-5.
