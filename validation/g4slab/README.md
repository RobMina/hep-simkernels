# Electron and positron slabs against Geant4

Public inputs only: one slab of a NIST material in vacuum (`campaign.py` writes the GDML), a fixed-energy e- or e+ gun
at normal incidence, and Geant4 11.3.2 through the experiment-neutral recorder of
[hep-simlib](https://github.com/RobMina/hep-simlib) (`recorder/`, built from source in the job). The reference
configuration, chosen by the user: `FTFP_BERT_EMZ` (EM option 4) at its defaults, default production cuts.

| Case | Material, thickness | Particle, energy | Geant4 events |
|---|---|---|---|
| al_0p1_e-_105, al_0p1_e-_95 | Al 0.1 mm | e- 105, 95 MeV | 2 x 500k each |
| al_1_e-_105, al_1_e+_105, al_1_e-_20 | Al 1 mm | e- 105, e+ 105, e- 20 MeV | 2 x 500k each |
| mylar_2_e-_105, mylar_2_e+_50 | Mylar 2 mm | e- 105, e+ 50 MeV | 2 x 500k each |
| w_0p35_e-_105, w_0p35_e+_50 | W 0.35 mm | e- 105, e+ 50 MeV | 2 x 500k each |
| w_3p5_e-_105 | W 3.5 mm (1 X0) | e- 105 MeV | 2 x 100k |

Arms (`analyze.py`): Geant4 half B against half A (the null: it measures the test's own false-failure rate);
`eslab` (NumPy, float64, on as many primaries as Geant4); `eslab_jax` in float64 and float32 (200k primaries). The
kernels use Geant4's production thresholds of each material (read from the couple table of the run). Observables: the
primary's fate (transmitted, reflected, absorbed), the transmitted primaries' energy loss, exit polar angle and
lateral displacement on the exit face, the reflected primaries' exit energy, and the primary's direct photons and
delta rays (per primary; spectra in the NumPy arm).

## Criteria (`criteria.json`)

Declared before any capture: two-sample chi2 for the distributions, z tests for fractions and yields, Bonferroni over
every test of an arm, pass if the corrected minimum p is at least 0.001; `al_0p1_e-_95` is reported without a pass
line (Geant4 option 4 changes its multiple-scattering model at 100 MeV, next to that case). Two amendments, both after
the pilot (2 x 10k events per case) and before any campaign output, are recorded in the file:
1. stopped and annihilated primaries are compared as one absorbed fraction (the recorder's end state cannot tell an
   in-flight annihilation from one at rest);
2. the lateral displacement of the five single-step thin-slab cases above 100 MeV has no pass line: there Geant4's
   WentzelVI caps the displacement at the safety, about 0 on a boundary-limited step, so most exits sit at r = 0
   exactly (83 % in 1 mm Al, 98 % in 0.1 mm Al).

## Result (2026-12-19, `829555a`): every arm passes (closed)

| Arm | tests | Bonferroni min p | verdict |
|---|---|---|---|
| null (Geant4 B vs A) | 96 | 0.91 | pass |
| eslab, NumPy float64 | 85 | 0.0066 | pass |
| eslab_jax, float64 | 67 | 0.83 | pass |
| eslab_jax, float32 | 67 | 0.0021 | pass |

Same Geant4 captures and `criteria.json` (unchanged, its hash is in `record.json`) as the first campaign below. NumPy
arm per case (chi2/ndf for distributions, Geant4 / kernel for fractions and yields; **bold**: uncorrected p < 0.001):

| Case | transmitted | reflected | absorbed | loss | exit angle | displacement | reflected T | photons / primary | deltas / primary | photon spectrum | delta spectrum |
|---|---|---|---|---|---|---|---|---|---|---|---|
| al_0p1_e-_105 | 1/1 | - | - | 0.7 | 1.5 | 0 (no line) | - | 0.0139/0.01369 | 0.004375/0.004339 | 1.1 | 0.6 |
| al_0p1_e-_95 (no line) | 1/1 | 0/1e-06 | - | 1.2 | 0.6 | 0.9 | - | 0.01375/0.013 | 0.004208/0.004047 | 1.3 | 1.2 |
| al_1_e+_105 | 0.9995/0.9995 | 2e-06/5e-06 | 0.000525/0.000485 | 0.7 | 0.7 | 1.9 (no line) | - | 0.138/0.138 | 0.04153/0.0416 | 0.9 | 1.4 |
| al_1_e-_105 | 1/1 | 6e-06/3e-06 | 1.8e-05/1.1e-05 | 1.0 | 0.8 | 2.0 (no line) | - | 0.1377/0.1381 | 0.04322/0.04311 | 1.1 | 1.1 |
| al_1_e-_20 | 0.9999/0.9999 | 7.5e-05/7.6e-05 | 6.1e-05/6.4e-05 | 1.1 | 1.1 | 1.1 | - | 0.115/0.1134 | 0.04281/0.04231 | 1.3 | 1.2 |
| mylar_2_e-_105 | 1/1 | 2e-06/1e-06 | 5e-06/3e-06 | 1.3 | 1.3 | 0.7 (no line) | - | 0.09534/0.09504 | 0.0677/0.06739 | 0.9 | 1.2 |
| mylar_2_e+_50 | 0.999/0.999 | 4e-06/3e-06 | 0.001038/0.000981 | 1.1 | 0.7 | 1.0 | - | **0.09255/0.09086** | 0.06405/0.06338 | 1.2 | 1.1 |
| w_0p35_e-_105 | 0.9987/0.9988 | 0.000392/0.000396 | 0.000866/0.000784 | 0.8 | 0.8 | 1.2 (no line) | - | 0.8402/0.8385 | 0.02491/0.02478 | 1.1 | 1.3 |
| w_0p35_e+_50 | 0.9963/0.9962 | 0.000599/0.000569 | 0.003081/0.003201 | 1.0 | 1.0 | 1.1 | 1.2 | 0.7317/0.73 | 0.02052/0.02025 | 1.2 | 0.8 |
| w_3p5_e-_105 | **0.8154/0.8113** | 0.00321/0.003495 | 0.1814/0.1853 | 0.9 | 0.9 | 1.0 | 0.9 | 7.807/7.807 | 0.2495/0.2469 | 1.2 | 1.3 |

The two bold entries are 1.8 % fewer bremsstrahlung photons per primary for 50 MeV positrons in Mylar and 0.5 %
less transmission through 1 X0 of tungsten; both pass after the correction. Two kernel defects show in the
report-only case `al_0p1_e-_95` (next to Geant4's 100 MeV model switch) and are fixed separately:
1. The photon and delta yields are 4-8 % low in this case and 1-2 % low in the other cases below 100 MeV. The
   kernel redraws the free path to the next photon or delta every step, while the GS step mode depends on it: a
   draw shorter than the skin makes a single-scattering step, whose collision usually comes first and discards the
   draw. Short draws are lost and the rate per path falls where steps are short, near the faces. Geant4 keeps the
   number of interaction lengths left from step to step instead.
2. The float32 exit angle fails (chi2/ndf 7.4 against 1.0 in float64): an msc step planned to the safety at normal
   incidence rounds its path to the safety in float32, the face query reads it as an exit and the step's angle is
   dropped.

History. The first campaign (2026-11-21, `52162d6`, the class-II scheme on the single-scattering cross section)
passed the null and failed the kernel on the exit angle of every thin slab and the displacement (`diag.json` holds
its quantiles). Porting option 4's cross sections (Mott-corrected screened Rutherford below 100 MeV, WentzelVI above)
fixed the angle; a diagnostic of that version (100k device primaries per case) still found the lateral displacement
2-4 % wider than Geant4's in q50 and q90 in every case below 100 MeV, with the angle within 1 %. The class-II
transport with a random hinge approximates exact transport, while Geant4 takes its own condensed-history GS step.
`emsc_gs` now follows that step (step limitation, SampleMSC, Kawrakow's displacement), and the result above is for
it.

## Running

```bash
sbatch ... run_g4.sbatch WORK SIMKERNELS SIMLIB G4_IMAGE ANA_IMAGE 1        # captures (0.02 = the pilot)
sbatch --array=0-29 ... run_analysis.sbatch WORK SIMKERNELS SIMLIB ANA_IMAGE
python validation/g4slab/analyze.py --combine WORK/rec_*.json --output record.json
```

Cost of the first campaign: 0.9 core-h of Geant4 (184 shards on 8 cores, 36 GB of captures, not kept in the
repository), about 11 core-h of comparison, 0.5 core-h of diagnostics; with the pilot about 13 core-h. The comparison
above took 16.8 core-h (three NumPy tasks were rerun with 12 GB after running out of 6 GB). The records hold summary
statistics only.
