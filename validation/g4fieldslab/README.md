# Muons through magnetised iron against Geant4

Validation of `transport.step_transport(..., field=...)` and its device twin `transport_jax.StepTransport(field=...)`:
muon stepping with energy loss, multiple scattering and radiative loss inside a magnetic field, in float64 and
float32. Public inputs only: iron plates in a uniform or two-region field, a muon gun at normal incidence, and Geant4
11.3.2 through the small app `fieldslab.cc` (the hep-simlib recorder has no field option). The reference
configuration of this validation: `QGSP_BERT` (EM option 0) at its default production cuts, with multiple-scattering
lateral displacement for muons and hadrons switched on (`G4EmParameters::SetMuHadLateralDisplacement(true)`, as a
production consumer of the kernel runs Geant4; amendment 1); every secondary is killed at birth, so the primary's loss
is unchanged and delta rays are not followed (as `validation/g4musec`).

Geometry (`campaign.json`, `campaign.py`): z the beam axis, y the field, x the bend plane; an air box of +-5 m
transversely from z = -2 mm to the back face. Fields are `field.UniformRegions`: "uniform", 1 T along y everywhere;
"tms3", +1 T for |x| <= 1 m and -1 T outside (the two-region layout of a TMS-style simulation).

| Case | Geometry | Field | Muons | Geant4 events |
|---|---|---|---|---|
| A1-A4 | one Fe plate, 40 mm | uniform | mu-, mu+ at 0.5 and 3 GeV/c | 2 x 100k each |
| B1-B6 | stack: 34 x 15 mm, 22 x 40 mm, 24 x 80 mm Fe, each followed by 10 mm vinyltoluene and 25 mm air | uniform | mu- at 0.5, 1, 2, 3, 5 GeV/c; mu+ at 2 GeV/c | 2 x 100k each |
| C1-C2 | the stack | tms3 | mu- from x = +950 mm, mu+ from x = -950 mm, 2 GeV/c | 2 x 100k each |

The kernels (`analyze.py`) run the same box as z layers (`ZLayers`: a step_transport column and a StepTransport
navigator) with the registered `G4_Fe`, `G4_PLASTIC_SC_VINYLTOLUENE` and `G4_AIR`, step 500 mm, helix substeps of
10 mm, the delta cut at Geant4's e- production thresholds (0.955 MeV in iron, 0.282 MeV in vinyltoluene) and the
single-scattering tail on, and the G4MuBetheBlochModel dE/dx corrections (`mucorr`: shell, Barkas, Bloch, Mott,
Kokoulin) with each case's charge (amendment 2; the transport's default). Arms: Geant4 half B against half A (the null: it measures the tests' own false-failure rate); NumPy float64
on 100k muons per case; the device kernel in float64 and in float32 on 200k (CPU JAX).

Observables: the fractions stopped, leaving through the back, leaving through the front or a side, and the fraction
of back exits bent the way the charge bends in the field it starts in; the stop depth; the exit |p|, position and
angles in the bend and non-bend planes; in the stack, the layers crossed and the position and angles where the muon
first entered its deepest scintillator layer (the last plane).

## Criteria (`criteria.json`)

Declared before any output: two-sample chi2 on 40 equal-probability bins and z tests for fractions, Bonferroni over
every test of an arm, pass if the corrected minimum p is at least 0.001. The null must pass or the campaign is void.
Geant4 muons that decay in flight are removed before the tests (the kernels have no decay); their count is recorded.
Deterministic checks: (i) `field=None` with `corrections=False` reproduces main (3a70890) bit for bit on the
`validation/step_transport` track sets (`parity.py`), NumPy and device, both floats; (ii) with every material removed, the stepper is `ehelix.propagate`
(q99 end-point distance <= 1e-6 mm in float64, <= 0.1 mm in float32); (iii) the device arm against the NumPy arm per
case (stopped fraction within 4 sigma, mean stop depth and mean deflection within 2 %). Descriptive: the iron
thickness to the stop point against the PDG CSDA range in iron (`pdg_iron.json`), the Geant4 material constants
against the registered materials, timing.

Amendment 1 (2026-12-16, recorded in `criteria.json` before the runs it affects): after stage 1 failed as declared
(below), the reference gained muon lateral displacement (new captures, seed base 7400000) and the kernels the delta
cut and the single-scattering tail; tests, thresholds and the pass rule are unchanged.

Amendment 2 (2026-12-17, recorded in `criteria.json` before the analysis stage it affects): the kernel arms run with
the dE/dx corrections, which became the default of `step_transport` and `StepTransport`; parity is taken with
`corrections=False` against main 3a70890. Tests, thresholds and the pass rule are unchanged. Including the corrections
was planned before the amendment-1 captures were made (Geant4's muIoni applies them; the kernels' loss had none);
`validation/g4mudedx` then measured the uncorrected loss against muIoni at up to 2.4 % off at 10-250 MeV and 1.9 % at
100 GeV (0.03 % with them). Between the
captures and amendment 2, the pilot's 10k smoke analysis (the first 5k events of shards 000 and 001 of each case, a
subset of the reference) and a diagnostic of the lateral spread behind 40 mm of iron on the captures were looked at;
neither is a record, and neither changed a test or a threshold.

Expected failures (stated 2026-12-17, after the analysis stage was submitted and before its records were combined;
the model decision was taken on 2026-12-16): the exit x and y and the last-plane x and y of the kernel arms. Geant4's
WentzelVI takes about one multiple-scattering step through a slab, and its exit spread, with lateral displacement
on, is 13 % (500 MeV/c) and 9 % (3 GeV/c) below the Fermi-Eyges/PDG value theta0 L / sqrt(3); the kernel's
correlated Highland displacement reproduces the PDG value. This is a documented model difference, not tuned away:
these tests stay failures under the declared criteria, so the kernel arms are expected to fail.

## Running

```
sbatch ... run_g4.sbatch WORK SIMKERNELS G4_SIF 0.05 pilot ANA_SIF   # build, 2 x 5k per case, analysis smoke test
sbatch ... run_g4.sbatch WORK SIMKERNELS G4_SIF 1 run                # the campaign
sbatch ... --array=0-36 run_analysis.sbatch WORK SIMKERNELS ANA_SIF MAIN run   # 3 x 12 cases + the checks
python validation/g4fieldslab/analyze.py --combine WORK/out/*.json --output-dir validation/g4fieldslab
```

## Result

Pending (amendment 2 analysis).

### Stage 1 (superseded reference and kernel; failed as declared)

Under the criteria as first declared (no muon lateral displacement in Geant4; kernels with the unrestricted Urban
loss and a Gaussian scattering core only), on the full Geant4 campaign (2 x 100k per case) and the float64 arms
(`record_stage1_float64.json`, summary statistics):

| Arm | Tests | Bonferroni min p | Verdict |
|---|---|---|---|
| null (Geant4 B vs A) | 114 | 0.36 | pass |
| NumPy float64 | 114 | < 1e-300 | fail |
| device float64 | 114 | < 1e-300 | fail |
| parity (`field=None` vs main), NumPy and device, both floats | 16 sets | bit-identical | pass |
| vacuum vs `ehelix.propagate` | q99 8e-12 mm (NumPy), 1.5e-11 mm (device float64), 0.072 mm (device float32) | | pass |

What failed, kernel against Geant4: the lateral spread behind 40 mm of iron (+37 % at 0.5 GeV/c, +27 % at 3 GeV/c;
Geant4's option 0 has no lateral displacement for muons), the exit-angle width (3-7 % narrower: no single-scattering
tail), the energy-loss and range straggling (+7 to +21 %: the unrestricted Urban sampler) and the mean range (0.1-0.3 %
short).
