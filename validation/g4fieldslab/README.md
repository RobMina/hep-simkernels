# Muons through magnetised iron against Geant4

Validation of `transport.step_transport(..., field=...)` and its device twin `transport_jax.StepTransport(field=...)`:
muon stepping with energy loss, multiple scattering and radiative loss inside a magnetic field, in float64 and
float32. Public inputs only: iron plates in a uniform or two-region field, a muon gun at normal incidence, and Geant4
11.3.2 through the small app `fieldslab.cc` (the hep-simlib recorder has no field option). The reference
configuration, chosen by the user: `QGSP_BERT` (EM option 0) at its default production cuts; every secondary is killed
at birth, so the primary's loss is unchanged and delta rays are not followed (as `validation/g4musec`).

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
10 mm. Arms: Geant4 half B against half A (the null: it measures the tests' own false-failure rate); NumPy float64
on 100k muons per case; the device kernel in float64 and in float32 on 200k (CPU JAX).

Observables: the fractions stopped, leaving through the back, leaving through the front or a side, and the fraction
of back exits bent the way the charge bends in the field it starts in; the stop depth; the exit |p|, position and
angles in the bend and non-bend planes; in the stack, the layers crossed and the position and angles where the muon
first entered its deepest scintillator layer (the last plane).

## Criteria (`criteria.json`)

Declared before any output: two-sample chi2 on 40 equal-probability bins and z tests for fractions, Bonferroni over
every test of an arm, pass if the corrected minimum p is at least 0.001. The null must pass or the campaign is void.
Geant4 muons that decay in flight are removed before the tests (the kernels have no decay); their count is recorded.
Deterministic checks: (i) `field=None` reproduces main bit for bit on the `validation/step_transport` track sets
(`parity.py`), NumPy and device, both floats; (ii) with every material removed, the stepper is `ehelix.propagate`
(q99 end-point distance <= 1e-6 mm in float64, <= 0.1 mm in float32); (iii) the device arm against the NumPy arm per
case (stopped fraction within 4 sigma, mean stop depth and mean deflection within 2 %). Descriptive: the iron
thickness to the stop point against the PDG CSDA range in iron (`pdg_iron.json`), the Geant4 material constants
against the registered materials, timing.

## Running

```
sbatch ... run_g4.sbatch WORK SIMKERNELS G4_SIF 0.05 pilot ANA_SIF   # build, 2 x 5k per case, analysis smoke test
sbatch ... run_g4.sbatch WORK SIMKERNELS G4_SIF 1 run                # the campaign
sbatch ... --array=0-11 run_analysis.sbatch WORK SIMKERNELS ANA_SIF MAIN run
python validation/g4fieldslab/analyze.py --combine WORK/out/*.json --output-dir validation/g4fieldslab
```

## Result

Pending.
