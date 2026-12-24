# Straight-line muon transport against field-free Geant4

Validates Geant4's continuous-loss mean rule per slice of `slab_loss` (`transport.mean_loss_rule`,
`LIN_LOSS_LIMIT` = 1 %) on the straight-line transport, where it is an option: `transport.step_transport(...,
range_mean=True)` and `transport_jax.StepTransport(..., range_mean=True)` with `field=None`. The field transport has
used the rule since amendment 10 of [validation/g4fieldslab](../g4fieldslab/README.md). The straight transport keeps
its default (off), so its output for a seed is unchanged. Switching that default is a separate decision, taken after
the downstream workflows that use the straight transport are checked.

Without the rule, each slice's mean is dE/dx at the slice start times the slice, which misses how dE/dx changes along
the slowing muon. In iron that is too little loss below minimum ionisation and too much above it.

## Reference

Cases B1 and B3 of validation/g4fieldslab without the magnetic field: the same TMS-like stack of iron, vinyltoluene and
air, mu- at normal incidence with 500 and 2000 MeV/c, Geant4 11.3.2 QGSP_BERT with muon lateral displacement and a
1 mm step limit in iron, every secondary killed at birth. The program is validation/g4fieldslab `fieldslab.cc` with
`field=none` (no field manager). The cases are `S1` (as B1) and `S3` (as B3) in `campaign.json`, 2 x 100k muons each in
independent halves A and B.

## Criteria

Declared in `criteria.json` before any capture or comparison of this campaign, and amended twice (dated in the file,
with what was seen) before the full comparison:

- Arms: Geant4 B vs A (null); the NumPy transport with the rule and Geant4's delta-ray cut (`numpy_rule`), with the
  cut alone (`numpy_cut`) and with the current default, neither (`numpy_default`); the device transport with the rule
  and the cut in float64 and float32. 200k kernel muons per arm and case.
- Observables and tests are those of validation/g4fieldslab, without the bend-sign fraction.
- Each rule arm passes when the Bonferroni-corrected minimum p over the loss observables of both cases is at least
  0.001. The loss observables are the stopped, back and side fractions, stop z, layers crossed and exit |p|.
- The scattering observables (exit and last-plane positions and angles) are recorded with no pass line. The rule does
  not change them, and the straight transport's Highland scattering (one kink per step) was never matched to Geant4.
- `numpy_cut` and `numpy_default` are recorded with the same tests and no pass line: they show what the rule and the
  cut change.
- The rule arms take the delta-ray cut (amendment 2): `delta_cut` on straight lines, an option like `range_mean`,
  default off. Without it the straight transport samples Urban fluctuations over the whole delta spectrum, and its
  range straggling is wider than Geant4's whatever the rule does. The field transport has always used the cut.
- Parity: the field=None track sets of validation/g4fieldslab `parity.py` hash identically to main's (at the commit
  `criteria.json` names), in both device floats.
- The kernels step 25 mm (amendment 1). Each material is then one contiguous piece in every step, so the transport's
  stop point (the material's entry in the step plus the remaining range) is exact. At the default 500 mm a step spans
  up to 10 plates, and the stop point is placed as if the step's iron were one block. Stop z and layers would then
  measure that placement, not the loss the rule changes.
- `--combine` refuses a record set that lacks an arm, a case or the full event count, or that holds an arm twice.

## Running

```
sbatch -A <account> -p <partition> -c 8 --mem 16G -t <time> -o <log> \
  validation/g4straightslab/run_g4.sbatch WORK SIMKERNELS G4_SIF 1 run
sbatch -A <account> -p <partition> -c 1 --mem 8G -t <time> --array=0-6 -o <log> \
  validation/g4straightslab/run_analysis.sbatch WORK SIMKERNELS ANA_SIF MAIN run
python validation/g4straightslab/straight.py --combine WORK/out/*.json --output validation/g4straightslab/record.json
```

## Result

Not run yet.
