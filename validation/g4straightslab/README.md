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

`record.json`, at 05ee881 (the option and the campaign as declared, amendments 1 and 2). The null arm passes (min p
0.16 and 0.18 per case) and parity holds in both device floats, so the campaign stands. **The rule arms fail the pass
line**, so the option is not validated and the straight default stays off:

| Arm | Bonferroni min p (loss) | worst | S1 stop z chi2/39 | S3 stop z chi2/39 |
|---|---|---|---|---|
| null | 1.0 | | 22 | 48 |
| numpy_rule | 1e-130 | S3 stop z | 437 | 747 |
| device_rule_float64 | 4e-120 | S3 stop z | 417 | 695 |
| device_rule_float32 | 1e-115 | S3 stop z | 433 | 674 |
| numpy_cut (no pass line) | 1e-183 | S3 stop z | 226 | 1001 |
| numpy_default (no pass line) | 0 | S3 layers | 3550 | 5173 |

Iron before the stop, mean in mm (rms/mean):

| Case | Geant4 | numpy_rule | numpy_cut | numpy_default | device f64 | device f32 |
|---|---|---|---|---|---|---|
| S1 | 280.07 (0.0319) | 279.72 (0.0308) | 280.10 (0.0308) | 280.10 (0.0355) | 279.74 (0.0308) | 279.72 (0.0308) |
| S3 | 1398.32 (0.0398) | 1394.24 (0.0401) | 1393.55 (0.0402) | 1393.53 (0.0482) | 1394.32 (0.0404) | 1394.38 (0.0402) |

- The delta-ray cut fixes the range straggling: rms/mean within 4 % of Geant4's with it, 11 % and 21 % wide without.
- The rule shifts the mean range by -0.37 +- 0.03 mm in S1 (away from Geant4, which the cut alone matches to 0.03 mm)
  and by +0.69 +- 0.18 mm in S3 (toward Geant4, which every arm misses by 4-5 mm, 0.3 %).
- The NumPy and device rule arms agree with each other in both floats; the failure is the model, not the port.
- The scattering observables (no pass line) are far off in every arm: the mean |theta_x| at the last plane is 9 % (S1)
  and 11 % (S3) above Geant4's with the straight transport's Highland kinks. Which of the remaining depth differences
  come from the scattering (path length per unit depth) and which from the mean loss is not separated here.
