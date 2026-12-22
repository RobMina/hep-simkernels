# Muons through magnetised iron against Geant4

Validation of `transport.step_transport(..., field=...)` and its device twin `transport_jax.StepTransport(field=...)`:
muon stepping with energy loss, multiple scattering and radiative loss inside a magnetic field, in float64 and
float32. Public inputs only: iron plates in a uniform or two-region field, a muon gun at normal incidence, and Geant4
11.3.2 through the small app `fieldslab.cc` (the hep-simlib recorder has no field option). The reference
configuration of this validation: `QGSP_BERT` (EM option 0) at its default production cuts, with multiple-scattering
lateral displacement for muons and hadrons switched on (`G4EmParameters::SetMuHadLateralDisplacement(true)`, as a
production consumer of the kernel runs Geant4; amendment 1) and a 1 mm step limit in the iron plates (`max_step_mm`,
amendment 4); every secondary is killed at birth, so the primary's loss is unchanged and delta rays are not followed
(as `validation/g4musec`).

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
Kokoulin) with each case's charge (amendment 2; the transport's default), the mixed scattering scheme under Geant4's
WentzelVI single-scattering law and the arc limit near the end of the range (amendment 5; the transport's defaults),
taken from the range in the material where each arc starts (amendment 9). Arms: Geant4 half B against half A (the
null: it measures the tests' own false-failure rate); NumPy float64 on 100k muons per case; the device kernel in
float64 and in float32 on 200k (CPU JAX).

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

Amendment 3 (2026-12-18, recorded in `criteria.json` before the analysis re-run it affects): after the amendment-2
analysis failed (result below; that verdict stands), the kernels' Gaussian scattering width per arc comes from
Lynch and Dahl (F = 0.98) on the chi_c^2 and the chi_c^2-weighted screening angle summed along the track, each arc
at its own momentum, in place of Highland on the cumulative x/X0 (`msc_width="lynch_dahl"`, the default;
`"highland"` gives the previous model). The reference, its captures, tests, thresholds and the pass rule are
unchanged; so is the list of expected failures.

Amendment 4 (2026-12-18, recorded in `criteria.json` before the captures it affects; the amendment-3 analysis was
not run): Geant4's own result depends on its step length in iron. With a 1 mm step limit and fresh seeds, against the
default-stepping captures: the bend behind 40 mm of iron at 0.5 GeV/c +2.5 % (1M muons, 9 sigma) and its exit-angle
width +2.4 %; in the stack at 2 GeV/c the stop z -5.0 mm (-0.17 %), its width +1.5 % and the last-plane angle widths
+1.4 % and +2.2 % (100k muons). The reference is re-captured with the 1 mm limit (`campaign.json` `max_step_mm` 1.0,
seed base 7500000). Convergence, checked first: 0.5 mm against 1 mm moves the slab bend by -0.19 % (0.7 sigma), the
stack stop z by -0.4 mm (0.7 sigma) and the widths by 0.7 % or less. Kernels, tests, thresholds, the pass rule and
the expected failures are unchanged.

Amendment 5 (2026-12-19, recorded in `criteria.json` before the analysis re-run it affects; the amendment-4 captures
are reused): after the amendment-4 analysis failed (result below; that verdict stands), the kernels scatter each arc
in the mixed scheme of Geant4's muon physics (WentzelVI with single Coulomb scattering): a Gaussian core of the
collisions below an angle theta_c and the single scatters above it, both under the single-scattering law of Geant4's
`G4WentzelOKandVIxSection` (Thomas-Fermi screening, the exponential nuclear form factor, the spin, Mott and recoil
weight), with no state carried along the track (`msc_width="mixed"`, the default). Every arc is also at most Geant4's
muon step function of the residual range (dRoverRange 0.2, finalRange 0.1 mm; `transport.RANGE_STEP`). The reason, in
diagnostics on the amendment-4 captures (not records): the cumulative Lynch-Dahl core already holds part of the
single-scattering tail the kernel then adds, Geant4's screening angle in iron is 1.51 times Moliere's, and Geant4's
form factor cuts the tail less. With the mixed scheme the slab exit-angle and exit-position widths come within 0.6 %
of Geant4, the stack's stop-depth, layer and last-plane position widths within 1.3 % and the stop-z mean within 2 mm.
The last-plane angle widths stay 1.8-3.7 % narrow: the plane is the iron's back face, and the declared observable reads
the kernel's direction there before the crossing arc's scattering (a diagnostic that includes it gives +0.4 to
+1.9 %). The reference, tests, observables, thresholds, the pass rule and the expected failures are unchanged.

Amendment 6 (2026-12-19, recorded in `criteria.json` before the amendment-5 analysis was run): Geant4 ends every step
on a volume boundary; the kernels now end every field arc on the first material boundary along its chord
(`transport.BOUNDARY_ARCS`), and `kernel_last_plane` reads a crossing arc that ends on the plane (within 0.1 mm) after
its scattering kick: the next arc's start tangent, its start moved along it to the plane, or the end state of the
track's last arc. The reason: with the kick at the end of an arc that straddles the plane, the last-plane angle
depends on where the arc ends (10 mm arcs read 1.8-3.7 % narrow, 2.5 mm arcs and a read after the kick bracket
Geant4). The reference, the mixed scheme, tests, the other observables, thresholds, the pass rule and the expected
failures are unchanged.

Amendment 7 (2026-12-19, recorded before the rerun it affects; the amendment-6 records were not combined): every
device arm of the stack cases stopped with the transport's fail-closed error, a track needing more than the 1200
segments of the device buffer (`seg_cap`; boundary-aligned arcs add about 30 % arcs per track). The stack cases'
`seg_cap` is now 2400; a track that fits gives the same output for any `seg_cap`. Only those arms are rerun: the other
amendment-6 records (null and NumPy arms, slab device arms, parity and vacuum) are reused, and `--combine` accepts
their criteria hash for records without a stack device arm. Nothing else changes.

Amendment 8 (2026-12-19, before the stack device rerun): the amendment-7 rerun ran at least 3.5 times slower than
under amendment 4 and was cancelled before any task finished; on the device each boundary cut queried the material
column twice more for the whole batch. After a cut the chord holds one material, so the device now takes its column
from the new chord length; chords whose materials are not single stretches are queried again. The NumPy kernel, and
the reused records, are unchanged.

Amendment 9 (2026-12-20, before any rerun under it): a probe of the amendment-8 device arm (B1, float32) passed its
900 s limit against 503 s under amendment 4. A timing diagnostic (one 4096-track B1 batch; not a record) found 184
arcs per track on average (96 before) but up to 1227 for the longest track, which sets the batch's time (53.6 s
against 8.8 s); the tail was there with boundary arcs off too. Amendment 5's range arc limit took the shortest range
of all the world's materials, iron's, for every arc, so a slow muon in an air gap or in vinyltoluene took arcs of 0.1
to 0.2 mm. Geant4 limits a step by the range in its own material: each arc now first ends on the first material
boundary, then is limited by the range in the material where it starts (`transport.start_range`), in the NumPy and
the device kernel. No earlier record is reused: every arm of every case and the parity and vacuum checks are rerun,
and the amendment-7 reuse is withdrawn (`revokes_reuse`, read by `--combine`).

Amendment 10 (2026-12-21, before any rerun under it): the amendment-9 records failed both device arms on B1 alone.
Diagnostics (not records) found no device rule that moves the B1 depth, and the NumPy arm fails B1 too at the device
arm's 199877 muons: both kernels stop 0.06-0.10 % deeper than Geant4 there, with a path 0.16-0.24 % longer than
Geant4's track length. The kernel dE/dx equals Geant4's, but `slab_loss` took each slice's mean as dE/dx at the slice
start times a slice of at least 5 % of the kinetic energy, which misses the integrated dE/dx (10 mm of iron: -0.5 % at
200 MeV/c, +0.07 % at 500 MeV/c). The field transport now takes each slice's mean by Geant4's continuous-loss rule
(`transport.mean_loss_rule`): dE/dx times the slice up to 1 % of the kinetic energy, the range table of the muon's
charge beyond (applied to the full mean loss; Geant4 applies it to the restricted part, with the same total). With 1 % slices instead, the NumPy arm passed every B1 and B3 test. The straight transport is
unchanged. No earlier record is reused.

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

### Amendment 10 (current kernel)

Amendment 10 analysis on the amendment-4 captures (2 x 100k Geant4 muons per case, 12 cases), kernels as under
amendment 9 with each slice of the field transport's loss taking Geant4's continuous-loss rule (`record_float64.json`,
`record_float32.json`, summary statistics; no earlier record reused; kernels at 391e96d, the commits after it change
no output for a muon's charge). **Every arm passes:**

| Arm | Tests | Failing (Bonferroni p < 1e-3) | Bonferroni min p | Verdict |
|---|---|---|---|---|
| null (Geant4 B vs A) | 114 | 0 | 1 | pass |
| NumPy float64 | 114 | 0 | 0.90 | pass |
| device float64 | 114 | 0 | 0.017 | pass |
| device float32 | 114 | 0 | 0.0010 | pass |
| parity (`field=None`, `corrections=False` vs main), NumPy and device, both floats | 16 sets each | bit-identical | | pass |
| vacuum vs `ehelix.propagate` (uniform, tms3) | q99 8e-12 mm (NumPy), 1.5e-11 mm (device float64), 0.072 mm (device float32) | | | pass |
| device vs NumPy, every case | stopped fraction, mean stop depth, mean deflection | | | pass |

Lowest raw p per case and arm (the Bonferroni threshold is raw p 8.8e-6):

| Case | NumPy | device float64 | device float32 |
|---|---|---|---|
| A1 | 0.029 (exit p) | 1.5e-4 (exit p) | 0.0035 (exit p) |
| A2 | 0.024 (sign) | 0.068 (exit angle y) | 0.013 (exit p) |
| A3 | 0.093 (exit p) | 0.057 (exit p) | 0.094 (exit y) |
| A4 | 0.026 (exit x) | 0.37 (exit x) | 0.094 (exit x) |
| B1 | 0.0079 (last angle x) | 0.16 (front or side) | 0.015 (last y) |
| B2 | 0.016 (last angle x) | 0.0097 (last angle x) | 9.0e-6 (last angle x) |
| B3 | 0.22 (layers) | 0.20 (last angle x) | 0.26 (last angle y) |
| B4 | 0.30 (layers) | 0.45 (last angle y) | 0.13 (stop z) |
| B5 | 0.088 (sign) | 0.0067 (sign) | 0.0015 (sign) |
| B6 | 0.059 (last angle y) | 0.081 (last angle y) | 0.29 (last angle x) |
| C1 | 0.022 (last y) | 0.0044 (layers) | 0.019 (layers) |
| C2 | 0.0087 (layers) | 0.049 (layers) | 0.19 (layers) |

B1 now agrees: the kernel stop z is within 0.13 mm of Geant4's 800.9 mm in every arm (it was +0.8 mm on the
device under amendment 9). The lowest test is the B2 last-plane angle in float32, just above the threshold: the
device mean is 0.0016 to 0.0018 rad above Geant4's in both floats and its width +0.8 % in float32 (+0.6 % in
float64, where the test passes at raw p 0.0097); under amendment 9 the same test gave raw p 1e-4 and 8e-5. In the
stack cases the device stops muons 0.2 to 3 mm (up to 0.05 %) shallower than Geant4, inside the tests' resolution.

### Amendment 9 (superseded kernel; device arms failed on B1)

Amendment 9 analysis on the amendment-4 captures (2 x 100k Geant4 muons per case, 12 cases), kernels with the mixed
scattering scheme under the WentzelVI law, boundary-aligned arcs and the range arc limit from the start material's
range (amendments 5, 6 and 9) (`record_amend9_float64.json`, `record_amend9_float32.json`, summary
statistics; no earlier record reused). Amendments 5 to 8 produced no complete record. **The null and NumPy arms pass;
both device arms fail on one test, the layers reached in B1:**

| Arm | Tests | Failing (Bonferroni p < 1e-3) | Bonferroni min p | Verdict |
|---|---|---|---|---|
| null (Geant4 B vs A) | 114 | 0 | 1 | pass |
| NumPy float64 | 114 | 0 | 0.010 | pass |
| device float64 | 114 | 1 (B1 layers) | 2e-7 | fail |
| device float32 | 114 | 1 (B1 layers) | 9e-7 | fail |
| parity (`field=None`, `corrections=False` vs main), NumPy and device, both floats | 16 sets each | bit-identical | | pass |
| vacuum vs `ehelix.propagate` (uniform, tms3) | q99 8e-12 mm (NumPy), 1.5e-11 mm (device float64), 0.072 mm (device float32) | | | pass |
| device vs NumPy, every case | stopped fraction, mean stop depth, mean deflection | | | pass |

B1 (mu- at 500 MeV/c, stopping after about 246 mm of iron): the kernel muons stop deeper than Geant4's, by +0.10 %
(device) and +0.07 % (NumPy) of the stop z; the mean number of layers reached is +0.13 to +0.14 % (device) and
+0.10 % (NumPy) high, with widths within 0.2 %. The layer count is a step function of the depth, so a shift of this
size moves muons across a plate's face and the chi2 on the 200k device sample fails (raw p 2e-9 and 7e-9; the 100k
NumPy sample gives raw p 1e-3). The next lowest, both passing the Bonferroni threshold (raw p 9e-6), are the B1
stop z on the device (raw p 8e-5 and 3e-5) and the B2 last-plane angle in float32 (raw p 8e-5, width +0.8 %). The
declared expected failures (exit and last-plane x and y) pass in every arm.

The cause, a slice-mean error both kernels share, is corrected by amendment 10. These records are kept as
`record_amend9_float64.json` and `record_amend9_float32.json`.

### Amendment 4 (superseded kernel; failed)

Amendment 4 analysis, full Geant4 campaign at the 1 mm step limit (2 x 100k per case, 12 cases), kernels with the
Lynch-Dahl width, the delta cut, the single-scattering tail, the lateral displacement and the dE/dx corrections
(`record_amend4_float64.json`, `record_amend4_float32.json`, summary statistics). **The kernel arms fail**, including tests beyond the
declared expected failures:

| Arm | Tests | Failing (Bonferroni p < 1e-3) | Bonferroni min p | Verdict |
|---|---|---|---|---|
| null (Geant4 B vs A) | 114 | 0 | 1 | pass |
| NumPy float64 | 114 | 61 | 7e-107 | fail |
| device float64 | 114 | 63 | 1e-143 | fail |
| device float32 | 114 | 65 | 2e-146 | fail |
| parity (`field=None`, `corrections=False` vs main), NumPy and device, both floats | 16 sets each | bit-identical | | pass |
| vacuum vs `ehelix.propagate` (uniform, tms3) | q99 8e-12 mm (NumPy), 1.5e-11 mm (device float64), 0.072 mm (device float32) | | | pass |
| device vs NumPy, every case | stopped fraction, mean stop depth, mean deflection | | | pass |

Kernel against Geant4 (ranges over the cases and the three kernel arms; widths are standard deviations):

| Test | Cases failing | Kernel vs Geant4 | Declared expected? |
|---|---|---|---|
| exit x, y | A1-A4, B5 | width -2.6 to -1.4 % (A), +3 to +7 % (B5) | yes |
| last-plane x, y | B1-B6, C1, C2 | width +1 to +7 % | yes |
| exit angle x, y | A1-A4, B5 | width -1.6 to -0.3 % (A), +0.9 to +1.3 % (B5); bend mean -1.0 to +1.4 % (A), -2.1 to -1.6 % (B5) | **no: failure** |
| last-plane angle x, y | B1-B6, C1, C2 | width -5.8 to +2.6 % (B), -2.4 to -0.2 % (C); bend mean within 0.5 % (B), +28 to +30 % of a small mean (C) | **no: failure** |
| stop z | B1-B6 | mean -0.14 to +0.02 %; width +1.6 to +4.6 % | **no: failure** |
| layers reached | B1-B6 | width +1.6 to +4.7 % | **no: failure** |
| correct-sign fraction | A1 (float32), A3, A4 (NumPy) | -1 % | **no: failure** |
| stopped / back fraction | B5 (float32) | stopped -0.5 % of the muons | **no: failure** |
| exit p, side fraction | none | | pass |

Against amendment 2 the stop z mean gap closed (-0.2 to -0.4 % then, C1 and C2 now pass) and the stop-depth width
moved from +4 to +7 % to +1.6 to +4.6 %; the exit-angle width behind the 40 mm slab is still 0.3 to 1.6 % narrow and
the stop-depth, layer and last-plane widths in the stack are still wide.

### Amendment 2 (superseded kernel; failed)

Amendment 2 analysis, full Geant4 campaign (2 x 100k per case, 12 cases), kernels with the delta cut, the
single-scattering tail, the lateral displacement and the dE/dx corrections (`record_amend2_float64.json`,
`record_amend2_float32.json`, summary statistics). **The kernel arms fail**, including tests beyond the declared expected
failures:

| Arm | Tests | Failing (Bonferroni p < 1e-3) | Bonferroni min p | Verdict |
|---|---|---|---|---|
| null (Geant4 B vs A) | 114 | 0 | 1 | pass |
| NumPy float64 | 114 | 65 | < 1e-300 | fail |
| device float64 | 114 | 68 | < 1e-300 | fail |
| device float32 | 114 | 67 | < 1e-300 | fail |
| parity (`field=None`, `corrections=False` vs main), NumPy and device, both floats | 16 sets each | bit-identical | | pass |
| vacuum vs `ehelix.propagate` (uniform, tms3) | q99 8e-12 mm (NumPy), 1.5e-11 mm (device float64), 0.072 mm (device float32) | | | pass |
| device vs NumPy, every case | stopped fraction, mean stop depth, mean deflection | | | pass |

Kernel against Geant4 (ranges over the cases and the three kernel arms; widths are standard deviations):

| Test | Cases failing | Kernel vs Geant4 | Declared expected? |
|---|---|---|---|
| exit x, y | A1-A4, B5 | width +4 to +10 % | yes |
| last-plane x, y | B1-B6, C1, C2 | width +2 to +13 % | yes |
| exit angle x, y | A1, A2, B5 (NumPy); A1-A4, B5 (device) | width -0.5 to -4 % (A), +7 to +9 % (B5); bend mean +0.5 to +3.3 % (A), -3.6 to -3.9 % (B5) | **no: failure** |
| last-plane angle x, y | B1-B6, C1, C2 | width -0.8 to +8.2 %, largest at 2-5 GeV/c; bend mean -0.3 to -1.1 % (B), +24 to +31 % of a small mean (C) | **no: failure** |
| stop z | B1-B6, C1, C2 | mean -0.2 to -0.4 % (B), -0.1 % (C); width +4 to +7 % (B), -0.1 to +2.3 % (C) | **no: failure** |
| layers reached | B1-B6, C1, C2 | width +1 to +7 % | **no: failure** |
| exit p, stopped / back / side fractions, correct-sign fraction | none | exit p mean within 0.7 % | pass |

The exit momentum passes in every case, so the mean energy loss and its straggling agree. The stop depth, the
layers reached and the last-plane angles fail on the scattering: in a diagnostic on 20k muons (not a record), the
kernel's path length to the stop agrees with Geant4's to under 0.1 % (B3, C1), and with scattering switched off its
stop z moves past Geant4's, so the short stop z and the wider last-plane angles come from too much scattering near
the end of the range, not from the loss.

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
