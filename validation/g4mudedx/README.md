# Muon ionisation loss with the G4MuBetheBlochModel corrections: hep-simkernels against Geant4 11.3.2

`mudedx.cc` writes Geant4's muIoni values for μ− and μ+ in 15 NIST materials (QGSP_BERT; 62 kinetic energies from
0.3 MeV to 94.9 GeV, `energies.py`): the dE/dx (`G4EmCalculator::ComputeDEDX`, smoothing off and on) for cut DBL_MAX
and 1 MeV, the delta cross section above 1 MeV, and the `G4EmCorrections` shell, Barkas, Bloch and Mott terms.
`compare.py` checks the kernel (`mucorr`, `eloss(corrections=True)`, and the device twins in float64 and float32)
against the declared `criteria.json`, which was committed before any output existed. `mudedx.json` is the Geant4
output, which `tests/test_mucorr.py` reads; `run.sbatch` builds the app, runs it and runs the comparison.

    python validation/g4mudedx/energies.py > energies.txt
    mudedx QGSP_BERT energies.txt mudedx.json G4_AIR G4_Al ...
    python validation/g4mudedx/compare.py mudedx.json --output record.json

## Results

| Criterion | Largest deviation | Limit | |
|---|---|---|---|
| Shell, Barkas, Bloch, Mott terms vs G4EmCorrections (abs., bracket units) | 8.1e-05 | 0.0001 | pass |
| Plan vs Geant4's functions as written (abs.; an identity check, see below) | 2.2e-16 | 1e-05 | pass |
| dE/dx vs ComputeDEDX, cut DBL_MAX and 1 MeV (rel.) | 0.00027 | 0.001 | pass |
| Delta cross section above 1 MeV (rel.) | 0.00025 | 0.001 | pass |
| Device float64 vs NumPy (rel.) | 8.9e-16 | 1e-09 | pass |
| Device float32 vs NumPy (rel.) | 2.2e-06 | 0.0001 | pass |

12 materials compared (the other 3 are not yet kernel materials), 1488 rows, μ− and μ+. The largest term, dE/dx and delta-rate deviations are all in polyethylene at low energy, where the kernel's composition is rounded (C 0.856, H 0.144 by mass) while Geant4 uses the NIST fractions; the terms use 81 % of their limit there, which is consistent with that rounding rather than the port. Since run 2 the plan row compares two orderings of the same arithmetic, so it guards the per-material reduction (`tests/test_mucorr.py::test_plan_matches_exact` also checks it on a 30001-point βγ grid) and no longer tests an approximation. `compare.py` fails a criterion if any compared row is not finite (added after run 2, whose rows were all finite). For scale, the kernel without the corrections departs from Geant4 by up to 24 % (0.3-10 MeV), 2.4 % (10-250 MeV), 0.81 % (250-10000 MeV), 1.9 % (10000-101000 MeV). Geant4's smoothing at the 0.2 MeV model boundary, which the kernel does not apply, changes the dE/dx by 1.7 % at most above 1 MeV and 0.17 % above 10 MeV. DUNE's Geant4 11.4.0 FTFP_BERT points (muIoni, μ−, 0.2-100 GeV/c, materials built in its own app) agree within 6e-05 for Mylar, polyethylene and SiO2.

### Run 1 (record_run1.json): the bracket_table criterion failed

In run 1 the shell and Barkas terms were tabulated per material in ln(βγ), with 1201 points. Measured against
Geant4's functions as written, the table missed the declared 1e-5 (bracket units) by a wide margin: 3.6e-4 on the
Geant4 grid (Pb, μ−, T = 0.95 MeV), and up to 4e-3 on a dense βγ grid below βγ ≈ 1 (a separate diagnostic run, not kept as a record), where the K- and L-shell
interpolations of `G4EmCorrections` bend sharply. Every other criterion passed in run 1. The limit was not changed.
The table was replaced by `mucorr.plan`: for each shell-function call the θ interpolation is done once per material,
so the correction is evaluated exactly as Geant4 does at every βγ, in NumPy and on the device. The run-2 result above
uses the same criteria and the same Geant4 output.
