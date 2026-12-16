# Muon ionisation loss with the G4MuBetheBlochModel corrections: hep-simkernels against Geant4 11.3.2

`mudedx.cc` writes Geant4's muIoni values for μ− and μ+ in 15 NIST materials (QGSP_BERT; 62 kinetic energies from
0.3 MeV to 100 GeV, `energies.py`): the dE/dx (`G4EmCalculator::ComputeDEDX`, smoothing off and on) for cut DBL_MAX
and 1 MeV, the delta cross section above 1 MeV, and the `G4EmCorrections` shell, Barkas, Bloch and Mott terms.
`compare.py` checks the kernel (`mucorr`, `eloss(corrections=True)`, and the device twins in float64 and float32)
against the declared `criteria.json`, which was committed before any output existed. `mudedx.json` is the Geant4
output, which `tests/test_mucorr.py` reads; `run.sbatch` builds the app, runs it and runs the comparison.

    python validation/g4mudedx/energies.py > energies.txt
    mudedx QGSP_BERT energies.txt mudedx.json G4_AIR G4_Al ...
    python validation/g4mudedx/compare.py mudedx.json --output record.json

## Results

RESULTS

### Run 1 (record_run1.json): the bracket_table criterion failed

In run 1 the shell and Barkas terms were tabulated per material in ln(βγ), with 1201 points. Measured against
Geant4's functions as written, the table missed the declared 1e-5 (bracket units) by a wide margin: 3.6e-4 on the
Geant4 grid (Pb, μ−, T = 0.95 MeV), and up to 4e-3 on a dense βγ grid below βγ ≈ 1, where the K- and L-shell
interpolations of `G4EmCorrections` bend sharply. Every other criterion passed in run 1. The limit was not changed.
The table was replaced by `mucorr.plan`: for each shell-function call the θ interpolation is done once per material,
so the correction is evaluated exactly as Geant4 does at every βγ, in NumPy and on the device. The run-2 result above
uses the same criteria and the same Geant4 output.
