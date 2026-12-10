# Stepping transport against the PDG CSDA ranges

`transport.step_transport` (NumPy reference) and `transport_jax.StepTransport` (device twin, float32 and float64)
carry muons through a world of convex pieces in fixed path steps: straggled loss per material (`slab_loss`), the CSDA
range straggled by `RANGE_STRAGGLE` near the end of the range, and Highland scattering of each step's material at its
x/X0 centroid. This benchmark checks them on public tables only (`validation/tables/pdg_muon.json`: the PDG 2024 muon
tables of Groom, Mokhov and Striganov, with source URL, read date and sha256):

| Check | What is compared |
|---|---|
| `csda_range` | `transport.csda_range` (the range table both transports use) against the PDG CSDA range, twelve built-in materials |
| `stop_depth` | mean and spread of the stop depth of 2000 vertical muons in one slab (Al, Cu, Pb, polystyrene; 200, 500, 1000 MeV), NumPy and device, against the PDG CSDA range |
| `highland` | exit-angle width after one slab (0.02-0.2 X0) against PDG eq. 34.15, NumPy and device |
| `device_vs_numpy` | stopped fraction and mean stop depth of 20000 tracks with spread angles and momenta in a two-material world |
| throughput | tracks per second, NumPy on one core against the device (warm), same 20000 tracks; no criterion |

The PDG CSDA range integrates the total dE/dx with shell and higher-order corrections; the kernel's table integrates
G4MuBetheBlochModel without them (see `validation/estar_pdg`), so agreement within the criteria shows the range
table and the transports' range-out are consistent with the tables, not that they reproduce Geant4 step by step.

## Criteria (`criteria.json`, declared before the first comparison)

| Row | Set | Limit |
|---|---|---|
| CSDA range | 200 MeV-10 GeV, materials whose density and I match the table within 1 % | 2 % |
| stop depth | 4 materials x 3 energies, NumPy and device | mean within 3 %, spread in 1-8 % |
| Highland | 3 slabs, NumPy and device | 8 % |
| device vs NumPy | layered world, 20000 tracks | stopped fraction within 4 sigma, stop depth within 2 % |

## Result

Pending the first run (`run_uva.sbatch`, both device floats).

## Reproduce

    sbatch -A <account> -o <log> validation/step_transport/run_uva.sbatch <hep-simkernels> <hep-simlib> <image.sif>
    python validation/step_transport/compare.py --report validation/step_transport/record_cpu_float64.json \
        validation/step_transport/record_cpu_float32.json
