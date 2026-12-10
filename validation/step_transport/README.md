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

## Result (2026-12-10; records `record_mig_float64.json`, `record_mig_float32.json`)

Device: a MIG 1g.24gb slice of an NVIDIA RTX PRO 6000 Blackwell (about 1/7 of the card); NumPy on one core of the
same node.

| Check | float64 | float32 |
|---|---|---|
| `csda_range` | **fail**: worst 2.24 % (G4_Au, 10 GeV) | **fail**: same table, 2.24 % |
| `stop_depth` | pass: worst 0.59 %, spread 3.0-4.0 % | pass: worst 0.59 %, spread 3.0-3.8 % |
| `highland` | pass: worst 0.51 % | pass: worst 0.65 % |
| `device_vs_numpy` | pass: stopped 0.2772 vs 0.2759 (sigma 0.0045), stop depth -0.13 % | pass: 0.2772 vs 0.2756, -0.43 % |

`csda_range` fails as declared. Al, Si, Cu, air, Mylar and polystyrene are within 1.3 % over 200 MeV-10 GeV. The
high-Z materials (W, Au, Pb, and CsI at 1.75 %) peak at 10 GeV, where the kernel's range is longer than the table's
by 2.2 %. The PDG range integrates the total dE/dx, including radiative loss, which reaches several per cent of the
ionisation loss in high-Z material at 10 GeV. The range table omits it by design: the transports apply radiative loss
per step (`radiative=True`) and use the range table only near the end of the range, where radiative loss is
negligible. `stop_depth` checks that use directly and passes. The criterion is left as declared; a range table
with radiative loss would be a separate change.

Throughput (no criterion; the layered world, 20000 tracks):

| | float64 | float32 |
|---|---|---|
| NumPy, one core | 22,800 tracks/s | 23,100 tracks/s |
| device, warm | 55,500 tracks/s (2.4x) | 79,800 tracks/s (3.5x) |
| device, first call (compile) | 9.9 s | 8.0 s |

This world has two slabs, so it measures the stepping, not the column. For a world of thousands of pieces the
device's x-z grid (`world_jax.column_grid`) matters more: on a 12,913-piece world (27 materials, 500 mm steps) the
same slice ran ~2,900 (float64) and ~13,000 (float32) tracks/s against ~400 for NumPy on one core.

## Reproduce

    PLAT=cuda TAG=mig sbatch -A <account> -p <gpu partition> --gres=gpu:1 -o <log> \
        validation/step_transport/run_uva.sbatch <hep-simkernels> <hep-simlib> <image.sif>
    python validation/step_transport/compare.py --report validation/step_transport/record_mig_float64.json \
        validation/step_transport/record_mig_float32.json
