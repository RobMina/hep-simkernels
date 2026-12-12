# Device field transport against the NumPy references

`field_jax.FieldBank` (the device twin of `field.FieldBank`), `ehelix_jax.rk4` / `propagate` (twins of `ehelix.rk4` /
`propagate`) and the `msc_jax` Highland and tail-threshold kernels, in float32 and float64. The field is analytic (no
external data): a solenoid-like map, B_z falling from 2 T to 1 T over 4 m with the matching radial component and 1 mT
noise, on three nested grids; the inner one is stored for y >= 0 and reflected (G4BL `extendY flip=By`).

| Check | What is compared |
|---|---|
| `bank_twin` | device bank against the NumPy bank at 1e6 points over and beyond the maps: B and coverage |
| `rk4_convergence` | 10000 tracks, 200 device RK4 steps of 10 mm, against NumPy RK4 in 16x finer steps |
| `rk4_vs_numpy` | the same device steps against NumPy RK4 at the same step |
| `propagate` | device against NumPy vacuum propagation to a plane (helix steps with the midpoint field) |
| `msc` | one-shot Highland width and single-scattering tail threshold against the NumPy forms |
| throughput | RK4 steps per second (device, warm) and NumPy on one core; propagated tracks per second; no criterion |

## Criteria (`criteria.json`, declared before the first comparison)

| Row | float64 | float32 |
|---|---|---|
| bank twin, max abs B | 1e-12 T, coverage identical | 2e-5 T, coverage identical |
| RK4 convergence, q99 end-point distance | 0.05 mm | 0.2 mm |
| RK4 against NumPy, max distance | 1e-6 mm | 0.2 mm |
| propagate: reached agreement, q99 distance | 100 %, 1e-6 mm | 99.9 %, 0.1 mm |
| Highland and tail threshold, max relative | 1e-12 | 1e-4 |

## Running

    sbatch -A <account> -o <log> validation/field_transport/run_uva.sbatch <hep-simkernels> <hep-simlib> <image.sif>

writes `record_<TAG>_float64.json` and `record_<TAG>_float32.json` and prints the Markdown table.

## Result

2026-12-11, CPU JAX (x86_64), records `record_cpu_float64.json` and `record_cpu_float32.json`: every check passes in
both floats.

| Check | float64 | float32 |
|---|---|---|
| bank twin, max abs B | 8.9e-16 T, coverage identical | 1.6e-6 T, coverage identical |
| RK4 convergence, q99 (NumPy at the same step) | 0.041 mm (0.041 mm) | 0.041 mm (0.041 mm) |
| RK4 against NumPy, max | 2.5e-12 mm | 1.4e-3 mm |
| propagate: reached agreement, q99 distance | 100 %, 3.2e-11 mm | 100 %, 5.3e-3 mm |
| Highland and tail threshold, max relative | 2.2e-16 | 4.0e-7 |
| RK4 steps/s, device (NumPy, one core) | 5.3e6 (2.7e5) | 5.5e6 (2.5e5) |

The device RK4 is the NumPy step to rounding in float64; float32 stays well inside its declared criteria. The
throughput rows are CPU JAX on two cores and are reported only.
