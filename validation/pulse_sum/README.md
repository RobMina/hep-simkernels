# Pulse sums: the Pallas kernel against the XLA form

`device.pulses.pulse_sum` sums tabulated pulses on lanes at each lane's query times: a two-row interpolation of a
template table and a delayed, scaled echo per pulse, as a drift-chamber electronics simulation forms the voltage on a
wire. It has two forms with the same arithmetic: the XLA form, which builds every (lane, slot, query) term and
reduces, and a Pallas (Triton) kernel, which loops each block of lanes over its live slots only and keeps the sum in
registers. `bench.py` times both on synthetic lanes and checks that they agree.

| Case | pulses per lane (geometric mean, slots) | queries | query form |
|---|---|---|---|
| `sparse_explicit` | 8, 64 | 16 | explicit times |
| `dense_explicit` | 32, 128 | 16 | explicit times |
| `sparse_lattice` | 8, 64 | 8 | lattice (stride 5 bins), first slot 0-2 |

Templates: 24 rows of 4096 bins of a unipolar pulse whose rise and decay vary by row. Each form is compiled once and
timed warm (median of 21 calls, `block_until_ready`), on 65536 lanes unless `--lanes` says otherwise (the MIG pilot
records used `--lanes 16384`).

```
python validation/pulse_sum/bench.py float64 --out record_<device>_float64.json
python validation/pulse_sum/bench.py float32 --out record_<device>_float32.json
```

## Criteria (declared before the first record)

| Row | Limit |
|---|---|
| float64 agreement | `max_abs_diff_over_peak` at most 1e-14 (amended, see below) |
| float32 agreement | `max_abs_diff_over_peak` at most 1e-5 (the two forms add the same float32 terms in other orders) |
| time | none; reported |

Amendment after the first (pilot) record, before any other: the float64 row first asked for every lane value to be
identical. That holds only while a lane's float32 products span less than about 2^29, so that their float64 partial
sums are exact; these templates decay to far smaller values in their tails, and 4-13 % of lane values then differ in
the last bits (1e-16 of the peak). The row now bounds the difference at float64 rounding.

Later change: with a float64 sum the products are now formed in float64 too (a float32 product rounded once more
differed between a fused and a separate multiply-add). The float64 records below (XLA and kernel times, max diff /
peak) were measured with float32 products and may differ now. The unit tests bound the float64 difference at 1e-13 of
the peak, looser than this record's 1e-14 row.

## Results

### Pilot (`record_mig_float64.json`, `record_mig_float32.json`)

Device: a MIG 1g.24gb slice of an NVIDIA RTX PRO 6000 Blackwell (about 1/7 of the card); 16384 lanes, median of 21
warm calls.

| Case | float64 XLA / kernel (ms) | speed-up | max diff / peak | float32 XLA / kernel (ms) | speed-up | max diff / peak |
|---|---|---|---|---|---|---|
| `sparse_explicit` | 2.70 / 1.04 | 2.6 | 8.5e-17 | 1.79 / 0.66 | 2.7 | 9.1e-8 |
| `dense_explicit` | 5.32 / 2.43 | 2.2 | 2.1e-16 | 3.57 / 1.75 | 2.0 | 1.7e-7 |
| `sparse_lattice` | 2.17 / 1.01 | 2.2 | 1.2e-16 | 0.95 / 0.42 | 2.3 | 1.9e-7 |

Both dtypes pass their agreement rows. JAX 0.11 marks the Pallas Triton backend deprecated (Mosaic GPU is its
successor); the XLA form stays the default.

### NVIDIA A100-SXM4-80GB (`record_a100_float64.json`, `record_a100_float32.json`)

65536 lanes, median of 21 warm calls.

| Case | float64 XLA / kernel (ms) | speed-up | max diff / peak | float32 XLA / kernel (ms) | speed-up | max diff / peak |
|---|---|---|---|---|---|---|
| `sparse_explicit` | 2.31 / 1.22 | 1.9 | 1.7e-16 | 2.17 / 1.19 | 1.8 | 1.3e-7 |
| `dense_explicit` | 5.03 / 3.11 | 1.6 | 1.9e-16 | 4.76 / 2.89 | 1.6 | 1.6e-7 |
| `sparse_lattice` | 1.07 / 0.85 | 1.3 | 8.4e-17 | 0.95 / 0.64 | 1.5 | 9.0e-8 |

Both dtypes pass their agreement rows.

## Use in a larger program

These times are for one call on lanes that are already in place. Each call also pads and transposes the slot arrays
into the kernel's slot-major layout, and the kernel is a separate launch that XLA does not fuse with its neighbours.
A caller that sums the same lanes many times (inside a search loop, say) should build that layout once with
`pulses.layout(...)` and pass it to every call as `laid=`. In the first consumer, a drift-chamber electronics
simulation that calls the sum from inside its threshold-search loops, laying out on every call made the whole
program slower; with the layout built once per launch, the program was about 11 % faster in float32 on a small GPU
slice (float64 there was limited by the slice's float64 rate and did not change), with float64 outputs bit-identical.
