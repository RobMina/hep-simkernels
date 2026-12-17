# cosmicmu against the reference EcoMug

`hepsimkernels.cosmicmu` implements the EcoMug method (Pagano et al., NIM A 1014 (2021) 165732) from the paper alone.
This record compares it with the reference C++ EcoMug library (github.com/dr4kan/EcoMug, GPL-3.0), built from its
release and run as a black box through its documented interface. The comparison harness links that library, so it is
not part of this repository; only the summary statistics are recorded here.

## Plan (declared before any comparison output)

### Configurations

| id | shape | ranges (p in GeV/c, angles in rad) | flux |
|---|---|---|---|
| V1 | plane 10 x 10 | default | default |
| V2 | cylinder R 5, H 10 | default | default |
| V3 | half-sphere R 5 | default | default |
| V4 | plane 10 x 10 | p 5-200, theta 0.1-1.0, phi 0.5-2.5 | default |
| V5 | cylinder R 5, H 10 | p 1-100, theta 1.0-pi/2 | default |
| V6 | half-sphere R 5 | p 0.5-50, theta 0-1.2, phi 0-pi | default |
| V7 | plane 10 x 10 | p 2-200 | custom: the Gaisser-like J of the paper's example code 7 |

Arms: the reference (C++, `-O3`), cosmicmu JAX float64 and cosmicmu JAX float32 (CPU). Each arm draws 10^7 muons per
configuration from its own seed.

### Observables

Per configuration: ln p (60 bins over the range), theta (45 bins), phi (36 bins), ln p x theta (20 x 15), the charge
fraction, and the position on the surface: x and y (20 bins each) for the plane; the azimuth of the point relative to
the muon's phi (36 bins) and the height (20 bins) for the cylinder; cos(theta0) (25 bins) and phi0 - phi (36 bins) for
the half-sphere. The rate of each configuration is also compared.

### Statistics and pass thresholds

- **Shapes:** a two-sample chi2 for each histogram (equal sample sizes: sum (a - b)^2 / (a + b) over bins with
  a + b >= 20; the remaining bins are merged into one; dof = bins - 1). The family is every histogram of every
  configuration and both dtypes (M tests). **Pass:** every p-value > 0.001 / M (Bonferroni; the chance of a false
  fail over the whole family is below 0.1 %).
- **Charge:** a two-proportion z-test of the mu+ fraction, in the same family and with the same threshold.
- **Rate:** cosmicmu's rate (`rate(horizontal_rate=129)` for the default flux, the reference's default horizontal
  rate; `rate()` for the custom flux) against the reference's rate for the same configuration. **Pass:**
  |difference| / rate <= 0.2 %. If the reference's rate is a Monte Carlo estimate with a stated uncertainty, the
  limit is 0.2 % plus 3 sigma.
- float32 and float64 are each held to the same criteria. There is no direct float32 against float64 criterion.

### Convention probe (reference only, before the comparison)

A run of the reference alone fixes the mapping between the two interfaces: the theta convention, the phi convention
relative to the direction of motion, the default momentum range, the centre conventions of the cylinder and the
half-sphere, and the definition and units of the reference's rate. The mapping is added below as an amendment before
any comparison runs. If the reference's default momentum range differs from cosmicmu's `P_RANGE`, the difference is
reported, and cosmicmu's default is aligned to it.

### Throughput (reported, no threshold)

- Generation rate (muons/s) per shape over the default ranges. The reference on one core (best of 3, 10^7 muons).
  cosmicmu with JAX on one CPU thread (batch 10^6, median of 5 warm calls) and on one A100 (batches of 10^6 and
  10^7, median of 11 warm calls), in float32 and float64.
- Cost per muon crossing a target box (4 x 4 x 4 m and 12 x 6 x 25 m), for p >= 0.114 GeV/c (kinetic energy 50 MeV):
  cosmicmu from a half-sphere enclosing the box, plus the line-box test, against cryjax (the CRY 1.7 model on
  device: `raw` + `projection_device.select`, muon rows only, `min_ke_mev=50`), on one CPU thread and one A100, in
  both dtypes. CRY also yields showers and other species, so this compares only the cost of single muons into a box.

## Amendments

(none yet)

## Results

(none yet)
