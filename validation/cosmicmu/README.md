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

### A1: conventions from the probe (reference only, before any comparison)

The probe drew 10^6 muons of each configuration and of a 1 m^2 default plane from the reference alone. It fixes the
mapping below. It changes no statistic and no threshold.

| item | reference | mapping to cosmicmu |
|---|---|---|
| theta | in [pi/2, pi] (the direction of motion); its theta limits are zenith limits of the source direction (limits 0.1-1.0 give theta in [pi - 1.0, pi - 0.1]) | theta = pi - reference theta; theta limits as given |
| phi | azimuth of the direction of motion (cylinder: mean cos(phi - azimuth of the point) = -0.785 = -pi/4) | phi = reference phi + pi; phi limits shifted by pi |
| default momentum range | 0.010-1000 GeV/c (sample minimum 0.0100021 GeV/c) | cosmicmu's `P_RANGE` aligned to (0.01, 1000), as the plan provides |
| cylinder, half-sphere centres | mid-height on the axis (z in [-5, 5]); centre of the base (z in [0, 5]) | as cosmicmu |
| length unit, rates | 10^6 / GetEstimatedTime(10^6) is the rate in Hz with lengths in metres (129.0 Hz for a 1 m^2 default plane); GetAverageGenRate is that rate per unit generation area (plane, 2 pi R H, 2 pi R^2); for a custom flux it is the flux integral per unit area | reference rate = 10^6 / GetEstimatedTime(10^6), or GetAverageGenRate x 100 m^2 for V7; `length_unit_m` = 1 |
| charge | mean charge 0.1219 (a mu+ fraction of 0.561) | none |

Two further findings shape how the declared criteria are applied:

- **The reference's rate is seed-dependent.** Two default planes gave 129.01 and 129.34 Hz/m^2, so it is a Monte Carlo
  estimate whose uncertainty the reference does not state. The declared limit for that case (0.2 % plus 3 sigma) is
  applied as follows. Procedure: for each configuration the reference is constructed and configured 20 times, with
  seeds 1-20; each time it generates one muon and its rate is read (10^6 / GetEstimatedTime(10^6), or
  GetAverageGenRate x 100 m^2 for V7). The reference rate is the mean of the 20 values, and sigma_ref is their
  standard error (sample standard deviation / sqrt(20)). sigma combines sigma_ref in quadrature with cosmicmu's own
  error on its rate. cosmicmu's rate is a Gauss-Legendre quadrature (8 x 8 points in each of 256 x 128 cells), not a
  Monte Carlo estimate: it has no statistical error, and its numerical error is below 1e-6 relative (the unit tests
  check closed forms to 1e-9). So in practice sigma = sigma_ref.
- **Reference limitation: the half-sphere's phi limits have no effect.** V6 asks for phi in [0, pi], yet the
  reference's probe sample spans [0, 2 pi] in phi, and its points are unrestricted in azimuth. cosmicmu applies the
  limits. To test the rest of V6 against the reference, cosmicmu's V6 is run over the full phi range. cosmicmu's
  phi-limited half-sphere is checked against itself instead (check S1).
- **Default momentum range.** The reference's default lower limit, 0.01 GeV/c, which cosmicmu now shares, is below
  the paper's 0.040 GeV/c validity limit of eq. 2. Below 0.040 GeV/c the flux is an extrapolation of the
  parametrisation.

### S1: self-consistency of cosmicmu's phi-limited half-sphere (declared with A1, before any output)

V6's configuration with phi in [0, pi] (cosmicmu convention) is compared with V6 over the full phi range,
restricted to phi in [0, pi]. Both are cosmicmu samples of 10^7 muons, from independent seeds, in each dtype.

- **Rate:** rate(limited) / rate(full) must equal the accepted fraction of phi, 1/2, to the quadrature's precision
  (1e-9). The fraction of the full sample with phi in [0, pi] must be within 5 binomial sigma of 1/2.
- **Shapes:** the same two-sample chi2 as the plan, on ln p, theta, phi, ln p x theta, cos(theta0), phi0 - phi and
  the charge fraction. Each p-value must exceed 0.001 / M_S1, with M_S1 the number of S1 tests over both dtypes.

## Results

### Comparison with the reference (plan above, amendment A1)

Run on the sampler in this PR (alias-table cell pick, per-muon SplitMix64 streams) and, earlier, on the first
implementation (cumulative-table cell pick); both give the same verdict. M = 98 tests (histograms and the 14 charge
z-tests; Bonferroni threshold p > 1.02e-5) and rates, float64 and float32:

| config | histograms and charge | rate cosmicmu | rate reference (20 seeds) | rel. difference | sigma_ref | verdict |
|---|---|---|---|---|---|---|
| V1 plane, default ranges | pass | 12900 | 12873.4 | +2.07e-3 | 1.1e-3 | pass |
| V2 cylinder, default ranges | pass | 9815.47 | 9799.45 | +1.63e-3 | 1.4e-3 | pass |
| V3 half-sphere, default ranges | pass | 11751.1 | 11751.4 | -2.4e-5 | 1.5e-3 | pass |
| V4 plane, limited p, theta, phi | pass | 843.111 | 843.208 | -1.1e-4 | 2.7e-4 | pass |
| V5 cylinder, limited ranges | pass | 2016.07 | 2015.81 | +1.3e-4 | 3.6e-4 | pass |
| V6 half-sphere, phi in [0, pi] | p, theta, phi, cos(theta0), charge pass; dphi0 fails | 9678.65 | 4837.96 | +1.00 | 2.4e-4 | fail (not comparable, below) |
| V7 plane, custom (Gaisser) flux | pass | 8.16928 | 8.16464 | +5.7e-4 | 7.1e-4 | pass |

Rates in Hz (V1-V6 scaled to 129 Hz per horizontal m^2 as the reference; V7 absolute). V1 is the normalisation
plane itself, so its rate check tests only the reference's own Monte Carlo scatter; V2-V7 test the shapes and ranges.
The smallest p-value outside V6 is 0.059 (float64 and float32). Same results in both dtypes.

cosmicmu's rate uses Gauss-Legendre quadrature with 6 x 6 points in each of 512 x 256 cells in this PR (A1 describes the
first implementation's 8 x 8 points in 256 x 128 cells); the rates of the two agree to all six printed digits in every
configuration, and the closed-form unit tests hold to 1e-9.

V6 fails the declared criteria (dphi0 and the rate) and is not comparable. A1 recorded from the probe that the
reference's half-sphere phi limits leave the direction's phi unrestricted; the full sample shows more: with limits
[0, pi] the reference confines the entry point's azimuth relative to the direction to half of its range (all entries
in four of eight bins of phi0 - phi) and halves the rate. cosmicmu applies phi limits to the direction, for every shape.
Within V6, cosmicmu (run over full phi, as A1 declares) agrees with the reference in p, theta, phi, cos(theta0) and
charge. V6's p and theta ranges with full phi on both sides were not compared with the reference; the half-sphere with
full phi is compared at the default ranges (V3, pass), and cosmicmu's phi limits are checked by S1.

S1 (cosmicmu's phi-limited half-sphere against its own full-phi sample restricted to [0, pi]): pass, M = 14, rate
ratio - 1/2 = 0 to the printed precision, in-range fraction 0.4997.

### Throughput

Muons per second over the default ranges (10 m plane, 5 m x 10 m cylinder, 5 m half-sphere), batch 1e6 on one CPU core
(Intel Xeon Gold 6248, one XLA thread, median of 5 warm calls), 1e7 on an NVIDIA A100-SXM4-80GB (median of 11);
default schedule (first_round = 1), keys made in the jit from the muon indices. The plan's A100 batch of 1e6 was
replaced by 1e7 and 3e7 for this sampler (3e7 measured with first_round 2 and 3 only: 10-25% above 1e7 at the same
setting).
The reference library is its own C++ (`-O3`, gcc 14) on the same CPU core, best of three runs of 1e7.

| | plane | cylinder | half-sphere |
|---|---|---|---|
| reference C++, one core | 2.13e5 | 4.38e4 | 5.08e4 |
| cosmicmu float64, one core | 5.43e6 | 3.44e6 | 3.20e6 |
| cosmicmu float32, one core | 8.71e6 | 4.97e6 | 5.79e6 |
| cosmicmu float64, A100 | 3.32e9 | 3.21e9 | 2.12e9 |
| cosmicmu float32, A100 | 4.89e9 | 4.73e9 | 3.60e9 |
| float32 A100 / reference core | 2.3e4 | 1.1e5 | 7.1e4 |

The first implementation ran at 1.1-1.3e6 (float64) and 0.7-1.1e6 (float32) per core and 6-7e8 per A100 (float32):
the alias table (one lookup in place of a binary search over the cumulative table), one hash per draw with two 24-bit
uniforms from each float32 draw, and one fused first attempt per muon gave 3-8 times on the CPU and 5-7 times on the GPU.

Cost per muon crossing a box (a target volume): cosmicmu from a half-sphere enclosing the box plus the line-box test,
against cryjax (CRY 1.7 on device, whole showers over its 300 m sub-box, muon rows kept), A100, float32 (cosmicmu
batch 3e7, cryjax 1e6 showers):

| box | cosmicmu s / crossing muon | cryjax s / crossing muon | crossing rate cosmicmu / cryjax (Hz) |
|---|---|---|---|
| 4 x 4 x 4 m | 1.8e-9 | 1.0e-4 | 3990 / 3850 |
| 12 x 6 x 25 m | 6.4e-9 | 9.9e-6 | 3.68e4 / 3.39e4 |

Other rows (s per crossing muon, small / large box): A100 float64 cosmicmu 3.0e-9 / 9.1e-9, cryjax 1.1e-4 / 1.2e-5; one
CPU core cosmicmu float32 8.6e-7 / 2.6e-6, float64 1.3e-6 / 4.1e-6; cryjax float32 2.1e-2 / 2.5e-3, float64 2.8e-2 /
4.1e-3. The box rows used the earlier default schedule (first_round = 2 on the GPU); with first_round = 1 they are
faster still.

The two crossing rates differ by 3.6-8.6% (different flux models: EcoMug's parametrisation, CRY's tables). cryjax pays for
whole showers and every particle in them; cosmicmu generates muons only, at the surface.
