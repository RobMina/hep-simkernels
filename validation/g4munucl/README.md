# Muon photonuclear e+-/gamma against Geant4 (muonNuclear, ShieldingM, 11.3.2)

`hepsimkernels.munuclear` (NumPy) and `munuclear_jax` (device) make the e+, e- and gamma of a muon's photonuclear
interaction. The EM vertex (rate, transfer eps, t, the muon's angle, the transfer q) is a port of
G4KokoulinMuonNuclearXS and G4MuonVDNuclearModel. The hadronic vertex comes from a pooled library of Geant4
interactions (release asset `core.munuclear.shieldingm1132`, version 2, through `hepsimkernels/data/munuclear_registry.json`). This directory makes the library's inputs, the
held-out references and the comparison.

## Geant4 runs (`munucl.cc`)

`munucl vertex ShieldingM PARTICLE Z T N SEED OUT [PMIN]` runs a mu- or mu+ of kinetic energy T from the centre of a 200
km box (100 km half length) of one NIST element. Every muon process except Transportation and muonNuclear is
inactivated, so the muon interacts once at its starting energy. The recorder keeps the muon's energies, its direction
and the target nucleus, then kills it. It records the e+-/gamma above PMIN, direct and from the Geant4 decays of states
with c tau < 1 um at the vertex (pi0 with its Dalitz mode, eta, eta', omega, Sigma0, ...). It counts and kills every
other hadron. `munucl xs` writes Geant4's cross section per atom for both signs, with the atomic masses Geant4 uses.
Both modes build in the hep-simlib Geant4 image (`CMakeLists.txt`). `campaign.json` holds the elements, the muon
energies of the training set (which builds the library) and of the held-out set (other energies, other seeds), and the
events. `campaign.py` turns it into shard tasks.

## Result

`record.json` holds the numbers below, for 518 held-out points: mu- and mu+, each of the 37 elements, at 1.259, 5.012,
19.95, 79.43, 316.2, 1259 and 5012 GeV, with 10,000 Geant4 interactions per point. The library was built from the
training set (21 other energies from 1 GeV to 10 TeV, other seeds). The kernel threshold is 80 MeV/c; the library
stores e+-/gamma down to 20 MeV/c.

**Criterion** (`criteria.json`, declared before any campaign output): at each point, a two-sample chi2 for each of six
histograms (log10 (1 - cos) of the muon, multiplicity, log10 E, log10 (1 - cos) of each secondary to the muon, energy
fraction sum E / eps, log10 eps / T) and z tests of the mean multiplicity and of the gamma fraction. The chi2 does not
correct for library reuse (the record gives each kernel arm's design effect per point: median 1.22, at most 1.64).
Bonferroni over the arm's 4144 tests; the arm passes if the corrected minimum p is at least alpha = 1e-3.

| arm | Bonferroni min p | result | raw p < 1e-3 (4.1 expected) |
|---|---|---|---|
| null (Geant4 against Geant4, other seeds) | 0.086 | pass | 17 |
| NumPy reference | 0.046 | pass | 37 |
| device, float64 | 0.038 | pass | 32 |
| device, float32 | 0.16 | pass | 25 |

The raw counts are above the expected 4.1 even for the null arm: the products of one interaction are correlated, so the
per-histogram chi2 is anticonservative. The kernel arms have 1.5-2.2 times the null count. The median |bias| of the mean
multiplicity is 1.9 % (NumPy), against 2.7 % for the null arm; that of the e+-/gamma energy above the cut is 3.1 %,
against 4.4 %. Both are statistical at 10,000 interactions per point.

**Cross sections.** `nuclear_xs_atom` equals Geant4's cross section per atom to 4.1e-8 at all 11,914 rows of `munucl xs`
(both signs, every element, a log grid of muon energies). Above the last node (1 PeV) it uses the value Geant4 uses
there. `xs_points.json` keeps 179 of these rows for the tests.

**Factorisation.** The library assumes that the hadronic vertex depends on the nucleus and eps only. On the training
runs, at fixed eps, the e+-/gamma multiplicity and energy fraction agree across muon energies of 1 GeV to 1 TeV (Z = 9,
26, 82; 15 eps windows; smallest p 0.098).

**Approximation switches.** Each is a keyword of `sample_nuclear` and of `munuclear_jax.table`. None has a pass line;
its cost is the number of tests that fail alpha after Bonferroni, out of 4144, with the default at 0.

| switch | failing tests | where | speed vs default (NumPy) |
|---|---|---|---|
| default: `select="nearest"`, `neighbours=32`, `bins_per_decade=10`, `scale=True` | 0 | | 4.88 us per interaction |
| `select="bin"` (uniform draw in the eps bin) | 0 | | 1.04x |
| `neighbours=8` | 0 | Bonferroni min p 0.0047 | 1.02x |
| `neighbours=128` | 0 | Bonferroni min p 0.0072 | 1.02x |
| `bins_per_decade=5` with `select="bin"` | 0 | Bonferroni min p 0.0039 | 1.04x |
| `bins_per_decade=2` with `select="bin"` | 28 | log10 E 16, angle 9, energy fraction 3 | 1.04x |
| `bins_per_decade=1` with `select="bin"` | 484 | angle 328, log10 E 80, energy fraction 53, multiplicity 22 | 1.03x |
| `scale=False` (no momentum scaling to the drawn eps) | 22 | energy fraction 21 (all at 5012 GeV) | 1.03x |
| `library=False` (EM vertex only, no secondaries) | 2072 | every multiplicity and fraction test | 1.32x |

On the device the library dominates the cost: `library=False` is 4.3x faster in float64 and 4.2x in float32;
`select="bin"` is 0.99x and 1.12x.

**Speed** (CPU; 200,000 interactions in iron, muon energies log-uniform from 1 GeV to 10 TeV; the sampler only,
e+-/gamma above 80 MeV/c): NumPy 4.88 us, device float64 6.11 us, device float32 4.68 us per interaction. Geant4 takes
573 us per interaction: the mean over the held-out vertex-mode shards, startup removed, which covers the muon's step to
the interaction, the hadronic vertex and the vertex decays. That is 117x (NumPy), 94x (float64) and 122x (float32).

**Size of the effect.** At the held-out points, the muonNuclear e+-/gamma above 80 MeV/c are 0.16-0.23 % (median over
elements) of the rate of the muon's hard EM secondaries above 80 MeV/c at 1-5 GeV, 0.69 % at 79 GeV, 1.2 % at 1.26 TeV
and 1.5 % at 5 TeV (at most 3.4 %, mu- on boron at 5 TeV).

**Held-out summary test** (`tests/test_munuclear.py`): the 10 %, 50 % and 90 % quantiles of log10 eps / T, log10 E and
the angle to the muon agree within five combined bootstrap errors plus 0.02 at every point, and the mean multiplicity
and gamma fraction within five combined errors. The errors of per-secondary numbers (the quantiles of log10 E and of
the angle, the gamma fraction) resample whole interactions, in the record (`compare.summary`) and in the test: the
secondaries of one interaction share its direction and energy, so resampling them one by one underestimates the error
(the interaction bootstrap is a median 1.3 times larger). The kernel's errors are also scaled by the root of its
design effect. With per-secondary errors the test failed at mu+ on Ti and on Ce at 1259 GeV (10 % angle quantile,
0.118 low against a tolerance of 0.110). A 200,000-lane kernel sample at those points agrees with Geant4 at that
quantile (Ti +0.021, Ce -0.051; per-secondary errors 0.018 and 0.017), as do the direction of q to the muon and the angle of the
secondaries to q in every bin of eps.

## Running

```bash
sbatch ... run_g4.sbatch WORK SIMKERNELS G4_IMAGE ANA_IMAGE 1 all        # Geant4 shards, one per core
sbatch ... run_analysis.sbatch WORK SIMKERNELS SIMLIB ANA_IMAGE          # library build + compare.py
python validation/g4munucl/compare.py --combine WORK/record_*.json --output record.json
```

The record holds summary statistics only: chi2, z values, means and quantiles with their errors, and timings.
