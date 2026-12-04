# Muon photonuclear e+-/gamma against Geant4 (muonNuclear, ShieldingM, 11.3.2)

`hepsimkernels.munuclear` (NumPy) and `munuclear_jax` (device) make the e+, e- and gamma of a muon's photonuclear
interaction. The EM vertex (rate, transfer eps, t, the muon's angle, the transfer q) is a port of
G4KokoulinMuonNuclearXS and G4MuonVDNuclearModel. The hadronic vertex comes from a pooled library of Geant4
interactions (`hepsimkernels/data/munuclear_ShieldingM_11.3.2.npz`). This directory makes the library's inputs, the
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

`record.json` holds the numbers below, for 448 held-out points: mu- and mu+, each of the 32 elements, at 1.259, 5.012,
19.95, 79.43, 316.2, 1259 and 5012 GeV, with 10,000 Geant4 interactions per point. The library was built from the
training set (21 other energies from 1 GeV to 10 TeV, other seeds). The kernel threshold is 80 MeV/c; the library
stores e+-/gamma down to 20 MeV/c.

**Criterion** (`criteria.json`, declared before any campaign output): at each point, a two-sample chi2 for each of six
histograms (log10 (1 - cos) of the muon, multiplicity, log10 E, log10 (1 - cos) of each secondary to the muon, energy
fraction sum E / eps, log10 eps / T) and z tests of the mean multiplicity and of the gamma fraction. The chi2 does not
correct for library reuse (the record gives each kernel arm's design effect per point: median 1.22, at most 1.64).
Bonferroni over the arm's 3584 tests; the arm passes if the corrected minimum p is at least alpha = 1e-3.

| arm | Bonferroni min p | result | raw p < 1e-3 (3.6 expected) |
|---|---|---|---|
| null (Geant4 against Geant4, other seeds) | 0.074 | pass | 16 |
| NumPy reference | 0.016 | pass | 32 |
| device, float64 | 0.030 | pass | 22 |
| device, float32 | 0.0040 | pass | 32 |

The raw counts are above the expected 3.6 even for the null arm: the products of one interaction are correlated, so the
per-histogram chi2 is anticonservative. The kernel arms have 1.4-2 times the null count. The median |bias| of the mean
multiplicity is 1.8 % (NumPy), against 2.7 % for the null arm; that of the e+-/gamma energy above the cut is 3.3 %,
against 4.2 %. Both are statistical at 10,000 interactions per point.

**Cross sections.** `nuclear_xs_atom` equals Geant4's cross section per atom to 4.1e-8 at all 10,304 rows of `munucl xs`
(both signs, every element, a log grid of muon energies). Above the last node (1 PeV) it uses the value Geant4 uses
there. `xs_points.json` keeps 164 of these rows for the tests.

**Factorisation.** The library assumes that the hadronic vertex depends on the nucleus and eps only. On the training
runs, at fixed eps, the e+-/gamma multiplicity and energy fraction agree across muon energies of 1 GeV to 1 TeV (Z = 9,
26, 82; 15 eps windows; smallest p 0.098).

**Approximation switches.** Each is a keyword of `sample_nuclear` and of `munuclear_jax.table`. None has a pass line;
its cost is the number of tests that fail alpha after Bonferroni, out of 3584, with the default at 0.

| switch | failing tests | where | speed vs default (NumPy) |
|---|---|---|---|
| default: `select="nearest"`, `neighbours=32`, `bins_per_decade=10`, `scale=True` | 0 | | 2.71 us per interaction |
| `select="bin"` (uniform draw in the eps bin) | 0 | | 1.02x |
| `neighbours=8` | 0 | Bonferroni min p 0.0047 | 1.02x |
| `neighbours=128` | 0 | | 1.02x |
| `bins_per_decade=5` with `select="bin"` | 0 | | 1.04x |
| `bins_per_decade=2` with `select="bin"` | 27 | log10 E 18, angle 7, energy fraction 2 | 1.03x |
| `bins_per_decade=1` with `select="bin"` | 442 | angle 290, log10 E 79, energy fraction 43, multiplicity 29 | 1.04x |
| `scale=False` (no momentum scaling to the drawn eps) | 20 | energy fraction 18 | 1.03x |
| `library=False` (EM vertex only, no secondaries) | 1792 | every multiplicity and fraction test | 1.33x |

On the device the library dominates the cost: `library=False` is 5.3x faster in float64 and 6.0x in float32, and
`select="bin"` is 1.05x and 1.10x faster.

**Speed** (CPU; 200,000 interactions in iron, muon energies log-uniform from 1 GeV to 10 TeV; the sampler only,
e+-/gamma above 80 MeV/c): NumPy 2.71 us, device float64 3.49 us, device float32 2.95 us per interaction. Geant4 takes
563 us per interaction: the mean over the held-out vertex-mode shards, startup removed, which covers the muon's step to
the interaction, the hadronic vertex and the vertex decays. That is 208x (NumPy), 161x (float64) and 191x (float32).

**Size of the effect.** At the held-out points, the muonNuclear e+-/gamma above 80 MeV/c are 0.16-0.23 % (median over
elements) of the rate of the muon's hard EM secondaries above 80 MeV/c at 1-5 GeV, 0.68 % at 79 GeV, 1.2 % at 1.26 TeV
and 1.5 % at 5 TeV (at most 3.4 %, mu- on boron at 5 TeV).

**Held-out summary test** (`tests/test_munuclear.py`): the 10 %, 50 % and 90 % quantiles of log10 eps / T, log10 E and
the angle to the muon agree within five combined bootstrap errors plus 0.02 at every point. Three points come closest,
all at the 10 % quantile of the angle, where the kernel is 0.10-0.11 lower in log10 (1 - cos): mu+ on Ce at 1259 GeV,
mu+ on Pb at 19.95 GeV and mu- on Pb at 5012 GeV. Their two-sample angle chi2 p values are 1.1e-4 to 0.65.

## Running

```bash
sbatch ... run_g4.sbatch WORK SIMKERNELS G4_IMAGE ANA_IMAGE 1 all        # Geant4 shards, one per core
sbatch ... run_analysis.sbatch WORK SIMKERNELS SIMLIB ANA_IMAGE          # library build + compare.py
python validation/g4munucl/compare.py --combine WORK/record_*.json --output record.json
```

The record holds summary statistics only: chi2, z values, means and quantiles with their errors, and timings.
