# Muon photonuclear e+-/gamma against Geant4 (muonNuclear, ShieldingM, 11.3.2)

`hepsimkernels.munuclear` (NumPy) and `munuclear_jax` (device) make the e+, e- and gamma of a muon's photonuclear
interaction. The EM vertex (rate, transfer eps, t, the muon's angle, the transfer q) is a port of
G4KokoulinMuonNuclearXS and G4MuonVDNuclearModel. The hadronic vertex comes from a pooled library of Geant4
interactions (`hepsimkernels/data/munuclear_ShieldingM_11.3.2.npz`). This directory makes the library's inputs, the
held-out references and the comparison.

## Geant4 runs (`munucl.cc`)

`munucl vertex ShieldingM Z T N SEED OUT [PMIN]` runs a mu- of kinetic energy T in a 200 km box of one NIST element.
Every mu- process except Transportation and muonNuclear is inactivated, so the muon interacts once at its starting
energy. The recorder keeps the muon's energies, its direction and the target nucleus, then kills it. It records the
e+-/gamma above PMIN, direct and from the Geant4 decays of states with c tau < 1 um at the vertex (pi0 with its Dalitz
mode, eta, eta', omega, Sigma0, ...). It counts and kills every other hadron. `munucl xs` writes Geant4's cross
section per atom. Both modes build in the hep-simlib Geant4 image (`CMakeLists.txt`). `campaign.json` holds the
elements, the muon energies of the training set (which builds the library) and of the held-out set (other energies,
other seeds), and the events. `campaign.py` turns it into shard tasks.

## Result

(filled from record.json after the campaign)

## Running

```bash
sbatch ... run_g4.sbatch WORK SIMKERNELS G4_IMAGE ANA_IMAGE 1 all        # Geant4 shards, one per core
sbatch ... run_analysis.sbatch WORK SIMKERNELS SIMLIB ANA_IMAGE          # library build + compare.py
python validation/g4munucl/compare.py --combine WORK/record_*.json --output record.json
```

The record holds summary statistics only: chi2, z values, means and quantiles with their errors, and timings.
