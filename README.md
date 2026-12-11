# hep-simkernels

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24418806.svg)](https://doi.org/10.5281/zenodo.24418806)

Geant4-matched particle-matter kernels for fast simulation. Each kernel reproduces a named Geant4 11.3.2 model in
NumPy (the reference) and, where it runs on a device, in JAX with float32 and float64 (`hepsimkernels.precision`).

| Module | Physics | Geant4 model it matches |
|---|---|---|
| `eloss`, `eloss_jax` | muon restricted energy loss with fluctuations, delta rays, Birks, radiation length, Highland angle | G4MuBetheBlochModel, G4UniversalFluctuation / G4UrbanFluctuation, G4EmSaturation |
| `eioni` | electron and positron ionisation with delta production | G4MollerBhabhaModel |
| `emsc` | e+- multiple scattering (mixed class-II scheme on the screened-Rutherford cross section, Mott-corrected) | G4WentzelVIModel / G4GoudsmitSaundersonMscModel (EM option 4), G4ScreeningMottCrossSection |
| `ebrem` | bremsstrahlung with Seltzer-Berger tables and 2BS angles | G4SeltzerBergerModel, G4Generator2BS |
| `eannihil` | positron annihilation in flight and at rest | G4eeToTwoGammaModel, G4SimplePositronAtRestModel |
| `muradiative`, `muradiative_jax` | muon bremsstrahlung, pair production, photonuclear | G4MuBremsstrahlungModel, G4MuPairProductionModel, G4KokoulinMuonNuclearXS |
| `musecondaries`, `musecondaries_jax` | a muon's hard secondaries above a cut: delta rays, bremsstrahlung photons, e+e- pairs (rates, energies, angles), decay in flight | G4MuBetheBlochModel, G4MuBremsstrahlungModel, G4MuPairProductionModel (its sampling tables), G4ModifiedMephi, G4MuonDecayChannel |
| `munuclear`, `munuclear_jax` | a muon's photonuclear interaction: rate, energy transfer and angle, and the e+-/gamma of the hadronic vertex (direct and from vertex decays) above a cut, from a pooled Geant4 library per element and muon sign | G4KokoulinMuonNuclearXS, G4MuonVDNuclearModel (Bertini / FTFP final states, ShieldingM) |
| `gammasec`, `gammasec_jax` | high-energy photon conversion (with LPM above 100 GeV) and Compton scattering | G4PairProductionRelModel, G4ModifiedTsai, G4KleinNishinaCompton |
| `gammasec`, `gammasec_jax` (`model="option4"`) | photon conversion with the full 5D final state (pair energies, lepton angles, nuclear or atomic-electron recoil), EM option 4 | G4BetheHeitler5DModel (on the G4PairProductionRelModel cross sections) |
| `eslab`, `eslab_jax`, `slab_jax` | electron propagation through slabs (and a Pallas GPU kernel of the slab stepper) | the processes above, stepped |
| `world`, `transport`, `crossings`, `geometry.annulus_jax` | GDML geometry as convex pieces, straight-line ray tracing, sliced slab loss and correlated multiple scattering, annular foils | - |
| `transport` (`step_transport`), `transport_jax`, `world_jax` | material-only stepping transport through a world of convex pieces: straggled slab loss, CSDA range-out with range straggling, Highland kinks at each step's x/X0 centroid, polyline segments per track; device twin with fixed-shape batches and an x-z grid broadphase for worlds of thousands of pieces | - (loss and scattering from the models above) |
| `ehelix` | helix and RK4 stepping in constant or mapped fields; G4BL-format field maps | - |
| `fitmaterial`, `fitmaterial_jax` | deterministic material effects for track fits: most-probable or Moyal-mean ionization loss with density and shell corrections, electron radiative loss, their variances, scattering-angle variance (Lynch-Dahl), radiation fraction; MatEnv-format element and material lists (read from the experiment's files, none bundled) | KinKal MatEnv / DetMaterial (electron radiative loss of KinKal v3.10.0, or the earlier form with `erad_model="legacy"`); not a Geant4 model |
| `materials` | NIST materials with density-effect and fluctuation parameters; `register()` for an experiment's own | G4NistMaterialBuilder, G4DensityEffectData, G4IonisParamMat |

Bundled data: compact copies of G4EMLOW 8.6.1 `brem_SB` and of the G4MottData coefficients, each checked against
its manifest and content hash on load (through [hep-simlib](https://github.com/RobMina/hep-simlib)'s library store).
The muonNuclear library is Geant4 output: a small copy (Al, Fe, Cu, Pb) ships for the tests, and the full one (every
element of `materials.ELEMENTS`, both muon signs) is a release asset that `munuclear.library()` downloads once into
a cache (`$HEPSIMK_LIBRARY_CACHE`, else hep-simlib's) and checks against the sha256 in
`hepsimkernels/data/munuclear_registry.json`.

## Settings

Environment variables are `<PREFIX>_<KEY>`, with the prefix from `HEPSIMKERNELS_ENV_PREFIX` (default `HEPSIMK`):
`DEVICE_FLOAT` (float32, the default, or float64), `DEVICE_DETERMINISTIC` (1, the default, turns XLA autotuning
off so GPU output repeats bit for bit), `SLAB_KERNEL` (auto, xla or pallas), and `F64_AUDIT`. Set the prefix
before importing any kernel.

## Experiment hooks

Set in `hepsimkernels.settings` (standard library only, so installing them imports no NumPy and fixes no device
float):

- `settings.MATERIAL_MODULES`: modules imported when `hepsimkernels.materials` is first imported. Each registers the
  materials of an experiment's geometry with `materials.register(*materials)` (by GDML name) and per-region delta
  production thresholds with `materials.add_cuts(name, region=cut_MeV)`.
- `settings.MAP_SCALE`: a callable `header_path -> factor` that `ehelix.read_g4bl` applies to a field map.
- `settings.PROVENANCE_HOOKS`: callables whose dicts `precision.provenance()` adds.
- `settings.FALLBACK_MATERIAL`: the registered material name that `transport.world_loss` uses for a world piece whose
  material is not registered. Unset (`None`), an unregistered material is an error (`transport.piece_material`).

## Origin and validation

Extracted from [mu2e-fastsim](https://github.com/RobMina/mu2e-fastsim), which keeps its geometry's materials, its
field-map scale and its GPU launch settings and uses this package for the rest (see NOTICE). The kernels were
validated there against Geant4 (slab and gun comparisons, and chains compared with full simulation stage by stage).
The tests here (`python -m pytest`) check every kernel against its NumPy reference and against the Geant4 numbers
in the tests, on CPU. `fitmaterial` is checked against independent formulas (the electron radiative loss and its
variance against the integrals of the brems spectrum) and against `eloss` (radiation length, density effect far above
x1, MPV below the Bethe mean) on synthetic MatEnv lists; a caller that needs C++-exact arithmetic passes it through
the JAX twin's `ops` hook.

Public-data validation in this repository: [stopping powers against NIST ESTAR and the PDG muon tables](validation/estar_pdg/README.md)
(electrons pass; muon ionization above about 30 GeV and muon pair production in high-Z materials are open);
[muon photonuclear e+-/gamma against held-out Geant4 runs](validation/g4munucl/README.md); [the stepping transport against the PDG CSDA ranges](validation/step_transport/README.md) (range table, stop depth of the NumPy and device transports, Highland closure, device against NumPy, throughput).

## Citing

Please cite the release you used: `CITATION.cff` holds the metadata (GitHub's "Cite this repository" renders it), and
each tagged release is archived on Zenodo with its own DOI. The concept DOI
[10.5281/zenodo.24418806](https://doi.org/10.5281/zenodo.24418806) covers every version and resolves to the latest one.
Cite Geant4 as well (the references in `CITATION.cff`): the kernels re-implement its models and carry its data.
