# hep-simkernels

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24418806.svg)](https://doi.org/10.5281/zenodo.24418806)

Geant4-matched particle-matter kernels for fast simulation. Each kernel reproduces a named Geant4 11.3.2 model in
NumPy (the reference) and, where it runs on a device, in JAX with float32 and float64 (`hepsimkernels.precision`).

| Module | Physics | Geant4 model it matches |
|---|---|---|
| `eloss`, `eloss_jax` | muon restricted energy loss with fluctuations, delta rays, Birks, radiation length, Highland angle; a round-batched device sampler (`sample_loss_rounds`) and device delta-ray rate and per-track sum | G4MuBetheBlochModel, G4UniversalFluctuation / G4UrbanFluctuation, G4EmSaturation |
| `eioni` | electron and positron ionisation with delta production | G4MollerBhabhaModel |
| `emsc`, `emsc_jax`, `emsc_gs`, `emsc_gs_jax`, `emsc_vi`, `emsc_vi_jax` | e+- multiple scattering of EM option 4: up to 100 MeV Geant4's Goudsmit-Saunderson step (fUseSafetyPlus: single scattering near a boundary, msc steps inside the safety with the accurate angle and displacement of SampleMSC) on the GS cross section with its Mott correction (PWA rejection functions, scattering-power correction), half-step angles by a mixed class-II sampler; above it Geant4's WentzelVI step (step limit, true/geometric path, soft + single scattering, lateral displacement) and single Coulomb scattering | G4GoudsmitSaundersonMscModel + G4GSMottCorrection (fUseSafetyPlus), G4WentzelVIModel, G4eCoulombScatteringModel, G4ScreeningMottCrossSection |
| `emsc_mixed` | e+- multiple scattering, mixed model: emsc as it was before EM option 4 (class II scheme on the screened-Rutherford Wentzel cross section with the Mott factor on hard collisions; u_c, soft and hard rates, samplers), frozen for projects whose tables were built on it | G4WentzelOKandVIxSection (screening, electron scattering), G4ScreeningMottCrossSection |
| `ebrem` | bremsstrahlung with Seltzer-Berger tables and 2BS angles | G4SeltzerBergerModel, G4Generator2BS |
| `ebrem_rel`, `ebrem_rel_jax` | e+- bremsstrahlung above 1 GeV with the LPM effect and Ter-Mikaelian suppression: DCS, restricted loss, cross sections, photon energy and angle (2BS or Tsai), and the eBrem process across the 1 GeV switch through `ebrem` | G4eBremsstrahlungRelModel, G4Generator2BS, G4ModifiedTsai |
| `eannihil` | positron annihilation in flight and at rest | G4eeToTwoGammaModel, G4SimplePositronAtRestModel |
| `muradiative`, `muradiative_jax` | muon bremsstrahlung, pair production, photonuclear | G4MuBremsstrahlungModel, G4MuPairProductionModel, G4KokoulinMuonNuclearXS |
| `musecondaries`, `musecondaries_jax` | a muon's hard secondaries above a cut: delta rays, bremsstrahlung photons, e+e- pairs (rates, energies, angles), decay in flight | G4MuBetheBlochModel, G4MuBremsstrahlungModel, G4MuPairProductionModel (its sampling tables), G4ModifiedMephi, G4MuonDecayChannel |
| `munuclear`, `munuclear_jax` | a muon's photonuclear interaction: rate, energy transfer and angle, and the e+-/gamma of the hadronic vertex (direct and from vertex decays) above a cut, from a pooled Geant4 library per element and muon sign | G4KokoulinMuonNuclearXS, G4MuonVDNuclearModel (Bertini / FTFP final states, ShieldingM) |
| `variance_reduction`, `variance_reduction_jax` | variance reduction for a muon's hard secondaries: process-copy splitting (with a max-energy rule), forced interactions through a weighted reservoir over a region crossing, forced decays in a proper-time window (streams `main` and `forced_decay`), family and stripped-event weights, momentum-window copies; a NumPy muon carrier that checks the schemes give the same expectation | G4 process names (muIoni, muBrems, muPairProd, Decay, muonNuclear); the copy and family-split rules are experiment-neutral arguments |
| `weighting` | weighted Monte Carlo for fixed-shape, differentiable transport (one code for NumPy and JAX): an interaction point forced into a ray along a piecewise-constant hazard (truncated exponential, weight 1 - exp(-tau)), a process choice with a stop-gradient proposal, systematic resampling of weighted slots; the discrete choices are made on stop-gradient values and the weights carry unbiased gradients | - |
| `gammasec`, `gammasec_jax` | high-energy photon conversion (with LPM above 100 GeV) and Compton scattering | G4PairProductionRelModel, G4ModifiedTsai, G4KleinNishinaCompton |
| `gammasec`, `gammasec_jax` (`model="option4"`) | photon conversion with the full 5D final state (pair energies, lepton angles, nuclear or atomic-electron recoil), EM option 4 | G4BetheHeitler5DModel (on the G4PairProductionRelModel cross sections) |
| `photoelectric`, `photoelectric_jax` | photoelectric absorption: cross section per atom, shell, photoelectron (Sauter-Gavrila), local binding deposit (fluorescence off); EPICS2017 data from `$G4LEDATA/epics2017/phot` | G4LivermorePhotoElectricModel, G4SauterGavrilaAngularDistribution |
| `eslab`, `eslab_jax`, `slab_jax` | electron propagation through slabs (and a Pallas GPU kernel of the slab stepper); e+- loss over a known length without transport inside (`electron_length_loss`, NumPy and device) | the processes above, stepped |
| `estep` | field-off e+- stepping over a world of convex pieces: each step a slab of the piece's material along the current direction (`eslab.electron_slab` with per-track thickness and msc), straight air gaps with mean loss, per-piece deposits, secondaries and polylines (NumPy; no device twin yet) | the `eslab` processes, stepped |
| `world`, `transport`, `crossings`, `geometry.annulus_jax` | GDML geometry as convex pieces, straight-line ray tracing, sliced slab loss and correlated multiple scattering, a thin material step with per-lane masses (`material_step`: Urban loss, cumulative Highland kick, linear stop fraction), annular foils | - |
| `transport` (`step_transport`), `transport_jax`, `world_jax` | material-only stepping transport through a world of convex pieces: straggled slab loss, CSDA range-out with range straggling, Highland kinks at each step's x/X0 centroid, polyline segments per track; device twin with fixed-shape batches and an x-z grid broadphase for worlds of thousands of pieces | - (loss and scattering from the models above) |
| `kinked` | kinked straight-line transport through the material of any column callable: segments split to at most about a given x/X0, per-material straggled loss, one correlated (angle, displacement) kink per segment from the material's own lever-arm moments, optional single-scattering tail, space-angle cap (NumPy reference) | - (loss and scattering from the models above) |
| `convex` | convex obstacle pieces (boxes, ear-clipped extruded polygons) packed for vectorised separating-axis tests (signed box-piece separation, translation intervals that overlap), face cut-backs, chords clipped to triangular prisms, lines through boxes in per-group local frames, box exit distance and face classification of chords, half-space cuts of `world` pieces (NumPy) | - |
| `cylinders`, `crossings_jax`, `reach`, `reach_jax` | straight lines through finite cylinders (entry/exit, exact chord per coaxial layer, containment, axis distance; one code for NumPy and JAX); device-resident nearest box crossings with a capacity and an overflow flag; exact required margins and entries of segments against boxes and axis-aligned cylinders, and a muon range table with reference-equivalent material columns (will a primary reach a detector), with device twins | - (range from `eloss`) |
| `framed_jax`, `rangeout_jax` | windowed lines through boxes grouped in rotated frames, found on the device in one call (reach per frame, compacted (frame, line) pairs, the nearest candidates per pair, the float64 slab of each, rows compacted in (frame, line, box) order; capacities with an overflow flag and the next sizes); mean CSDA range-out of tracks through ordered material elements (material path at each element and at the stop, a gate prefix) on the device | - |
| `combos`, `combos_jax`, `coincidence_jax` | layered straight-line coincidence finding: the combination search of a finder that takes one hit per layer in an m-layer subset with consecutive slopes in a window and a bounded spread (NumPy reference and a device twin with the same decisions, the first hits of every group then the rest compacted a chunk at a time), and the k-of-N layer coincidence probability with a time window over sampled candidate times (hit-pattern probabilities, anchored windows, a fixed-order pattern sum in the window) | - |
| `gdml`, `navigator`, `navigator_jax` | GDML solids as signed convex pieces beyond `world` (cone, polyhedra, torus, slab-split xtru, rings, booleans of them; sides per solid from a chord tolerance), labelled pieces of placed subtrees with G4Regions from the volume tree, the GDML material table (read without changing `materials.ELEMENTS`; I and density effect from `g4ionis`); label at a point and path per label along chords, with an adaptive octree candidate grid and an exact-solid hook, and the device twin | - |
| `g4ionis` | Mean excitation energy and Sternheimer density-effect parameters as Geant4 computes them (G4DensityEffectData entries by material name or by element, shifted for density, or Sternheimer 1971 at the elements' NIST I; recomputed `a`), then shifted to a given I (MEE) as SetMeanExcitationEnergy does; checked against materials Geant4 11.4.0 built; `gdml.gdml_materials`, `csg` and `materials.Material` without a table use them | G4IonisParamMat, G4DensityEffectData |
| `csg`, `csg_jax` | exact analytic CSG navigation of GDML solids (tubes and phi sectors, constant-radius cones, boxes, xtru, booleans; tori as envelopes): envelope membership and safety, exact straight-chord material lengths split at every surface root; nested material volumes (mother minus daughters: innermost volume at a point, own-region lengths and moments, next boundary along a step, an exact model for `navigator`, a column source for `transport_jax.StepTransport`; on the device, box half-widths and centres as traced parameters, so columns and boundary distances are differentiable in them); the GDML materials with their own isotope Z, A | - |
| `boxchord_jax` | exact chords of straight lines through oriented boxes (centre, axis vectors and half-widths all traced): entry and exit parameters, chord length, entry and exit points in the box frame and the faces, with exact derivatives between the kinks (edges, corners, grazing incidence) and finite zero ones for parallel and missing lines; the candidate boxes of a line for a geometry that moves within a margin (widened bounding boxes, a capacity and an overflow flag), for forward models that move detector elements (alignment, geometry calibration) | - |
| `lattice` | a regular box lattice of one nested navigator (`BoxLattice`, host or device): the cell of a position, the shift into its frame, the volume a step enters and its distance, clamped at the cell exit, so a lattice of detector modules costs one module's volumes per lane; regular arrays of identical daughters inside a nest (chips on a tile, tiles on a plane) as lattices in their mothers (`nested_arrays`), with the flat nest's labels at the cost of one element per array | - |
| `slabcompare`, `muslabcompare`, `worldcensus` | validation helpers: electron/positron slab against a Geant4 sample (couple-table cuts, fast arm, two-sample chi2 report), muons through one slab (world and kink arms, exit observables), census of the GDML volumes the world loaders keep | - |
| `ehelix`, `ehelix_jax` | helix and RK4 stepping in constant or mapped fields (also RK4 in z with flight time); the transverse circle about an axis and the closed-form uniform-Bz helix to a z plane (NumPy + device); G4BL-format field maps; device twins: exact helix and z-plane crossing, RK4 with field coverage and an increment mode for float32 chains, vacuum propagation to a plane and to the first of N annular planes | - |
| `field`, `field_jax` | ordered multi-map field bank (first containing map, G4BL `extendY flip=By` reflection, coverage, one scale) in NumPy with its device twin, and the safety distance to uncovered space (NumPy); device trilinear lookup of one map; the device bank is a JAX pytree whose grid and scale can be traced arguments (`with_grid`, `with_scale`); axisymmetric toroidal map (a magnetic horn: r B_phi bilinear on an (r, z) grid, coverage, safety, a 1 / r bound of |B|) in NumPy with its device twin, the same pytree with a traced, differentiable current scale | - |
| `msc_jax` | device twins of the multiple-scattering pieces a stepper keeps in its own loop: one-shot Highland width, single-scattering tail threshold and nuclear tail, small-mean Poisson, correlated kink core and direction turn; a whole crossing binned in bands scattered at once onto a plane (band moments, correlated kink, plane projection); a thin layer crossed in one go (sliced Urban loss, one Highland kick) | - (scattering from `transport`, `eloss`) |
| `decays`, `decays_jax` | decay kinematics: mass and lifetime tables by PDG code, proper lifetimes, isotropic directions, boosts, two-body decays and three-body decays uniform in phase space (default; a `legacy_m12sq` option keeps an older, non-flat sampling) at rest, pi -> mu nu in flight, table-driven decays of parents in flight (channels and branching ratios are data); the device twin has all of them, with fixed-shape daughter slots and a fixed number of three-body accept-reject rounds (a lane that runs out is flagged) | G4PhaseSpaceDecayChannel (two- and three-body); no matrix elements, so not G4KL3DecayChannel (K_l3) or polarised muon decay |
| `mustop`, `mustop_jax` | muons at rest: mu+ decay (Michel positron spectrum, free lifetime); mu- capture in a material (nucleus by the Fermi-Teller Z rule with natural isotopes), bound decay against nuclear capture (time, choice, decay electron with the K-shell binding and the bound muon's motion); the device twin has fixed accept-reject rounds (a lane that runs out is flagged); not made: cascade X-rays and Auger electrons, neutrinos, nuclear-capture products | G4MuonDecayChannel, G4MuonMinusCapture, G4MuonMinusBoundDecay, G4EmCaptureCascade (K level), G4ElementSelector |
| `cosmicmu` | cosmic-ray muons at sea level generated from a plane, the side of a vertical cylinder or a half-sphere, with the correct joint law of momentum, direction and entry point: the paper's flux parametrisation or any flux the caller gives, a constant charge ratio, momentum and angle ranges, absolute rates; per-muon keyed draws (independent of batch size and padding); one code for NumPy and JAX | - (the EcoMug method, D. Pagano et al., NIM A 1014 (2021) 165732, implemented from the paper alone; [validation against the reference EcoMug](validation/cosmicmu/README.md)) |
| `fitmaterial`, `fitmaterial_jax` | deterministic material effects for track fits: most-probable or Moyal-mean ionization loss with density and shell corrections, electron radiative loss, their variances, scattering-angle variance (Lynch-Dahl), radiation fraction; MatEnv-format element and material lists (read from the experiment's files, none bundled) | KinKal MatEnv / DetMaterial (electron radiative loss of KinKal v3.10.0, or the earlier form with `erad_model="legacy"`); not a Geant4 model |
| `xcom`, `xcom_jax` | photon mass attenuation from NIST XCOM element files (log-log, no value inside absorption-edge gaps or off the grid) and the uncollided survival weight | NIST XCOM v3.1 data |
| `emshower`, `emshower_jax` | parametric electromagnetic shower in a homogeneous medium: the mean longitudinal (gamma) and two-component radial profile, binned in depth with containment, head and scale options; a radial quadrature; points drawn from the profile by inverse CDFs and track-length pieces carrying part of the energy, differentiable at fixed uniforms (one code for NumPy and JAX; incomplete gamma function without SciPy on the host) | - (Longo-Sestili longitudinal profile with the PDG t_max; the Grindhammer-Peters homogeneous radial profile that GFlash uses; not validated against Geant4 here) |
| `photon_source_jax` | bounded per-parent buffer of the bremsstrahlung births of `eslab_jax` lanes crossing slabs, with overflow and cap flags (a source diagnostic, not photon transport) | the `eslab` processes, stepped |
| `geometry.annulus_exit`, `geometry.annulus_exit_jax` | straight-ray exit from inside a finite annular slab (first outward face, rim or hole) | - |
| `materials` | NIST materials with density-effect and fluctuation parameters; `register()` for an experiment's own | G4NistMaterialBuilder, G4DensityEffectData, G4IonisParamMat |

Bundled data: compact copies of G4EMLOW 8.6.1 `brem_SB` and `msc_GS/MottCor` and of the G4MottData coefficients, each checked against
its manifest and content hash on load (through [hep-simlib](https://github.com/RobMina/hep-simlib)'s library store).
The muonNuclear library is Geant4 output: a small copy (Al, Fe, Cu, Pb) ships for the tests, and the full one (every
element of `materials.ELEMENTS`, both muon signs) is a release asset that `munuclear.library()` downloads once into
a cache (`$HEPSIMK_LIBRARY_CACHE`, else hep-simlib's) and checks against the sha256 in
`hepsimkernels/data/munuclear_registry.json`.

### Nested GDML volumes: pieces or exact CSG

Two paths read a GDML nest (a material volume with material daughters, e.g. liquid argon inside a field cage inside a
cryostat):

* `gdml.subtree_pieces` (with `navigator`, `navigator_jax`, `world`, `transport_jax.StepTransport(pieces)`): every
  solid becomes signed convex pieces, round ones as polygons (sides from `ngon` or a chord tolerance), and nesting is
  exact up to those polygons. Use it for large worlds (thousands of volumes, an octree candidate grid keeps the cost
  near each chord) and for solids `csg` does not read (polycones, polyhedra, material tori), where a polygon's chord
  error is acceptable.
* `csg.read_gdml_nested` / `csg.NestedNavigator` and `csg_jax.DeviceNestedNavigator`: exact surfaces (boxes, tubes and
  phi sectors, constant-radius cones, xtru, booleans), the innermost volume at a point, own-region lengths and moments,
  and the next boundary along a step for a stepping loop with `transport.material_step`. Every volume is computed on
  every chord, so it suits nests of up to some tens of volumes where thin walls or curved edges matter (on the device,
  `next_boundary` skips the pairwise root search for volumes that are a single box, placed rotated or not, with the
  same results bit for bit on CPU; boolean solids of boxes, and calls with `params=`, keep it). Give it to
  `transport_jax.StepTransport(None, mats, lo, hi, navigator=...)`, or place it inside a large pieces world as
  `navigator`'s exact model (`csg.nested_exact_builder`, device `csg_jax.NestedExactDevice`).
* `csg_jax.GridNestedNavigator(nav, cell)`: `DeviceNestedNavigator.next_boundary` and `locate` for a nest made only
  of boxes (hundreds of them), through a uniform grid of candidate lists: each lane tests the boxes listed for its
  grid cell, and a step longer than margin - 2 push also ends at the grid cell's faces (a margin above a stepping
  loop's longest charged step keeps those steps whole). With that step limit it gives the full search's labels and
  distances bit for bit on CPU (finite inputs, push at most margin / 8); the extra stops at grid faces
  are the price, so pick the cell size and margin from the nest and the step lengths.

Both read lengths in mm and placements written inline. A GDML in cm or m, or with placements by reference to defined
positions and rotations, reads after `gdml.in_mm` (`ET.ElementTree(gdml.in_mm(root)).write(path)`). `csg` reads
materials given as composites of elements by atom count (weighted by the GDML's own A), a density without unit
(g/cm3) and no MEE (then the I Geant4 gives the material: by its name in G4DensityEffectData, else from the
elements). `in_mm` also writes out "rad" where an angle has no unit, as Geant4 reads it.

A nest with large regular arrays (thousands of identical chips or sensors on a grid) costs every element on every
lane on the CSG path. `lattice.nested_arrays(nest, names)` replaces each named array by a box lattice in its mother,
with the flat nest's labels and boundaries (steps also stop at the faces of the lattice cells), so a lane pays for one
element per array.

## Install and requirements

hep-simlib is not on PyPI, so install it first, at the commit the table below gives, then this package:

```bash
pip install 'hep-simlib @ git+https://github.com/RobMina/hep-simlib.git@f6336ca7517cac6431373055fe3433d0506d1113'
pip install 'hep-simkernels[jax] @ git+https://github.com/RobMina/hep-simkernels.git@<commit>'
```

- Python 3.10 or later; NumPy alone runs the references.
- JAX 0.6.2 or later for the device twins (`pip install 'hep-simkernels[jax]'`). CI tests the floor (jax 0.6.2,
  NumPy 2.2.6, SciPy 1.15.3 on Python 3.10, `ci/requirements-floor.txt`) and the versions in `ci/requirements.txt`
  (Python 3.12 and later). The device-versus-NumPy tests compare to 1e-13, so CI pins the JAX it tests: another
  release can move a few of them by rounding.

### hep-simlib pairing

hep-simkernels requires hep-simlib by name and does not pin it, so a project that pins both (mu2e-fastsim, for
example) keeps its own pair. The table gives, for each range of hep-simkernels `main`, the hep-simlib commit it was
written against and the one CI tests it with. A pull request that needs a newer hep-simlib moves the pin in
`.github/workflows/ci.yml`, `.github/workflows/nightly.yml` and `.github/workflows/slow.yml` and adds a row here. The
nightly `hep-simlib main` job (not required) also runs the tests against hep-simlib `main`, so a hep-simlib change
that breaks these kernels shows before a project moves its pins.

| hep-simkernels `main` | needs hep-simlib | CI tests with | hep-simlib API used |
|---|---|---|---|
| `0f5cbf5` (0.1.0) up to #69 | hep-simlib 0.1.0 (`b586835`) | `b586835` (required jobs); hep-simlib `main` in `simlib-main` (not required) | `library.store` (checked load and save, sidecar manifests), `library.axes.Axis`, `library.registry` (`Registry`, `default_cache`, `release_tag`); `capture.tables` in `validation/g4slab` only |
| from #69 to now | hep-simlib 0.1.0 (`b586835`); `f6336ca` or later for concurrent library fetches (pytest-xdist workers or jobs sharing one cache: hep-simlib#25) | `f6336ca` (required jobs, the commit mu2e-fastsim pins); hep-simlib `main` in `simlib-main` (not required) | `library.store` (checked load and save, sidecar manifests), `library.axes.Axis`, `library.registry` (`Registry`, `default_cache`, `release_tag`); `capture.tables` in `validation/g4slab` only |

## Settings

Environment variables are `<PREFIX>_<KEY>`, with the prefix from `HEPSIMKERNELS_ENV_PREFIX` (default `HEPSIMK`):
`DEVICE_FLOAT` (float32, the default, or float64), `DEVICE_DETERMINISTIC` (1, the default, turns XLA autotuning
off so GPU output repeats bit for bit), `DEVICE_LOOPS` and `GRAPH_CONCURRENCY` (auto, the default, 1 or 0: XLA
command buffers with device-side loops and concurrent graph regions, chosen per workflow by `hepsimkernels.devloops`
from a table the experiment registers), `SLAB_KERNEL` (auto, xla or pallas), `PULSE_KERNEL` (xla, the default,
pallas or auto: `device.pulses`) and `F64_AUDIT`. Set the prefix before importing any kernel.

## Device plumbing

`hepsimkernels.device` holds the pieces every device chain needs and none of the physics, so a chain does not carry
its own copy:

| Module | What |
|---|---|
| `device.shapes` | `bucket` (power-of-two, or geometric tiers with `growth`), `buckets`, `tier`, `pad_rows`: padded shapes, so a stream of inputs compiles a handful of programs |
| `device.capacity` | `Capacities`, `derive`: fixed shapes from a capacity file sized from recorded demand; an overflow falls back to the bucket and is counted, never truncated |
| `device.compile_cache` | `enable` (optionally one subdirectory per device model and JAX version), `describe` (settings and their source), `snapshot` (entries, cold or warm), `measure`, `totals`, `compile_logged`: the JAX persistent compilation cache for every compile, and per-block cache lookups, hits, misses, writes and compile seconds |
| `device.budget` | `memory_budget`, `batch_bounds`: whole-event batches sized from the device's free memory |
| `device.lanes` | `run_resident`: the resident lane pool (refill, compaction into power-of-two buckets, an optional pre-compiled bucket ladder, a tail chunk for small buckets); `rank_fit`, `gather` |
| `device.masked` | `apply_masked`: a lane-wise function (e.g. a keyed rejection sampler) on the masked lanes only, gathered into fixed slots and looped over chunks so no lane is dropped; unselected lanes are never evaluated, and each selected lane runs the same per-lane program as at full width (bit-identical on CPU) |
| `device.hoist` | `hoist`: device tables passed as operands instead of compiled constants |
| `device.csr` | `prepare`, `layout`, `block`: complete variable-length groups expanded in fixed blocks, never truncated |
| `device.rng` | `key_from`; `DeviceRandom`, `ReplayRandom`, `RecordRandom` for device-versus-reference replay; `poisson_chunks`, `gamma_kept`: `jax.random.poisson` / `gamma` bit for bit in less work on CPU; `splitmix64`, `row_keys`, `name_salts`, `counters`, `keyed_uniform`, `keyed_normal`: keyed counter streams, one code for NumPy and JAX, so an item draws the same numbers in any batch, subset or order (native precision: 53-bit float64 or 24-bit float32 uniforms, default the device float) |
| `device.sums` | `quantize`, `onehot_sum`, `seg_reduce`, `ordered_dot`: exact fixed-point and fixed-order sums; `add_at_ordered`, `multiply_at_ordered`, `ranks`: `np.add.at` / `np.multiply.at` in NumPy's own order (one row per element per pass), so a device port of host bookkeeping sums bit for bit |
| `device.stdsort` | `std_sort`, `heap_sort`, `argmax_i32`: the exact permutation libstdc++'s `std::sort` gives (introsort, heap sort at the depth limit, final insertion sort), for ports that read elements in a C++ sort order |
| `device.scans` | `segmented`: segmented inclusive scans in log depth for any associative combination |
| `device.compact` | `selected_first`, `foreach_chunk`: work on a data-dependent subset of rows inside jit, compacted in index order and taken a fixed chunk at a time (a while loop), so the cost follows the number selected |
| `device.keysort` | `stable_order`: `jnp.argsort(key, stable=True)`'s permutation for integer keys with a static bound, by an int32 or a packed one-operand sort (the int64 stable argsort is slow on GPUs) |
| `device.graph` | `closure`, `components`: connected components of batches of small dense graphs by boolean matrix squaring |
| `device.pulses` | `pulse_sum`: superposed tabulated pulses (two-row interpolation, a delayed echo) summed per lane at its query times, as a Pallas (Triton) kernel that loops only the live pulses or as the XLA form; `layout` lays the lanes out once for many kernel calls |
| `device.audit` | `host_operations`, `check_device_only`: a traced program holds no host callbacks, infeed or outfeed |

## Experiment hooks

Set in `hepsimkernels.settings` (standard library only, so installing them imports no NumPy and fixes no device
float):

- `settings.MATERIAL_MODULES`: modules imported when `hepsimkernels.materials` is first imported. Each registers the
  materials of an experiment's geometry with `materials.register(*materials)` (by GDML name) and per-region delta
  production thresholds with `materials.add_cuts(name, region=cut_MeV)`.
- `settings.MAP_SCALE`: a callable `header_path -> factor` that `ehelix.read_g4bl` applies to a field map.
- `settings.PROVENANCE_HOOKS`: callables whose dicts `precision.provenance()` adds. An experiment that selects device loops records
  `devloops.state()` and `devloops.concurrency_state()` through one.
- `devloops.register(workflows, exclusive)`: the experiment's measured choice of device loops and graph concurrency
  per workflow name, and the workflows whose programs must never run with both on.
- `device.hoist.register_package(name)`: a package whose objects `hoist` walks into.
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
Cite Geant4 as well (the references in `CITATION.cff`): the kernels re-implement its models and carry its data. Users of `cosmicmu` cite the EcoMug paper (D. Pagano et al., Nucl. Instrum. Methods A 1014 (2021) 165732).
