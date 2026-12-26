"""hep-simkernels: Geant4-matched particle-matter kernels for fast simulation.

NumPy references with JAX twins (float32 or float64, hepsimkernels.precision): energy loss with Urban fluctuations
(eloss, eloss_jax), electron ionisation (eioni), multiple scattering (emsc), bremsstrahlung (ebrem), annihilation
(eannihil), muon radiative losses (muradiative, muradiative_jax), electron slab propagation (eslab, eslab_jax,
slab_jax) and field-off stepping over convex pieces (estep), straight-line transport through GDML geometry (world,
transport, crossings, geometry.annulus_jax),
navigation in GDML geometry of signed convex pieces (gdml, navigator, navigator_jax) and exact analytic CSG navigation
(csg, csg_jax), exact differentiable chords through oriented boxes (boxchord_jax), helix stepping in field maps (ehelix), decay kinematics (decays, decays_jax), muons at rest
(mustop, mustop_jax), cosmic-ray muon generation (cosmicmu), a parametric EM shower profile (emshower,
emshower_jax), deterministic material effects for track fits (fitmaterial, fitmaterial_jax: BTrk MatEnv /
DetMaterial), the materials they use (materials), and validation helpers (slabcompare, muslabcompare, worldcensus).

Device plumbing without physics (padded shapes, capacities, compile cache, memory-sized batches, the resident lane
pool, constant hoisting, CSR expansion, recordable random streams, exact sums) is in hepsimkernels.device.

Importing the package applies the GPU determinism setting (determinism.apply()) and any forced command-buffer setting
(devloops.apply()), before JAX creates a backend.
Environment variable names follow hepsimkernels.settings (set HEPSIMKERNELS_ENV_PREFIX before importing).
"""
from . import determinism as _determinism
from . import devloops as _devloops

_determinism.apply()
_devloops.apply()

__version__ = "0.1.0"
