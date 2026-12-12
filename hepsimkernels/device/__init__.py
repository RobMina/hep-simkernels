"""Device plumbing shared by fast-simulation chains (no physics): padded shapes, capacity files, the persistent
compile cache, memory-sized batches, the resident lane pool, constant hoisting, ragged-to-fixed (CSR) expansion,
recordable random streams and chunked Poisson/gamma samplers, and order-independent sums.

    shapes         bucket / pow2 / buckets / tier / pad_rows: power-of-two (or geometric) padded sizes
    capacity       Capacities, derive: fixed shapes from a capacity file, usage and overflow recording
    compile_cache  enable / describe: the JAX persistent compilation cache
    budget         memory_budget, batch_bounds: batches sized from the device's free memory
    lanes          run_resident, ladder, rank_fit, gather: the resident lane pool and slot selection
    hoist          hoist: device tables as operands, not compiled constants
    csr            prepare / layout / block: complete variable-length groups expanded in fixed blocks
    rng            key_from, DeviceRandom / ReplayRandom / RecordRandom, poisson_chunks, gamma_kept
    sums           quantize, onehot_sum, seg_reduce, ordered_dot: exact fixed-point and fixed-order sums

The GPU command-buffer settings per workflow are hepsimkernels.devloops (next to hepsimkernels.determinism).
Submodules are imported on use. shapes, capacity, compile_cache and budget need no JAX; hoist, csr and rng import it
on first use; lanes and sums import it at load.
"""
