"""Device plumbing shared by fast-simulation chains (no physics): padded shapes, capacity files, the persistent
compile cache, memory-sized batches, the resident lane pool, constant hoisting, ragged-to-fixed (CSR) expansion,
recordable random streams, keyed counter streams and chunked Poisson/gamma samplers, order-independent sums,
libstdc++'s std::sort order, segmented scans, connected components and a host-operation audit of traced programs.

    shapes         bucket / pow2 / buckets / tier / pad_rows: power-of-two (or geometric) padded sizes
    capacity       Capacities, derive: fixed shapes from a capacity file, usage and overflow recording
    compile_cache  enable / describe / snapshot / measure: the JAX persistent compilation cache and compile accounting
    budget         memory_budget, batch_bounds: batches sized from the device's free memory
    lanes          run_resident, ladder, rank_fit, gather: the resident lane pool and slot selection
    hoist          hoist: device tables as operands, not compiled constants
    csr            prepare / layout / block: complete variable-length groups expanded in fixed blocks
    rng            key_from, DeviceRandom / ReplayRandom / RecordRandom, poisson_chunks, gamma_kept; splitmix64,
                   row_keys, name_salts, counters, keyed_uniform, keyed_normal (NumPy and JAX, subset-stable draws)
    sums           quantize, onehot_sum, seg_reduce, ordered_dot, add_at_ordered, multiply_at_ordered, ranks:
                   exact fixed-point and fixed-order sums, np.add.at / np.multiply.at in NumPy's order
    stdsort        std_sort, heap_sort, argmax_i32: libstdc++'s std::sort permutation (introsort, heap fallback)
    scans          segmented: segmented inclusive scans (associative_scan) for any associative combination
    compact        selected_first, foreach_chunk: a data-dependent subset of rows, compacted, a fixed chunk at a time
    graph          closure, components: connected components of small dense graphs by matrix squaring
    audit          host_operations, check_device_only: no host callbacks, infeed or outfeed in a traced program
    pulses         pulse_sum: superposed tabulated pulses on lanes at query times (XLA form or a Pallas kernel)

The GPU command-buffer settings per workflow are hepsimkernels.devloops (next to hepsimkernels.determinism).
Submodules are imported on use. shapes, capacity, compile_cache, budget and audit need no JAX; hoist, csr and rng
import it on first use (rng's keyed streams only with xp=jax.numpy); lanes, sums, stdsort, scans, compact, graph and
pulses import it at load.
"""
