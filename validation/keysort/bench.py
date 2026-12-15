"""device.keysort benchmark: stable_order vs jnp.argsort(stable=True) on int64 keys (same permutation checked).

  python validation/keysort/bench.py [--sizes 1048576,8388608,33554432] [--bound-bits 20,33]
Prints one line per (size, bound): the median wall of each in ms on the default JAX device."""
import argparse
import time

import numpy as np
import jax
import jax.numpy as jnp

from hepsimkernels import precision  # noqa: F401  (x64 on)
from hepsimkernels.device import keysort


def wall(f, x, reps=7):
    jax.block_until_ready(f(x))
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        jax.block_until_ready(f(x))
        ts.append(time.perf_counter() - t)
    return 1e3 * float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="1048576,8388608,33554432")
    ap.add_argument("--bound-bits", default="20,33")
    a = ap.parse_args()
    ref = jax.jit(lambda k: jnp.argsort(k, stable=True))
    print(f"device {jax.devices()[0].device_kind}")
    for n in map(int, a.sizes.split(",")):
        for bits in map(int, a.bound_bits.split(",")):
            bound = (1 << bits) - 1
            k = jnp.asarray(np.random.default_rng(n + bits).integers(0, bound + 1, n, dtype=np.int64) // 8 * 8)
            new = jax.jit(lambda x, b=bound: keysort.stable_order(x, b))
            same = bool(jnp.array_equal(new(k), ref(k)))
            print(f"n {n:>10} bound 2^{bits}-1  argsort {wall(ref, k):8.2f} ms  stable_order {wall(new, k):8.2f} ms  "
                  f"same {same}")


if __name__ == "__main__":
    main()
