"""lattice.nested_arrays benchmark: next_boundary of a nest holding chip arrays, flat (csg_jax.DeviceNestedNavigator,
every chip a volume) against nested_arrays (the chips as a lattice in each tile), on the default JAX device.

  python validation/nested_arrays/bench.py [--chips 4,8,16] [--tiles 2] [--lanes 65536] [--dtypes float64,float32]
                                           [--flat-max 1200]

The nest: a liquid argon plane holding tiles x tiles tiles; each tile a G10 board and chips x chips silicon chips on
one face. Prints one line per (chips, dtype): the volume count, the compile time and the median wall of one call of
each, and whether the labels of the first step agree (the distances agree too, or the arrays' step stops earlier at a
cell face: checked). The flat nest is skipped above --flat-max volumes (its compile grows with the volume count).
"""
import argparse
import time
import xml.etree.ElementTree as ET

import numpy as np
import jax
import jax.numpy as jnp

from hepsimkernels import csg, csg_jax
from hepsimkernels import precision  # noqa: F401  (x64 on)
from hepsimkernels.lattice import nested_arrays

TILE, BOARD = (10.0, 100.0, 100.0), (4.0, 100.0, 100.0)    # half widths [mm]; a chip: 1.5 x 0.4 pitch x 0.4 pitch


def box(h):
    return csg.Solid(ET.Element("box", name="b", lunit="mm", x=str(2 * h[0]), y=str(2 * h[1]), z=str(2 * h[2])), {})


def nest(tiles, chips):
    """A csg.NestedNavigator of the plane (materials by name only: navigation does not read them)."""
    vols = [(box((TILE[0], tiles * TILE[1], tiles * TILE[2])), np.eye(3), np.zeros(3), "LAr", -1, "Plane")]
    pitch = 2 * TILE[1] / chips
    chip = (1.5, 0.4 * pitch, 0.4 * pitch)
    for i in range(tiles):
        for j in range(tiles):
            t = np.array([0.0, (2 * i + 1 - tiles) * TILE[1], (2 * j + 1 - tiles) * TILE[2]])
            vols.append((box(TILE), np.eye(3), t, "LAr", 0, "Tile"))
            tile = len(vols) - 1
            vols.append((box(BOARD), np.eye(3), t + [6.0, 0, 0], "G10", tile, "Board"))
            for a in range(chips):
                for b in range(chips):
                    c = t + [-8.0, (a + 0.5) * pitch - TILE[1], (b + 0.5) * pitch - TILE[2]]
                    vols.append((box(chip), np.eye(3), c, "Silicon", tile, "Chip"))
    return csg.NestedNavigator([], vols, {"LAr": None, "G10": None, "Silicon": None})


def timed(f, *args, reps=7):
    t = time.perf_counter()
    out = jax.block_until_ready(f(*args))
    compile_s = time.perf_counter() - t
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        jax.block_until_ready(f(*args))
        ts.append(time.perf_counter() - t)
    return out, compile_s, 1e3 * float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chips", default="4,8,16")
    ap.add_argument("--tiles", type=int, default=2)
    ap.add_argument("--lanes", type=int, default=65536)
    ap.add_argument("--dtypes", default="float64,float32")
    ap.add_argument("--flat-max", type=int, default=1200)
    a = ap.parse_args()
    print(f"device {jax.devices()[0].device_kind}  lanes {a.lanes}  tiles {a.tiles}x{a.tiles}")
    rng = np.random.default_rng(1)
    for chips in map(int, a.chips.split(",")):
        flat = nest(a.tiles, chips)
        half = np.array([TILE[0], a.tiles * TILE[1], a.tiles * TILE[2]])
        x = rng.uniform(-half, half, (a.lanes, 3))
        u = rng.normal(size=(a.lanes, 3))
        u /= np.linalg.norm(u, axis=1)[:, None]
        arr = nested_arrays(flat, ("Chip",), xp=jnp)
        dev = csg_jax.DeviceNestedNavigator(flat) if len(flat.volumes) <= a.flat_max else None
        for dt in a.dtypes.split(","):
            xd, ud = jnp.asarray(x, dt), jnp.asarray(u, dt)
            (al, ad), ac, aw = timed(jax.jit(lambda p, q: arr.next_boundary(p, q, 100.0)), xd, ud)
            line = f"chips {chips:>3}x{chips:<3} volumes {len(flat.volumes):>6} {dt}  arrays: compile {ac:7.1f} s " \
                   f"call {aw:9.2f} ms"
            if dev is not None:
                (fl, fd), fc, fw = timed(jax.jit(lambda p, q: dev.next_boundary(p, q, 100.0)), xd, ud)
                same = float(np.mean(np.asarray(fl) == np.asarray(al)))
                tol = 1e-9 if dt == "float64" else 1e-3
                shorter = bool(np.all(np.asarray(ad) <= np.asarray(fd) + tol))
                line += f"  flat: compile {fc:7.1f} s call {fw:9.2f} ms  speed-up {fw / aw:7.1f}  " \
                        f"labels agree {same:.6f}  distances <= flat {shorter}"
            else:
                line += "  flat: skipped (--flat-max)"
            print(line, flush=True)


if __name__ == "__main__":
    main()
