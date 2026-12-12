"""Constants hoisted to operands: keep device tables out of compiled programs.

A jitted function that closes over an object holding device arrays (tables, geometry) bakes them into the compiled
program as constants: large executables, slow compiles and persistent-cache loads, and XLA may fold casts of them into
new constants. hoist(obj) finds the arrays and returns them as a flat list plus a rebuild function, so the jitted
function takes the arrays as arguments and rebuilds the object inside the trace.

Objects are walked through NamedTuples, tuples, lists, dicts and the attributes (vars) of instances whose class
belongs to a package listed in OWN_PACKAGES (an experiment adds its own with register_package); objects of other
packages are left whole. Frozen dataclasses are rebuilt through object.__setattr__ on a shallow copy.
"""
import copy

OWN_PACKAGES = ["hepsimkernels", "__main__"]


def register_package(name):
    """Walk the attributes of objects whose class lives in top-level package `name`."""
    if name not in OWN_PACKAGES:
        OWN_PACKAGES.append(name)


def hoist(obj):
    """(leaves, rebuild): the jax arrays reachable from obj and rebuild(iterator of leaves) -> a shallow copy of obj
    with them in place. leaves are in a fixed depth-first order (dicts in insertion order)."""
    import jax
    if isinstance(obj, jax.Array):
        return [obj], lambda it: next(it)
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        parts = [hoist(v) for v in obj]
        return [x for p in parts for x in p[0]], lambda it: type(obj)(*[p[1](it) for p in parts])
    if isinstance(obj, (tuple, list)):
        parts = [hoist(v) for v in obj]
        return [x for p in parts for x in p[0]], lambda it: type(obj)(p[1](it) for p in parts)
    if isinstance(obj, dict):
        parts = {k: hoist(v) for k, v in obj.items()}
        return [x for p in parts.values() for x in p[0]], lambda it: {k: p[1](it) for k, p in parts.items()}
    if hasattr(obj, "__dict__") and not isinstance(obj, type) and type(obj).__module__.split(".")[0] in OWN_PACKAGES:
        parts = {k: hoist(v) for k, v in vars(obj).items()}
        if not any(p[0] for p in parts.values()):
            return [], lambda it: obj

        def rebuild(it):
            new = copy.copy(obj)
            for k, p in parts.items():
                object.__setattr__(new, k, p[1](it))          # frozen dataclasses included
            return new
        return [x for p in parts.values() for x in p[0]], rebuild
    return [], lambda it: obj
