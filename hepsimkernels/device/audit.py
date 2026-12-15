"""Checks that a traced device program stays on the device (no host callbacks, infeed or outfeed), for chains that
promise a resident loop. Works on what jax.make_jaxpr returns; walks nested jaxprs (control flow, pjit, custom rules)
and containers of them."""


# effect types that stay on the device: collectives over a named mesh axis, and reads, writes and accumulations of
# array references (JAX state effects), which a Pallas kernel's jaxpr declares on its own device memory blocks; a type
# counts when it or one of its bases has one of these names
DEVICE_EFFECTS = ("NamedAxisEffect", "RefEffect", "ReadEffect", "WriteEffect", "AccumEffect")


def _device_effect(effect):
    return any(c.__name__ in DEVICE_EFFECTS for c in type(effect).__mro__)


def host_operations(program):
    """Names of the host operations in program (a ClosedJaxpr, Jaxpr, or a tuple / list / dict holding them), and
    "effects" when a jaxpr declares effects other than DEVICE_EFFECTS. Empty when the program is device only."""
    found = []
    _walk(program, found)
    return found


def _walk(program, found):
    if isinstance(program, (tuple, list)):
        for child in program:
            _walk(child, found)
    elif isinstance(program, dict):
        for child in program.values():
            _walk(child, found)
    elif hasattr(program, "eqns"):
        if any(not _device_effect(e) for e in program.effects):
            found.append("effects")
        for equation in program.eqns:
            name = equation.primitive.name.lower()
            if any(token in name for token in ("callback", "infeed", "outfeed")):
                found.append(name)
            _walk(equation.params, found)
    elif hasattr(program, "jaxpr"):
        _walk(program.jaxpr, found)


def _effect_names(program, names=None):
    names = set() if names is None else names
    if isinstance(program, (tuple, list)):
        for child in program:
            _effect_names(child, names)
    elif isinstance(program, dict):
        for child in program.values():
            _effect_names(child, names)
    elif hasattr(program, "eqns"):
        names.update(type(e).__name__ for e in program.effects if not _device_effect(e))
        for equation in program.eqns:
            _effect_names(equation.params, names)
    elif hasattr(program, "jaxpr"):
        _effect_names(program.jaxpr, names)
    return names


def check_device_only(program):
    """Raise ValueError if program has host operations or effects (see host_operations)."""
    found = host_operations(program)
    if found and found[0] == "effects":
        raise ValueError(f"device program has effects/host callbacks: {sorted(_effect_names(program))}")
    if found:
        raise ValueError(f"device program contains host operation: {found[0]}")
