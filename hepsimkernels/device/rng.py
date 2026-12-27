"""Random streams for device kernels and their NumPy twins.

key_from(): a JAX key from one draw of a NumPy generator. DeviceRandom / ReplayRandom / RecordRandom: uniform streams
with a common random(n) interface, so a sampler written against it runs on device draws, on recorded draws replayed
bit for bit (device-versus-reference parity without sharing a generator), or on NumPy draws that are recorded for a
device replay.

poisson_chunks() and gamma_kept(): jax.random.poisson / jax.random.gamma over many lanes, bit for bit, in less work
where lanes run one after another (CPU). jax.random's samplers are vmapped rejection loops that run until the
slowest lane of the whole call accepts; a lane's draw depends only on its key and parameter (a vmapped while loop
stops updating a lane at that lane's end), so running lanes in chunks, each loop ending at its own slowest lane,
gives the same draws. They use JAX private per-algorithm samplers; poisson_parts() / gamma_one() return None when this
JAX has none (callers then fall back to the public samplers, which give the same draws).

poisson_stable() / poisson_chunks(..., stable=True) / poisson_stable_array(): the same two algorithms with the same
keys and float32 uniforms, their decisions evaluated in float64 with an exact log-factorial instead of lgamma, so a
draw is the same on every backend (except a float64 near-tie, within float64 rounding of a decision boundary, where
one backend's log, sqrt or fused multiply-add rounds otherwise: about 1e-10 of draws or fewer). jax.random.poisson
decides in float32 and through lgamma, whose CPU and GPU implementations differ by up to ~1e5 ulps, so about 4 in
1e6 of its counts differ between the CPU and a GPU at small means. The stable draws equal jax.random.poisson's except
where its float32 decision sits within float32 rounding of the boundary: that rounding grows with the mean (the
float32 spacing of the mean, and jax's float32 lgamma, near the floor and acceptance tests), about 1e-6 of draws at
means of tens, roughly 1e-4 at 1e3, 1e-3 at 1e4 and percents at 1e5. The relation to jax.random.poisson holds for
threefry keys (jax.random.poisson takes no other); the stable samplers draw from any key.

unrolled_threefry_on_cpu(): lower jax.random's Threefry hash on the CPU unrolled, as JAX does on every other platform,
instead of JAX's CPU default (a rolled five-round loop): the same uint32 arithmetic, so every draw is bit for bit the
same, without one host-driven loop per hash. It uses JAX private lowering rules and returns False (nothing changed)
when this JAX has none.

splitmix64, row_keys, name_salts, counters, keyed_uniform, keyed_normal: keyed counter streams, one code for NumPy and
JAX. A draw depends only on (key, stream, counter), so an item draws the same numbers in any batch, subset or order,
on the host and on the device (subset-stable rescoring).

JAX is imported on first use (ReplayRandom and RecordRandom need none), and then x64 is turned on (64-bit keys and
indices: the precision contract keeps x64 on in both modes).
"""
import inspect

import numpy as np

_X64 = []


def _jax():
    import jax
    if not _X64:
        jax.config.update("jax_enable_x64", True)
        _X64.append(True)
    import jax.numpy as jnp
    from jax import lax, random
    return jax, jnp, lax, random


def key_from(rng):
    """JAX key from one draw of the NumPy generator rng (integers in [0, 2**62))."""
    _, _, _, random = _jax()
    return random.key(int(rng.integers(0, 2 ** 62)))


class DeviceRandom:
    """Independent JAX uniform stream (one split per call) with optional recording for a reference replay."""

    def __init__(self, seed, record=False, dtype=None):
        from .. import precision
        _, _, _, random = _jax()
        self.key = random.key(int(seed))
        self.dtype = precision.FLOAT if dtype is None else dtype
        self.draws = [] if record else None

    def random(self, n):
        _, _, _, random = _jax()
        self.key, key = random.split(self.key)
        out = random.uniform(key, (int(n),), dtype=self.dtype)
        if self.draws is not None:
            self.draws.append(np.asarray(out))
        return out


class ReplayRandom:
    """Shape-checked fixed uniforms (e.g. DeviceRandom.draws or RecordRandom.draws), usable by both the reference and
    the device sampler."""

    def __init__(self, draws):
        self.draws, self.index = draws, 0

    def random(self, n):
        if self.index >= len(self.draws):
            raise ValueError("replay exhausted")
        out = self.draws[self.index]
        if np.shape(out) != (n,):
            raise ValueError(f"replay draw shape {np.shape(out)} != {(n,)}")
        self.index += 1
        return out


class RecordRandom:
    """NumPy uniform stream that records its draws (for a device replay)."""

    def __init__(self, seed):
        self.rng, self.draws = np.random.default_rng(seed), []

    def random(self, n):
        x = self.rng.random(n)
        self.draws.append(x)
        return x


def _private():
    _jax()
    try:
        from jax._src.random import core as jr
    except ImportError:
        import jax._src.random as jr
    return jr


def _threefry_rules():
    """(threefry2x32 primitive, unrolled lowering, JAX's CPU lowering, mlir), or None if this JAX has no such private
    rules (they moved from jax._src.prng to jax._src.random.threefry2x32)."""
    _jax()
    try:
        from jax._src.interpreters import mlir
    except ImportError:
        return None
    for name in ("jax._src.random.threefry2x32", "jax._src.prng"):
        try:
            mod = __import__(name, fromlist=["threefry2x32_p"])
        except ImportError:
            continue
        got = tuple(getattr(mod, a, None) for a in ("threefry2x32_p", "_threefry2x32_lowering_rule",
                                                     "_threefry2x32_cpu_lowering_rule"))
        if None not in got:
            return got + (mlir,)
    return None


def unrolled_threefry_on_cpu(enable=True):
    """Lower jax.random's threefry2x32 hash on the CPU unrolled (enable=True), as JAX lowers it on every other
    platform, or with JAX's CPU default, a five-round rolled loop (enable=False). Both are the same uint32 arithmetic,
    so every draw is bit for bit the same. On XLA:CPU each rolled hash is a host-driven while loop (one dispatch per
    round, the carried tuple copied in), which a kernel drawing per lane at many places pays at every call: a
    transport step with ~240 hashes ran ~240 such loops and ~1,300 copies, ~4.6x the top-level instructions of the
    unrolled form, which compiles ~10 % slower. Process-wide; it applies to computations lowered after the call (a
    function already traced and compiled keeps its lowering until jax.clear_caches(); a persistent compilation cache
    keys entries by their HLO, so the two forms are cached apart). Returns True when set, False when this JAX has no
    such rules (nothing changed)."""
    rules = _threefry_rules()
    if rules is None:
        return False
    prim, unrolled, cpu_default, mlir = rules
    kw = {}
    if "inline" in inspect.signature(mlir.register_lowering).parameters:
        kw["inline"] = not enable   # as JAX registers them: the unrolled rule out of line, the rolled one inline
    mlir.register_lowering(prim, unrolled if enable else cpu_default, platform="cpu", **kw)
    return True


def poisson_parts():
    """jax.random's per-algorithm Poisson samplers (knuth, rejection), each (key, lam, shape, dtype, max_iters), or
    None if this JAX has no such private functions."""
    jr = _private()
    knuth, rejection = getattr(jr, "_poisson_knuth", None), getattr(jr, "_poisson_rejection", None)
    return None if knuth is None or rejection is None else (knuth, rejection)


LOGFACT_TABLE = 256   # log(k!) from a host table below this k, from Stirling's series (error < 1e-20) above


def _logfact_table():
    import math
    return np.array([math.lgamma(k + 1.0) for k in range(LOGFACT_TABLE)])


def log_factorial(k):
    """log(k!) of float64 integer-valued k >= 0 (negative k gives log(0!) = 0): a host-built table below
    LOGFACT_TABLE and Stirling's series above, from log and the four basic operations only (the same to ulps on every
    backend, unlike lgamma). Every float array here and in the stable samplers names its dtype: the float32 device
    mode turns dtype-less creators float32 inside its kernels."""
    _, jnp, _, _ = _jax()
    k = jnp.maximum(k, 0.0)
    small = jnp.asarray(_logfact_table(), jnp.float64)[jnp.clip(k, 0, LOGFACT_TABLE - 1).astype(jnp.int64)]
    n = jnp.maximum(k + 1.0, float(LOGFACT_TABLE))
    r = 1.0 / n
    r2 = r * r
    big = (n - 0.5) * jnp.log(n) - n + 0.5 * np.log(2 * np.pi) + r * (1 / 12. - r2 * (1 / 360. - r2 / 1260.))
    return jnp.where(k < LOGFACT_TABLE, small, big)


def _knuth_stable(key, lam, shape, dtype, max_iters):
    """jax.random's Knuth sampler (same keys, float32 uniforms, loop) with its log-product test in float64."""
    _, jnp, lax, random = _jax()
    lam = lam.astype(jnp.float64)

    def body(carry):
        i, k, key, log_prod = carry
        key, sub = random.split(key)
        k = lax.select(log_prod > -lam, k + 1, k)
        u = random.uniform(sub, shape, np.float32)
        return i + 1, k, key, log_prod + jnp.log(u.astype(jnp.float64))

    def cond(carry):
        return (carry[3] > -lam).any() & (carry[0] < max_iters)

    k = lax.while_loop(cond, body, (0, jnp.zeros(shape, dtype), key, jnp.zeros(shape, jnp.float64)))[1]
    return (k - 1).astype(dtype)


def _rejection_stable(key, lam, shape, dtype, max_iters):
    """jax.random's transformed-rejection sampler (Hormann; same keys, float32 uniforms, loop) evaluated in float64
    with log_factorial for lgamma(k + 1)."""
    _, jnp, lax, random = _jax()
    lam = lam.astype(jnp.float64)
    log_lam = jnp.log(lam)
    b = 0.931 + 2.53 * jnp.sqrt(lam)
    a = -0.059 + 0.02483 * b
    inv_alpha = 1.1239 + 1.1328 / (b - 3.4)
    v_r = 0.9277 - 3.6224 / (b - 2)

    def body(carry):
        i, k_out, accepted, key = carry
        key, sub0, sub1 = random.split(key, 3)
        u = random.uniform(sub0, shape, np.float32).astype(jnp.float64) - 0.5
        v = random.uniform(sub1, shape, np.float32).astype(jnp.float64)
        us = 0.5 - jnp.abs(u)
        k = jnp.floor((2 * a / us + b) * u + lam + 0.43)
        s = jnp.log(v * inv_alpha / (a / (us * us) + b))
        t = -lam + k * log_lam - log_factorial(k)
        accept1 = (us >= 0.07) & (v <= v_r)
        reject = (k < 0) | ((us < 0.013) & (v > us))
        accept = accept1 | (~reject & (s <= t))
        return i + 1, lax.select(accept, k, k_out), accepted | accept, key

    def cond(carry):
        return (~carry[2]).any() & (carry[0] < max_iters)

    k = lax.while_loop(cond, body, (0, jnp.full(shape, -1.0, jnp.float64), jnp.zeros(shape, bool), key))[1]
    return k.astype(dtype)


def _lanes(keys, mean):
    jax, jnp, _, random = _jax()
    if not jnp.issubdtype(keys.dtype, jax.dtypes.prng_key):
        keys = random.wrap_key_data(keys)                # raw uint32 keys, wrapped as jax.random.poisson does
    dtype = np.dtype(np.int64)
    return keys, mean.astype(jnp.float32), dtype, dtype.type(np.iinfo(dtype).max)   # as jax.random.poisson


def poisson_stable(keys, mean):
    """Poisson counts [n] (int64) of lanes (keys [n], mean [n]) that are the same on every backend: jax.random.poisson's
    algorithms (Knuth below a mean of 10, transformed rejection from 10) with the same keys and float32 uniforms, their
    decisions in float64 and log_factorial for lgamma. poisson_chunks(..., stable=True) gives the same draws."""
    jax, jnp, lax, _ = _jax()
    keys, lam, dtype, max_iters = _lanes(keys, mean)
    if lam.shape[0] == 0:
        return jnp.zeros(0, jnp.int64)

    def one(k, m):
        use_knuth = jnp.isnan(m) | (m < 10)
        a = _knuth_stable(k, jnp.where(use_knuth, m, 0.0), (), dtype, max_iters)
        b = _rejection_stable(k, jnp.where(use_knuth, jnp.float32(1e5), m), (), dtype, max_iters)
        return jnp.where(m == 0, 0, jnp.where(use_knuth, a, b)).astype(jnp.int64)
    return jax.vmap(one)(keys, lam)


def poisson_stable_array(key, lam, dtype=np.int64):
    """jax.random.poisson(key, lam, dtype=dtype) (one key, lam of any shape: the same key use and float32 uniforms)
    with poisson_stable()'s float64 decisions, so the counts are the same on every backend."""
    jax, jnp, _, random = _jax()
    if not jnp.issubdtype(jnp.asarray(key).dtype, jax.dtypes.prng_key):
        key = random.wrap_key_data(key)
    dtype = np.dtype(dtype)
    lam = jnp.asarray(lam).astype(jnp.float32)
    max_iters = dtype.type(np.iinfo(dtype).max)
    use_knuth = jnp.isnan(lam) | (lam < 10)
    a = _knuth_stable(key, jnp.where(use_knuth, lam, 0.0), lam.shape, dtype, max_iters)
    b = _rejection_stable(key, jnp.where(use_knuth, jnp.float32(1e5), lam), lam.shape, dtype, max_iters)
    return jnp.where(lam == 0, 0, jnp.where(use_knuth, a, b)).astype(dtype)


def gamma_one():
    """jax.random's per-element gamma sampler (key, alpha, log_space), or None if this JAX has none."""
    return getattr(_private(), "_gamma_one", None)


def poisson_chunks(keys, mean, chunk, stable=False):
    """vmap(random.poisson(k, m, dtype=int64)) over lanes (keys [n], mean [n]), bit for bit, by chunks of `chunk`
    lanes sorted by mean, each chunk running only the algorithm(s) its lanes use (Knuth below 10, rejection above).
    Needs poisson_parts(). stable: poisson_stable()'s draws instead (no JAX private function needed)."""
    jax, jnp, lax, random = _jax()
    knuth, rejection = (_knuth_stable, _rejection_stable) if stable else poisson_parts()
    keys, lam, dtype, max_iters = _lanes(keys, mean)     # jax.random.poisson draws with a float32 mean
    n = lam.shape[0]
    if n == 0:
        return jnp.zeros(0, jnp.int64)
    chunk = min(int(chunk), n)
    nch = -(-n // chunk)
    order = jnp.argsort(jnp.where(jnp.isnan(lam), -1.0, lam), stable=True)
    lane = jnp.arange(nch * chunk)
    src = jnp.where(lane < n, jnp.concatenate([order, jnp.zeros(nch * chunk - n, order.dtype)]), 0)
    ks = keys[src].reshape((nch, chunk) + keys.shape[1:])
    ls = jnp.where(lane < n, lam[src], 0.0).reshape(nch, chunk)       # padding lanes: mean 0, no draw
    zero = jnp.zeros(chunk, jnp.int64)

    def one(args):
        k, m = args
        use_knuth = jnp.isnan(m) | (m < 10)
        a = lax.cond(jnp.any(use_knuth & (m != 0)),
                     lambda: jax.vmap(lambda kk, mm: knuth(kk, mm, (), dtype, max_iters))(k, jnp.where(use_knuth, m, 0.0)),
                     lambda: zero)
        b = lax.cond(jnp.any(~use_knuth),
                     lambda: jax.vmap(lambda kk, mm: rejection(kk, mm, (), dtype, max_iters))(
                         k, jnp.where(use_knuth, jnp.float32(1e5), m)),
                     lambda: zero)
        return jnp.where(m == 0, 0, jnp.where(use_knuth, a, b)).astype(jnp.int64)

    out = lax.map(one, (ks, ls)).reshape(-1)[:n]
    return jnp.zeros(n, jnp.int64).at[order].set(out)


def gamma_kept(lanes, alpha, use, chunk):
    """Per-lane gamma draws gamma_one()(lanes[i], alpha[i]) on the lanes where use [n] is true, 0 elsewhere, in
    alpha's dtype: the values jax.random.gamma gives with those per-element keys, computed only on the kept lanes, in
    chunks of `chunk` lanes (kept lanes first, each group in lane order). lanes: typed keys [n]. Needs gamma_one()."""
    jax, jnp, lax, _ = _jax()
    sampler = gamma_one()
    draw = alpha.dtype
    n = alpha.shape[0]
    if n == 0:
        return jnp.zeros(0, draw)
    u = use.astype(jnp.int64)
    nuse = u.sum()
    at = jnp.where(use, jnp.cumsum(u) - 1, nuse + jnp.cumsum(1 - u) - 1)      # kept lanes first, each group in order
    order = jnp.zeros(n, jnp.int64).at[at].set(jnp.arange(n, dtype=jnp.int64))
    chunk = min(int(chunk), n)
    nch = -(-n // chunk)
    lane = jnp.arange(nch * chunk)
    src = jnp.where(lane < n, jnp.concatenate([order, jnp.zeros(nch * chunk - n, jnp.int64)]), 0)
    kept = (use[src] & (lane < n)).reshape(nch, chunk)
    zero = jnp.zeros(chunk, draw)

    def one(args):
        k, a, m = args
        return lax.cond(jnp.any(m), lambda: jax.vmap(lambda kk, aa: sampler(kk, aa, log_space=False))(k, a),
                        lambda: zero)

    out = lax.map(one, (lanes[src].reshape(nch, chunk), alpha[src].reshape(nch, chunk), kept)).reshape(-1)[:n]
    return jnp.where(use, jnp.zeros(n, draw).at[order].set(out), 0)


# --- keyed counter streams (splitmix64) -----------------------------------------------------------------------------
# A draw is a pure function of (key, stream, counter): the same item gets the same draw in any batch, subset, order or
# padding, on the host and on the device. Keys are uint64 (row_keys from an item's own float64 state, name_salts from
# names); counters place each trailing index at a fixed 20-bit stride, so a draw does not depend on how wide the array
# is. The draw's precision is native: float64 uniforms from 53 bits, float32 uniforms from 24 bits (the default dtype
# is the process's device float, hepsimkernels.precision.FLOAT), so float32 and float64 processes draw different
# streams: a switch between them is a statistically equivalent change, not a bit-identical one. One code for NumPy and
# JAX (xp = numpy or jax.numpy; JAX needs x64, which the first JAX use here turns on): keyed_uniform agrees bit for bit
# in both dtypes; keyed_normal to rounding (the device's log / cos may differ from NumPy's by an ulp).

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
MIX1 = np.uint64(0xBF58476D1CE4E5B9)
MIX2 = np.uint64(0x94D049BB133111EB)
ROW_SEED = np.uint64(0x243F6A8885A308D3)
COUNTER_BITS = 20                      # bits per trailing index of a keyed draw (at most 2**20 per index)


def _xp(xp):
    if xp is None or xp is np:
        return np
    _jax()                             # x64 on: uint64 and float64 on the device
    return xp


def splitmix64(x, xp=None):
    """splitmix64 output for the state x + golden gamma, elementwise on uint64 (wrapping arithmetic). splitmix64(0)
    is the first output of a splitmix64 generator seeded with 0."""
    xp = _xp(xp)
    x = xp.asarray(x, dtype=xp.uint64)
    with np.errstate(over="ignore"):
        x = x + GOLDEN
        x = (x ^ (x >> np.uint64(30))) * MIX1
        x = (x ^ (x >> np.uint64(27))) * MIX2
    return x ^ (x >> np.uint64(31))


def _bits64(c, xp):
    if xp is np:
        return np.ascontiguousarray(np.asarray(c, np.float64)).view(np.uint64)
    from jax import lax
    return lax.bitcast_convert_type(xp.asarray(c, xp.float64), xp.uint64)


def row_keys(cols, seed=ROW_SEED, xp=None):
    """uint64 key per row from its own float64 columns (each 1-D, same length), hashed in order through splitmix64 of
    their bit patterns: the same row gets the same key in any sample or subset of it. Exact duplicate rows share a
    key; a value rounded to float32 elsewhere is another key (on the device, pass float64 columns outside a float32
    precision.jit kernel, which would round them first)."""
    xp = _xp(xp)
    cols = list(cols)
    if not cols:
        raise ValueError("row_keys needs at least one column")
    h = xp.full(xp.asarray(cols[0]).shape, seed, dtype=xp.uint64)
    for c in cols:
        h = splitmix64(h ^ _bits64(c, xp), xp)
    return h


def name_salts(names):
    """uint64 salt per name (first 8 bytes of its SHA-256, little endian): stable when other names are added or
    renumbered. NumPy (host) only."""
    import hashlib
    return np.array([int.from_bytes(hashlib.sha256(str(n).encode()).digest()[:8], "little") for n in names],
                    np.uint64)


def counters(shape, xp=None):
    """uint64 counters of the trailing indices of a keyed draw: index j along axis a at bit 20 (ndim - 1 - a). Each
    axis holds fewer than 2**20 indices, and every index bit must fit in 64 bits (at most 4 axes, the first one then
    below 2**4): otherwise ValueError, never a silent repeat."""
    xp = _xp(xp)
    shape = tuple(int(n) for n in shape)
    for ax, n in enumerate(shape):
        if n > 1 << COUNTER_BITS:
            raise ValueError(f"keyed random numbers: fewer than 2**{COUNTER_BITS} + 1 indices per axis, not {n}")
        if COUNTER_BITS * (len(shape) - 1 - ax) + max(n - 1, 0).bit_length() > 64:
            raise ValueError(f"keyed random numbers: the counters of shape {shape} do not fit in 64 bits")
    ctr = xp.zeros(shape, dtype=xp.uint64)
    for ax, n in enumerate(shape):
        sh = [1] * len(shape)
        sh[ax] = n
        idx = xp.arange(n, dtype=xp.uint64).reshape(sh)
        ctr = ctr | (idx << np.uint64(COUNTER_BITS * (len(shape) - 1 - ax)))
    return ctr


def _float(dtype):
    if dtype is None:
        from .. import precision
        return np.dtype(precision.FLOAT)
    dt = np.dtype(dtype)
    if dt not in (np.float32, np.float64):
        raise ValueError(f"keyed draws are float32 or float64, not {dt}")
    return dt


def keyed_uniform(key, stream, ctr, dtype=None, xp=None):
    """Uniforms in (0, 1) [len(key), *ctr.shape]: element (i, ...) from key[i], the integer stream and the counter.
    key is 1-D; ctr is counters(shape) or any uint64 array of counters. dtype (default: the device float,
    hepsimkernels.precision.FLOAT) sets the native precision: float64 from the top 53 bits, (k + 1/2) 2**-53 (1.0 only
    by rounding, about 2**-53, as the reference implementations); float32 from the top 24 bits, (k + 1/2) 2**-24 in
    float32 (round to nearest), at most the largest float32 below 1. keyed_normal uses the uniform streams 2 stream
    and 2 stream + 1: a caller that draws both kinds from one key picks streams that do not collide."""
    xp = _xp(xp)
    dt = _float(dtype)
    key = xp.asarray(key, dtype=xp.uint64)
    ctr = xp.asarray(ctr, dtype=xp.uint64)
    base = splitmix64(key ^ splitmix64(np.uint64(stream), xp), xp)
    h = splitmix64(base.reshape((-1,) + (1,) * ctr.ndim) ^ splitmix64(ctr, xp)[None], xp)
    if dt == np.float64:
        return ((h >> np.uint64(11)).astype(xp.float64) + 0.5) * 2.0 ** -53
    u = ((h >> np.uint64(40)).astype(xp.float32) + np.float32(0.5)) * np.float32(2.0 ** -24)
    return xp.minimum(u, np.nextafter(np.float32(1), np.float32(0)))


def keyed_normal(key, stream, ctr, dtype=None, xp=None):
    """Standard normals [len(key), *ctr.shape]: Box-Muller, sqrt(-2 log u1) cos(2 pi u2), on keyed_uniform's streams
    2 stream and 2 stream + 1 in the native dtype (default the device float; so keyed_uniform(key, 2 stream) is this
    draw's u1: do not use both from one key)."""
    xp = _xp(xp)
    dt = _float(dtype)
    u1 = keyed_uniform(key, 2 * stream, ctr, dt, xp=xp)
    u2 = keyed_uniform(key, 2 * stream + 1, ctr, dt, xp=xp)
    two, twopi = np.array(-2.0, dt), np.array(2.0 * np.pi, dt)
    return xp.sqrt(two * xp.log(u1)) * xp.cos(twopi * u2)
