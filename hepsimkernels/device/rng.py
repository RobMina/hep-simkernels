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

JAX is imported on first use (ReplayRandom and RecordRandom need none), and then x64 is turned on (64-bit keys and
indices: the precision contract keeps x64 on in both modes).
"""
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


def poisson_parts():
    """jax.random's per-algorithm Poisson samplers (knuth, rejection), each (key, lam, shape, dtype, max_iters), or
    None if this JAX has no such private functions."""
    jr = _private()
    knuth, rejection = getattr(jr, "_poisson_knuth", None), getattr(jr, "_poisson_rejection", None)
    return None if knuth is None or rejection is None else (knuth, rejection)


def gamma_one():
    """jax.random's per-element gamma sampler (key, alpha, log_space), or None if this JAX has none."""
    return getattr(_private(), "_gamma_one", None)


def poisson_chunks(keys, mean, chunk):
    """vmap(random.poisson(k, m, dtype=int64)) over lanes (keys [n], mean [n]), bit for bit, by chunks of `chunk`
    lanes sorted by mean, each chunk running only the algorithm(s) its lanes use (Knuth below 10, rejection above).
    Needs poisson_parts()."""
    jax, jnp, lax, random = _jax()
    knuth, rejection = poisson_parts()
    if not jnp.issubdtype(keys.dtype, jax.dtypes.prng_key):
        keys = random.wrap_key_data(keys)                # raw uint32 keys, wrapped as jax.random.poisson does
    dtype = np.dtype(np.int64)
    max_iters = dtype.type(np.iinfo(dtype).max)          # as jax.random.poisson
    lam = mean.astype(jnp.float32)                       # jax.random.poisson draws with a float32 mean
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
