"""Variance reduction for a muon's hard secondaries: process-copy splitting, forced interactions, family weights.
NumPy reference (float64, one muon at a time); device twin in variance_reduction_jax.

A muon is carried along a path of straight segments (material, region name, length); its hard interactions above the
secondary cut (muIoni deltas, muBrems photons, muPairProd pairs; musecondaries, Geant4 11.3.2) and its decay in flight
make the secondaries a simulation transports further. Three schemes give the same expectation of every quantity
carried by the secondaries; they differ in variance and in how many family events they write:

* ``analog``: every interaction made once, at weight 1; decays analog.
* ``split`` (a process copier): an interaction in a region with `Copies` N is sampled N times; each secondary is kept
  at 1/N, except one above the entry's max_energy, kept only from the last sample at weight 1; the muon continues with
  the last sample. Decays follow two streams: ``main`` drops the events whose muon decays in flight before the decay
  window; ``forced_decay`` forces the decay within the window (stream weight 1 - exp(-window / tau),
  `forced_decay_weight`) and copies it `decay_copies` times (same max_energy rule).
* ``forced``: in each crossing of a forced region, one interaction per process is forced at weight Lambda = integral
  of the rate along the crossing (the expected number of interactions), at a point drawn from the rate along it
  (weighted reservoir over the steps, uniform within the step); the analog interactions there still change the muon
  (their loss and direction) but their secondaries are dropped. Decays as in ``split``.

Every copied (split) or forced secondary starts a family: itself and its descendants, written with the rest of the
event at the secondary's weight; the stripped event (the event without the families' members) is written at 1 - the
sum of the event's family weights (two families never share an event). `families` builds that table;
`momentum_copies` copies the particles that enter a stage inside a momentum window (each N times at 1/N, unless an
event has too many of them).

The muon's continuous loss is the restricted ionisation below the cut (eloss) plus the mean radiative loss below the
cut (brems and pairs); with ``fluct`` the ionisation part is fluctuated (Urban). Photonuclear interactions
(`photonuclear`): ``library`` (default, as Geant4's G4MuonNuclearProcess) makes them discrete at Geant4's rate
(munuclear), the muon losing eps, with their e+-/gamma above the cut from the Geant4 library, at weight 1 in every
scheme (the copier splits only muIoni, muBrems, muPairProd and Decay); ``mean_loss`` adds the whole photonuclear loss
to the continuous loss and makes no secondaries. `pair_xs` picks the muPairProd rate: Geant4's lambda table
(``table``, default) or the model's cross section (``model``). The muon's direction is not deflected (no multiple
scattering, no recoil): this reference checks the schemes, a transport adds the rest.

Every experiment choice is an argument: the regions and their copies, the secondary cut, the decay window and copies,
the family-event stride. Units: MeV, mm, ns.
"""
from dataclasses import dataclass, field

import numpy as np

from . import eloss as E
from . import munuclear as N
from . import muradiative as R
from . import musecondaries as S

C_MM_NS = 299.792458
MMU = S.MMU
ME = S.ME
TAU_MU_NS = S.TAU_MU_NS
PROCESSES = ("muIoni", "muBrems", "muPairProd")   # Geant4 process names, process codes 0, 1, 2
DECAY = "Decay"
NUCLEAR = "muonNuclear"
SCHEMES = ("analog", "split", "forced")
STREAMS = ("analog", "main", "forced_decay")
PHOTONUCLEAR = ("library", "mean_loss")
PAIR_XS = S.PAIR_XS
T_STOP = 1.0                      # MeV: below this the muon is stopped (decays at rest are not followed)


@dataclass(frozen=True)
class Copies:
    """One process-copier entry: factor N (1: made once) and max_energy [MeV] (0: no limit)."""
    factor: int = 1
    max_energy: float = 0.0


def forced_decay_weight(window, tau=TAU_MU_NS):
    """Stream weight of a decay forced within `window` of proper time: 1 - exp(-window / tau)."""
    return float(-np.expm1(-window / tau))      # as musecondaries.proper_time_before, run_muon's stream weight


@dataclass
class Path:
    """Straight segments: mat [n] (index into the materials list), region [n] (region names), length [n] mm,
    x0 [n, 3] start points, u [n, 3] unit directions."""
    mat: np.ndarray
    region: list
    length: np.ndarray
    x0: np.ndarray
    u: np.ndarray

    @classmethod
    def line(cls, layers, start=(0.0, 0.0, 0.0), u=(0.0, 0.0, 1.0)):
        """A straight path through consecutive layers [(mat index, region, length), ...]."""
        u = np.asarray(u, float) / np.linalg.norm(u)
        x, xs = np.asarray(start, float), []
        for _, _, length in layers:
            xs.append(x.copy())
            x = x + length * u
        return cls(np.array([m for m, _, _ in layers], int), [r for _, r, _ in layers],
                   np.array([length for _, _, length in layers], float), np.array(xs), np.tile(u, (len(layers), 1)))


@dataclass
class Result:
    """One muon: secondaries (dict of arrays: pdg, ke, dir [k, 3], pos [k, 3], tau, weight, forced, process,
    region), keep (False: the main stream drops the event), stream_weight, tkin_end, decayed."""
    sec: dict
    keep: bool = True
    stream_weight: float = 1.0
    tkin_end: float = 0.0
    decayed: bool = False
    n_steps: int = 0
    extra: dict = field(default_factory=dict)


# --- continuous loss and rates --------------------------------------------------------------------------------------

TK = np.geomspace(1.0, 1e8, 321)   # kinetic-energy nodes of the radiative-loss table (linear in ln T)

_RAD = {}


def _material_key(mat):
    """Cache key of a material by content (two materials of one name but different density or composition differ)."""
    return (mat.name, mat.rho, mat.I_eV, tuple(sorted(mat.fractions.items())), mat.sternheimer, mat.state)


def rad_restricted(mat, cut, nuclear=True):
    """[TK.size] mean radiative loss per mm below the cut (brems, pairs), plus the whole photonuclear loss if
    `nuclear`, at the nodes TK (cached per material, cut and switch)."""
    key = (_material_key(mat), float(cut), bool(nuclear))
    if key in _RAD:
        return _RAD[key]
    out = np.zeros(TK.size)
    for i, tk in enumerate(TK):
        e = tk + MMU
        lv = np.linspace(np.log(1e-9), 0.0, 400)
        v = np.exp(lv)
        f = np.zeros(v.size)
        below = v * e <= cut
        f[below] = R.dsigma_dv_per_mm(mat, e, v[below], processes=("brems", "pair"))
        if nuclear:
            f = f + R.dsigma_dv_per_mm(mat, e, v, processes=("nuclear",))
        g = e * v * v * f
        out[i] = np.sum(0.5 * (g[1:] + g[:-1]) * np.diff(lv))
    _RAD[key] = out
    return out


def continuous_dedx(mat, tkin, cut, nuclear=True):
    """Mean continuous loss [MeV/mm] below the secondary cut (ionisation, radiative; with `nuclear` the whole
    photonuclear loss) for kinetic energies tkin."""
    tkin = np.asarray(tkin, float)
    p = np.sqrt(tkin * (tkin + 2 * MMU))
    ion = E.dedx_restricted(mat, p, cut)
    rad = np.interp(np.log(tkin), np.log(TK), rad_restricted(mat, float(cut), nuclear))
    return ion + rad


def rates(mat, tkin, cut, pair_xs="table"):
    """[3] interactions above the cut per mm: muIoni, muBrems, muPairProd (pair_xs: musecondaries.pair_rate_per_mm)."""
    if pair_xs not in PAIR_XS:
        raise ValueError(f"pair_xs must be one of {PAIR_XS}")
    t = np.array([tkin], float)
    return np.array([S.delta_rate_per_mm(mat, t, cut)[0], S.brems_rate_per_mm(mat, t, cut)[0],
                     S.pair_rate_per_mm(mat, t, cut, xs=pair_xs)[0]])


def nuclear(rng, mat, tkin, u, cut, charge=-1, lib=None):
    """One muonNuclear interaction (munuclear, the library's hadronic vertex): (eps, pdg [k], ke [k], dir [k, 3]) for
    its e+-/gamma above the kinetic-energy cut."""
    lib = N.library() if lib is None else lib
    ns = N.sample_nuclear(rng, mat, np.array([float(tkin)]), np.asarray(u, float)[None, :], cut=lib.pmin, lib=lib,
                          mu_pdg=13 if charge < 0 else -13)
    m = np.where(ns.pdg == 22, 0.0, ME)
    ke = ns.energy - m
    k = ke > cut
    pm = np.linalg.norm(ns.p[k], axis=1)
    return float(ns.eps[0]), ns.pdg[k], ke[k], ns.p[k] / pm[:, None]


# --- one interaction, n samples -------------------------------------------------------------------------------------

def draw(rng, mat, proc, tkin, u, n, cut):
    """n independent samples of one interaction of a muon (kinetic energy tkin, direction u): (pdg [n, k], ke [n, k],
    dir [n, k, 3], transfer [n]) with k = 1 (delta, photon) or 2 (e-, e+)."""
    tk = np.full(n, float(tkin))
    U = np.tile(np.asarray(u, float), (n, 1))
    if proc == 0:
        t, c = S.sample_delta(rng, tk, cut)
        d = S.direction(c, 2 * np.pi * rng.random(n), U)
        return np.full((n, 1), 11), t[:, None], d[:, None, :], t
    if proc == 1:
        g, c, _ = S.sample_brems(rng, mat, tk, cut)
        d = S.direction(c, 2 * np.pi * rng.random(n), U)
        return np.full((n, 1), 22), g[:, None], d[:, None, :], g
    p = S.sample_pair(rng, mat, tk, cut)
    dm = S.direction(p["cos_minus"], p["phi"], U)
    dp = S.direction(p["cos_plus"], p["phi"] + np.pi, U)
    ke = np.stack([p["ke_minus"], p["ke_plus"]], -1)
    return (np.tile([11, -11], (n, 1)), ke, np.stack([dm, dp], 1), ke.sum(-1) + 2 * ME)


def copies_of(pdg, ke, dirs, copies):
    """The process copier on n = copies.factor samples ke [n, k] (pdg, dirs unused, kept for the call shape): rows
    kept as (sample index, particle index, weight, forced)."""
    n, k = ke.shape
    rows = []
    for i in range(n):
        last = i == n - 1
        for j in range(k):
            if ke[i, j] <= 0:
                continue
            hard = copies.max_energy > 0 and ke[i, j] > copies.max_energy
            if n == 1:
                rows.append((i, j, 1.0, False))
            elif hard:
                if last:
                    rows.append((i, j, 1.0, False))
            else:
                rows.append((i, j, 1.0 / n, True))
    return rows


class _Out:
    def __init__(self):
        self.cols = {k: [] for k in ("pdg", "ke", "dir", "pos", "tau", "weight", "forced", "process", "region")}

    def add(self, pdg, ke, d, pos, tau, w, forced, proc, region):
        for k, v in zip(self.cols, (pdg, ke, d, pos, tau, w, forced, proc, region)):
            self.cols[k].append(v)

    def table(self):
        c = self.cols
        return dict(pdg=np.array(c["pdg"], int), ke=np.array(c["ke"], float),
                    dir=np.array(c["dir"], float).reshape(-1, 3), pos=np.array(c["pos"], float).reshape(-1, 3),
                    tau=np.array(c["tau"], float), weight=np.array(c["weight"], float),
                    forced=np.array(c["forced"], bool), process=np.array(c["process"], object),
                    region=np.array(c["region"], object))


def run_muon(rng, mats, path, tkin0, *, cut, charge=-1, scheme="analog", stream="analog", copies=None,
             forced_regions=None, decay_window=0.0, decay_copies=None, tau_mu=TAU_MU_NS, step_max=10.0,
             frac_max=0.02, fluct=False, decays=True, photonuclear="library", nuc_lib=None, pair_xs="table",
             t_stop=T_STOP):
    """Carry one muon along `path` (materials `mats`, kinetic energy tkin0) and return its `Result`.

    cut: secondary kinetic-energy cut [MeV]; copies: {region: Copies} for ``split`` (default: none copied);
    forced_regions: the regions where ``forced`` forces (default: the keys of copies); decay_window: proper time [ns]
    within which the ``forced_decay`` stream forces the decay and before which the ``main`` stream drops the event;
    decay_copies: Copies of a decay in the ``forced_decay`` stream (default Copies(): made once); tau_mu: the muon
    lifetime; t_stop [MeV]: below this kinetic energy the muon is stopped (decays at rest are not followed);
    step_max [mm], frac_max: step limits (length, fraction of the kinetic energy lost); photonuclear, pair_xs: the
    switches of the module docstring (nuc_lib: a munuclear library, default munuclear.library()).

    The two decay streams assume the muon does not leave the simulated path before its decay time: a muon that leaves
    undecayed keeps its other (non-decay) secondaries in both the ``main`` event and, at the stream weight, the
    ``forced_decay`` event, so adding the two streams counts those secondaries twice."""
    if scheme not in SCHEMES or stream not in STREAMS:
        raise ValueError(f"scheme {scheme!r} / stream {stream!r}")
    if photonuclear not in PHOTONUCLEAR or pair_xs not in PAIR_XS:
        raise ValueError(f"photonuclear {photonuclear!r} / pair_xs {pair_xs!r}")
    discrete_nuc = photonuclear == "library"
    if discrete_nuc and nuc_lib is None:
        nuc_lib = N.library()
    copies = {} if copies is None else copies
    forced_regions = set(copies) if forced_regions is None else set(forced_regions)
    if decay_copies is None:
        decay_copies = Copies()
    out = _Out()
    tkin = float(tkin0)
    tau = 0.0
    keep, sw = True, 1.0
    # decay proper time
    if not decays:
        tau_d = np.inf
    elif stream == "forced_decay":
        t, sw = S.proper_time_before(rng, 1, decay_window, tau_mu)
        tau_d = float(t[0])
    else:
        tau_d = float(rng.exponential(tau_mu))
    decayed = False
    nsteps = 0
    n_nuc = 0
    # forced-scheme reservoirs: per process (Lambda, chosen state) of the current crossing
    res = None

    def flush(res):
        if res is None:
            return
        for p in range(3):
            lam, st = res["lam"][p], res["state"][p]
            if lam <= 0 or st is None:
                continue
            m, tk_, u_, xa, h, ta, reg = st
            s = rng.random() * h
            pdg, ke, d, _ = draw(rng, mats[m], p, tk_, u_, 1, cut)
            for j in range(ke.shape[1]):
                if ke[0, j] > 0:
                    out.add(pdg[0, j], ke[0, j], d[0, j], xa + s * u_, ta, lam, True, PROCESSES[p], reg)

    for iseg in range(len(path.length)):
        m, reg = int(path.mat[iseg]), path.region[iseg]
        mat = mats[m]
        u = path.u[iseg]
        forced_here = scheme == "forced" and reg in forced_regions
        if res is not None and res["region"] != reg:
            flush(res)
            res = None
        if forced_here and res is None:
            res = dict(region=reg, lam=np.zeros(3), state=[None, None, None])
        rule = copies.get(reg, Copies()) if scheme == "split" else Copies()
        s0, L = 0.0, float(path.length[iseg])
        while s0 < L and tkin > t_stop and not decayed:
            dedx = float(continuous_dedx(mat, tkin, cut, not discrete_nuc))
            h = min(step_max, L - s0, frac_max * tkin / max(dedx, 1e-30))
            p_mag = np.sqrt(tkin * (tkin + 2 * MMU))
            dtau = h * MMU / (p_mag * C_MM_NS)
            xa = path.x0[iseg] + s0 * u
            if tau + dtau >= tau_d:                       # decays in this step
                f = (tau_d - tau) / dtau
                s_dec = f * h
                tkin_d = max(tkin - dedx * s_dec, 0.0)
                if stream == "main" and tau_d < decay_window:
                    keep = False
                pm = np.sqrt(tkin_d * (tkin_d + 2 * MMU)) * u
                dc = decay_copies if stream == "forced_decay" else Copies()   # copied in the decay stream only
                nd = max(dc.factor, 1)
                ke, pl = S.sample_decay(rng, np.tile(pm, (nd, 1)))
                pdg_e = 11 if charge < 0 else -11
                for i, j, w, forced in copies_of(np.full((nd, 1), pdg_e), ke[:, None],
                                                 (pl / np.linalg.norm(pl, axis=1)[:, None])[:, None, :], dc):
                    out.add(pdg_e, ke[i], pl[i] / np.linalg.norm(pl[i]), xa + s_dec * u, tau_d, w, forced, DECAY,
                            reg)
                decayed = True
                tkin = tkin_d
                tau = tau_d
                break
            lam = rates(mat, tkin, cut, pair_xs) * h
            if forced_here:
                for p in range(3):
                    if lam[p] > 0:
                        res["lam"][p] += lam[p]
                        if rng.random() * res["lam"][p] < lam[p]:
                            res["state"][p] = (m, tkin, u.copy(), xa, h, tau, reg)
            k = rng.poisson(lam)
            transfer = 0.0
            for p in range(3):
                for _ in range(k[p]):
                    s = rng.random() * h
                    n = rule.factor if scheme == "split" else 1
                    pdg, ke, d, tr = draw(rng, mat, p, tkin, u, n, cut)
                    transfer += tr[-1]
                    if forced_here:
                        continue
                    for i, j, w, forced in copies_of(pdg, ke, d, Copies(n, rule.max_energy)):
                        out.add(pdg[i, j], ke[i, j], d[i, j], xa + s * u, tau, w, forced, PROCESSES[p], reg)
            if discrete_nuc:
                for _ in range(rng.poisson(float(N.nuclear_rate_per_mm(mat, np.array([tkin]))[0]) * h)):
                    s = rng.random() * h
                    eps, pdg, ke, d = nuclear(rng, mat, tkin, u, cut, charge, nuc_lib)
                    transfer += eps
                    n_nuc += 1
                    for j in range(ke.size):
                        out.add(pdg[j], ke[j], d[j], xa + s * u, tau, 1.0, False, NUCLEAR, reg)
            dE = dedx * h
            if fluct:
                dE = float(E.sample_loss(rng, mat, np.array([p_mag]), np.array([h]), cut)[0])
                dE += (dedx - float(E.dedx_restricted(mat, np.array([p_mag]), cut)[0])) * h
            tkin = max(tkin - dE - transfer, 0.0)
            tau += dtau
            s0 += h
            nsteps += 1
        if decayed or tkin <= t_stop:
            break
    flush(res)
    if stream == "forced_decay" and not decayed and tkin <= t_stop:
        keep = False                                      # it would decay at rest: not a decay in flight
    return Result(out.table(), keep=keep, stream_weight=float(sw), tkin_end=tkin, decayed=decayed, n_steps=nsteps,
                  extra={"n_nuclear": n_nuc})


def families(results, scheme, stream="main", *, stride, run=1, subrun=0, first_event=1):
    """Family splitting of per-muon results: (events, rows). events: dict of arrays ev, run,
    subrun, n, j, weight, scheme, stream, with event number ev = n * stride + j (j = 0: the stripped event at
    stream_weight * (1 - sum of family weights)); rows: the secondaries with their n and j (j = 0: part of the stripped
    content, written into every event of n). Events the main stream drops are left out."""
    ev, nn, jj, ww = [], [], [], []
    rows = {k: [] for k in ("n", "j")}
    for i, r in enumerate(results):
        n = first_event + i
        f = r.sec["forced"]
        nf = int(f.sum())
        if nf >= stride:
            raise ValueError(f"event {n}: {nf} families, at most {stride - 1}")
        j = np.zeros(f.size, int)
        j[f] = np.arange(1, nf + 1)
        rows["n"].append(np.full(f.size, n))
        rows["j"].append(j)
        if not r.keep:
            continue
        wf = r.sec["weight"][f]
        ev.append(n * stride + np.arange(nf + 1))
        nn.append(np.full(nf + 1, n))
        jj.append(np.arange(nf + 1))
        ww.append(r.stream_weight * np.concatenate([[1.0 - wf.sum()], wf]))
    cat = lambda a, dt: np.concatenate(a).astype(dt) if a else np.zeros(0, dt)
    events = dict(ev=cat(ev, np.int64), run=np.full(sum(len(a) for a in ev), run), subrun=np.full(sum(len(a) for a in ev),
                  subrun), n=cat(nn, np.int64), j=cat(jj, np.int64), weight=cat(ww, float))
    events["scheme"] = np.full(events["ev"].size, scheme, object)
    events["stream"] = np.full(events["ev"].size, stream, object)
    return events, {k: cat(v, np.int64) for k, v in rows.items()}


def momentum_copies(pdg, p, *, pdgs, p_min, p_max, copies, max_copied):
    """A momentum-window copier on one event's entering particles (pdg [k], momentum magnitude p [k] MeV/c):
    (copies [k], weight [k]): particles of `pdgs` with p_min < p <= p_max enter `copies` times at
    1/copies unless the event has more than max_copied of them; the rest once at 1."""
    pdg, p = np.asarray(pdg), np.asarray(p, float)
    cand = np.isin(pdg, pdgs) & (p > p_min) & (p <= p_max)
    if cand.sum() > max_copied:
        cand[:] = False
    n = np.where(cand, copies, 1)
    return n, 1.0 / n
