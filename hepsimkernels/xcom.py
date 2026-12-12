"""Photon mass attenuation from NIST XCOM data and the uncollided (no-interaction) survival weight. NumPy reference;
the JAX twin is xcom_jax. Energies MeV, lengths mm, densities g/cm3, mu/rho cm2/g.

A Table is the total mass attenuation coefficient (coherent scattering included) on the XCOM energy grid, with the
open energy intervals at absorption edges where the table gives no value (gaps). mu_rho interpolates log-log between
grid nodes, never across a gap and never outside the grid: those energies, and nonfinite ones, give NaN (no clamp, no
extrapolation, no edge smoothing). A gap end gives its node's value, also where the log of an energy at or next to it
rounds to the far side of the node (the interval is checked on the energy grid; the JAX twin decides the same way).
uncollided_weight is exp(-mu/rho * density * path), the probability that a photon crosses the path without any
interaction. It is not scattered or secondary photon transport.

parse_xcom reads a NIST XCOM v3.1 element data file (MDATX3.<ZZZ>, https://physics.nist.gov/PhysRefData/Xcom/
XCOM.tar.gz; NIST data, public). The format follows XCOM.f: atomic number and weight; edge and energy counts; edge
indices (1-based grid positions), labels and energies; then six blocks of the energy count: energies (eV) and the
coherent, incoherent, photoelectric, nuclear-pair and electron-pair cross sections (barns/atom). Trailing subshell
data are not read. An edge at grid position k leaves the open interval (E[k-1], E[k]) unsupported (1-based), with the
lower node the value below the edge and the upper node the value above it. Grids must increase strictly, except that
an edge energy may be listed twice (E[k-1] == E[k], values below and above the edge): a gap of zero width, where
mu_rho at the edge energy itself is the value above the edge.

write_csv / read_csv keep a table as a two-column CSV (energy_mev, mu_rho_cm2_g) with comment lines; read_csv takes
the gaps from a "# gaps_mev:" comment, or from its argument for files written without one.
"""
from pathlib import Path
from typing import NamedTuple

import numpy as np

AVOGADRO_E24 = 0.60221367       # N_A / 1e24, as XCOM: barns/atom * AVOGADRO_E24 / A(g/mol) = cm2/g
_GAPS = "# gaps_mev:"


class Table(NamedTuple):
    """energy (MeV) and mu_rho (cm2/g) as float64 arrays on an increasing grid (an edge energy may appear twice, as a
    zero-width gap); gaps (k, 2) open intervals."""
    energy: np.ndarray
    mu_rho: np.ndarray
    gaps: np.ndarray


def table(energy, mu_rho, gaps=()):
    """Checked Table: equal-length 1D finite arrays, energies strictly increasing and positive, mu_rho positive,
    gaps (lo, hi) with lo < hi. An energy may appear twice in a row (an absorption edge listed below and above) when
    (energy, energy) is one of the gaps; a zero-width gap must sit on such a repeated energy."""
    e, m = np.asarray(energy, dtype=float), np.asarray(mu_rho, dtype=float)
    g = np.asarray(gaps, dtype=float).reshape(-1, 2)
    if e.ndim != 1 or e.shape != m.shape or e.size < 2:
        raise ValueError("energy and mu_rho must be 1D arrays of the same length (at least 2)")
    if not (np.all(np.isfinite(e)) and np.all(np.isfinite(m)) and np.all(e > 0) and np.all(m > 0)):
        raise ValueError("energies and attenuation coefficients must be finite and positive")
    step = np.diff(e)
    repeated = e[1:][step == 0]
    edges = g[g[:, 0] == g[:, 1], 0]
    if (np.any(step < 0) or np.any((step[:-1] == 0) & (step[1:] == 0))
            or not np.all(np.isin(repeated, edges))):
        raise ValueError("energies must increase strictly (an edge energy may be listed twice, as a zero-width gap)")
    if not (np.all(np.isfinite(g)) and np.all(g[:, 0] <= g[:, 1]) and np.all(np.isin(edges, repeated))):
        raise ValueError("gaps must be finite (lo, hi) pairs with lo < hi, or lo == hi at a repeated edge energy")
    return Table(e, m, g)


def _gap_intervals(energy, gaps):
    """Ascending int64 indices g of the grid intervals [energy[g], energy[g + 1]] that are gaps: a gap whose ends are
    those two consecutive nodes (every gap of a parse_xcom table; zero width at a repeated edge energy)."""
    energy = np.asarray(energy, dtype=float)
    found = set()
    for lo, hi in np.asarray(gaps, dtype=float).reshape(-1, 2):
        found.update(np.flatnonzero((energy[:-1] == lo) & (energy[1:] == hi)).tolist())
    return np.array(sorted(found), dtype=np.int64)


def _gap_end_nodes(ns, grid, log_grid, log_mu, gap_index, energy, log_energy):
    """(mask, log node value) for energies at a gap end, shared by mu_rho and its JAX twin (ns: numpy or jax.numpy;
    arrays in the compute dtype; energy finite and on the grid). The log-log interpolation picks its interval on
    log_energy (searchsorted side right, as np.interp and jnp.interp do), which can round to the far side of a gap
    end's node. A lane is masked when, for a gap interval g, g lies between that interval and the one picked on the
    energy grid (both included): an energy equal to the lower end (picked on the energy grid as g itself), or an
    energy at or next to a gap end whose log fell across the node. Its value is the node at that end, the lower one
    (log_mu[g]) below grid[g + 1] and the upper one at or above it, so a lane the interpolation already places
    exactly on the node gets the same value, and a repeated edge energy gives the value above the edge either way."""
    top = grid.shape[-1] - 1
    j_energy = ns.asarray(ns.clip(ns.searchsorted(grid, energy, side="right"), 1, top) - 1)
    j_log = ns.asarray(ns.clip(ns.searchsorted(log_grid, log_energy, side="right"), 1, top) - 1)
    low = ns.minimum(j_energy, j_log)[..., None]
    high = ns.maximum(j_energy, j_log)[..., None]
    hit = (low <= gap_index) & (gap_index <= high)
    g = gap_index[ns.argmax(hit, axis=-1)]
    node = ns.where(energy < grid[g + 1], log_mu[g], log_mu[g + 1])
    return ns.any(hit, axis=-1), node


def supported(tab, energy):
    """True where mu_rho has a value: finite energy on the grid and outside every gap (gap ends are supported)."""
    energy = np.asarray(energy, dtype=float)
    grid = tab.energy
    ok = np.isfinite(energy) & (energy >= grid[0]) & (energy <= grid[-1])
    for lo, hi in tab.gaps:
        ok &= ~((energy > lo) & (energy < hi))
    return ok


def mu_rho(tab, energy):
    """Total mass attenuation coefficient (cm2/g) at energy (MeV), log-log interpolated; NaN where unsupported.
    Returns an ndarray of the input's shape (zero-dimensional for a scalar); inputs are cast to float64."""
    energy = np.asarray(energy, dtype=float)
    grid, mu = tab.energy, tab.mu_rho
    ok = supported(tab, energy)
    safe = np.where(ok, energy, grid[0])
    log_energy, log_grid, log_mu = np.log(safe), np.log(grid), np.log(mu)
    log_value = np.interp(log_energy, log_grid, log_mu)
    gap_index = _gap_intervals(grid, tab.gaps)
    if gap_index.size:
        at_end, node = _gap_end_nodes(np, grid, log_grid, log_mu, gap_index, safe, log_energy)
        log_value = np.where(at_end, node, log_value)
    return np.where(ok, np.exp(log_value), np.nan)


def uncollided_weight(tab, energy, distance_mm, density_g_cm3):
    """{'weight', 'supported'} broadcast over the inputs: weight = exp(-mu_rho(energy) * density * distance / 10).
    Finite nonnegative lengths and densities are valid (zero gives exactly 1); invalid inputs or unsupported energies
    give weight NaN and supported False, even at zero path length."""
    mu, distance, density = np.broadcast_arrays(mu_rho(tab, energy), np.asarray(distance_mm, dtype=float),
                                                np.asarray(density_g_cm3, dtype=float))
    ok = (np.isfinite(mu) & np.isfinite(distance) & (distance >= 0) & np.isfinite(density) & (density >= 0))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        optical_depth = np.where((distance == 0) | (density == 0), 0.0, mu * density * (distance / 10.0))
        weight = np.exp(-optical_depth)
    return {"weight": np.where(ok, weight, np.nan), "supported": ok}


def parse_xcom(path):
    """Read an XCOM element data file: dict(z, atomic_weight, energy_ev, channels (5, n) barns/atom, edges [(label,
    index, energy_ev)], table: the Table of the summed cross sections in MeV and cm2/g). Raises ValueError for a
    malformed or incomplete file."""
    tokens = Path(path).read_bytes().decode("ascii").split()
    try:
        z, atomic_weight = int(tokens[0]), float(tokens[1])
        nedge, count = int(tokens[2]), int(tokens[3])
        if nedge < 0 or count < 2:
            raise ValueError
        index = [int(t) for t in tokens[4:4 + nedge]]
        labels = tokens[4 + nedge:4 + 2 * nedge]
        edge_ev = [float(t) for t in tokens[4 + 2 * nedge:4 + 3 * nedge]]
    except (IndexError, ValueError):
        raise ValueError(f"{path}: malformed XCOM header") from None
    start = 4 + 3 * nedge
    if len(labels) != nedge or len(edge_ev) != nedge or len(tokens) < start + 6 * count:
        raise ValueError(f"{path}: incomplete XCOM energy/cross-section blocks")
    try:
        blocks = np.asarray(tokens[start:start + 6 * count], dtype=float).reshape(6, count)
    except ValueError:
        raise ValueError(f"{path}: non-numeric XCOM energy/cross-section blocks") from None
    energy_ev, channels = blocks[0], blocks[1:]
    step = np.diff(energy_ev)
    repeated = set((np.flatnonzero(step == 0) + 2).tolist())   # 1-based position of a repeated energy's second copy
    if (z < 1 or not np.isfinite(atomic_weight) or atomic_weight <= 0 or not np.all(np.isfinite(blocks))
            or np.any(channels < 0) or np.any(energy_ev <= 0) or np.any(step < 0) or not repeated <= set(index)):
        raise ValueError(f"{path}: invalid XCOM energies or cross sections")
    gaps = []
    for k, e in zip(index, edge_ev):
        if not 2 <= k <= count or energy_ev[k - 1] != e:
            raise ValueError(f"{path}: edge at grid position {k} does not match its energy {e} eV")
        gaps.append((energy_ev[k - 2] / 1e6, energy_ev[k - 1] / 1e6))
    mu = channels.sum(axis=0) * (AVOGADRO_E24 / atomic_weight)
    if np.any(mu <= 0):
        raise ValueError(f"{path}: total cross sections must be positive")
    return dict(z=z, atomic_weight=atomic_weight, energy_ev=energy_ev, channels=channels,
                edges=list(zip(labels, index, edge_ev)), table=table(energy_ev / 1e6, mu, gaps))


def csv_lines(tab, header=None):
    """CSV text lines of a table: header comment lines (default: the column names and the gaps), then
    "energy_mev,mu_rho_cm2_g" rows with 12 and 15 significant digits."""
    if header is None:
        header = [_GAPS + " " + "; ".join(f"{lo:.12g} {hi:.12g}" for lo, hi in tab.gaps),
                  "# energy_mev,mu_rho_cm2_g"]
    return list(header) + [f"{e:.12g},{m:.15g}" for e, m in zip(tab.energy, tab.mu_rho)]


def write_csv(tab, out, header=None):
    """Write csv_lines(tab, header) to out (deterministic bytes; parent directories created)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(csv_lines(tab, header)) + "\n", encoding="ascii")


def read_csv(path, gaps=None):
    """Table of a CSV written by write_csv: gaps from its "# gaps_mev:" line, else from the argument (default none)."""
    path = Path(path)
    energy, mu = np.loadtxt(path, delimiter=",", comments="#", unpack=True)
    if gaps is None:
        gaps = []
        for line in path.read_text(encoding="ascii").splitlines():
            if line.startswith(_GAPS):
                gaps = [tuple(float(v) for v in pair.split()) for pair in line[len(_GAPS):].split(";") if pair.strip()]
    return table(energy, mu, gaps)
