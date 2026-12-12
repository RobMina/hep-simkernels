"""Exact analytic CSG navigation of GDML solids (NumPy reference; the device twin is csg_jax).

A Navigator holds transport envelopes (closed solids that bound the transport domain) and material solids placed in
them. ``inside`` is membership in the union of the envelopes (material inside an envelope is inside: it is a
transport-domain mask, not a free-space test). ``safety`` is the radius of a ball contained in at least one tube or
torus envelope. ``columns`` returns exact straight-chord lengths per material: every chord is split at every surface
root of the solid (planes, cylinders, phi planes) and each open interval is classified by its midpoint, so thin
absorbers count in full. Lengths are on straight chords, not curved paths, and are not ordered interactions.

Supported solids: tubes (with phi sectors), constant-radius cones, boxes, unscaled xtru, and their booleans
(subtraction, intersection, union, with placed first and second constituents); tori as envelopes only. Lengths are
mm; angles deg/degree or rad/radian, and an angle needs its unit written out (Geant4 reads a missing unit as rad,
other hepsimkernels readers as deg, so a missing one is refused). Placements by reference, scaled placements,
assemblies and file placements under an envelope are refused; outside the envelopes they are not read. Material
siblings are assumed disjoint and nested material daughters are rejected; a face shared by two siblings belongs to
both (a chord lying exactly in it is counted in each). Void materials are matched by case-insensitive substring
(``void``; pass exact names for a geometry where a substring would catch a real material).

``read_gdml(path, envelopes)`` selects the named envelope volumes of a GDML file and every non-void material volume
placed under them, and reads the materials they use (GDMLMaterial: composition, density and mean excitation from the
GDML, with Z and A from its isotopes). The envelope names and any check on them (how many, which ones) belong to the
experiment that calls it.
"""
from dataclasses import dataclass, field
from functools import cached_property
import xml.etree.ElementTree as ET

import numpy as np

from .materials import Material, N_A
from .world import _rot, _strip, signed_local

BOOLEANS = ("subtraction", "intersection", "union")
VOID_MATERIALS = ("vacuum", "galactic", "air")   # material-name substrings (case-insensitive) that carry no column
FULL_PHI = 2 * np.pi - 1e-12                       # a phi width at or above this is a full turn


@dataclass(frozen=True)
class GDMLMaterial(Material):
    """Material with its own isotope-derived Z, A per element (``elements``: key -> (Z, A)); no global table edits.

    ``x0_mm`` is the Dahl/PDG mixture law of ``eloss.radiation_length_mm`` evaluated on this composition's own Z and A
    (the GDML isotopes, which need not match the ``materials.ELEMENTS`` table and may name elements it lacks). It is
    not the eloss function: that reads Z, A from ``ELEMENT_ZA`` and sums 1/X0 in another order, so it differs in the
    last bits even where the tables agree. Callers that need Geant4-faithful X0 of a GDML material use this one."""
    elements: dict = field(default_factory=dict)

    @cached_property
    def zeff(self):
        return sum(w * self.elements[e][0] for e, w in self.fractions.items())

    @cached_property
    def electron_density_per_mm3(self):
        return self.rho * N_A * 1e-3 * sum(
            w * self.elements[e][0] / self.elements[e][1] for e, w in self.fractions.items())

    @cached_property
    def x0_mm(self):
        """Radiation length [mm] by the Dahl/PDG mixture law on the complete GDML composition."""
        inv = 0.0
        light = {1: (5.31, 6.144), 2: (4.79, 5.621), 3: (4.74, 5.805), 4: (4.71, 5.924)}
        for e, w in self.fractions.items():
            z, a = self.elements[e]
            lr, lp = light[z] if z <= 4 else (np.log(184.15 * z ** (-1/3)), np.log(1194 * z ** (-2/3)))
            az = (z / 137.035999) ** 2
            f = az * (1/(1+az) + .20206 - .0369*az + .0083*az**2 - .002*az**3)
            inv += w * (z*z*(lr-f) + z*lp) / (716.408*a)
        return 10 / (self.rho * inv)


def gdml_material(ref, nodes):
    """GDMLMaterial of the GDML material ``ref``; ``nodes`` maps every name of the <materials> block to its element.
    Compositions are flattened to elements by mass fraction (nested materials allowed); Z and A come from the
    isotopes (abundance-weighted A) or the element's <atom>. A material given by Z and <atom> is one element, keyed
    by the material's name."""
    def atom(e):
        a = e.find('atom')
        if a is not None:
            if a.get('unit', 'g/mole') not in ('g/mole', 'g/mol'):
                raise ValueError('unsupported GDML atomic mass unit')
            return float(e.get('Z')), float(a.get('value'))
        fs = e.findall('fraction')
        za = [atom(nodes[f.get('ref')]) for f in fs]
        w = np.array([float(f.get('n')) for f in fs])
        if not za or not np.isclose(w.sum(), 1) or len({z for z, _ in za}) != 1:
            raise ValueError('invalid GDML isotope fractions')
        return za[0][0], sum(q * a for q, (_, a) in zip(w, za))

    fractions, elements = {}, {}

    def composition(name, weight):
        e = nodes[name]
        if e.tag in ('element', 'isotope') or (e.tag == 'material' and e.get('Z') is not None):
            # a single-element material is written with its own Z and <atom> (Geant4's GDML writer does this)
            key = _strip(name)
            elements[key] = atom(e)
            fractions[key] = fractions.get(key, 0) + weight
        else:
            fs = e.findall('fraction')
            if not fs or not np.isclose(sum(float(f.get('n')) for f in fs), 1):
                raise ValueError(f'unsupported GDML composition: {name}')
            for f in fs:
                composition(f.get('ref'), weight * float(f.get('n')))

    e = nodes[ref]
    composition(ref, 1.0)
    d, mee = e.find('D'), e.find('MEE')
    if d is None or mee is None or d.get('unit') != 'g/cm3' or mee.get('unit') != 'eV':
        raise ValueError(f'missing/unsupported GDML density or MEE: {ref}')
    rho, excitation = float(d.get('value')), float(mee.get('value'))
    values = [rho, excitation, *fractions.values(), *np.asarray(list(elements.values())).ravel()]
    if not np.all(np.isfinite(values)) or min(values) <= 0:
        raise ValueError(f'invalid GDML material: {ref}')
    return GDMLMaterial(_strip(ref), rho, excitation, fractions,
                        state=e.get('state', 'solid'), elements=elements)


_ANGLE_UNITS = {'deg': 'deg', 'degree': 'deg', 'rad': 'rad', 'radian': 'rad'}


def placement(e, prefix=''):
    """(R, t) of a GDML physvol or boolean element: a daughter-frame point p sits at R @ p + t in its mother.
    prefix 'first': a boolean's first-constituent placement (firstposition, firstrotation)."""
    if any(e.find(prefix + tag) is not None for tag in ('positionref', 'rotationref', 'scale', 'scaleref')):
        raise ValueError('unsupported GDML referenced/scaled placement')
    p, r = e.find(prefix + 'position'), e.find(prefix + 'rotation')
    if p is not None and p.get('unit', 'mm') != 'mm':
        raise ValueError('CSG geometry requires mm placements')
    if r is not None:
        unit = r.get('unit')
        if unit is None and any(float(r.get(a, 0)) != 0 for a in 'xyz'):
            raise ValueError('GDML rotation without a unit (Geant4 reads rad, other readers deg)')
        if unit is not None and unit not in _ANGLE_UNITS:
            raise ValueError('unsupported GDML angle unit')
        if unit is not None and unit != _ANGLE_UNITS[unit]:
            r = ET.Element(r.tag, dict(r.attrib, unit=_ANGLE_UNITS[unit]))
    t = np.zeros(3) if p is None else np.array([float(p.get(a, 0)) for a in 'xyz'])
    return _rot(r), t


def _box_corners(lo, hi, R, t):
    """(lo, hi) of the placed box lo..hi (corners mapped by R @ p + t)."""
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) @ R.T + t
    return c.min(0), c.max(0)


def _ratio(num, den):
    num, den = np.broadcast_arrays(num, den)
    return np.divide(num, den, out=np.full(num.shape, np.inf), where=abs(den) > 1e-15)


class Solid:
    """Containment and analytic surface intersections of one GDML solid, in its local frame.

    e: the solid's GDML element; solids: name -> element (for boolean constituents). vacuum=True makes it an envelope:
    closed radial shells (a seam between envelopes stays inside), tori allowed, and ``safety`` defined. Material
    solids have half-open radial shells, so adjacent coaxial layers have a single owner.
    Tubes keep tag "tube" (a constant-radius cone becomes one), with rmin, rmax, extent (half length; the torus
    radius for a torus), phi and width (radians); box and xtru keep their convex pieces as half-space planes
    [K, 4] (n . x <= d) and a bounding box; booleans keep a, b and the placement R, t of b."""
    def __init__(self, e, solids, vacuum=False):
        self.tag, self.vacuum = e.tag, vacuum
        fail = f'unsupported selected solid {e.get("name")}: {e.tag}'
        aunit = e.get('aunit')
        if e.get('lunit', 'mm') != 'mm' or (aunit is not None and aunit not in _ANGLE_UNITS):
            raise ValueError(fail + ' units')
        if self.tag in BOOLEANS:
            self.a = Solid(solids[e.find('first').get('ref')], solids, vacuum)
            self.b = Solid(solids[e.find('second').get('ref')], solids, vacuum)
            self.R, self.t = placement(e)
            moved = any(e.find(k) is not None for k in ('firstposition', 'firstrotation', 'firstpositionref',
                                                         'firstrotationref', 'firstscale', 'firstscaleref'))
            self.first = placement(e, 'first') if moved else None      # placement of a (None: at the origin)
        elif self.tag in ('box', 'xtru'):
            if self.tag == 'xtru' and any(float(s.get(k, default)) != float(default)
                    for s in e.findall('section') for k, default in
                    (('scalingFactor', '1'), ('xOffset', '0'), ('yOffset', '0'))):
                raise ValueError(fail + ' scaled/offset sections')
            pieces = signed_local(e, solids)
            if not pieces or any(sg != 1 for sg, *_ in pieces):
                raise ValueError(fail)
            self.planes = [p for _, p, _, _ in pieces]
            self.box = (np.min([lo for _, _, lo, _ in pieces], axis=0),
                        np.max([hi for _, _, _, hi in pieces], axis=0))
        elif self.tag in ('tube', 'cone', 'torus'):
            if self.tag == 'cone':
                r1, r2 = ([float(e.get(k+n, 0 if k == 'rmin' else 'nan')) for k in ('rmin', 'rmax')] for n in '12')
                if r1 != r2:
                    raise ValueError(fail + ' tapered cone')
                self.tag = 'tube'
                self.rmin, self.rmax = r1
            else:
                self.rmin, self.rmax = float(e.get('rmin', 0)), float(e.get('rmax'))
            if self.tag == 'torus' and not vacuum:
                raise ValueError(fail + ' material torus')
            self.extent = float(e.get('rtor')) if self.tag == 'torus' else float(e.get('z')) / 2
            if aunit is None and (e.get('startphi') is not None or e.get('deltaphi') is not None):
                raise ValueError(fail + ' angle without aunit (Geant4 reads rad, other readers deg)')
            unit = np.pi / 180 if _ANGLE_UNITS.get(aunit, 'deg') == 'deg' else 1
            self.phi = float(e.get('startphi', 0)) * unit
            self.width = float(e.get('deltaphi', 360 if unit != 1 else 2*np.pi)) * unit
            if not (0 <= self.rmin < self.rmax and self.extent > 0 and 0 < self.width <= 2*np.pi+1e-12):
                raise ValueError(fail + ' dimensions')
        else:
            raise ValueError(fail)

    def bounds(self):
        """Conservative local box used only to skip impossible chord intersections."""
        if self.tag in BOOLEANS:
            lo, hi = self.a.bounds()
            if self.first is not None:
                lo, hi = _box_corners(lo, hi, *self.first)
            if self.tag != 'union':
                return lo, hi
            bl, bh = _box_corners(*self.b.bounds(), self.R, self.t)
            return np.minimum(lo, bl), np.maximum(hi, bh)
        if self.tag in ('box', 'xtru'):
            return self.box
        if self.tag == 'tube':
            hi = np.array([self.rmax, self.rmax, self.extent])
            return -hi, hi
        raise ValueError('no material-torus bounds')

    def contains(self, p):
        """Boolean (N,) membership of local points p (N, 3)."""
        if self.tag in BOOLEANS:
            a = self.a.contains(p if self.first is None else (p-self.first[1]) @ self.first[0])
            b = self.b.contains((p-self.t) @ self.R)
            return a & ~b if self.tag == 'subtraction' else (a & b if self.tag == 'intersection' else a | b)
        if self.tag in ('box', 'xtru'):
            return np.logical_or.reduce([np.all(p @ q[:, :3].T <= q[:, 3]+1e-10, axis=1) for q in self.planes])
        radial = np.hypot(p[:, 0], p[:, 1])
        r = np.hypot(radial-self.extent, p[:, 2]) if self.tag == 'torus' else radial
        # Half-open radial shells give adjacent coaxial material layers a single owner.
        # Envelopes are closed so seams remain inside the transport domain.
        ok = ((r >= self.rmin-1e-10) & (r <= self.rmax+1e-10) if self.vacuum
              else (r >= self.rmin) & (r < self.rmax))
        if self.tag == 'tube':
            ok &= abs(p[:, 2]) <= self.extent+1e-10
        if self.width < FULL_PHI:
            phi = (np.arctan2(p[:, 1], p[:, 0])-self.phi) % (2*np.pi)
            ok &= (phi <= self.width+1e-12) | (phi >= 2*np.pi-1e-12)
        return ok

    def safety(self, p):
        """Lower bound on distance to leaving one closed tube/torus envelope (0 for other solids)."""
        if not self.vacuum or self.tag not in ('tube', 'torus'):
            return np.zeros(len(p))
        radial = np.hypot(p[:, 0], p[:, 1])
        r = np.hypot(radial-self.extent, p[:, 2]) if self.tag == 'torus' else radial
        distance = self.rmax-r
        if self.rmin > 0:
            distance = np.minimum(distance, r-self.rmin)
        if self.tag == 'tube':
            distance = np.minimum(distance, self.extent-abs(p[:, 2]))
        if self.width < FULL_PHI:
            if self.width > np.pi:
                return np.zeros(len(p))
            start = np.array([-np.sin(self.phi), np.cos(self.phi)])
            end = np.array([np.sin(self.phi+self.width), -np.cos(self.phi+self.width)])
            distance = np.minimum(distance, np.minimum(p[:, :2] @ start, p[:, :2] @ end))
        return np.maximum(distance-1e-8, 0)

    def cuts(self, o, d):
        """Chord parameters s of every surface root of the chord o + s d (N, k); inf where there is none."""
        if self.tag in BOOLEANS:
            ca = self.a.cuts(o, d) if self.first is None else \
                self.a.cuts((o-self.first[1]) @ self.first[0], d @ self.first[0])
            return np.concatenate([ca, self.b.cuts((o-self.t) @ self.R, d @ self.R)], axis=1)
        if self.tag in ('box', 'xtru'):
            q = np.concatenate(self.planes)
            return _ratio(q[:, 3]-o @ q[:, :3].T, d @ q[:, :3].T)
        cuts = [_ratio(-self.extent-o[:, 2], d[:, 2]), _ratio(self.extent-o[:, 2], d[:, 2])]
        a = np.sum(d[:, :2]**2, axis=1)
        b = np.sum(o[:, :2]*d[:, :2], axis=1)
        for r in (self.rmin, self.rmax):
            disc = b*b - a*(np.sum(o[:, :2]**2, axis=1)-r*r)
            root = np.sqrt(np.maximum(disc, 0))
            cuts += [np.where(disc >= 0, _ratio(-b+s*root, a), np.inf) for s in (-1, 1)]
        if self.width < FULL_PHI:
            for phi in (self.phi, self.phi+self.width):
                n = np.array([-np.sin(phi), np.cos(phi), 0])
                cuts.append(_ratio(-o @ n, d @ n))
        return np.stack(cuts, axis=1)


def points(x):
    """Finite (N, 3) float positions [mm], else ValueError."""
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != 3 or not np.all(np.isfinite(x)):
        raise ValueError('positions must be finite (N,3) arrays in mm')
    return x


def read_gdml(gdml_path, envelopes, void=VOID_MATERIALS):
    """Select a GDML file's envelope volumes and their material daughters.

    envelopes: volume names (0x suffixes stripped) that bound the transport domain; every volume placed under one
    whose material is not void (``void``: case-insensitive substrings of void material names) is a material solid.
    Returns (names, envelope_parts, matter_parts, materials): the envelope names in placement order, [(Solid, R, t)]
    of the envelopes, [(Solid, R, t, material key)] of the material solids (global frame: a local point p sits at
    R @ p + t), and {key: GDMLMaterial}. Volumes outside the envelopes are not read (nor placements that lead to no
    envelope), so unsupported solids and placements there are allowed. An envelope must be of a void material (its
    own material would be no column)."""
    root = ET.parse(gdml_path).getroot()
    vols = {v.get('name'): v for v in root.findall('structure/volume')}
    solids = {s.get('name'): s for s in root.find('solids')}
    nodes = {m.get('name'): m for m in root.find('materials')}
    wanted = set(envelopes)
    found, vacuum, matter, materials = [], [], [], {}
    holds = {}

    def holds_envelope(name):
        """Whether the volume `name` is an envelope or has one below it."""
        if name not in holds:
            holds[name] = name in vols and (_strip(name) in wanted or any(
                holds_envelope(pv.find('volumeref').get('ref')) for pv in vols[name].findall('physvol')))
        return holds[name]

    def walk(name, R, t, selected=False, material_parent=False):
        v = vols[name]
        is_envelope = _strip(name) in wanted
        selected |= is_envelope
        m = v.find('materialref').get('ref')
        nonvac = not any(s in _strip(m).lower() for s in void)
        if is_envelope and nonvac:
            raise ValueError(f'envelope {_strip(name)} is of the non-void material {_strip(m)}')
        if selected and (is_envelope or nonvac):
            if material_parent:
                raise ValueError('nested selected material volumes are unsupported')
            solid = Solid(solids[v.find('solidref').get('ref')], solids, is_envelope)
            if is_envelope:
                found.append(_strip(name))
                vacuum.append((solid, R, t))
            else:
                key = _strip(m)
                if key not in materials:
                    materials[key] = gdml_material(m, nodes)
                matter.append((solid, R, t, key))
        if selected and nonvac and v.findall('physvol'):
            raise ValueError('nested selected material volumes are unsupported')
        for pv in v.findall('physvol'):
            ref = pv.find('volumeref')
            child = None if ref is None else ref.get('ref')
            if not selected and not holds_envelope(child):
                continue
            if child not in vols:
                raise ValueError(f'unsupported GDML placement under an envelope (assembly or file): {child}')
            r, p = placement(pv)
            walk(child, R @ r, t+R @ p, selected, selected and nonvac)

    walk(root.find('setup/world').get('ref'), np.eye(3), np.zeros(3))
    return found, vacuum, matter, materials


class Navigator:
    """Envelopes and material solids, global frame: inside, safety and exact straight-chord material columns.

    envelopes: [(Solid, R, t)]; matter: [(Solid, R, t, key)]; materials: {key: Material} (column keys, in order).
    ``Navigator.from_gdml(path, names)`` reads them with read_gdml."""
    def __init__(self, envelopes, matter, materials):
        self.envelopes, self.matter, self.materials = list(envelopes), list(matter), dict(materials)

    @classmethod
    def from_gdml(cls, gdml_path, envelopes, void=VOID_MATERIALS):
        names, vacuum, matter, materials = read_gdml(gdml_path, envelopes, void)
        nav = cls(vacuum, matter, materials)
        nav.envelope_names = names
        return nav

    def inside(self, x):
        """Boolean (N,) membership in the union of the envelopes."""
        x = points(x)
        return np.logical_or.reduce([s.contains((x-t) @ R) for s, R, t in self.envelopes])

    def safety(self, x):
        """Radius of a ball contained in at least one envelope; seams may return zero."""
        x = points(x)
        return np.maximum.reduce([s.safety((x-t) @ R) for s, R, t in self.envelopes])

    def columns(self, x0, x1):
        """Dict material -> (N,) mm on straight chords; exact planar/circular cuts.

        No midpoint sampling: split at EVERY surface root, then classify each open
        interval. Disk/wedge axial thickness is retained even for long chords.
        Zero-length and empty batches return zeros; reversing a chord is symmetric.
        """
        x0, x1 = points(x0), points(x1)
        if x0.shape != x1.shape:
            raise ValueError('chord endpoint shapes differ')
        out = {m: np.zeros(len(x0)) for m in self.materials}
        for start in range(0, len(x0), 2048):
            sl = slice(start, start+2048)
            delta = x1[sl]-x0[sl]
            length = np.linalg.norm(delta, axis=1)
            for s, R, t, key in self.matter:
                o, d = (x0[sl]-t) @ R, delta @ R
                lo, hi = s.bounds()
                candidate = np.all((np.maximum(o, o+d) >= lo-1e-9) & (np.minimum(o, o+d) <= hi+1e-9), axis=1)
                if not candidate.any():
                    continue
                o, d = o[candidate], d[candidate]
                cuts = np.sort(np.clip(np.c_[np.zeros(len(o)), s.cuts(o, d), np.ones(len(o))], 0, 1), axis=1)
                mid = (cuts[:, 1:]+cuts[:, :-1]) / 2
                p = o[:, None, :]+mid[:, :, None]*d[:, None, :]
                mask = s.contains(p.reshape(-1, 3)).reshape(mid.shape)
                out[key][sl][candidate] += length[candidate] * np.sum(np.diff(cuts, axis=1)*mask, axis=1)
        return out
