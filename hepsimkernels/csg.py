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
assemblies and file placements under an envelope are refused; outside the envelopes they are not read. A GDML in cm
or m, or with placements by reference, reads after gdml.in_mm (lengths to mm, placements inline). Material
siblings are assumed disjoint and read_gdml rejects nested material daughters; a face shared by two siblings belongs
to both (a chord lying exactly in it is counted in each). Void materials are matched by case-insensitive substring
(``void``; pass exact names for a geometry where a substring would catch a real material).

Nested material volumes: ``read_gdml_nested`` and ``NestedNavigator`` keep each volume's mother, so a material volume
may hold material daughters (argon inside a field cage inside a cryostat). A point resolves to the innermost volume
(``locate``), chord lengths and their moments go to each volume's own region (its solid minus its daughters':
``volume_columns``, ``columns``), and ``next_boundary`` gives the volume a step enters and the distance to that
region's first boundary, for a stepping loop with transport.material_step. ``NestedExact`` (built by
``nested_exact_builder``) makes a nest the exact-solid model of hepsimkernels.navigator. Device twins: csg_jax.

Which path: gdml.subtree_pieces (navigator, navigator_jax, world, transport_jax.StepTransport with pieces) turns
every supported solid into convex pieces, round ones as polygons, and handles nesting by signed pieces; it is the
broad, fast path for large worlds (thousands of volumes, an octree candidate grid) where a polygon's chord error is
acceptable, and the one for solids csg does not read (polycones, polyhedra, tori as material). The nested CSG path is
exact (round surfaces solved, no polygons), costs every volume on every chord, and suits nests of up to some tens of
box, tube, constant-radius cone, xtru and boolean volumes where thin walls or curved edges matter; put such a nest
inside a large pieces world as navigator's exact model (nested_exact_builder / csg_jax.NestedExactDevice) or give
it to transport_jax.StepTransport(navigator=csg_jax.DeviceNestedNavigator(nest)).

``read_gdml(path, envelopes)`` selects the named envelope volumes of a GDML file and every non-void material volume
placed under them, and reads the materials they use (GDMLMaterial: composition, density and mean excitation from the
GDML, with Z and A from its isotopes, and the density-effect parameters Geant4 gives them, g4ionis). The envelope names and any check on them (how many, which ones) belong to the
experiment that calls it.
"""
from dataclasses import dataclass, field
from functools import cached_property
import re
import xml.etree.ElementTree as ET

import numpy as np

from .materials import Material, N_A
from .world import _rot, _strip, signed_local

BOOLEANS = ("subtraction", "intersection", "union")
VOID_MATERIALS = ("vacuum", "galactic", "air")   # material-name substrings (case-insensitive) that carry no column
FULL_PHI = 2 * np.pi - 1e-12                       # a phi width at or above this is a full turn
# Shortest chord [mm] next_boundary classifies a step on: its midpoint clears Solid.contains' surface tolerances
# (1e-10 mm on planes and z, 1e-12 rad in phi up to radii of 5e4 mm).
CLASSIFY_MM = 1e-7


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
    Compositions are flattened to elements by mass fraction (nested materials allowed; a composite's integer atom
    counts of elements weighted by their A; composites and fractions are not mixed); Z and A come from the isotopes (abundance-weighted A) or the element's <atom>. A
    material given by Z and <atom> is one element, keyed by the material's name. Density in g/cm3 when <D> has no
    unit (GDML's default). State, temperature and pressure as Geant4 reads them (a state left out: gas up to 10
    mg/cm3, else solid; T in K, P in pascal or atmosphere), and the mean excitation energy and density-effect
    parameters Geant4 then gives the material (g4ionis.parameters: the MEE if there is one, else Geant4's I, by the
    material's name in G4DensityEffectData or from the elements)."""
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
        elif e.findall('composite'):
            cs = e.findall('composite')
            if e.findall('fraction') or any(nodes[c.get('ref')].tag != 'element' or
                                            not re.fullmatch(r'\s*\d+\s*', c.get('n', '')) for c in cs):
                # Geant4: a composite counts atoms (an integer n) of elements, and is not mixed with fractions
                raise ValueError(f'unsupported GDML composition: {name}')
            w = [(c.get('ref'), int(c.get('n')) * atom(nodes[c.get('ref')])[1]) for c in cs]
            total = sum(x for _, x in w)
            if not total > 0:
                raise ValueError(f'unsupported GDML composition: {name}')
            for r, x in w:
                composition(r, weight * x / total)
        else:
            fs = e.findall('fraction')
            if not fs or not np.isclose(sum(float(f.get('n')) for f in fs), 1):
                raise ValueError(f'unsupported GDML composition: {name}')
            for f in fs:
                composition(f.get('ref'), weight * float(f.get('n')))

    e = nodes[ref]
    composition(ref, 1.0)
    from .gdml import GAS_THRESHOLD, _UNIT_D, _UNIT_P_ATM, _UNIT_T
    d, mee = e.find('D'), e.find('MEE')
    if d is None or d.get('unit', 'g/cm3') not in _UNIT_D or (mee is not None and mee.get('unit', 'eV') != 'eV'):
        raise ValueError(f'missing/unsupported GDML density or MEE: {ref}')
    rho = float(d.get('value')) * _UNIT_D[d.get('unit', 'g/cm3')]
    excitation = None if mee is None else float(mee.get('value'))
    values = [rho, *([] if excitation is None else [excitation]), *fractions.values(),
              *np.asarray(list(elements.values())).ravel()]
    if not np.all(np.isfinite(values)) or min(values) <= 0:
        raise ValueError(f'invalid GDML material: {ref}')
    from . import g4ionis
    state = e.get('state')
    if state not in ('solid', 'liquid', 'gas'):
        state = 'solid' if rho > GAS_THRESHOLD else 'gas'
    t, p = e.find('T'), e.find('P')
    temp = float(t.get('value')) * _UNIT_T[t.get('unit', 'K')] if t is not None else g4ionis.NTP_TEMPERATURE
    pres = float(p.get('value')) * _UNIT_P_ATM[p.get('unit', 'pascal')] if p is not None else 1.0
    excitation, stern = g4ionis.parameters(_strip(ref), rho, fractions, excitation, state, elements, temp, pres)
    return GDMLMaterial(_strip(ref), rho, excitation, fractions, sternheimer=stern,
                        state='gas' if state == 'gas' else 'solid', elements=elements)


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

    def gaps(self, o):
        """Per root of cuts (N, k), aligned with it: the signed distance from o to that root's plane along the plane's
        unit normal (box, xtru and a tube's end and phi planes; the root's numerator), inf for curved surfaces (a
        cylinder's two roots share one surface, so a point on it would also move the far one)."""
        if self.tag in BOOLEANS:
            ga = self.a.gaps(o) if self.first is None else self.a.gaps((o-self.first[1]) @ self.first[0])
            return np.concatenate([ga, self.b.gaps((o-self.t) @ self.R)], axis=1)
        if self.tag in ('box', 'xtru'):
            q = np.concatenate(self.planes)
            return q[:, 3]-o @ q[:, :3].T
        if self.tag == 'torus':              # envelopes only (inside, safety): no planes
            return np.full_like(self.cuts(o, o), np.inf)
        g = [-self.extent-o[:, 2], self.extent-o[:, 2]] + [np.full(len(o), np.inf)] * 4
        if self.width < FULL_PHI:
            for phi in (self.phi, self.phi+self.width):
                g.append(-o @ np.array([-np.sin(phi), np.cos(phi), 0]))
        return np.stack(g, axis=1)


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


# ---------------------------------------------------------------- nested material volumes (mother minus daughters)

def _is_void(material, void):
    """Whether a material name (pointer suffix stripped) is void: ``void`` is case-insensitive substrings (csg's rule)
    or a regular expression string searched in the name (gdml.VACUUM_MATERIALS, the pieces' rule)."""
    if isinstance(void, str):
        return re.search(void, material) is not None
    return any(s in material.lower() for s in void)


def read_gdml_nested(gdml_path, envelopes, void=VOID_MATERIALS, copy=None):
    """read_gdml for nests of material volumes (a liquid inside a field cage inside a cryostat): a material volume
    under an envelope may hold material daughters, and every selected volume keeps its mother.

    Returns (names, envelope_parts, volumes, materials): names, envelope_parts and materials as read_gdml; volumes
    [(Solid, R, t, key, parent, name)] in placement order (a mother before its daughters), global frame as read_gdml.
    key: the material key, or None for a void volume inside a material one (it cuts its mother: no material there);
    parent: the index of the mother in volumes, -1 when the mother is a void envelope or a void volume outside any
    material (such void volumes are transparent and not listed); name: the volume name without its pointer suffix
    (and, with ``copy``, a regular expression as gdml.leaf's, without the copy indices it matches at the end; the
    envelope names are matched on these names). void: case-insensitive substrings of void material names, or a
    regular expression string searched in them (as gdml.subtree_pieces' ``vacuum``).
    An envelope of a non-void material is also a material volume (the top of its nest); a void one bounds the transport
    domain only. Solids, placements and refusals are those of read_gdml; a void volume inside material is read as a
    material solid (half-open radial shells, no torus)."""
    root = ET.parse(gdml_path).getroot()
    vols = {v.get('name'): v for v in root.findall('structure/volume')}
    solids = {s.get('name'): s for s in root.find('solids')}
    nodes = {m.get('name'): m for m in root.find('materials')}
    wanted = set(envelopes)
    found, vacuum, volumes, materials, holds = [], [], [], {}, {}

    def leaf(name):
        return re.sub(copy, '', _strip(name)) if copy else _strip(name)

    def holds_envelope(name):
        if name not in holds:
            holds[name] = name in vols and (leaf(name) in wanted or any(
                holds_envelope(pv.find('volumeref').get('ref')) for pv in vols[name].findall('physvol')))
        return holds[name]

    def walk(name, R, t, selected=False, parent=-1):
        v = vols[name]
        is_envelope = leaf(name) in wanted
        selected |= is_envelope
        m = v.find('materialref').get('ref')
        nonvac = not _is_void(_strip(m), void)
        if selected:
            shape = solids[v.find('solidref').get('ref')]
            if is_envelope:
                found.append(leaf(name))
                vacuum.append((Solid(shape, solids, True), R, t))
            if nonvac or parent >= 0:
                key = _strip(m) if nonvac else None
                if key is not None and key not in materials:
                    materials[key] = gdml_material(m, nodes)
                volumes.append((Solid(shape, solids), R, t, key, parent, leaf(name)))
                parent = len(volumes) - 1
        for pv in v.findall('physvol'):
            ref = pv.find('volumeref')
            child = None if ref is None else ref.get('ref')
            if not selected and not holds_envelope(child):
                continue
            if child not in vols:
                raise ValueError(f'unsupported GDML placement under an envelope (assembly or file): {child}')
            r, p = placement(pv)
            walk(child, R @ r, t+R @ p, selected, parent)

    walk(root.find('setup/world').get('ref'), np.eye(3), np.zeros(3))
    return found, vacuum, volumes, materials


def _intervals(s, R, t, x0, delta, snap=None, near=None):
    """(candidate [N], cuts [n, k+2], inside [n, k+1]) of the chords x0 + u delta, u in [0, 1], through the placed solid
    (s, R, t): the rows whose chord box meets the solid's box, their sorted surface roots clipped to [0, 1], and whether
    each interval's midpoint is inside (Navigator.columns' arithmetic). snap [N]: surface roots below it are moved to 0
    (the chord's ends are kept); near [N] mm: so are the roots of planes within near of x0 (Solid.gaps), however
    grazing the chord."""
    o, d = (x0-t) @ R, delta @ R
    lo, hi = s.bounds()
    candidate = np.all((np.maximum(o, o+d) >= lo-1e-9) & (np.minimum(o, o+d) <= hi+1e-9), axis=1)
    o, d = o[candidate], d[candidate]
    roots = s.cuts(o, d)
    if snap is not None:                     # surface roots only: the chord's end stays, however short the chord
        on = roots < snap[candidate, None]
        if near is not None:                 # a plane within near of x0 (normal distance): crossed at x0
            on = on | (np.abs(s.gaps(o)) <= near[candidate, None])
        roots = np.where(on, 0.0, roots)
    cuts = np.sort(np.clip(np.c_[np.zeros(len(o)), roots, np.ones(len(o))], 0, 1), axis=1)
    mid = (cuts[:, 1:]+cuts[:, :-1]) / 2
    p = o[:, None, :]+mid[:, :, None]*d[:, None, :]
    return candidate, cuts, s.contains(p.reshape(-1, 3)).reshape(mid.shape)


class NestedNavigator(Navigator):
    """Envelopes and nests of material volumes, global frame: inside and safety (as Navigator), the innermost volume at
    points, exact straight-chord columns with mother-minus-daughter labelling, and the next boundary along a direction.

    volumes: [(Solid, R, t, key, parent, name)] as read_gdml_nested (a mother before its daughters; key None for a void
    volume inside material); materials: {key: Material} (column keys, in order). ``NestedNavigator.from_gdml(path,
    names)`` reads them with read_gdml_nested. Labels: 0 is no volume (an envelope's void, or outside every volume);
    label i + 1 is volumes[i]. ``labels`` names them ('name|key', 'name|void'), ``material_index`` [L] gives each
    label's column in the materials order (-1: none), ``parent`` and ``depth`` [V] describe the tree.

    Geometry rules (Geant4's): a daughter lies inside its mother and siblings do not overlap. Then a volume's own
    region is its solid minus its daughters' solids, and its straight-chord length (and its moments) is its solid's
    minus its daughters': each solid is cut exactly at all its surface roots, as Navigator.columns, round solids
    included (no polygons). Where volumes overlap anyway, locate takes the deepest volume whose ancestors all hold the
    point, the last placed among equals (Geant4's normal navigation tries daughters from the last one), and the
    columns subtract every daughter whole. A geometry without nesting gives Navigator's columns bit for bit."""

    def __init__(self, envelopes, volumes, materials):
        self.envelopes, self.volumes, self.materials = list(envelopes), list(volumes), dict(materials)
        parent = np.array([v[4] for v in self.volumes], np.int64)
        if np.any(parent >= np.arange(len(parent))) or np.any(parent < -1):
            raise ValueError('a nested volume must follow its mother (parent index below its own, or -1)')
        missing = sorted({v[3] for v in self.volumes if v[3] is not None} - set(self.materials))
        if missing:
            raise ValueError(f'no material for the nested volumes of {missing}')
        depth = np.zeros(len(parent), np.int64)
        for i, p in enumerate(parent):
            depth[i] = depth[p] + 1 if p >= 0 else 0
        self.parent, self.depth = parent, depth
        names = list(self.materials)
        self.labels = ['vacuum'] + [f'{v[5]}|{"void" if v[3] is None else v[3]}' for v in self.volumes]
        self.material_index = np.array([-1] + [-1 if v[3] is None else names.index(v[3]) for v in self.volumes],
                                       np.int64)

    @property
    def matter(self):
        """Not available: a flat matter list would count a mother and its daughters twice (csg_jax.DeviceNavigator
        reads it); the device twin of a nest is csg_jax.DeviceNestedNavigator."""
        raise AttributeError('a NestedNavigator has volumes, not flat matter: use csg_jax.DeviceNestedNavigator')

    @classmethod
    def from_gdml(cls, gdml_path, envelopes, void=VOID_MATERIALS, copy=None):
        names, vacuum, volumes, materials = read_gdml_nested(gdml_path, envelopes, void, copy)
        nav = cls(vacuum, volumes, materials)
        nav.envelope_names = names
        return nav

    def _pick(self, inside):
        """[N] label of the deepest volume holding each point (inside [N, V], ancestors applied), last placed among
        equals; 0 where none."""
        n = len(self.volumes)
        if n == 0:
            return np.zeros(len(inside), np.int64)
        score = np.where(inside, self.depth[None] * n + np.arange(1, n+1)[None], 0)
        best = np.argmax(score, axis=1)
        return np.where(score[np.arange(len(score)), best] > 0, best+1, 0)

    def locate(self, x):
        """[N] label of the innermost volume holding each point (0: none)."""
        x = points(x)
        inside = np.zeros((len(x), len(self.volumes)), bool)
        for i, (s, R, t, _, parent, _) in enumerate(self.volumes):
            c = s.contains((x-t) @ R)
            inside[:, i] = c & inside[:, parent] if parent >= 0 else c
        return self._pick(inside)

    def volume_columns(self, x0, x1, moments=False):
        """[N, V] straight-chord length [mm] in each volume's own region (its solid minus its daughters'); moments=True:
        (length, int s ds, int s^2 ds), s [mm] from x0, each [N, V]. Lengths are clipped at 0 (the subtraction rounds),
        and a volume with no length keeps no moments."""
        x0, x1 = points(x0), points(x1)
        if x0.shape != x1.shape:
            raise ValueError('chord endpoint shapes differ')
        out = [np.zeros((len(x0), len(self.volumes))) for _ in range(3 if moments else 1)]
        for start in range(0, len(x0), 2048):
            sl = slice(start, start+2048)
            delta = x1[sl]-x0[sl]
            length = np.linalg.norm(delta, axis=1)
            for i, (s, R, t, _, parent, _) in enumerate(self.volumes):
                candidate, cuts, mask = _intervals(s, R, t, x0[sl], delta)
                if not candidate.any():
                    continue
                a, b, L = cuts[:, :-1], cuts[:, 1:], length[candidate]
                vals = [L * np.sum(np.diff(cuts, axis=1)*mask, axis=1)]
                if moments:
                    vals += [L**2 * np.sum((b*b-a*a)*mask, axis=1) / 2, L**3 * np.sum((b**3-a**3)*mask, axis=1) / 3]
                rows = start + np.flatnonzero(candidate)
                for acc, v in zip(out, vals):
                    acc[rows, i] += v
                    if parent >= 0:
                        acc[rows, parent] -= v
        out[0] = np.maximum(out[0], 0.0)
        for acc in out[1:]:
            acc[out[0] <= 0] = 0.0
        return tuple(out) if moments else out[0]

    def columns(self, x0, x1):
        """Dict material -> (N,) mm on straight chords: the own-region lengths of the volumes of each material."""
        own = self.volume_columns(x0, x1)
        out = {m: np.zeros(len(own)) for m in self.materials}
        for i, v in enumerate(self.volumes):
            if v[3] is not None:
                out[v[3]] += own[:, i]
        return out

    def next_boundary(self, x, u, smax, push=None):
        """(label [N], distance [N] mm) of steps from x along the unit directions u: the volume the step enters (the
        label of the chord's first stretch, so a point on a boundary goes to the side u leads into) and the distance
        to the first boundary of that volume's own region (its exit or a daughter's entry), at most smax (scalar or
        [N], mm). Surface roots nearer to x than push [mm] (scalar or [N]; default 16 ulps of max(1, |x|_inf)) count
        as at x, and so does the root of a plane (a box or xtru face, a tube's end or phi plane) within push of x along
        its normal, however grazing u, so a step that ends on a boundary does not stall there (a grazing step to a
        face closer than an ulp of x would not move x across it). A lane within push of a face is on it: its label is
        the side u leads into, which along a grazing u can hold for up to min(step, push / |u . n|) while the lane is
        still within push of the face; a volume thinner than push along u can be stepped over. A step shorter than max(4 push, CLASSIFY_MM) takes the label of a chord that long, so a tiny
        step off a face still goes to the side u leads into. For a stepping loop with transport.material_step:
        material_index[label] is the material."""
        x, u = points(x), points(u)
        if x.shape != u.shape:
            raise ValueError('position and direction shapes differ')
        n = len(x)
        smax = np.broadcast_to(np.asarray(smax, float), (n,))
        if not np.all(np.isfinite(smax) & (smax > 0)):
            raise ValueError('smax must be finite and positive [mm]')
        if push is None:
            push = 16 * np.finfo(float).eps * np.maximum(1.0, np.abs(x).max(axis=1))
        push = np.broadcast_to(np.asarray(push, float), (n,))
        delta = u * np.maximum(smax, np.maximum(4 * push, CLASSIFY_MM))[:, None]   # short steps: a longer chord
        length = np.linalg.norm(delta, axis=1)
        snap = push / np.where(length > 0, length, 1.0)
        V = len(self.volumes)
        inside = np.zeros((n, V), bool)
        enter, leave = np.full((n, V), np.inf), np.zeros((n, V))
        for i, (s, R, t, _, parent, _) in enumerate(self.volumes):
            candidate, cuts, mask = _intervals(s, R, t, x, delta, snap, push)
            a, valid = cuts[:, :-1], np.diff(cuts, axis=1) > 0
            first_in = np.min(np.where(valid & mask, a, np.inf), axis=1, initial=np.inf)
            first_out = np.min(np.where(valid & ~mask, a, np.inf), axis=1, initial=np.inf)
            rows = np.flatnonzero(candidate)
            inside[rows, i] = (first_in <= 0) & (inside[rows, parent] if parent >= 0 else True)
            enter[rows, i], leave[rows, i] = first_in, first_out
        label = self._pick(inside)
        cur = label - 1
        out = np.where(label > 0, leave[np.arange(n), np.maximum(cur, 0)], np.inf) if V else np.full(n, np.inf)
        if V:
            out = np.minimum(out, np.min(np.where(self.parent[None] == cur[:, None], enter, np.inf), axis=1))
        return label, np.minimum(np.minimum(out, 1.0) * length, smax)


class NestedExact:
    """A NestedNavigator as hepsimkernels.navigator's exact-solid model (navigator.Navigator.from_gdml(...,
    exact_volume=name, exact_builder=nested_exact_builder())): ``keys`` are the 'name|material' labels of its material
    volumes (sorted; a key shared by several volumes once), ``locate_layer`` and ``layer_columns`` its locate and
    own-region lengths per key, ``box()`` the global boxes of its volumes (the volume names are as the nest read them:
    read_gdml_nested's ``copy``). It needs at least one material volume. Device twin: csg_jax.NestedExactDevice."""

    def __init__(self, nested):
        self.nested = nested
        keyed = [None if v[3] is None else f'{v[5]}|{v[3]}' for v in nested.volumes]
        if all(k is None for k in keyed):
            raise ValueError('an exact nest needs at least one material volume')
        self.keys = sorted({k for k in keyed if k is not None})
        self.volume_key = np.array([-1 if k is None else self.keys.index(k) for k in keyed], np.int64)
        self.label_layer = np.r_[0, self.volume_key + 1].astype(np.int64)     # [L]: 1 + key index (0: none)

    def box(self):
        """(lo, hi) [V, 3] global boxes of the volumes."""
        b = [_box_corners(*s.bounds(), R, t) for s, R, t, *_ in self.nested.volumes]
        return np.array([q[0] for q in b]).reshape(-1, 3), np.array([q[1] for q in b]).reshape(-1, 3)

    def locate_layer(self, x):
        """[N] 1 + the key index of the volume at x (0: none, or a void volume)."""
        return self.label_layer[self.nested.locate(np.atleast_2d(np.asarray(x, float)))]

    def layer_columns(self, x0, x1):
        """[N, len(keys)] own-region lengths [mm] per key along the chords x0 -> x1."""
        own = self.nested.volume_columns(np.atleast_2d(np.asarray(x0, float)), np.atleast_2d(np.asarray(x1, float)))
        out = np.zeros((len(own), len(self.keys)))
        for i, k in enumerate(self.volume_key):
            if k >= 0:
                out[:, k] += own[:, i]
        return out


def nested_exact_builder(void=None, copy=None):
    """exact_builder for navigator.Navigator.from_gdml: the exact volume (every placement of it, also outside the
    navigator's mothers and bbox) and everything below it, read whole by read_gdml_nested with the volume as the
    envelope (a void one bounds its nest, a material one is its top), as a NestedExact. void: default
    gdml.VACUUM_MATERIALS, the navigator's own vacuum rule (pass the navigator's ``vacuum`` if it has another);
    copy: the navigator's ``copy`` pattern (the exact volume is matched by that leaf name). Raises when the volume is
    not found or holds no material."""
    from .gdml import VACUUM_MATERIALS

    def build(gdml_path, volume, mothers, bbox):
        nested = NestedNavigator.from_gdml(gdml_path, (volume,), VACUUM_MATERIALS if void is None else void, copy)
        if not nested.envelope_names:
            raise ValueError(f'exact volume {volume} is not placed in {gdml_path}')
        return NestedExact(nested)
    return build
