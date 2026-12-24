"""GDML geometry beyond hepsimkernels.world: more solids as signed convex pieces, labelled pieces of placed subtrees,
G4Regions from the volume tree, and the GDML material table.

Signed convex pieces (world.signed_local's convention, (sign, P [K, 4] with n . x <= d, lo, hi)): `signed_local` here
is world.signed_local plus

* cone and polyhedra, exact up to the n-gon of the cone (each face planar between z planes; a polyhedra is exact);
* torus as straight tube segments along the arc, cut at the planes through the axis that bisect the joints (tiled
  without overlap);
* xtru by vertical slabs (trapezoids between the edges that cross each slab, merged along x where the outline
  continues straight), so pieces stay as narrow as the outline's features (world.signed_local fans triangles);
* rings (tube or polycone sections with rmin > RING rmax) as one trapezoid per polygon edge between the radii, so no
  piece covers the bore (same equal-area polygon as world's axis wedges);
* booleans of all of these.

Round solids are equal-area polygons of `ngon` sides per turn, or per solid from a chord tolerance (`ngon_for`).
Cut planes of cutTubes are ignored, polycone sections are tubes from their smaller rmin to their larger rmax (as
world.signed_local). Unsupported solids return None and are counted as skipped.

`subtree_pieces` flattens placed volumes into global pieces labelled 'volume|material' (volume: the leaf name, no
pointer suffix or copy indices), each daughter subtracted from a non-vacuum mother, so mother minus daughters is exact
up to the polygons of round solids. Vacuum materials (a regular expression, by default world.signed_subtree's) make
no pieces. For nests where round surfaces must stay exact, see hepsimkernels.csg (read_gdml_nested, NestedNavigator;
its docstring says which path to use when).

G4Regions: `region_of_volumes` assigns each volume the nearest ancestor whose name is one of the region roots (the
caller's list: the logical volumes its Geant4 application makes regions of), else the world's default region.

Materials: `gdml_materials` reads density, mean excitation energy, state and element mass fractions as Geant4 built
them, with Geant4's I and density-effect parameters (`g4ionis`: by-name or element entries or Sternheimer 1971, then
shifted to the MEE where there is one). It reads the element table it is given and returns the elements it had to
add, without changing hepsimkernels.materials.ELEMENTS: a caller that uses the materials with the kernels registers
those elements itself.
`materials_lookup` prefers a registry's material to the GDML's.

Units: mm (positions, lengths), g/cm3 (density), eV (MEE). `in_mm` rewrites a parsed GDML whose solids are in cm or m,
or whose placements refer to defined positions and rotations, into one these readers (and hepsimkernels.csg) take.
"""
import copy as _copy
import re
import xml.etree.ElementTree as ET

import numpy as np

from . import world as WD

DEFAULT_REGION = "DefaultRegionForTheWorld"          # Geant4's default region (the world's)
VACUUM_MATERIALS = r"AIR|Vacuum|VACUUM|Galactic"     # materials that make no pieces (world.signed_subtree's); searched
                                                     # in the name, so any name containing one of these is vacuum
COPY_INDICES = r"(_[0-9]+)+$"    # copy indices some writers append to volume names ('Panel_3_12'): pass as `copy`
ENRICHED_TOL = 0.01              # relative A difference from the element table above which an element keeps its own A
_LUNIT = {"mm": 1.0, "cm": 10.0, "m": 1000.0}
_AUNIT = {"deg": np.pi / 180, "degree": np.pi / 180, "rad": 1.0, "radian": 1.0}


def leaf(name, copy=None):
    """A GDML volume name without its pointer suffix ('Foil0x7f..' -> 'Foil') and, with `copy` (a regular
    expression, e.g. COPY_INDICES), without the copy indices it matches at the end ('Panel_3_120x7f..' -> 'Panel')."""
    n = WD._strip(name)
    return re.sub(copy, "", n) if copy else n


def _position(q):
    """Placement translation [3] in mm of a GDML position element (zeros for none; None: an unknown unit)."""
    if q is None:
        return np.zeros(3)
    u = _LUNIT.get(q.get("unit", "mm"))
    return None if u is None else np.array([float(q.get(a, 0)) for a in "xyz"]) * u


def _rotation(r):
    """world._rot of a GDML rotation element, also for unit 'degree' / 'radian' (None: unknown unit)."""
    if r is None or r.get("unit", "deg") in ("deg", "rad"):
        return WD._rot(r)
    if r.get("unit") not in _AUNIT:
        return None
    r2 = ET.Element(r.tag, dict(r.attrib, unit="deg" if r.get("unit") == "degree" else "rad"))
    return WD._rot(r2)


_leaf = leaf

# length attributes of GDML solids (in their lunit) and of their child elements; the other attributes are angles
# (aunit), counts or unitless
_SOLID_LENGTHS = {
    "box": ("x", "y", "z"), "tube": ("rmin", "rmax", "z"), "cutTube": ("rmin", "rmax", "z"),
    "cone": ("rmin1", "rmax1", "rmin2", "rmax2", "z"), "torus": ("rmin", "rmax", "rtor"),
    "trd": ("x1", "x2", "y1", "y2", "z"), "trap": ("z", "y1", "x1", "x2", "y2", "x3", "x4"), "para": ("x", "y", "z"),
    "sphere": ("rmin", "rmax"), "orb": ("r",), "eltube": ("dx", "dy", "dz"), "hype": ("rmin", "rmax", "z"),
    "polycone": (), "polyhedra": (), "genericPolycone": (), "genericPolyhedra": (), "xtru": (),
    "subtraction": (), "union": (), "intersection": (),
}
_CHILD_LENGTHS = {"zplane": ("z", "rmin", "rmax"), "rzpoint": ("r", "z"), "twoDimVertex": ("x", "y"),
                  "section": ("zPosition", "xOffset", "yOffset")}
# angle attributes of GDML solids (in their aunit; Geant4 reads rad when aunit is absent)
_SOLID_ANGLES = ("startphi", "deltaphi", "starttheta", "deltatheta", "alpha", "theta", "phi", "alpha1", "alpha2",
                 "inst", "outst", "twistedangle", "PhiTwist", "Alph", "Theta", "Phi")
_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")


def _number(e, attr, what):
    """e's attribute as a float: a plain decimal number only (no expressions, constants, nan, inf or underscores)."""
    v = e.get(attr).strip()
    if not _NUMBER.fullmatch(v):
        raise ValueError(f"{what}: {attr}={e.get(attr)!r} is not a number (GDML expressions, constants and variables "
                         "are not evaluated)")
    return float(v)


def _inline(e, defined, what):
    """Replace e's position/rotation/scale references (also a boolean's first*) by the defined elements, positions in
    mm, rotations with their unit written out (rad where the GDML gives none, as Geant4 reads it)."""
    for tag in ("position", "rotation", "scale", "firstposition", "firstrotation", "firstscale"):
        ref = e.find(tag + "ref")
        if ref is not None:
            d = defined.get(ref.get("ref"))
            kind = tag.removeprefix("first")
            if d is None or d.tag != kind:
                raise ValueError(f"{what}: no defined {kind} {ref.get('ref')!r}")
            new = ET.Element(tag, {k: v for k, v in d.attrib.items() if k != "name"})
            e.insert(list(e).index(ref), new)
            e.remove(ref)
        q = e.find(tag)
        if q is None:
            continue
        if tag.endswith("position"):
            u = _LUNIT.get(q.get("unit", "mm"))
            if u is None:
                raise ValueError(f"{what}: unknown length unit {q.get('unit')!r}")
            for a in "xyz":
                if q.get(a) is not None:
                    q.set(a, repr(_number(q, a, what) * u))
            q.set("unit", "mm")
        elif tag.endswith("rotation"):
            if q.get("unit") is not None and q.get("unit") not in _AUNIT:
                raise ValueError(f"{what}: unknown angle unit {q.get('unit')!r}")
            for a in "xyz":
                if q.get(a) is not None:
                    _number(q, a, what)
            q.set("unit", q.get("unit", "rad"))


def in_mm(root):
    """A copy of a parsed GDML (its root element) that hepsimkernels' readers take: every solid's lengths in mm (lunit
    "mm"), and every placement and boolean constituent placed inline (a positionref or rotationref replaced by the
    defined position or rotation), positions in mm. Angles keep their units; an angle without one (a rotation without
    unit, a solid's angles without aunit) gets "rad" written out, as Geant4 reads it (hepsimkernels' readers would
    take deg or refuse). The input is not changed. Write it with ET.ElementTree(in_mm(root)).write(path) and read
    that with csg or the functions here.

    Lengths are scaled from cm or m by the attributes each solid tag has (box x, y, z; tube rmin, rmax, z; zplanes,
    xtru vertices and sections; ...): a solid in another unit or of a tag not listed raises ValueError, and so do
    values that are not plain numbers (GDML expressions and constants are not evaluated), unknown length or angle
    units, missing defined positions, rotations or scales, and divisions or replicas in cm or m. A scaled placement's
    scaleref is written inline as its scale (the readers refuse scaled placements)."""
    root = _copy.deepcopy(root)
    define = root.find("define")
    defined = {} if define is None else {d.get("name"): d for d in define}
    solids = root.find("solids")
    for s in [] if solids is None else solids:
        what = f"solid {s.get('name')}"
        u = _LUNIT.get(s.get("lunit", "mm"))
        if u is None:
            raise ValueError(f"{what}: unknown length unit {s.get('lunit')!r}")
        if s.get("aunit") is not None and s.get("aunit") not in _AUNIT:
            raise ValueError(f"{what}: unknown angle unit {s.get('aunit')!r}")
        if s.tag not in _SOLID_LENGTHS:
            if u != 1.0:
                raise ValueError(f"{what}: a {s.tag} in {s.get('lunit')} is not converted to mm")
            continue
        for a in _SOLID_LENGTHS[s.tag]:
            if s.get(a) is not None:
                s.set(a, repr(_number(s, a, what) * u))
        for c in s:
            for a in _CHILD_LENGTHS.get(c.tag, ()):
                if c.get(a) is not None:
                    c.set(a, repr(_number(c, a, what) * u))
        if s.get("lunit") is not None:
            s.set("lunit", "mm")
        if s.get("aunit") is None and any(s.get(a) is not None for a in _SOLID_ANGLES):
            s.set("aunit", "rad")
        _inline(s, defined, what)
    for v in [*root.iter("volume"), *root.iter("assembly")]:
        for pv in v.findall("physvol"):
            _inline(pv, defined, f"placement in {v.get('name')}")
    for d in [*root.iter("divisionvol"), *root.iter("replicavol")]:
        for e in d.iter():
            if _LUNIT.get(e.get("unit"), 1.0) != 1.0:                   # a length unit other than mm
                raise ValueError(f"a {d.tag} in {e.get('unit')} is not converted to mm")
    return root


def region_of_volumes(gdml_path, roots, default=DEFAULT_REGION, copy=None):
    """{volume name (leaf(name, copy)): G4Region} from the GDML tree: a volume named in `roots` is its own region and
    its daughters inherit it down to the next root; the rest is in `default`. A name placed under two different
    regions is refused. Assembly placements are not followed."""
    root = ET.parse(gdml_path).getroot()
    vols = {v.get("name"): v for v in root.find("structure").findall("volume")}
    roots = set(roots)
    out = {}

    def walk(lv, region):
        for pv in vols[lv].findall("physvol"):
            child = pv.find("volumeref").get("ref")
            if child not in vols:
                continue
            n = _leaf(child, copy)
            reg = n if n in roots else region
            if out.setdefault(n, reg) != reg:
                raise ValueError(f"volume {n} is placed in regions {out[n]} and {reg}")
            walk(child, reg)

    top = root.find("setup/world").get("ref")
    out[_leaf(top, copy)] = default
    walk(top, default)
    return out


# ---- solids beyond world.signed_local: cone, polyhedra, torus, slab xtru, rings, and booleans of them ------------

def _wedge(rv0, rv1, ang, z0, z1):
    """Convex piece (P [K, 4], lo, hi) from the z axis out to the polygon with vertices at angles `ang` (a span below
    180 deg) and radius rv0 at z0, rv1 at z1 (each face planar between them); None if both radii are 0."""
    if rv0 <= 0 and rv1 <= 0:
        return None
    c, s = np.cos(ang), np.sin(ang)
    planes = [[0.0, 0.0, 1.0, z1], [0.0, 0.0, -1.0, -z0], [s[0], -c[0], 0.0, 0.0], [-s[-1], c[-1], 0.0, 0.0]]
    for i in range(len(ang) - 1):
        e = np.array([c[i + 1] - c[i], s[i + 1] - s[i], 0.0])
        p0 = np.array([rv0 * c[i], rv0 * s[i], z0])
        p1 = np.array([rv1 * c[i], rv1 * s[i], z1])
        n = np.cross(e, p1 - p0)
        mid = 0.5 * (ang[i] + ang[i + 1])
        if n[0] * np.cos(mid) + n[1] * np.sin(mid) < 0:
            n = -n
        n = n / np.linalg.norm(n)
        planes.append([*n, float(n @ p0)])
    r = max(rv0, rv1)
    xs, ys = np.r_[0.0, r * c], np.r_[0.0, r * s]
    return np.array(planes), np.array([xs.min(), ys.min(), z0]), np.array([xs.max(), ys.max(), z1])


def _frustum(r0, r1, phi0, dphi, z0, z1, ngon, sides=None):
    """Convex pieces [(P, lo, hi)] of the solid from the axis to radius r0 at z0 and r1 at z1, phi in
    [phi0, phi0 + dphi]: wedges of at most 90 deg; round (equal-area polygon of `ngon` sides per turn, as
    hepsimkernels.world) or, with `sides`, the polygon of that many sides whose radii r0, r1 are the distances to the
    faces (G4Polyhedra)."""
    out = []
    if sides:
        th = dphi / sides
        per = max(1, int(np.floor((np.pi / 2) / th + 1e-9)))
        f = 1.0 / np.cos(th / 2)
        k = 0
        while k < sides:
            m = min(per, sides - k)
            ang = phi0 + th * (k + np.arange(m + 1))
            w = _wedge(r0 * f, r1 * f, ang, z0, z1)
            if w is not None:
                out.append(w)
            k += m
        return out
    nw = max(1, int(np.ceil(dphi / (np.pi / 2) - 1e-9)))
    for k in range(nw):
        a0, w = phi0 + k * dphi / nw, dphi / nw
        m = max(2, int(np.ceil(ngon * w / (2 * np.pi))))
        f = np.sqrt((w / m) / np.sin(w / m))
        piece = _wedge(r0 * f, r1 * f, a0 + w * np.arange(m + 1) / m, z0, z1)
        if piece is not None:
            out.append(piece)
    return out


def _cone(solid, ngon, ang):
    hz = 0.5 * float(solid.get("z"))
    phi0, dphi = float(solid.get("startphi", 0)) * ang, float(solid.get("deltaphi", 360)) * ang
    g = lambda k: float(solid.get(k, 0))
    return ([(1, *p) for p in _frustum(g("rmax1"), g("rmax2"), phi0, dphi, -hz, hz, ngon)]
            + [(-1, *p) for p in _frustum(g("rmin1"), g("rmin2"), phi0, dphi, -hz, hz, ngon)])


def _polyhedra(solid, ang):
    phi0, dphi = float(solid.get("startphi", 0)) * ang, float(solid.get("deltaphi", 360)) * ang
    n = int(solid.get("numsides"))
    if dphi / n >= np.pi:                         # a side of 180 degrees or more: no convex wedge
        return None
    zp = sorted((float(z.get("z")), float(z.get("rmin", 0)), float(z.get("rmax"))) for z in solid.findall("zplane"))
    out = []
    for (z0, a0, b0), (z1, a1, b1) in zip(zp[:-1], zp[1:]):
        if z1 > z0:
            out += [(1, *p) for p in _frustum(b0, b1, phi0, dphi, z0, z1, 0, n)]
            out += [(-1, *p) for p in _frustum(a0, a1, phi0, dphi, z0, z1, 0, n)]
    return out


def _torus(solid, ngon, ang, chord_tol=None):
    """Straight tube segments along the arc (vertices at the radius that keeps the arc's length), each cut at the
    planes through the torus axis that bisect the joints: the polygonal torus, tiled without overlap. Sides: `ngon`
    per turn for the arc and the tube, or with chord_tol ngon_for of the torus radius (arc) and the tube radius."""
    rmin, rmax, rtor = (float(solid.get(k, 0)) for k in ("rmin", "rmax", "rtor"))
    phi0, dphi = float(solid.get("startphi", 0)) * ang, float(solid.get("deltaphi", 360)) * ang
    n_arc, n_tube = ngon_for(rtor, ngon, chord_tol), ngon_for(rmax, ngon, chord_tol)
    ns = max(2, int(np.ceil(n_arc * dphi / (2 * np.pi))), int(np.ceil(dphi / (np.pi / 2) - 1e-9)))
    dth = dphi / ns
    rv = rtor * (dth / 2) / np.sin(dth / 2)
    z = np.array([0.0, 0.0, 1.0])
    out = []
    for k in range(ns):
        ta, tb = phi0 + k * dth, phi0 + (k + 1) * dth
        pa, pb = rv * np.array([np.cos(ta), np.sin(ta), 0.0]), rv * np.array([np.cos(tb), np.sin(tb), 0.0])
        d = (pb - pa) / np.linalg.norm(pb - pa)
        R = np.column_stack([z, np.cross(d, z), d])
        hl = 0.5 * np.linalg.norm(pb - pa) + rmax * np.tan(dth / 2) + 1.0
        tube = _annulus(rmin, rmax, 0.0, 2 * np.pi, -hl, hl, n_tube)
        cut = np.array([[np.sin(ta), -np.cos(ta), 0.0, 0.0], [-np.sin(tb), np.cos(tb), 0.0, 0.0]])
        for sg, P, lo, hi in WD._move(tube, R, 0.5 * (pa + pb)):
            out.append((sg, np.vstack([P, cut]), lo, hi))
    return out


def _slabs(v):
    """Convex pieces of a simple polygon v [m, 2] by vertical slabs at its vertices' x (trapezoids between the edges
    that cross each slab, paired inside-out), merged along x where the top and bottom edges continue straight: unlike
    a triangle fan, every piece stays as narrow as the outline's own features."""
    v = np.asarray(v, float)
    xs = np.unique(v[:, 0])
    a, b = v, np.roll(v, -1, axis=0)
    out, prev = [], []
    for x0, x1 in zip(xs[:-1], xs[1:]):
        xm = 0.5 * (x0 + x1)
        cross = (a[:, 0] - xm) * (b[:, 0] - xm) < 0
        ea, eb = a[cross], b[cross]
        y0 = ea[:, 1] + (x0 - ea[:, 0]) / (eb[:, 0] - ea[:, 0]) * (eb[:, 1] - ea[:, 1])
        y1 = ea[:, 1] + (x1 - ea[:, 0]) / (eb[:, 0] - ea[:, 0]) * (eb[:, 1] - ea[:, 1])
        o = np.argsort(y0 + y1)
        y0, y1 = y0[o], y1[o]
        cur = []
        for k in range(0, len(o) - 1, 2):
            t = [x0, x1, y0[k], y1[k], y0[k + 1], y1[k + 1]]     # x range, bottom y at x0, x1, top y at x0, x1
            for q in prev:
                if q is not None and abs(q[1] - x0) < 1e-12 and abs(q[3] - t[2]) < 1e-9 and abs(q[5] - t[4]) < 1e-9:
                    sb0 = (q[3] - q[2]) / (q[1] - q[0])
                    st0 = (q[5] - q[4]) / (q[1] - q[0])
                    if abs((t[3] - t[2]) / (x1 - x0) - sb0) < 1e-9 and abs((t[5] - t[4]) / (x1 - x0) - st0) < 1e-9:
                        prev.remove(q)
                        t = [q[0], x1, q[2], t[3], q[4], t[5]]
                        break
            cur.append(t)
        out += prev
        prev = cur
    out += prev
    return [[[t[0], t[2]], [t[1], t[3]], [t[1], t[5]], [t[0], t[4]]] for t in out]


RING = 0.5     # rmin / rmax above which an annulus is built from trapezoids at the ring, not wedges from the axis


def _annulus(rmin, rmax, phi0, dphi, z0, z1, ngon):
    """Signed pieces of an annulus sector: hepsimkernels.world's wedges from the axis (+ rmax, - rmin), or for a ring
    (rmin > RING rmax) one convex trapezoid per polygon edge between the two radii (same equal-area polygons), so
    the pieces stay at the ring instead of covering its bore."""
    if rmin <= RING * rmax:
        return WD._annulus_sector(rmin, rmax, phi0, dphi, z0, z1, ngon)
    out = []
    nw = max(1, int(np.ceil(dphi / (np.pi / 2) - 1e-9)))
    for k in range(nw):                       # the edges of hepsimkernels.world._annulus_sector, wedge by wedge
        w = dphi / nw
        m = max(2, int(np.ceil(ngon * w / (2 * np.pi))))
        ang = phi0 + k * w + w * np.arange(m + 1) / m
        f = np.sqrt((w / m) / np.sin(w / m))
        c, s_ = np.cos(ang) * f, np.sin(ang) * f
        for i in range(m):
            q = [[rmin * c[i], rmin * s_[i]], [rmax * c[i], rmax * s_[i]],
                 [rmax * c[i + 1], rmax * s_[i + 1]], [rmin * c[i + 1], rmin * s_[i + 1]]]
            out.append((1, *WD._prism(q, z0, z1)))
    return out


def _round(solid, ngon, ang):
    """tube / cutTube (cut planes ignored) and polycone (each section as a tube from its smaller rmin to its larger
    rmax), as hepsimkernels.world, through _annulus."""
    phi0, dphi = float(solid.get("startphi", 0)) * ang, float(solid.get("deltaphi", 360)) * ang
    if solid.tag in ("tube", "cutTube"):
        hz = 0.5 * float(solid.get("z"))
        return _annulus(float(solid.get("rmin", 0)), float(solid.get("rmax")), phi0, dphi, -hz, hz, ngon)
    zp = sorted((float(z.get("z")), float(z.get("rmin", 0)), float(z.get("rmax"))) for z in solid.findall("zplane"))
    out = []
    for (z0, a0, b0), (z1, a1, b1) in zip(zp[:-1], zp[1:]):
        if z1 > z0:
            out += _annulus(min(a0, a1), max(b0, b1), phi0, dphi, z0, z1, ngon)
    return out


def _xtru(solid):
    sec = solid.findall("section")
    if len(sec) != 2 or any(float(x.get("scalingFactor", 1)) != 1 for x in sec):
        return None
    off = [(float(x.get("xOffset", 0)), float(x.get("yOffset", 0))) for x in sec]
    if off[0] != off[1]:                          # a sheared prism: not supported
        return None
    v = [[float(p.get("x")) + off[0][0], float(p.get("y")) + off[0][1]] for p in solid.findall("twoDimVertex")]
    z0, z1 = float(sec[0].get("zPosition")), float(sec[1].get("zPosition"))
    return [(1, *WD._prism(q, z0, z1)) for q in _slabs(v)]


def signed_local(solid, solids, ngon=WD.NGON, chord_tol=None):
    """hepsimkernels.world.signed_local plus cone, polyhedra (exact) and torus (polygonal), also inside booleans;
    None if a part is not supported (also a length unit other than mm, an unknown angle unit, or a reference to a
    defined position or rotation). chord_tol: the torus's arc and tube sides by ngon_for."""
    tag = solid.tag
    if solid.get("lunit", "mm") != "mm" or solid.get("aunit", "deg") not in _AUNIT:
        return None
    ang = _AUNIT[solid.get("aunit", "deg")]
    if solid.get("aunit") in ("degree", "radian"):    # world.signed_local reads 'deg' and radians otherwise
        solid = _copy.copy(solid)                     # same children
        solid.set("aunit", "deg" if solid.get("aunit") == "degree" else "rad")
    if tag == "cone":
        return _cone(solid, ngon, ang)
    if tag == "polyhedra":
        return _polyhedra(solid, ang)
    if tag == "torus":
        return _torus(solid, ngon, ang, chord_tol)
    if tag == "xtru":
        return _xtru(solid)
    if tag in ("tube", "cutTube", "polycone"):
        return _round(solid, ngon, ang)
    if tag in ("subtraction", "union", "intersection"):
        A = signed_local(solids[solid.find("first").get("ref")], solids, ngon, chord_tol)
        B = signed_local(solids[solid.find("second").get("ref")], solids, ngon, chord_tol)
        if A is None or B is None or any(solid.find(k) is not None for k in
                                         ("rotationref", "positionref", "firstrotationref", "firstpositionref")):
            return None
        for which, pk, rk in (("A", "firstposition", "firstrotation"), ("B", "position", "rotation")):
            p, r = solid.find(pk), solid.find(rk)
            if p is None and r is None:
                continue
            t, R = _position(p), _rotation(r)
            if t is None or R is None:
                return None
            if which == "A":
                A = WD._move(A, R, t)
            else:
                B = WD._move(B, R, t)
        AB = [q for q in (WD._intersect(a, b) for a in A for b in B) if q is not None]
        if tag == "intersection":
            return AB
        neg = [(-s, P, lo, hi) for s, P, lo, hi in AB]
        return A + neg if tag == "subtraction" else A + B + neg
    return WD.signed_local(solid, solids, ngon)


# ---- materials from the GDML material table --------------------------------------------------------------------

_UNIT_D = {"g/cm3": 1.0, "mg/cm3": 1e-3, "kg/m3": 1e-3}


GAS_THRESHOLD = 0.01             # g/cm3: Geant4 makes a material of undefined state a gas up to this density
_UNIT_T = {"K": 1.0, "kelvin": 1.0}
_UNIT_P_ATM = {"pascal": 1 / 101325.0, "Pa": 1 / 101325.0, "hPa": 100 / 101325.0, "kPa": 1000 / 101325.0,
               "bar": 1e5 / 101325.0, "atmosphere": 1.0, "atm": 1.0}


def gdml_materials(gdml_path, elements=None, missing_mee="geant4", with_mee="geant4"):
    """({name: hepsimkernels Material}, {symbol: (Z, A)}): the GDML's materials as Geant4 built them (density, mean
    excitation energy (MEE), element mass fractions: fractions of elements or of other materials, composites by atom
    count, or Z with its atom mass; state 'gas' kept), and the elements the materials use that `elements` lacks.

    elements: the element table {symbol: (Z, A [g/mol])} to read (default hepsimkernels.materials.ELEMENTS); it is not
    changed. A GDML element whose Z is in the table, with an A within ENRICHED_TOL of the table's, takes the table's
    (first) symbol for that Z; another (also an enriched or depleted one) is added under its name (no pointer suffix;
    `<name>_A<A>` if the table has that name with another A) with A from its isotopes, and a material given by Z
    alone that the table lacks as `Z<z>`. Materials without a density are left out. The materials name those symbols,
    so before a kernel uses them, add the returned elements to hepsimkernels.materials.ELEMENTS (the kernels read Z and
    A there).

    I and density effect as Geant4 builds the material (g4ionis.material): from G4DensityEffectData's entry for its
    name (no pointer suffix) if it has one, else from the elements (their NIST I; an element entry or Sternheimer
    1971), a gas's T and P (GDML defaults K and pascal) applied, a state left undefined taken as Geant4 does (gas up
    to GAS_THRESHOLD, else solid); then its MEE, if any, shifts them (SetMeanExcitationEnergy).

    missing_mee: for a material without an MEE, "geant4" (default) as above, "skip" leaves it out. with_mee: for a
    material with an MEE, "geant4" (default) as above, "sternheimer1971" keeps the MEE with Sternheimer 1971 at it
    (the behaviour before; solid branch, or the gas branch for state 'gas')."""
    from . import materials as HM
    table = dict(HM.ELEMENTS if elements is None else elements)
    added = {}
    root = ET.parse(gdml_path).getroot().find("materials")
    if root is None:
        return {}, added
    iso, elem, raw = {}, {}, {}
    by_z = {}
    for sym, (zz, _) in table.items():
        by_z.setdefault(int(round(zz)), sym)
    for e in root:
        name = e.get("name")
        if e.tag == "isotope":
            iso[name] = (float(e.find("atom").get("value")), e.get("Z"))
        elif e.tag == "element":
            fr = e.findall("fraction")
            if fr:
                A = sum(float(f.get("n")) * iso[f.get("ref")][0] for f in fr) / sum(float(f.get("n")) for f in fr)
            else:
                A = float(e.find("atom").get("value"))
            Z = e.get("Z") or (iso[fr[0].get("ref")][1] if fr else None)
            sym = WD._strip(name)
            if Z is not None:
                zsym = by_z.get(int(round(float(Z))))
                if zsym is not None and abs(A - table[zsym][1]) <= ENRICHED_TOL * table[zsym][1]:
                    sym = zsym
                elif sym in table and abs(A - table[sym][1]) > ENRICHED_TOL * table[sym][1]:
                    sym = f"{sym}_A{A:.4f}"                  # the table's symbol, another isotope mix
            if sym not in table:
                zz = float(Z) if Z is not None else None
                if zz is None:
                    raise ValueError(f"element {name}: no Z")
                table[sym] = added[sym] = (zz, A)
            elem[name] = sym
        elif e.tag == "material":
            raw[name] = e
    mats = {}

    def fractions(name):
        e = raw[name]
        if e.get("Z") is not None:
            z = int(round(float(e.get("Z"))))
            sym = by_z.get(z)
            if sym is None:
                sym = f"Z{z}"
                table[sym] = added[sym] = (float(z), float(e.find("atom").get("value")))
            return {sym: 1.0}
        out = {}
        comp = e.findall("composite")
        if comp:
            w = {elem[c.get("ref")]: float(c.get("n")) * table[elem[c.get("ref")]][1] for c in comp}
            tot = sum(w.values())
            return {k: v / tot for k, v in w.items()}
        for f in e.findall("fraction"):
            n, ref = float(f.get("n")), f.get("ref")
            sub = {elem[ref]: 1.0} if ref in elem else fractions(ref)
            for k, v in sub.items():
                out[k] = out.get(k, 0.0) + n * v
        tot = sum(out.values())
        return {k: v / tot for k, v in out.items()}

    if missing_mee not in ("geant4", "skip"):
        raise ValueError(f"missing_mee: 'geant4' or 'skip', got {missing_mee!r}")
    if with_mee not in ("geant4", "sternheimer1971"):
        raise ValueError(f"with_mee: 'geant4' or 'sternheimer1971', got {with_mee!r}")
    from . import g4ionis
    for name, e in raw.items():
        d = e.find("D")
        mee = e.find("MEE")
        if d is None or (mee is None and missing_mee == "skip"):
            continue
        rho = float(d.get("value")) * _UNIT_D[d.get("unit", "g/cm3")]
        key = WD._strip(name)
        I = None if mee is None else float(mee.get("value")) * {"eV": 1.0, "keV": 1e3}[mee.get("unit", "eV")]
        if I is not None and with_mee == "sternheimer1971":
            mats[key] = HM.Material(key, rho, I, fractions(name), state="gas" if e.get("state") == "gas" else "solid",
                                    density_model="sternheimer1971")
            continue
        state = e.get("state", "undefined")
        if state not in ("solid", "liquid", "gas"):
            state = "solid" if rho > GAS_THRESHOLD else "gas"
        t, p = e.find("T"), e.find("P")
        temp = float(t.get("value")) * _UNIT_T[t.get("unit", "K")] if t is not None else g4ionis.NTP_TEMPERATURE
        pres = float(p.get("value")) * _UNIT_P_ATM[p.get("unit", "pascal")] if p is not None else 1.0
        mats[key] = g4ionis.material(key, rho, fractions(name), state=state, elements=table, temperature_K=temp,
                                     pressure_atm=pres, mee_eV=I)
    return mats, added


def materials_lookup(table, registry=None):
    """name -> Material: the registry's (default hepsimkernels.materials.get) when it has the name, else the table's
    (e.g. the materials of gdml_materials); a name in neither raises the registry's KeyError or ValueError."""
    if registry is None:
        from . import materials as HM
        registry = HM.get

    def get(name):
        try:
            return registry(name)
        except (KeyError, ValueError):
            if name in table:
                return table[name]
            raise
    return get


def _rmax(solid, solids):
    """Largest radius of a round solid [mm] (tube, cutTube, polycone, booleans of them), None for flat solids."""
    if solid.tag in ("tube", "cutTube"):
        return float(solid.get("rmax"))
    if solid.tag == "polycone":
        return max(float(z.get("rmax")) for z in solid.findall("zplane"))
    if solid.tag == "cone":
        return max(float(solid.get("rmax1", 0)), float(solid.get("rmax2", 0)))
    if solid.tag == "torus":
        return float(solid.get("rtor")) + float(solid.get("rmax"))     # without chord_tol: one ngon for both
    if solid.tag in ("subtraction", "union", "intersection"):
        r = [_rmax(solids[solid.find(k).get("ref")], solids) for k in ("first", "second")]
        r = [x for x in r if x is not None]
        return max(r) if r else None
    return None


def ngon_for(r, ngon=WD.NGON, chord_tol=None):
    """Polygon sides for a round solid of radius r: `ngon`, or with chord_tol [mm] the fewest sides (a multiple of
    4, at least 8, at most ngon) whose equal-area polygon departs from the circle by about chord_tol at most
    (r (pi / n)^2 / 2)."""
    if chord_tol is None or r is None or r <= 0:
        return ngon
    n = int(np.ceil(np.pi * np.sqrt(r / (2.0 * chord_tol)) / 4.0)) * 4
    return int(min(ngon, max(8, n)))


def subtree_pieces(gdml_path, mothers=None, bbox=None, ngon=WD.NGON, exclude=None, chord_tol=None,
                   vacuum=VACUUM_MATERIALS, exact=None, copy=None):
    """hepsimkernels.world.signed_subtree with labels, keeping the mothers' own solids: signed global convex pieces
    [(sign, 'volume|material', P, lo, hi)] of every non-vacuum volume in `mothers` (names; None: the whole world) and
    below them, each daughter subtracted from a non-vacuum mother; and the skipped placements. exclude: a regular
    expression of volume names (no pointer suffix, no copy indices) left out with everything below them, counted in
    the skipped placements as solid "excluded" (their mother is not cut by them: they count as its content).
    chord_tol: polygon sides per solid by ngon_for (default: `ngon` for every round solid). vacuum: a regular
    expression searched in material names (no pointer suffix) that make no pieces. exact: a volume name left out with
    everything below it, that still cuts its mother (an exact model owns its content). copy: leaf()'s copy-index
    pattern for volume names. Placements by reference (positionref, rotationref), scaled ones, ones with an unknown
    unit and assembly placements are not followed: they are counted in the skipped placements as "placement" or
    "assembly". Lengths in mm (a solid in other units is skipped as unsupported)."""
    root = ET.parse(gdml_path).getroot()
    vols = {v.get("name"): v for v in root.find("structure").findall("volume")}
    solids = {x.get("name"): x for x in root.find("solids")}
    vac = re.compile(vacuum)
    want = None if mothers is None else ({mothers} if isinstance(mothers, str) else set(mothers))
    out, skipped = [], {}
    skip = None if not exclude else re.compile(exclude)

    def emit(local, R, t, key, sign):
        for sg, P, lo, hi in WD._move(local, R, t):
            if bbox is not None and (np.any(hi < bbox[0]) or np.any(lo > bbox[1])):
                continue
            out.append((sg * sign, key, P, lo, hi))

    def walk(lv, R, t, inside, mkey):
        for pv in vols[lv].findall("physvol"):
            child = pv.find("volumeref").get("ref")
            n = _leaf(child, copy)
            pos, Rl = _position(pv.find("position")), _rotation(pv.find("rotation"))
            if child not in vols or pos is None or Rl is None or \
                    any(pv.find(k) is not None for k in ("positionref", "rotationref", "scale", "scaleref")):
                k = (n, "assembly" if child not in vols else "placement", "")
                skipped[k] = skipped.get(k, 0) + 1
                continue
            R2, t2 = R @ Rl, R @ pos + t
            ins = inside or (want is not None and n in want)
            key = None
            if ins and exact is not None and n == exact:
                if mkey is not None:                     # the exact volume cuts a material mother
                    mat = WD._strip(vols[child].find("materialref").get("ref"))
                    solid = solids[vols[child].find("solidref").get("ref")]
                    local = signed_local(solid, solids, ngon_for(_rmax(solid, solids), ngon, chord_tol), chord_tol)
                    if local is None:
                        k = (n, solid.tag, mat)
                        skipped[k] = skipped.get(k, 0) + 1
                    else:
                        emit(local, R2, t2, mkey, -1)
                continue
            if ins and skip is not None and skip.fullmatch(n):
                k = (n, "excluded", WD._strip(vols[child].find("materialref").get("ref")))
                skipped[k] = skipped.get(k, 0) + 1
                continue
            if ins:
                mat = WD._strip(vols[child].find("materialref").get("ref"))
                solid = solids[vols[child].find("solidref").get("ref")]
                local = signed_local(solid, solids, ngon_for(_rmax(solid, solids), ngon, chord_tol), chord_tol)
                key = None if vac.search(mat) else f"{n}|{mat}"
                if local is None:
                    if key is not None or mkey is not None:
                        k = (n, solid.tag, mat)
                        skipped[k] = skipped.get(k, 0) + 1
                else:
                    if key is not None:
                        emit(local, R2, t2, key, 1)
                    if mkey is not None:
                        emit(local, R2, t2, mkey, -1)
            walk(child, R2, t2, ins, key)

    walk(root.find("setup/world").get("ref"), np.eye(3), np.zeros(3), want is None, None)
    return out, skipped
