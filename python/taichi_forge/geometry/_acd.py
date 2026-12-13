"""Opt-in convex decomposition. Partition one embedded oriented shell, with optional bounded filling.

The input and output share length units. No welding, repairs, probe knowledge or
implicit float32 conversion. SciPy is optional until a hull is requested.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd, isfinite

import numpy as np
from taichi_forge.geometry._topology import SurfaceTopology


@dataclass(frozen=True)
class Piece:
    vertices: np.ndarray
    triangles: np.ndarray
    source_faces: tuple  # positive-area fragments, including those hidden by a merge
    cuts: tuple  # (source triangle ID, retained sign wrt its oriented plane)


@dataclass(frozen=True)
class Partition:
    status: str
    reason: str
    scale: float
    pieces: tuple = ()
    nodes: int = 0
    voids: int = 0
    merged: int = 0
    planned: int = 0
    fallback: int = 0


class _Unresolved(Exception):
    pass


# Primitive homogeneous integers. Positive last coordinate for points.
def _primitive(x):
    g = gcd(*x)
    if not g:
        raise ValueError("degenerate triangle")
    return tuple(v // g for v in x)


def _neg(x):
    return tuple(-v for v in x)


def _dot(a, b):
    xyz = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    return xyz + a[3] * b[3] if len(a) == 4 else xyz


def _cross(a, b):
    x, y, z = a
    i, j, k = b
    return y * k - z * j, z * i - x * k, x * j - y * i


def _delta(a, b):
    return tuple(a[i] * b[3] - b[i] * a[3] for i in range(3))


def _plane(a, b, c):
    n = _cross(_delta(b, a), _delta(c, a))
    return _primitive((*[v * a[3] for v in n], -_dot(n, a)))


def _key(p):
    return max(p, _neg(p))


def _lift(x):
    ratios = [float(t).as_integer_ratio() for t in x]
    w = max(d for _, d in ratios)
    return _primitive((*[n * (w // d) for n, d in ratios], w))


def _xyz(a):
    return tuple(F(x, a[3]) for x in a[:3])


def _clip(poly, p):
    """Closed negative side. Preserve point and segment intersections for admission."""
    if not poly:
        return ()
    out = []
    a = poly[-1]
    da = _dot(a, p)
    for b in poly:
        db = _dot(b, p)
        if da * db < 0:
            out.append(_primitive(tuple(abs(db) * x + abs(da) * y for x, y in zip(a, b))))
        if db <= 0:
            out.append(b)
        a, da = b, db
    return tuple(dict.fromkeys(out))


def _embedded(points, faces, polygons, planes):
    # Exact triangle/triangle intersection by clipping to the second triangle's
    # infinite prism, then to its plane. Adjacent contacts may use only shared IDs.
    lo, hi = points[faces].min(1), points[faces].max(1)
    for j, tri in enumerate(polygons):
        n = planes[j][:3]
        walls = []
        for a, b in zip(tri, tri[1:] + tri[:1]):
            m = _cross(_delta(b, a), n)
            walls.append((*[v * a[3] for v in m], -_dot(m, a)))
        overlap = np.all((lo[:j] <= hi[j]) & (hi[:j] >= lo[j]), axis=1)
        for i in np.flatnonzero(overlap):
            shared = set(polygons[i]) & set(tri)
            test = _clip(_clip(polygons[i], planes[j]), _neg(planes[j]))
            for wall in walls:
                test = _clip(test, wall)
            if any(q not in shared for q in test):
                raise ValueError(f"self-intersection at faces {i}, {j}")


def _ring(points, plane):
    # Exact planar monotone chain, oriented to the given outward normal.
    k = max(range(3), key=lambda i: abs(plane[i]))
    i, j = (k + 1) % 3, (k + 2) % 3
    pts = sorted(set(points), key=lambda p: (F(p[i], p[3]), F(p[j], p[3])))

    def half(seq):
        stack = []
        for p in seq:
            while len(stack) >= 2:
                a, b = stack[-2:]
                if _cross(_delta(b, a), _delta(p, a))[k] > 0:
                    break
                stack.pop()
            stack.append(p)
        return stack[:-1]

    ring = tuple(half(pts) + half(reversed(pts)))
    if len(ring) < 3:
        raise _Unresolved("flat section")
    return ring if plane[k] > 0 else ring[::-1]


def _vertices(cell):
    return sorted({q for poly in cell.values() for q in poly})


def _mesh(cell):
    vertices = _vertices(cell)
    ids = {q: i for i, q in enumerate(vertices)}
    faces = [(ids[poly[0]], ids[a], ids[b]) for poly in cell.values() for a, b in zip(poly[1:], poly[2:])]
    return vertices, np.array(faces, dtype=np.int32)


def _six_volume(polys):
    v = F(0)
    for poly in polys:
        a = poly[0]
        for b, c in zip(poly[1:], poly[2:]):
            v += F(_dot(a[:3], _cross(b[:3], c[:3])), a[3] * b[3] * c[3])
    return v


def _check(cell):
    verts, faces = _mesh(cell)
    if any(_plane(*poly[:3]) != p for p, poly in cell.items()):
        raise _Unresolved("facet orientation")
    if any(_dot(q, p) > 0 for p in cell for q in verts):
        raise _Unresolved("non-supporting facet")
    topo = SurfaceTopology(len(verts), faces)
    comps = topo.diagnostics.components
    if len(comps) != 1 or not comps[0].volume_applicable or _six_volume(cell.values()) <= 0:
        raise _Unresolved("invalid hull topology or orientation")


def _hull(points):
    from scipy.spatial import ConvexHull, QhullError

    verts = sorted(set(points))
    x = np.array([_xyz(a) for a in verts], dtype=float)
    scale = np.ptp(x, axis=0).max()
    if not isfinite(scale) or scale <= 0:
        raise _Unresolved("unresolved scale")
    try:
        facets = ConvexHull((x - x.min(0)) / scale).simplices
    except QhullError as err:
        raise _Unresolved("hull precision") from err
    # Qhull suggests planes only. Reconstruct co-planar facets and verify every
    # support and the complete closed hull on the stored coordinates.
    planes = set()
    for row in facets:
        p = _plane(*(verts[i] for i in row))
        if any(_dot(p, v) > 0 for v in verts):
            p = _neg(p)
        if any(_dot(p, v) > 0 for v in verts):
            raise _Unresolved("ambiguous hull plane")
        planes.add(p)
    cell = {p: _ring([q for q in verts if not _dot(q, p)], p) for p in sorted(planes)}
    _check(cell)
    return cell


def _child(cell, p):
    result = {}
    cap = set()
    for plane, poly in cell.items():
        section = _clip(poly, p)
        cap.update(q for q in section if not _dot(q, p))
        if len(section) >= 3:
            result[plane] = section
    result[p] = _ring(cap, p)
    return result


def _distance2(a, b):
    d = _delta(a, b)
    return F(_dot(d, d), (a[3] * b[3]) ** 2)


def _covered(voids, full, limit):
    # If each vertex of an empty cell is close to the SAME convex subset
    # of material, convex interpolation extends the bound to the whole cell.
    # Vertex witnesses suffice. Failure to find them proves nothing.
    for hole in voids:
        if not any(all(any(_distance2(a, b) <= limit for b in region) for a in hole) for region in full):
            return False
    return True


def _check_packed_sections(pieces, planes):
    """Reject a bent shared cut after f32 packing, including T junctions.

    This screens a seam failure. It does not certify a surface Hausdorff bound.
    """
    sections = {}
    for cell, _, cuts in pieces:
        verts = _vertices(cell)
        for k, (source, side) in enumerate(cuts):
            sides = sections.setdefault((cuts[:k], source), {})
            sides.setdefault(side, set()).update(q for q in verts if not _dot(planes[source], q))
    for (_, source), sides in sections.items():
        if not all(sides.get(s) for s in (-1, 1)):
            continue
        wall = sides[1] | sides[-1]
        pts = sorted(set(_lift(np.array(_xyz(q), dtype=np.float32)) for q in wall))
        if len(pts) != len(wall):
            raise _Unresolved(f"collapsed f32 section at face {source}")
        if len(pts) < 4:
            continue
        a, b = pts[:2]
        for c in pts[2:]:
            if any(_cross(_delta(b, a), _delta(c, a))):
                p = _plane(a, b, c)
                if any(_dot(p, q) for q in pts):
                    raise _Unresolved(f"nonplanar f32 section at face {source}")
                break


def _emit(cell, sources, cuts, budget, dtype):
    verts, faces = _mesh(cell)
    x = np.array([_xyz(a) for a in verts], dtype=dtype)
    rounded = list(map(_lift, x))
    if rounded != verts:
        if any(_distance2(a, b) > budget**2 for a, b in zip(verts, rounded)):
            raise _Unresolved("output rounding budget")
        # A displacement bound on generating vertices bounds both hulls.
        cell = _hull(rounded)
        verts, faces = _mesh(cell)
        x = np.array([_xyz(a) for a in verts], dtype=dtype)
    else:
        _check(cell)
    x.setflags(write=False)
    faces.setflags(write=False)
    return Piece(x, faces, tuple(sorted(sources)), cuts)


def _cost(plane, fragments, reflex):
    left = right = split = coincident = 0
    for poly in fragments.values():
        s = [_dot(q, plane) for q in poly]
        a, b = min(s) < 0, max(s) > 0
        left += a
        right += b
        split += a and b
        coincident += not (a or b)
    return plane not in reflex, -coincident, sum(v != 0 for v in plane[:3]), split, max(left, right), plane


def partition(
    topology,
    positions,
    *,
    max_pieces,
    max_error=0.0,
    max_nodes=127,
    strategy="cost",
    search=None,
    output_dtype=np.float64,
):
    """Conservative occupied-set approximation of one outward closed shell.

    On acceptance both directed distances are <= max_error in input units.
    Request the actual consumer dtype here. A later downcast invalidates
    both the displacement check and the float32 shared-section screen.
    Optional CutSearch ranks cuts on the initialized backend. Only real
    intersecting boundary planes are eligible, regardless of score precision.
    This is not a surface, clearance, mass or contact guarantee. A node limit
    or a missed piece budget is inconclusive, never proof of infeasibility.
    """
    if output_dtype not in (np.float32, np.float64):
        raise ValueError("use float32 or float64 output")
    if search is not None and strategy != "cost":
        raise ValueError("device planning requires the cost strategy")
    if strategy not in ("first", "cost") or not isfinite(max_error) or max_error < 0:
        raise ValueError("invalid strategy or error budget")
    if any(type(n) is not int or n < 1 for n in (max_pieces, max_nodes)):
        raise ValueError("positive integer limits required")
    x = np.asarray(positions)
    if x.dtype not in (np.float32, np.float64) or x.shape != (topology.vertex_count, 3) or not np.isfinite(x).all():
        raise ValueError("expected finite float32/64 vertex triples")
    x = x.astype(float)
    t = topology.triangles
    nodes = planned = fallback = 0
    with np.errstate(over="ignore"):
        scale = float(np.ptp(x, axis=0).max()) if len(x) else 0.0
    if not isfinite(scale):
        return Partition("inconclusive", "rescale coordinates", scale)
    budget = F(float(max_error)) / 2
    try:
        comps = topology.diagnostics.components
        if len(comps) != 1 or not comps[0].volume_applicable or len(topology.diagnostics.isolated):
            raise ValueError("one consistently wound closed manifold required")
        points = list(map(_lift, x))
        if len(set(points)) != len(points):
            raise ValueError("coincident vertices")
        polys = [tuple(points[i] for i in row) for row in t]
        planes = [_plane(*poly) for poly in polys]
        volume = _six_volume(polys)
        if volume <= 0:
            raise ValueError("nonpositive oriented volume")
        _embedded(x, t, polys, planes)
        root = _hull(points)
        reflex = set()
        for i, neighbors in enumerate(topology.incidence.adjacent):
            for j in neighbors:
                if any(_dot(planes[i], q) > 0 for q in polys[j]):
                    reflex.add(_key(planes[i]))
        source = {_key(p): i for i, p in enumerate(planes)}
        candidates = sorted(set(source) - {_key(p) for p in root}, key=lambda p: (p not in reflex, p))
        plan = None
        if search is not None and candidates:
            if len(t) > search.capacity[0] or len(candidates) > search.capacity[1]:
                raise _Unresolved("search capacity exceeded")
            plan = search.plan(x, t, candidates, reflex, scale)

        def visit(cell, fragments, path, node):
            nonlocal nodes, planned, fallback
            nodes += 1
            if nodes > max_nodes or len(path) > 96:
                raise _Unresolved("search budget")
            choices = {_key(planes[i]) for i in fragments if planes[i] not in cell and _neg(planes[i]) not in cell}
            if not choices:
                # No piece of the input boundary cuts the open cell. A
                # positive-area patch on its wall determines membership.
                signs = {planes[i] in cell for i in fragments}
                if len(signs) != 1:
                    raise _Unresolved("cell without consistent boundary witness")
                if signs.pop():
                    return [(cell, tuple(fragments), path)], [_vertices(cell)], [], _six_volume(cell.values()), 0
                return [], [], [_vertices(cell)], F(0), 0
            proposal = None
            if plan is not None and 0 <= node < len(plan) and plan[node] >= 0:
                proposal = candidates[plan[node]]
            if proposal in choices:
                p = proposal
                planned += 1
            else:
                # Invalidate the entire speculative subtree on disagreement.
                node = -1
                fallback += int(plan is not None)
                p = min(choices) if strategy == "first" else min(choices, key=lambda q: _cost(q, fragments, reflex))
            leaves, full, voids = [], [], []
            total = F(0)
            material = F(0)
            merged = 0
            for plane, sign in ((p, -1), (_neg(p), 1)):
                part = _child(cell, plane)
                total += _six_volume(part.values())
                clipped = {}
                for i, poly in fragments.items():
                    patch = _clip(poly, plane)
                    if len(patch) >= 3:
                        clipped[i] = patch
                children, inside, outside, v, count = visit(
                    part,
                    clipped,
                    path + ((source[p], sign if planes[source[p]] == p else -sign),),
                    2 * node + (1 if sign < 0 else 2) if node >= 0 else -1,
                )
                leaves.extend(children)
                full.extend(inside)
                voids.extend(outside)
                material += v
                merged += count
            if total != _six_volume(cell.values()):
                raise _Unresolved("cut volume mismatch")
            if full and voids and budget and _covered(voids, full, budget**2):
                leaves = [(cell, tuple(fragments), path)]
                merged = 1
            return leaves, full, voids, material, merged

        pieces, _, holes, material, merged = visit(root, dict(enumerate(polys)), (), 0)
        if material != volume:
            raise _Unresolved("material volume mismatch")
        if len(pieces) > max_pieces:
            return Partition(
                "inconclusive",
                f"found {len(pieces)} pieces over budget",
                scale,
                (),
                nodes,
                len(holes),
                0,
                planned,
                fallback,
            )
        if output_dtype == np.float32:
            if np.max(abs(x)) > np.finfo(np.float32).max:
                raise _Unresolved("f32 output range")
            _check_packed_sections(pieces, planes)
        result = tuple(_emit(*item, budget, output_dtype) for item in pieces)
        return Partition(
            "accepted",
            "bounded fill" if merged else "partition",
            scale,
            result,
            nodes,
            len(holes),
            merged,
            planned,
            fallback,
        )
    except _Unresolved as e:
        return Partition("inconclusive", str(e), scale, (), nodes, 0, 0, planned, fallback)
    except ValueError as e:
        return Partition("rejected", str(e), scale, (), nodes)
