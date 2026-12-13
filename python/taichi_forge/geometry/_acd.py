"""Opt-in convex decomposition. Partition one embedded oriented shell, with optional bounded filling.

The input and output share length units. No welding, repairs, probe knowledge or
implicit float32 conversion. SciPy is optional until a hull is requested.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd, isfinite

import numpy as np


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


def _pairs(lo, hi):
    """Sweep the axis with fewest interval overlaps, including touching boxes."""
    n = len(lo)
    if n < 2:
        return
    ids = np.arange(n)
    best = None
    for k in range(3):
        order = np.argsort(lo[:, k], kind="stable")
        ends = np.searchsorted(lo[order, k], hi[order, k], side="right")
        offsets = np.cumsum(ends - ids - 1, dtype=np.int64)
        if best is None or offsets[-1] < best[0]:
            best = (offsets[-1], order, offsets, ends)
    total, order, offsets, ends = best
    # Bound temporary storage even for a dense set of coplanar triangles.
    for start in range(0, total, 65536):
        pos = np.arange(start, min(total, start + 65536), dtype=np.int64)
        row = np.searchsorted(offsets, pos, side="right")
        a, b = order[row], order[ends[row] - (offsets[row] - pos)]
        keep = np.all((lo[a] <= hi[b]) & (lo[b] <= hi[a]), axis=1)
        yield a[keep], b[keep]


def _embedded(points, faces, polygons, planes):
    # For a validated oriented manifold the common edge already accounts
    # for the entire intersection unless the two triangles fold back onto
    # the same half-plane. Compare primitive normals, not rounded angles.
    xyz = points[faces]
    lo, hi = xyz.min(1), xyz.max(1)
    for left, right in _pairs(lo, hi):
        # Interval contact on a coordinate forces any common point onto
        # the corresponding exposed vertex or edge of each triangle.
        touch = (lo[left] == hi[right]) | (hi[left] == lo[right])
        known = np.zeros(len(left), dtype=bool)
        coords = np.maximum(lo[left], lo[right])
        for i, j in ((left, right), (right, left)):
            viable = np.all(~touch[:, None, :] | (xyz[i] == coords[:, None, :]), axis=2)
            common = np.any(faces[i, :, None] == faces[j, None, :], axis=2)
            known |= np.all(~viable | common, axis=1)
        for i, j in zip(left[~known].tolist(), right[~known].tolist()):
            tri, other = polygons[i], polygons[j]
            shared = set(tri).intersection(other)
            pi, pj = planes[i], planes[j]
            if len(shared) == 2:
                if pi == _neg(pj):
                    raise ValueError(f"self-intersection at faces {i}, {j}")
                continue
            # A plane on which only the shared corner lies proves the
            # intersection is confined to that corner. Without a common
            # corner require strictly one-sided vertices.
            a, b, c = tri
            da, db, dc = _dot(a, pj), _dot(b, pj), _dot(c, pj)
            if min(da, db, dc) > 0 or max(da, db, dc) < 0:
                continue
            if shared:
                if da * db > 0 or db * dc > 0 or dc * da > 0:
                    continue
                a, b, c = other
                da, db, dc = _dot(a, pi), _dot(b, pi), _dot(c, pi)
                if da * db > 0 or db * dc > 0 or dc * da > 0:
                    continue
            test = _clip(_clip(tri, pj), _neg(pj))
            for a, b in zip(other, other[1:] + other[:1]):
                m = _cross(_delta(b, a), pj[:3])
                wall = (*[v * a[3] for v in m], -_dot(m, a))
                test = _clip(test, wall)
                if not test or (len(test) == 1 and test[0] in shared):
                    break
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
    # Accumulate numerators by denominator before constructing Fractions.
    terms = {}
    for poly in polys:
        a = poly[0]
        for b, c in zip(poly[1:], poly[2:]):
            den = a[3] * b[3] * c[3]
            terms[den] = terms.get(den, 0) + _dot(a[:3], _cross(b[:3], c[:3]))
    return sum((F(num, den) for den, num in terms.items()), F(0))


def _check(cell):
    # Internal cells have one strictly convex ring per supporting plane.
    # Check closure directly on the rings before fan triangulation. Each
    # directed edge occurs once and each vertex link must be one cycle.
    links = {}
    for plane, poly in cell.items():
        if _plane(*poly[:3]) != plane:
            raise _Unresolved("facet orientation")
        for j, v in enumerate(poly):
            link = links.setdefault(v, {})
            a, b = poly[j - 1], poly[(j + 1) % len(poly)]
            if a in link:
                raise _Unresolved("duplicate hull edge")
            link[a] = b
    for vertex, link in links.items():
        if len(link) < 3 or any(_dot(vertex, p) > 0 for p in cell):
            raise _Unresolved("non-supporting facet or incomplete vertex")
        seed = next(iter(link))
        q = seed
        for i in range(len(link)):
            q = link.get(q)
            if q is None or (q == seed) != (i == len(link) - 1):
                raise _Unresolved("invalid vertex link")
    seen = set()
    todo = [next(iter(links))]
    while todo:
        v = todo.pop()
        if v not in seen:
            seen.add(v)
            todo.extend(links[v])
    if len(seen) != len(links) or _six_volume(cell.values()) <= 0:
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
        planes.add(_key(p))
    cell = {}
    for p in planes:
        signs = [_dot(p, v) for v in verts]
        if max(signs) > 0:
            if min(signs) < 0:
                raise _Unresolved("ambiguous hull plane")
            p = _neg(p)
        cell[p] = _ring([q for q, d in zip(verts, signs) if d == 0], p)
    _check(cell)
    return dict(sorted(cell.items()))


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


def _choose(choices, fragments, reflex):
    if len(choices) == 1:
        return next(iter(choices))
    if len(fragments) < 48:
        return min(choices, key=lambda q: _cost(q, fragments, reflex))
    # Each vertex is shared by several clipped source fragments. Evaluate
    # its exact sign once per plane, then OR corner flags by fragment.
    ids = {}
    rows = []
    offsets = []
    for poly in fragments.values():
        offsets.append(len(rows))
        for q in poly:
            rows.append(ids.setdefault(q, len(ids)))
    offsets = np.asarray(offsets, dtype=np.intp)
    rows = np.asarray(rows, dtype=np.intp)

    def rank(p):
        signs = np.fromiter((1 if (d := _dot(q, p)) < 0 else 2 if d else 0 for q in ids), np.uint8, count=len(ids))
        masks = np.bitwise_or.reduceat(signs[rows], offsets)
        same, left, right, both = np.bincount(masks, minlength=4)
        return p not in reflex, -same, sum(x != 0 for x in p[:3]), both, max(left, right) + both, p

    return min(choices, key=rank)


def _strict_hull(x, triangles, planes, dtype):
    """Certify an already indexed simplicial hull, or defer to exact admission.

    Every triangle has to be an exposed facet with no other stored point on
    its plane. A closed 2-manifold subset of these facets covers the whole
    hull: every edge has both incident facets and the hull dual is connected.
    This rules out crossings too. Never use the shortcut after lossy packing.
    """
    if len(set(planes)) != len(planes):
        return None
    magnitude = max(1.0, float(np.max(np.abs(x))))
    if magnitude > np.finfo(dtype).max or magnitude > np.finfo(float).max / 16:
        return None
    packed = x.astype(dtype, copy=True)
    if not np.array_equal(packed, x):
        return None

    # Exact integer normal divided by its largest component. For coordinates
    # bounded by M >= 1 and normal components bounded by 1, errors in the
    # rounded ratios, differences, products and two sums are respectively
    # <= 6, 6, 6, 12 times eps*M to first order. Double that total and defer
    # any ambiguous comparison, including underflow, to the general builder.
    guard = 64 * np.finfo(float).eps * magnitude
    step = max(1, 131072 // len(x))
    for start in range(0, len(planes), step):
        faces = triangles[start : start + step]
        normals = []
        for a, b, c, _ in planes[start : start + step]:
            den = max(abs(a), abs(b), abs(c))
            normals.append((a / den, b / den, c / den))
        anchors = x[faces[:, 0]]
        n = np.asarray(normals)
        signed = (x[None, :, 0] - anchors[:, None, 0]) * n[:, None, 0]
        for k in (1, 2):
            signed += (x[None, :, k] - anchors[:, None, k]) * n[:, None, k]
        signed[np.arange(len(faces))[:, None], faces] = -np.inf
        if not np.all(signed < -guard):
            return None
    packed.setflags(write=False)
    indices = triangles.copy()
    indices.setflags(write=False)
    return Piece(packed, indices, tuple(range(len(triangles))), ())


def _admit(topology, x, t):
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
    return points, polys, planes, volume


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
    Use strategy="prism" for a constant section extruded along a coordinate
    axis, or "prism-triangles" to keep the cap triangles separate. These modes
    require lossless output, use no search tree and return inconclusive on a
    mismatch. Retrying the general builder is an explicit caller decision.
    Use strategy="sections" for short mesh-edge cycles separating varying
    sections. max_nodes limits local hulls. Only exactly representable inputs
    are supported. SectionPiece records neighbor cycles and a verified error
    bound. A failed certificate returns no geometry.
    Optional CutSearch ranks cuts on the initialized backend. Only real
    intersecting boundary planes are eligible, regardless of score precision.
    This is not a surface, clearance, mass or contact guarantee. A node limit
    or a missed piece budget is inconclusive, never proof of infeasibility.
    """
    if output_dtype not in (np.float32, np.float64):
        raise ValueError("use float32 or float64 output")
    if search is not None and strategy != "cost":
        raise ValueError("device planning requires the cost strategy")
    extrusion = strategy in ("prism", "prism-triangles")
    if (not extrusion and strategy not in ("first", "cost", "sections")) or not isfinite(max_error) or max_error < 0:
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
        points, polys, planes, volume = _admit(topology, x, t)
        if extrusion:
            from ._acd_extrusion import _partition

            _embedded(x, t, polys, planes)
            if np.max(np.abs(x)) > np.finfo(output_dtype).max or not np.array_equal(x, x.astype(output_dtype)):
                raise _Unresolved("lossy prism packing")
            reason = "expected two cap levels"
            for axis in range(3):
                if len(np.unique(x[:, axis])) == 2:
                    try:
                        return _partition(
                            points, polys, planes, volume, axis, scale, max_pieces, output_dtype, strategy == "prism"
                        )
                    except _Unresolved as exc:
                        reason = str(exc)
            raise _Unresolved(reason)
        if strategy == "sections":
            from ._acd_sections import _partition

            _embedded(x, t, polys, planes)
            return _partition(x, t, points, volume, scale, max_pieces, max_nodes, max_error, output_dtype)
        direct = _strict_hull(x, t, planes, output_dtype)
        if direct is not None:
            return Partition("accepted", "partition", scale, (direct,), 1)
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
                p = min(choices) if strategy == "first" else _choose(choices, fragments, reflex)
            leaves, full, voids = [], [], []
            total = F(0)
            material = F(0)
            merged = 0
            halves = ({}, {})
            # Classify each patch once, preserving the uncut tuple. Do
            # rational intersection work only for strict straddlers.
            heights = {}
            get = heights.get
            for i, poly in fragments.items():
                neg = pos = False
                for q in poly:
                    h = get(q)
                    if h is None:
                        h = heights[q] = _dot(p, q)
                    neg |= h < 0
                    pos |= h > 0
                if neg and pos:
                    halves[0][i] = _clip(poly, p)
                    halves[1][i] = _clip(poly, _neg(p))
                else:
                    if not pos:
                        halves[0][i] = poly
                    if not neg:
                        halves[1][i] = poly
            for plane, sign, clipped in ((p, -1, halves[0]), (_neg(p), 1, halves[1])):
                part = _child(cell, plane)
                total += _six_volume(part.values())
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
