"""Certified virtual triangles for local sections on a construction copy."""

from dataclasses import dataclass, replace
from itertools import chain
from math import gcd

import numpy as np

from .._core.closed_surface import _checked_shell
from .._core.homogeneous import _clip, _cross, _dot, _plane, _primitive, _Unresolved
from .acd_extrusion import _boundary
from .acd_sections import SectionBuilder, SectionPiece, _edges


@dataclass(frozen=True)
class Fragment:
    """A positive-area source patch, before any displacement.

    Each triple is a homogeneous barycentric point in the original
    triangle's corner order. Divide by its sum for interpolation.
    """

    source: int
    face: int
    weights: tuple


@dataclass(frozen=True)
class MappedPiece(SectionPiece):
    construction_faces: tuple
    fragments: tuple


@dataclass(frozen=True)
class Limits:
    max_vertices: int = 2048
    candidates: int = 32768
    fragments: int = 32768

    def __post_init__(self):
        if any(type(k) is not int or k < 1 for k in (self.max_vertices, self.candidates, self.fragments)):
            raise ValueError("positive integer overlay limits required")


def _regions(rows, planes):
    owner = {e: i for i, t in enumerate(rows) for e in _edges(t)}
    seen = set()
    for i in range(len(rows)):
        if i in seen:
            continue
        queue = [i]
        seen.add(i)
        region = []
        while queue:
            f = queue.pop()
            region.append(f)
            for a, b in _edges(rows[f]):
                j = owner[b, a]
                if j not in seen and planes[j] == planes[f]:
                    queue.append(j)
                    seen.add(j)
        yield sorted(region)


def _axes(plane):
    k = max(range(3), key=lambda i: abs(plane[i]))
    ij = ((k + 1) % 3, (k + 2) % 3)
    return ij if plane[k] > 0 else ij[::-1]


def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _domain(x, edges, plane, xy, limit):
    """Qhull only proposes a triangulation. Require every directed constraint."""
    from scipy.spatial import Delaunay, QhullError

    ids = sorted({a for a, b in edges}, key=xy.__getitem__)
    if len(ids) > limit:
        raise _Unresolved("planar vertex budget")
    if len(ids) == 3:
        links = dict(edges)
        a = ids[0]
        return [(a, links[a], links[links[a]])]
    uv = x[ids][:, _axes(plane)]
    try:
        tri = Delaunay((uv - uv.min(0)) / np.ptp(uv, axis=0).max()).simplices
    except QhullError as exc:
        raise _Unresolved("planar proposal precision") from exc
    cells = []
    owner = {}
    for face in tri:
        a, b, c = (ids[k] for k in face)
        turn = _orient(xy[a], xy[b], xy[c])
        if not turn:
            raise _Unresolved("flat virtual face")
        row = (a, b, c) if turn > 0 else (a, c, b)
        for edge in _edges(row):
            if edge in owner:
                raise _Unresolved("overlapping proposal edges")
            owner[edge] = len(cells)
        cells.append(row)
    if not edges.issubset(owner):
        raise _Unresolved("missing constrained edge")
    todo = [owner[e] for e in edges]
    used = set()
    while todo:
        i = todo.pop()
        if i in used:
            continue
        used.add(i)
        for a, b in _edges(cells[i]):
            if (a, b) not in edges:
                if (b, a) not in owner:
                    raise _Unresolved("open domain")
                todo.append(owner[b, a])
    result = [cells[i] for i in sorted(used)]
    if _boundary(result) != edges:
        raise _Unresolved("changed planar perimeter")
    return result


_UNIT = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def _overlay(source, target):
    # Clipping in source barycentric coordinates needs no rounded 3D
    # intersection points, even for rational intersections of f32 edges.
    poly = _UNIT
    for u, v in _edges(target):
        half = tuple(-_orient(u, v, p) for p in source)
        poly = _clip(poly, half)
        if len(poly) < 3:
            return ()
    return poly


def _pairs(x, source, target, axes):
    a = x[np.asarray(source)][:, :, axes]
    b = x[np.asarray(target)][:, :, axes]
    lo = a.min(1)
    hi = a.max(1)
    for j, (lower, upper) in enumerate(zip(b.min(1), b.max(1))):
        # Positive area requires positive coordinate overlap on both axes.
        for i in np.flatnonzero(((lo < upper) & (hi > lower)).all(1)).tolist():
            yield i, j


def _tile(polys):
    """Verify a tiling of a unit barycentric triangle by oriented chains."""
    if len(polys) == 1 and polys[0] == _UNIT:
        return
    interior = set()
    sides = [{} for _ in range(3)]
    for poly in polys:
        if len(set(poly)) != len(poly) or len(poly) < 3 or any(min(v) < 0 or gcd(*v) != 1 for v in poly):
            raise _Unresolved("invalid barycentric polygon")
        for a, b in _edges(poly):
            normal = _cross(a, b)
            if any(_dot(normal, q) <= 0 for q in poly if q != a and q != b):
                raise _Unresolved("invalid patch orientation")
            for k in range(3):
                if a[k] == b[k] == 0:
                    if a in sides[k] or normal[k] <= 0:
                        raise _Unresolved("repeated or reversed boundary span")
                    sides[k][a] = b
                    break
            else:
                if (b, a) in interior:
                    interior.remove((b, a))
                elif (a, b) in interior:
                    raise _Unresolved("duplicate interior edge")
                else:
                    interior.add((a, b))
    if interior:
        raise _Unresolved("unpaired patch edges")
    for k, links in enumerate(sides):
        p = _UNIT[(k + 1) % 3]
        while p in links:
            p = links.pop(p)
        if links or p != _UNIT[(k + 2) % 3]:
            raise _Unresolved("incomplete patch boundary")


def _transfer(src, dst, weights):
    # Each row is a linear form on source weights. Common denominators
    # disappear when normalizing the three signed subareas.
    forms = [tuple(_orient(a, b, v) for v in src) for a, b in _edges(dst[1:] + dst[:1])]
    return tuple(_primitive(tuple(_dot(form, q) for form in forms)) for q in weights)


def _chart(points, vertices, plane):
    i, j = _axes(plane)
    w = max(points[k][3] for k in vertices)
    return {k: (points[k][i] * (w // points[k][3]), points[k][j] * (w // points[k][3])) for k in vertices}


def _verify(points, source, target, fragments):
    """Independently re-express every patch on both triangles and check both covers."""
    left = [[] for row in source]
    right = [[] for row in target]
    planes = [_plane(*(points[k] for k in row)) for row in source]
    other = [_plane(*(points[k] for k in row)) for row in target]
    seen = set()
    for f in fragments:
        i, j = f.source, f.face
        if not (0 <= i < len(left) and 0 <= j < len(right)) or (i, j) in seen:
            raise _Unresolved("duplicate or unknown patch")
        seen.add((i, j))
        if planes[i] != other[j]:
            raise _Unresolved("patch moved off source plane")
        if source[i] == target[j] and f.weights == _UNIT:
            mapped = _UNIT
        else:
            chart = _chart(points, source[i] + target[j], planes[i])
            a, b = (tuple(map(chart.__getitem__, tri)) for tri in (source[i], target[j]))
            mapped = _transfer(a, b, f.weights)
        left[i].append(f.weights)
        right[j].append(mapped)
    for polys in chain(left, right):
        _tile(polys)


def _remesh(x, t, points, planes, limits):
    source = [tuple(row) for row in t.tolist()]
    target = []
    fragments = []
    pairs = domains = 0
    for ids in _regions(source, planes):
        rows = [source[i] for i in ids]
        base = len(target)
        if len(ids) <= 2:
            target.extend(rows)
            fragments.extend(Fragment(i, base + j, _UNIT) for j, i in enumerate(ids))
        else:
            plane = planes[ids[0]]
            edges = _boundary(rows)
            xy = _chart(points, set(chain.from_iterable(rows)), plane)
            cells = _domain(x, edges, plane, xy, limits.max_vertices)
            domains += 1
            target.extend(cells)
            for i, j in _pairs(x, rows, cells, _axes(plane)):
                pairs += 1
                if pairs > limits.candidates:
                    raise _Unresolved("overlay candidate budget")
                weights = _overlay(tuple(map(xy.__getitem__, rows[i])), tuple(map(xy.__getitem__, cells[j])))
                if weights:
                    fragments.append(Fragment(ids[i], base + j, weights))
                    if len(fragments) > limits.fragments:
                        raise _Unresolved("fragment budget")
        if len(fragments) > limits.fragments:
            raise _Unresolved("fragment budget")
    _verify(points, source, target, fragments)
    return target, fragments, pairs, domains


class CrossSections(SectionBuilder):
    """Opt-in virtual edges on exactly coplanar regions of one admitted shell."""

    def __init__(self, topology, positions, *, max_error, limits=Limits()):
        x, source, points, planes, volume = _checked_shell(topology, positions, max_error)
        target, fragments, pairs, domains = _remesh(x, source, points, planes, limits)
        t = np.asarray(target, np.int32)
        t.flags.writeable = False
        self._initialize(x, t, points, volume, max_error)
        self.source_indices = source
        self.fragments = tuple(fragments)
        self.candidates = pairs
        self.domains = domains
        self._lookup = [[] for _ in target]
        for f in fragments:
            self._lookup[f.face].append(f)

    def verify(self, fragments):
        """Recheck a complete source map, e.g. after loading a cached construction."""
        source = [tuple(row) for row in self.source_indices.tolist()]
        _verify(self._layout.points, source, self._layout.triangles, fragments)

    def pack(self, groups, proposal, *, max_nodes):
        r = super().pack(groups, proposal, max_nodes=max_nodes)
        pieces = []
        for p in r.pieces:
            cells = p.source_faces
            fragments = tuple(f for j in cells for f in self._lookup[j])
            ids = tuple(sorted({f.source for f in fragments}))
            pieces.append(
                MappedPiece(p.vertices, p.triangles, ids, p.cuts, p.interfaces, p.error_bound, cells, fragments)
            )
        return replace(r, pieces=tuple(pieces))
