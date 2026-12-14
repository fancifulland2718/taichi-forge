"""Exact, optional partition of constant sections along a coordinate axis.

All construction vertices are input vertices. The 2-D lattice is obtained by
clearing binary denominators, without snapping. The only new points in the
provenance record are exact intersections of source faces with emitted cells.
"""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import gcd


from .._core.closed_surface import _six_volume
from .acd import Partition, Piece, _emit
from .._core.homogeneous import _Unresolved, _clip, _lift, _plane


@dataclass(frozen=True)
class Prism(Piece):
    """The two rings use source vertex IDs, CCW looking down the positive axis.

    Patches are (source triangle, clipped polygon) with homogeneous integer
    vertices (X,Y,Z,W) denoting (X,Y,Z)/W in input units. Interfaces contain
    (neighbor piece row, lower start ID, lower end ID) for each atomic span
    in lower-ring order. A straight hull wall may have several neighbors.
    """

    axis: int
    lower: tuple
    upper: tuple
    patches: tuple
    interfaces: tuple


def _edges(ring):
    return zip(ring, ring[1:] + ring[:1])


def _turn(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _area(ring):
    return sum(a[0] * b[1] - b[0] * a[1] for a, b in _edges(ring))


def _convex(points):
    pts = sorted(set(points))

    def chain(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and _turn(out[-2], out[-1], p) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]

    return tuple(chain(pts) + chain(reversed(pts)))


def _boundary(cap):
    edges = set()
    for tri in cap:
        for a, b in _edges(tri):
            if (b, a) in edges:
                edges.remove((b, a))
            elif (a, b) in edges:
                raise _Unresolved("duplicate cap edge")
            else:
                edges.add((a, b))
    if not edges or len(dict(edges)) != len(edges) or len({b for _, b in edges}) != len(edges):
        raise _Unresolved("branching cap boundary")
    return edges


def _recognize(points, polys, axis):
    i, j = (axis + 1) % 3, (axis + 2) % 3
    # One common scale makes every orientation, equality and line ID exact.
    w = max(p[3] for p in points)

    def z(p):
        return p[axis] * (w // p[3])

    def xy(p):
        return p[i] * (w // p[3]), p[j] * (w // p[3])

    levels = sorted({z(p) for p in points})
    if len(levels) != 2:
        raise _Unresolved("expected two cap levels")
    caps = ([], [])
    ids = ({}, {})
    walls = defaultdict(list)
    for row, p in enumerate(points):
        ids[int(z(p) == levels[1])][xy(p)] = row
    for poly in polys:
        face = tuple(map(xy, poly))
        high = tuple(z(p) == levels[1] for p in poly)
        if all(high) or not any(high):
            cap = face if high[0] else face[::-1]
            if _area(cap) <= 0:
                raise _Unresolved("cap orientation")
            caps[int(high[0])].append(cap)
            continue
        # Side triangles must be complementary halves of one rectangle.
        if len(set(face)) != 2:
            raise _Unresolved("wall not parallel to axis")
        k = next(k for k in range(3) if high[k] == high[(k + 1) % 3])
        a, b = face[k], face[(k + 1) % 3]
        edge = (b, a) if high[k] else (a, b)
        walls[edge].append((high[k], face[(k + 2) % 3]))
    boundary = _boundary(caps[0])
    if boundary != _boundary(caps[1]) or boundary != set(walls):
        raise _Unresolved("cap and wall loops disagree")
    for pair in walls.values():
        if len(pair) != 2 or pair[0][0] == pair[1][0] or pair[0][1] == pair[1][1]:
            raise _Unresolved("unpaired wall triangles")
    return caps, ids, boundary


def _spans(rings, boundary=()):
    """Subdivide ALL collinear walls at all endpoints, including T junctions."""
    lines = defaultdict(list)
    groups = [(i, _edges(ring)) for i, ring in enumerate(rings)]
    groups.append((-1, ((b, a) for a, b in boundary)))
    for owner, edges in groups:
        for a, b in edges:
            dx, dy = b[0] - a[0], b[1] - a[1]
            g = gcd(dx, dy)
            if not g:
                raise _Unresolved("zero span")
            if b < a:
                g = -g
            dx, dy = dx // g, dy // g
            lines[dx, dy, dx * a[1] - dy * a[0]].append((a, b, owner))
    for entries in lines.values():
        pts = sorted({p for a, b, _ in entries for p in (a, b)})
        index = {p: i for i, p in enumerate(pts)}
        for a, b, owner in entries:
            step = 1 if a < b else -1
            for k in range(index[a], index[b], step):
                yield pts[k], pts[k + step], owner


def _interfaces(rings, boundary):
    # Source wall edges are directed in cap order. Reversing their sign
    # here must cancel the complete directed chain of the output cells.
    # For CCW convex sections winding counts material multiplicity. Equality
    # therefore proves coverage of the source with no interior overlap.
    owners = {}
    result = [[] for _ in rings]
    for a, b, owner in _spans(rings, boundary):
        if (a, b) in owners:
            raise _Unresolved("overlapping directed span")
        owners[a, b] = owner
    for (a, b), owner in owners.items():
        peer = owners.get((b, a))
        if peer is None or peer == owner:
            raise _Unresolved("uncancelled section")
        if owner >= 0 and peer >= 0:
            result[owner].append((peer, a, b))
    return result


def _merge(cap, coordinate):
    # Merge only neighbors. An equal hull area is sufficient here because
    # the two children already have disjoint interiors by construction.
    rings = list(cap)
    while True:
        peers = {}
        pairs = set()
        for a, b, i in _spans(rings):
            if (b, a) in peers:
                pairs.add(tuple(sorted((i, peers[b, a]))))
            peers[a, b] = i
        proposals = []
        for i, j in pairs:
            ring = _convex(rings[i] + rings[j])
            size = _area(ring)
            if size == _area(rings[i]) + _area(rings[j]):
                score = size
                if coordinate is not None:
                    values = [p[coordinate] for p in ring]
                    score = max(values) - min(values)
                proposals.append((-score, ring, i, j))
        if not proposals:
            return tuple(rings)
        used = set()
        merged = []
        for _, ring, i, j in sorted(proposals):
            if i not in used and j not in used:
                merged.append(ring)
                used.update((i, j))
        rings = sorted(merged + [r for i, r in enumerate(rings) if i not in used])


def _projected_area(poly, axis):
    i, j = (axis + 1) % 3, (axis + 2) % 3
    return sum((Fraction(a[i] * b[j] - a[j] * b[i], a[3] * b[3]) for a, b in _edges(poly)), Fraction())


def _patches(walls, polys, axes, remaining):
    result = []
    for row, face in enumerate(polys):
        for plane in walls:
            face = _clip(face, plane)
            if len(face) < 3:
                break
        if len(face) >= 3:
            area = _projected_area(face, axes[row])
            if area:
                if area * remaining[row] <= 0 or abs(area) > abs(remaining[row]):
                    raise _Unresolved("reversed or repeated source patch")
                remaining[row] -= area
                result.append((row, face))
    return tuple(result)


def _pack(points, polys, planes, volume, axis, ids, boundary, rings, dtype):
    interfaces = _interfaces(rings, boundary)
    pieces = []
    axes = [max(range(3), key=lambda i: abs(p[i])) for p in planes]
    remaining = [_projected_area(face, k) for face, k in zip(polys, axes)]
    measured = Fraction()
    for row, ring in enumerate(rings):
        lower, upper = (tuple(level[q] for q in ring) for level in ids)
        bottom, top = (tuple(points[i] for i in level) for level in (lower, upper))
        walls = [(bottom[i - 1], bottom[i], top[i], top[i - 1]) for i in range(len(ring))]
        cell = {_plane(*face[:3]): face for face in [*walls, bottom[::-1], top]}
        if len(cell) != len(walls) + 2:
            raise _Unresolved("degenerate prism walls")
        patches = _patches(tuple(cell)[:-2], polys, axes, remaining)
        # Only the actual emitting path counts. No arbitrary hull fit or
        # tolerance for moving a source point into the consumer format.
        piece = _emit(cell, [i for i, _ in patches], (), Fraction(0), dtype)
        stored = list(map(_lift, piece.vertices))
        if set(stored) != set(bottom + top):
            raise _Unresolved("packed vertex mismatch")
        emitted = [tuple(stored[i] for i in tri) for tri in piece.triangles]
        if {_plane(*f) for f in emitted} != set(cell):
            raise _Unresolved("packed facet mismatch")
        measured += _six_volume(emitted)
        joins = tuple(sorted((peer, ids[0][a], ids[0][b]) for peer, a, b in interfaces[row]))
        pieces.append(
            Prism(piece.vertices, piece.triangles, piece.source_faces, (), axis, lower, upper, patches, joins)
        )
    if measured != volume or any(remaining):
        raise _Unresolved("source coverage or volume mismatch")
    return tuple(pieces)


def _partition(points, polys, planes, volume, axis, scale, limit, dtype, merge):
    caps, ids, boundary = _recognize(points, polys, axis)
    options = []
    # Try both triangulations. When the area-first order misses the
    # budget, try long runs along either coordinate before giving up.
    unique = {tuple(sorted(map(_convex, cap))) for cap in caps}
    for coordinate in ((None, 0, 1) if merge else (None,)):
        for cap in unique:
            rings = _merge(cap, coordinate) if merge else cap
            if all(q in ids[0] and q in ids[1] for ring in rings for q in ring):
                options.append(rings)
        if any(len(rings) <= limit for rings in options):
            break
    if not options:
        raise _Unresolved("no corresponding lift for cap vertices")
    rings = min(options, key=lambda r: (len(r), r))
    if len(rings) > limit:
        raise _Unresolved(f"found {len(rings)} prisms over budget")
    pieces = _pack(points, polys, planes, volume, axis, ids, boundary, rings, dtype)
    return Partition("accepted", "exact extrusion", scale, pieces)
