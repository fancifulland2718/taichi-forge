"""Bounded local cuts along mesh edges, followed by certified convex filling."""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

import numpy as np

from ._acd import (
    Partition,
    Piece,
    _admit,
    _check,
    _distance2,
    _dot,
    _embedded,
    _emit,
    _hull,
    _lift,
    _neg,
    _pairs,
    _plane,
    _ring,
    _six_volume,
    _Unresolved,
    _vertices,
    _xyz,
)


@dataclass(frozen=True)
class SectionPiece(Piece):
    interfaces: tuple  # (neighbor, cycle of original vertex IDs)
    error_bound: float


def _edges(cycle):
    return zip(cycle, cycle[1:] + cycle[:1])


def _loops(x, triangles, scale):
    """Propose short transverse cycles. No metric tolerance is used for acceptance."""
    side = {}
    links = defaultdict(set)
    for tri in triangles:
        for a, b, c in (tri, tri[1:] + tri[:1], tri[2:] + tri[:2]):
            side[a, b] = c
            links[a].add(b)
    xyz = (x - x.min(axis=0)) / scale
    result = set()
    eps = 2e-6
    # Seed with two incident edges and follow just the connected intersection.
    for a, neighbors in links.items():
        if len(neighbors) > 64:
            continue  # bound proposals even on a pole in a fine fan
        for b, c in combinations(sorted(neighbors), 2):
            if side[a, b] == c or side[b, a] == c:
                continue
            v, w = xyz[b] - xyz[a], xyz[c] - xyz[a]
            normal = np.array(
                (
                    v[1] * w[2] - v[2] * w[1],
                    v[2] * w[0] - v[0] * w[2],
                    v[0] * w[1] - v[1] * w[0],
                )
            )
            length = np.linalg.norm(normal)
            if length < 1e-12:
                continue
            normal /= length
            heights = {}

            def height(i):
                if i not in heights:
                    heights[i] = (xyz[i] - xyz[a]) @ normal
                return heights[i]

            if height(side[a, b]) * height(side[b, a]) >= 0:
                continue
            cycle = [a, b]
            while len(cycle) <= 24:
                u, j = cycle[-2:]
                if height(side[u, j]) * height(side[j, u]) >= 0:
                    break
                choices = [k for k in links[j] if k != u and abs(height(k)) < eps]
                if len(choices) != 1:
                    break
                k = choices[0]
                if k == a:
                    if j == c and height(side[j, a]) * height(side[a, j]) < 0:
                        start = cycle.index(min(cycle))
                        row = tuple(cycle[start:] + cycle[:start])
                        result.add(min(row, (row[0],) + row[:0:-1]))
                    break
                if k in cycle:
                    break
                cycle.append(k)
    # Resolve competing diagonals by shortest perimeter, with a geometric tie break.
    occupied = set()
    selected = []

    def priority(row):
        return (
            len(row),
            sum(np.linalg.norm(x[i] - x[j]) for i, j in _edges(row)),
            sorted(map(tuple, x[list(row)])),
        )

    for cycle in sorted(result, key=priority):
        if not occupied.intersection(cycle):
            selected.append(cycle)
            occupied.update(cycle)
    return selected


def _patches(triangles, loops, x):
    owner = {edge: i for i, tri in enumerate(triangles) for edge in _edges(tri)}
    barriers = {e for row in loops for a, b in _edges(row) for e in ((a, b), (b, a))}
    region = {}
    patches = []
    for i in range(len(triangles)):
        if i in region:
            continue
        todo = [i]
        group = []
        while todo:
            j = todo.pop()
            if j not in region:
                region[j] = len(patches)
                group.append(j)
                todo.extend(owner[b, a] for a, b in _edges(triangles[j]) if (a, b) not in barriers)
        patches.append(group)
    adj = [dict() for _ in patches]
    for loop in loops:
        # The directed cap must close, not duplicate, the patch perimeter.
        sides = {(region[owner[b, a]], region[owner[a, b]]) for a, b in _edges(loop)}
        if len(sides) != 1:
            raise _Unresolved("section has several incident regions")
        a, b = sides.pop()
        if a == b or b in adj[a]:
            raise _Unresolved("nonseparating or repeated section")
        adj[a][b] = loop
        adj[b][a] = loop[::-1]
    if any(len(row) > 2 for row in adj):
        raise _Unresolved("branching section graph")

    def key(i):
        return min(tuple(x[k]) for j in patches[i] for k in triangles[j]), sorted(
            tuple(x[k]) for j in patches[i] for k in triangles[j]
        )

    start = min(range(len(patches)), key=lambda i: (len(adj[i]), key(i)))
    order = [start]
    seen = {start}
    while len(order) < len(patches):
        options = adj[order[-1]].keys() - seen
        if not options:
            raise _Unresolved("disconnected section graph")
        order.append(min(options, key=key))
        seen.add(order[-1])
    return patches, adj, order


def _planar(x, cycle, dtype):
    """Snap a nearly planar cut to a shared representable plane, or abstain."""
    rows = x[list(cycle)]
    original = list(map(_lift, rows))
    p = _plane(*original[:3])
    if all(_dot(p, q) == 0 for q in original):
        return rows
    # Approximate a projected line by a primitive integer direction on
    # a common ULP lattice. A general oblique plane must already be exact.
    best = None
    for axis in range(3):
        dims = [i for i in range(3) if i != axis]
        y = rows[:, dims]
        v = y - y.mean(0)
        u = v[np.linalg.norm(v, axis=1).argmax()]
        k = abs(u).argmax()
        if not u[k] or np.max(abs(v[:, 1 - k] - v[:, k] * (u[1 - k] / u[k]))) > 1.0e-5 * np.max(abs(v)):
            continue
        step = float(np.spacing(dtype(abs(y).max())))
        for size in (128, 512, 2048, 8192):
            ratio = Fraction(float(u[1 - k] / u[k])).limit_denominator(size)
            direction = np.array([ratio.denominator, ratio.numerator])
            if k:
                direction = direction[::-1]
            base = np.rint(y.mean(0) / step)
            count = np.rint(((y / step - base) @ direction) / (direction @ direction))
            proposal = rows.copy()
            proposal[:, dims] = ((base + count[:, None] * direction) * step).astype(dtype)
            err = np.linalg.norm(proposal - rows, axis=1).max()
            if best is None or err < best[0]:
                best = err, proposal
    if best is None:
        raise _Unresolved("no lossless shared plane")
    return best[1]


def _local_hull(points):
    try:
        return _hull(points), 0
    except (_Unresolved, ValueError):
        if len(points) > 20:
            raise _Unresolved("local hull precision above enumeration limit") from None
    # Recover missing supports without jogging the stored vertices.
    cell = {}
    for tri in combinations(sorted(points), 3):
        try:
            p = _plane(*tri)
        except ValueError:
            continue
        if p in cell or _neg(p) in cell:
            continue
        signs = [_dot(p, q) for q in points]
        if min(signs) < 0 < max(signs) or max(signs) == min(signs):
            continue
        if max(signs) > 0:
            p = _neg(p)
        cell[p] = _ring([q for q, d in zip(points, signs) if not d], p)
    if not cell:
        raise _Unresolved("flat local hull")
    _check(cell)
    return dict(sorted(cell.items())), 1


def _certify(cell, vertices, shell, packed, budget):
    """Bound both directed solid distances on stored coordinates.

    Cone each closed patch to an interior witness. A second copy of its
    boundary is pushed *outside* the packed hull. Its winding number at
    the witness is unchanged, hence every interior hull point was either
    already covered or swept by a moving triangle.
    """
    xyz = np.array([_xyz(q) for q in vertices], float)
    center = _lift(xyz.mean(axis=0))
    if any(_dot(p, center) >= 0 for p in cell):
        raise _Unresolved("lost interior witness")
    margin = None
    for tri in shell:
        p = _plane(*(vertices[j] for j in tri))
        h = _dot(p, center)
        if h >= 0:
            raise _Unresolved("nonpositive source fan")
        d2 = Fraction(h * h, center[3] ** 2 * _dot(p[:3], p[:3]))
        if margin is None or d2 < margin:
            margin = d2
    # Find one separating support per source triangle and a compatible
    # displacement per shared corner. Floating arithmetic proposes only.
    supports = list(cell)
    norms = np.array([[v / max(map(abs, p[:3])) for v in p[:3]] for p in supports])
    norms /= np.linalg.norm(norms, axis=1)[:, None]
    anchors = np.array([_xyz(cell[p][0]) for p in supports], float)
    heights = np.einsum("ijk,jk->ij", xyz[:, None, :] - anchors, norms)
    which = heights[np.array(shell)].min(1).argmax(1)
    targets = [set() for q in vertices]
    for tri, j in zip(shell, which):
        for i in tri:
            targets[i].add(j)
    bound = max(_distance2(a, b) for a, b in zip(vertices, packed))
    if bound > budget**2:
        raise _Unresolved("shared plane displacement")
    pad = 64 * np.finfo(float).eps * np.abs(xyz).max()
    for i, indices in enumerate(targets):
        point = vertices[i]
        ids = sorted(indices)
        if all(_dot(supports[j], point) >= 0 for j in ids):
            continue
        delta = np.zeros(3)
        for _ in range(16):
            for j in ids:
                delta += max(0.0, pad - heights[i, j] - delta @ norms[j]) * norms[j]
            dest = _lift(xyz[i] + delta)
            if all(_dot(supports[j], dest) >= 0 for j in ids):
                break
        else:
            raise _Unresolved("exterior witness precision")
        bound = max(bound, _distance2(point, dest))
    if bound > budget**2:
        raise _Unresolved("exterior displacement exceeds budget")
    if bound >= margin:
        raise _Unresolved("ambiguous winding witness")
    if not bound:
        return 0.0
    # Round the diagnostic upward too, even on squared-distance underflow.
    candidate = float(np.nextafter(np.sqrt(float(bound)), np.inf))
    if not np.isfinite(candidate) or Fraction(candidate) ** 2 < bound:
        return float(budget)
    return min(candidate, float(budget))


def _separate(cells, pieces):
    lo = np.array([p.vertices.min(axis=0) for p in pieces])
    hi = np.array([p.vertices.max(axis=0) for p in pieces])
    vertices = [_vertices(c) for c in cells]
    for left, right in _pairs(lo, hi):
        for a, b in zip(left, right):
            if not any(all(_dot(p, v) >= 0 for v in vertices[j]) for i, j in ((a, b), (b, a)) for p in cells[i]):
                raise _Unresolved("no separating facet")


def _partition(x, t, points, volume, scale, limit, max_nodes, error, dtype):
    if np.max(abs(x)) > np.finfo(dtype).max or not np.array_equal(x, x.astype(dtype)):
        raise _Unresolved("lossy source storage")
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return _assemble(x, t, points, volume, scale, limit, max_nodes, error, dtype)
    except (FloatingPointError, OverflowError, ValueError) as exc:
        # The caller already validated the shell. A flat proposed cap or
        # an unrepresentable witness says nothing about input validity.
        raise _Unresolved(f"local section construction: {exc}") from exc


def _assemble(x, t, points, volume, scale, limit, max_nodes, error, dtype):
    layout = _layout(x, t, points, volume, scale, dtype)
    order = layout.order
    groups = [part.tolist() for part in np.array_split(order, min(limit, len(order)))]
    return _assemble_plan(layout, groups, x, max_nodes, error)


@dataclass(frozen=True)
class _Layout:
    positions: np.ndarray
    indices: np.ndarray
    points: list
    volume: Fraction
    scale: float
    dtype: type
    triangles: list
    patches: list
    adjacency: list
    order: tuple


def _layout(x, t, points, volume, scale, dtype):
    triangles = [tuple(row) for row in t.tolist()]
    loops = _loops(x, triangles, scale)
    patches, adj, order = _patches(triangles, loops, x)
    return _Layout(x, t, points, volume, scale, dtype, triangles, patches, adj, tuple(order))


def _section_source(topology, positions, max_error):
    x = np.asarray(positions)
    if x.dtype != np.float32 or x.shape != (topology.vertex_count, 3) or not np.isfinite(x).all():
        raise ValueError("expected finite float32 triples")
    if not np.isfinite(max_error) or max_error < 0:
        raise ValueError("invalid error budget")
    x = x.astype(float)
    t = topology.triangles.copy()
    points, polys, planes, volume = _admit(topology, x, t)
    _embedded(x, t, polys, planes)
    x.flags.writeable = t.flags.writeable = False
    return x, t, points, planes, volume


class SectionBuilder:
    """Internal host workspace for repeated plans on one immutable source.

    Groups refer to the original patch IDs in order. Proposed coordinates
    may affect only interfaces. Neither changes the shell used for proof.
    Explicit lifetime bounds the memo to one scale, dtype and tolerance.
    """

    def __init__(self, topology, positions, *, max_error):
        x, t, points, _, volume = _section_source(topology, positions, max_error)
        self._initialize(x, t, points, volume, max_error)

    def _initialize(self, x, t, points, volume, max_error):
        self._layout = _layout(x, t, points, volume, float(np.ptp(x, axis=0).max()), np.float32)
        self._error = float(max_error)
        self._memo = {}

    @property
    def order(self):
        return self._layout.order

    @property
    def positions(self):
        return self._layout.positions

    @property
    def triangles(self):
        return self._layout.indices

    @property
    def error(self):
        return self._error

    @property
    def cached_groups(self):
        return len(self._memo)

    def vertices(self, group):
        patches = self._layout.patches
        return sorted({int(k) for region in group for i in patches[region] for k in self.triangles[i]})

    def interface(self, a, b):
        return self._layout.adjacency[a].get(b, ())

    def pack(self, groups, proposal, *, max_nodes):
        scale = self._layout.scale
        if type(max_nodes) is not int or max_nodes < 1:
            raise ValueError("positive integer limit required")
        proposal = np.asarray(proposal, dtype=float)
        if proposal.shape != self.positions.shape or not np.isfinite(proposal).all():
            raise ValueError("invalid proposal")
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                return _assemble_plan(self._layout, groups, proposal, max_nodes, self.error, self._memo)
        except (_Unresolved, FloatingPointError, OverflowError, ValueError) as exc:
            return Partition("inconclusive", str(exc), scale)


def _pack_group(packed, original, local, shell, snapped, sources, walls, error, dtype):
    cell, recovered = _local_hull(packed)
    for _, ring in walls:
        p = _plane(*(snapped[k] for k in ring[:3]))
        wanted = tuple(snapped[k] for k in ring)
        actual = cell.get(p, ())
        if wanted[0] not in actual:
            raise _Unresolved("missing packed interface")
        first = actual.index(wanted[0])
        if actual[first:] + actual[:first] != wanted:
            raise _Unresolved("incomplete packed interface")
    faces = [tuple(local[k] for k in tri) for tri in shell]
    bound = _certify(cell, original, faces, packed, Fraction(float(error)))
    item = _emit(cell, sources, (), Fraction(), dtype)
    return cell, item, bound, recovered


def _assemble_plan(layout, groups, proposal, max_nodes, error, cache=None):
    points, volume, scale, dtype = layout.points, layout.volume, layout.scale, layout.dtype
    triangles, patches, adj, order = layout.triangles, layout.patches, layout.adjacency, layout.order
    groups = [list(row) for row in groups]
    if not all(groups) or sorted(i for group in groups for i in group) != list(range(len(patches))):
        raise _Unresolved("groups must partition source regions")
    if len(groups) > max_nodes:
        raise _Unresolved(f"local hull budget needs {len(groups)} nodes for this plan")
    labels = {j: i for i, group in enumerate(groups) for j in group}
    interfaces = [[] for _ in groups]
    snapped = points.copy()
    for a, row in enumerate(adj):
        for b, cycle in row.items():
            i, j = labels[a], labels[b]
            if i >= j:
                continue
            # Make and round each interface exactly once, then use that
            # same ordered set of coordinates in both neighboring hulls.
            for k, q in zip(cycle, _planar(proposal, cycle, dtype)):
                snapped[k] = _lift(q)
            # Identical fan diagonal on both sides, even before snapping.
            interfaces[i].append((j, cycle))
            interfaces[j].append((i, (cycle[0],) + cycle[:0:-1]))
    cells = []
    pieces = []
    total = Fraction()
    fallback = 0
    for group, walls in zip(groups, interfaces):
        walls.sort()
        sources = sorted(k for j in group for k in patches[j])
        shell = [triangles[k] for k in sources]
        for _, ring in walls:
            shell.extend((ring[0], a, b) for a, b in zip(ring[1:], ring[2:]))
        total += _six_volume(tuple(points[i] for i in tri) for tri in shell)
        ids = sorted(set(i for tri in shell for i in tri))
        # The support matrix and small-set recovery must stay local.
        if len(ids) > 256:
            raise _Unresolved("local hull exceeds 256 vertices")
        local = {k: i for i, k in enumerate(ids)}
        original = [points[k] for k in ids]
        packed = [snapped[k] for k in ids]
        if len(set(packed)) != len(packed):
            raise _Unresolved("collapsed section")
        # The memo belongs to just this layout and error budget. The
        # neighbors may be renumbered after a local split.
        key = (tuple(sources), tuple(r for _, r in walls), tuple(packed))
        if cache is None or key not in cache:
            value = _pack_group(packed, original, local, shell, snapped, sources, walls, error, dtype)
            if cache is not None:
                cache[key] = value
        else:
            value = cache[key]
        cell, item, bound, recovered = value
        fallback += recovered
        pieces.append(SectionPiece(item.vertices, item.triangles, item.source_faces, (), tuple(walls), bound))
        cells.append(cell)
    if total != volume:
        raise _Unresolved("source closure")
    _separate(cells, pieces)
    return Partition(
        "accepted",
        "local sections",
        scale,
        tuple(pieces),
        len(cells),
        0,
        len(order) - len(cells),
        len(order),
        fallback,
    )
