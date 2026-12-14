"""Opt-in static contact sets of *individual* packed convex pairs.

Keep the distance pass on the selected backend. Small batches that might
touch can additionally request exact SAT and feature clipping on the host.
No pressure reduction, proxy-to-source inference or union MTD.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import sqrt

import numpy as np

from .._core.homogeneous import (
    _clip,
    _cross,
    _delta,
    _dot,
    _key,
    _neg,
    _plane,
    _primitive,
    _ring,
    _xyz,
)
from .._core.host import _budget
from .._core.integer import _units
from .._core.storage import _bounded_f32
from .convex_pairs import clearance
from .convex_pairs_exact import _bounds, _cloud


@dataclass(frozen=True)
class Feature:
    """Block-local support vertices and one incident triangle per witness.

    Triangle indices are local to the *packed block*. A seam may have several
    valid owners. We choose a containing support triangle first, then stored order.
    weights interpolate that triangle in either local or world coordinates.
    """

    block: int
    support: tuple
    triangles: np.ndarray
    weights: np.ndarray
    world: np.ndarray


@dataclass(frozen=True)
class Patch:
    """Translate B by translation to bring these original anchors together.

    Polygon order is positive around normal. A point or segment has one or
    two anchors. gaps are evaluated before rounding either world position.
    directions retains all tied SAT axes, selected first.
    """

    a: Feature
    b: Feature
    normal: np.ndarray
    depth: float
    translation: np.ndarray
    gaps: np.ndarray
    directions: tuple


@dataclass(frozen=True)
class Region:
    """One instance row. Only complete rows publish patches.

    status: separated, contact (including touch), budget, capacity or
    unresolved. required counts all anchors on both sides as pairs, or -1
    if not known. candidates counts exact overlapping AABBs after screening.
    """

    status: str
    patches: tuple = ()
    required: int = -1
    candidates: int = 0


class _Block:
    def __init__(self, compound, block, cloud):
        start, end, first, last = compound._spans[block]
        self.id = block
        self.x = [(*v, 1) for v in cloud[start:end]]
        self.faces = [tuple(self.x[i] for i in tri) for tri in compound._t[first:last] - start]
        self.planes = [_plane(*tri) for tri in self.faces]
        self.normals = {_key(_primitive(h[:3])) for h in self.planes}
        # Ignore coplanar triangulation edges. Compound already checked
        # winding, full dimension, manifold incidence and convexity.
        incident = {}
        for tri, h in zip(self.faces, self.planes):
            for a, b in zip(tri, tri[1:] + tri[:1]):
                incident.setdefault(tuple(sorted((a, b))), set()).add(h)
        self.edges = {_key(_primitive(_delta(a, b))) for (a, b), planes in incident.items() if len(planes) > 1}

    def support(self, axis):
        values = [_dot(axis, x) for x in self.x]
        top = max(values)
        return tuple(i for i, v in enumerate(values) if v == top)

    def locate(self, p, owners):
        for idx in owners:
            tri, h = self.faces[idx], self.planes[idx]
            if _dot(h, p):
                continue
            # Signed subareas in the same homogeneous scale.
            a, b, c = tri
            area = tuple(_dot(h[:3], _cross(_delta(v, p), _delta(w, p))) for v, w in ((b, c), (c, a), (a, b)))
            if min(area) >= 0:
                return idx, [n / sum(area) for n in area]
        raise ArithmeticError("anchor outside block boundary")

    def feature(self, ring, ids, scale):
        support = {self.x[i] for i in ids}
        # Prefer the supporting facet over side faces at its boundary.
        owners = [j for j, t in enumerate(self.faces) if support.issuperset(t)] or range(len(self.faces))
        faces, weights = zip(*(self.locate(p, owners) for p in ring))
        world = np.array([[float(x / scale) for x in _xyz(p)] for p in ring])
        return Feature(self.id, ids, np.array(faces, dtype=np.int32), np.array(weights), world)


def _exit(a, b):
    axes = a.normals | b.normals
    for u, v in product(a.edges, b.edges):
        n = _cross(u, v)
        if any(n):
            axes.add(_key(_primitive(n)))
    best = None
    directions = []
    for n in axes:
        x = [_dot(n, p) for p in a.x]
        y = [_dot(n, p) for p in b.x]
        den = _dot(n, n)
        for axis, s in ((n, max(x) - min(y)), (_neg(n), max(y) - min(x))):
            if s < 0:
                return None
            d2 = Fraction(s * s, den)
            if best is None or d2 < best:
                best = d2
                directions = []
            if d2 == best:
                directions.append((axis, s))
    return sorted(directions)


def _boundary(points, n):
    points = tuple(set(points))
    if not points:
        raise ArithmeticError("empty first support intersection")
    a = points[0]
    if len(points) > 2 and any(any(_cross(_delta(points[1], a), _delta(p, a))) for p in points[2:]):
        return _ring(points, n)
    ordered = sorted(points, key=_xyz)
    return tuple(dict.fromkeys((ordered[0], ordered[-1])))


def _patch(a, b, scale):
    exits = _exit(a, b)
    if exits is None:
        return None
    n, s = exits[0]
    den = _dot(n, n)
    ia, ib = a.support(n), b.support(_neg(n))
    poly = _boundary([a.x[i] for i in ia], n)
    # Intersect A's exact support with B translated by n*s/den grid
    # units. This also works if either support is an edge or a vertex.
    for h in sorted(set(b.planes)):
        plane = (*(den * x for x in h[:3]), den * h[3] - s * _dot(n, h))
        poly = _clip(poly, plane)
    poly = _boundary(poly, n)
    back = [_primitive((*(den * p[i] - s * n[i] * p[3] for i in range(3)), den * p[3])) for p in poly]
    # Rescale before conversion: the squared integer norm can exceed f64.
    m = max(map(abs, n))
    normal = np.array([x / m for x in n])
    normal /= np.linalg.norm(normal)
    delta = np.array([x * s / (den * scale) for x in n])
    depth = (s / (m * scale)) / sqrt(den / (m * m))
    return Patch(
        a.feature(poly, ia, scale),
        b.feature(back, ib, scale),
        normal,
        depth,
        delta,
        np.full(len(poly), -depth),
        tuple(d for d, _ in exits),
    )


def _resolve(a, b, i, j, limit):
    scale = max(_units(a._x) * _units(a._poses[i]), _units(b._x) * _units(b._poses[j]))
    x, y = _cloud(a, i, scale), _cloud(b, j, scale)
    ba = list(_bounds(x, a._spans, (0, 0, 0)))
    bb = list(_bounds(y, b._spans, (0, 0, 0)))
    left, right = {}, {}
    patches = []
    candidates = 0
    for u, v in product(range(len(ba)), range(len(bb))):
        if any(hi < lo2 or hi2 < lo for (lo, hi), (lo2, hi2) in zip(ba[u], bb[v])):
            continue
        candidates += 1
        if u not in left:
            left[u] = _Block(a, u, x)
        if v not in right:
            right[v] = _Block(b, v, y)
        p = _patch(left[u], right[v], scale)
        if p is not None:
            patches.append(p)
    required = sum(len(p.gaps) for p in patches)
    if limit is not None and required > limit:
        return Region("capacity", (), required, candidates)
    return Region("contact" if patches else "separated", tuple(patches), required, candidates)


def contact_regions(a, b, instances, *, patch_budget, distance_budget=0, max_points=None, margins=None):
    """Return (025 Clearance, tuple of static per-row Regions).

    A positive distance lower bound excludes physical contact, even inside a
    closed margin. Use Clearance.state for that separate decision, and its
    converged flag and bounds for the Euclidean witness. distance_budget
    controls 025 retries. patch_budget counts rows needing host SAT in input
    order. max_points limits publication per row, not temporary storage.
    """
    budget = _budget(patch_budget)
    limit = None if max_points is None else _budget(max_points)
    pairs = np.asarray(instances)
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("expected (n,2) instance pairs")
    q = np.zeros((len(pairs), 4), "f")
    if margins is not None:
        margins = _bounded_f32(margins)
        if margins.shape != (len(q),):
            raise ValueError("one margin per pair")
        q[:, 3] = margins
    h = clearance(a, b, pairs, q, exact_budget=distance_budget)
    rows = []
    for k, (i, j) in enumerate(h.instances):
        if h.lower[k] > 0:
            row = Region("separated", (), 0)
        elif not budget:
            row = Region("budget")
        else:
            budget -= 1
            try:
                row = _resolve(a, b, i, j, limit)
            except ArithmeticError:
                row = Region("unresolved")
        rows.append(row)
    return h, tuple(rows)
