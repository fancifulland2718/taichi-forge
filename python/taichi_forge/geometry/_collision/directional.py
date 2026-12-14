"""Offline positive-area, directed surface pairs on the current stored pose."""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations
from math import isqrt, sqrt
from operator import index

import numpy as np

from .._core.homogeneous import _clip, _cross, _dot, _lift, _neg, _plane, _primitive, _ring
from .compound import Compound
from .._core.integer import _blocks, _units
from .solid import Placement
from .._core.host import _budget


@dataclass(frozen=True)
class Anchors:
    block: int
    triangle: int
    weights: np.ndarray
    world: np.ndarray


@dataclass(frozen=True)
class Fragment:
    """A convex projected polygon. Interpolate gap and both sets of
    triangle weights affinely within this polygon only.
    """

    a: Anchors
    b: Anchors
    xy: np.ndarray
    gap: np.ndarray
    area: float
    gap_plane: np.ndarray  # g = xy @ gap_plane[:2] + gap_plane[2]


@dataclass(frozen=True)
class Region:
    status: str
    frame: np.ndarray
    fragments: tuple
    candidates: int
    work: int
    uncertain: tuple = ()


class _Stop(Exception):
    pass


def _input(obj, i):
    i = index(i)
    if isinstance(obj, Compound) and 0 <= i < obj._count:
        return obj._x, obj._t, obj._spans, obj._poses[i]
    if isinstance(obj, Placement) and i == 0:
        s = obj.asset
        return s.x, s.t, [(0, len(s.x), 0, len(s.t))], obj.pose
    raise ValueError("expected Compound instance or source Placement at index zero")


def _frame(direction):
    d = np.asarray(direction, dtype=float)
    if d.shape != (3,) or not np.isfinite(d).all() or not 0.99999 <= np.linalg.norm(d) <= 1.00001:
        raise ValueError("expected a unit direction")
    n = _primitive(_lift(d)[:3])
    # Orthogonal integer axes. Retain the norm in the metric, not in
    # the clipping predicates. Use the least aligned coordinate as seed.
    i = min(range(3), key=lambda j: abs(n[j]))
    u = _primitive(_cross(tuple(int(i == j) for j in range(3)), n))
    if max(abs(x).bit_length() for x in n) > 120:
        raise ValueError("direction exceeds supported exponent spread")
    return u, _primitive(_cross(n, u)), n


def _edge(p, q):
    a, b = p[1] - q[1], q[0] - p[0]
    return (-a, -b, 0, a * p[0] + b * p[1])


def _box(poly):
    return tuple((min(col), max(col)) for col in zip(*(p[:2] for p in poly)))


def _overlap(a, b):
    return all(lo < r and l < hi for (lo, hi), (l, r) in zip(a, b))


class _Face:
    def __init__(self, side, block, triangle, points, world, plane):
        self.side = side
        self.block = block
        self.triangle = triangle
        self.world = world
        self.exit = plane[2] > 0
        self.h = plane if self.exit else _neg(plane)
        self.poly = tuple((x, y, 0, 1) for x, y, z, w in points)
        self.box = _box(self.poly)
        self.edges = tuple(_edge(self.poly[(i + 1) % 3], self.poly[(i + 2) % 3]) for i in range(3))
        if not self.exit:
            self.edges = tuple(map(_neg, self.edges))

    def grazing(self, n):
        a, b, c = self.world
        normal = _cross(tuple(x - y for x, y in zip(b, a)), tuple(x - y for x, y in zip(c, a)))
        return (_dot(normal, n) ** 2 << 72) < _dot(n, n) * _dot(normal, normal)

    def height(self, p):
        return F(-_dot(self.h, p), self.h[2] * p[3])

    def anchors(self, poly, scale):
        weights = []
        xyz = []
        for p in poly:
            w = [-_dot(e, p) for e in self.edges]
            total = sum(w)
            if min(w) < 0 or total <= 0:
                raise _Stop("outside")
            weights.append([a / total for a in w])
            xyz.append([_dot(w, col) / (total * scale) for col in zip(*self.world)])
        return Anchors(self.block, self.triangle, np.array(weights), np.array(xyz))


def _faces(data, axes, side, scale):
    x, t, spans, p = data
    _, cloud, _ = next(_blocks(x, t, [(0, len(x), 0, 0)], p[None], scale))
    projected = [(*(_dot(v, a) for a in axes), 1) for v in cloud]
    for k, (_, _, start, end) in enumerate(spans):
        for j, ids in enumerate(t[start:end]):
            pts = [projected[i] for i in ids]
            h = _plane(*pts)
            # Exactly tangent walls have zero projected measure.
            if h[2]:
                yield _Face(side, k, j, pts, [cloud[i] for i in ids], h)


def _difference(a, b):
    # Numerator of z(a)-z(b), denominator a.h[2]*b.h[2].
    return tuple(b.h[k] * a.h[2] - a.h[k] * b.h[2] for k in range(4))


def _edge_h(a, b):
    x, y, z = _cross((a[0], a[1], a[3]), (b[0], b[1], b[3]))
    return x, y, 0, z


def _positive(poly):
    if len(poly) < 3:
        return False
    a, b = poly[:2]
    line = _edge_h(a, b)
    return any(_dot(line, c) for c in poly[2:])


def _inside(poly, edges):
    for e in edges:
        poly = _clip(poly, e)
        if not _positive(poly):
            return ()
    return poly


def _split(poly, line):
    values = [_dot(p, line) for p in poly]
    if min(values) < 0 < max(values):
        return _clip(poly, line), _clip(poly, _neg(line))
    if max(values) <= 0:
        return poly, ()
    return (), poly


def _partition(poly, faces, tick):
    # Partition only where a finite triangle has positive overlap. Adjacent
    # cells can share edges but never own the same open set.
    cells = [(poly, ())]
    for f in faces:
        more = []
        for p, active in cells:
            tick()
            if not _inside(p, f.edges):
                more.append((p, active))
                continue
            for e in f.edges:
                p, outside = _split(p, e)
                if outside:
                    more.append((outside, active))
            more.append((p, active + (f,)))
        cells = more
    for p, active in cells:
        pieces = [p]
        for f, g in combinations(active, 2):
            if f.side == g.side and f.block == g.block:
                # An admitted shell cannot self-cross in the open cell.
                continue
            line = _difference(f, g)
            result = []
            for piece in pieces:
                tick()
                result.extend(q for q in _split(piece, line) if q)
            pieces = result
        for piece in pieces:
            yield piece, active


def _intervals(active, side, p):
    events = {}
    for f in active:
        if f.side == side:
            events.setdefault(f.height(p), []).append(f)
    count = 0
    intervals = []
    for z, group in sorted(events.items()):
        previous = count
        count += sum(-1 if f.exit else 1 for f in group)
        if count < 0:
            raise _Stop("winding")
        # Coincident exits/entries cancel at internal seams. One canonical
        # owner suffices on duplicate exterior facets of the union.
        if not previous and count:
            start = z, next(f for f in group if not f.exit)
        if previous and not count:
            intervals.append((*start, z, next(f for f in group if f.exit)))
    if count:
        raise _Stop("winding")
    return intervals


def _exposed(active, poly, a, b):
    # A positive combination of the homogeneous vertices lies strictly
    # inside the cell. All event order changes have already been split.
    p = tuple(map(sum, zip(*poly)))
    left = _intervals(active, 0, p)
    right = _intervals(active, 1, p)
    for i, (lo, _, hi, end) in enumerate(left):
        if end is not a:
            continue
        for j, (start, begin, stop, _) in enumerate(right):
            if begin is not b:
                continue
            if lo >= stop or (lo > start and hi > stop):
                return False
            if lo >= start or hi >= stop:
                return None
            if (i + 1 < len(left) and left[i + 1][0] <= start) or (j and right[j - 1][2] >= hi):
                return False
            return True
    return False


def _limit(poly, a, b, scale, n2, margin, reverse=False):
    line = _difference(b, a)
    if reverse:
        line = _neg(line)
    den = a.h[2] * b.h[2] * scale
    # Compare g <= margin before converting to world coordinates.
    if margin and isqrt(n2) ** 2 != n2:
        # Sign and squared ratio certify a whole cell. An irrational cut
        # through the interior cannot be represented by rational vertices.
        values = [F(_dot(p, line), p[3] * den) for p in poly]
        if max(values) <= 0 or max(values) ** 2 <= margin**2 * n2:
            return poly
        if min(values) > 0 and min(values) ** 2 >= margin**2 * n2:
            return ()
        raise _Stop("irrational_cut")
    k = margin * isqrt(n2) * den
    cut = tuple(t * k.denominator for t in line[:3]) + (line[3] * k.denominator - k.numerator,)
    return _inside(poly, [cut])


def directional(
    a, b, direction, *, instances=(0, 0), pairs=None, margin=0.0, max_depth=None, budget=100000, capacity=4096
):
    """Host audit of the area of facing surfaces. A exits, B enters.

    Pass Compound or placed Solid inputs. Optional pairs restrict *output*
    by block IDs, never remove potential occluders. A partial result
    separates locally nested intervals into uncertain. Other failures
    invalidate the whole query, including any previously found polygons.
    Exact tangencies and isolated line/point contacts contribute zero area.
    """
    left, right = _input(a, instances[0]), _input(b, instances[1])
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("expected finite nonnegative margin")
    margin = F(float(margin))
    if max_depth is not None:
        if not np.isfinite(max_depth) or max_depth < 0:
            raise ValueError("expected finite nonnegative depth bound")
        max_depth = F(float(max_depth))
    budget, capacity = _budget(budget), _budget(capacity)
    selection = None if pairs is None else {(index(i), index(j)) for i, j in pairs}
    if selection and any(not (0 <= i < len(left[2]) and 0 <= j < len(right[2])) for i, j in selection):
        raise ValueError("unknown block")
    axes = _frame(direction)
    scale = max(_units(x) * _units(p) for x, _, _, p in (left, right))
    norms = [_dot(v, v) for v in axes]
    unit = np.array([[s / max(map(abs, v)) for s in v] for v in axes])
    unit /= np.linalg.norm(unit, axis=1)[:, None]
    faces = [f for k, data in enumerate((left, right)) for f in _faces(data, axes, k, scale)]
    out = []
    uncertain = []
    work = candidates = 0

    def tick():
        nonlocal work
        if work >= budget:
            raise _Stop("budget")
        work += 1

    try:
        for fa in faces:
            if fa.side or not fa.exit:
                continue
            for fb in faces:
                if not fb.side or fb.exit or (selection is not None and (fa.block, fb.block) not in selection):
                    continue
                if not _overlap(fa.box, fb.box):
                    continue
                candidates += 1
                tick()
                poly = _inside(fa.poly, fb.edges)
                if not poly:
                    continue
                poly = _limit(poly, fa, fb, scale, norms[2], margin)
                if not poly:
                    continue
                if max_depth is not None:
                    poly = _limit(poly, fa, fb, scale, norms[2], max_depth, True)
                    if not poly:
                        continue
                local = [f for f in faces if _overlap(fa.box, f.box) and _overlap(fb.box, f.box)]
                for cell, active in _partition(poly, local, tick):
                    selected = _exposed(active, cell, fa, fb)
                    if selected is False:
                        continue
                    if len(out) + len(uncertain) >= capacity:
                        raise _Stop("capacity")
                    if fa.grazing(axes[2]) or fb.grazing(axes[2]):
                        raise _Stop("grazing")
                    ring = _ring(cell, (0, 0, 1))
                    xy = np.array([[p[k] / (scale * p[3]) / sqrt(norms[k]) for k in range(2)] for p in ring])
                    gaps = np.array([float((fb.height(p) - fa.height(p)) / scale) / sqrt(norms[2]) for p in ring])
                    twice = sum(F(p[0] * q[1] - p[1] * q[0], p[3] * q[3]) for p, q in zip(ring, ring[1:] + ring[:1]))
                    area = float(twice / (2 * scale**2)) / sqrt(norms[0] * norms[1])
                    if not np.isfinite(area) or area <= 0 or len(np.unique(xy, axis=0)) != len(ring):
                        raise _Stop("precision")
                    line = _difference(fb, fa)
                    den = fa.h[2] * fb.h[2]
                    coeff = np.array(
                        [line[k] / den * sqrt(norms[k] / norms[2]) for k in (0, 1)]
                        + [line[3] / (scale * den) / sqrt(norms[2])]
                    )
                    target = out if selected else uncertain
                    target.append(Fragment(fa.anchors(ring, scale), fb.anchors(ring, scale), xy, gaps, area, coeff))
    except ArithmeticError:
        return Region("precision", unit, (), candidates, work)
    except _Stop as exc:
        return Region(str(exc), unit, (), candidates, work)
    return Region("partial" if uncertain else "ok", unit, tuple(out), candidates, work, tuple(uncertain))
