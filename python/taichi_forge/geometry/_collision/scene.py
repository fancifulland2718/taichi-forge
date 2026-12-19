"""Private batches over fixed placements. Geometry and local BVHs are shared.

Rows are world-space f32. A sweep has (start, end, radius, margin), a ray
(origin, direction, inclusive start, inclusive end). A query never mutates
the index. Changes and queries on a binding must be serialized by its owner.
"""

from dataclasses import dataclass

import numpy as np

import taichi_forge as ti

from .._core.homogeneous import _cross, _dot, _lift
from .._core.host import _budget, _freeze
from .._core.storage import _bounded_f32, _buffer
from .._index.box_index import BoxIndex
from .common import _I3
from .solid import Solid, _crossing, _distance
from .sweep import CLEAR, UNKNOWN, _clip, _leaf

_V = ti.math.vec3
_PAIR = ti.types.vector(2, ti.i32)
_MAP = ti.types.matrix(3, 4, ti.f32)


@ti.kernel
def _scatter(
    rows: ti.types.ndarray(ti.i32, 1),
    spans: ti.types.ndarray(_PAIR, 1),
    maps: ti.types.ndarray(_MAP, 1),
    limits: ti.types.ndarray(_V, 1),
    dst: ti.types.ndarray(_PAIR, 1),
    poses: ti.types.ndarray(_MAP, 1),
    boxes: ti.types.ndarray(_V, 1),
):
    for i in range(rows.shape[0]):
        j = rows[i]
        dst[j], poses[j] = spans[i], maps[i]
        boxes[2 * j], boxes[2 * j + 1] = limits[2 * i], limits[2 * i + 1]


@ti.func
def _pick(o, d, a, b, c, start, stop, mode, m, guard):
    # Reject separated signs before uncertain coplanarity. No relaxed interval.
    x, y, z = a - o, b - o, c - o
    n = (b - a).cross(c - a)
    den, h = n.dot(d), x.dot(n)
    e = ti.Vector([y.cross(z).dot(d), z.cross(x).dot(d), x.cross(y).dot(d)])
    eps = guard * 8.0 * ti.abs(d).max()
    tol = guard * 16.0 * m
    status = 0
    w = ti.Vector.zero(ti.f64, 3)
    t = ti.cast(0.0, ti.f64)
    if mode != 0 and ti.abs(d).max() > 0.0 and not (e.min() < -eps and e.max() > eps):
        u, v = h - den * start, h - den * stop
        if not ((u > tol and v > tol) or (u < -tol and v < -tol) or (mode == 2 and den > eps)):
            status = -1
            if ti.abs(den) > eps and ti.abs(e).min() > eps and ti.min(ti.abs(u), ti.abs(v)) > tol:
                status = 1
                w = e / den
                t = h / den
    return status, t, w, den < 0.0


@ti.kernel
def _query(
    index: ti.template(),
    spans: ti.types.ndarray(_PAIR, 1),
    maps: ti.types.ndarray(_MAP, 1),
    x: ti.types.ndarray(_V, 1),
    faces: ti.types.ndarray(_I3, 1),
    leaves: ti.types.ndarray(ti.i32, 1),
    bounds: ti.types.ndarray(_V, 1),
    visibility: ti.types.ndarray(ti.i32, 1),
    q: ti.types.ndarray(ti.f32, 2),
    ranges: ti.types.ndarray(_V, 1),
    out: ti.types.ndarray(ti.f64, 2),
    steps: ti.i32,
    limit: ti.i32,
    ray: ti.template(),
):
    for i in range(q.shape[0]):
        src = ti.Vector([ti.cast(q[i, k], ti.f64) for k in ti.static(range(3))])
        vec = ti.Vector([ti.cast(q[i, k + 3], ti.f64) for k in ti.static(range(3))])
        start, stop = ti.cast(q[i, 6], ti.f64), ti.cast(q[i, 7], ti.f64)
        radius = start + stop
        if ti.static(ray):
            radius = ti.cast(0.0, ti.f64)
        inf = ti.cast(ti.math.inf, ti.f64)
        low, best, runner, pending = inf, inf, inf, inf
        weights = ti.Vector.zero(ti.f64, 3)
        source, face, front = -1, -1, 0
        initial, blocked = 0, 0
        cursor, top, candidates, nodes, tests, doubts, overflow = 1, 0, 0, 0, 0, 0, 0
        while cursor:
            hit = index.next_overlap(cursor, ranges[2 * i], ranges[2 * i + 1])
            cursor = hit.cursor
            top += hit.visited
            row = hit.row
            if row >= 0:
                if candidates >= limit:
                    overflow = 1
                    cursor = 0
                else:
                    candidates += 1
                    base, n = spans[row][0], spans[row][1]
                    pose = ti.cast(maps[row], ti.f64)
                    R = ti.Matrix([[pose[j, k] for k in ti.static(range(3))] for j in ti.static(range(3))])
                    shift = ti.Vector([pose[k, 3] for k in ti.static(range(3))])
                    o = src - shift
                    p, v = o, (vec - shift) - o
                    offset = 4 * base
                    extent = 8.0 * ti.cast(ti.max(ti.abs(bounds[offset + 2]), ti.abs(bounds[offset + 3])).max(), ti.f64)
                    m = ti.max(extent, ti.abs(o).max(), radius, 2.0**-40)
                    if ti.static(ray):
                        p, v = o + start * vec, (stop - start) * vec
                        m = ti.max(m, ti.max(ti.abs(start), ti.abs(stop)) * ti.abs(vec).max())
                    else:
                        m = ti.max(m, ti.abs(vec - shift).max())
                    pad = m * (2.0**-40)
                    guard = pad * m
                    d = ti.Vector([ti.cast(1.0, ti.f64), ti.cast(0.375, ti.f64), ti.cast(0.21875, ti.f64)])
                    parity, inside_box, node = 0, 0, 1
                    uncertain_start, nearest = 0, -1
                    near_low, near_high, second = inf, inf, inf
                    near_weights = ti.Vector.zero(ti.f64, 3)
                    while node:
                        nodes += 1
                        a0 = ti.cast(bounds[offset + 2 * node], ti.f64)
                        a1 = ti.cast(bounds[offset + 2 * node + 1], ti.f64)
                        center = R @ ((a0 + a1) * 0.5)
                        half = ti.abs(R) @ ((a1 - a0) * 0.5)
                        lo, hi = center - half, center + half
                        left, right = _clip(p, v, lo, hi, radius, pad)
                        test = left <= right
                        count = False
                        # Closed solid membership needs a parity ray independent
                        # of the trajectory, even for a stationary interior query.
                        if ti.static(not ray):
                            test = test and left <= best
                            if node == 1 and left == 0.0 and (p >= lo - pad).all() and (p <= hi + pad).all():
                                inside_box = 1
                            count = (
                                inside_box != 0
                                and ti.max(0.0, ((lo - p - pad) / d).max()) <= ((hi - p + pad) / d).min()
                            )
                        if (test or count) and node < n:
                            node *= 2
                        else:
                            if test or count:
                                tests += 1
                                j = leaves[base + node - n]
                                ids = faces[base + j]
                                a = R @ ti.cast(x[ids[0]], ti.f64)
                                b = R @ ti.cast(x[ids[1]], ti.f64)
                                c = R @ ti.cast(x[ids[2]], ti.f64)
                                state, side = 0, 0
                                l, h = left, right
                                w = ti.Vector.zero(ti.f64, 3)
                                if ti.static(ray):
                                    state, t, w, orientation = _pick(
                                        o, vec, a, b, c, start, stop, visibility[base + j], m, guard
                                    )
                                    # The tie key is the reported f32 depth. Do not trim the next ray by it.
                                    h = ti.cast(ti.cast(t, ti.f32), ti.f64)
                                    l = h
                                    side = ti.cast(orientation, ti.i32)
                                else:
                                    if count:
                                        crossing = _crossing(p, a, b, c, d, guard, m)
                                        if crossing < 0:
                                            uncertain_start = 1
                                        else:
                                            parity = parity ^ crossing
                                    if test:
                                        # Every possible initial witness passes the
                                        # expanded box at t=0. Keep the closest
                                        # feasible one, even after finding a hit.
                                        possible = False
                                        if left == 0.0:
                                            l0, h0, w0 = _distance(p, a, b, c, guard)
                                            possible = l0 <= radius * radius + guard
                                            if possible:
                                                if h0 < near_high or (h0 == near_high and j < nearest):
                                                    second = near_low
                                                    nearest, near_high, near_weights = j, h0, w0
                                                else:
                                                    second = ti.min(second, l0)
                                                near_low = ti.min(near_low, l0)
                                        if not possible:
                                            state, l, h, w, attempts, features = _leaf(
                                                p, v, a, b, c, left, right, radius * radius, guard, steps
                                            )
                                if state < 0:
                                    doubts += 1
                                    pending = ti.min(pending, l)
                                elif state == 1:
                                    prior = hit.source < source or (hit.source == source and j < face)
                                    if h < best or (h == best and prior):
                                        runner = low
                                        best, source, face, weights, front = h, hit.source, j, w, side
                                    else:
                                        runner = ti.min(runner, l)
                                    low = ti.min(low, l)
                            while node & 1:
                                node >>= 1
                            if node:
                                node += 1
                    if ti.static(not ray):
                        if near_high < radius * radius - guard:
                            if initial == 0 or hit.source < source:
                                source, face, weights = hit.source, nearest, near_weights
                            if initial or second <= near_high:
                                runner = ti.cast(0.0, ti.f64)
                            initial = 1
                            low, best = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
                        elif nearest >= 0 or parity or uncertain_start:
                            # Deep interior needs a nearest witness, a grazing
                            # start needs a sign. Neither can be skipped globally.
                            blocked = 1
                            pending = ti.cast(0.0, ti.f64)
                            doubts += 1
        state = 0
        if face >= 0:
            state = 1
        # Only a strictly later pending interval may be ignored.
        uncertain = pending < inf and pending <= best
        if ti.static(ray):
            uncertain = doubts > 0
        elif initial:
            state = 2
            uncertain = blocked != 0
        if overflow or uncertain:
            state, source, face, front = -1, -1, -1, 0
            low = ti.min(low, pending)
            if overflow:
                low = ti.cast(0.0, ti.f64)
        if ti.static(not ray):
            low, best = ti.min(low, 1.0), ti.min(best, 1.0)
        out[i, 0], out[i, 1], out[i, 2] = state, low, best
        out[i, 3], out[i, 4], out[i, 5], out[i, 6] = source, face, runner <= best and state > 0, front
        for k in ti.static(range(3)):
            out[i, k + 7] = weights[k]
        out[i, 10], out[i, 11], out[i, 12], out[i, 13], out[i, 14], out[i, 15] = (
            top,
            candidates,
            nodes,
            tests,
            doubts,
            overflow,
        )


def _indices(a, size=None):
    v = np.asarray(a)
    if (
        v.ndim != 1
        or not len(v)
        or v.dtype.kind not in "iu"
        or v.min() < 0
        or v.max() > 2147483647
        or (size is not None and v.max() >= size)
    ):
        raise ValueError("invalid index vector")
    return np.ascontiguousarray(v, dtype=np.int32)


def _check_orientation(linear):
    """Require a positive determinant for each bounded f32 matrix promoted to f64."""
    rows = range(len(linear))
    if len(linear) > 1:
        (a, b, c), (d, e, f), (g, h, i) = linear.transpose(1, 2, 0)
        # Each f32 pair product is exact. Each term sees at most four
        # roundings including the final additions. The factor of eight
        # also covers rounding the sum of magnitudes (see geometry_scene.md).
        x = a * (e * i - f * h)
        y = b * (f * g - d * i)
        z = c * (d * h - e * g)
        bound = (abs(x) + abs(y) + abs(z)) * (8 * np.finfo(np.float64).eps)
        rows = np.flatnonzero(x + y + z <= bound)
    for row in rows:
        a, b, c = [v[:3] for v in map(_lift, linear[row])]
        if _dot(_cross(a, b), c) <= 0:
            raise ValueError("expected positive determinant")


def _outward(lo, hi, scale):
    # Include the magnitudes of the operands even for near-cancellation.
    pad = np.maximum(scale * 2.0**-40, 1.0e-32)
    return np.stack(
        (
            np.nextafter((lo - pad).astype("f"), np.float32(-np.inf)),
            np.nextafter((hi + pad).astype("f"), np.float32(np.inf)),
        ),
        axis=1,
    ).reshape(-1, 3)


class Assets:
    """Pack each distinct Solid once, irrespective of world or placement count.

    Visibility per source triangle is 0 (excluded), 1 (two sided), or 2
    (front only). No visibility filter ever applies to a sweep.
    """

    def __init__(self, solids, visibility=None):
        self.solids = tuple(solids)
        if (
            not self.solids
            or not all(isinstance(s, Solid) for s in self.solids)
            or len(set(self.solids)) != len(self.solids)
        ):
            raise ValueError("supply each Solid once")
        if visibility is None:
            visibility = [np.ones(len(s.t), np.int32) for s in self.solids]
        if len(visibility) != len(self.solids):
            raise ValueError("one visibility table per asset")
        vertex, face = 0, 0
        spans, tri, boxes, modes = [], [], [], []
        for s, mask in zip(self.solids, visibility):
            mask = _indices(mask, 3)
            if len(mask) != len(s.t) or face + len(mask) >= 2**27 or vertex + len(s.x) >= 2**27:
                raise ValueError("invalid mask size or packed asset size")
            spans.append([face, len(mask)])
            tri.append(s.t + vertex)
            boxes.append(np.stack([s._lo, s._hi], axis=1).reshape(-1, 3))
            modes.append(_freeze(mask))
            face += len(mask)
            vertex += len(s.x)
        self.visibility = tuple(modes)
        self._spans = np.array(spans, "i")
        self._lo = np.array([s._lo[1] for s in self.solids])
        self._hi = np.array([s._hi[1] for s in self.solids])
        self._args = (
            _buffer(_V, np.vstack([s.x for s in self.solids])),
            _buffer(_I3, np.vstack(tri).astype("i")),
            _buffer(ti.i32, np.concatenate([s._leaf.to_numpy() for s in self.solids])),
            _buffer(_V, np.vstack(boxes).astype("f")),
            _buffer(ti.i32, np.concatenate(modes)),
        )
        # Additional device arrays only. The original Solid remains alive.
        self.payload_bytes = 12 * vertex + 68 * face


@dataclass(frozen=True)
class Batch:
    """Host snapshot. Only a confirmed row has a usable instance and face.

    A sweep returns [lower,upper] and one feasible representative at upper.
    A ray returns a reported depth in upper. Ambiguous representatives are
    reproducible labels, never a claim about a unique contact normal.
    """

    state: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    instance: np.ndarray
    face: np.ndarray
    ambiguous: np.ndarray
    front: np.ndarray
    weights: np.ndarray
    visits: np.ndarray  # top nodes, placements, bottom nodes, transformed triangles, doubts, overflow
    refined: np.ndarray
    _generation: object
    _ray: bool

    @property
    def safe32(self):
        if self._ray:
            raise ValueError("ray depth is not a safe motion fraction")
        limit = np.nextafter(self.lower, 0.0)
        limit[self.state == CLEAR] = 1.0
        f = limit.astype("f")
        over = f.astype(float) > limit
        f[over] = np.nextafter(f[over], np.float32(0))
        return f


class Instances:
    """One mutable top level per world. Bindings never own expanded geometry."""

    def __init__(self, assets, ids, slots, poses):
        ids = _indices(ids)
        if len(ids) >= 2**26 or len(np.unique(ids)) != len(ids):
            raise ValueError("expected distinct stable i32 IDs")
        self.assets, self.ids = assets, _freeze(ids)
        self._by_id = {int(v): i for i, v in enumerate(ids)}
        self._slots, self._poses, self._limits = self._prepare(len(ids), slots, poses)
        self._spans = _buffer(_PAIR, assets._spans[self._slots])
        self._maps = _buffer(_MAP, self._poses)
        self._boxes = _buffer(_V, self._limits)
        self._index = BoxIndex(self._boxes, ids)
        self._generation = object()
        self.payload_bytes = len(ids) * (8 + 48 + 24 + 48 + 8)

    def _prepare(self, n, slots, poses):
        slots = _indices(slots, len(self.assets.solids))
        p = _bounded_f32(poses)
        if len(slots) != n or p.shape != (n, 3, 4) or np.max(abs(p[:, :, :3])) > 2:
            raise ValueError("expected one bounded forward map per placement")
        r = p[:, :, :3].astype(float)
        _check_orientation(r)
        shift = p[:, :, 3].astype(float)
        a, b = self.assets._lo[slots], self.assets._hi[slots]
        center = shift + np.einsum("ijk,ik->ij", r, (a + b) * 0.5)
        magnitude = np.abs(r, out=r)  # Reuse the private f64 copy after computing the center.
        extent = np.einsum("ijk,ik->ij", magnitude, (b - a) * 0.5)
        scale = abs(shift) + np.einsum("ijk,ik->ij", magnitude, np.maximum(abs(a), abs(b)))
        return slots.copy(), p.copy(), _outward(center - extent, center + extent, scale)

    def update(self, ids, poses, *, slots=None):
        """Scatter only changed records, then perform one full top-level refit."""
        if self._generation is None:
            raise RuntimeError("incomplete update, reconstruct the binding")
        ids = _indices(ids)
        first = self._by_id[ids[0]]
        target = slice(first, first + len(ids))
        if np.array_equal(ids, self.ids[target]):
            # Storage order is fixed even after a BVH reorder. These IDs are already unique.
            rows = np.arange(first, target.stop, dtype="i")
        else:
            rows = np.array([self._by_id[i] for i in ids], "i")
            if len(np.unique(rows)) != len(rows):
                raise ValueError("duplicate updates")
            target = rows
        slots, p, limits = self._prepare(len(rows), self._slots[target] if slots is None else slots, poses)
        self._generation = None
        _scatter(rows, self.assets._spans[slots], p, limits, self._spans, self._maps, self._boxes)
        self._index.refit(self._boxes)
        self._slots[target], self._poses[target] = slots, p
        self._limits.reshape(-1, 2, 3)[target] = limits.reshape(-1, 2, 3)
        self._generation = object()

    def reorder(self):
        generation = self._generation
        self._generation = None
        self._index.reorder(self._boxes)
        self._generation = generation

    def interpolate(self, batch, corners):
        """One (source face, corner, ...) array per asset. Misses yield NaN."""
        if self._generation is None or batch._generation is not self._generation:
            raise ValueError("foreign or stale result")
        if len(corners) != len(self.assets.solids):
            raise ValueError("expected one corner table per asset")
        tail = np.shape(corners[0])[2:]
        result = np.full((len(batch.state), *tail), np.nan)
        valid = np.flatnonzero(batch.face >= 0)
        slots = self._slots[[self._by_id[i] for i in batch.instance[valid]]]
        for j, (s, attr) in enumerate(zip(self.assets.solids, corners)):
            if np.shape(attr) != (len(s.t), 3, *tail):
                raise ValueError("incompatible source corner table")
            rows = valid[slots == j]
            result[rows] = np.einsum("ij,ij...->i...", batch.weights[rows], np.asarray(attr)[batch.face[rows]])
        return result

    def sweep(self, rows, *, steps=26, capacity=None, exact_budget=0):
        return self._run(rows, False, steps, capacity, exact_budget)

    def pick(self, rows, *, capacity=None, exact_budget=0):
        return self._run(rows, True, 0, capacity, exact_budget)

    def _run(self, rows, ray, steps, capacity, budget):
        if self._generation is None:
            raise RuntimeError("incomplete update, reconstruct the binding")
        q = np.ascontiguousarray(_bounded_f32(rows))
        steps, budget = _budget(steps), _budget(budget)
        limit = len(self.ids) if capacity is None else min(len(self.ids), _budget(capacity))
        if steps > 64 or q.ndim != 2 or q.shape[1] != 8 or not 0 < len(q) < 2**24:
            raise ValueError("expected nonempty (n,8), at most 64 bisections")
        a, b = q[:, :3].astype(float), q[:, 3:6].astype(float)
        if ray:
            if np.any(q[:, 6] > q[:, 7]):
                raise ValueError("reversed interval")
            u, v = b * q[:, 6:7], b * q[:, 7:8]
            limits = _outward(a + np.minimum(u, v), a + np.maximum(u, v), abs(a) + np.maximum(abs(u), abs(v)))
        else:
            if np.any(q[:, 6:] < 0):
                raise ValueError("negative radius or margin")
            r = q[:, 6:].sum(axis=1, dtype=float, keepdims=True)
            limits = _outward(np.minimum(a, b) - r, np.maximum(a, b) + r, np.maximum(abs(a), abs(b)) + r)
        out = np.empty((len(q), 16))
        _query(self._index, self._spans, self._maps, *self.assets._args, q, limits, out, steps, limit, ray)
        refined = np.zeros(len(q), bool)
        ids = np.flatnonzero(out[:, 0] == UNKNOWN)[:budget]
        if len(ids):
            from .scene_exact import refine

            refine(self, q, limits, ids, ray, out)
            refined[ids] = True
        miss = out[:, 4] < 0
        out[miss, 7:10] = 0.0
        if ray:
            out[miss, 1:3] = np.inf
        return Batch(
            out[:, 0].astype("i"),
            out[:, 1],
            out[:, 2],
            out[:, 3].astype("i"),
            out[:, 4].astype("i"),
            out[:, 5].astype(bool),
            out[:, 6].astype(bool),
            out[:, 7:10],
            out[:, 10:].astype("i"),
            refined,
            self._generation,
            ray,
        )
