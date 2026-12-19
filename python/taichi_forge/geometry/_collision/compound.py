"""Experimental occupied-set queries. No signed depth or contact manifold.

All inputs are stored float32. The reference geometry uses exact arithmetic
on those bits, including the forward affine maps. See geometry_compound.md.
"""

from dataclasses import dataclass
from operator import index

import numpy as np

import taichi_forge as ti

from .._core.capabilities import has_f64
from .._core.closed_surface import _admit, _embedded
from .._core.homogeneous import _cross, _dot, _lift
from .._core.storage import _bounded_f32, _buffer
from .._core.topology import SurfaceTopology
from .._queries.triangle import _project64
from .common import _D3, _I3, _feasible
from .common import CLEAR as CLEAR
from .common import HIT as HIT
from .common import UNKNOWN as UNKNOWN


@ti.func
def _block(q, pose, span, verts, faces, m, guard, threshold_lo, threshold_hi, scan):
    # The largest plane height is only a seed. Never reject on its sign,
    # ordering, or on an extension of a finite triangle.
    peak = -ti.cast(ti.math.inf, ti.f64)
    seed = span[2]
    inside = True
    for j in range(span[2], span[3]):
        f = faces[j]
        a, b, c = verts[pose, f.x], verts[pose, f.y], verts[pose, f.z]
        n = (b - a).cross(c - a)
        side = (q - a).dot(n)
        if side >= -8.0 * guard * m:
            inside = False
        if n.dot(n) > 0.0:
            h = side / ti.sqrt(n.dot(n))
            if h > peak:
                peak, seed = h, j

    w = ti.Vector.zero(ti.f64, 3)
    face = -1
    y = q
    lo, hi, residual = ti.cast(0, ti.f64), ti.cast(0, ti.f64), ti.cast(0, ti.f64)
    projected = 0
    if scan or not inside:
        full = scan
        while True:
            start, end = seed, seed + 1
            if full:
                start, end = span[2], span[3]
            best = ti.cast(ti.math.inf, ti.f64)
            for j in range(start, end):
                f = faces[j]
                weights, _, d2 = _project64(q, verts[pose, f.x], verts[pose, f.y], verts[pose, f.z])
                if d2 < best:
                    best, face, w = d2, j, _feasible(weights)
            projected += end - start
            f = faces[face]
            y = w.x * verts[pose, f.x] + w.y * verts[pose, f.y] + w.z * verts[pose, f.z]
            u = q - y
            residual = ti.cast(0, ti.f64)
            for k in range(span[0], span[1]):
                residual = ti.max(residual, u.dot(verts[pose, k] - y))
            # Expand |q-x|^2 around feasible y and drop |x-y|^2.
            hi = u.dot(u) + guard
            lo = ti.max(0.0, u.dot(u) - 2.0 * residual - guard)
            if full or (residual <= guard and (hi <= threshold_lo or lo > threshold_hi)):
                break
            full = 1
        face -= span[2]
        if inside:
            lo, hi, residual, face = 0.0, 0.0, 0.0, -1
            w, y = ti.Vector.zero(ti.f64, 3), q
    return lo, hi, face, w, y, residual, projected


@ti.kernel
def _batch(
    verts: ti.types.ndarray(_D3, 2),
    faces: ti.types.ndarray(_I3, 1),
    spans: ti.types.ndarray(ti.types.vector(4, ti.i32), 1),
    boxes: ti.types.ndarray(_D3, 2),
    offsets: ti.types.ndarray(_D3, 1),
    queries: ti.types.ndarray(ti.f32, 2),
    rows: ti.types.ndarray(ti.f64, 2),
    extent: ti.f64,
    count: ti.i32,
    scan: ti.i32,
    any_hit: ti.i32,
    workers: ti.i32,
):
    for row in range(count * workers):
        i, lane = row % count, row // count
        q = ti.Vector([ti.cast(queries[i, k], ti.f64) for k in ti.static(range(3))])
        limit = ti.cast(queries[i, 3], ti.f64) + ti.cast(queries[i, 4], ti.f64)
        t = limit * limit
        err = t * (2.0**-48)
        inf = ti.cast(ti.math.inf, ti.f64)
        low, high, runner = inf, inf, inf
        chosen, face, visited, projected = -1, -1, 0, 0
        w, delta = ti.Vector.zero(ti.f64, 3), ti.Vector.zero(ti.f64, 3)
        point = q
        residual = ti.cast(0, ti.f64)
        for j in range(lane * boxes.shape[0] // workers, (lane + 1) * boxes.shape[0] // workers):
            pose, part = j // spans.shape[0], j % spans.shape[0]
            p = q - offsets[pose]
            m = ti.max(extent, ti.abs(p).max())
            guard = (2.0**-41) * m * m
            v = ti.max(0.0, boxes[j, 0] - p, p - boxes[j, 1])
            cutoff = high
            if any_hit:
                cutoff = t + err
            if not scan and v.dot(v) - guard > cutoff:
                continue
            visited += 1
            a, b, f, weights, y, h, n = _block(p, pose, spans[part], verts, faces, m, guard, t - err, t + err, scan)
            projected += n
            if b < high:
                point = y + offsets[pose]
                if f < 0:
                    point = q
                runner = low
                high, chosen, face, w, delta, residual = b, j, f, weights, p - y, h
            else:
                runner = ti.min(runner, a)
            low = ti.min(low, a)
            if any_hit and high <= t - err:
                break
        state = -1
        if high <= t - err:
            state = 1
        elif low > t + err:
            state = 0
        rows[row, 0], rows[row, 1], rows[row, 2] = state, visited, projected
        if not any_hit:
            rows[row, 3], rows[row, 4], rows[row, 5] = low, high, chosen
            rows[row, 6], rows[row, 7], rows[row, 8] = face, ti.cast(runner <= high, ti.i32), residual
            for k in ti.static(range(3)):
                rows[row, 15 + k] = point[k]
                rows[row, 9 + k], rows[row, 12 + k] = w[k], delta[k]


@ti.kernel
def _reduce(
    src: ti.types.ndarray(ti.f64, 2), rows: ti.types.ndarray(ti.f64, 2), count: ti.i32, workers: ti.i32, any_hit: ti.i32
):
    for i in range(count):
        state, visited, projected = 0, 0, 0
        low = ti.cast(ti.math.inf, ti.f64)
        high, runner = low, low
        winner = i
        for k in range(workers):
            j = k * count + i
            s = ti.cast(src[j, 0], ti.i32)
            if s == 1 or state == 0:
                state = s
            visited += ti.cast(src[j, 1], ti.i32)
            projected += ti.cast(src[j, 2], ti.i32)
            if not any_hit:
                a, b = src[j, 3], src[j, 4]
                if b < high:
                    runner, high, winner = low, b, j
                else:
                    runner = ti.min(runner, a)
                low = ti.min(low, a)
        rows[i, 0], rows[i, 1], rows[i, 2] = state, visited, projected
        if not any_hit:
            rows[i, 3] = low
            for k in ti.static(range(4, 18)):
                rows[i, k] = src[winner, k]
            if runner <= high:
                rows[i, 7] = 1.0


@dataclass(frozen=True)
class Decisions:
    state: np.ndarray  # -1 unknown, 0 clear, 1 closed contact
    visited: np.ndarray
    projected: np.ndarray
    refined: np.ndarray  # CPU rows, never implicit


@dataclass(frozen=True)
class Nearest(Decisions):
    lower2: np.ndarray
    upper2: np.ndarray
    instance: np.ndarray
    part: np.ndarray
    triangle: np.ndarray  # local to the part, -1 for a containment witness
    ambiguous: np.ndarray  # another block might attain the minimum
    residual: np.ndarray  # computed support excess, not a rejection predicate
    weights: np.ndarray
    point: np.ndarray
    normal: np.ndarray
    normal_valid: np.ndarray

    @property
    def membership(self):
        """Closed point membership, independent of sphere radius and margin."""
        return np.where(self.upper2 == 0, HIT, np.where(self.lower2 > 0, CLEAR, UNKNOWN))


def _pack(parts):
    vx, tri, bounds = [], [], []
    nv = nt = 0
    for part in parts:
        x, t = _bounded_f32(part.vertices), np.asarray(part.triangles)
        if x.ndim != 2 or x.shape[1] != 3:
            raise ValueError("expected XYZ vertices")
        topology = SurfaceTopology(len(x), t)
        points, polys, planes, _ = _admit(topology, x, t)
        _embedded(x, t, polys, planes)
        if any(_dot(p, h) > 0 for h in planes for p in points):
            raise ValueError("face is not a support of the packed convex solid")
        vx.append(x)
        tri.append(t.astype(np.int32) + nv)
        bounds.append((nv, nv + len(x), nt, nt + len(t)))
        nv += len(x)
        nt += len(t)
    if not bounds:
        raise ValueError("empty compound")
    return np.vstack(vx), np.vstack(tri), np.array(bounds, np.int32)


_QUERY_BYTES = 5 * 4
_RESULT_BYTES = 18 * 8


class Compound:
    """One fixed asset, a fixed number of forward instances and reusable scratch.

    query rows: world x,y,z, nonnegative radius, nonnegative margin.
    Workers split placed parts into contiguous groups per query.
    Each call returns a host snapshot. No background updates or implicit repair.
    """

    def __init__(self, parts, capacity, poses=None, *, workers=1):
        if ti.cfg.fast_math or not has_f64():
            raise RuntimeError("requires native f64 and fast_math=False")
        self.capacity = index(capacity)
        if self.capacity <= 0:
            raise ValueError("positive batch capacity required")
        self._x, self._t, self._spans = _pack(parts)
        self._extent = max(2.0**-40, 8 * float(np.abs(self._x).max()))
        if poses is None:
            poses = np.eye(3, 4, dtype=np.float32)[None]
        self._count = len(poses)
        if not self._count:
            raise ValueError("empty instance table")
        capacity = self.capacity
        self._workers = index(workers)
        blocks = self._count * len(self._spans)
        if not 1 <= self._workers <= blocks:
            raise ValueError("expected 1..number of placed blocks workers")
        if (
            max(
                self._workers * blocks,
                capacity * self._workers * 18,
                self._count * len(self._x) * 3,
                6 * blocks,
                self._count * (len(self._t) + len(self._spans)),
            )
            >= 2**31
        ):
            raise ValueError("compound exceeds i32 index range")
        self._faces = _buffer(_I3, self._t)
        self._ranges = _buffer(ti.types.vector(4, ti.i32), self._spans)
        self._vertices = ti.ndarray(_D3, shape=(self._count, len(self._x)))
        self._boxes = ti.ndarray(_D3, shape=(self._count * len(self._spans), 2))
        self._offsets = ti.ndarray(_D3, shape=self._count)
        self._queries = ti.ndarray(ti.f32, shape=(capacity, 5))
        self._rows = ti.ndarray(ti.f64, shape=(capacity, 18))
        self._scratch = self._rows if self._workers == 1 else ti.ndarray(ti.f64, shape=(capacity * self._workers, 18))
        # Charge a fixed setup cost in equivalent transfer bytes for the
        # extra marshaling. Vulkan can avoid separate transfer submissions.
        self._staging_overhead = 0 if ti.cfg.arch == ti.vulkan else 512 * 1024
        self.update(poses)

    @property
    def payload_bytes(self):
        """Device array payload excluding allocator overhead and runtime caches."""
        return (
            self._t.nbytes
            + self._spans.nbytes
            + self._count * (24 * (len(self._x) + 1) + 48 * len(self._spans))
            + self.capacity * (_QUERY_BYTES + _RESULT_BYTES * (1 + (self._workers if self._workers > 1 else 0)))
        )

    def update(self, poses):
        p = _bounded_f32(poses)
        if p.shape != (self._count, 3, 4) or np.max(np.abs(p[:, :, :3])) > 2:
            raise ValueError("expected the same number of 3x4 maps with bounded linear part")
        for rows in p[:, :, :3]:
            a, b, c = [v[:3] for v in map(_lift, rows)]
            if _dot(_cross(a, b), c) <= 0:
                raise ValueError("expected positive determinant")
        self._poses = p.copy()
        # Multiply before adding translation. No inverse or orthogonality assumption.
        world = self._poses[:, :, :3].astype(float) @ self._x.astype(float).T
        world = np.ascontiguousarray(world.transpose(0, 2, 1))
        starts = self._spans[:, 0]
        boxes = np.stack([op.reduceat(world, starts, axis=1) for op in (np.minimum, np.maximum)], axis=2)
        self._vertices.from_numpy(world)
        self._offsets.from_numpy(np.ascontiguousarray(self._poses[:, :, 3], dtype=float))
        self._boxes.from_numpy(boxes.reshape(-1, 2, 3))

    def _run(self, queries, scan, any_hit, exact_budget):
        q = _bounded_f32(queries)
        if q.ndim != 2 or q.shape[1] != 5 or not 0 < len(q) <= self.capacity or np.any(q[:, 3:] < 0):
            raise ValueError("expected 1..capacity rows of (x,y,z,radius,margin)")
        budget = index(exact_budget)
        if budget < 0:
            raise ValueError("negative CPU refinement budget")
        # Both external arrays can travel in both directions. Also charge
        # the private input copy that keeps writeback away from callers.
        saved = (self.capacity - 2 * len(q)) * (_QUERY_BYTES + _RESULT_BYTES)
        compact = saved > self._staging_overhead + q.nbytes
        if compact:
            queries_in = q.copy(order="C")
            rows = np.zeros((len(q), 18), np.float64)
        else:
            queries_in, rows = self._queries, self._rows
            if len(q) < self.capacity:
                qbuf = np.zeros((self.capacity, 5), np.float32)
                qbuf[: len(q)] = q
            else:
                qbuf = np.ascontiguousarray(q)
            queries_in.from_numpy(qbuf)
        scratch = rows if self._workers == 1 else self._scratch
        _batch(
            self._vertices,
            self._faces,
            self._ranges,
            self._boxes,
            self._offsets,
            queries_in,
            scratch,
            self._extent,
            len(q),
            scan,
            any_hit,
            self._workers,
        )
        if self._workers > 1:
            _reduce(scratch, rows, len(q), self._workers, any_hit)
        out = rows if compact else rows.to_numpy()[: len(q)]
        refined = np.zeros(len(q), bool)
        pending = np.flatnonzero(out[:, 0] == UNKNOWN)[:budget]
        if len(pending):
            from .compound_exact import refine

            refine(self._x, self._t, self._spans, self._poses, q, pending, out)
            refined[pending] = True
        return out, refined

    def overlaps(self, queries, *, exact_budget=0):
        """Stop each worker at its first proven hit. No distance or winner is implied."""
        a, refined = self._run(queries, False, True, exact_budget)
        return Decisions(*(a[:, k].astype(np.int32) for k in range(3)), refined)

    def nearest(self, queries, *, scan=False, exact_budget=0):
        """Nearest feasible witness, squared distance enclosure and closed decision."""
        a, refined = self._run(queries, scan, False, exact_budget)
        pose, part = np.divmod(a[:, 5].astype(np.int32), len(self._spans))
        delta = a[:, 12:15]
        size = np.linalg.norm(delta, axis=1)
        # Suppress unstable directions when the projection error bound is
        # larger than 1% of separation, even if the hit is already decided.
        valid = (a[:, 7] == 0) & (size > 0) & (a[:, 3] > 0) & ((a[:, 4] - a[:, 3]) <= 1e-4 * a[:, 3])
        normal = np.zeros_like(delta)
        normal[valid] = delta[valid] / size[valid, None]
        return Nearest(
            *(a[:, k].astype(np.int32) for k in range(3)),
            refined,
            a[:, 3],
            a[:, 4],
            pose,
            part,
            a[:, 6].astype(np.int32),
            a[:, 7].astype(bool),
            a[:, 8],
            a[:, 9:12],
            a[:, 15:18],
            normal,
            valid,
        )
