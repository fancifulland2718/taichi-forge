"""Chain candidate diagnostics. No manifold reduction or solver state."""

from operator import index

import numpy as np

import taichi_forge as ti

from .._core.capabilities import has_f64
from .._core.storage import _vector_table
from .._index.overlap_pairs import BoxRows, OverlapPairs
from .._core.support import interpolate, scatter_add
from .._queries.features import closest_point_segment, closest_segments
from .._queries.triangle import _segment

KEEP, SHARED, ONE_RING, TOO_FAR, UNRESOLVED = 0, 1, 2, 3, 4


@ti.func
def _recheck(a32, b32, c32, d32):
    # An overlap midpoint is not a separation certificate for skew lines.
    # Reassignment to the f32 arguments would narrow before the cross product.
    a, b = ti.cast(a32, ti.f64), ti.cast(b32, ti.f64)
    c, d = ti.cast(c32, ti.f64), ti.cast(d32, ti.f64)
    u, v, r = b - a, d - c, c - a
    best = ti.cast(ti.math.inf, ti.f64)
    st = ti.Vector.zero(ti.f64, 2)
    for j in ti.static(range(4)):
        x = [a, b, c, d][j]
        y, _, t = _segment(x, [c, c, a, a][j], [d, d, b, b][j], ti.f64)
        dist = (x - y).norm_sqr()
        if dist < best:
            best = dist
            if ti.static(j < 2):
                st = ti.Vector([ti.cast(j, ti.f64), t])
            else:
                st = ti.Vector([t, ti.cast(j - 2, ti.f64)])
    n = u.cross(v)
    det = n.norm_sqr()
    if det > 0:
        s, t = r.cross(v).dot(n) / det, r.cross(u).dot(n) / det
        if 0 <= s <= 1 and 0 <= t <= 1:
            dist = (s * u - r - t * v).norm_sqr()
            if dist < best:
                best, st = dist, ti.Vector([s, t])
    return st, ti.sqrt(best)


@ti.data_oriented
class ChainPairs:
    """One unordered chain collection or sphere queries against that collection.

    For balls pass (center, velocity, additive output, radii). The three
    Fields are world-major. Publish all writers together via path.update.
    Limit is a nonnegative physical gap. A raw row retains its rejection code.
    """

    def __init__(
        self,
        path,
        *,
        capacity,
        limit=0.0,
        balls=None,
        indexed=False,
        reject_shared=False,
        reject_ring=False,
        order=None,
    ):
        self.path = path
        self.n = len(path.edges)
        self.limit = float(np.float32(limit))
        if not 0 <= self.limit < np.inf:
            raise ValueError("invalid gap limit")
        self.shared = bool(reject_shared)
        self.ring = bool(reject_ring)
        self.ball = balls is not None
        self.wide = has_f64()
        labels = np.column_stack((np.repeat(np.arange(path.count), np.diff(path.offsets)), np.arange(self.n)))
        self.segments = BoxRows(ti.Vector.field(3, ti.f32, shape=2 * path.worlds * self.n), labels, path.version)
        left, right = self.segments, None
        if self.ball:
            self.center, self.speed, self.out, radii = balls
            r = np.asarray(radii, "f")
            if r.ndim != 1 or not len(r) or not np.isfinite(r).all() or r.min() <= 0:
                raise ValueError("invalid sphere radii")
            self.m = len(r)
            for f in (self.center, self.speed, self.out):
                _vector_table(f)
                if not isinstance(f, ti.Field) or f.shape != (path.worlds * self.m,):
                    raise ValueError("invalid sphere table")
            if (
                any(self.out is f for f in (self.center, self.speed, path.x, path.v, path.out))
                or path.out is self.center
                or path.out is self.speed
            ):
                raise ValueError("aliased output")
            self.radius = ti.field(ti.f32, shape=self.m)
            self.radius.from_numpy(r)
            left = BoxRows(
                ti.Vector.field(3, ti.f32, shape=2 * path.worlds * self.m),
                np.column_stack((np.full(self.m, path.count), np.arange(self.m))),
                path.version,
            )
            right = self.segments
        self.pairs = OverlapPairs(left, right, capacity=capacity, indexed=indexed, order=order)
        size = max(1, index(capacity))
        self.reason = ti.field(ti.i32, shape=size)
        self.params = ti.Vector.field(2, ti.f32, shape=size)
        self.gap = ti.field(ti.f32, shape=size)
        self.normal = ti.Vector.field(3, ti.f32, shape=size)
        self.direction = ti.field(ti.i32, shape=size)

    @ti.kernel
    def _bounds(self):
        for row in range(self.segments.size):
            w, i = row // self.n, row % self.n
            c = self.segments.key[i].x
            lo = ti.math.vec3(ti.math.inf)
            hi = -lo
            if self.path.active(w, c):
                ids = self.path.ids[i]
                a, b = self.path.x[self.path.row(w, ids.x)], self.path.x[self.path.row(w, ids.y)]
                margin = self.path.radius[c] + 0.5 * self.limit
                lo, hi = ti.min(a, b) - margin, ti.max(a, b) + margin
            self.segments.boxes[2 * row], self.segments.boxes[2 * row + 1] = lo, hi
        if ti.static(self.ball):
            for row in self.center:
                r = self.radius[row % self.m] + 0.5 * self.limit
                self.pairs.left.boxes[2 * row] = self.center[row] - r
                self.pairs.left.boxes[2 * row + 1] = self.center[row] + r

    def count(self):
        self._bounds()
        self.pairs.count()

    @ti.func
    def _filter(self, i, j):
        reason = KEEP
        if ti.static(not self.ball):
            if self.segments.key[i].x == self.segments.key[j].x:
                # Simple open chains have one connecting edge at separation two.
                if self.shared and ti.abs(i - j) == 1:
                    reason = SHARED
                elif self.ring and ti.abs(i - j) <= 2:
                    reason = ONE_RING
        return reason

    @ti.func
    def _edge(self, w, j):
        ids = self.path.ids[j]
        return self.path.x[self.path.row(w, ids.x)], self.path.x[self.path.row(w, ids.y)]

    @ti.func
    def _measure(self, w, i, j):
        c, d = self._edge(w, j)
        scale = (d - c).norm()
        r = self.path.radius[self.segments.key[j].x]
        unique = 1
        s, t = 0.0, 0.0
        delta = ti.math.vec3(0.0)
        if ti.static(self.ball):
            p = self.center[w * self.m + i]
            h = closest_point_segment(p, c, d)
            delta = h.point - p
            t = h.t
            r += self.radius[i]
        else:
            a, b = self._edge(w, i)
            h = closest_segments(a, b, c, d)
            s, t = h.s, h.t
            delta = h.second - h.first
            r += self.path.radius[self.segments.key[i].x]
            u, v = b - a, d - c
            scale += u.norm()
            # A near-parallel pair may have a whole interval of minimizers.
            if u.cross(v).norm_sqr() <= 2.0**-40 * u.norm_sqr() * v.norm_sqr():
                unique = 0
        length = delta.norm()
        n = ti.math.vec3(0.0)
        if length > 2.0**-20 * (scale + r) and unique:
            n = delta / length
        else:
            unique = 0
        return ti.Vector([s, t]), length - r, n, unique

    @ti.kernel
    def _refine(self):
        for k in range(self.pairs.offset[self.pairs.left.size] if self.pairs.status[None] == 0 else 0):
            key = self.pairs.key(k)
            i, j = key[2], key[4]
            reason = self._filter(i, j)
            self.direction[k] = 0
            self.normal[k] = ti.math.vec3(0.0)
            self.params[k] = ti.math.vec2(0.0)
            self.gap[k] = ti.math.inf
            if reason == KEEP:
                st, gap, n, valid = self._measure(key[0], i, j)
                self.params[k], self.gap[k], self.normal[k], self.direction[k] = st, gap, n, valid
                if gap > self.limit:
                    reason = TOO_FAR
                    if ti.static(not self.ball):
                        if not valid:
                            # Keep uncertain rows for audit, never for scatter.
                            reason = UNRESOLVED
                            if ti.static(self.wide):
                                a, b = self._edge(key[0], i)
                                c, d = self._edge(key[0], j)
                                uv, dist = _recheck(a, b, c, d)
                                ra = ti.cast(self.path.radius[key[1]], ti.f64)
                                rb = ti.cast(self.path.radius[key[3]], ti.f64)
                                g = dist - (ra + rb)
                                self.params[k] = ti.cast(uv, ti.f32)
                                self.gap[k] = ti.cast(g, ti.f32)
                                if g <= ti.cast(self.limit, ti.f64):
                                    reason = KEEP
            self.reason[k] = reason

    def emit(self):
        self.pairs.emit()
        self._refine()

    def run(self):
        self.count()
        self.emit()

    @ti.func
    def witness(self, k):
        """Use inside a checked range. Sphere support is (sphere ID, -1)."""
        key = self.pairs.key(k)
        w, i, j = key[0], key[2], key[4]
        a, b = self.params[k].x, self.params[k].y
        wa, wb = ti.Vector([1.0 - a, a]), ti.Vector([1.0 - b, b])
        right = self.path.ids[j]
        left = ti.Vector([i, -1])
        u = ti.math.vec3(0.0)
        if ti.static(self.ball):
            u = self.speed[w * self.m + i]
        else:
            left = self.path.ids[i]
            u = interpolate(left, wa, self.path.v, self.path, w)
        v = interpolate(right, wb, self.path.v, self.path, w)
        return ti.Struct(
            key=key,
            left=left,
            right=right,
            wa=wa,
            wb=wb,
            u=u,
            v=v,
            gap=self.gap[k],
            normal=self.normal[k],
            normal_valid=self.direction[k],
            valid=self.reason[k] == KEEP,
        )

    @ti.kernel
    def _apply(self, magnitude: ti.f32):
        # Revalidate even when the caller delays application after emit.
        self.pairs._validate(0)
        # One diagnostic request per accepted raw pair. Do not deduplicate.
        for k in range(self.pairs.offset[self.pairs.left.size] if self.pairs.status[None] == 0 else 0):
            if self.reason[k] == KEEP and self.direction[k]:
                h = self.witness(k)
                w = h.key[0]
                impulse = magnitude * h.normal
                if ti.static(self.ball):
                    self.out[w * self.m + h.key[2]] -= impulse
                else:
                    scatter_add(h.left, h.wa, -impulse, self.path.out, self.path, w)
                scatter_add(h.right, h.wb, impulse, self.path.out, self.path, w)

    def apply(self, magnitude):
        """Add opposite test impulses only where a usable direction exists."""
        self._apply(magnitude)
