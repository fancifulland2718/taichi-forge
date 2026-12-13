"""Ordered open Segment2 chains. The caller publishes each borrowed pose."""

from operator import index

import numpy as np

import taichi_forge as ti

from ._features import closest_point_segment
from ._material_rows import gather, transpose_add
from ._storage import _field, _vector_table


def envelope(a, b, ra, rb):
    """Conservative AABB for a linearly varying radius, not a gap query."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != (3,) or b.shape != (3,) or not np.isfinite([*a, *b, ra, rb]).all() or min(ra, rb) < 0:
        raise ValueError("invalid endpoints or radii")
    return np.nextafter(np.minimum(a - ra, b - rb), -np.inf), np.nextafter(np.maximum(a + ra, b + rb), np.inf)


@ti.data_oriented
class Chains:
    """Segment rows are source IDs. Endpoints and flat vec3f Fields are in physical order."""

    def __init__(self, rest, segments, offsets, radii, worlds, x, v, out):
        p = np.asarray(rest, dtype=float)
        e, o = np.asarray(segments), np.asarray(offsets)
        r = np.asarray(radii, "f")
        self.worlds = index(worlds)
        if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() or self.worlds <= 0:
            raise ValueError("expected finite reference points and positive world count")
        self.n = len(p)
        if e.ndim != 2 or e.shape[1] != 2 or not len(e) or e.dtype.kind not in "iu" or e.min() < 0 or e.max() >= self.n:
            raise ValueError("invalid physical segments")
        if (
            o.ndim != 1
            or len(o) < 2
            or o.dtype.kind not in "iu"
            or o[0] != 0
            or o[-1] != len(e)
            or np.any(o[1:] <= o[:-1])
        ):
            raise ValueError("expected nonempty ordered chains")
        self.count = len(o) - 1
        if r.shape != (self.count,) or not np.isfinite(r).all() or np.any(r <= 0):
            raise ValueError("one positive constant radius per chain")
        if max(self.n, len(e)) * self.worlds >= 2**31 or out is x or out is v:
            raise ValueError("invalid capacity or aliased destination")
        for f in (x, v, out):
            if not isinstance(f, ti.Field) or f.shape != (self.worlds * self.n,):
                raise ValueError("expected flat world-major Fields")
            _vector_table(f)
        self.x, self.v, self.out = x, v, out
        self.edges = e.astype("i", copy=True)
        self.offsets = o.astype("i", copy=True)
        self.arcs = []
        ref = np.empty((len(e), 2), "f")
        for lo, hi in zip(o[:-1], o[1:]):
            block = e[lo:hi]
            if np.any(block[1:, 0] != block[:-1, 1]) or len(np.unique(block)) != len(block) + 1:
                raise ValueError("expected a simple ordered open chain")
            length = np.linalg.norm(p[block[:, 1]] - p[block[:, 0]], axis=1)
            arc = np.r_[0.0, length.cumsum()]
            if not np.isfinite(arc.astype("f")).all() or np.any(np.diff(arc.astype("f")) <= 0):
                raise ValueError("collapsed or unresolved reference edge")
            self.arcs.append(arc)
            ref[lo:hi] = np.column_stack((arc[:-1], length))
        self.ids = _field(e)
        self.start = _field(o)
        self.radius = ti.field(ti.f32, shape=self.count)
        self.radius.from_numpy(r)
        self.reference = ti.Vector.field(2, ti.f32, shape=len(e))
        self.reference.from_numpy(ref)
        self.arc = ti.Vector.field(2, ti.f32, shape=(self.worlds, len(e)))
        self.version = ti.field(ti.i32, shape=self.worlds)
        self.ok = ti.field(ti.i32, shape=(self.worlds, self.count))
        self.token = self.version.snode.ptr.id

    def bind(self, chain, s):
        """Resolve reference arclength once, choosing the preceding segment at a knot."""
        c = index(chain)
        if not 0 <= c < self.count or not 0 <= s <= self.arcs[c][-1]:
            raise ValueError("invalid reference coordinate")
        arc = self.arcs[c]
        j = max(0, np.searchsorted(arc, s) - 1)
        return int(self.offsets[c] + j), float((s - arc[j]) / (arc[j + 1] - arc[j]))

    @ti.func
    def row(self, w, i):
        return w * self.n + i

    @ti.func
    def update(self, w, enabled):
        if 0 <= w < self.worlds:
            live = enabled and self.version[w] < 2147483647
            if self.version[w] < 2147483647:
                self.version[w] += 1
            for c in range(self.count):
                self.ok[w, c] = 0
                if live:
                    total = 0.0
                    good = 1
                    for i in range(self.start[c], self.start[c + 1]):
                        ids = self.ids[i]
                        length = (self.x[self.row(w, ids.y)] - self.x[self.row(w, ids.x)]).norm()
                        self.arc[w, i] = ti.Vector([total, length])
                        if not (total < total + length < ti.math.inf):
                            good = 0
                        total += length
                    self.ok[w, c] = good

    @ti.kernel
    def update_all(self):
        for w in range(self.worlds):
            self.update(w, 1)

    @ti.func
    def active(self, w, c):
        valid = 0
        if 0 <= w < self.worlds and 0 <= c < self.count:
            valid = self.ok[w, c]
        return valid

    @ti.func
    def sample(self, w, c, i, t):
        ids = ti.Vector([-1, -1])
        a = ti.Vector([1.0 - t, t])
        x, v = ti.math.vec3(0.0), ti.math.vec3(0.0)
        epoch, valid = 0, 0
        s, current, radius = 0.0, 0.0, 0.0
        if self.active(w, c) and 0.0 <= t <= 1.0:
            if self.start[c] <= i < self.start[c + 1]:
                ids = self.ids[i]
                x = gather(self, w, ids, a, self.x)
                v = gather(self, w, ids, a, self.v)
                s = self.reference[i].x + t * self.reference[i].y
                current = self.arc[w, i].x + t * self.arc[w, i].y
                radius = self.radius[c]
                epoch, valid = self.version[w], 1
        return ti.Struct(
            world=w,
            chain=c,
            segment=i,
            ids=ids,
            t=t,
            position=x,
            velocity=v,
            weights=a,
            material=s,
            arclength=current,
            radius=radius,
            epoch=epoch,
            token=self.token,
            valid=valid,
        )

    @ti.func
    def sphere(self, w, c, center, radius):
        best = ti.math.inf
        winner, endpoint, ambiguous, shared = -1, -1, 0, 0
        t = 0.0
        point = ti.math.vec3(0.0)
        if self.active(w, c) and 0.0 <= radius < ti.math.inf and (ti.abs(center) < ti.math.inf).all():
            for i in range(self.start[c], self.start[c + 1]):
                ids = self.ids[i]
                h = closest_point_segment(center, self.x[self.row(w, ids.x)], self.x[self.row(w, ids.y)])
                node = ti.select(h.t == 0.0, ids.x, ti.select(h.t == 1.0, ids.y, -1))
                if h.distance_squared < best:
                    winner, t, point, best, endpoint = i, h.t, h.point, h.distance_squared, node
                    ambiguous, shared = 0, 0
                elif h.distance_squared == best and winner >= 0:
                    if node < 0 or node != endpoint or (point != h.point).any():
                        ambiguous = 1
                    shared = 1 - ambiguous
        a = self.sample(w, c, winner, t)
        dist = ti.sqrt(best)
        n, first, second = ti.math.vec3(0.0), ti.math.vec3(0.0), ti.math.vec3(0.0)
        gap = ti.math.inf
        normal_valid = 0
        if a.valid:
            gap = dist - a.radius - radius
            if dist > 0 and not ambiguous:
                normal_valid = 1
                n = (center - point) / dist
                first, second = point + n * a.radius, center - n * radius
        return ti.Struct(
            sample=a,
            gap=gap,
            normal=n,
            normal_valid=normal_valid,
            first=first,
            second=second,
            ambiguous=ambiguous,
            shared=shared,
        )

    @ti.func
    def scatter_add(self, a, J):
        written = 0
        if a.valid and a.token == self.token and self.active(a.world, a.chain):
            if a.epoch == self.version[a.world]:
                transpose_add(self, a.world, a.ids, a.weights, J)
                written = 1
        return written
