"""Ordered open Segment2 chains. The caller publishes each borrowed pose."""

from operator import index

import numpy as np

import taichi_forge as ti

from .._index.box_index import BoxIndex
from .._queries.features import closest_point_segment
from .._core.support import interpolate, scatter_add
from .._core.storage import _field, _vector_table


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
        self._update(w, enabled, False)

    @ti.func
    def _length(self, w, i):
        ids = self.ids[i]
        return (self.x[self.row(w, ids.y)] - self.x[self.row(w, ids.x)]).norm()

    @ti.func
    def _update(self, w, enabled, prepared: ti.template()):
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
                        length = 0.0
                        if ti.static(prepared):
                            length = self.arc[w, i].y
                            self.arc[w, i].x = total
                        else:
                            length = self._length(w, i)
                            self.arc[w, i] = ti.Vector([total, length])
                        if not (total < total + length < ti.math.inf):
                            good = 0
                        total += length
                    self.ok[w, c] = good

    @ti.kernel
    def update_all(self):
        # Short tables do not amortize an additional GPU launch.
        prepared = ti.static(
            ti.cfg.arch in (ti.cuda, ti.vulkan) and self.arc.shape[1] >= ti.cfg.default_gpu_block_dim
        )
        if ti.static(prepared):
            # Lengths are independent. Keep the prefix in segment order:
            # regrouping f32 additions can change validity at a short edge.
            for w, i in self.arc:
                if self.version[w] < 2147483647:
                    self.arc[w, i].y = self._length(w, i)
        for w in range(self.worlds):
            self._update(w, 1, prepared)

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
                x = interpolate(ids, a, self.x, self, w)
                v = interpolate(ids, a, self.v, self, w)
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
        return self._query(w, c, center, radius, None)

    @ti.func
    def _include(self, w, i, center, b):
        ids = self.ids[i]
        h = closest_point_segment(center, self.x[self.row(w, ids.x)], self.x[self.row(w, ids.y)])
        node = ti.select(h.t == 0.0, ids.x, ti.select(h.t == 1.0, ids.y, -1))
        if h.distance_squared < b.d2:
            b.segment, b.t, b.point, b.d2, b.endpoint = i, h.t, h.point, h.distance_squared, node
            b.ambiguous, b.shared = 0, 0
        elif h.distance_squared == b.d2 and b.segment >= 0:
            if node < 0 or node != b.endpoint or (b.point != h.point).any():
                b.ambiguous = 1
            b.shared = 1 - b.ambiguous
            if i < b.segment:
                b.segment, b.t, b.point, b.endpoint = i, h.t, h.point, node
        return b

    @ti.func
    def _query(self, w, c, center, radius, tree: ti.template()):
        b = ti.Struct(segment=-1, t=0.0, point=ti.math.vec3(0.0), d2=ti.math.inf, endpoint=-1, ambiguous=0, shared=0)
        if self.active(w, c) and 0.0 <= radius < ti.math.inf and (ti.abs(center) < ti.math.inf).all():
            if ti.static(tree is None):
                for i in range(self.start[c], self.start[c + 1]):
                    b = self._include(w, i, center, b)
            else:
                if tree.epoch[None] == self.version[w]:
                    # A few coarse samples give an upper bound only. Include
                    # every potential tie once, in arbitrary leaf order.
                    bound = ti.math.inf
                    for j in range(tree.seeds):
                        i = tree.first + j * tree.stride
                        p = self.x[self.row(w, self.ids[i].x)]
                        bound = ti.min(bound, (p - center).norm_sqr())
                    cursor = 1
                    while cursor:
                        reach = ti.sqrt(ti.min(bound, b.d2))
                        pad = 1.0e-6 * (1.0 + ti.abs(center) + reach)
                        leaf = tree.index.next_overlap(cursor, center - reach - pad, center + reach + pad)
                        cursor = leaf.cursor
                        if leaf.source >= 0:
                            b = self._include(w, leaf.source, center, b)
        winner, t, point, best, ambiguous, shared = b.segment, b.t, b.point, b.d2, b.ambiguous, b.shared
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
                scatter_add(a.ids, a.weights, J, self.out, self, a.world)
                written = 1
        return written


@ti.data_oriented
class ChainIndex:
    """Optional fixed chain/world box index. Refit after each publication."""

    def __init__(self, path, world, chain):
        self.path = path
        self.w, self.c = index(world), index(chain)
        if not 0 <= self.w < path.worlds or not 0 <= self.c < path.count:
            raise ValueError("invalid chain or world")
        self.first, last = map(int, path.offsets[self.c : self.c + 2])
        self.n = last - self.first
        self.stride = max(1, int(np.sqrt(self.n)))
        self.seeds = (self.n + self.stride - 1) // self.stride
        self.boxes = ti.Vector.field(3, ti.f32, shape=2 * self.n)
        self.epoch = ti.field(ti.i32, shape=())
        self._bounds()
        self.index = BoxIndex(self.boxes, np.arange(self.first, last, dtype="i"))

    @ti.kernel
    def _bounds(self):
        self.epoch[None] = self.path.version[self.w]
        for j in range(self.n):
            ids = self.path.ids[self.first + j]
            a = self.path.x[self.path.row(self.w, ids.x)]
            b = self.path.x[self.path.row(self.w, ids.y)]
            # Inflate only culling bounds, never the measured gap.
            slack = 1.0e-6 * (1.0 + ti.abs(a) + ti.abs(b))
            self.boxes[2 * j] = ti.min(a, b) - slack
            self.boxes[2 * j + 1] = ti.max(a, b) + slack

    def refit(self):
        self._bounds()
        self.index.refit(self.boxes)

    @ti.func
    def sphere(self, center, radius):
        return self.path._query(self.w, self.c, center, radius, self)
