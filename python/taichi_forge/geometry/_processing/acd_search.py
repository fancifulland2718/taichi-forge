"""Bounded, reusable Taichi cut search. Only the proposed plane IDs cross back.

The polygon soup here is a scratch representation for ranking. The exact
builder replays eligible planes and constructs closed cells independently.
"""

import numpy as np

import taichi_forge as ti
from taichi_forge.geometry._queries.triangle import closest_point_triangle


@ti.func
def _height(p, q):
    d = p.xyz.dot(q) + p.w
    # Normalized scoring coordinates only. This dead band cannot admit geometry.
    return ti.select(ti.abs(d) < 1.0e-6, 0.0, d)


@ti.kernel
def _level(
    poly: ti.types.ndarray(dtype=ti.math.vec3, ndim=3),
    sizes: ti.types.ndarray(dtype=ti.i32, ndim=2),
    planes: ti.types.ndarray(dtype=ti.math.vec4, ndim=1),
    scores: ti.types.ndarray(dtype=ti.math.ivec4, ndim=2),
    winner: ti.types.ndarray(dtype=ti.i32, ndim=1),
    first: ti.i32,
    end: ti.i32,
    nt: ti.i32,
    nc: ti.i32,
    nreflex: ti.i32,
    expand: ti.i32,
    lanes: ti.i32,
):
    # Root levels can have fewer planes than a single hardware warp. Split
    # each candidate over independent strips of source triangles.
    for work in range((end - first) * nc * lanes):
        pair, lane = work // lanes, work % lanes
        node = first + pair // nc
        c = pair % nc
        lhs, rhs, both, same = 0, 0, 0, 0
        if node == 0 or winner[ti.max(0, (node - 1) // 2)] >= 0:
            p = planes[c]
            for strip in range((nt + lanes - 1 - lane) // lanes):
                i = strip * lanes + lane
                size = sizes[node, i]
                if size >= 3:
                    low, high = 0, 0
                    for j in range(size):
                        s = _height(p, poly[node, i, j])
                        low = low | ti.cast(s < 0, ti.i32)
                        high = high | ti.cast(s > 0, ti.i32)
                    lhs += low
                    rhs += high
                    both += low & high
                    same += 1 - (low | high)
        counts = ti.Vector([lhs, rhs, both, same])
        if lanes == 1:
            scores[node, c] = counts
        elif lhs + rhs + same > 0:
            ti.atomic_add(scores[node, c], counts)
    for node in range(first, end):
        best = ti.Vector([0, 0, 0])
        selected = -1
        for c in range(nc):
            lhs, rhs, both, same = scores[node, c]
            normal = planes[c].xyz
            sparse = ti.cast(normal.x == 0, ti.i32) + ti.cast(normal.y == 0, ti.i32) + ti.cast(normal.z == 0, ti.i32)
            rank = 3 * (ti.select(c < nreflex, nt + 1, 0) + same) + sparse
            v = ti.Vector([ti.select(same > 0 and lhs > 0 and rhs > 0, rank, 0), both, ti.max(lhs, rhs)])
            if v.x > best.x or (v.x == best.x and (v.y < best.y or (v.y == best.y and v.z < best.z))):
                selected = c
                best = v
        winner[node] = selected
    # Two independently owned output rows per input triangle. Each halfspace
    # can add at most one vertex to an exact convex polygon. If rounding would
    # exceed the reserved row, discard the prediction for this fragment.
    for row in range((end - first) * nt * 2 * expand):
        node = first + row // (2 * nt)
        side = row % 2
        index = (row // 2) % nt
        child = 2 * node + side + 1
        size = sizes[node, index]
        write = 0
        if winner[node] >= 0 and size >= 3:
            p = planes[winner[node]] * ti.cast(1 - 2 * side, ti.f32)
            a = poly[node, index, size - 1]
            da = _height(p, a)
            for j in range(size):
                b = poly[node, index, j]
                db = _height(p, b)
                if da * db < 0:
                    if write < poly.shape[2]:
                        poly[child, index, write] = a + (da / (da - db)) * (b - a)
                    write += 1
                if db <= 0:
                    if write < poly.shape[2]:
                        poly[child, index, write] = b
                    write += 1
                a, da = b, db
        sizes[child, index] = ti.select(write <= poly.shape[2], write, 0)


@ti.kernel
def _seed(
    tri: ti.types.ndarray(dtype=ti.math.vec3, ndim=2),
    poly: ti.types.ndarray(dtype=ti.math.vec3, ndim=3),
    sizes: ti.types.ndarray(dtype=ti.i32, ndim=2),
    scores: ti.types.ndarray(dtype=ti.math.ivec4, ndim=2),
    nt: ti.i32,
    nc: ti.i32,
):
    for i in range(ti.max(nt, scores.shape[0] * nc)):
        if i < scores.shape[0] * nc:
            scores[i // nc, i % nc] = ti.Vector([0, 0, 0, 0])
        if i < nt:
            sizes[0, i] = 3
            for j in ti.static(range(3)):
                poly[0, i, j] = tri[i, j]


class CutSearch:
    """One serial-use workspace per initialized runtime. No CUDA dependencies."""

    def __init__(self, faces, candidates, depth=5):
        if not 1 <= depth <= 12 or min(faces, candidates) < 1:
            raise ValueError("invalid search capacity")
        nodes = (1 << depth) - 1
        width = depth + 2
        self.depth = depth
        # A single stream per candidate suffices for short host loops.
        # Integer strip totals commute, including for reused workspaces.
        self.lanes = 1 if ti.cfg.arch == ti.cpu and faces <= 512 else 32
        self.capacity = (faces, candidates)
        self.bytes = 4 * (nodes * (faces * (3 * width + 1) + 4 * candidates + 1) + faces * 9 + 4 * candidates)
        if self.bytes > 256 * 1024**2:
            raise ValueError("reduce the search depth or capacities")
        self.tri = ti.Vector.ndarray(3, ti.f32, (faces, 3))
        self.planes = ti.Vector.ndarray(4, ti.f32, candidates)
        self.poly = ti.Vector.ndarray(3, ti.f32, (nodes, faces, width))
        self.sizes = ti.ndarray(ti.i32, (nodes, faces))
        self.scores = ti.Vector.ndarray(4, ti.i32, (nodes, candidates))
        self.winner = ti.ndarray(ti.i32, nodes)

    def upload(self, triangles, planes):
        rows, cols = self.capacity
        if len(triangles) > rows or len(planes) > cols:
            raise ValueError("search capacity exceeded")
        xyz = np.zeros((rows, 3, 3), np.float32)
        eq = np.zeros((cols, 4), np.float32)
        xyz[: len(triangles)] = triangles
        eq[: len(planes)] = planes
        self.tri.from_numpy(xyz)
        self.planes.from_numpy(eq)

    def dispatch(self, nt, nc, nreflex):
        rows, cols = self.capacity
        if not (0 < nt <= rows and 0 < nc <= cols and 0 <= nreflex <= nc):
            raise ValueError("invalid active search shape")
        _seed(self.tri, self.poly, self.sizes, self.scores, nt, nc)
        for level in range(self.depth):
            first = (1 << level) - 1
            end = 2 * first + 1
            _level(
                self.poly,
                self.sizes,
                self.planes,
                self.scores,
                self.winner,
                first,
                end,
                nt,
                nc,
                nreflex,
                int(level + 1 < self.depth),
                self.lanes,
            )

    def plan(self, x, t, candidates, reflex, scale):
        center = x.min(0)
        # Convert homogeneous integer planes to local coordinates, preserving
        # their canonical orientation. Divide before casting large integers.
        eq = []
        for p in candidates:
            n = max(map(abs, p[:3]))
            v = np.array([c / n for c in p[:3]])
            eq.append((*v, (p[3] / n + v @ center) / scale))
        if not np.isfinite(eq).all():
            raise ValueError("rescale search coordinates")
        self.upload(((x - center) / scale)[t], eq)
        self.dispatch(len(t), len(eq), sum(p in reflex for p in candidates))
        return self.winner.to_numpy()


@ti.kernel
def occupied_distances(
    tris: ti.types.ndarray(ndim=2, dtype=ti.math.vec3),
    ends: ti.types.ndarray(ndim=1, dtype=ti.i32),
    probes: ti.types.ndarray(ndim=1, dtype=ti.math.vec3),
    result: ti.types.ndarray(ndim=1, dtype=ti.f32),
):
    # Unsigned distance to occupied union. An interior triangulation seam
    # may witness membership, but never contributes positive separation.
    for i in range(probes.shape[0]):
        q = probes[i]
        best = ti.math.inf
        for part in range(ends.shape[0] - 1):
            outside = False
            d2 = ti.math.inf
            for j in range(ends[part], ends[part + 1]):
                a, b, c = tris[j, 0], tris[j, 1], tris[j, 2]
                outside = outside or (b - a).cross(c - a).dot(q - a) > 0
                d2 = ti.min(d2, closest_point_triangle(q, a, b, c).distance_squared)
            best = ti.min(best, ti.select(outside, d2, 0.0))
        result[i] = ti.sqrt(best)


def prepare_occupied(pieces):
    """Pack outward convex hulls for repeated bounded_occupied_distances calls.

    Repack all three arrays together when geometry changes. Compute bounds on
    the actual f32 input. A large box first often gives a useful upper bound
    for the remaining pieces, without a per-probe sort.
    """
    chunks = [np.ascontiguousarray(p.vertices[p.triangles], dtype=np.float32) for p in pieces]
    if not chunks or any(t.ndim != 3 or t.shape[1:] != (3, 3) or not len(t) for t in chunks):
        raise ValueError("expected nonempty convex triangle meshes")
    if sum(map(len, chunks)) > np.iinfo(np.int32).max:
        raise ValueError("too many triangles for i32 offsets")
    boxes = np.array([(t.min(axis=(0, 1)), t.max(axis=(0, 1))) for t in chunks])
    if not np.isfinite(boxes).all():
        raise ValueError("nonfinite f32 bounds")
    volumes = np.prod(boxes[:, 1].astype(float) - boxes[:, 0], axis=1)
    order = np.argsort(-volumes, kind="stable")
    offsets = np.cumsum([0] + [len(chunks[i]) for i in order], dtype=np.int32)
    return np.concatenate([chunks[i] for i in order]), offsets, boxes[order]


@ti.kernel
def bounded_occupied_distances(
    tris: ti.types.ndarray(ndim=2, dtype=ti.math.vec3),
    ends: ti.types.ndarray(ndim=1, dtype=ti.i32),
    bounds: ti.types.ndarray(ndim=2, dtype=ti.math.vec3),
    probes: ti.types.ndarray(ndim=1, dtype=ti.math.vec3),
    result: ti.types.ndarray(ndim=1, dtype=ti.f32),
):
    """Distance to a union of convex solids packed by prepare_occupied."""
    for i in range(probes.shape[0]):
        q = probes[i]
        best = ti.math.inf
        for part in range(ends.shape[0] - 1):
            if best == 0.0:
                break
            lo, hi = bounds[part, 0], bounds[part, 1]
            # Widen both box tests near ties and at large coordinate offsets.
            # The slack only retains candidates. It never changes a distance.
            pad = 32.0 * 1.1920928955078125e-7 * ti.max(ti.abs(q), ti.abs(lo), ti.abs(hi))
            delta = ti.max(0.0, ti.max(lo - q, q - hi) - pad)
            if delta.norm_sqr() <= best:
                outside = False
                d2 = ti.math.inf
                for j in range(ends[part], ends[part + 1]):
                    a, b, c = tris[j, 0], tris[j, 1], tris[j, 2]
                    # Even a distant triangle may be a separating plane.
                    outside = outside or (b - a).cross(c - a).dot(q - a) > 0
                    gap = ti.max(ti.min(a, b, c) - q, q - ti.max(a, b, c))
                    if ti.max(0.0, gap - pad).norm_sqr() <= ti.min(d2, best):
                        d2 = ti.min(d2, closest_point_triangle(q, a, b, c).distance_squared)
                best = ti.min(best, ti.select(outside, d2, 0.0))
        result[i] = ti.sqrt(best)


class OccupiedDistanceQuery:
    """Reusable f32 query for one immutable convex union on the current runtime.

    Submit one (N, 3) or (B, N, 3) array on the owning thread. Do independent
    host work before wait(). Vulkan can enqueue a queue-prefix readback. CUDA
    defers its host copy until wait(), and CPU execution may be synchronous.
    Recreate the query after changing the geometry or resetting the runtime.
    """

    def __init__(self, pieces):
        tri, ends, boxes = prepare_occupied(pieces)
        self._tri = ti.Vector.ndarray(3, ti.f32, tri.shape[:2])
        self._ends = ti.ndarray(ti.i32, ends.shape)
        self._bounds = ti.Vector.ndarray(3, ti.f32, boxes.shape[:2])
        self._tri.from_numpy(tri)
        self._ends.from_numpy(ends)
        self._bounds.from_numpy(boxes)
        self._probes = self._out = self._pending = None

    def submit(self, probes):
        """Upload one batch and launch. A second submit requires consuming the previous result."""
        if self._pending is not None:
            raise RuntimeError("call wait() before submitting another batch")
        # Frontend arrays track Program resets. Standalone arrays validate
        # lifetime and runtime ownership at transfer and kernel binding.
        check_runtime = getattr(self._tri, "_check_runtime", None)
        if check_runtime is not None:
            check_runtime()
        points = np.asarray(probes, dtype=np.float32, order="C")
        if points.ndim not in (2, 3) or points.shape[-1] != 3 or not points.size:
            raise ValueError("expected nonempty (N, 3) or (B, N, 3) probes")
        n = points.size // 3
        if n > 0x7FFFFFFF // 4 or not np.isfinite(points).all():
            raise ValueError("expected finite f32 probes and output fitting in a signed 32-bit byte count")
        if self._probes is None or self._probes.shape != (n,):
            self._probes, self._out = ti.Vector.ndarray(3, ti.f32, n), ti.ndarray(ti.f32, n)
            # A queue-prefix snapshot requires support from the output
            # storage. Otherwise wait() reads that same array directly.
            readback = getattr(self._out, "_readback_submitter", None)
            self._readback = readback() if readback is not None else None
        self._probes.from_numpy(points.reshape(n, 3))
        bounded_occupied_distances(self._tri, self._ends, self._bounds, self._probes, self._out)
        ticket = self._readback([self._out]) if self._readback is not None else None
        self._pending = (points.shape[:-1], ticket)

    def wait(self):
        """Consume the outstanding result, retaining the input batch dimensions."""
        if self._pending is None:
            raise RuntimeError("no submitted batch")
        shape, ticket = self._pending
        result = self._out.to_numpy() if ticket is None else ticket.wait()[0]
        self._pending = None
        return result.reshape(shape)
