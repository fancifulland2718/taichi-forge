"""Experimental batch queries on one outward, embedded, closed source shell."""

from dataclasses import dataclass
from operator import index

import numpy as np

import taichi_forge as ti

from ._acd import _cross, _dot, _lift
from ._acd_sections import _section_source
from ._compound import _D3, _I3, CLEAR, HIT, UNKNOWN, _buffer, _feasible, _stored
from ._queries import _double_rays, _project64
from ._topology import SurfaceTopology


@ti.func
def _distance(p, a, b, c, guard):
    w, _, _ = _project64(p, a, b, c)
    w = _feasible(w)
    y = w[0] * a + w[1] * b + w[2] * c
    u = p - y
    h = ti.max(0.0, u.dot(a - y), u.dot(b - y), u.dot(c - y))
    return ti.max(0.0, u.dot(u) - 2.0 * h - guard), u.dot(u) + guard, w


@ti.func
def _crossing(p, a, b, c, d, guard, m):
    # Three projected edge signs and the oriented plane at the origin.
    # A doubtful edge or parallel grazing ray never silently flips parity.
    x, y, z = a - p, b - p, c - p
    s = ti.Vector([x.cross(y).dot(d), y.cross(z).dot(d), z.cross(x).dot(d)])
    eps = 8.0 * guard
    cross = 0
    if not (s.min() < -eps and s.max() > eps):
        h = x.dot((b - a).cross(c - a))
        if s.min() > eps or s.max() < -eps:
            if ti.abs(h) <= eps * m:
                cross = -1
            elif (h > 0.0) == (s[0] > 0.0):
                cross = 1
        else:
            cross = -1
    return cross


@ti.func
def _box(p, lo, hi):
    v = ti.max(0.0, lo - p, p - hi)
    return v.dot(v)


@ti.kernel
def _walk(
    x: ti.types.ndarray(_D3, 1),
    t: ti.types.ndarray(_I3, 1),
    leaves: ti.types.ndarray(ti.i32, 1),
    boxes: ti.types.ndarray(_D3, 2),
    origin: _D3,
    extent: ti.f64,
    probes: ti.types.ndarray(ti.f32, 2),
    out: ti.types.ndarray(ti.f64, 2),
    witness: ti.template(),
):
    for i in range(probes.shape[0]):
        p = ti.Vector([ti.cast(probes[i, k], ti.f64) for k in ti.static(range(3))]) - origin
        r = ti.cast(probes[i, 3], ti.f64) + ti.cast(probes[i, 4], ti.f64)
        threshold = r * r
        delta = threshold * (2.0**-48)
        m = ti.max(extent, ti.abs(p).max())
        guard = (2.0**-41) * m * m
        pad = (2.0**-41) * m
        # Positive dyadic direction. Box slab divisions are guarded separately.
        d = ti.Vector([ti.cast(1.0, ti.f64), ti.cast(0.375, ti.f64), ti.cast(0.21875, ti.f64)])
        root = (p >= boxes[1, 0] - pad).all() and (p <= boxes[1, 1] + pad).all()
        inf = ti.cast(ti.math.inf, ti.f64)
        low, high, second = inf, inf, inf
        w = ti.Vector.zero(ti.f64, 3)
        n = leaves.shape[0]
        node, mask, face, parity, nodes, tests = 1, 0, -1, 0, 0, 0
        while node > 0:
            nodes += 1
            lo, hi = boxes[node, 0], boxes[node, 1]
            ray = False
            if root and parity >= 0:
                ray = ti.max(0.0, ((lo - p - pad) / d).max()) <= ((hi - p + pad) / d).min()
            cutoff = high
            if ti.static(not witness):
                cutoff = threshold + delta
            near = _box(p, lo, hi) - guard <= cutoff
            descend = False
            if near or ray:
                if node < n:
                    left, right = node * 2, node * 2 + 1
                    # Traverse the closer child first, rechecking both boxes
                    # against the current bound. Reuse the mesh heap depth cap.
                    node = ti.select(
                        _box(p, boxes[left, 0], boxes[left, 1]) <= _box(p, boxes[right, 0], boxes[right, 1]),
                        left,
                        right,
                    )
                    mask = mask * 2 + 1
                    descend = True
                else:
                    tests += 1
                    j = leaves[node - n]
                    ids = t[j]
                    a, b, c = x[ids.x], x[ids.y], x[ids.z]
                    if ray:
                        v = _crossing(p, a, b, c, d, guard, m)
                        if v < 0:
                            parity = -1
                        else:
                            parity = parity ^ v
                    if near:
                        l, h, bary = _distance(p, a, b, c, guard)
                        if h < high or (h == high and j < face):
                            second = low
                            high, face, w = h, j, bary
                        else:
                            second = ti.min(second, l)
                        low = ti.min(low, l)
                        if ti.static(not witness):
                            if high <= threshold - delta:
                                break
            if not descend:
                while node > 1 and (mask & 1) == 0:
                    node = node >> 1
                    mask = mask >> 1
                if node == 1:
                    node = 0
                else:
                    node = node ^ 1
                    mask -= 1
        state = -1
        if parity == 1 or high <= threshold - delta:
            state = 1
        elif parity == 0 and low > threshold + delta:
            state = 0
        out[i, 0], out[i, 1], out[i, 2] = state, nodes, tests
        if ti.static(witness):
            out[i, 3], out[i, 4], out[i, 5], out[i, 6] = parity, low, high, face
            out[i, 7] = ti.cast(second <= high, ti.i32)
            for k in ti.static(range(3)):
                out[i, 8 + k] = w[k]


@dataclass(frozen=True)
class Decision:
    state: np.ndarray
    nodes: np.ndarray
    leaves: np.ndarray
    refined: np.ndarray


@dataclass(frozen=True)
class Boundary(Decision):
    membership: np.ndarray
    surface_lower2: np.ndarray
    surface_upper2: np.ndarray
    face: np.ndarray
    ambiguous: np.ndarray
    weights: np.ndarray
    point: np.ndarray
    normal: np.ndarray
    normal_valid: np.ndarray
    instance: object

    @property
    def lower2(self):
        return np.where(self.membership == CLEAR, self.surface_lower2, 0.0)

    @property
    def upper2(self):
        return np.where(self.membership == HIT, 0.0, self.surface_upper2)


def _validate(rows):
    q = _stored(rows)
    if q.ndim != 2 or q.shape[1] != 5 or not 0 < len(q) < 2**27 or (q[:, 3:] < 0).any():
        raise ValueError("expected (x,y,z,radius,margin) with nonnegative lengths")
    return np.ascontiguousarray(q)


def _budget(n):
    if index(n) < 0:
        raise ValueError("negative query budget")
    return index(n)


def _freeze(a):
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


class Solid:
    """Immutable source snapshot. Share its mesh BVH order across placements."""

    def __init__(self, x, t, *, face_order=None, vertex_map=None):
        if ti.cfg.fast_math or not _double_rays():
            raise RuntimeError("requires native f64 and fast_math=False")
        x = _stored(x)
        top = SurfaceTopology(len(x), t)
        _section_source(top, x, 0.0)
        self._x, self._t = _freeze(x), _freeze(top.triangles)
        slots = np.arange(self.t.size, dtype=np.int32).reshape(-1, 3)
        data = ti.geometry.SurfaceData(self.x, self.t, np.zeros((slots.size, 2)), slots, slots)
        mesh = data.mesh(face_order=face_order, vertex_map=vertex_map)
        tree = mesh.faces.build_bvh(mesh.positions)
        # Snapshot original source IDs, never the remeshed patch numbers.
        leaves = mesh.faces.source_face.to_numpy()[tree._order.to_numpy()]
        self._leaf = _buffer(ti.i32, leaves)
        self._faces = _buffer(_I3, self.t)
        self._lo, self._hi = tree._lo.to_numpy().astype(float), tree._hi.to_numpy().astype(float)
        self._lo[0] = self._hi[0] = 0.0
        self.payload_bytes = len(x) * 12 + len(t) * (12 + 8 + 4 + 48 + 16)
        if vertex_map is not None:
            self.payload_bytes += len(x) * 4

    @property
    def x(self):
        return self._x

    @property
    def t(self):
        return self._t

    def place(self, pose=None):
        return Placement(self, np.eye(3, 4, dtype="f") if pose is None else pose)


class Placement:
    """Forward map on stored bits. Translation is kept outside the BVH."""

    def __init__(self, asset, pose):
        p = _stored(pose)
        if p.shape != (3, 4) or np.max(np.abs(p[:, :3])) > 2:
            raise ValueError("expected a bounded forward 3x4 map")
        a, b, c = [v[:3] for v in map(_lift, p[:, :3])]
        if _dot(_cross(a, b), c) <= 0:
            raise ValueError("expected a positive determinant")
        self._pose, self._asset = _freeze(p), asset
        r = p[:, :3].astype(float)
        self._world = asset.x.astype(float) @ r.T
        positive, negative = np.maximum(r, 0.0), np.minimum(r, 0.0)
        lo = asset._lo @ positive.T + asset._hi @ negative.T
        hi = asset._hi @ positive.T + asset._lo @ negative.T
        self._extent = max(2.0**-40, 8.0 * float(abs(asset.x).max()))
        self._vertices = _buffer(_D3, self._world)
        self._boxes = ti.ndarray(_D3, shape=(len(lo), 2))
        self._boxes.from_numpy(np.stack((lo, hi), axis=1))
        self.payload_bytes = self._world.nbytes + lo.nbytes + hi.nbytes

    @property
    def pose(self):
        return self._pose

    @property
    def asset(self):
        return self._asset

    def _query(self, rows, witness, budget):
        q = _validate(rows)
        budget = _budget(budget)
        result = np.empty((len(q), 11 if witness else 3), np.float64)
        _walk(
            self._vertices,
            self.asset._faces,
            self.asset._leaf,
            self._boxes,
            self.pose[:, 3].astype(float),
            self._extent,
            q,
            result,
            witness,
        )
        pending = result[:, 0] == UNKNOWN
        if witness:
            pending |= result[:, 3] == UNKNOWN
        refined = np.zeros(len(q), bool)
        if budget and pending.any():
            from ._solid_exact import refine

            ids = np.flatnonzero(pending)[:budget]
            refine(self.asset.x, self.asset.t, self.pose, q, ids, result, witness)
            refined[ids] = True
        common = (*(result[:, j].astype(np.int32) for j in range(3)), refined)
        if not witness:
            return Decision(*common)
        face = result[:, 6].astype(np.int32)
        a, b, c = self._world[self.asset.t[face]].transpose(1, 0, 2)
        w = result[:, 8:11]
        point = w[:, 0, None] * a + w[:, 1, None] * b + w[:, 2, None] * c + self.pose[:, 3]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal, axis=1)
        ambiguous = result[:, 7].astype(bool)
        valid = (~ambiguous) & (length > 2.0**-36 * self._extent**2)
        normal[valid] /= length[valid, None]
        normal[~valid] = 0.0
        return Boundary(
            *common,
            result[:, 3].astype(np.int32),
            result[:, 4],
            result[:, 5],
            face,
            ambiguous,
            w,
            point,
            normal,
            valid,
            self,
        )

    def nearest(self, rows, *, exact_budget=0):
        """Closest shell point, source triangle, winding normal and occupied distance."""
        return self._query(rows, True, exact_budget)

    def classify(self, rows, *, exact_budget=0):
        """Existential contact only. No closest-point or per-block publication."""
        return self._query(rows, False, exact_budget)

    def interpolate(self, hit, corners):
        """Gather an explicitly supplied source-order (faces,3,channels) table."""
        values = np.asarray(corners)
        if hit.instance is not self or values.ndim != 3 or values.shape[:2] != self.asset.t.shape:
            raise ValueError("expected this placement and source-order corner values")
        return np.einsum("ij,ijk->ik", hit.weights, values[hit.face])
