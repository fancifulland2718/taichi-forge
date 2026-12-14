"""Private material bindings to a fixed linear tetrahedral mesh."""

from fractions import Fraction as F

import numpy as np

import taichi_forge as ti

from .._core.homogeneous import _clip, _cross, _dot, _ring, _Unresolved
from .._index.box_index import _BoxIndex
from .._index.bvh import _morton_order
from .._collision.compound import _buffer, _stored
from .._core.integer import _ints, _sub, _units
from .._core.host import _budget
from .._core.storage import _positions

_VEC = ti.types.ndarray(ti.math.vec3, 1)
_IDS = ti.types.ndarray(ti.math.ivec4, 1)
_WEIGHTS = ti.types.ndarray(ti.math.vec4, 1)


@ti.kernel
def _candidates(tree: ti.template(), boxes: ti.types.ndarray(ti.f32, 3), rows: ti.types.ndarray(ti.i32, 2)):
    for i in range(boxes.shape[0]):
        lo = ti.Vector([boxes[i, 0, k] for k in ti.static(range(3))])
        hi = ti.Vector([boxes[i, 1, k] for k in ti.static(range(3))])
        cursor = 1
        count = 0
        while cursor != 0 and count < rows.shape[1]:
            h = tree.next_overlap(cursor, lo, hi)
            cursor = h.cursor
            if h.row >= 0:
                count += 1
                if count < rows.shape[1]:
                    rows[i, count] = h.source
        rows[i, 0] = count


@ti.func
def _interpolate(ids: ti.template(), weights: ti.template(), values: ti.template(), out: ti.template()):
    for i in range(ids.shape[0]):
        val = ti.Vector.zero(ti.f32, 3)
        for k in ti.static(range(4)):
            val += weights[i][k] * values[ids[i][k]]
        out[i] = val


@ti.kernel
def _array(ids: _IDS, weights: _WEIGHTS, values: _VEC, out: _VEC):
    _interpolate(ids, weights, values, out)


@ti.kernel
def _field(ids: _IDS, weights: _WEIGHTS, values: ti.template(), out: _VEC):
    _interpolate(ids, weights, values, out)


@ti.kernel
def _scatter(ids: _IDS, weights: _WEIGHTS, loads: _VEC, out: _VEC):
    for i in range(ids.shape[0]):
        for k in ti.static(range(4)):
            out[ids[i][k]] += weights[i][k] * loads[i]


def _tet(vertices):
    a, b, c, d = vertices
    u, v, w = (_sub(p, a) for p in (b, c, d))
    n = (_cross(v, w), _cross(w, u), _cross(u, v))
    det = _dot(u, n[0])
    if not det:
        raise ValueError("degenerate cell")
    return a, n, det


def _coordinates(tet, p):
    a, n, det = tet
    r = _sub(p, a)
    v = [_dot(h, r) for h in n]
    nums = (det - sum(v), *v)
    return nums if det > 0 else tuple(-x for x in nums)


def _cut(poly, planes):
    for h in planes:
        poly = _clip(poly, h)
        if not poly:
            break
    return poly


def _corners(p):
    return (p[3] - p[0] - p[1], p[0], p[1])


def _weights(values, p):
    return tuple(_dot(_corners(p), col) for col in zip(*values))


def _signature(nodes, values):
    return {int(k): F(w, sum(values)) for k, w in zip(nodes, values) if w}


def _fraction(a, b, c):
    # Twice the signed area in the source barycentric parameter plane.
    rows = [(x, y, w) for x, y, _, w in (a, b, c)]
    return F(_dot(rows[0], _cross(*rows[1:])), a[3] * b[3] * c[3])


class Binding:
    """A point list or a flat triangle-corner stream in physical storage order.

    cells and source are logical input rows. source_weights interpolate the
    original three corners independently of the four volume weights.
    boundary_face refers to Mesh.faces and is -1 off a boundary facet.
    """

    def __init__(self, index, records, candidates, triangles):
        self._topology = index.topology
        self._sign = index.sign.copy()
        self.candidates = candidates
        cell, weights, source, corners, fraction, face = zip(*records)
        self.cells = np.array(cell, "i")
        self.indices = index.physical[self.cells]
        self.weights = np.array(weights, float)
        self.source = np.array(source, "i")
        self.source_weights = np.array(corners, float)
        self.fraction = np.array(fraction, float)
        self.boundary_face = np.array(face, "i")
        self.triangles = triangles
        self._ids = _buffer(ti.math.ivec4, self.indices)
        self._weights = _buffer(ti.math.vec4, self.weights.astype("f"))

    @property
    def payload_bytes(self):
        return 32 * len(self.cells)

    def validate(self, mesh):
        """Synchronous check for a new configuration, without relocating."""
        self._validated_positions(mesh)

    def _validated_positions(self, mesh):
        if mesh._topology is not self._topology:
            raise ValueError("stale topology")
        x = _stored(mesh.positions.to_numpy())
        points = _ints(x, _units(x))
        t = self._topology
        for ids, positive in zip(t.elements, self._sign):
            rows = ids if t.mapping is None else t.mapping[ids]
            if (_tet([points[k] for k in rows])[2] > 0) != positive:
                raise ValueError("inverted cell")

        return x

    def gather(self, values):
        v = np.asarray(values, dtype=float)
        if not v.ndim or len(v) != self._topology.count:
            raise ValueError("one value per physical vertex")
        return np.einsum("ij,ij...->i...", self.weights, v[self.indices])

    def transpose(self, values):
        v = np.asarray(values, dtype=float)
        if not v.ndim or len(v) != len(self.cells):
            raise ValueError("one load per embedded row")
        out = np.zeros((self._topology.count, *v.shape[1:]))
        np.add.at(out, self.indices, np.einsum("ij,i...->ij...", self.weights, v))
        return out

    def reference_load(self, totals):
        """Uniform per original reference triangle, supplied as integrated totals."""
        v = np.asarray(totals, dtype=float)
        if not self.triangles or not v.ndim or len(v) != self.source.max() + 1:
            raise ValueError("expected source triangle totals")
        return np.einsum("i,i...->i...", self.fraction / 3, v[self.source])

    def _check(self, volume, surface):
        if not isinstance(surface, ti.Ndarray) or not isinstance(volume, (ti.Field, ti.Ndarray)) or volume is surface:
            raise TypeError("expected distinct volume storage and surface ndarray")
        _positions(volume, self._topology.count)
        _positions(surface, len(self.cells))

    def interpolate(self, mesh, values, out):
        """After validating this pose, gather physical vec3f storage."""
        if mesh._topology is not self._topology:
            raise ValueError("stale topology")
        self._check(values, out)
        (_array if isinstance(values, ti.Ndarray) else _field)(self._ids, self._weights, values, out)

    def scatter_add(self, mesh, loads, out):
        """Accumulate into a caller-initialized vec3f ndarray."""
        if mesh._topology is not self._topology:
            raise ValueError("stale topology")
        self._check(out, loads)
        if not isinstance(out, ti.Ndarray):
            raise TypeError("scatter destination must be a vec3f ndarray")
        _scatter(self._ids, self._weights, loads, out)


class TetIndex:
    """One reusable box index. Refit explicitly to change the search pose."""

    def __init__(self, mesh):
        self.topology = t = mesh._topology
        if t.elements.shape[1] != 4:
            raise ValueError("expected Tet4 connectivity")
        if len(np.unique(np.sort(t.elements, axis=1), axis=0)) != len(t.elements):
            raise ValueError("duplicate cells")
        self.physical = t.elements if t.mapping is None else t.mapping[t.elements]
        faces, _, counts = t._tet_faces
        self.boundary = {tuple(sorted(f)): i for i, f in enumerate(faces) if counts[i] == 1}
        self._boxes = ti.Vector.ndarray(3, ti.f32, shape=2 * len(t.elements))
        self.tree = None
        self.refit(mesh)

    def refit(self, mesh):
        if mesh._topology is not self.topology:
            raise ValueError("stale topology")
        x = _stored(mesh.positions.to_numpy())
        points = _ints(x, _units(x))
        sign = np.array([_tet([points[k] for k in row])[2] > 0 for row in self.physical])
        if self.tree is not None and np.any(sign != self.sign):
            raise ValueError("inverted cell")
        cloud = x[self.physical]
        lo, hi = cloud.min(1), cloud.max(1)
        self._boxes.from_numpy(np.stack([lo, hi], axis=1).reshape(-1, 3))
        if self.tree is None:
            self.tree = _BoxIndex(self._boxes, np.arange(len(lo)), order=_morton_order((lo + hi) * 0.5))
        else:
            self.tree.refit(self._boxes)
        self.sign, self.x = sign, x

    def _query(self, queries, capacity):
        cap = min(len(self.physical), _budget(capacity))
        boxes = np.stack((queries.min(1), queries.max(1)), axis=1)
        rows = np.zeros((len(boxes), cap + 1), "i")
        _candidates(self.tree, boxes, rows)
        if rows[:, 0].max() > cap:
            raise ValueError("candidate capacity exceeded")
        scale = max(_units(self.x), _units(queries))
        points = _ints(self.x, scale)
        tets = {}
        for i, row in enumerate(rows):
            candidates = []
            for cell in sorted(row[1 : 1 + row[0]]):
                if cell not in tets:
                    tets[cell] = _tet([points[k] for k in self.physical[cell]])
                candidates.append((cell, tets[cell]))
            yield _ints(queries[i], scale), candidates

    def locate(self, points, *, capacity=128):
        x = _stored(points)
        if x.ndim != 2 or x.shape[1] != 3 or not len(x):
            raise ValueError("expected nonempty XYZ points")
        records = []
        visits = 0
        for i, ([p], rows) in enumerate(self._query(x[:, None, :], capacity)):
            visits += len(rows)
            owner = None
            for cell, tet in rows:
                w = _coordinates(tet, p)
                if min(w) < 0:
                    continue
                signature = _signature(self.topology.elements[cell], w)
                if owner is None:
                    owner = signature
                    records.append((cell, [a / sum(w) for a in w], i, (), 0, -1))
                elif signature != owner:
                    raise ValueError(f"overlap at point {i}")
            if owner is None:
                raise ValueError(f"outside at point {i}")
        return Binding(self, records, visits, False)

    def split(self, triangles, *, capacity=128, max_pieces=65536):
        x = _stored(triangles)
        if x.ndim != 3 or x.shape[1:] != (3, 3) or not len(x):
            raise ValueError("expected nonempty triangle corners (n,3,3)")
        limit = _budget(max_pieces)
        records = []
        visits = 0
        for i, (tri, rows) in enumerate(self._query(x, capacity)):
            if not any(_cross(_sub(tri[1], tri[0]), _sub(tri[2], tri[0]))):
                raise ValueError(f"degenerate triangle {i}")
            visits += len(rows)
            total = F(0)
            accepted = []
            for cell, tet in rows:
                values = [_coordinates(tet, p) for p in tri]
                planes = [(a - b, a - c, 0, -a) for a, b, c in zip(*values)]
                poly = _cut(((0, 0, 0, 1), (1, 0, 0, 1), (0, 1, 0, 1)), planes)
                if not poly:
                    continue
                nodes = self.topology.elements[cell]
                # Shared material requires the identical sparse nodal row,
                # including endpoints. Coordinate coincidence is insufficient.
                for old, prev, ids in accepted:
                    for p in _cut(old, planes):
                        if _signature(nodes, _weights(values, p)) != _signature(ids, _weights(prev, p)):
                            raise ValueError(f"overlap at triangle {i}")
                if len(poly) < 3:
                    accepted.append((poly, values, nodes))
                    continue
                try:
                    ring = _ring(poly, (0, 0, 1))
                except _Unresolved:
                    accepted.append((poly, values, nodes))
                    continue
                if any(set(ring) == set(old) for old, _, _ in accepted):
                    continue
                accepted.append((ring, values, nodes))
                for j in range(1, len(ring) - 1):
                    if len(records) // 3 >= limit:
                        raise ValueError("piece capacity exceeded")
                    piece = (ring[0], ring[j], ring[j + 1])
                    frac = _fraction(*piece)
                    total += frac
                    w = [_weights(values, p) for p in piece]
                    support = tuple(sorted(k for k, col in zip(nodes, zip(*w)) if any(col)))
                    face = self.boundary.get(support, -1)
                    for p, q in zip(piece, w):
                        records.append((cell, [v / sum(q) for v in q], i, [v / p[3] for v in _corners(p)], frac, face))
            if total != 1:
                raise ValueError(f"incomplete coverage at triangle {i}")
        return Binding(self, records, visits, True)
