"""Private, immutable reference-triangle supports for moving material samples."""

from dataclasses import dataclass
from fractions import Fraction
from operator import index

import numpy as np

from .._core.homogeneous import _cross, _dot
from .._core.integer import _ints, _sub, _triangle, _units
from .._core.host import _budget, _freeze
from .._core.topology import SurfaceTopology
from .._core.numbering import ids as _ids, permutation


def _xyz(values, n=None):
    a = np.asarray(values)
    if (
        a.dtype not in (np.float32, np.float64)
        or a.ndim != 2
        or a.shape[1] != 3
        or (n is not None and len(a) != n)
        or not np.isfinite(a).all()
    ):
        raise ValueError("expected finite f32/f64 XYZ rows")
    return a


def _collapsed(q, a, b, c, radius):
    # Collinear closed hull. Do not let an unrelated collapsed face
    # anywhere in the query box poison an otherwise valid support.
    for u, v in ((a, b), (b, c), (c, a)):
        d, p = _sub(v, u), _sub(q, u)
        length = _dot(d, d)
        if not length:
            if _dot(p, p) <= radius**2:
                return True
        else:
            s = min(length, max(0, _dot(d, p)))
            if (_dot(p, p) - radius**2) * length <= s * (2 * _dot(d, p) - s):
                return True
    return False


def _candidate(q, a, b, c, radius):
    e, f, g = _sub(b, a), _sub(c, a), _sub(c, b)
    n = _cross(e, f)
    area = _dot(n, n)
    if not area:
        return "ill" if _collapsed(q, a, b, c, radius) else None
    h, num, den, w, _ = _triangle(q, a, b, c)
    # Closed orthogonal foot only. A clamped nearest edge would extend
    # the material beyond holes. All comparisons are in integer ticks.
    if num > radius**2 * den or num * area != h * h * den:
        return None
    longest = max(_dot(k, k) for k in (e, f, g))
    if (area << 80) <= longest**2:
        return "ill"
    return Fraction(num, den), w, den, tuple(Fraction(h * x, area) for x in n)


def _signature(ids, w, den):
    terms = {}
    for i, v in zip(ids, w):
        if v:
            terms[int(i)] = terms.get(int(i), 0) + v
    return tuple(sorted((i, Fraction(v, den)) for i, v in terms.items()))


@dataclass(frozen=True, eq=False)
class TriangleBinding:
    rest: np.ndarray
    triangles: np.ndarray
    vertex_index: np.ndarray
    points: np.ndarray
    source: np.ndarray
    status: np.ndarray
    face: np.ndarray
    rows: np.ndarray
    indices: np.ndarray
    weights: np.ndarray
    residual: np.ndarray
    candidates: np.ndarray
    aliases: np.ndarray

    @property
    def covered(self):
        return self.face >= 0

    def check(self, rest, triangles, vertex_index, points, *, source=None):
        """Check identity, including same-size permutations, before reuse."""
        if source is None:
            source = np.arange(len(self.triangles))
        for old, new in (
            (self.points, points),
            (self.vertex_index, vertex_index),
            (self.triangles, triangles),
            (self.source, source),
            (self.rest, rest),
        ):
            if not np.array_equal(old, new):
                raise ValueError("reference layout changed, rebind")
        return self

    def reordered(self, vertex_order, *, face_order=None, corners=None):
        """Return a new layout without a proximity query. Orders are new -> old.

        corners[new_face, new_corner] selects an old corner within that face.
        Physical IDs, sample order, reference geometry and source IDs persist.
        """
        v = permutation(vertex_order, len(self.rest))
        n = len(self.source)
        f = np.arange(n) if face_order is None else permutation(face_order, n)
        c = np.broadcast_to(np.arange(3), (n, 3)) if corners is None else np.asarray(corners)
        c = permutation(c, 3, batch=(n,), message="expected one corner permutation per face")
        inverse = np.argsort(v).astype(np.int32)
        t = inverse[np.take_along_axis(self.triangles[f], c, axis=1)]
        ids, source = self.vertex_index[v], self.source[f]
        rows, indices, weights = self.rows.copy(), self.indices.copy(), self.weights.copy()
        valid = self.covered
        order = np.argsort(source)
        selected = order[np.searchsorted(source[order], self.face[valid])]
        rows[valid] = t[selected]
        indices[valid] = ids[t[selected]]
        weights[valid] = np.take_along_axis(self.weights[valid], c[selected], axis=1)
        return TriangleBinding(_freeze(self.rest[v]), _freeze(t), _freeze(ids), self.points,
            _freeze(source), self.status, self.face, _freeze(rows), _freeze(indices),
            _freeze(weights), self.residual, self.candidates, _freeze(inverse[self.aliases]))

    def material_rows(self, view, *, capacity):
        """Prepare checked physical rows for WorldSurface. One host setup read.

        Match every source triangle, independent of row and winding. Unbound
        points have no force recipient. Call refresh with self.weights in
        this binding's order, broadcast over selected worlds.
        """
        from .rows import MaterialRows

        if not self.covered.all():
            raise ValueError("unbound observations cannot receive loads")
        surface = view.surface
        if surface.count != len(self.source):
            raise ValueError("different source topology")
        faces = surface.source_face.to_numpy()
        tri = surface.vertices.to_numpy()
        if surface._mapped:
            tri = surface._map.to_numpy()[tri]
        a, b = np.argsort(faces), np.argsort(self.source)
        if not np.array_equal(faces[a], self.source[b]) or not np.array_equal(
            np.sort(tri[a], axis=1), np.sort(self.vertex_index[self.triangles[b]], axis=1)
        ):
            raise ValueError("different source topology")
        cells = surface.source_cell.to_numpy()[a[np.searchsorted(faces[a], self.face)]]
        return MaterialRows(view, self.indices, self.face, cells, capacity=capacity)

    def gather(self, values, **layout):
        """Interpolate sample rows. Unbound observations have no value."""
        self.check(**layout)
        a = _xyz(values, len(self.rest))
        if len(self.aliases) and not np.array_equal(
            a[self.aliases[:, 0]], a[self.aliases[:, 1]]
        ):
            raise ValueError("inconsistent values for one physical ID")
        out = np.full(self.points.shape, np.nan)
        valid = self.covered
        out[valid] = np.einsum("ij,ijk->ik", self.weights[valid], a[self.rows[valid]])
        return out

    def transport(self, displacement, **layout):
        """Keep any rest offset fixed in world axes. No inferred rotation."""
        return self.points + self.gather(displacement, **layout)

    def transpose(self, loads, n, **layout):
        """Transpose into physical order. Never redirect an unresolved load."""
        self.check(**layout)
        a = _xyz(loads, len(self.points))
        valid = self.covered
        n = index(n)
        if n <= self.vertex_index.max() or a[~valid].any():
            raise ValueError("invalid physical count or load on uncovered point")
        out = np.zeros((n, 3))
        np.add.at(
            out, self.indices[valid], self.weights[valid, :, None] * a[valid, None, :]
        )
        return out


def bind(
    rest,
    triangles,
    vertex_index,
    points,
    *,
    source=None,
    allowed=None,
    tolerance=0.0,
    project=None,
    budget=4096,
):
    """Build once on host. Distances are in caller units, inclusive.

    All contained feet within tolerance must agree as physical rows. Only
    if there are none may project select a nearest foot up to its limit.
    budget bounds exact face tests per point after the box screen.
    """
    x, q = _xyz(rest), _xyz(points)
    t = SurfaceTopology(len(x), triangles).triangles
    ids = _ids(vertex_index, len(x))
    faces = np.arange(len(t), dtype="i") if source is None else _ids(source, len(t))
    if len(np.unique(faces)) != len(t):
        raise ValueError("duplicate source face")
    select = np.arange(len(t))
    if allowed is not None:
        group = _ids(allowed, len(allowed))
        if not np.isin(group, faces).all():
            raise ValueError("unknown source face")
        select = select[np.isin(faces, group)]
    order = np.argsort(ids)
    same = ids[order[1:]] == ids[order[:-1]]
    aliases = np.column_stack((order[1:][same], order[:-1][same]))
    if not np.array_equal(x[aliases[:, 0]], x[aliases[:, 1]]):
        raise ValueError("inconsistent rest positions for one physical ID")
    tol = float(tolerance)
    radius = tol if project is None else float(project)
    if not np.isfinite([tol, radius]).all() or tol < 0 or radius < tol:
        raise ValueError("invalid attachment or projection distance")
    budget = _budget(budget)
    unit = max(_units(x), _units(q) if len(q) else 1, _units(np.array([tol, radius])))
    vertices = _ints(x, unit)
    near, limit = _ints([[tol, radius]], unit)[0]
    # Screen stored coordinates directly. Never round a f64 source through
    # the f32 device BVH before deciding which layers could compete.
    boxes = x[t[select]].astype(float)
    with np.errstate(over="ignore"):
        low = np.nextafter(boxes.min(axis=1) - radius, -np.inf)
        high = np.nextafter(boxes.max(axis=1) + radius, np.inf)
    n = len(q)
    status = np.full(n, "outside", dtype="U10")
    face = np.full(n, -1, "i")
    rows = np.full((n, 3), -1, "i")
    physical = rows.copy()
    weights = np.full((n, 3), np.nan)
    residual = weights.copy()
    count = np.zeros(n, "i")
    for k, p in enumerate(_ints(q, unit)):
        active = select[np.all((low <= q[k]) & (q[k] <= high), axis=1)]
        count[k] = len(active)
        if len(active) > budget:
            status[k] = "exhausted"
            continue
        best = None
        supports = {}
        for j in active:
            result = _candidate(p, *(vertices[i] for i in t[j]), limit)
            if result is None:
                continue
            if result == "ill":
                status[k] = "ill"
                break
            distance, w, den, delta = result
            rank = max(near**2, distance)
            if best is None or rank < best:
                supports.clear()
                best = rank
            if rank == best:
                signature = _signature(ids[t[j]], w, den)
                if (
                    signature not in supports
                    or faces[j] < faces[supports[signature][0]]
                ):
                    supports[signature] = (j, w, den, delta)
        else:
            if len(supports) > 1:
                status[k] = "ambiguous"
            elif supports:
                j, w, den, delta = next(iter(supports.values()))
                status[k] = "attached" if best == near**2 else "projected"
                face[k], rows[k], physical[k] = faces[j], t[j], ids[t[j]]
                weights[k] = [v / den for v in w]
                residual[k] = [float(v / unit) for v in delta]
    return TriangleBinding(
        *map(
            _freeze,
            (
                x,
                t,
                ids,
                q,
                faces,
                status,
                face,
                rows,
                physical,
                weights,
                residual,
                count,
                aliases,
            ),
        )
    )
