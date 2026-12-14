"""Private host simplification of one embedded, closed f32 collision shell."""

from collections import Counter
from dataclasses import dataclass
from operator import index

import numpy as np

from .._core.closed_surface import _checked_shell
from .._core.homogeneous import _cross, _dot, _plane, _primitive
from .._core.host import _budget, _freeze
from .._core.integer import _ints, _triangle, _units
from .._core.topology import SurfaceTopology


def _labels(values, n):
    if values is None:
        return _freeze(np.zeros(n, dtype=np.int64))
    a = np.asarray(values)
    if a.dtype.kind not in "iu" or a.shape != (n,):
        raise ValueError("expected one integer material per face")
    return _freeze(a)


class _Shell:
    def __init__(self, x, t, materials):
        self.top = SurfaceTopology(len(x), t)
        _, _, self.points, self.planes, self.volume = _checked_shell(self.top, x, 0.0)
        self.x = _freeze(np.asarray(x))
        self.t = self.top.triangles
        self.materials = _labels(materials, len(t))
        self.units = _units(self.x)
        self.xyz = tuple(_ints(self.x, self.units))
        self.lower = _freeze(self.x[self.t].min(1))
        self.upper = _freeze(self.x[self.t].max(1))


def _boundary(shell, regions):
    """Oriented planar chains, split by material and optionally region.

    Sum endpoint jumps of signed edge multiplicity on each exact line.
    Internal edges cancel. Collinear subdivisions introduce no jumps.
    The boundary determines a compactly supported planar 2-chain uniquely.
    """
    jumps = Counter()
    for f, (a, b, c) in enumerate(shell.t.tolist()):
        key = (
            shell.planes[f],
            int(shell.materials[f]),
            None if regions is None else int(regions[f]),
        )
        for i, j in ((a, b), (b, c), (c, a)):
            p, q = shell.points[i], shell.points[j]
            v = _primitive(tuple(q[k] * p[3] - p[k] * q[3] for k in range(3)))
            if v < (0, 0, 0):
                v = tuple(-k for k in v)
            line = (key, v, _primitive((*_cross(p[:3], v), p[3])))
            jumps[line, p] += 1
            jumps[line, q] -= 1
    return {k: n for k, n in jumps.items() if n}


def _approve(a, b, regions=None, other=None):
    if a.top.diagnostics.components[0].euler != b.top.diagnostics.components[0].euler:
        return "topology"
    if _boundary(a, regions) != _boundary(b, other):
        return "coverage"
    if a.volume != b.volume:
        return "volume"
    return "exact"


def audit(x, t, y, u, *, materials=None, candidate_materials=None):
    """Independent admission for external proposals. Invalid shells raise."""
    return _approve(_Shell(x, t, materials), _Shell(y, u, candidate_materials))


def _features(shell, threshold):
    """Face components across smooth, same-material edges."""
    a, b, c = shell.x[shell.t].astype(float).transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    length = np.linalg.norm(n, axis=1)
    if not np.all(length > 0):
        raise ValueError("unresolved floating normal")
    n /= length[:, None]
    inc = shell.top.incidence
    regions = np.full(len(n), -1, "i")
    fixed = set()
    for seed in range(len(n)):
        if regions[seed] >= 0:
            continue
        regions[seed] = seed
        todo = [seed]
        while todo:
            f = todo.pop()
            for k, j in enumerate(inc.adjacent[f]):
                if shell.materials[f] != shell.materials[j] or n[f] @ n[j] < threshold:
                    fixed.update(inc.edges[inc.opposite[f, k]])
                elif regions[j] < 0:
                    regions[j] = seed
                    todo.append(j)
    return _freeze(regions), fixed, n


@dataclass(frozen=True)
class Reduction:
    source: object
    source_regions: np.ndarray
    trial: object
    trial_regions: np.ndarray
    trial_vertex_ids: np.ndarray
    status: str
    attempts: int

    @property
    def mesh(self):
        """Only the certified replacement may leave the builder for collision."""
        return self.trial if self.status == "exact" else self.source

    @property
    def vertex_ids(self):
        """Delivered vertex to original vertex, including source fallback."""
        if self.mesh is self.source:
            return _freeze(np.arange(len(self.source.x), dtype="i"))
        return self.trial_vertex_ids

    @property
    def regions(self):
        return self.trial_regions if self.status == "exact" else self.source_regions

    def resolve(self, face, weights, *, budget=None):
        """All covering source rows, including adjacent regions. None means unresolved.

        Treat the supplied nonnegative weights as exact binary ratios,
        normalized by their sum. Do not round the reconstructed point to f32.
        """
        j = index(face)
        w = np.asarray(weights, float)
        if (
            not 0 <= j < len(self.mesh.t)
            or w.shape != (3,)
            or not np.isfinite(w).all()
            or min(w) < 0
            or max(w) <= 0
        ):
            raise ValueError("invalid surface witness")
        numer = _ints(w[None], _units(w))[0]
        ids = self.mesh.t[j]
        if self.status == "exact":
            ids = self.trial_vertex_ids[ids]
        vertices = self.source.xyz
        q = tuple(sum(s * vertices[i][k] for s, i in zip(numer, ids)) for k in range(3))
        scale = sum(numer)
        rows = []
        # Correctly rounded integer division followed by outward enclosure.
        # Only prune boxes. Test surviving triangles at the exact point.
        point = np.array([v / (scale * self.source.units) for v in q])
        near = (self.source.lower <= np.nextafter(point, np.inf)) & (
            self.source.upper >= np.nextafter(point, -np.inf)
        )
        ids = np.flatnonzero(near.all(axis=1))
        if budget is not None and _budget(budget) < len(ids):
            return None
        for f in ids.tolist():
            points = [tuple(scale * v for v in vertices[i]) for i in self.source.t[f]]
            _, num, den, bary, _ = _triangle(q, *points)
            if not num:
                rows.append((f, tuple(v / den for v in bary)))
        return tuple(rows) or None


def _quadrics(shell, n):
    planes = np.column_stack([n, -np.sum(n * shell.x[shell.t[:, 0]], axis=1)])
    q = np.zeros((len(shell.x), 4, 4))
    for k in range(3):
        np.add.at(q, shell.t[:, k], planes[:, :, None] * planes[:, None, :])
    return q


def _rank(shell, faces, locked, quadrics):
    # Independent stars may be collapsed in one batch. Rebuild after each batch.
    stars = [set() for _ in shell.x]
    neighbors = [set() for _ in shell.x]
    for f, tri in faces.items():
        for v in tri:
            stars[v].add(f)
            neighbors[v].update(tri)
    candidates = []
    for v, adj in enumerate(neighbors):
        adj.discard(v)
        if v in locked:
            continue
        for u in adj:
            if quadrics is None:
                if any(_dot(shell.planes[f], shell.points[u]) for f in stars[v]):
                    continue
                score = 0.0
            else:
                p = np.append(shell.x[u].astype(float), 1.0)
                score = float(p @ (quadrics[v] + quadrics[u]) @ p)
            d = shell.x[u].astype(float) - shell.x[v]
            candidates.append((score, d @ d, v, u))
    return sorted(candidates), stars, neighbors


def _collapse(shell, faces, stars, neighbors, v, u):
    # Closed manifold link condition. Also exclude the tetrahedron case.
    both = stars[v] & stars[u]
    if len(both) != 2 or len(neighbors[u] & neighbors[v]) != 2:
        return False
    changed = {}
    opposite = {frozenset(faces[i]) for i in stars[u] - both}
    for f in stars[v] - both:
        new = tuple(u if j == v else j for j in faces[f])
        if frozenset(new) in opposite:
            return False
        try:
            plane = _plane(*(shell.points[i] for i in new))
        except ValueError:
            return False
        old = _plane(*(shell.points[i] for i in faces[f]))
        if _dot(old[:3], plane[:3]) <= 0 or _dot(shell.planes[f][:3], plane[:3]) <= 0:
            return False
        changed[f] = new
    for f in both:
        del faces[f]
    faces.update(changed)
    return True


class Simplifier:
    """Own one immutable source and its feature policy. Memoize one recipe.

    Protected vertices survive. Supply both endpoints to protect an edge.
    Material seams cannot move. Planar mode may shorten straight hard-edge
    chains without changing their support. The quadric trial locks creases.
    """

    def __init__(self, x, t, *, materials=None, protected=(), crease_cosine=0.8):
        self.source = _Shell(x, t, materials)
        if not -1 <= crease_cosine <= 1:
            raise ValueError("invalid crease cosine")
        regions, fixed, self._normal = _features(self.source, crease_cosine)
        self.regions = regions
        self._locked = {index(v) for v in protected}
        if any(v < 0 or v >= len(x) for v in self._locked):
            raise ValueError("invalid protected vertex")
        inc = self.source.top.incidence
        mat = self.source.materials
        for f, k in zip(*np.nonzero(mat[:, None] != mat[inc.adjacent])):
            self._locked.update(inc.edges[inc.opposite[f, k]])
        self._hard = fixed
        self._key = None

    def build(self, target, *, mode="planar", budget=100000):
        target, budget = _budget(target), _budget(budget)
        if mode not in ("planar", "quadric"):
            raise ValueError("invalid ranking")
        key = target, mode, budget
        if key != self._key:
            self._last = self._build(target, mode, budget)
            self._key = key
        return self._last

    def _build(self, target, mode, budget):
        src = self.source
        locked = set(self._locked)
        quadrics = None
        if mode == "quadric":
            locked.update(self._hard)
            quadrics = _quadrics(src, self._normal)
        faces = {i: tuple(row) for i, row in enumerate(src.t.tolist())}
        attempts = 0

        def fallback(reason):
            return Reduction(
                src,
                self.regions,
                src,
                self.regions,
                _freeze(np.arange(len(src.x), dtype="i")),
                reason,
                attempts,
            )

        while len(faces) >= target + 2:
            order, stars, neighbors = _rank(src, faces, locked, quadrics)
            touched = set()
            for _, _, v, u in order:
                if v in touched or u in touched:
                    continue
                if attempts >= budget:
                    return fallback("budget")
                attempts += 1
                if _collapse(src, faces, stars, neighbors, v, u):
                    touched.update(neighbors[v] | neighbors[u])
                    if quadrics is not None:
                        quadrics[u] += quadrics[v]
                    if len(faces) < target + 2:
                        break
            if not touched:
                break
        if len(faces) == len(src.t):
            return fallback("unchanged")
        ids, local = np.unique(
            np.asarray(list(faces.values()), "i"), return_inverse=True
        )
        surviving = list(faces)
        try:
            trial = _Shell(src.x[ids], local.reshape(-1, 3), src.materials[surviving])
        except ValueError:
            return fallback("invalid trial")
        regions = _freeze(self.regions[surviving])
        status = _approve(src, trial, self.regions, regions)
        return Reduction(
            src, self.regions, trial, regions, _freeze(ids), status, attempts
        )
