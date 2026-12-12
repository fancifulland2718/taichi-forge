"""Read-only host facts about indexed triangle surfaces, independent of rendering."""

from dataclasses import dataclass
from functools import cached_property
from operator import index
from types import SimpleNamespace
from typing import Optional

import numpy as np


def _unique_rows(a):
    rows, ids = np.unique(a, axis=0, return_inverse=True)
    return rows, ids.reshape(-1, 3).astype(np.int32)


def _inverse(ids, n):
    offsets = np.r_[0, np.bincount(ids, minlength=n).cumsum()]
    return offsets, np.argsort(ids, kind="stable").astype(np.int32)


def _frozen(a):
    a.flags.writeable = False
    return a


def _group_rows(ids, count):
    offsets, rows = _inverse(ids, count)
    return tuple(rows[i:j] for i, j in zip(offsets, offsets[1:]))


def _components(size, offsets, corners):
    """Connect each incidence list to one representative, even at high valence."""
    parent = list(range(size))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    faces = (corners // 3).tolist()
    for start, stop in zip(offsets[:-1].tolist(), offsets[1:].tolist()):
        if stop <= start + 1:
            continue
        rep = root(faces[start])
        for j in range(start + 1, stop):
            other = root(faces[j])
            parent[other] = rep
    _, labels = np.unique([root(i) for i in range(size)], return_inverse=True)
    return labels.reshape(-1).astype(np.int32)


def _boundary(edges):
    """Undirected cycles only. A branched component never gets a guessed pairing."""
    graph = {}
    for a, b in edges.tolist():
        graph.setdefault(a, []).append(b)
        graph.setdefault(b, []).append(a)
    loops = []
    bad = []
    seen = set()
    for seed in graph:
        if seed in seen:
            continue
        todo = [seed]
        part = []
        while todo:
            i = todo.pop()
            if i in seen:
                continue
            seen.add(i)
            part.append(i)
            todo.extend(graph[i])
        defects = [i for i in part if len(graph[i]) != 2 or i in graph[i]]
        if defects:
            bad.extend(defects)
        else:
            # DFS of a simple cycle visits consecutive vertices.
            loops.append(_frozen(np.asarray(part, np.int32)))
    return tuple(loops), np.asarray(sorted(bad), np.int32)


def _duplicate_faces(t, repeated):
    # Cyclic permutations have the same parity. Report every participating
    # source row, without choosing a privileged "first" copy or making pairs.
    ids = np.delete(np.arange(len(t)), repeated)
    a = t[ids]
    parity = (a[:, 0] > a[:, 1]) ^ (a[:, 1] > a[:, 2]) ^ (a[:, 0] > a[:, 2])
    _, group = np.unique(np.sort(a, axis=1), axis=0, return_inverse=True)
    code = group.ravel() * 2 + parity
    counts = np.bincount(code, minlength=2 * len(a))
    return ids[counts[code] > 1], ids[counts[code ^ 1] > 0]


def _link_parts(triangles, corners):
    # Across a branched edge the two-sided fan walk deliberately stops.
    # Count actual connected link components separately.
    graph = {}
    for corner in corners:
        i, k = divmod(int(corner), 3)
        a, b = triangles[i, (k + 1) % 3], triangles[i, (k + 2) % 3]
        graph.setdefault(a, []).append(b)
        graph.setdefault(b, []).append(a)
    count = 0
    for seed in list(graph):
        if seed not in graph:
            continue
        todo = [seed]
        count += 1
        while todo:
            todo.extend(graph.pop(todo.pop(), ()))
    return count


@dataclass(frozen=True)
class _Component:
    faces: np.ndarray
    vertex_count: int
    edge_count: int
    euler: int
    closed_edges: bool
    winding_consistent: bool
    orientable: Optional[bool]
    volume_applicable: bool


def _components_and_orientation(topology, labels, invalid, bad_simplex):
    inc = topology.incidence
    n = len(labels)
    groups = _group_rows(labels, int(labels.max()) + 1)
    same = np.zeros(len(inc.edges), bool)
    same[inc.winding] = True
    needs_flip = same[inc.opposite]
    signs = np.zeros(n, dtype=np.int8)
    links = inc.adjacent.tolist()
    change = needs_flip.tolist()
    components = []
    for faces in groups:
        # An edge with >2 incidents is not a two-face orientation constraint.
        # Such a component (or one with invalid simplices) gets no certificate.
        manifold = not invalid[faces].any()
        coherent = not needs_flip[faces].any() and not (inc.adjacent[faces] == -2).any()
        closed = bool((inc.adjacent[faces] >= 0).all())
        possible = None
        if not bad_simplex[faces].any() and not (inc.adjacent[faces] == -2).any():
            seed = int(faces[0])
            signs[seed] = 1
            possible = True
            stack = [seed]
            while stack:
                f = stack.pop()
                for j, flip in zip(links[f], change[f]):
                    if j < 0:
                        continue
                    sign = -signs[f] if flip else signs[f]
                    if not signs[j]:
                        signs[j] = sign
                        stack.append(j)
                    elif signs[j] != sign:
                        possible = False
        v = len(np.unique(topology.triangles[faces]))
        e = len(np.unique(inc.opposite[faces]))
        components.append(
            _Component(
                _frozen(faces),
                v,
                e,
                v - e + len(faces),
                closed,
                coherent,
                possible,
                bool(manifold and coherent and closed),
            )
        )
    return tuple(components)


def _area_vectors(a, b, c):
    """Avoid losing an almost collinear triangle to norm squaring or cancellation."""
    cross = np.cross(b - a, c - a)
    uncertain = ~cross.any(axis=1)
    if uncertain.any():
        from fractions import Fraction

        for i in np.flatnonzero(uncertain):
            if np.array_equal(a[i], b[i]) or np.array_equal(a[i], c[i]) or np.array_equal(b[i], c[i]):
                continue
            # Only a computed zero with three distinct positions needs a
            # second look. Use the original binary values before subtraction.
            x, y, z = [list(map(Fraction, row.tolist())) for row in (a[i], b[i], c[i])]
            e = [v - u for u, v in zip(x, y)]
            f = [v - u for u, v in zip(x, z)]
            exact = [e[j] * f[k] - e[k] * f[j] for j, k in ((1, 2), (2, 0), (0, 1))]
            cross[i] = [float(value) for value in exact]
            if any(exact) and not cross[i].any():
                raise ValueError("rescale geometry for f64 measurement")
    return cross


class SurfaceTopology:
    """Snapshot integer connectivity only. No coordinate comparisons or repairs.

    Use diagnostics for cached static facts, measure for one host configuration.
    Faces and corners always keep the input order. Edge k is opposite corner k.
    """

    def __init__(self, vertex_count, triangles):
        count = index(vertex_count)
        if count < 1 or count > np.iinfo(np.int32).max:
            raise ValueError("expected a positive i32 vertex count")
        t = np.asarray(triangles)
        if t.ndim != 2 or t.shape[1] != 3 or not len(t) or t.dtype.kind not in "iu":
            raise ValueError("expected a nonempty integer triangle table (m, 3)")
        bad = np.flatnonzero((t < 0) | (t >= count))
        if len(bad):
            i, k = divmod(int(bad[0]), 3)
            raise ValueError(f"face {i}, corner {k}, vertex {t[i,k]} outside [0, {count})")
        self.vertex_count = count
        self.triangles = _frozen(np.array(t, dtype=np.int32, order="C", copy=True))

    @cached_property
    def incidence(self):
        """Opposite edge k joins corners k+1 and k+2. Incident corner c = 3*face+k."""
        t = self.triangles
        pairs = t[:, [[1, 2], [2, 0], [0, 1]]].reshape(-1, 2)
        edges, ids = _unique_rows(np.sort(pairs, axis=1))
        offsets, corners = _inverse(ids.ravel(), len(edges))
        counts = np.diff(offsets)
        interior = offsets[:-1][counts == 2]
        left, right = corners[interior], corners[interior + 1]
        adjacent = np.where(counts[ids.ravel()] == 1, -1, -2).astype(np.int32)
        adjacent[left], adjacent[right] = right // 3, left // 3
        conflicts = ids.ravel()[left[np.all(pairs[left] == pairs[right], axis=1)]]
        return SimpleNamespace(
            edges=edges,
            opposite=ids,
            adjacent=adjacent.reshape(t.shape),
            boundary=np.flatnonzero(counts == 1),
            nonmanifold=np.flatnonzero(counts > 2),
            winding=conflicts,
            edge_corners=(offsets, corners),
            vertex_corners=_inverse(t.ravel(), self.vertex_count),
        )

    @cached_property
    def fans(self):
        """Components of the incident triangles connected across two-sided edges."""
        offsets, corners = self.incidence.vertex_corners
        adj = self.incidence.adjacent
        result = []
        for start, stop in zip(offsets, offsets[1:]):
            remaining = {int(i // 3): int(i % 3) for i in corners[start:stop]}
            fans = []
            # Repeated next(iter(remaining)) would rescan deleted hash slots
            # for every single-face fan on a high-valence edge.
            for seed in list(remaining):
                if seed not in remaining:
                    continue
                queue = [seed]
                fan = []
                while queue:
                    f = queue.pop()
                    if f in remaining:
                        k = remaining.pop(f)
                        fan.append(3 * f + k)
                        queue.extend((adj[f, (k + 1) % 3], adj[f, (k + 2) % 3]))
                fans.append(tuple(fan))
            result.append(tuple(fans))
        return tuple(result)

    @cached_property
    def diagnostics(self):
        """Report defects without inferring a solid, collision policy or usable normals."""
        t, inc = self.triangles, self.incidence
        repeated_mask = (t == np.roll(t, -1, axis=1)) | (t == np.roll(t, 1, axis=1))
        repeated = np.flatnonzero(repeated_mask.any(1))
        same, opposite = _duplicate_faces(t, repeated)
        isolated = np.flatnonzero(np.diff(inc.vertex_corners[0]) == 0)
        branches = np.unique(inc.edges[inc.nonmanifold])
        parts = np.fromiter(map(len, self.fans), np.int32, count=self.vertex_count)
        offsets, corners = inc.vertex_corners
        for i in branches:
            parts[i] = _link_parts(t, corners[offsets[i] : offsets[i + 1]])
        links = np.full(self.vertex_count, "cycle", dtype="U9")
        loops, bad = _boundary(inc.edges[inc.boundary])
        links[inc.edges[inc.boundary].ravel()] = "chain"
        links[parts > 1] = "multiple"
        links[branches] = "branched"
        links[isolated] = "isolated"
        links[t[repeated].ravel()] = "invalid"
        links[t[np.union1d(same, opposite)].ravel()] = "invalid"
        edge_labels = _components(len(t), *inc.edge_corners)
        point_labels = _components(len(t), *inc.vertex_corners)
        invalid = ~np.isin(links, ["cycle", "chain"])
        bad_simplex = repeated_mask.any(1)
        bad_simplex[same] = True
        bad_simplex[opposite] = True
        components = _components_and_orientation(self, edge_labels, invalid[t].any(1), bad_simplex)
        return SimpleNamespace(
            repeated_faces=repeated,
            repeated_corners=np.flatnonzero(repeated_mask),
            duplicate_same=same,
            duplicate_opposite=opposite,
            isolated=isolated,
            links=links,
            link_components=parts,
            branched_vertices=branches,
            boundary_loops=loops,
            boundary_failures=bad,
            edge_components=edge_labels,
            point_components=point_labels,
            components=components,
            self_intersection="unchecked",
        )

    def _coordinates(self, positions):
        x = np.asarray(positions)
        if x.shape != (self.vertex_count, 3) or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
            raise ValueError("expected finite host positions (vertex_count, 3)")
        return x.astype(float, copy=False)

    def measure(self, positions, *, near=1e-6):
        """Recompute geometry without caching a mutable binding.

        near compares twice-area to the longest squared edge. Volumes are
        algebraic, in edge-component order, only for eligible closed inputs.
        """
        if not np.isfinite(near) or near < 0:
            raise ValueError("expected a nonnegative finite shape threshold")
        p = self._coordinates(positions)
        a, b, c = p[self.triangles].transpose(1, 0, 2)
        n = _area_vectors(a, b, c)
        area2 = np.hypot.reduce(n, axis=1)
        longest = np.maximum.reduce([np.sum(v * v, axis=1) for v in (b - a, c - a, c - b)])
        if not np.isfinite(area2).all() or not np.isfinite(longest).all():
            raise ValueError("rescale geometry for f64 measurement")
        ratio = np.divide(area2, longest, out=np.zeros_like(area2), where=longest > 0)
        zero = area2 == 0
        volumes = []
        for component in self.diagnostics.components:
            ids = component.faces
            volume = None
            if component.volume_applicable and not zero[ids].any():
                volume = float(np.sum((a[ids] - a[ids[0]]) * n[ids]) / 6)
                if not np.isfinite(volume):
                    raise ValueError("rescale geometry for f64 volume")
            volumes.append(volume)
        return SimpleNamespace(
            area=area2 * 0.5,
            quality=ratio,
            zero=np.flatnonzero(zero),
            near=np.flatnonzero((~zero) & (ratio <= near)),
            signed_volumes=tuple(volumes),
        )

    def exact_f32(self, positions, *, groups=None, layers=None):
        """Propose equal-f32 keys within optional per-vertex integer groups.

        layers are independent audit labels, never a restriction. The returned
        candidate preserves face and corner order. No mesh is modified.
        """
        return _Candidate(self, self._coordinates(positions), groups, layers)


def _unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, length, out=np.zeros_like(x), where=length > 0)


def _sums(ids, vectors, n):
    total = np.zeros((n, 3))
    np.add.at(total, ids.ravel(), vectors.reshape(-1, 3))
    return total


def _sum_unit(ids, vectors, n):
    return _unit(_sums(ids, vectors, n))


def _face_weights(v, t):
    x = v.astype(float)[t]
    e, f = np.roll(x, -1, axis=1) - x, np.roll(x, 1, axis=1) - x
    cross = np.cross(e, f)
    face = _unit(cross[:, 0])
    angles = np.arctan2(np.linalg.norm(cross, axis=2), np.sum(e * f, axis=2))
    weighted = face[:, None, :] * angles[:, :, None]

    return face, weighted


def _labels(a, count):
    x = np.asarray(a)
    if x.shape != (count,) or x.dtype.kind not in "iu":
        raise ValueError("expected one integer label per input vertex")
    return x


class _Candidate:
    """Detached f32 grouping. Detailed effects require an explicit changes read."""

    def __init__(self, source, p, groups, layers):
        self._source = source
        self._input = _frozen(p.copy())
        n = source.vertex_count
        stored = p.astype(np.float32)
        if not np.isfinite(stored).all():
            raise ValueError("positions overflow f32")
        keys = stored
        if groups is not None:
            # Compress integer labels first so that two large IDs cannot alias
            # in a floating coordinate column.
            _, group = np.unique(_labels(groups, n), return_inverse=True)
            keys = np.column_stack((stored, group.astype(np.float64)))
        _, first, ids, counts = np.unique(keys, axis=0, return_index=True, return_inverse=True, return_counts=True)
        ids = ids.ravel().astype(np.int32)
        self.positions = _frozen(stored[first])
        self.old_to_new = _frozen(ids)
        self.new_to_old = tuple(map(_frozen, _inverse(ids, len(first))))
        self.topology = SurfaceTopology(len(first), ids[source.triangles])
        affected = counts[ids] > 1
        self.affected_vertices = np.flatnonzero(affected)
        self.affected_corners = np.flatnonzero(affected[source.triangles])
        self.affected_faces = np.unique(self.affected_corners // 3)
        self.quantized_merges = np.unique(ids[(p != p[first[ids]]).any(1)])
        self.cross_layer = None
        self.affected_layers = None
        if layers is not None:
            label = _labels(layers, n)
            self.affected_layers = np.unique(label[affected])
            self.cross_layer = np.unique(ids[label != label[first[ids]]])

    @cached_property
    def changes(self):
        """Quantization versus identification, with feature sums before normalization.

        Compare sums at the *same* stored f32 positions, in input vertex and
        opposite corner order. No arbitrary normal is substituted for a zero sum.
        """
        a, b = self._source, self.topology
        ids = self.old_to_new
        stored = self.positions[ids]
        original = a.measure(self._input)
        rounded = a.measure(stored)
        before = a.diagnostics
        after = b.diagnostics
        face, weighted = _face_weights(stored, a.triangles)

        def sums(topology):
            edge = topology.incidence
            vertices = _sums(topology.triangles, weighted, topology.vertex_count)
            edges = _sums(edge.opposite, np.broadcast_to(face[:, None, :], weighted.shape), len(edge.edges))
            return vertices, edges[edge.opposite]

        old_v, old_e = sums(a)
        new_v, new_e = sums(b)
        return SimpleNamespace(
            new_zero=np.setdiff1d(rounded.zero, original.zero),
            new_repeated=np.setdiff1d(after.repeated_faces, before.repeated_faces),
            link_changes=np.flatnonzero(
                (before.links != after.links[ids]) | (before.link_components != after.link_components[ids])
            ),
            vertex_before=old_v,
            vertex_after=new_v[ids],
            edge_before=old_e,
            edge_after=new_e,
        )
