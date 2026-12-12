"""Indexed, right-handed surface samples. Construction needs no initialized runtime."""

from functools import cached_property
from operator import index
from types import SimpleNamespace

import numpy as np


def _positive(value, size=()):
    x = np.asarray(value, dtype=float)
    if x.shape != size or not np.isfinite(x).all() or np.any(x <= 0):
        raise ValueError("expected positive finite dimensions")
    return x


def _count(value, minimum=3):
    if isinstance(value, (bool, np.bool_)) or index(value) < minimum:
        raise ValueError(f"expected at least {minimum} subdivisions")
    return index(value)


def _table(a, width, dtype):
    result = np.array(a, dtype=dtype, order="C", copy=True)
    if result.ndim != 2 or result.shape[1] != width or not len(result) or not np.isfinite(result).all():
        raise ValueError(f"expected finite, nonempty (*, {width}) data")
    result.flags.writeable = False
    return result


def _indices(a, shape, limit):
    v = np.asarray(a)
    if v.shape != shape or v.dtype.kind not in "iu" or v.min() < 0 or v.max() >= limit:
        raise ValueError("invalid corner indices")
    return _table(v, 3, np.int32)


def _unique_rows(a):
    rows, ids = np.unique(a, axis=0, return_inverse=True)
    return rows, ids.reshape(-1, 3).astype(np.int32)


def _inverse(ids, n):
    offsets = np.r_[0, np.bincount(ids, minlength=n).cumsum()]
    return offsets, np.argsort(ids, kind="stable").astype(np.int32)


def _unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, length, out=np.zeros_like(x), where=length > 0)


def _sum_unit(ids, vectors, n):
    total = np.zeros((n, 3))
    np.add.at(total, ids.ravel(), vectors.reshape(-1, 3))
    return _unit(total)


def _revolve(cls, profile, segments, scale=(1, 1, 1), cyclic=False, sharp=False):
    # One ID per pole. Close the longitude seam by repeating IDs, never positions.
    n = _count(segments)
    a = np.arange(n) * (2 * np.pi / n)
    circle = np.column_stack((np.cos(a), np.sin(a)))
    points, rings = [], []
    for radius, z in profile:
        if radius == 0:
            rings.append(np.full(n + 1, len(points)))
            points.append((0, 0, z))
        else:
            rings.append(len(points) + np.arange(n + 1) % n)
            points.extend(np.column_stack((radius * circle, np.full(n, z))))
    if cyclic:
        rings.append(rings[0])
    m = len(rings) - 1
    uv, charts, faces, tex, groups = [], [], [], [], []
    for k, ring in enumerate(rings):
        pole = ring[0] == ring[1]
        charts.append(len(uv) + np.arange(n + 1))
        u = (np.arange(n if pole else n + 1) + 0.5 * pole) / n
        uv.extend(np.column_stack((u, np.full(len(u), k / m))))
    for k, (lower, upper) in enumerate(zip(rings, rings[1:])):
        lo, hi = charts[k : k + 2]
        if lower[0] != lower[1]:
            faces.append(np.stack((lower[:-1], lower[1:], upper[1:]), axis=1))
            tex.append(np.stack((lo[:-1], lo[1:], hi[1:] if upper[0] != upper[1] else hi[:-1]), axis=1))
            groups.extend([k] * n)
        if upper[0] != upper[1]:
            faces.append(np.stack((lower[:-1], upper[1:], upper[:-1]), axis=1))
            tex.append(np.stack((lo[:-1], hi[1:], hi[:-1]), axis=1))
            groups.extend([k] * n)
    v = np.asarray(points) * scale
    tri = np.concatenate(faces)
    normals = tri
    if sharp:
        _, normals = _unique_rows(np.column_stack((tri.ravel(), np.repeat(groups, 3))))
    return cls._generated(v, tri, uv, np.concatenate(tex), normals)


class SurfaceData:
    """Owned f32 samples and source-order triangle/corner tables. Distances share one unit.

    The explicit constructor retains invalid geometry for diagnostics. It accepts
    separate dense normal slots (one logical position per slot), with no welding.
    """

    def __init__(self, positions, triangles, uv, uv_indices, normal_indices):
        self.positions = _table(positions, 3, np.float32)
        self.uv = _table(uv, 2, np.float32)
        shape = (len(triangles), 3)
        self.triangles = _indices(triangles, shape, len(self.positions))
        self.uv_indices = _indices(uv_indices, shape, len(self.uv))
        self.normal_indices = _indices(normal_indices, shape, self.triangles.size)
        self.normal_count = int(self.normal_indices.max()) + 1
        slots = np.full(self.normal_count, -1, np.int32)
        slots[self.normal_indices] = self.triangles
        if (slots < 0).any() or not np.array_equal(slots[self.normal_indices], self.triangles):
            raise ValueError("normal slots must be dense and belong to one position each")

    @classmethod
    def _generated(cls, *args):
        result = cls(*args)
        v = result.positions
        a, b, c = v.astype(float)[result.triangles].transpose(1, 0, 2)
        if len(np.unique(v, axis=0)) != len(v) or (~np.cross(b - a, c - a).any(axis=1)).any():
            raise ValueError("surface collapsed in f32")
        return result

    @classmethod
    def sphere(cls, radius, segments=32, rings=16):
        """Longitude segments >= 3, pole-to-pole intervals >= 2."""
        return cls.ellipsoid(np.repeat(_positive(radius), 3), segments, rings)

    @classmethod
    def ellipsoid(cls, radii, segments=32, rings=16):
        """Three positive semi-axes. Subdivisions as for sphere."""
        a = np.linspace(-np.pi / 2, np.pi / 2, _count(rings, 2) + 1)[1:-1]
        return _revolve(cls, [(0, -1), *zip(np.cos(a), np.sin(a)), (0, 1)], segments, _positive(radii, (3,)))

    @classmethod
    def capsule(cls, radius, half_length, segments=32, rings=8):
        """Z axis segment [-half_length, half_length], rings >= 1 per hemisphere."""
        r, h = float(_positive(radius)), float(half_length)
        if h < 0 or not np.isfinite(h):
            raise ValueError("invalid axis half length")
        a = np.linspace(-np.pi / 2, 0, _count(rings, 1) + 1)[1:-1]
        south = [(0, -h - r), *zip(r * np.cos(a), r * np.sin(a) - h)]
        waist = [(r, -h), (r, h)] if h else [(r, 0)]
        return _revolve(cls, south + waist + [(x, -z) for x, z in reversed(south)], segments)

    @classmethod
    def cylinder(cls, radius, half_height, segments=32):
        """Capped Z cylinder with shared rims."""
        r, h = _positive([radius, half_height], (2,))
        return _revolve(cls, [(0, -h), (r, -h), (r, h), (0, h)], segments, sharp=True)

    @classmethod
    def torus(cls, major_radius, minor_radius, segments=32, sides=16):
        """Z torus, centerline radius > tube radius, >= 3 intervals in both angles."""
        R, r = _positive([major_radius, minor_radius], (2,))
        if R <= r:
            raise ValueError("expected a ring torus")
        a = np.arange(_count(sides)) * (2 * np.pi / sides)
        return _revolve(cls, zip(R + r * np.cos(a), r * np.sin(a)), segments, cyclic=True)

    @classmethod
    def washer(cls, inner_radius, outer_radius, half_thickness, segments=32):
        """Z annulus with a through hole, total thickness 2*half_thickness."""
        i, o, h = _positive([inner_radius, outer_radius, half_thickness], (3,))
        if i >= o:
            raise ValueError("expected inner < outer")
        return _revolve(cls, [(o, -h), (o, h), (i, h), (i, -h)], segments, cyclic=True, sharp=True)

    @classmethod
    def box(cls, half_extents):
        """Axis-aligned box with positive XYZ half extents and six hard charts."""
        corners = np.array([[i, j, k] for k in (-1, 1) for j in (-1, 1) for i in (-1, 1)])
        quads = np.array([[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]])
        split = [[0, 1, 2], [0, 2, 3]]
        tri = quads[:, split].reshape(-1, 3)
        ids = np.arange(24).reshape(6, 4)[:, split].reshape(-1, 3)
        return cls._generated(
            corners * _positive(half_extents, (3,)), tri, [[0, 0], [1, 0], [1, 1], [0, 1]], ids % 4, ids
        )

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
            vertex_corners=_inverse(t.ravel(), len(self.positions)),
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
            while remaining:
                queue = [next(iter(remaining))]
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
    def render(self):
        """Row key = logical vertex, UV slot, smooth normal slot. No device copies."""
        rows, indices = _unique_rows(
            np.stack([a.ravel() for a in (self.triangles, self.uv_indices, self.normal_indices)], axis=1)
        )
        return SimpleNamespace(rows=rows, indices=indices, vertex_rows=_inverse(rows[:, 0], len(self.positions)))

    def normals(self, positions=None):
        """Full host recomputation in logical order. Zero sums/area produce zero."""
        v = self.positions if positions is None else np.asarray(positions)
        if v.shape != self.positions.shape or not np.isfinite(v).all():
            raise ValueError("invalid logical positions")
        x = v.astype(float)[self.triangles]
        e, f = np.roll(x, -1, axis=1) - x, np.roll(x, 1, axis=1) - x
        cross = np.cross(e, f)
        face = _unit(cross[:, 0])
        angles = np.arctan2(np.linalg.norm(cross, axis=2), np.sum(e * f, axis=2))
        weighted = face[:, None, :] * angles[:, :, None]
        edges = self.incidence
        return SimpleNamespace(
            face=face,
            shading=_sum_unit(self.normal_indices, weighted, self.normal_count),
            vertex=_sum_unit(self.triangles, weighted, len(v)),
            edge=_sum_unit(edges.opposite, np.broadcast_to(face[:, None, :], x.shape), len(edges.edges)),
        )

    def mesh(self, positions=None, *, vertex_map=None, face_order=None):
        """Create a triangle Mesh. Supplied storage is physical, face_order[compact] is source."""
        from taichi_forge.lang.mesh import Mesh

        t = self.triangles
        if face_order is not None:
            order = np.asarray(face_order)
            if order.dtype.kind not in "iu" or not np.array_equal(np.sort(order), np.arange(len(t))):
                raise ValueError("invalid face permutation")
            t = t[order]
        if positions is None:
            positions = self.positions
            if vertex_map is not None:
                mapping = np.asarray(vertex_map)
                if mapping.dtype.kind not in "iu" or not np.array_equal(np.sort(mapping), np.arange(len(positions))):
                    raise ValueError("invalid vertex permutation")
                positions = positions[np.argsort(mapping)]
        if not np.shape(positions) or np.shape(positions)[0] != len(self.positions):
            raise ValueError("invalid position count")
        mesh = Mesh(positions, t, vertex_map=vertex_map)
        if face_order is not None:
            mesh.faces.source_face.from_numpy(np.ascontiguousarray(order, dtype=np.int32))
        mesh._topology._samples = self
        return mesh

    def corners(self, mesh, *, features=False, expanded=False):
        """Allocate device attributes once. Call refresh for each configuration."""
        from ._corners import _Corners

        if getattr(mesh._topology, "_samples", None) is not self:
            raise ValueError("expected a mesh from these samples")
        return _Corners(self, mesh.faces, features, expanded)
