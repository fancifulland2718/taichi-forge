"""Synthetic assembly clearance and cost checks in metres."""

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._acd import partition


def windows(n=2):
    """A connected plate with n separate square through channels."""
    xs = np.arange(2 * n + 2) * 0.01
    xy = [(x, y) for y in (-0.02, -0.005, 0.005, 0.02) for x in xs]
    caps = []
    for j in range(3):
        for i in range(len(xs) - 1):
            if j == 1 and i % 2:
                continue
            a = j * len(xs) + i
            caps.append((a, a + 1, a + 1 + len(xs), a + len(xs)))
    return extrude(xy, caps, 0.003)


def extrude(xy, caps, half):
    n = len(xy)
    v = np.array([(x, y, z) for z in (-half, half) for x, y in xy], dtype=float)
    edges = set()
    faces = []
    for quad in caps:
        for a, b in zip(quad, quad[1:] + quad[:1]):
            if (b, a) in edges:
                edges.remove((b, a))
            else:
                edges.add((a, b))
        a, b, c, d = quad
        for f in [(a, b, c), (a, c, d)]:
            faces.extend((f[::-1], tuple(i + n for i in f)))
    for a, b in sorted(edges):
        faces.extend(((a, b, b + n), (a, b + n, a + n)))
    return v, np.array(faces, dtype=np.int32)


def fixture(kind="hole"):
    # A through channel and an open notch use different cap triangulations.
    if kind in ("hole", "skew", "shallow"):
        xy = [(-50, -50), (50, -50), (50, 50), (-50, 50), (-1, -1), (1, -1), (1, 1), (-1, 1)]
        caps = [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)]
    elif kind == "slot":
        xy = [(-50, -50), (50, -50), (50, 50), (1, 50), (1, -1), (-1, -1), (-1, 50), (-50, 50)]
        caps = [(0, 1, 4, 5), (1, 2, 3, 4), (0, 5, 6, 7)]
    else:
        raise ValueError(kind)
    v, faces = extrude(xy, caps, 3)
    if kind == "skew":
        v[:, 0] += 0.375 * v[:, 1]
    if kind == "shallow":
        v[4:8, :2] *= 0.05
        v[12:16, :2] *= 0.05
    return v * 0.001, faces


def build(kind, strategy="cost", limit=8, error=1e-10):
    v, f = fixture(kind)
    top = ti.geometry.SurfaceTopology(len(v), f)
    return partition(top, v, max_pieces=limit, strategy=strategy, max_error=error)


def sweep(kind):
    """Independent distance to material for two lines strictly inside the opening."""
    z = np.arange(-200, 201) * 0.025e-3
    shear = 0.375 if kind == "skew" else 0.0
    for x, y in [(0.0, 0.0), (0.32e-3, -0.16e-3)]:
        width = (0.001 - abs(x - shear * y)) / np.hypot(1.0, shear)
        wall = min(width, 0.001 + y if kind == "slot" else 0.001 - abs(y))
        assert wall > 0
        yield np.column_stack((np.full_like(z, x), np.full_like(z, y), z)), np.hypot(
            wall, np.maximum(abs(z) - 0.003, 0)
        )


@ti.kernel
def distances(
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
                d2 = ti.min(d2, ti.geometry.closest_point_triangle(q, a, b, c).distance_squared)
            best = ti.min(best, ti.select(outside, d2, 0.0))
        result[i] = ti.sqrt(best)


def host_distance(pieces, probes):
    """Independent vectorized edge and face projection on the CPU."""
    best = np.full(len(probes), np.inf)
    for piece in pieces:
        outside = np.zeros(len(probes), bool)
        for a, b, c in piece.vertices[piece.triangles]:
            n = np.cross(b - a, c - a)
            n /= np.linalg.norm(n)
            d = np.sum((probes - a) * n, axis=1)
            outside |= d > 0
            inside = np.ones(len(probes), bool)
            for x, y in ((a, b), (b, c), (c, a)):
                h = y - x
                offset = probes - x
                inside &= np.sum(offset * np.cross(n, h), axis=1) >= 0
                s = np.clip(np.sum(offset * h, axis=1) / np.dot(h, h), 0, 1)
                best = np.minimum(best, np.linalg.norm(offset - s[:, None] * h, axis=1))
            best[inside] = np.minimum(best[inside], abs(d[inside]))
        best[~outside] = 0
    return best
