"""Independent rational audit of a display and its finite tangency counterexample."""

from collections import Counter
from fractions import Fraction as F

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_display import display

from benchmarks.geometry_heightfield_threshold import examples


def audit(mesh):
    """Reconstruct each edge polynomial from samples at 0, 1/2, 1."""
    field = mesh.check().owner
    points = [tuple(F(float(t)) for t in p) for p in mesh.vertices]
    x, y = field.axes
    assert len({p[:2] for p in points}) == len(points)
    edges = Counter()
    covered = Counter()
    peak = F(0)
    for tri, (row, col) in zip(mesh.triangles, mesh.cells):
        j, i = int(row), int(col)
        dx, dy = x[i + 1] - x[i], y[j + 1] - y[j]
        a, b, c, d = field.corners(i, j)

        def residual(p):
            u, v, z = (p[0] - x[i]) / dx, (p[1] - y[j]) / dy, p[2]
            assert 0 <= u <= 1 and 0 <= v <= 1
            return z - ((a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v)

        p, q, r = [points[k] for k in tri]
        area = (q[0] - p[0]) * (r[1] - p[1]) - (r[0] - p[0]) * (q[1] - p[1])
        assert area > 0
        covered[j, i] += area
        for first, last in zip(tri, (tri[1], tri[2], tri[0])):
            edges[first, last] += 1
            if (last, first) in edges:
                continue
            p, q = points[first], points[last]
            h0, h1 = residual(p), residual(q)
            mid = residual(tuple((s + t) / 2 for s, t in zip(p, q)))
            peak = max(peak, abs(h0), abs(h1))
            curve = 2 * (h0 + h1 - 2 * mid)
            slope = h1 - h0 - curve
            if curve and 0 < -slope / (2 * curve) < 1:
                peak = max(peak, abs(h0 - slope * slope / (4 * curve)))
    for j, i in np.ndindex(field.delta.shape):
        assert covered[j, i] == 2 * (x[i + 1] - x[i]) * (y[j + 1] - y[j])
    for (i, j), count in edges.items():
        assert count == 1
        if (j, i) not in edges:
            assert any(
                points[i][k] == points[j][k] in (axis[0], axis[-1])
                for k, axis in enumerate((x, y))
            )
    assert F(float(mesh.error)) >= peak
    if peak:
        assert F(float(np.nextafter(mesh.error, 0.0))) < peak
    return peak


def diagonal(mesh, z):
    """Exact interval ray (t,1-t,z), 0<=t<=1 on dyadic unit grids."""
    pts = mesh.vertices.astype(float)
    side = pts[:, 0] + pts[:, 1] - 1
    values = side[mesh.triangles]
    candidates = mesh.triangles[(values.min(axis=1) <= 0) & (values.max(axis=1) >= 0)]
    depth = None
    top = None
    for tri in candidates:
        cut = set()
        for i, j in zip(tri, (tri[1], tri[2], tri[0])):
            s, t = F(side[i]), F(side[j])
            if s == 0:
                cut.add((F(pts[i, 0]), F(pts[i, 2])))
            if s * t < 0:
                cut.add(
                    tuple(
                        (F(pts[i, k]) * t - F(pts[j, k]) * s) / (t - s) for k in (0, 2)
                    )
                )
        a, b = min(cut), max(cut)
        high = max(a[1], b[1])
        top = high if top is None else max(top, high)
        if min(a[1], b[1]) <= z <= high:
            hit = (
                a[0]
                if a[1] == b[1]
                else a[0] + (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1])
            )
            depth = hit if depth is None else min(depth, hit)
    return top, depth


if __name__ == "__main__":
    ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
    for name, h, x, y, _ in examples():
        f = Heightfield(h, x, y)
        for tol in (0.001, 0.00025):
            for local in (False, True):
                mesh = display(f, tolerance=tol, local=local)
                print(
                    name,
                    tol,
                    local,
                    len(mesh.triangles),
                    float(audit(mesh)),
                    flush=True,
                )
    f = Heightfield(np.array([[2, -4], [-1, 2]], "f"), (0, 1), (0, 1))
    for n in (1, 2, 4, 8, 16, 32, 64):
        for flip in (False, True):
            mesh = display(f, divisions=n, flip=flip)
            print(n, flip, [diagonal(mesh, F(k, 2**20)) for k in (-1, 0, 1)])
