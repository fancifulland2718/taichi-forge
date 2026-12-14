"""Small finite-feature oracle and synchronized Tet4 contact transfer replay."""

import argparse
import tracemalloc
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._queries.triangle import closest_point_triangle
from taichi_forge.geometry._material.tet_embedding import TetIndex
from taichi_forge.geometry._material.tet_witness import WitnessFrame, distinct

from benchmarks.geometry_ray_precision import identity
from benchmarks.geometry_tet_embedding import example, irregular


@ti.kernel
def candidates(x: ti.types.ndarray(ti.math.vec3, 1), center: ti.math.vec3, result: ti.types.ndarray(ti.f32, 2)):
    for i in range(result.shape[0]):
        h = closest_point_triangle(center, x[3 * i], x[3 * i + 1], x[3 * i + 2])
        for k in ti.static(range(3)):
            result[i, k] = h.weights[k]
            result[i, k + 3] = h.point[k]
        result[i, 6] = ti.sqrt(h.distance_squared)


def nearest(tri, p):
    # f64 comparison independent of the DSL. Minimize over the plane
    # (if feasible) and each closed segment.
    a, b, c = tri.astype(float)
    v, w, _ = np.linalg.solve(np.column_stack((b - a, c - a, np.cross(b - a, c - a))), p - a)
    options = []
    if min(1 - v - w, v, w) >= 0:
        options.append(np.array([1 - v - w, v, w]))
    for i in range(3):
        j = (i + 1) % 3
        d = tri[j] - tri[i]
        t = np.clip((p - tri[i]) @ d / (d @ d), 0, 1)
        options.append((1 - t) * np.eye(3)[i] + t * np.eye(3)[j])
    weights = min(options, key=lambda h: np.linalg.norm(h @ tri - p))
    return np.linalg.norm(weights @ tri - p), weights


def sphere(frame, center, radius, *, capacity=128):
    """All touching finite pieces, with exact duplicate incidences removed. No manifold reduction."""
    raw = []
    for i, tri in enumerate(frame.triangles):
        distance, w = nearest(tri, center)
        if distance <= radius:
            if distance == 0:
                raise ValueError("unresolved zero distance")
            raw.append(frame.witness(i, w, (w @ tri - center) / distance, distance - radius, 0))
    return raw, distinct(raw, capacity=capacity)


def check():
    x, t, q = example()
    m = ti.Mesh(x, t)
    tree = TetIndex(m)
    v = np.zeros_like(x)
    v[:, 2] = abs(x[:, 0])
    folded = m.with_positions(x + v / 8)
    fine = WitnessFrame(tree.split(q), folded, 0)
    coarse = WitnessFrame(tree.locate(q[0]), folded, 0, corners=True)
    center = np.array([0.0, 0.25, -1 / 64])
    radius = 1 / 32
    for frame in (fine, coarse):
        print("minimum gap", min(nearest(tri, center)[0] for tri in frame.triangles) - radius)
        frame.refresh(m)
        raw, rows = sphere(frame, center, radius)
        assert len(rows) == 1
        u, f = frame.transfer(m, rows, v, [[0, 0, 1]])
        print("flat", len(raw), f[:, 2], u[0, 2], f[:, 2] @ f[:, 2])


def timer(fn, reps):
    for _ in range(2):
        fn()
    ti.sync()
    costs = []
    for _ in range(reps):
        start = perf_counter()
        fn()
        ti.sync()
        costs.append(1000 * (perf_counter() - start))
    tracemalloc.start()
    fn()
    ti.sync()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return np.percentile(costs, [50, 99]).round(5), peak


def run(x, t, q, pose, center, radius, reps):
    m = ti.Mesh(x, t)
    current = m.with_positions(pose)
    tree = TetIndex(m)

    def array(n):
        return ti.Vector.ndarray(3, ti.f32, shape=n)

    for corners in (False, True):

        def build():
            return tree.locate(q.reshape(-1, 3)) if corners else tree.split(q)

        b = build()
        frame = WitnessFrame(b, current, "test", corners=corners)
        count = len(b.cells)
        y, scratch, out = array(count), array(count), array(len(x))
        buffer = np.empty((count // 3, 7), "f")

        def step():
            frame.refresh(current)
            b.interpolate(current, current.positions, y)
            candidates(y, center, buffer)
            rows = []
            for i, r in enumerate(buffer):
                if r[6] <= radius:
                    n = r[3:6].astype(float) - center
                    if not np.linalg.norm(n):
                        raise ValueError("unresolved zero distance")
                    rows.append(frame.witness(i, r[:3], n / np.linalg.norm(n), float(r[6]) - radius, 0))
            unique = distinct(rows, capacity=len(buffer))
            loads = np.tile([0.25, -0.5, 1.0], (len(unique), 1))
            out.fill(0)
            frame.scatter_add(current, unique, loads, out, scratch)
            return len(rows), unique, loads, out.to_numpy()

        n, rows, loads, f = step()
        expected, reference = sphere(frame, center, radius)
        assert len(expected) == n and len(rows) == len(reference)
        for i, tri in enumerate(frame.triangles):
            d, w = nearest(tri, center)
            np.testing.assert_allclose(buffer[i, 6], d, atol=4e-7)
            np.testing.assert_allclose(buffer[i, 3:6], w @ tri, atol=4e-7)
        _, exact = frame.transfer(current, reference, pose, loads)
        np.testing.assert_allclose(f, exact, atol=2e-6)
        if not corners:
            for r in rows:
                cell = t[r.cell]
                weights = np.linalg.solve(np.vstack((pose[cell].astype(float).T, np.ones(4))), np.r_[r.point, 1])
                full = np.zeros(len(x))
                full[list(r.nodes)] = r.weights
                np.testing.assert_allclose(weights, full[cell], atol=2e-12)
                np.testing.assert_allclose(full @ x, r.source_weights @ q[r.source], atol=2e-12)
        print(
            "corners" if corners else "split",
            "pieces/raw/unique",
            count // 3,
            n,
            len(rows),
            "device bytes",
            b.payload_bytes + 12 * (2 * count + len(x)),
            "build",
            timer(build, reps),
            "replay",
            timer(step, reps),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arch", choices=["cpu", "cuda", "vulkan"])
    ap.add_argument("--reps", type=int, default=32)
    args = ap.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, fast_math=False, enable_fallback=False)
    assert ti.cfg.arch == arch
    print(identity(arch), args.reps)
    check()
    x, t, q = example()
    d = x.copy()
    d[:, 2] += abs(x[:, 0]) / 8
    run(x, t, q, d, np.array([0.0, 0.25, -1 / 64]), 1 / 32, args.reps)
    x, t, q = irregular()
    d = x.copy()
    d[-1] = (0.875, 0.125, 0.125)
    run(x, t, q, d, np.array([0.5, 0.5, 0.5]), 0.24, args.reps)
