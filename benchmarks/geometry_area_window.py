"""Area window demonstration and independent per-cell reference."""

import sys
from fractions import Fraction as F
from itertools import combinations
from math import ceil, floor
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._material.area_window import AreaWindow
from taichi_forge.geometry._material.world_surface import WorldSurface

from benchmarks.geometry_ray_precision import identity


def reference(
    x,
    t,
    values,
    shape,
    size=(1, 1),
    center=(0, 0, 0),
    axes=((1, 0, 0), (0, 1, 0)),
    positive=False,
):
    """Enumerate feasible pairs of active constraints in barycentric space.

    No sequential clipping. Exact intersections and moments on the binary
    inputs. A rational convex hull orders the surviving vertices.
    """
    h, w = shape
    sx, sy = map(F, map(float, size))
    out = np.zeros((h, w), object)
    origin = list(map(F, map(float, center)))
    basis = [list(map(F, map(float, a))) for a in axes]

    def xy(p):
        delta = [F(float(a)) - b for a, b in zip(p, origin)]
        return [sum(u * v for u, v in zip(delta, axis)) for axis in basis]

    points = [xy(p) for p in x]
    for tri in t:
        u, v = zip(*(points[i] for i in tri))
        d = list(map(F, map(float, values[tri])))

        def affine(row):
            return row[1] - row[0], row[2] - row[0], row[0]

        a, b, c = affine(u)
        e, f, g = affine(v)
        jac = abs(a * f - b * e)
        col = [(p / sx + F(1, 2)) * w for p in u]
        row = [(F(1, 2) - p / sy) * h for p in v]
        for i in range(max(0, floor(min(row))), min(h, ceil(max(row)))):
            for j in range(max(0, floor(min(col))), min(w, ceil(max(col)))):
                lx = sx * (F(j, w) - F(1, 2))
                uy = sy * (F(1, 2) - F(i, h))
                lines = [
                    (F(1), 0, 0),
                    (0, F(1), 0),
                    (-F(1), -1, 1),
                    (a, b, c - lx),
                    (-a, -b, lx + sx / w - c),
                    (e, f, g - uy + sy / h),
                    (-e, -f, uy - g),
                ]
                if positive:
                    lines.append(affine(d))
                vertices = set()
                for (p, q, r), (s, z, m) in combinations(lines, 2):
                    det = p * z - q * s
                    if det:
                        alpha = (q * m - z * r) / det
                        k = (s * r - p * m) / det
                        if all(A * alpha + B * k + C >= 0 for A, B, C in lines):
                            vertices.add((alpha, k))
                n = len(vertices)
                if n < 3:
                    continue
                cx, cy = [sum(axis) / n for axis in zip(*vertices)]

                def chain(points):
                    hull = []
                    for x0, y0 in points:
                        while len(hull) >= 2:
                            a0, b0 = hull[-2]
                            a1, b1 = hull[-1]
                            if (a1 - a0) * (y0 - b0) > (b1 - b0) * (x0 - a0):
                                break
                            hull.pop()
                        hull.append((x0, y0))
                    return hull[:-1]

                ordered = chain(sorted(vertices)) + chain(
                    sorted(vertices, reverse=True)
                )
                if len(ordered) < 3:
                    continue
                A, B, C = affine(d)
                for k, (alpha, m) in enumerate(ordered):
                    p, q = ordered[k - 1]
                    twice = (p - cx) * (m - cy) - (alpha - cx) * (q - cy)
                    assert twice > 0
                    out[i, j] += (
                        jac
                        * twice
                        * (A * (alpha + p + cx) + B * (m + q + cy) + 3 * C)
                        / 6
                    )
    return np.asarray(out, float)


def bind(x, t, worlds=1, *, mapping=None, layout="flat", rows=None):
    x = np.asarray(x, "f")
    physical = x.copy()
    if mapping is not None:
        physical[mapping] = x
    mesh = ti.Mesh(physical, t, vertex_map=mapping)
    dims = (worlds * len(x),) if layout == "flat" else (len(x), worlds)
    p, v, out = [ti.Vector.field(3, ti.f32, shape=dims) for _ in range(3)]
    p.from_numpy(
        np.tile(physical, (worlds, 1))
        if layout == "flat"
        else np.repeat(physical[:, None], worlds, axis=1)
    )
    view = WorldSurface(mesh.faces, worlds, p, v, out, layout=layout, rows=rows)
    view.update_all()
    return view, physical


def square(n):
    y, x = np.indices((n + 1, n + 1))
    t = []
    for i in range(n):
        for j in range(n):
            a = i * (n + 1) + j
            t.extend(((a, a + 1, a + n + 2), (a, a + n + 2, a + n + 1)))
    return np.column_stack(
        (x.ravel() / n - 0.5, y.ravel() / n - 0.5, np.zeros(x.size))
    ).astype("f"), np.array(t, "i")


def measure(fn, n=32):
    samples = []
    for _ in range(n):
        start = perf_counter()
        fn()
        ti.sync()
        samples.append((perf_counter() - start) * 1000)
    return np.percentile(samples, [50, 99]).tolist()


def demo():
    x, t = square(1)
    view, ref = bind(x, t)
    u = x.copy()
    u[:, 2] = x[:, 0]
    view.v.from_numpy(u)
    tab = AreaWindow(view, ref, (1, 1), (1, 1))
    tab.forward()
    print(
        "signed / positive / clipped nodes",
        tab.integral.to_numpy().item(2),
        tab.positive.to_numpy().item(),
        np.sum(tab.weights * np.maximum(u[tab.nodes, 2], 0)),
    )
    assert abs(tab.positive.to_numpy().item() - 0.125) < 1e-7
    tab = tab.replace(ref, (1, 0.75), (24, 32))
    p = ti.Vector.field(3, ti.f32, shape=tab.integral.shape)
    rng = np.random.default_rng(44)
    traction = rng.uniform(-1, 1, (1, 24, 32, 3)).astype("f")
    p.from_numpy(traction)
    view.out.fill(0)
    tab.forward()
    tab.transpose_add(p)
    ti.sync()
    forces = view.out.to_numpy().astype(float)
    work = np.sum(forces * u)
    dual = np.sum(tab.integral.to_numpy().astype(float) * traction)
    np.testing.assert_allclose(work, dual, rtol=0, atol=1e-7)
    print("overlaps, fan triangles, work", tab.count, tab.parts, work, dual)
    print(
        "32 synchronized batches, ms p50/p99",
        measure(tab.forward),
        measure(lambda: (view.out.fill(0), tab.transpose_add(p))),
    )
    # Smooth positive cap of radius R. Its exact integral is pi R² / 2.
    # A material field sampled only at coarse nodes has its own error.
    radius = 0.19
    for n in (4, 8, 16):
        x, t = square(n)
        v, ref = bind(x, t)
        window = AreaWindow(v, ref, (1, 1), (12, 16))
        for offset in (0.0, 0.027):
            d = 1 - ((x[:, 0] - offset) ** 2 + x[:, 1] ** 2) / radius**2
            v.v.from_numpy(np.column_stack((x[:, :2], d)))
            window.forward()
            print(
                "cap",
                n,
                offset,
                float(window.positive.to_numpy().sum()),
                np.pi * radius**2 / 2,
            )


if __name__ == "__main__":
    arch = getattr(ti, sys.argv[1])
    ti.init(arch=arch, fast_math=False, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    demo()
