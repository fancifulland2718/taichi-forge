"""A synthetic four-vertex projection control from the guide fixture.

These stored points are also present in one 36-piece build of seat().
Evaluating the two stored plane equations in f32 can give a tie. Checking only
the edges after projecting onto the wrong triangle can change a hit.
"""

from fractions import Fraction
from itertools import combinations

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._core.homogeneous import _cross, _dot


def sample():
    x = np.array(
        [
            [-0.005782942287623882, 0.0005059363320469856, 0.003],
            [-0.005782937631011009, -0.000505935400724411, 0.003],
            [-0.004936183802783489, 0.00043184496462345123, 0.0018],
            [-0.004936179146170616, -0.0004318440333008766, 0.0018],
        ],
        np.float32,
    )
    center = np.array([-40.0e-6, -2.2678488253990992e-10, 0.005453125], np.float32)
    return x, center, np.float32(0.006107762921601534)


def reference():
    x, q, r = sample()

    # A separating plane and an interior projection certify the minimizer.
    def exact(v):
        return tuple(Fraction(float(t)) for t in v)

    def sub(a, b):
        return tuple(u - v for u, v in zip(a, b))

    a, other, c, b = map(exact, x)
    normal = _cross(sub(b, a), sub(c, a))
    h = _dot(normal, sub(exact(q), a))
    assert h * _dot(normal, sub(other, a)) < 0
    for i, j in ((a, b), (b, c), (c, a)):
        assert _dot(normal, _cross(sub(j, i), sub(exact(q), i))) > 0
    d2 = h * h / _dot(normal, normal)
    assert d2 < Fraction(float(r)) ** 2
    return np.sqrt(float(d2)) - float(r)


def diagnostics():
    x, q, r = sample()
    heights = []
    packed = []
    for k in (1, 2):
        a, b, c = x[[0, 3, k]].astype(float)
        m = np.stack([b - a, c - a], axis=1)
        uv = np.linalg.lstsq(m, q - a, rcond=None)[0]
        heights.append(np.linalg.norm(q - a - m @ uv))
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n)
        axis = n.astype(np.float32)
        d = np.float32(-a @ n)
        packed.append(abs((axis @ q + d) / np.linalg.norm(axis)))
        print("third corner", k, "weights", [1 - uv.sum(), *uv], "plane distance", heights[-1])
    print(
        "packed f32 plane distances", list(map(float, packed)), "rounded f64", [float(np.float32(d)) for d in heights]
    )
    assert heights[1] > heights[0]
    distances = []
    for a, b in combinations(x.astype(float), 2):
        d = b - a
        distances.append(np.linalg.norm(q - a - d * np.clip((q - a) @ d / (d @ d), 0.0, 1.0)))
    return min(distances) - float(r)


@ti.kernel
def _nearest(x: ti.types.ndarray(dtype=ti.math.vec3, ndim=1), q: ti.math.vec3, r: ti.f32) -> ti.f32:
    best = ti.math.inf
    # These four local updates are sequential. A top-level parallel loop
    # with a plain read/modify/write of best would race.
    for i in ti.static(range(4)):
        hit = ti.geometry.closest_point_triangle(q, x[i], x[(i + 1) % 4], x[(i + 2) % 4])
        best = ti.min(best, hit.distance_squared)
    return ti.sqrt(best) - r


def main():
    import argparse

    from benchmarks.geometry_ray_precision import identity

    ap = argparse.ArgumentParser()
    ap.add_argument("arch", choices=["cpu", "cuda", "vulkan"])
    args = ap.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    x, q, r = sample()
    vertices = ti.Vector.ndarray(3, ti.f32, shape=4)
    vertices.from_numpy(x)
    actual = _nearest(vertices, ti.Vector(q), r)
    gap = reference()
    edge = diagnostics()
    print("gap um reference / all faces / edges", gap * 1.0e6, actual * 1.0e6, edge * 1.0e6)
    assert gap < 0 < edge and abs(actual - gap) < 2.0e-9


if __name__ == "__main__":
    main()
