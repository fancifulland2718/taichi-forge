"""Independent checks on zero-based grids: python -m benchmarks.geometry_grid_check cpu results.json."""

from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import taichi_forge as ti

from benchmarks.geometry_ray_precision import identity


@ti.kernel
def probe(
    v: ti.types.ndarray(ti.f32, 3),
    p: ti.types.ndarray(ti.math.vec3, 1),
    first: ti.math.vec3,
    h: ti.math.vec3,
    loads: ti.types.ndarray(ti.f32, 1),
    target: ti.types.ndarray(ti.f32, 3),
    out: ti.types.ndarray(ti.f32, 2),
):
    for i in range(p.shape[0]):
        s = ti.geometry.grid_stencil(p[i], first, h, ti.math.ivec3(v.shape))
        a = ti.geometry.sample_grid(v, s, gradient=True)
        out[i, 0] = a.value
        for k in ti.static(range(3)):
            out[i, 1 + k] = a.gradient[k]
        out[i, 4] = ti.cast(a.valid and a.gradient_valid.min() == 1, ti.f32)
        mass = 0.0
        if s.covered:
            for x, y, z in ti.static(ti.ndrange(2, 2, 2)):
                delta = ti.math.ivec3(x, y, z)
                weights = ti.select(delta == 0, 1.0 - s.fraction, s.fraction)
                w = weights.x * weights.y * weights.z
                mass += w
                target[s.base + delta] += w * loads[i]
        out[i, 5] = mass


def reference(v, q, first, h):
    # Evaluate eight tensor basis functions and their derivatives in f64.
    u = (q.astype(float) - first) / h
    b = np.minimum(np.floor(u).astype(int), np.array(v.shape) - 2)
    f = u - b
    out = np.zeros((len(q), 4))
    for offset in product(range(2), repeat=3):
        a = np.where(offset, f, 1 - f)
        node = v[tuple((b + offset).T)]
        out[:, 0] += node * a.prod(1)
        for k in range(3):
            out[:, 1 + k] += node * (2 * offset[k] - 1) * a[:, (k + 1) % 3] * a[:, (k + 2) % 3] / h[k]
    return out


def polynomial(q, terms):
    x, y, z = q.astype(float).T
    a, b, c, d, e, f, g = terms
    return np.column_stack(
        (
            0.125 + a * x + b * y + c * z + d * x * y + e * y * z + f * z * x + g * x * y * z,
            a + d * y + f * z + g * y * z,
            b + d * x + e * z + g * x * z,
            c + e * y + f * x + g * x * y,
        )
    )


def check():
    rng = np.random.default_rng(914)
    n = np.array([6, 9, 5])
    first = np.array([-0.625, -0.25, -1.5], np.float32)
    h = np.array([0.25, 0.0625, 0.75], np.float32)
    nodes = (first + np.indices(n).reshape(3, -1).T * h).astype("f")
    pts = first + (rng.integers(0, n - 1, (512, 3)) + rng.uniform(0.15, 0.85, (512, 3))) * h
    q = np.vstack((pts, nodes)).astype("f")
    loads = rng.uniform(-1, 1, len(q)).astype("f")
    report = {}

    def evaluate(v, points, o, step):
        out = np.empty((len(points), 6), np.float32)
        transpose = np.zeros(v.shape, np.float32)
        probe(v, np.ascontiguousarray(points), o, step, loads, transpose, out)
        assert np.all(out[:, 4] == 1) and np.isfinite(out).all()
        return out, transpose

    for case, terms in [
        ("constant", [0] * 7),
        ("affine", [0.1, 0.3, -0.8, 0, 0, 0, 0]),
        ("mixed", [0.1, 0.3, -0.8, 0.7, -0.2, 0.9, 0.6]),
    ]:
        v = polynomial(nodes, terms)[:, 0].reshape(tuple(n)).astype("f")
        exact = polynomial(q, terms)
        ref = reference(v, q, first, h)
        out, transpose = evaluate(v, q, first, h)
        scale = np.array([1, *h]) / np.max(abs(v))
        error = abs(out[:, :4] - ref) * scale
        storage = abs(ref - exact) * scale
        np.testing.assert_array_equal(out[len(pts) :, 0], v.ravel())
        lhs = loads.astype(float) @ out[:, 0]
        rhs = v.ravel().astype(float) @ transpose.ravel()
        adjoint = abs(lhs - rhs) / max(1, np.sum(abs(loads * out[:, 0])))
        perm = [2, 0, 1]
        swapped, _ = evaluate(v.transpose(perm).copy(), q[:, perm], first[perm], h[perm])
        axis_error = abs(swapped[:, :4] - out[:, [0, 3, 1, 2]]) * scale[[0, 3, 1, 2]]
        diff = []
        for k in range(3):
            # Interior points stay strictly within their cell.
            offset = np.eye(3, dtype="f")[k] * h[k] / 8
            hi, _ = evaluate(v, q[: len(pts)] + offset, first, h)
            lo, _ = evaluate(v, q[: len(pts)] - offset, first, h)
            diff.append(float(np.max(abs((hi[:, 0] - lo[:, 0]) * 4 - h[k] * out[: len(pts), k + 1])) / np.max(abs(v))))
        r = dict(
            n=len(q),
            device=error.max(0).tolist(),
            storage=storage.max(0).tolist(),
            absolute=abs(out[:, :4] - ref).max(0).tolist(),
            weight=float(abs(out[:, 5] - 1).max()),
            permutation=float(axis_error.max()),
            transpose=float(adjoint),
            difference=diff,
            worst=q[np.unravel_index(error.argmax(), error.shape)[0]].tolist(),
        )
        assert max(error.max(), axis_error.max(), r["weight"], adjoint, max(diff)) < 1e-5, r
        report[case] = r
    # Translation erased an input offset before any device arithmetic.
    world = 2**22
    gap = 2.0**-8
    a = np.array([gap, 0, 0])
    lost = (world + a).astype("f") - np.float32(world)
    local = (world + a - world).astype("f")
    v = np.indices((2,) * 3, dtype="f")[0].copy()
    out, _ = evaluate(v, np.stack([lost, local]), np.zeros(3, "f"), np.ones(3, "f"))
    np.testing.assert_array_equal(out[:, 0], [0, gap])
    report["translation"] = out[:, 0].tolist()
    return report


if __name__ == "__main__":
    arch = getattr(ti, sys.argv[1])
    fast = "--strict" not in sys.argv
    ti.init(arch=arch, fast_math=fast, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    r = dict(device=identity(arch), fast=fast, cases=check())
    Path(sys.argv[2]).write_text(json.dumps(r, indent=2, allow_nan=False))
    print(r["cases"]["mixed"])
