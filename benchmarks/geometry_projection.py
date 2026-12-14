"""Triangle projection diagnostics. Run from the Forge root with the checkout on PYTHONPATH."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._queries.triangle import _edges as _geo_edges

ORDERS = list(itertools.permutations(range(3)))
MODES = ("original", "rotate", "project", "both", "public")


def grid():
    b = np.zeros((4096, 3), np.float32)
    b[:, :2] = np.indices((64, 64)).reshape(2, -1).T + 64
    b /= 128
    c = b + b[:, [1, 0, 2]] * np.array([-1, 1, 0], np.float32) / 8192
    p = 0.5 * b + 0.25 * c + np.array([0, 0, 1e-5], np.float32)
    return np.stack([np.zeros_like(b), b, c, p], axis=1)


def numpy_original(data):
    a, b, c, p = data.transpose(1, 0, 2)
    ab, ac, ap = b - a, c - a, p - a
    n = np.cross(ab, ac)
    area = (n * n).sum(1, keepdims=True)
    v = (np.cross(ap, ac) * n).sum(1, keepdims=True) / area
    w = (np.cross(ab, ap) * n).sum(1, keepdims=True) / area
    return int((np.linalg.norm(p - (a + v * ab + w * ac), axis=1) > 2e-5).sum())


@ti.func
def variant(p, a, b, c, mode: ti.template()):
    # Freeze the old interior formula for the ablation. The grid has strictly
    # interior projections. Keep a runtime edge path for comparable work.
    if ti.static(mode == 4):
        return ti.geometry.closest_point_triangle(p, a, b, c)
    pivot = 0
    if ti.static(mode == 1 or mode == 3):
        x, y, z = (b - c).norm_sqr(), (a - c).norm_sqr(), (a - b).norm_sqr()
        if y > x and y >= z:
            a, b, c = b, c, a
            pivot = 1
        elif z > x and z > y:
            a, b, c = c, a, b
            pivot = 2
    ab, ac, ap = b - a, c - a, p - a
    n = ab.cross(ac)
    d = n.dot(n)
    v, w = ap.cross(ac).dot(n) / d, ab.cross(ap).dot(n) / d
    weights = ti.math.vec3(1.0 - v - w, v, w)
    point = a + v * ab + w * ac
    if ti.static(mode >= 2):
        point = p - n * (ap.dot(n) / d)
    if weights.min() < 0:
        point, weights = _geo_edges(p, a, b, c)
    if pivot == 1:
        weights = weights.zxy
    elif pivot == 2:
        weights = weights.yzx
    return ti.Struct(weights=weights, point=point, distance_squared=(p - point).norm_sqr())


@ti.kernel
def evaluate(src: ti.types.ndarray(ti.math.vec3, 2), out: ti.types.ndarray(ti.f32, 2), mode: ti.template()):
    for i in range(src.shape[0]):
        a, b, c, p = src[i, 0], src[i, 1], src[i, 2], src[i, 3]
        d0 = 0.0
        for j in range(2):
            if j == 1:
                a, b, c = ti.math.vec3(0, 0, 3e-5), ti.math.vec3(2, 0, 3e-5), ti.math.vec3(0, 2, 3e-5)
            hit = variant(p, a, b, c, mode)
            out[i, j] = ti.sqrt(hit.distance_squared)
            if j == 0:
                for k in ti.static(range(3)):
                    out[i, 2 + k] = hit.point[k]
                    out[i, 5 + k] = hit.weights[k]
                d0 = hit.distance_squared
            else:
                out[i, 8] = ti.cast(hit.distance_squared < d0, ti.f32)


def inputs():
    data = grid()
    return np.concatenate([data[:, [*order, 3]] for order in ORDERS])


def errors(rows):
    x = grid().astype(np.float64)
    # Independent QR solve on the quantized inputs. The reference planes
    # are horizontal and the second projection is also interior.
    qr, r = np.linalg.qr(x[:, 1:3].transpose(0, 2, 1))
    uv = np.linalg.solve(r, qr.transpose(0, 2, 1) @ x[:, 3, :, None])[:, :, 0]
    w = np.column_stack((1 - uv.sum(1), uv))
    np.testing.assert_allclose(w, [[0.25, 0.5, 0.25]] * len(x), atol=1e-10, rtol=0)
    point = x[:, 3].copy()
    point[:, 2] = 0
    d0 = x[:, 3, 2]
    d1 = float(np.float32(3e-5)) - d0
    result = {}
    for perm, row in zip(ORDERS, rows.reshape(6, -1, 9).astype(np.float64)):
        weights = row[:, 5:8][:, np.argsort(perm)]
        reconstructed = np.einsum("bi,bij->bj", weights, x[:, :3])
        result["".join("ABC"[i] for i in perm)] = dict(
            wrong=int(row[:, 8].sum()),
            outside=int((weights.min(1) < 0).sum()),
            distance0=float(abs(row[:, 0] - d0).max()),
            distance1=float(abs(row[:, 1] - d1).max()),
            point=float(np.linalg.norm(row[:, 2:5] - point, axis=1).max()),
            weight=float(abs(weights - w).max()),
            attribute=float(abs(weights[:, 1] - w[:, 1]).max()),
            reconstruction=float(np.linalg.norm(reconstructed - row[:, 2:5], axis=1).max()),
        )
    return result


def controls():
    # First quantize, then solve in f64. Do not treat the intended barycentrics
    # of a thin triangle as its reference after rounding coordinates.
    oblique = np.array([[0.25, 0.125, -0.5], [1.3, 0.85, 0.1], [-0.2, 0.1, 1.12]])
    slender = np.array([[0, 0, 0], [0.91, 0.81, 0.56], [0.46, 0.40975, 0.283]])
    tilted = np.array([[0, 0, 0], [99, 77, 31], [99 - 77 / 8192, 77 + 99 / 8192, 31]]) / 128
    cases = {}
    for name, tri, h in (
        ("oblique", oblique, 0.025),
        ("tiny", oblique * 2**-14, 0.025 * 2**-14),
        ("large", oblique * 2**14, 0.025 * 2**14),
        ("no_short_edge", slender, 1e-5),
        ("tilted_thin", tilted, 1e-5),
    ):
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        p = [0.27, 0.41, 0.32] @ tri + h * n / np.linalg.norm(n)
        cases[name] = np.vstack([tri, p]).astype(np.float32)
    cases["line"] = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0.5, 1, 0]], np.float32)
    cases["collapsed"] = np.array([[0, 0, 0]] * 3 + [[1, 2, 3]], np.float32)
    return cases


def check_controls():
    cases = controls()
    src = ti.Vector.ndarray(3, ti.f32, shape=(len(cases) * 6, 4))
    out = ti.ndarray(ti.f32, shape=(len(cases) * 6, 9))
    src.from_numpy(np.stack([data[[*order, 3]] for data in cases.values() for order in ORDERS]))
    evaluate(src, out, 4)
    result = {}
    for (name, data), rows in zip(cases.items(), out.to_numpy().astype(np.float64).reshape(-1, 6, 9)):
        tri, p = data[:3].astype(np.float64), data[3].astype(np.float64)
        uv, _, rank, _ = np.linalg.lstsq((tri[1:] - tri[0]).T, p - tri[0], rcond=None)
        expected = np.r_[1 - uv.sum(), uv]
        assert expected.min() >= 0
        point = expected @ tri
        weights = np.stack([row[5:8][np.argsort(perm)] for row, perm in zip(rows, ORDERS)])
        result[name] = dict(
            distance=float(abs(rows[:, 0] - np.linalg.norm(p - point)).max()),
            point=float(np.linalg.norm(rows[:, 2:5] - point, axis=1).max()),
            weight=float(abs(weights - expected).max()) if rank == 2 else None,
            attribute=float(abs(weights[:, 1] - expected[1]).max()) if rank == 2 else None,
            reconstruction=float(np.linalg.norm(weights @ tri - rows[:, 2:5], axis=1).max()),
            partition=float(abs(weights.sum(1) - 1).max()),
            minimum=float(weights.min()),
        )
    return result


def measure(arch):
    ti.init(arch=arch, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    host = inputs()
    src = ti.Vector.ndarray(3, ti.f32, shape=host.shape[:2])
    src.from_numpy(host)
    out = ti.ndarray(ti.f32, shape=(len(host), 9))
    results = {}
    for mode, name in enumerate(MODES):
        evaluate(src, out, mode)
        report = errors(out.to_numpy())
        results[name] = dict(permutation=report, samples=[])
    rng = np.random.default_rng(0)
    for _ in range(41):
        for mode in rng.permutation(len(MODES)).tolist():
            name = MODES[mode]
            start = time.perf_counter_ns()
            for _ in range(10):
                evaluate(src, out, mode)
            ti.sync()
            results[name]["samples"].append((time.perf_counter_ns() - start) / 1e4)
    for name in MODES:
        report = results[name]["permutation"]
        results[name]["us"] = float(np.median(results[name].pop("samples")))
        print(
            arch,
            name,
            round(results[name]["us"], 2),
            [v["wrong"] for v in report.values()],
            [max(v[k] for v in report.values()) for k in ("weight", "point", "reconstruction")],
            flush=True,
        )
    results["controls"] = check_controls()
    ti.reset()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = {"numpy": [numpy_original(grid()[:, [*o, 3]]) for o in ORDERS]}
    print(results)
    for name in ("cpu", "cuda", "vulkan"):
        results[name] = measure(getattr(ti, name))
        args.output.write_text(json.dumps(results, indent=2) + "\n")
