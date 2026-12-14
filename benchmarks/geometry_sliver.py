"""Reproduce the two-face family on the selected device, including optimization controls."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._queries.triangle import _edges as _geo_edges

ORDERS = list(itertools.permutations(range(3)))
NAMES = ("round2", "residual", "split", "public")
RADIUS = 2**-18


def family():
    i, j = np.indices((64, 64), dtype=np.float32).reshape(2, -1)
    b = np.column_stack((15640 + i, 14495 + j, np.full_like(i, 11452))) / 16384
    c = 0.625 * b + np.array([1, 2, -2], np.float32) / 16384
    p = b / 8 + c / 4 + np.array([-1, 1, 0], np.float32) * np.float32(2**-19)
    t = p[:, None, :] + np.array([[-1, -1, 8], [2, -1, 8], [-1, 2, 8]], np.float32) * np.float32(2**-20)
    return np.concatenate([np.stack([np.zeros_like(b), b, c, p], axis=1), t], axis=1)


def reference(tri, p):
    """Batched f64 affine projection plus all three closed segments."""
    tri, p = tri.astype(np.float64), p.astype(np.float64)
    n = len(p)
    m = (tri[:, 1:] - tri[:, :1]).transpose(0, 2, 1)
    q, r = np.linalg.qr(m)
    good = np.abs(r[:, 1, 1]) > np.linalg.norm(m, axis=(1, 2)) * 1e-14
    uv = np.zeros((n, 2))
    uv[good] = np.linalg.solve(r[good], (q[good].transpose(0, 2, 1) @ (p[good] - tri[good, 0])[:, :, None]))[:, :, 0]
    w = np.column_stack((1 - uv.sum(1), uv))
    point = np.einsum("ni,nij->nj", w, tri)
    d = np.where(good & (w.min(1) >= 0), np.linalg.norm(p - point, axis=1), np.inf)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        e = tri[:, j] - tri[:, i]
        den = (e * e).sum(1)
        t = np.clip(((p - tri[:, i]) * e).sum(1) / np.where(den > 0, den, 1), 0, 1)
        x = tri[:, i] + t[:, None] * e
        dist = np.linalg.norm(p - x, axis=1)
        take = dist < d
        w[take] = 0
        w[take, i], w[take, j] = 1 - t[take], t[take]
        d[take], point[take] = dist[take], x[take]
    return d, point, w


@ti.func
def _split(x):
    # Retain twelve significant bits. Products of two high parts are exact.
    high = ti.Vector([0.0, 0.0, 0.0])
    for k in ti.static(range(3)):
        high[k] = ti.bit_cast(ti.bit_cast(x[k], ti.i32) & -4096, ti.f32)
    return high, x - high


@ti.func
def _cross_parts(a, da, b, db):
    return a.cross(b) + (a.cross(db) + da.cross(b) + da.cross(db))


@ti.func
def variant(p, a, b, c, mode: ti.template()):
    if ti.static(mode == 3):
        return ti.geometry.closest_point_triangle(p, a, b, c)
    x, y, z = (b - c).norm_sqr(), (a - c).norm_sqr(), (a - b).norm_sqr()
    origin, left, right = a, b, c
    pivot = 0
    if y > x and y >= z:
        origin, left, right = b, c, a
        pivot = 1
    elif z > x and z > y:
        origin, left, right = c, a, b
        pivot = 2
    e, f, r = left - origin, right - origin, p - origin
    n = e.cross(f)
    if ti.static(mode == 2):
        eh, el = _split(e)
        fh, fl = _split(f)
        n = _cross_parts(eh, el, fh, fl)
    area2 = n.dot(n)
    weights = ti.Vector([0.0, 0.0, 0.0])
    point = origin
    inside = False
    if area2 > 0.0:
        v, w = 0.0, 0.0
        # Remove the component along the longer basis vector before
        # resolving the coefficient of the shorter one.
        if e.norm_sqr() < f.norm_sqr():
            w = e.cross(r).dot(n) / area2
            v = (r - w * f).cross(f).dot(n) / area2
        else:
            v = r.cross(f).dot(n) / area2
            w = e.cross(r - v * e).dot(n) / area2
        if ti.static(mode == 2):
            eh, el = _split(e)
            fh, fl = _split(f)
            rh, rl = _split(r)
            v = _cross_parts(rh, rl, fh, fl).dot(n) / area2
            w = _cross_parts(eh, el, rh, rl).dot(n) / area2
        u = 1.0 - v - w
        if u >= 0.0 and v >= 0.0 and w >= 0.0:
            weights = ti.Vector([u, v, w])
            if pivot == 1:
                weights = weights.zxy
            elif pivot == 2:
                weights = weights.yzx
            residual = r
            if ti.static(mode != 0):
                residual = r - v * e - w * f
            point = p - n * (residual.dot(n) / area2)
            inside = True
    if not inside:
        point, weights = _geo_edges(p, a, b, c)
    # Keep the rounded point inside its exact vertex bounds, including
    # projections on a coordinate plane and rounded segment endpoints.
    lo, hi = ti.min(a, b, c), ti.max(a, b, c)
    point = ti.min(hi, ti.max(lo, point))
    return ti.Struct(point=point, weights=weights, distance_squared=(p - point).norm_sqr())


@ti.kernel
def evaluate(src: ti.types.ndarray(ti.math.vec3, 2), out: ti.types.ndarray(ti.f32, 2), mode: ti.template()):
    for i in range(src.shape[0]):
        p = src[i, 3]
        for j in range(2):
            k = 4 * j
            q = variant(p, src[i, k], src[i, k + 1], src[i, k + 2], mode)
            out[i, j] = ti.sqrt(q.distance_squared)
            if j == 0:
                for u in ti.static(range(3)):
                    out[i, 2 + u], out[i, 5 + u] = q.point[u], q.weights[u]


@ti.kernel
def contract(x: ti.f32, y: ti.f32, z: ti.f32) -> ti.f32:
    return x * y - z


def metrics(data, rows):
    tri, p = data[:, :3], data[:, 3]
    d, x, w = reference(tri, p)
    d1, _, _ = reference(data[:, 4:], p)
    assert (d < RADIUS).all() and (d1 == 2**-17).all()
    reports = {}
    for order, row in zip(ORDERS, rows.astype(np.float64).reshape(6, -1, 8)):
        weights = row[:, 5:8][:, np.argsort(order)]
        reconstructed = np.einsum("ni,nij->nj", weights, tri)
        reports["".join("ABC"[i] for i in order)] = dict(
            wrong=int((row[:, 0] > row[:, 1]).sum()),
            miss=int((row[:, :2].min(1) > RADIUS).sum()),
            distance=float(abs(d - row[:, 0]).max()),
            distance1=float(abs(d1 - row[:, 1]).max()),
            point=float(np.linalg.norm(row[:, 2:5] - x, axis=1).max()),
            weight=float(abs(weights - w).max()),
            attribute=float(abs(weights[:, 1] - w[:, 1]).max()),
            reconstruction=float(np.linalg.norm(reconstructed - row[:, 2:5], axis=1).max()),
        )
    return reports


def batch(data):
    stack = np.concatenate([data[:, [*order, 3, 4, 5, 6]] for order in ORDERS])
    a = ti.Vector.ndarray(3, ti.f32, shape=stack.shape[:2])
    a.from_numpy(stack)
    return a, ti.ndarray(ti.f32, shape=(len(stack), 8))


def timing(data):
    reports = {}
    regular = data.copy()
    regular[:, :3] = np.eye(3, dtype=np.float32)
    for case, host in (("ordinary", regular), ("pair", data)):
        src, out = batch(host)
        samples = {k: [] for k in NAMES}
        rng = np.random.default_rng(17)
        for _ in range(25):
            for mode in rng.permutation(4).tolist():
                start = time.perf_counter_ns()
                for _ in range(8):
                    evaluate(src, out, mode)
                ti.sync()
                samples[NAMES[mode]].append((time.perf_counter_ns() - start) / 8000)
        reports[case] = {k: float(np.median(v)) for k, v in samples.items()}
    return reports


def run(arch, fast):
    ti.init(arch=arch, fast_math=fast, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    data = family()
    a, out = batch(data)
    info = dict(contract=contract(1 + 2**-13, 1 - 2**-13, 1.0))
    for mode, name in enumerate(NAMES):
        evaluate(a, out, mode)
        r = metrics(data, out.to_numpy())
        info[name] = r
        print(
            arch,
            fast,
            info["contract"],
            name,
            r["ABC"]["wrong"],
            r["ABC"]["miss"],
            *[max(row[k] for row in r.values()) for k in ("wrong", "miss", "distance", "weight", "reconstruction")],
            flush=True,
        )
    if fast:
        info["batch_us"] = timing(data)
    ti.reset()
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = {}
    for target in ("cpu", "cuda", "vulkan"):
        for fast in (True, False):
            results[target + str(fast)] = run(getattr(ti, target), fast)
            args.output.write_text(json.dumps(results, indent=2) + "\n")
