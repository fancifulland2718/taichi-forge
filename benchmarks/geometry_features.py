"""Independent f64 feature checks. Run one device per process."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import taichi_forge as ti
from benchmarks.geometry_ray_precision import identity

SIGNS = np.array(list(itertools.product((-1, 1), repeat=3)))
FACETS = np.array(list(itertools.combinations(range(24), 3))).T
EDGES = np.argwhere(((SIGNS[:, None] != SIGNS).sum(axis=2) == 1) & np.triu(np.ones((8, 8), bool)))


def segment_box(a, b, h):
    # Monotone derivative bisection, independent of the device's breakpoints.
    u = b - a
    left, r = 0.0, 1.0
    for _ in range(56):
        m = (left + r) / 2
        q = a + m * u
        if u @ (q - np.clip(q, -h, h)) < 0:
            left = m
        else:
            r = m
    p = a + r * u
    return np.linalg.norm(p - np.clip(p, -h, h))


def segments(a, b, c, d):
    u, v = b - a, d - c
    params = [np.linalg.lstsq(np.stack((u, -v), axis=1), c - a, rcond=None)[0]]
    for t in (0.0, 1.0):
        params.extend(
            [
                [t, np.clip((a + t * u - c) @ v / (v @ v or 1.0), 0, 1)],
                [np.clip((c + t * v - a) @ u / (u @ u or 1.0), 0, 1), t],
            ]
        )
    return min(np.linalg.norm(a + t * u - c - s * v) for t, s in params if 0 <= t <= 1 and 0 <= s <= 1)


def triangle_gap(tri, h):
    # Supporting planes of the hull of all 24 differences. For exterior
    # points instead enumerate vertex, edge and projected face distances.
    box = SIGNS * h
    points = (tri[:, None] - box).reshape(-1, 3)
    a, b, c = points[FACETS]
    n = np.cross(b - a, c - a)
    size = np.linalg.norm(n, axis=1)
    mask = size > 1e-13 * np.max(np.abs(points)) ** 2
    a, n = a[mask], n[mask] / size[mask, None]
    n[(n * (a - points.mean(0))).sum(1) < 0] *= -1
    z = (a * n).sum(1)
    gap = -z[(points @ n.T).max(0) <= z + 1e-12 * np.max(np.abs(points))].min()
    if gap <= 0:
        return gap
    values = [np.linalg.norm(p - np.clip(p, -h, h)) for p in tri]
    for p in box:
        u, v = np.linalg.lstsq((tri[1:] - tri[0]).T, p - tri[0], rcond=None)[0]
        if min(u, v, 1 - u - v) >= 0:
            values.append(np.linalg.norm(np.array([1 - u - v, u, v]) @ tri - p))
    for i, j in EDGES:
        for k in range(3):
            values.append(segments(box[i], box[j], tri[k], tri[k - 1]))
    return min(values)


def check(seed, n):
    rng = np.random.default_rng(seed)
    raw = rng.uniform(-1, 1, (n, 5, 3))
    raw[:, 4] = rng.uniform(0.03, 0.6, (n, 3))
    raw[::3, 4, 2] = 0.001
    raw[::7, 1] = raw[::7, 0]
    raw[::11, 3] = raw[::11, 2] + raw[::11, 1] - raw[::11, 0]
    # Quantize in world coordinates before subtracting the common offset.
    scale = np.resize([1e-3, 1.0, 1e3], n)[:, None, None]
    center = np.zeros((n, 1, 3))
    center[::5] = np.array([8192.0, -2048.0, 4096.0]) * scale[::5]
    raw *= scale
    raw[:, :4] = (raw[:, :4] + center).astype("f") - center.astype("f")
    rows = raw.astype("f")
    out = np.empty((n, 21), np.float32)

    @ti.kernel
    def run(x: ti.types.ndarray(ti.math.vec3, 2), y: ti.types.ndarray(ti.f32, 2)):
        for i in range(x.shape[0]):
            a, b, c, d, h = x[i, 0], x[i, 1], x[i, 2], x[i, 3], x[i, 4]
            pair = ti.geometry.closest_segments(a, b, c, d)
            slab = ti.geometry.closest_segment_box(a, b, h)
            box = ti.geometry.triangle_box(a, b, c, h)
            y[i, 0] = ti.sqrt(pair.distance_squared)
            y[i, 1], y[i, 2] = pair.s, pair.t
            y[i, 3], y[i, 4] = ti.sqrt(slab.distance_squared), slab.t
            y[i, 5], y[i, 6] = box.gap, ti.cast(box.valid, ti.f32)
            for j in ti.static(range(3)):
                y[i, 7 + j] = box.weights[j]
                y[i, 10 + j] = box.normal[j]
                y[i, 13 + j] = box.first[j]
                y[i, 16 + j] = box.second[j]
            rev = ti.geometry.closest_segments(d, c, b, a)
            y[i, 19] = ti.sqrt(rev.distance_squared)
            y[i, 20] = ti.geometry.triangle_sphere(a, b, c, h.x).gap

    run(rows, out)
    assert np.isfinite(out).all()
    worst = {}
    counts = dict(overlap=0, separated=0, ambiguous=0, invalid=0, wrong_sign=0)
    from benchmarks.geometry_contact_precision import reference

    for i, (inputs, y) in enumerate(zip(rows.astype(float), out.astype(float))):
        a, b, c, d, h = inputs
        tri = inputs[:3]
        L = max(abs(tri).max(), h.max())
        Ls = max(abs((a + b) / 2).max(), h.max(), np.linalg.norm(b - a) / 2, 1e-6)
        ref = triangle_gap(tri, h)
        pair = segments(a, b, c, d)
        counts["invalid"] += int(not y[6])
        counts["wrong_sign"] += int(abs(ref) > 8e-6 * L and ref * y[5] <= 0)
        counts["ambiguous" if abs(ref) <= 8e-6 * L else ("overlap" if ref < 0 else "separated")] += 1
        w, normal, q, p = y[7:10], y[10:13], y[13:16], y[16:19]
        errors = dict(
            pair=max(
                abs(y[0] - pair), abs(y[19] - pair), abs(y[0] - np.linalg.norm(a + y[1] * (b - a) - c - y[2] * (d - c)))
            )
            / abs(inputs).max(),
            segment_box=abs(y[3] - segment_box(a, b, h)) / Ls,
            triangle_box=abs(y[5] - ref) / L,
            weights=max(abs(w.sum() - 1), -w.min()),
            unit=abs(np.linalg.norm(normal) - 1),
            reconstruction=abs(w @ tri - q).max() / L,
            surface=abs((abs(p) - h).max()) / L,
            translation=abs(q - y[5] * normal - p).max() / L,
            sphere=abs(y[20] - (float(reference(np.zeros(3), tri)[0]) ** 0.5 - h[0])) / L,
        )
        assert all(0 <= y[k] <= 1 for k in (1, 2, 4))
        for k, v in errors.items():
            if k not in worst or v > worst[k]["error"]:
                worst[k] = dict(error=float(v), row=i, inputs=inputs.tolist(), output=y.tolist())
    return dict(n=n, counts=counts, worst=worst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=["cpu", "cuda", "vulkan"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, default=144)
    args = parser.parse_args()
    data = {}
    for fast in (True, False):
        arch = getattr(ti, args.arch)
        ti.init(arch=arch, enable_fallback=False, fast_math=fast, offline_cache=False)
        assert ti.cfg.arch == arch
        for seed in (25177, 834711):
            record = check(seed, args.n)
            record["device"] = identity(arch)
            print(
                fast, seed, record["counts"], {k: round(v["error"], 9) for k, v in record["worst"].items()}, flush=True
            )
            data[f"{fast}/{seed}"] = record
            args.output.write_text(json.dumps(data, indent=1))
        ti.reset()
    for record in data.values():
        assert not (record["counts"]["wrong_sign"] or record["counts"]["invalid"])
        for k, case in record["worst"].items():
            limit = (
                3e-5
                if k == "segment_box"
                else (8e-6 if k in ("triangle_box", "translation", "surface", "sphere") else 1e-5)
            )
            assert case["error"] <= limit, (k, case)
