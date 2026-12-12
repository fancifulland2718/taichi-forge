"""Synthetic local shape probes. One architecture per process, actual f32 inputs."""

import argparse
import json
from pathlib import Path
import numpy as np
import taichi_forge as ti
from benchmarks.geometry_ray_precision import identity


def implicit(k, p, h):
    # Four Euclidean references from radial sections / closest faces.
    rho = np.linalg.norm(p[:2])
    z = abs(p[2])
    if k == 0:
        return np.linalg.norm(p) - h[0]
    if k == 1:
        if (abs(p) <= h).all():
            return -min(h - abs(p))
        return np.linalg.norm(p - np.clip(p, -h, h))
    if k == 2:
        return np.hypot(rho, max(0, z - h[2])) - h[0]
    if k == 3:
        x, y = rho - h[0], z - h[2]
        return min(max(x, y), 0.0) + np.hypot(max(x, 0.0), max(y, 0.0))
    return np.linalg.norm(p / h) - 1.0


def reference(k, o, d, h, lo, hi):
    # Enumerate individual planes or polynomial roots in binary64.
    roots = []
    if k == 1:
        for j in np.flatnonzero(d):
            for s in (-1, 1):
                t = (s * h[j] - o[j]) / d[j]
                if all(abs((o + t * d)[i]) <= h[i] for i in range(3) if i != j):
                    roots.append(t)
    else:
        terms = [(o, d, h[0], 0)]
        if k == 4:
            terms = [(o / h, d / h, 1.0, 0)]
        if k in (2, 3):
            terms = [(o[:2], d[:2], h[0], 0)]
            for s in (-1, 1):
                if k == 2:
                    terms.append((o - [0, 0, s * h[2]], d, h[0], s))
                elif d[2]:
                    t = (s * h[2] - o[2]) / d[2]
                    if np.linalg.norm((o + t * d)[:2]) <= h[0]:
                        roots.append(t)
        for u, v, r, sign in terms:
            if v @ v:
                for t in np.roots([v @ v, 2 * u @ v, u @ u - r * r]):
                    if not np.isreal(t):
                        continue
                    t = float(t.real)
                    z = o[2] + t * d[2]
                    if k in (2, 3) and (sign * z < h[2] if sign else abs(z) > h[2]):
                        continue
                    roots.append(t)
    return min((t for t in roots if lo <= t <= hi), default=None)


def gradient(k, p, h):
    step = 1e-6 * max(h)
    g = np.array([(implicit(k, p + v, h) - implicit(k, p - v, h)) / (2 * step) for v in step * np.eye(3)])
    return g / np.linalg.norm(g)


@ti.kernel
def queries(x: ti.types.ndarray(ti.math.vec3, 2), y: ti.types.ndarray(ti.f32, 3)):
    for i in range(x.shape[0]):
        p, d, h = x[i, 0], x[i, 1], x[i, 2]
        lo, hi = x[i, 3].x, x[i, 3].y
        a = ti.geometry.surface_sphere(p, h.x)
        b = ti.geometry.surface_box(p, h)
        c = ti.geometry.surface_capsule(p, h.x, h.z)
        e = ti.geometry.surface_cylinder(p, h.x, h.z)
        for j in ti.static(range(4)):
            s = [a, b, c, e][j]
            y[i, j, 0] = s.distance
            for axis in ti.static(range(3)):
                y[i, j, 1 + axis], y[i, j, 4 + axis] = s.point[axis], s.normal[axis]
        f = ti.geometry.ray_sphere(p, d, h.x, lo, hi)
        g = ti.geometry.ray_box(p, d, h, lo, hi)
        m = ti.geometry.ray_capsule(p, d, h.x, h.z, lo, hi)
        n = ti.geometry.ray_cylinder(p, d, h.x, h.z, lo, hi)
        q = ti.geometry.ray_ellipsoid(p, d, h, lo, hi)
        for j in ti.static(range(5)):
            r = [f, g, m, n, q][j]
            y[i, j, 7], y[i, j, 8] = ti.cast(r.valid, ti.f32), r.t
            for axis in ti.static(range(3)):
                y[i, j, 9 + axis] = r.normal[axis]
        clip = ti.geometry.ray_aabb_interval(p, d, -h, h, lo, hi)
        y[i, 4, 0], y[i, 4, 1], y[i, 4, 2] = ti.cast(clip.valid, ti.f32), clip.t_min, clip.t_max


def run(seed, n):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, (n, 4, 3))
    # Quantized inputs span three orders either way with variable non-unit directions.
    x[:, 2] = rng.uniform(0.4, 1.4, (n, 3))
    x[::2, 1] = -x[::2, 0] + rng.normal(0, 0.35, (len(x[::2]), 3))
    x[::5, 1, 2] = 0
    x[:, 3, :2] = [0, 3]
    x[::4, 3, :2] = [-1, 1]
    x[1::4, 3, :2] = [0.1, 0.7]
    x[:, :3] *= np.resize([1e-3, 1.0, 1e3], n)[:, None, None]
    x = x.astype("f")
    y = np.zeros((n, 5, 12), np.float32)
    queries(x, y)
    worst = {}
    counts = dict(ordinary=0, sensitive=0, miss=0, false_positive=0, false_negative=0, invalid=0, clip_loss=0)

    def note(name, value):
        if name not in worst or value > worst[name]["error"]:
            worst[name] = dict(
                row=i,
                shape=k,
                error=float(value),
                inputs=x[i].tolist(),
                result=[float(a) if np.isfinite(a) else None for a in z],
            )

    for i, (o, d, h, interval) in enumerate(x.astype(float)):
        L = max(max(abs(o)), max(h))
        lo, hi = interval[:2]
        for k, z in enumerate(y[i].astype(float)):
            if k < 4:
                phi, p, normal = z[0], z[1:4], z[4:7]
                assert np.isfinite(z[:7]).all()
                note("distance", abs(implicit(k, o, h) - phi) / L)
                note("sdf_normal", max(abs(gradient(k, o, h) - normal)))
                note("witness", max(abs(implicit(k, p, h)), max(abs(o - p - phi * normal))) / L)
            t = reference(k, o, d, h, lo, hi)
            if t is None:
                counts["miss"] += 1
                counts["false_positive"] += int(z[7] != 0)
                continue
            if k == 1:
                v = y[i, 4]
                counts["clip_loss"] += int(not (v[0] and v[1] <= t <= v[2]))
            if not z[7]:
                counts["false_negative"] += 1
                continue
            if not (lo <= z[8] <= hi and np.isfinite(z[7:]).all()):
                counts["invalid"] += 1
                continue
            normal = gradient(k, o + t * d, h)
            kind = "sensitive" if abs(normal @ d) < 0.05 * np.linalg.norm(d) else "ordinary"
            counts[kind] += 1
            note(kind + "_depth", abs(t - z[8]) * np.linalg.norm(d) / L)
            note(kind + "_normal", max(abs(normal - z[9:12])))
            note(kind + "_residual", abs(implicit(k, o + z[8] * d, h)) / (1 if k == 4 else L))
    return dict(n=n, counts=counts, worst=worst)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arch", choices=["cpu", "cuda", "vulkan"])
    p.add_argument("output", type=Path)
    p.add_argument("--n", type=int, default=1024)
    args = p.parse_args()
    data = {}
    for fast in (True, False):
        arch = getattr(ti, args.arch)
        ti.init(arch=arch, enable_fallback=False, fast_math=fast, offline_cache=False)
        assert ti.cfg.arch == arch
        for seed in (31031, 962513):
            result = run(seed, args.n)
            result["device"] = identity(arch)
            data[f"{fast}/{seed}"] = result
            args.output.write_text(json.dumps(data, indent=1))
            print(
                fast, seed, result["counts"], {k: round(v["error"], 8) for k, v in result["worst"].items()}, flush=True
            )
        ti.reset()
    for row in data.values():
        assert not any(row["counts"][k] for k in ("false_positive", "false_negative", "invalid", "clip_loss"))
        for key, v in row["worst"].items():
            if not key.startswith("sensitive"):
                assert v["error"] <= 1e-5, (key, v)
