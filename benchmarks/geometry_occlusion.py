"""Opaque layered segments. Time release kernels and count visits separately."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._queries.triangle import _ray_hit as _geo_ray_hit


def measure(n=128, count=4096, frames=51):
    x = ti.Vector.field(3, ti.f32, shape=n * 3)
    cells = np.arange(n * 3).reshape(n, 3)
    s = ti.Mesh(x, cells).faces
    tree = s.build_bvh(x)
    out = ti.field(ti.i32, shape=count)
    o, d = ti.math.vec3(0.75, 0.75, 2.0), ti.math.vec3(0.0, 0.0, -2.0)

    @ti.kernel
    def batch(accel: ti.template(), any_hit: ti.template(), hi: ti.f32):
        for i in range(count):
            if ti.static(any_hit):
                out[i] = ti.cast(accel.occluded(o, d, x, 0.0, hi), ti.i32)
            else:
                out[i] = ti.cast(accel.ray_cast(o, d, x, 0.0, hi).index >= 0, ti.i32)

    @ti.kernel
    def visits(any_hit: ti.template(), hi: ti.f32) -> ti.math.ivec2:
        _, nodes, leaves = tree._walk(o, x, _geo_ray_hit(hi), True, d, 0.0, any_hit, True)
        return ti.math.ivec2(nodes, leaves)

    rows = {}
    for case in ("clear", "first", "deep", "short", "overlap"):
        tri = np.tile(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float32), (n, 1, 1))
        tri[:, :, 2] = np.linspace(1, 0.25, n)[:, None]
        if case == "overlap":
            tri[:, :, 2] = 1.0
            tri[:, :, :2] *= 2
        elif case != "clear":
            tri[-1 if case == "deep" else 0, :, :2] *= 2
        x.from_numpy(tri.reshape(-1, 3))
        tree.refit(x)
        hi = 0.25 if case == "short" else 1.0
        a, b, c = tri.astype(float).transpose(1, 0, 2)
        matrices = np.stack((b - a, c - a, np.tile([0.0, 0.0, 2.0], (n, 1))), axis=-1)
        u, v, t = np.linalg.solve(matrices, (np.array([0.75, 0.75, 2.0]) - a)[..., None])[..., 0].T
        expect = bool(np.any((u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= hi)))
        rows[case] = dict(blocked=expect)
        for any_hit in (False, True):
            for accel in (s, tree):
                batch(accel, any_hit, hi)
                np.testing.assert_array_equal(out.to_numpy(), int(expect))
            nodes, leaves = visits(any_hit, hi).to_numpy()
            times = []
            for _ in range(frames):
                start = time.perf_counter_ns()
                batch(tree, any_hit, hi)
                ti.sync()
                times.append((time.perf_counter_ns() - start) * 1e-6)
            rows[case]["any" if any_hit else "nearest"] = dict(
                nodes=int(nodes), leaves=int(leaves), ms=float(np.median(times))
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    data = {}
    for arch in ("cpu", "cuda", "vulkan"):
        ti.init(arch=getattr(ti, arch), enable_fallback=False, offline_cache=False)
        assert ti.cfg.arch == getattr(ti, arch)
        data[arch] = measure()
        print(arch, data[arch], flush=True)
        args.output.write_text(json.dumps(data, indent=2) + "\n")
        ti.reset()
