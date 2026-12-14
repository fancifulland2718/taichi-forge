"""Segment and tube costs from one published pose. Run as a module."""

import argparse
import json
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._paths.chain import ChainIndex, Chains
from taichi_forge.geometry._paths.tube import Tube

from benchmarks.geometry_ray_precision import identity


def once(f):
    ti.sync()
    start = perf_counter()
    result = f()
    ti.sync()
    return result, round(1000 * (perf_counter() - start), 5)


def timed(reps, **ops):
    samples = {k: [] for k in ops}
    order = list(ops)
    for j in range(-2, reps):
        for k in order:
            _, dt = once(ops[k])
            if j >= 0:
                samples[k].append(dt)
        order = order[1:] + order[:1]
    return {k: np.percentile(v, [50, 99]).round(5).tolist() for k, v in samples.items()}


def create(rest, x, v, scalar, r):
    n = len(x)
    p, s, f = [ti.Vector.field(3, ti.f32, shape=n) for _ in range(3)]
    a = ti.field(ti.f32, shape=n)
    for dst, src in zip((p, s, a), (x, v, scalar)):
        dst.from_numpy(np.asarray(src, "f"))
    e = np.column_stack((np.arange(n - 1), np.arange(1, n)))
    path = Chains(rest, e, [0, n - 1], [r], 1, p, s, f)
    path.update_all()
    return path, a


def display(path, a, m, reps, indexed=False):
    tube, cold = once(lambda: Tube(path, 0, 0, m, indexed=indexed))
    _, first = once(lambda: tube.update(1))
    assert tube.epoch[None] > 0
    # Target an interior point of the last side (UV seam) of one non-cap triangle.
    seg = (path.n - 1) // 2
    face = 2 * (seg * m + m - 1)
    xyz = tube.vertices.to_numpy().astype(float)
    tri = tube.surface.vertices.to_numpy()[face]
    p, q, r = xyz[tri]
    normal = np.cross(q - p, r - p)
    normal /= np.linalg.norm(normal)
    target = (p + q + r) / 3
    o = (target + 0.003 * normal).astype("f")
    d = (-normal).astype("f")

    @ti.kernel
    def pick(origin: ti.math.vec3, direction: ti.math.vec3) -> ti.types.vector(8, ti.f32):
        h = tube.pick(origin, direction, 0.0, 0.005, a)
        return ti.Vector(
            [
                ti.cast(h.face, ti.f32),
                ti.cast(h.sample.segment, ti.f32),
                h.sample.t,
                h.u,
                h.depth,
                h.sample.material,
                h.value,
                h.normal.norm(),
            ]
        )

    def cast():
        return pick(o, d)

    got, start = once(cast)
    s = path.arcs[0]
    value = a.to_numpy().astype(float)
    expected = np.array(
        [
            face,
            seg,
            1 / 3,
            1 - 1 / (3 * m),
            0.003,
            (2 * s[seg] + s[seg + 1]) / 3,
            (2 * value[seg] + value[seg + 1]) / 3,
            1,
        ]
    )
    error = abs(np.array(got) - expected)
    assert got[0] == face and got[1] == seg
    np.testing.assert_allclose(got, expected, atol=3e-5, rtol=3e-5)

    def generate():
        tube.update(0)

    def frame():
        generate()
        cast()

    costs = timed(reps, generate=generate, pick=cast, display=frame)
    return dict(m=m, indexed=indexed, cold=[cold, first, start], err=error.tolist(), **costs)


def transfer(path, centers, reps, indexed):
    tree, build = once(lambda: ChainIndex(path, 0, 0)) if indexed else (None, 0.0)
    count = len(centers)
    probes = ti.Vector.field(3, ti.f32, shape=count)
    probes.from_numpy(centers)
    result = ti.Vector.field(3, ti.f32, shape=count)

    @ti.func
    def find(point):
        if ti.static(indexed):
            return tree.sphere(point, 0.07)
        else:
            return path.sphere(0, 0, point, 0.07)

    @ti.kernel
    def query():
        for j in probes:
            h = find(probes[j])
            path.scatter_add(h.sample, h.normal)
            result[j] = ti.Vector([h.gap, ti.cast(h.sample.segment, ti.f32), h.sample.t])

    def run():
        path.out.fill(0)
        query()

    _, cold = once(run)
    got = result.to_numpy()
    # Independent exhaustive f64 projection using the same quantized inputs.
    p = path.x.to_numpy().astype(float)
    d = np.diff(p, axis=0)
    length2 = (d * d).sum(1)
    expected = np.zeros_like(p)
    errors = []
    for center, row in zip(centers, got):
        t = np.clip(((center - p[:-1]) * d).sum(1) / length2, 0, 1)
        delta = center - (p[:-1] + t[:, None] * d)
        dist = np.linalg.norm(delta, axis=1)
        i = dist.argmin()
        assert row[1] == i
        errors.append([abs(row[0] - (dist[i] - 0.088)), abs(row[2] - t[i])])
        expected[i : i + 2] += np.outer([1 - t[i], t[i]], delta[i] / dist[i])
    np.testing.assert_allclose(path.out.to_numpy(), expected, atol=2e-5)

    def refresh():
        path.update_all()
        if indexed:
            tree.refit()

    def frame():
        refresh()
        run()
        result.to_numpy()

    return dict(
        q=count,
        indexed=indexed,
        build=build,
        first=cold,
        err=np.max(errors, 0).tolist(),
        **timed(reps, update=refresh, query=run, read=result.to_numpy, frame=frame, idle=ti.sync),
    )


def compare(n, reps):
    x = np.linspace(0.0, 0.2 if n == 1 else n * 0.01, n + 1)
    p = np.stack((x, x * 0, x * 0), axis=1).astype("f")
    (path, a), cold = once(lambda: create(p, p, p, p[:, 0], 0.018))
    print(json.dumps(dict(n=n, build=cold)), flush=True)
    for count in (1, 1024):
        centers = np.zeros((count, 3), "f")
        centers[:, 0] = ((np.arange(count) % n) + 0.375) * x[-1] / n
        centers[:, 1] = np.where(np.arange(count) % 2, 0.09, 0.08)
        for indexed in (False, True):
            print(json.dumps(dict(n=n, **transfer(path, centers, reps, indexed))), flush=True)
    for m in (8, 16, 32):
        for indexed in (False, True):
            print(json.dumps(dict(n=n, **display(path, a, m, reps, indexed))), flush=True)


def sampling():
    for n in (1, 2, 3, 4, 8, 16, 32):
        # Sweep 1001 positions along the line, not just a midpoint that
        # becomes a node under even subdivision.
        x = np.linspace(-100.0, 100.0, 1001)
        dx = abs(x[:, None] - np.linspace(-100.0, 100.0, n + 1)).min(axis=1)
        g = np.hypot(dx, 80.0) - 88.0
        print("nodes", n, "middle", g[500], "max error", max(g) + 8, "missed", np.sum(g > 0))
    for m in (8, 16, 32):
        print("radial sagitta mm", m, 18 * (1 - np.cos(np.pi / m)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=["cpu", "cuda", "vulkan"])
    parser.add_argument("--reps", type=int, default=24)
    args = parser.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, enable_fallback=False, offline_cache=False, fast_math=False)
    assert ti.cfg.arch == arch
    print(identity(arch), args.reps)
    sampling()
    for n in (1, 1024):
        compare(n, args.reps)
