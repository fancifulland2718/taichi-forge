"""Use tiled projected edge distances for the policy's slack estimates, then certify on host."""

from time import perf_counter

import numpy as np
import taichi_forge as ti

from benchmarks.geometry_acd_fit import _scores, choose, fit_case, spans, workspace
from benchmarks.geometry_acd_sections import sleeve
from benchmarks.geometry_ray_precision import identity


@ti.kernel
def _tiles(
    triangles: ti.types.ndarray(dtype=ti.math.vec3, ndim=2),
    axes: ti.types.ndarray(dtype=ti.math.vec3, ndim=2),
    batch: ti.types.ndarray(dtype=ti.f32, ndim=2),
    count: ti.i32,
):
    for i, j in batch:
        o = axes[i, 0]
        d = axes[i, 1]
        best = ti.math.inf
        for f in range(j * 16, ti.min(count, (j + 1) * 16)):
            pos = True
            neg = True
            for k in ti.static(range(3)):
                p = (triangles[f, k] - o).cross(d)
                q = (triangles[f, (k + 1) % 3] - o).cross(d)
                h = q - p
                t = 0.0
                if h.dot(h) > 0:
                    t = ti.math.clamp(-p.dot(h) / h.dot(h), 0.0, 1.0)
                r = p + t * h
                best = ti.min(best, r.dot(r))
                s = p.cross(q).dot(d)
                pos = pos and s > 0.0
                neg = neg and s < 0.0
            if pos or neg:
                best = 0.0
        batch[i, j] = best


@ti.kernel
def _finish(batch: ti.types.ndarray(dtype=ti.f32, ndim=2), out: ti.types.ndarray(dtype=ti.f32, ndim=1)):
    for i in out:
        best = ti.math.inf
        for j in range(batch.shape[1]):
            best = ti.min(best, batch[i, j])
        out[i] = ti.sqrt(best)


class Batch:
    def __init__(self, req, capacity):
        self.req = req
        sweeps = req.clear + req.stops
        self.n = len(sweeps)
        axes = np.array([[p.origin, p.direction] for p in sweeps], float)
        axes[:, 1] /= np.linalg.norm(axes[:, 1], axis=1)[:, None]
        self.radius = np.array([p.radius for p in sweeps])
        self.axes = ti.Vector.ndarray(3, ti.f32, shape=(self.n, 2))
        self.axes.from_numpy(axes.astype(np.float32))
        self.capacity = capacity
        self.host = np.zeros((capacity, 3, 3), np.float32)
        self.triangles = ti.Vector.ndarray(3, ti.f32, shape=(capacity, 3))
        m = (capacity + 15) // 16
        self.batch = ti.ndarray(ti.f32, shape=(self.n, m))
        self.out = ti.ndarray(ti.f32, shape=self.n)
        self.bytes = 4 * (self.n * (m + 7) + 9 * capacity)

    def measure(self, tri):
        n = len(tri)
        if not 0 < n <= self.capacity:
            raise ValueError("triangle capacity")
        start = perf_counter()
        self.host[:n] = tri
        self.triangles.from_numpy(self.host)
        ti.sync()
        t1 = perf_counter()
        _tiles(self.triangles, self.axes, self.batch, n)
        _finish(self.batch, self.out)
        ti.sync()
        t2 = perf_counter()
        v = self.out.to_numpy() - self.radius
        k = len(self.req.clear)
        return (v[:k], -v[k:]), 1.0e3 * np.diff([start, t1, t2, perf_counter()])

    def __call__(self, tri, req):
        if req != self.req:
            raise ValueError("different constraints")
        return self.measure(tri)[0]


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("arch", choices=["cpu", "cuda", "vulkan"])
    ap.add_argument("--repeat", type=int, default=30)
    args = ap.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    spec = fit_case()
    batch = Batch(spec, 1024)
    b = workspace(*sleeve())
    ref = choose(b, spec, 32)
    tri = spans(ref.result)
    expected = _scores(tri, spec)
    actual, cold = batch.measure(tri)
    err = np.max(abs(np.hstack(expected) - np.hstack(actual)))
    times = [batch.measure(tri)[1] for _ in range(args.repeat)]
    host = []
    for _ in range(args.repeat):
        start = perf_counter()
        _scores(tri, spec)
        host.append(1e3 * (perf_counter() - start))
    print(
        len(tri),
        batch.n,
        batch.bytes,
        "max um",
        err * 1e6,
        "cold",
        cold,
        "p50/99",
        np.percentile(times, [50, 99], axis=0),
        "host ms",
        np.percentile(host, [50, 99]),
    )
    assert err < 5.0e-8
    # Warm, alternate complete decisions, including a fresh shell and exact checks.
    end = [[], []]
    for i in range(6):
        for k in (i % 2, 1 - i % 2):
            start = perf_counter()
            got = choose(workspace(*sleeve()), spec, 32, score=(batch if k else _scores))
            end[k].append((perf_counter() - start) * 1e3)
            assert got.status == "accepted"
            assert [p.vertices.tobytes() for p in got.result.pieces] == [
                p.vertices.tobytes() for p in ref.result.pieces
            ]
    print("host/device full build ms", np.percentile(end, [50, 99], axis=1))


if __name__ == "__main__":
    main()
