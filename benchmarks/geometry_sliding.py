"""Conditional sliding derivatives, measured separately from value selection."""

import argparse
import json

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._sliding import (
    OK,
    contact_frame,
    contact_jvp,
    contact_vjp,
    ray_frame,
    ray_jvp,
    ray_vjp,
)

from benchmarks.geometry_chain import once, timed
from benchmarks.geometry_ray_precision import identity

# One slot per paired query. A compact hit, not a cached Jacobian.
_Record = ti.types.struct(
    i=ti.i32,
    j=ti.i32,
    w=ti.math.vec3,
    u=ti.math.vec3,
    r=ti.math.vec3,
    t=ti.f32,
    stamp=ti.math.ivec4,
)


@ti.data_oriented
class Batch:
    """Interior paired probes on a known patch. No value-path fallback for misses."""

    def __init__(self, x, faces, p, o, d, radius, count):
        self.mesh = ti.Mesh(x, faces)
        self.s = self.mesh.faces
        self.x = self.mesh.positions
        self.count = count
        self.p = ti.Vector.field(3, ti.f32, count)
        self.o = ti.Vector.field(3, ti.f32, count)
        self.d = ti.Vector.field(3, ti.f32, count)
        for dst, src in zip((self.p, self.o, self.d), (p, o, d)):
            dst.from_numpy(np.broadcast_to(src, (count, 3)).astype("f").copy())
        self.radius = radius
        self.base = ti.Vector.field(3, ti.f32, len(x))
        self.base.from_numpy(x)
        self.primal = ti.Vector.field(4, ti.f32, count)
        self.forward = ti.Vector.field(2, ti.f32, (count, 8))
        self.grad = ti.Vector.field(3, ti.f32, (8, len(x)))
        self.bad = ti.field(ti.i32, count)
        self.epoch = ti.field(ti.i32, ())
        self.epoch[None] = 0

    @ti.kernel
    def update(self):
        self.epoch[None] += 1
        for i in self.base:
            self.x[i] = self.base[i] + ti.Vector(
                [0.0, 0.0, 1.0e-6 * (self.epoch[None] % 2)]
            )

    @ti.func
    def tag(self, i):
        return ti.Vector([0, self.epoch[None], i, 0])

    @ti.func
    def select(self, i):
        k = self.s.closest_point(self.p[i], self.x)
        t = self.s.ray_cast(self.o[i], self.d[i], self.x, 0.0, 2.0)
        return _Record(
            i=k.index,
            j=t.index,
            w=k.weights,
            u=t.weights,
            r=k.point - self.p[i],
            t=t.t,
            stamp=self.tag(i),
        )

    @ti.func
    def consume(self, i, h, seeds, mode: ti.template()):
        self.primal[i] = ti.Vector([h.r.norm() - self.radius, h.t, h.w.y, h.u.y])
        self.bad[i] = ti.cast(h.i < 0 or h.j < 0, ti.i32)
        if ti.static(mode != 0):
            if h.i >= 0 and h.j >= 0:
                ids = self.s.indices(h.i)
                row = self.s.indices(h.j)
                k = contact_frame(
                    self.x[ids.x], self.x[ids.y], self.x[ids.z], h.w, h.r, h.stamp, True
                )
                t = ray_frame(
                    self.x[row.x],
                    self.x[row.y],
                    self.x[row.z],
                    h.u,
                    h.t,
                    self.d[i],
                    0.0,
                    2.0,
                    h.stamp,
                    True,
                )
                tag = self.tag(i)
                self.bad[i] = ti.cast(
                    k.status != OK or t.status != OK or (tag != h.stamp).any(), ti.i32
                )
                for j in range(seeds):
                    scale = (1.0 + j) / 8.0
                    axis = ti.Vector([0.3, -0.1, 0.7]) * scale
                    z = ti.math.vec3(0.0)
                    if ti.static(mode & 1):
                        # Displace the second corner of each selected face independently.
                        dx = ti.Matrix.rows([z, axis, z])
                        a = contact_jvp(k, tag, dx, z, 0.0)
                        b = ray_jvp(t, tag, dx, z, z)
                        self.forward[i, j] = ti.Vector(
                            [a.weights.y + a.gap, b.weights.y + b.t]
                        )
                    if ti.static(mode & 2):
                        seed = ti.Vector([0.0, scale, 0.0])
                        g = contact_vjp(k, tag, seed, z, z, scale)
                        r = ray_vjp(t, tag, seed, z, scale)
                        for l in ti.static(range(3)):
                            self.grad[j, ids[l]] += ti.Vector(
                                [g.x[l, m] for m in ti.static(range(3))]
                            )
                            self.grad[j, row[l]] += ti.Vector(
                                [r.x[l, m] for m in ti.static(range(3))]
                            )

    @ti.kernel
    def save(self):
        for i in range(self.count):
            self.cache[i] = self.select(i)

    @ti.kernel
    def run(self, seeds: ti.i32, cached: ti.template(), mode: ti.template()):
        for i in range(self.count):
            if ti.static(cached):
                self.consume(i, self.cache[i], seeds, mode)
            else:
                self.consume(i, self.select(i), seeds, mode)

    def full(self, seeds, route):
        self.update()
        if route:
            self.grad.fill(0.0)
        if route == 2:
            self.save()
        self.run(seeds, route == 2, 3 if route else 0)
        return self.primal[0][0] if not route else self.grad[0, 0][0]

    def measure(self, reps):
        self.cache, allocation = once(lambda: _Record.field(shape=self.count))
        first = [once(lambda: self.full(1, route))[1] for route in range(3)]
        result = dict(cache_alloc=allocation, first=first, hot=[])
        for n in [1, 8]:
            # Compare identical poses and all outputs outside the timing loop.
            self.save()
            self.run(n, False, 0)
            value = self.primal.to_numpy()

            def collect(cached):
                self.grad.fill(0.0)
                self.run(n, cached, 3)
                assert not self.bad.to_numpy().any()
                np.testing.assert_allclose(value, self.primal.to_numpy(), atol=1.0e-6)
                return self.forward.to_numpy()[:, :n], self.grad.to_numpy()[:n]

            f, g = collect(False)
            fc, gc = collect(True)
            np.testing.assert_allclose(f, fc, atol=2.0e-5)
            # Normalize the scatter residual by the number of contributions.
            diff = float(abs(g - gc).max() / self.count)
            assert diff < 1.0e-4

            def back():
                self.grad.fill(0.0)
                self.run(n, True, 2)

            parts = timed(
                reps,
                select=self.save,
                forward=lambda: self.run(n, True, 1),
                reverse=back,
            )
            full = timed(
                reps,
                value=lambda: self.full(n, 0),
                inline=lambda: self.full(n, 1),
                saved=lambda: self.full(n, 2),
            )
            result["hot"].append(dict(n=n, scatter_error=diff, **parts, **full))
        return result


def example(count):
    x = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0.2], [0, 1, 0.1]], "f")
    f = np.array([[0, 1, 2], [2, 3, 0]], "i")
    p = np.array([0.6, 0.25, 0.45]) + np.random.default_rng(38).uniform(
        -0.05, 0.05, (count, 3)
    )
    return x, f, p, p, [0.05, 0, -2.0], 0.1, count


def report(args, reps):
    batch, build = once(lambda: Batch(*args))
    print(
        json.dumps(
            dict(count=batch.count, build=build, reps=reps, **batch.measure(reps))
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    parser.add_argument("--reps", type=int, default=32)
    args = parser.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, enable_fallback=False, fast_math=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    for count in (1, 4096):
        report(example(count), args.reps)
