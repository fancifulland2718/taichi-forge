"""Offline support proof vs requery on a folding patch with dyadic samples."""

import argparse
import json
import tracemalloc

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._differential.sliding import OK, contact_frame, contact_jvp, contact_vjp
from taichi_forge.geometry._differential.support_motion import Packet, SupportMotion, linearize, packet, support_jvp, support_vjp
from taichi_forge.geometry._material.world_surface import WorldSurface

from benchmarks.geometry_chain import once, timed
from benchmarks.geometry_ray_precision import identity


def fold(n):
    j, i = np.mgrid[-n : n + 1, 0 : n + 1]
    x = np.column_stack([i.ravel(), j.ravel(), -abs(j.ravel())]).astype("f")
    k = np.arange(i.size).reshape(i.shape)[:-1, :-1].ravel()
    a, b, c = k + 1, k + n + 1, k + n + 2
    f = np.column_stack([k, a, c, k, c, b]).reshape(-1, 3)
    v = np.zeros_like(x)
    v[:, 0] = x[:, 0] / 8
    return x, v, f


@ti.data_oriented
class Replay:
    def __init__(self, n):
        self.x, self.v, f = fold(n)
        self.p = np.array([0.5, 0.0, 1.0], "f")
        self.mesh = ti.Mesh(self.x, f)
        self.n = len(self.x)
        x, v, out = [ti.Vector.field(3, ti.f32, self.n) for _ in range(3)]
        v.from_numpy(self.v)
        self.view = WorldSurface(self.mesh.faces, 1, x, v, out, precise=True)
        self.motion = SupportMotion.from_world(self.view)
        self.rec = Packet.field(shape=())
        self.result = ti.Vector.field(4, ti.f32, shape=())
        self.version = 0

    @ti.kernel
    def consume(self, p: ti.math.vec3, dp: ti.math.vec3, baseline: ti.template()):
        stamp = ti.Vector([0, self.view.version[0], self.view.version[0], 0])
        z = ti.math.vec3(0.0)
        if ti.static(baseline):
            hit = self.view.sphere(0, p, 0.5)
            ids = self.mesh.faces.indices(hit.index)
            a, b, c = self.view._triangle(0, hit.index)
            h = contact_frame(
                a,
                b,
                c,
                hit.weights,
                hit.point - p,
                stamp,
                self.view.current(hit) and hit.shared == 0 and hit.ambiguous == 0,
            )
            dx = ti.Matrix.rows([self.view.v[ids[i]] for i in ti.static(range(3))])
            j = contact_jvp(h, stamp, dx, dp, 0.0)
            g = contact_vjp(h, stamp, z, z, z, 1.0)
            self.result[None] = ti.Vector(
                [
                    hit.gap,
                    j.gap,
                    ti.cast(h.status == OK, ti.f32),
                    ti.cast(hit.face, ti.f32),
                ]
            )
            for i in ti.static(range(3)):
                self.view.out[ids[i]] += ti.Vector(
                    [g.x[i, k] for k in ti.static(range(3))]
                )
        else:
            r = self.rec[None]
            m = linearize(self.view, r, stamp)
            dx = ti.Matrix.rows([self.view.v[r.ids[i]] for i in ti.static(range(3))])
            j = support_jvp(m, stamp, dx, dp, 0.0)
            g = support_vjp(m, stamp, z, z, z, 1.0)
            self.result[None] = ti.Vector(
                [
                    r.residual.norm() - 0.5,
                    j.gap,
                    ti.cast(j.gap_ok, ti.f32),
                    ti.cast(r.source, ti.f32),
                ]
            )
            for i in ti.static(range(3)):
                self.view.out[r.ids[i]] += ti.Vector(
                    [g.x[i, k] for k in ti.static(range(3))]
                )

    def frame(self, dp, samples, route, check=False):
        motion = self.motion
        if route == "proof":
            proof = motion.trace(self.x, self.p, self.v, dp, 1, budget=15)
            if proof.status == "stable":
                motion = motion._subset(proof.rows)
        results = []
        for k in range(1, samples + 1):
            # These dyadic poses are exactly on the certified real line.
            # Arbitrarily rounded samples need another check.
            t = k / samples
            x = self.x + t * self.v
            p = self.p + t * dp
            self.view.x.from_numpy(x)
            self.view.update_all()
            self.version += 1
            self.view.out.fill(0.0)
            if route != "reject":
                hit = motion.resolve(x, p, (0, self.version, self.version, 0))
                self.rec[None] = packet(hit)
            self.consume(p, dp, route == "reject")
            result = np.array(self.result[None])
            if check:
                results.append(np.r_[result, self.view.out.to_numpy().ravel()])
        return np.array(results) if check else result

    def compare(self, dp, n, reps):
        routes = ("reject", "full", "proof")
        old, full, proof = [self.frame(dp, n, k, True) for k in routes]
        np.testing.assert_array_equal(full, proof)
        np.testing.assert_allclose(old[:, 0], full[:, 0], atol=1.0e-6)
        assert full[:, 2].all()
        cert = self.motion.trace(self.x, self.p, self.v, dp, 1, budget=15)
        tracemalloc.start()
        self.frame(dp, n, "proof")
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        times = timed(reps, **{k: lambda key=k: self.frame(dp, n, key) for k in routes})
        return dict(
            samples=n,
            declined=int(n - old[:, 2].sum()),
            status=cert.status,
            candidates=cert.candidates,
            local=len(cert.rows),
            peak=peak,
            **times,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=["cpu", "cuda", "vulkan"])
    parser.add_argument("--reps", type=int, default=16)
    args = parser.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, enable_fallback=False, fast_math=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    for n in (1, 8):
        run, build = once(lambda: Replay(n))
        stable = np.array([0.0, 0.25, 0.0], "f")
        cross = np.array([0.0, 1.5, 0.0], "f")
        first = [
            once(lambda: run.frame(stable, 1, route))[1]
            for route in ("reject", "full", "proof")
        ]
        rows = [
            run.compare(d, samples, args.reps)
            for d in (stable, cross)
            for samples in (1, 8)
        ]
        print(
            json.dumps(
                dict(
                    faces=4 * n * n, build=build, first=first, reps=args.reps, rows=rows
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
