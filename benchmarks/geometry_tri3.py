"""Compare hand expansion, reference preparation per frame, and fixed Tri3 reuse."""

import argparse
import json

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry import principal_stretches
from taichi_forge.geometry.experimental import Tri3

from benchmarks.geometry_chain import once, timed
from benchmarks.geometry_ray_precision import identity


def cylinder(n):
    # Nonuniform angular samples prevent exact cancellation on a regular ring.
    theta = 2 * np.pi * np.arange(n) / n
    theta += 0.25 * np.sin(theta)
    k = n // 4
    z, t = np.meshgrid(np.linspace(-1, 1, k + 1), theta, indexing="ij")
    p = np.column_stack((np.cos(t.ravel()), np.sin(t.ravel()), z.ravel())).astype("f")
    i = np.arange(n * k, dtype="i")
    j = i // n * n + (i + 1) % n
    e = np.column_stack((i, j, j + n, i, j + n, i + n)).reshape(-1, 3)
    return p, e


def curvature(p, e, n):
    mesh = ti.Mesh(p, e)
    view = Tri3(mesh.faces, mesh.positions, mesh.positions)
    k = ti.Vector.field(3, ti.f32, shape=len(p))
    units = ti.field(ti.f32, shape=len(e))
    mask = ti.field(ti.i32, shape=len(e))
    units.fill(1.0)
    mask.fill(1)
    view.project(units, mask, "current")

    @ti.kernel
    def stiffness():
        for i in range(view.m):
            view.add_transpose(i, view.jacobian(i, mesh.positions), k)

    stiffness()
    lap = -k.to_numpy().astype(float) / view.mass.to_numpy()[:, None]
    target = -p.astype(float)
    target[:, 2] = 0
    inner = lap[n:-n]
    expected = target[n:-n]
    norm = np.linalg.norm(inner, axis=1)
    return dict(
        n=n,
        rms=float(np.sqrt(np.mean(np.sum((inner - expected) ** 2, axis=1)))),
        norm=float(np.max(abs(norm - 1))),
        angle=float(np.max(np.linalg.norm(np.cross(inner, expected), axis=1) / norm)),
        min_dot=float(np.min((inner * expected).sum(1))),
        boundary=float(np.max(abs(lap[:n, 2]))),
    )


def profile(p, e, x, scalar, reps):
    (mesh, mesh_ms) = once(lambda: ti.Mesh(p, e))
    surf = mesh.faces
    m, n = len(e), len(p)
    (a, init) = once(lambda: Tri3(surf, mesh.positions, x))
    u = ti.field(ti.f32, shape=n)
    u.from_numpy((p @ np.array([0.3, -0.5, 0.7], "f")).astype("f"))
    values = ti.field(ti.f32, shape=m)
    mask = ti.field(ti.i32, shape=m)
    values.from_numpy(np.asarray(scalar, "f"))
    mask.fill(1)
    g = ti.Vector.field(3, ti.f32, shape=m)
    z = ti.field(ti.f32, shape=n)
    flux = ti.Vector.field(3, ti.f32, shape=m)
    flux.from_numpy(np.random.default_rng(36).normal(size=(m, 3)).astype("f"))

    @ti.kernel
    def apply():
        for j in range(n):
            z[j] = 0.0
        for i in range(m):
            g[i] = a.gradient(i, u)
            a.add_transpose(i, flux[i], z)

    @ti.kernel
    def hand():
        # Specialized fused baseline for the valid faces in the timing sets.
        # It also writes F and stretches, but keeps no reusable shape table.
        for j in range(n):
            z[j], a.mass[j], a.value[j] = 0.0, 0.0, 0.0
            a.out[j] = ti.math.vec3(0.0)
        for i in range(m):
            ids = surf.indices(i)
            d0 = mesh.positions[ids.y] - mesh.positions[ids.x]
            d1 = mesh.positions[ids.z] - mesh.positions[ids.x]
            t = d0.normalized()
            bit = d0.cross(d1).normalized().cross(t)
            b = x[ids.y] - x[ids.x]
            c = x[ids.z] - x[ids.x]
            first = b / d0.norm()
            second = (c - first * d1.dot(t)) / d1.dot(bit)
            deformation = ti.Matrix.cols([first, second])
            a.F[i] = deformation
            stretches = principal_stretches(deformation)
            a.stretch[i] = ti.Vector([stretches.maximum, stretches.minimum])
            raw = b.cross(c)
            twice = raw.norm()
            normal = raw / twice
            gb, gc = c.cross(normal) / twice, normal.cross(b) / twice
            g[i] = (u[ids.y] - u[ids.x]) * gb + (u[ids.z] - u[ids.x]) * gc
            q = 0.5 * twice * flux[i]
            z[ids.x] -= q.dot(gb + gc)
            z[ids.y] += q.dot(gb)
            z[ids.z] += q.dot(gc)
            for j in ti.static(range(3)):
                a.out[ids[j]] += 0.5 * raw
                if mask[i]:
                    a.value[ids[j]] += values[i]
                    a.mass[ids[j]] += 1.0
        for j in range(n):
            if a.mass[j] > 0:
                a.value[j] /= a.mass[j]
            if a.out[j].norm_sqr() > 0:
                a.out[j] = a.out[j].normalized()

    def reuse():
        a.update(x)
        apply()
        a.project(values, mask)

    def rebuild():
        a.rebase(mesh.positions, x)
        apply()
        a.project(values, mask)

    def read():
        return [f.to_numpy() for f in (a.F, a.stretch, g, z, a.value, a.out)]

    ops = dict(hand=hand, rebuild=rebuild, reuse=reuse)
    cold = {}
    errors = {}
    for name, fn in ops.items():
        cold[name] = once(fn)[1]
        result = read()
        if name == "hand":
            ref = result
        else:
            errors[name] = [float(np.max(abs(r - s))) for r, s in zip(result, ref)]
            for r, s in zip(result, ref):
                np.testing.assert_allclose(r, s, atol=5.0e-6, rtol=2.0e-6)

    def host(fn):
        def collect():
            fn()
            read()

        return collect

    return dict(
        m=m,
        n=n,
        mesh=mesh_ms,
        init=init,
        cold=cold,
        errors=errors,
        device=timed(reps, **ops),
        host=timed(reps, **{k: host(f) for k, f in ops.items()}),
        parts=timed(
            reps,
            update=lambda: a.update(x),
            apply=apply,
            project=lambda: a.project(values, mask),
            read=read,
            idle=ti.sync,
        ),
    )


def main(arch, reps):
    ti.init(arch=arch, enable_fallback=False, fast_math=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch), reps)
    for n in (16, 32, 64, 128, 256):
        p, e = cylinder(n)
        print(json.dumps(curvature(p, e, n)), flush=True)
        if n >= 64:
            x = ti.Vector.field(3, ti.f32, shape=len(p))
            x.from_numpy(p * np.array([1.05, 0.97, 1.03], "f"))
            print(json.dumps(profile(p, e, x, np.sin(np.arange(len(e))), reps)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=["cpu", "cuda", "vulkan"])
    parser.add_argument("--reps", type=int, default=24)
    args = parser.parse_args()
    main(getattr(ti, args.arch), args.reps)
