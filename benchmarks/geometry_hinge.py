"""Local signed angles and their position derivatives on a corrugated sheet."""

import argparse
import json

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry import hinge, hinge_jvp
from taichi_forge.geometry.experimental import shell

from benchmarks.geometry_chain import once, timed
from benchmarks.geometry_ray_precision import identity


def cloth(n):
    y, x = np.mgrid[: n + 1, : n + 1]
    z = 0.35 * np.sin(0.53 * x) + 0.1 * np.cos(0.31 * y)
    p = np.stack([x, y, z], axis=2).reshape(-1, 3).astype("f") / n
    a = (y * (n + 1) + x)[:-1, :-1].ravel()
    b, c, d = a + 1, a + n + 1, a + n + 2
    return p, np.column_stack([a, b, d, a, d, c]).reshape(-1, 3).astype("i")


@ti.func
def _hand(a, b, c, d, rest):
    # Fused comparison for the well-conditioned triangles in this benchmark.
    e = b - a
    l = e.norm()
    axis = e / l
    left = e.cross(c - a)
    right = (d - b).cross(e)
    raw, relative = 0.0, 0.0
    ok = 0
    x, y, z, w = ti.math.vec3(0.0), ti.math.vec3(0.0), ti.math.vec3(0.0), ti.math.vec3(0.0)
    if left.norm() > 2.0**-18 * ti.max(
        e.norm_sqr(), (c - a).norm_sqr(), (c - b).norm_sqr()
    ) and right.norm() > 2.0**-18 * ti.max(e.norm_sqr(), (d - a).norm_sqr(), (d - b).norm_sqr()):
        n = left.normalized()
        m = right.normalized()
        s, t = axis.dot(n.cross(m)), n.dot(m)
        raw = ti.atan2(s, t)
        relative = ti.atan2(s * ti.cos(rest) - t * ti.sin(rest), s * ti.sin(rest) + t * ti.cos(rest))
        ok = ti.cast(ti.abs(relative) < ti.math.pi - 1.0e-4, ti.i32)
        z = -l * left / left.norm_sqr()
        w = -l * right / right.norm_sqr()
        y = -((c - a).dot(e) * z + (d - a).dot(e) * w) / e.norm_sqr()
        x = -y - z - w
    return raw, relative, ok, x, y, z, w


@ti.func
def _cached_hinge(a, b, c, d, left, right, rest):
    # Benchmark only. Reuse the oriented face metrics prepared for this frame.
    raw, relative, sine, cosine = 0.0, 0.0, 0.0, 0.0
    g0, g1, g2, g3 = ti.math.vec3(0.0), ti.math.vec3(0.0), ti.math.vec3(0.0), ti.math.vec3(0.0)
    raw_ok, relative_ok = 0, 0
    if left.status == shell.OK and right.status == shell.OK:
        length = (b - a).norm()
        axis = (b - a) / length
        sine, cosine = axis.dot(left.normal.cross(right.normal)), left.normal.dot(right.normal)
        raw = ti.atan2(sine, cosine)
        relative = ti.atan2(sine * ti.cos(rest) - cosine * ti.sin(rest), cosine * ti.cos(rest) + sine * ti.sin(rest))
        raw_ok = ti.cast(ti.abs(raw) < ti.math.pi - 1.0e-4, ti.i32)
        relative_ok = ti.cast(ti.abs(relative) < ti.math.pi - 1.0e-4, ti.i32)
        g2 = -(0.5 * length / left.area) * left.normal
        g3 = -(0.5 * length / right.area) * right.normal
        g1 = -((c - a).dot(axis) * g2 + (d - a).dot(axis) * g3) / length
        g0 = -(g1 + g2 + g3)
    return ti.Struct(
        sine=sine, cosine=cosine, raw=raw, relative=relative, raw_ok=raw_ok, relative_ok=relative_ok,
        g0=g0, g1=g1, g2=g2, g3=g3,
    )


def profile(p, t, reps=24, amplitude=0.001):
    p = np.asarray(p, "f")
    n = len(p)
    (mesh, init) = once(lambda: ti.Mesh(p, t))
    (topo, build) = once(lambda: shell.HingeTable(mesh.faces))
    faces = len(t)
    h = topo.count
    assert h
    rng = np.random.default_rng(3701)
    x, base = mesh.positions, ti.Vector.field(3, ti.f32, shape=n)
    base.from_numpy(p)
    dx, out = [ti.Vector.field(3, ti.f32, shape=(8, n)) for _ in range(2)]
    dx.from_numpy((rng.normal(size=(8, n, 3)) / np.sqrt(n)).astype("f"))
    values = ti.Vector.field(3, ti.f32, shape=(8, h))
    seeds = ti.field(ti.f32, shape=(8, h))
    seeds.from_numpy((rng.uniform(-1.0, 1.0, size=(8, h)) / np.sqrt(n)).astype("f"))

    def allocate():
        rows = ti.Vector.field(2, ti.i32, shape=h)
        rows.from_numpy(np.ascontiguousarray(topo.rows, dtype=np.int32))
        return rows, ti.types.struct(area=ti.f32, normal=ti.math.vec3, status=ti.i32).field(shape=faces)

    (rows, metrics), cache_ms = once(allocate)

    @ti.kernel
    def update(scale: ti.f32):
        for j in x:
            x[j] = base[j] + scale * dx[0, j]

    @ti.kernel
    def prepare():
        for f in range(faces):
            i, j, k = mesh.faces.indices(f)
            m = shell.face(x[i], x[j], x[k])
            metrics.area[f] = m.area
            metrics.normal[f] = m.normal
            metrics.status[f] = m.status

    @ti.kernel
    def clear(num: ti.i32):
        for k, j in ti.ndrange(num, n):
            out[k, j] = ti.math.vec3(0.0)

    @ti.func
    def local(i, mode: ti.template()):
        a, b, c, d = topo.ids[i]
        if ti.static(mode == 1):
            return hinge(x[a], x[b], x[c], x[d], 0.17)
        else:
            j, l = rows[i]
            return _cached_hinge(x[a], x[b], x[c], x[d], metrics[j], metrics[l], 0.17)

    @ti.kernel
    def run(mode: ti.template(), forward: ti.template(), backward: ti.template(), num: ti.i32):
        for k, i in ti.ndrange(num, h):
            a, b, c, d = topo.ids[i]
            if ti.static(mode == 0):
                raw, rel, ok, g0, g1, g2, g3 = _hand(x[a], x[b], x[c], x[d], 0.17)
                if ti.static(forward):
                    rate = g0.dot(dx[k, a]) + g1.dot(dx[k, b]) + g2.dot(dx[k, c]) + g3.dot(dx[k, d])
                    values[k, i] = ti.Vector([raw, rel, ok * rate])
                if ti.static(backward):
                    for j in ti.static(range(4)):
                        out[k, topo.ids[i][j]] += ok * seeds[k, i] * [g0, g1, g2, g3][j]
            else:
                m = local(i, mode)
                if ti.static(forward):
                    r = hinge_jvp(m, dx[k, a], dx[k, b], dx[k, c], dx[k, d])
                    values[k, i] = ti.Vector([m.raw, m.relative, r.relative])
                if ti.static(backward):
                    # Independent destinations for each seed direction.
                    for j in ti.static(range(4)):
                        out[k, topo.ids[i][j]] += m.relative_ok * seeds[k, i] * [m.g0, m.g1, m.g2, m.g3][j]

    @ti.kernel
    def read() -> ti.math.vec2:
        return ti.Vector([values[0, 0].y, out[0, 0].x])

    def frame(mode, num):
        update(amplitude)
        clear(num)
        if mode == 2:
            prepare()
        run(mode, True, True, num)
        read()

    names = ("hand", "inline", "cache")
    cold = []
    errors = []
    for mode in range(3):
        cold.append(once(lambda: frame(mode, 8))[1])
        r = values.to_numpy()
        f = out.to_numpy()
        if not mode:
            ref = r, f
        else:
            errors.append([float(abs(r - ref[0]).max()), float(abs(f - ref[1]).max())])
            np.testing.assert_allclose(r, ref[0], atol=1.5e-5, rtol=5.0e-6)
            np.testing.assert_allclose(f, ref[1], atol=1.5e-5, rtol=5.0e-6)
        lhs = (seeds.to_numpy().astype(float) * r[:, :, 2]).sum(1)
        rhs = (dx.to_numpy().astype(float) * f).sum((1, 2))
        np.testing.assert_allclose(lhs, rhs, atol=2e-5, rtol=1e-5)
    for num in (1, 8):

        def by_mode(op):
            return timed(reps, **{name: lambda mode=mode: op(mode) for mode, name in enumerate(names)})

        def backward(mode):
            clear(num)
            run(mode, False, True, num)

        result = dict(
            nodes=n,
            faces=len(t),
            hinges=h,
            directions=num,
            cold=[init, build, cache_ms, *cold],
            errors=errors,
            full=by_mode(lambda m: frame(m, num)),
            forward=by_mode(lambda m: run(m, True, False, num)),
            backward=by_mode(backward),
            parts=timed(reps, update=lambda: update(amplitude), cache=prepare, read=read, clear=lambda: clear(num)),
        )
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=["cpu", "cuda", "vulkan"])
    parser.add_argument("--reps", type=int, default=24)
    parser.add_argument("--resolution", type=int, choices=[32, 128])
    args = parser.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, enable_fallback=False, offline_cache=False, fast_math=False)
    assert ti.cfg.arch == arch
    print(identity(arch), args.reps)
    for resolution in ([args.resolution] if args.resolution else (32, 128)):
        profile(*cloth(resolution), args.reps)
