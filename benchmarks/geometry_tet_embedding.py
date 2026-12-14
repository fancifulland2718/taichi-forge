"""Independent Tet4 interpolation, virtual work and device reuse checks."""

import argparse
import tracemalloc
from fractions import Fraction
from itertools import product
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._material.tet_embedding import TetIndex

from benchmarks.geometry_ray_precision import identity


def example():
    x = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [1, 0, 0]], "f")
    t = np.array([[0, 2, 1, 3], [0, 1, 2, 4]], "i")
    q = np.array([[[-0.5, 0.125, 0], [0.5, 0.125, 0], [0, 0.625, 0]]], "f")
    return x, t, q


def irregular():
    x = np.array([*product((0, 1), repeat=3), (0.3125, 0.4375, 0.5625)], "f")
    cells = []
    for axis, side in product(range(3), range(2)):
        a, b, c, d = np.flatnonzero(x[:, axis] == side)
        for tri in ([a, b, d], [a, d, c]):
            if np.linalg.det(x[tri] - x[8]) < 0:
                tri.reverse()
            cells.append([8, *tri])
    q = np.array([[[2, 3, 7], [29, 6, 13], [9, 30, 26]], [[28, 23, 6], [7, 26, 5], [22, 4, 29]]], "f") / 32
    return x, np.array(cells, "i"), q


def inverse(vertices):
    # Independent 4x4 rational elimination on the actual stored bits.
    m = np.vstack([vertices.astype(float).T, np.ones(4)])
    rows = [[Fraction(float(v)) for v in row] for row in np.hstack((m, np.eye(4)))]
    for k in range(4):
        j = next(i for i in range(k, 4) if rows[i][k])
        rows[j], rows[k] = rows[k], rows[j]
        rows[k] = [v / rows[k][k] for v in rows[k]]
        for i in range(4):
            if i != k:
                rows[i] = [v - rows[i][k] * z for v, z in zip(rows[i], rows[k])]
    return np.array([row[4:] for row in rows])


def point_test(x, t, q, b, field):
    inv = [inverse(cell) for cell in x[t]]
    exact = b.gather(field).reshape(-1, 3, 3)
    source = b.source_weights.reshape(-1, 3, 3)
    errors = []
    for face, tri in enumerate(q.astype(float)):
        for i in range(17):
            for j in range(17 - i):
                w = np.array([i, j, 16 - i - j]) / 16
                p = [Fraction(float(v)) for v in np.r_[w @ tri, 1.0]]
                truth = [np.array(row, float) @ field[ids] for ids, m in zip(t, inv) if min(row := m @ p) >= 0]
                assert truth
                hits = []
                for k in np.flatnonzero(b.source[::3] == face):
                    weights = np.linalg.solve(source[k].T, w)
                    if min(weights) >= -1.0e-12:
                        hits.append(weights @ exact[k])
                assert hits
                errors.extend(np.linalg.norm(u - v) for u in hits for v in truth)
    assert max(errors) < 1.0e-11
    print("independent sample count, maximum discrepancy", 153 * len(q), max(errors))


def verify(b, x, field, loads):
    # Integrated per original reference triangle. Reconstruct the
    # spatial moment in either configuration with the same material loads.
    f = b.transpose(loads)
    origin = np.array([0.37, -0.18, 0.93])
    torque = np.cross(x - origin, f).sum(0)
    np.testing.assert_allclose(f.sum(0), loads.sum(0), rtol=0, atol=1e-13)
    np.testing.assert_allclose(torque, np.cross(b.gather(x) - origin, loads).sum(0), rtol=0, atol=1e-13)
    work = np.sum(f * field)
    assert abs(work - np.sum(b.gather(field) * loads)) < 1.0e-13
    return torque, work


def reveal():
    x, t, q = example()
    tree = TetIndex(ti.Mesh(x, t))
    a = tree.split(q)
    c = tree.locate(q[0])
    field = np.zeros_like(x)
    field[:, 2] = abs(x[:, 0])
    point_test(x, t, q, a, field)
    # The exact integral is the mean of |x| over either half triangle.
    for b, loads, w in [(a, a.reference_load([[0, 0, 1]]), 1 / 6), (c, np.tile([0.0, 0.0, 1 / 3], (3, 1)), 1 / 3)]:
        torque, work = verify(b, x, field, loads)
        assert abs(work - w) < 1.0e-14
        np.testing.assert_allclose(torque, [7 / 24 + 0.18, 0.37, 0], atol=1.0e-14)
        print("pieces, work, torque", len(b.cells) // 3, work, torque)
    print("midpoint", tree.locate(q[0, :2].mean(0, keepdims=True)).gather(field)[0, 2], c.gather(field)[:2, 2].mean())
    d = x + field * 0.125
    out = np.zeros((2, 5), "f")
    surfaces = []
    for b in (a, c):
        mesh = ti.Mesh(b.gather(d).astype("f"), np.arange(len(b.cells)).reshape(-1, 3))
        surfaces.append(mesh)
    for k, mesh in enumerate(surfaces):
        probe(mesh.faces, mesh.positions, out, k)
    np.testing.assert_allclose(out[:, 1], [1.0, 1.0 - 0.125 * 0.375], atol=1.0e-7)
    print("fold pick triangle, depth, local barycentrics", out)


@ti.kernel
def probe(surface: ti.template(), x: ti.template(), out: ti.types.ndarray(ti.f32, 2), k: ti.i32):
    hit = surface.ray_cast(ti.Vector([0.0, 0.25, 1.0]), ti.Vector([0.0, 0.0, -1.0]), x, 0.0, 2.0)
    out[k, 0], out[k, 1] = hit.face, hit.t
    for j in ti.static(range(3)):
        out[k, 2 + j] = hit.weights[j]


_VEC = ti.types.ndarray(ti.math.vec3, 1)


@ti.kernel
def direct(ids: ti.types.ndarray(ti.i32, 1), x: _VEC, v: _VEC, y: _VEC, u: _VEC, loads: _VEC, f: _VEC):
    for i in range(ids.shape[0]):
        j = ids[i]
        y[i] = x[j]
        u[i] = v[j]
        f[j] += loads[i]


def array(n):
    return ti.Vector.ndarray(3, ti.f32, shape=n)


def timer(label, fn, reps):
    fn()
    ti.sync()
    tracemalloc.start()
    held = fn()
    ti.sync()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    del held
    costs = []
    for _ in range(reps + 2):
        ti.sync()
        start = perf_counter()
        fn()
        ti.sync()
        costs.append((perf_counter() - start) * 1.0e3)
    print(label, peak, reps, np.percentile(costs[2:], [50, 99]))


def run(n):
    x, t, q = irregular()
    pos = array(len(x))
    pos.from_numpy(x)
    m = ti.Mesh(pos, t)
    tree = TetIndex(m)
    b = tree.split(q)
    c = tree.locate(q.reshape(-1, 3))
    velocity = np.random.default_rng(1879).normal(size=x.shape).astype("f")
    point_test(x, t, q, b, velocity)
    d = x.copy()
    d[-1] = [0.875, 0.125, 0.125]
    pos.from_numpy(d)
    b.validate(m)
    totals = np.array([[1.0, -2.0, 3.0], [0.5, 1.0, -1.0]])
    print("rows, candidates, fragments, device map bytes", len(q), b.candidates, len(b.cells) // 3, b.payload_bytes)
    for mode, h, loads in [("split", b, b.reference_load(totals)), ("coarse", c, np.repeat(totals / 3, 3, axis=0))]:
        for conf in (x, d):
            torque, work = verify(h, conf, velocity, loads)
            print(mode, conf is d, torque, work)
    tree.refit(m)
    rel = tree.split(q)
    np.testing.assert_allclose(rel.gather(d), np.einsum("ij,ijk->ik", rel.source_weights, q[rel.source]), atol=1.0e-12)
    fixed = b.gather(d)
    print("material travel", np.max(np.linalg.norm(fixed - b.gather(x), axis=1)))
    ids = m.boundary.vertices.to_numpy()[:2].ravel()
    rows = ti.ndarray(ti.i32, shape=len(ids))
    rows.from_numpy(ids)
    v, f = array(len(x)), array(len(x))
    v.from_numpy(velocity)

    def frame(h):
        count = len(h.cells)
        y, u, load = array(count), array(count), array(count)
        load.from_numpy(
            h.reference_load(totals).astype("f") if h.triangles else np.repeat(totals / 3, 3, axis=0).astype("f")
        )

        def step():
            f.fill(0)
            h.interpolate(m, pos, y)
            h.interpolate(m, v, u)
            h.scatter_add(m, load, f)

        def full():
            pos.from_numpy(d)
            v.from_numpy(velocity)
            h.validate(m)
            step()
            return y.to_numpy(), u.to_numpy(), f.to_numpy()

        y0, v0, f0 = full()
        errors = [
            np.max(abs(y0 - h.gather(d))),
            np.max(abs(v0 - h.gather(velocity))),
            np.max(abs(f0 - h.transpose(load.to_numpy()))),
        ]
        assert max(errors) < 2.0e-6
        print("device max errors", errors)
        return step, full

    y, u, l = array(6), array(6), array(6)
    l.from_numpy(np.repeat(totals / 3, 3, axis=0).astype("f"))

    def boundary():
        f.fill(0)
        direct(rows, pos, v, y, u, l, f)

    def full_boundary():
        pos.from_numpy(d)
        v.from_numpy(velocity)
        boundary()
        return y.to_numpy(), u.to_numpy(), f.to_numpy()

    np.testing.assert_array_equal(full_boundary()[0], d[ids])
    timer("direct", boundary, n)
    timer("direct full", full_boundary, n)
    for label, h in [("corners", c), ("split", b)]:
        step, full = frame(h)
        timer(label, step, n)
        timer(label + " full", full, n)

    def relocate():
        pos.from_numpy(d)
        tree.refit(m)
        h = tree.split(q)
        return frame_for_pose(h)

    def frame_for_pose(h):
        v.from_numpy(velocity)
        y, u, load = [array(len(h.cells)) for _ in range(3)]
        load.from_numpy(h.reference_load(totals).astype("f"))
        f.fill(0)
        h.interpolate(m, pos, y)
        h.interpolate(m, v, u)
        h.scatter_add(m, load, f)
        return y.to_numpy(), u.to_numpy(), f.to_numpy()

    timer("relocate full", relocate, n)
    pos.from_numpy(x)
    tree.refit(m)
    timer("build corners", lambda: tree.locate(q.reshape(-1, 3)), n)
    timer("build split", lambda: tree.split(q), n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=["cpu", "cuda", "vulkan"])
    parser.add_argument("--reps", type=int, default=32)
    args = parser.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, enable_fallback=False, fast_math=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    reveal()
    run(args.reps)
