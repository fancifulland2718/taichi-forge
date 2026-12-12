"""Fixed-hit transpose checks under high vertex contention."""

import numpy as np

import taichi_forge as ti
from benchmarks.geometry_binding import inspect_bindings
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_binding_windows():
    records = inspect_bindings()
    for api in ("jit", "graph"):
        for window in ("swap", "fixed", "in_place"):
            for call in records[api + "_" + window]:
                for delta in (call["query"], call.get("update", {})):
                    assert "compiled" not in delta
                    assert "synchronization.program_syncs" not in delta
                    assert not any(k.startswith("transfer.") for k in delta)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_concurrent_contact_transpose():
    n = 4096
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], np.float32)
    triangles = np.array([[0, 1, 2], [3, 2, 1]])
    mesh = ti.Mesh(x, triangles)
    surface = mesh.faces
    hit = ti.Vector.field(4, ti.f32, shape=n)
    speed = ti.Vector.field(3, ti.f32, shape=n)
    loads = ti.Vector.field(3, ti.f32, shape=n)
    velocity = mesh.vertex_field(ti.math.vec3)
    forces = mesh.vertex_field(ti.math.vec3)
    rng = np.random.default_rng(52)
    v = rng.normal(size=x.shape).astype(np.float32)
    velocity.from_numpy(v)

    @ti.kernel
    def locate(shared: ti.i32):
        for i in range(n):
            t = 0.25 + 0.5 * (i % 2) * shared
            q = surface.closest_point(ti.math.vec3(t, t, 0.125), mesh.positions)
            hit[i] = ti.math.vec4(q.face, q.weights)
            speed[i] = surface.interpolate(q, velocity)

    @ti.kernel
    def scatter():
        for i in range(n):
            fixed = ti.Struct(index=ti.cast(hit[i].x, ti.i32), weights=hit[i].yzw)
            surface.scatter_add(fixed, loads[i], forces)

    origin = np.array([-0.41, 2.13, 0.72])
    for shared in (0, 1):
        locate(shared)
        ids = (np.arange(n) % 2) * shared
        rows = triangles[ids]
        w = np.tile([0.5, 0.25, 0.25], (n, 1))
        np.testing.assert_array_equal(hit.to_numpy(), np.column_stack([ids, w]))
        points = np.einsum("ij,ijk->ik", w, x[rows])
        interpolated = speed.to_numpy().astype(np.float64)
        np.testing.assert_allclose(interpolated, np.einsum("ij,ijk->ik", w, v[rows]), atol=2e-7)
        for exact in (True, False):
            f = np.tile([1, -2, 3], (n, 1)) if exact else rng.normal(size=(n, 3))
            loads.from_numpy(f.astype(np.float32))
            f = f.astype(np.float32).astype(np.float64)
            reference = np.zeros_like(x, dtype=np.float64)
            np.add.at(reference, rows, w[:, :, None] * f[:, None, :])
            errors = []
            for _ in range(3):
                forces.fill(0)
                scatter()
                actual = forces.to_numpy().astype(np.float64)
                if exact:
                    # Every partial sum is representable, independent of order.
                    np.testing.assert_array_equal(actual, reference)
                # Relative to the sum of absolute contributions, including
                # cancellation. Check each vertex separately before totals.
                scale = np.abs(f).sum(0)
                tol = 4e-7 * scale.max()
                np.testing.assert_allclose(actual, reference, atol=tol, rtol=0)
                np.testing.assert_allclose(actual.sum(0), f.sum(0), atol=2 * tol, rtol=0)
                np.testing.assert_allclose(
                    np.cross(x - origin, actual).sum(0), np.cross(points - origin, f).sum(0), atol=6 * tol, rtol=0
                )
                work = (v * actual).sum() - (interpolated * f).sum()
                assert abs(work) < 4 * tol
                errors.append([float(abs(actual - reference).max()), float(abs(work))])
            print("scatter", ti.cfg.arch, shared, exact, errors)
