import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry import MaterialRows
from taichi_forge.geometry._material.tet_embedding import TetIndex
from taichi_forge.geometry.experimental import WorldSurface

from benchmarks.geometry_tet_embedding import example
from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


def view_for(mesh, x, v, layout):
    W, N, _ = x.shape
    fields = [ti.Vector.field(3, ti.f32, shape=(W * N,) if layout == "flat" else (N, W)) for _ in range(3)]
    for field, values in zip(fields, (x, v)):
        field.from_numpy(values.reshape(-1, 3) if layout == "flat" else values.transpose(1, 0, 2).copy())
    view = WorldSurface(mesh.boundary, W, *fields, layout=layout)
    view.update_all()
    return view


def unpack(view):
    f = view.out.to_numpy()
    return f.reshape(view.worlds, view.n, 3) if view.flat else f.transpose(1, 0, 2)


def oracle(view, rows, x, v, worlds, ids, weights, J):
    # Merge contributions independently into a small dense f64 operator.
    W, R, K = weights.shape
    A = np.zeros((W, R, view.n))
    for r in range(R):
        for k in range(K):
            A[:, r, ids[r, k]] += weights[:, r, k]
    expected = A.transpose(0, 2, 1) @ J
    point = A @ x[worlds]
    velocity = A @ v[worlds]
    O = np.array([0.31, -0.17, 0.11])
    for method in ("atomic", "stable", "shared"):
        view.out.fill(0)
        rows.apply(method=method)
        force = unpack(view).astype(float)
        np.testing.assert_allclose(force[worlds], expected, atol=2.0e-7)
        np.testing.assert_allclose(rows.position.to_numpy()[worlds], point, atol=2.0e-7)
        np.testing.assert_allclose(rows.velocity.to_numpy()[worlds], velocity, atol=2.0e-7)
        np.testing.assert_allclose(force[worlds].sum(1), J.sum(1), atol=3.0e-7)
        np.testing.assert_allclose(
            np.cross(x[worlds] - O, force[worlds]).sum(1), np.cross(point - O, J).sum(1), atol=4.0e-7
        )
        np.testing.assert_allclose((v[worlds] * force[worlds]).sum((1, 2)), (velocity * J).sum((1, 2)), atol=5.0e-7)
        np.testing.assert_array_equal(force[list(set(range(view.worlds)) - set(worlds))], 0)
    return A


@test_utils.test(arch=ARCHS, fast_math=False)
def test_split_corners_and_repeated_support():
    p, t, q = example()
    permutation = np.array([2, 4, 1, 0, 3])
    px = np.empty_like(p)
    px[permutation] = p
    mesh = ti.Mesh(px, t, vertex_map=permutation)
    binding = TetIndex(mesh).split(q)
    x = np.tile(px, (3, 1, 1))
    v = np.zeros_like(x)
    v[:, :, 2] = abs(px[:, 0]) * np.array([[1], [-1], [2]])
    x += v / 8
    worlds = [2, 0]
    J = np.stack([binding.reference_load([[0, 0, 1.0]]), binding.reference_load([[0, 0, -1.0]])]).astype("f")
    weights = np.tile(binding.weights.astype("f"), (2, 1, 1))
    for layout in ("flat", "columns"):
        view = view_for(mesh, x, v, layout)
        rows = MaterialRows.from_binding(view, binding, capacity=18)
        rows.refresh(J, weights=weights, worlds=worlds)
        oracle(view, rows, x, v, worlds, binding.indices, weights, J)
        np.testing.assert_array_equal(rows.face.to_numpy(), binding.source)
        np.testing.assert_array_equal(rows.cell.to_numpy(), binding.cells)
        work = (unpack(view) * v).sum((1, 2))
        np.testing.assert_allclose(work, [-1 / 6, 0, 1 / 3], atol=1.0e-7)
        # Two requests use the same nodes, including one repeated lane.
        ids = np.array([[0, 1, 2, 2]] * 2, "i")
        r = MaterialRows(view, ids, [3, 3], [0, 0], capacity=6)
        a = np.full((2, 2, 4), 0.25, "f")
        a[1, 1] = [0.5, 0, 0.125, 0.375]
        load = np.array([[[0, 0, 1], [0.5, 0, -0.25]], [[0, 1, 0], [0, 1, 0]]], "f")
        r.refresh(load, weights=a, worlds=worlds)
        A = oracle(view, r, x, v, worlds, ids, a, load)
        merged = r.weights.to_numpy()[2, 0]
        assert a[0, 0] @ a[0, 0] == 0.25 and merged @ merged == 0.375
        # Only nodes 0 and 2 are free. Node 1 carries a separate reaction.
        inv_mass = np.array([1.0, 0.0, 0.5, 0.0, 0.0])
        response = (A[0] * inv_mass) @ A[0].T
        assert response[0, 0] == 0.1875
        np.testing.assert_allclose(A[0] @ (unpack(view)[2] * inv_mass[:, None]), response @ load[0])
        np.testing.assert_allclose(unpack(view)[2, 1], 0.25 * load[0].sum(0))
        cancel = a.copy()
        cancel[-1, -1] = [0, 0, -1.0, 1.0]
        with pytest.raises(ValueError, match="empty"):
            r.refresh(load, weights=cancel, worlds=worlds)
        plan = r.prepare_shared()
        a[:] = [0.5, 0.25, 0, 0.25]
        r.refresh(None, weights=a, worlds=worlds)
        oracle(view, r, x, v, worlds, ids, a, load)
        assert r.prepare_shared() == plan
        new = (ids + 1) % len(p)
        r.replace(new, [2, 2], [1, 1])
        with pytest.raises(ValueError, match="refresh"):
            r.apply(method="shared")
        r.refresh(load, weights=a, worlds=worlds)
        oracle(view, r, x, v, worlds, new, a, load)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_triangle_couple_and_rejected_packets():
    p, t, _ = example()
    mesh = ti.Mesh(p, t)
    x = np.tile(p, (2, 1, 1))
    v = x.copy()
    v[1] *= -1
    view = view_for(mesh, x, v, "columns")
    ids = np.array([[0, 4, 1], [0, 4, 1]], "i")
    with pytest.raises(ValueError, match="capacity"):
        MaterialRows(view, ids, [0, 0], [1, 1], capacity=3)
    r = MaterialRows(view, ids, [0, 0], [1, 1], capacity=4)
    weights = np.tile(np.array([[0.75, 0.125, 0.125], [0.738, 0.137, 0.125]], "f"), (2, 1, 1))
    forces = np.array([[[0, -1, 0], [0, 1, 0]], [[0, 1, 0], [0, -1, 0]]], "f")
    r.refresh(forces, weights=weights)
    oracle(view, r, x, v, [0, 1], ids, weights, forces)
    np.testing.assert_allclose(np.cross(x, unpack(view)).sum(1)[:, 2], [0.012, -0.012], atol=1.0e-8)
    view.out.fill(7)
    nan = forces.copy()
    nan[-1, -1, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        r.refresh(nan, weights=weights)
    bad = weights.copy()
    # A row can start with zero, including negative zero. Only an
    # entirely empty row fails. Rejection preserves the last selection.
    bad[0, 0] = [0.0, -0.0, -1.0]
    r.refresh(None, weights=bad)
    previous = bad.copy()
    bad[-1, -1] = -0.0
    with pytest.raises(ValueError, match="empty"):
        r.refresh(-forces, weights=bad)
    bad[-1, -1] = [1.0, 0.0, np.inf]
    with pytest.raises(ValueError, match="finite"):
        r.refresh(-forces, weights=bad)
    np.testing.assert_array_equal(r.weights.to_numpy(), previous)
    np.testing.assert_array_equal(r.impulse.to_numpy(), forces)
    r.check()
    for worlds in ([0, 0], [0, -1], [0, 2]):
        with pytest.raises(ValueError, match="world"):
            r.refresh(forces, weights=weights, worlds=worlds)
    with pytest.raises(ValueError, match="support"):
        r.replace([[0, 4, 1], [0, 4, 5]], [0, 0], [1, 1])

    @ti.kernel
    def publish(enabled: ti.i32):
        view.update(1, enabled)

    for enabled in (0, 1):
        publish(enabled)
        for method in ("atomic", "stable", "shared"):
            with pytest.raises(ValueError, match="stale"):
                r.apply(method=method)
            np.testing.assert_array_equal(unpack(view), 7)
    # Arbitrary load coefficients retain their scale.
    r.refresh(forces, weights=2 * weights)
    view.out.fill(0)
    r.apply(method="shared")
    np.testing.assert_allclose(np.cross(x, unpack(view)).sum(1)[:, 2], [0.024, -0.024], atol=2.0e-8)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_live_request_tracks_winner():
    p, t, _ = example()
    mesh = ti.Mesh(p, t)
    x = np.tile(p, (2, 1, 1))
    view = view_for(mesh, x, x, "flat")

    @ti.kernel
    def probe(x0: ti.f32) -> ti.math.vec4:
        h = view.sphere(1, ti.Vector([x0, 0.125, -0.25]), 0.1)
        r = view.sample_hit(h, 7)
        return ti.Vector([r.position.x, r.velocity.x, ti.cast(r.cell, ti.f32), ti.cast(r.request, ti.f32)])

    for side in (-0.25, 0.25, -0.25):
        np.testing.assert_allclose(probe(side), [side, side, int(side > 0), 7], atol=1.0e-7)

    @ti.kernel
    def ray(x0: ti.f32) -> ti.math.ivec4:
        h = view.pick_material(1, ti.Vector([x0, 0.125, -0.25]), ti.Vector([0.0, 0.0, 1.0]), 0.0, 1.0)
        r = view.sample_hit(h, 9)
        view.update(1, 1)
        retired = view.sample_hit(h, 9)
        return ti.Vector([r.valid, r.cell, retired.valid, retired.cell])

    np.testing.assert_array_equal(ray(-0.25), [1, 0, 0, -1])
    np.testing.assert_array_equal(ray(0.25), [1, 1, 0, -1])
    np.testing.assert_array_equal(ray(2.0), [0, -1, 0, -1])


@test_utils.test(arch=ARCHS, fast_math=False)
def test_full_refresh_after_subset_and_support_changes():
    p, t, _ = example()
    x = np.tile(p, (3, 1, 1))
    x[:, :, 0] += np.arange(3)[:, None]
    v = x / 4
    view = view_for(ti.Mesh(p, t), x, v, "columns")
    ids = np.array([[0, 1, 4], [1, 3, 4]], "i")
    labels = [0, 1]
    rows = MaterialRows(view, ids, labels, labels, capacity=6)
    all_worlds = [0, 1, 2]
    part = [2, 0]
    a = np.array([[[0.25, 0.75, 0], [0.5, 0.25, 0.25]]], "f")
    weights = np.broadcast_to(a, (3, 2, 3))
    loads = np.arange(36, dtype="f").reshape(3, 2, 6)[:, :, ::-2] / 16
    rows.refresh(loads[part], weights=weights[part], worlds=part)
    with pytest.raises(ValueError, match="selection"):
        rows.refresh(None, weights=weights)
    oracle(view, rows, x, v, part, ids, weights[part], loads[part])
    # Switch to all worlds with broadcast weights and a strided load.
    rows.refresh(loads[:, :, ::-1], weights=weights)
    oracle(view, rows, x, v, all_worlds, ids, weights, loads[:, :, ::-1])
    # Both arguments may name the same contiguous host span.
    packet = weights.copy()
    packet[1, 0] = [0, 0, 1]
    before = packet.copy()
    if ti.cfg.arch in (ti.cuda, ti.vulkan):
        # Different overlapping spans are rejected by GPU staging.
        overlapping = np.ones(packet.size + 1, "f")
        with pytest.raises(ti.TaichiRuntimeError, match="Overlapping NumPy"):
            rows.refresh(overlapping[:-1].reshape(packet.shape), weights=overlapping[1:].reshape(packet.shape))
        with pytest.raises(ValueError, match="refresh"):
            rows.check()
    rows.refresh(packet, weights=packet)
    np.testing.assert_array_equal(packet, before)
    view.update_all()
    with pytest.raises(ValueError, match="stale"):
        rows.apply()
    rows.refresh(None, weights=weights)
    oracle(view, rows, x, v, all_worlds, ids, weights, before)

    repeated = np.array([[0, 1, 1], [1, 3, 4]], "i")
    rows.replace(repeated, labels, labels)
    rows.refresh(loads, weights=packet)
    np.testing.assert_array_equal(rows.weights.to_numpy()[1, 0], [0, 1, 0])
    cancel = packet.copy()
    cancel[1, 0] = [0, -1, 1]
    with pytest.raises(ValueError, match="empty"):
        rows.refresh(None, weights=cancel)
    oracle(view, rows, x, v, all_worlds, repeated, packet, loads)
    rows.replace(ids, labels, labels)
    with pytest.raises(ValueError, match="support"):
        rows.refresh(None, weights=weights)
    rows.refresh(loads, weights=packet)
    oracle(view, rows, x, v, all_worlds, ids, packet, loads)
