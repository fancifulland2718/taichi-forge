import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._material.tet_embedding import TetIndex
from taichi_forge.geometry._material.tet_witness import WitnessFrame, distinct

from benchmarks.geometry_tet_embedding import example, irregular
from benchmarks.geometry_tet_witness import candidates, nearest, sphere
from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_fold_and_flat_response():
    x, t, q = example()
    m = ti.Mesh(x, t)
    index = TetIndex(m)
    v = np.zeros_like(x)
    v[:, 2] = abs(x[:, 0])
    pose = m.with_positions(x + v / 8)
    fine = WitnessFrame(index.split(q), pose, 0)
    coarse = WitnessFrame(index.locate(q[0]), pose, 0, corners=True)
    center = np.array([0.0, 0.25, -1 / 64])
    radius = 1 / 32
    raw, rows = sphere(fine, center, radius)
    assert len(raw) == 2 and len(rows) == 1
    assert distinct(reversed(raw), capacity=2) == rows
    with pytest.raises(ValueError, match="capacity"):
        distinct(raw, capacity=1)
    r = rows[0]
    np.testing.assert_array_equal(r.point, [0, 0.25, 0])
    assert r.gap == -1 / 64 and r.nodes == (0, 1)
    assert len(sphere(fine, center, 1 / 64)[1]) == 1
    assert not sphere(fine, center, np.nextafter(1 / 64, 0))[1]
    assert not sphere(coarse, center, radius)[1]
    assert nearest(coarse.triangles[0], center)[0] == pytest.approx(1 / 16 / np.sqrt(1 + 1 / 64))
    for y in (0.125, 0.25, 0.375, 0.5, 0.625):
        _, edge = sphere(fine, np.array([0.0, y, -1 / 64]), radius)
        assert len(edge) == 1
        np.testing.assert_allclose(edge[0].weights, [1 - y, y])
    # Below the crease there is a finite interval with one shared closest point.
    for sign in (-1, 1):
        assert len(sphere(fine, center + [sign / 1024, 0, 0], radius)[1]) == 1
        pair = sphere(fine, center + [sign / 256, 0, 0], radius)[1]
        best = min(pair, key=lambda r: r.gap)
        assert best.point[0] * sign > 0 and best.cell == (sign > 0)
    # Above it there are two genuinely distinct closest points at equal gap.
    pair = sphere(fine, center * [1, 1, -1], radius)[1]
    assert len(pair) == 2 and pair[0].gap == pytest.approx(pair[1].gap)
    assert pair[0].nodes != pair[1].nodes
    for frame, expected, speed, diagonal in (
        (fine, [0.75, 0.25, 0, 0, 0], 0, 0.625),
        (coarse, [0.375, 0.25, 0, 0.1875, 0.1875], 0.375, 0.2734375),
    ):
        frame.refresh(m)
        _, rows = sphere(frame, center, radius)
        assert len(rows) == 1 and rows[0].gap == -1 / 64
        np.testing.assert_allclose(rows[0].source_weights, [0.375, 0.375, 0.25])
        f = np.array([[0.25, -0.5, 1.0]])
        u, nodal = frame.transfer(m, rows, v, f)
        np.testing.assert_allclose(nodal[:, 2], expected)
        assert u[0, 2] == pytest.approx(speed)
        assert nodal[:, 2] @ nodal[:, 2] == pytest.approx(diagonal)
        assert (u * f).sum() == pytest.approx((nodal * v).sum())
        np.testing.assert_allclose(np.cross(x, nodal).sum(0), np.cross(rows[0].point, f[0]), atol=1e-14)
        out = ti.Vector.ndarray(3, ti.f32, shape=len(x))
        scratch = ti.Vector.ndarray(3, ti.f32, shape=len(frame.binding.cells))
        out.fill(0)
        frame.scatter_add(m, rows, f, out, scratch)
        np.testing.assert_allclose(out.to_numpy(), nodal, atol=1e-7)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_support_identity_and_stale_writes():
    x, t, q = example()
    m = ti.Mesh(x, t)
    b = TetIndex(m).split(q)
    frame = WitnessFrame(b, m, 1)
    rows = sphere(frame, np.array([0.0, 0.25, -1 / 64]), 1 / 32)[1]
    r = rows[0]
    others = [
        frame.witness(r.piece, r.barycentric, n, g, key)
        for n, g, key in [(r.normal, r.gap, 1), (r.normal, r.gap + 0.01, 0), (-np.array(r.normal), r.gap, 0)]
    ]
    other = WitnessFrame(b, m, 2)
    others.append(other.witness(r.piece, r.barycentric, r.normal, r.gap, 0))
    assert len(distinct([r, *others], capacity=5)) == 5
    out = ti.Vector.ndarray(3, ti.f32, shape=len(x))
    out.fill(2)
    scratch = ti.Vector.ndarray(3, ti.f32, shape=len(b.cells))

    def reject(mesh):
        with pytest.raises(ValueError, match="stale"):
            frame.scatter_add(mesh, rows, [[0, 0, 1]], out, scratch)
        assert np.all(out.to_numpy() == 2)

    m.positions.from_numpy(x + 0.25)
    reject(m)
    m.positions.from_numpy(x)
    reject(m)
    frame.refresh(m)
    reject(m)
    rows = sphere(frame, np.array([0.0, 0.25, -1 / 64]), 1 / 32)[1]
    reject(ti.Mesh(x, t))
    bad = x.copy()
    bad[2, 2] = -1
    with pytest.raises(ValueError, match="inverted"):
        frame.refresh(m.with_positions(bad))
    reject(m)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_retriangulation_and_large_deformation():
    x, t, q = irregular()
    perm = np.roll(np.arange(len(x)), 3)
    physical = np.empty_like(x)
    physical[perm] = x
    mesh = ti.Mesh(physical, t[::-1, ::-1].copy(), vertex_map=perm)
    tree = TetIndex(mesh)
    p = np.array([0.625, 0.25, -0.125])
    for faces in ([[0, 4, 6], [0, 6, 2]], [[0, 4, 2], [2, 4, 6]]):
        frame = WitnessFrame(tree.split(x[faces]), mesh, 0)
        r = min(sphere(frame, p, 0.3)[1], key=lambda r: r.gap)
        u, _ = frame.transfer(mesh, [r], physical, [[0, 0, 1]])
        np.testing.assert_allclose(u[0], [0.625, 0.25, 0])
        np.testing.assert_allclose(r.source_weights @ x[faces[r.source]], u[0])
        np.testing.assert_allclose(sorted(r.weights), [0.25, 0.375, 0.375])
    physical[perm[-1]] = [0.875, 0.125, 0.125]
    pose = mesh.with_positions(physical)
    frame = WitnessFrame(tree.split(q), pose, 1)
    assert len(frame.triangles) == 26
    rows = sphere(frame, np.array([0.5, 0.5, 0.5]), 0.24)[1]
    assert rows and any(len(r.nodes) == 4 for r in rows)
    for r in rows:
        ids = frame.binding.indices[3 * r.piece]
        exact = np.linalg.solve(np.vstack([physical[ids].T, np.ones(4)]), np.r_[r.point, 1])
        nodal = np.zeros(len(x))
        nodal[list(r.nodes)] = r.weights
        np.testing.assert_allclose(nodal[ids], exact, atol=1e-13)
        np.testing.assert_allclose(nodal[perm] @ x, r.source_weights @ q[r.source], atol=1e-13)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_coincident_components_keep_separate_support():
    x, t, q = example()
    # Two components are separate in the reference pose. Later their
    # positions coincide without cell inversion. Never infer a weld.
    points = np.vstack((x, x + [4, 0, 0])).astype("f")
    mesh = ti.Mesh(points, np.vstack((t, t + len(x))))
    triangles = np.vstack((q, q + [4, 0, 0])).astype("f")
    binding = TetIndex(mesh).split(triangles)
    pose = mesh.with_positions(np.vstack((x, x)))
    frame = WitnessFrame(binding, pose, "pair")
    raw, rows = sphere(frame, np.array([0.0, 0.25, -1 / 64]), 1 / 32)
    assert len(raw) == 4 and len(rows) == 2
    assert rows[0].point == rows[1].point
    assert set(rows[0].nodes).isdisjoint(rows[1].nodes)
    assert {r.source for r in rows} == {0, 1}
    with pytest.raises(ValueError, match="unresolved"):
        sphere(frame, np.array([0.0, 0.25, 0.0]), 1 / 32)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_frozen_device_feature_and_constrained_work():
    x, t, q = example()
    mesh = ti.Mesh(x, t)
    binding = TetIndex(mesh).split(q)
    pose = x.copy()
    pose[:, 2] += abs(x[:, 0]) / 8
    current = mesh.with_positions(pose)
    frame = WitnessFrame(binding, current, 0)
    y = ti.Vector.ndarray(3, ti.f32, shape=6)
    binding.interpolate(current, current.positions, y)
    center = np.array([0.0, 0.25, -1 / 64], "f")
    result = np.empty((2, 7), "f")
    candidates(y, center, result)
    np.testing.assert_array_equal(result[:, 6], np.full(2, 1 / 64))
    rows = distinct(
        (frame.witness(i, r[:3], (r[3:6] - center) / r[6], r[6] - 1 / 32, 1) for i, r in enumerate(result)), capacity=2
    )
    assert len(rows) == 1
    r = rows[0]
    # Freeze the impulse before checking the free and prescribed blocks.
    P = np.array([0.25, -0.5, 1.0])
    v = np.arange(15).reshape(-1, 3) / 8
    u, f = frame.transfer(current, rows, v, [P])
    com = np.array([0.5, 0.25, -0.125])
    lever = r.point - com
    rigid = np.array([0.125, -0.25, 0.375])
    spin = np.array([0.5, 0.75, -0.125])
    reaction = -P
    torque = np.cross(lever, reaction)
    np.testing.assert_allclose(f.sum(0) + reaction, 0, atol=1e-14)
    np.testing.assert_allclose(np.cross(pose - com, f).sum(0) + torque, 0, atol=1e-14)
    relative = u[0] - rigid - np.cross(spin, lever)
    for free, expected in (([], 0), ([1], 1 / 16), ([0, 1], 0.625)):
        fixed = np.ones(len(x), bool)
        fixed[free] = False
        offset = (v[fixed] * f[fixed]).sum()
        dynamic = (v[~fixed] * f[~fixed]).sum() + rigid @ reaction + spin @ torque
        assert dynamic + offset == pytest.approx(relative @ P)
        assert (f[~fixed, 2] ** 2).sum() == pytest.approx(expected)
