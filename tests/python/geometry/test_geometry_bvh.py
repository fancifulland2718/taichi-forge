import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._index.bvh import _BVH as _geo_BVH
from taichi_forge.geometry._queries.triangle import _empty_hit as _geo_empty_hit
from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS, _ell, _reference


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_refit_and_bound():
    x, cells, _ = _ell()
    perm = np.arange(len(x))
    perm[[4, 16, 7]] = [16, 7, 4]
    raw = np.empty_like(x)
    raw[perm] = x
    a, b = (ti.Vector.ndarray(3, ti.f32, shape=len(x)) for _ in range(2))
    a.from_numpy(raw)
    b.from_numpy(raw + np.array([0, 0, 4], np.float32))
    mesh = ti.Mesh(a, cells, vertex_map=perm)
    s = mesh.boundary
    tree = s.build_bvh(a)
    order = tree._order.to_numpy()
    np.testing.assert_array_equal(np.sort(order), np.arange(s.count))
    pts = np.random.default_rng(6).uniform(-0.5, 3, (128, 3)).astype(np.float32)
    pts[0] = [1 / 3, 2 / 3, 1 / 3]
    pts[1] = [0.5, 0.5, 0.5]
    src = ti.Vector.field(3, ti.f32, shape=len(pts))
    src.from_numpy(pts)
    result = ti.Vector.field(9, ti.f32, shape=(len(pts), 2))

    @ti.kernel
    def run(pos: ti.types.ndarray(ti.math.vec3, 1), radius: ti.f32):
        for i in src:
            q = tree.closest_point(src[i], pos, radius)
            r = s.closest_point(src[i], pos, radius)
            result[i, 0] = ti.Vector(
                [
                    q.index,
                    q.face,
                    q.distance_squared,
                    q.point.x,
                    q.point.y,
                    q.point.z,
                    q.weights.x,
                    q.weights.y,
                    q.weights.z,
                ]
            )
            result[i, 1] = ti.Vector(
                [
                    r.index,
                    r.face,
                    r.distance_squared,
                    r.point.x,
                    r.point.y,
                    r.point.z,
                    r.weights.x,
                    r.weights.y,
                    r.weights.z,
                ]
            )

    @ti.kernel
    def deform(pos: ti.types.ndarray(ti.math.vec3, 1)):
        for i in range(pos.shape[0]):
            pos[i][2] += 0.125 * pos[i][0] + 0.25

    logical = s.vertices.to_numpy()
    sources = s.source_face.to_numpy()
    for step, pos in enumerate((a, b, a, a)):
        if step == 3:
            deform(pos)
        tree.refit(pos)
        np.testing.assert_array_equal(tree._order.to_numpy(), order)
        run(pos, -1.0)
        rows = result.to_numpy()
        np.testing.assert_array_equal(rows[:, 0, :2], rows[:, 1, :2])
        np.testing.assert_allclose(rows[:, 0, 2:], rows[:, 1, 2:], atol=2e-6)
        if step < 3:
            assert np.sqrt(rows[0, 0, 2]) == pytest.approx((1 / 3, 11 / 3, 1 / 3)[step], abs=1e-6)
        else:
            assert abs(np.sqrt(rows[0, 0, 2]) - 1 / 3) > 0.01
        xyz = pos.to_numpy()[perm]
        for p, row in zip(pts, rows[:, 0]):
            i = int(row[0])
            assert row[1] == sources[i]
            _, _, point = _reference(p.astype(np.float64), xyz[logical])
            assert np.linalg.norm(point - p) ** 2 == pytest.approx(row[2], abs=3e-6)
            np.testing.assert_allclose(row[6:] @ xyz[logical[i]], row[3:6], atol=5e-7)
        run(pos, 0.01)
        miss = result.to_numpy()
        assert np.all(miss[1, :, :2] == -1) and np.isinf(miss[1, :, 2]).all()
        np.testing.assert_array_equal(miss[:, 0, :2], miss[:, 1, :2])
    with pytest.raises(ValueError, match="vertex count"):
        tree.refit(ti.Vector.ndarray(3, ti.f32, shape=len(x) - 1))
    with pytest.raises(TypeError, match="device positions"):
        tree.refit(x)


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_inclusive_radius_and_winding():
    # Opposite traversal of the common edge used to yield one-ulp unequal
    # distances and different winners in the scan and the tree.
    x = np.array([[1, 0, 1.375], [1, 1, 1.375], [0, 0, 1.25], [0, 0, 0.25]], np.float32)
    mesh = ti.Mesh(x, [[0, 1, 2], [0, 2, 3]])
    s = mesh.faces
    tree = s.build_bvh(mesh.positions)
    p = np.array([-0.06959669, -0.3189477, 2.4756696], np.float32)

    @ti.kernel
    def both(point: ti.math.vec3) -> ti.types.vector(4, ti.f32):
        a = tree.closest_point(point, mesh.positions)
        b = s.closest_point(point, mesh.positions)
        return ti.Vector([a.face, b.face, a.distance_squared, b.distance_squared])

    answer = both(p).to_numpy()
    np.testing.assert_array_equal(answer[:2], [0, 0])
    # With CUDA contraction these loops can differ by one f32 ULP even
    # for the same winning edge. Check both against the f64 line projection.
    direction = (x[0] - x[2]).astype(np.float64)
    offset = p.astype(np.float64) - x[2]
    residual = offset - direction * ((offset @ direction) / (direction @ direction))
    expected = np.full(2, residual @ residual, dtype=np.float32)
    np.testing.assert_array_max_ulp(answer[2:], expected, maxulp=2)
    np.testing.assert_array_max_ulp(answer[2], answer[3], maxulp=1)

    single = ti.Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    one = single.faces.build_bvh(single.positions)
    assert one.depth == 0

    @ti.kernel
    def bounded(r: ti.f32) -> ti.types.vector(4, ti.f32):
        q = one.closest_point(ti.math.vec3(0.25, 0.25, 0.5), single.positions, r)
        return ti.Vector([q.index, q.face, q.distance_squared, q.weights.sum()])

    np.testing.assert_array_equal(bounded(0.5).to_numpy(), [0, 0, 0.25, 1])
    np.testing.assert_array_equal(bounded(np.nextafter(np.float32(0.5), np.float32(0))).to_numpy(), [-1, -1, np.inf, 0])
    single.positions.from_numpy(np.array([[0, 0, 2], [1, 0, 2], [0, 1, 2]], np.float32))
    one.refit(single.positions)
    np.testing.assert_array_equal(bounded(0.5).to_numpy(), [-1, -1, np.inf, 0])
    np.testing.assert_array_equal(bounded(1.5).to_numpy(), [0, 0, 2.25, 1])


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_projection_delta():
    # On y=z the two nonzero residual components are half a world-space
    # ulp. Subtracting the rounded witness cannot recover either one.
    x = np.array([[1, 1, 1], [2, 1, 1], [1, 2, 2]], np.float32)
    mesh = ti.Mesh(x, [[0, 1, 2], [0, 1, 2]])
    pos = mesh.positions

    @ti.kernel
    def project(surface: ti.template(), p: ti.math.vec3) -> ti.types.vector(5, ti.f32):
        q = surface.closest_point(p, pos, with_delta=True)
        return ti.Vector([q.face, q.distance_squared, q.delta.x, q.delta.y, q.delta.z])

    # A duplicate face also forces refinement of a provisional incumbent
    # in the filtered specialization on devices supporting f64.
    for surface in (mesh.faces, mesh.faces._with_contact_precision()):
        tree = surface.build_bvh(pos)
        tree._order.from_numpy(np.array([1, 0], np.int32))
        tree.refit(pos)
        for query in (surface, tree):
            for sign in (-1, 1):
                half = sign * 2.0**-24
                p = np.array([1.25, 1.25, 1.25 + 2 * half], np.float32)
                np.testing.assert_array_equal(project(query, p).to_numpy(), [0, 2 * half**2, 0, -half, half])


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_projection_delta_winner_and_miss():
    # Opposite residuals on parallel faces. Visit the larger face ID first.
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    pos = ti.Vector.ndarray(3, ti.f32, shape=6)
    pos.from_numpy(np.vstack((x, x + np.array([0, 0, 1], np.float32))))
    surface = ti.Mesh(pos, [[0, 1, 2], [3, 4, 5]]).faces
    tree = surface.build_bvh(pos)
    tree._order.from_numpy(np.array([1, 0], np.int32))
    tree.refit(pos)

    @ti.kernel
    def project(
        query: ti.template(), positions: ti.types.ndarray(ti.math.vec3, 1), p: ti.math.vec3, radius: ti.f32
    ) -> ti.types.vector(6, ti.f32):
        q = query.closest_point(p, positions, radius, with_delta=True)
        return ti.Vector([q.index, q.face, q.distance_squared, q.delta.x, q.delta.y, q.delta.z])

    for query in (surface, tree):
        p = np.array([0.25, 0.25, 0.5], np.float32)
        np.testing.assert_array_equal(project(query, pos, p, 0.5).to_numpy(), [0, 0, 0.25, 0, 0, 0.5])
        np.testing.assert_array_equal(project(query, pos, p, 0.25).to_numpy(), [-1, -1, np.inf, 0, 0, 0])
        p[:] = [-0.25, 0.25, 1]
        np.testing.assert_array_equal(project(query, pos, p, -1).to_numpy(), [1, 1, 0.0625, -0.25, 0, 0])
        p[:] = [0.25, 0.25, 0]
        np.testing.assert_array_equal(project(query, pos, p, 0).to_numpy(), np.zeros(6))


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_deep_equal_bounds():
    # A non-power-of-two, 17-level tree with every pending sibling live.
    # Put the smallest source ID last in depth-first order.
    n = 65537
    mesh = ti.Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.tile([0, 1, 2], (n, 1)))
    s = mesh.faces
    tree = s.build_bvh(mesh.positions)
    assert tree.depth == 17
    order = tree._order.to_numpy()
    tree._order.from_numpy(n - 1 - order)
    tree.refit(mesh.positions)

    @ti.kernel
    def tie() -> ti.math.ivec2:
        q = tree.closest_point(ti.math.vec3(0.25, 0.25, 0.125), mesh.positions)
        return ti.math.ivec2(q.index, q.face)

    np.testing.assert_array_equal(tie().to_numpy(), [0, 0])
    tree.rebuild(mesh.positions)
    np.testing.assert_array_equal(tree._order.to_numpy(), order)
    np.testing.assert_array_equal(tie().to_numpy(), [0, 0])


@test_utils.test(arch=ARCHS, offline_cache=False, fast_math=False)
def test_grouped_projection_counts_pruning_and_ties():
    # Unequal depths, identical bounds. Each internal node must count
    # exactly once even when several levels are visited in one descent.
    n = 257
    mesh = ti.Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.tile([0, 1, 2], (n, 1)))
    tree = mesh.faces.build_bvh(mesh.positions)

    @ti.kernel
    def inspect(radius: ti.f32) -> ti.math.ivec3:
        p = ti.math.vec3(0.25, 0.25, 0.5)
        hit, nodes, leaves = tree._walk(p, mesh.positions, _geo_empty_hit(radius), False, p, 0.0, False, True)
        return ti.math.ivec3(hit.index, nodes, leaves)

    np.testing.assert_array_equal(inspect(0.5).to_numpy(), [0, 2 * n - 1, n])
    np.testing.assert_array_equal(inspect(0.25).to_numpy(), [-1, 1, 0])


def test_depth_guard():
    class TooLarge:
        count = (1 << 30) + 1

    with pytest.raises(ValueError, match="30-level"):
        _geo_BVH(TooLarge(), None)
