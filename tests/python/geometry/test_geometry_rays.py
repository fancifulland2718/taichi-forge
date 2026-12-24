import numpy as np

import taichi_forge as ti
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda, ti.vulkan]


def reference(o, d, tri, lo, hi):
    best = None
    for i, (a, b, c) in enumerate(tri.astype(np.float64)):
        matrix = np.column_stack((b - a, c - a, -d))
        if np.linalg.matrix_rank(matrix) < 3:
            continue
        v, w, t = np.linalg.solve(matrix, o - a)
        if lo <= t <= hi and v >= 0 and w >= 0 and v + w <= 1 and (best is None or t < best[1]):
            best = (i, t, 1 - v - w, v, w, float(np.cross(b - a, c - a) @ d < 0))
    return best


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_finite_rays():
    x = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, -2], [1, 0, -2], [0, 1, -2], [0.5, 0.5, 1]], np.float32
    )
    faces = np.array([[0, 1, 2], [2, 1, 3], [4, 6, 5], [7, 7, 7], [4, 5, 4]])
    perm = np.arange(len(x))
    perm[[0, 2, 5]] = [2, 5, 0]
    storage = np.empty_like(x)
    storage[perm] = x
    mesh = ti.Mesh(storage, faces, vertex_map=perm)
    s = mesh.faces
    tree = s.build_bvh(mesh.positions)
    color = mesh.vertex_field(ti.f32)
    color.from_numpy(storage @ np.array([1, 2, 3], np.float32))

    @ti.kernel
    def cast(
        accel: ti.template(), o: ti.math.vec3, d: ti.math.vec3, lo: ti.f32, hi: ti.f32
    ) -> ti.types.vector(8, ti.f32):
        q = accel.ray_cast(o, d, mesh.positions, lo, hi)
        attr = 0.0
        if q.index >= 0:
            attr = s.interpolate(q, color)
        w = q.weights
        return ti.Vector([q.face, q.t, w[0], w[1], w[2], q.front_facing, q.index, attr])

    o = [0.25, 0.25, 2]
    d = [0, 0, -2]
    cases = [
        (o, d, 1.0, 1.0),
        (o, d, 0.0, 1.0),
        (o, d, 1.0, 3.0),
        (o, d, 0.0, np.nextafter(np.float32(1), np.float32(0))),
        (o, d, np.nextafter(np.float32(1), np.float32(2)), 3.0),
        (o, d, 1.1, 1.9),
        (o, [0, 0, 2], -2.0, 0.0),
        (o, [0, 0, 0], 0.0, 10.0),
        (o, [1, 0, 0], 0.0, 10.0),
        ([0.5, 0.5, 2], d, 0.0, 10.0),
        ([1, 0, 2], d, 0.0, 10.0),
        ([0, 0, 2], d, 0.0, 10.0),
        ([0.25, 0.25, 0], [1, 1, 0], 0.0, 2.0),
        ([0.25, 0.25, 0], d, 0.0, 0.0),
        ([2, 0.5, 2], d, 0.0, 20.0),
        ([0.25, 0.25, -1], [0, 0, 2], 0.0, 2.0),
        (o, d, 3.0, 2.0),
    ]
    cases += [(o, [0, 0, -k], 0.0, 20.0) for k in (0.125, 1.0, 4.0, 8.0)]
    rng = np.random.default_rng(103)
    for _ in range(32):
        cases.append((rng.uniform([0, 0, 0.2], [1, 1, 3]), rng.uniform([-0.3, -0.3, -3], [0.3, 0.3, -0.2]), 0.0, 10.0))
    for origin, direction, low, high in cases:
        origin, direction = np.asarray(origin, np.float32), np.asarray(direction, np.float32)
        expected = reference(origin.astype(float), direction.astype(float), x[faces], low, high)
        for path in (s, tree):
            hit = cast(path, origin, direction, low, high).to_numpy()
            if expected is None:
                assert hit[0] == hit[6] == -1 and np.isinf(hit[1]), (origin, direction, low, high, hit)
                np.testing.assert_array_equal(hit[2:6], 0)
            else:
                assert hit[0] == hit[6] == expected[0], (origin, direction, low, high, hit, expected)
                np.testing.assert_allclose(hit[:6], expected, atol=4e-7, rtol=2e-6)
                point = origin.astype(float) + direction * expected[1]
                np.testing.assert_allclose(hit[7], point @ [1, 2, 3], atol=1.5e-6)
    # Caller rejects the front material, excluding exactly its representable t.
    first = cast(tree, o, d, 0.0, 3.0).to_numpy()
    next_t = np.nextafter(first[1], np.float32(np.inf))
    second = cast(tree, o, d, next_t, 3.0).to_numpy()
    np.testing.assert_array_equal([first[0], first[1], second[0], second[1]], [0, 1, 2, 2])


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_oblique_rays_and_axis_permutations():
    # No axis-aligned special case. Include a line segment and a duplicate
    # triangle with the same winding, visited in reverse source order.
    x = np.array([[0, 0, 0], [1, 0.25, -0.25], [0.125, 1, 0.5], [0.5, 0.125, -0.125]], np.float32)
    cells = np.array([[0, 1, 2], [0, 1, 2], [0, 3, 1]])
    m = ti.Mesh(x, cells)
    s = m.faces
    tree = s.build_bvh(m.positions)
    order = tree._order.to_numpy()
    order[order == 0] = -1
    order[order == 1] = 0
    order[order == -1] = 1
    tree._order.from_numpy(order)
    tree.refit(m.positions)

    @ti.kernel
    def both(o: ti.math.vec3, d: ti.math.vec3) -> ti.types.vector(8, ti.f32):
        a = s.ray_cast(o, d, m.positions, 0.125, 5.0)
        b = tree.ray_cast(o, d, m.positions, 0.125, 5.0)
        return ti.Vector([a.face, b.face, a.t, b.t, b.weights[0], b.weights[1], b.weights[2], b.front_facing])

    rng = np.random.default_rng(17)
    for axis in range(3):
        for sign in (-1, 1):
            d = np.array([0.25, 0.125, 0.25], np.float32)
            d[axis] = sign * 2.0
            for _ in range(6):
                w = rng.dirichlet([3, 3, 3])
                o = (w @ x[:3] - 0.75 * d).astype(np.float32)
                expected = reference(o.astype(float), d.astype(float), x[cells], 0.125, 5.0)
                result = both(o, d).to_numpy()
                np.testing.assert_array_equal(result[:2], 0)
                np.testing.assert_allclose(result[2:], [expected[1], *expected[1:]], atol=2e-6, rtol=0)


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_contact_and_visibility_share_refit():
    from benchmarks.geometry_refit import scene

    x, cells, top = scene(True)
    pos = ti.Vector.ndarray(3, ti.f32, shape=len(x))
    pos.from_numpy(x)
    mesh = ti.Mesh(pos, cells)
    s = mesh.boundary
    tree = s.build_bvh(pos)
    force = mesh.vertex_field(ti.math.vec3)
    out = ti.Vector.field(8, ti.f32, shape=())
    vec = ti.types.ndarray(ti.math.vec3, 1)

    @ti.kernel
    def move(p: vec, height: ti.f32):
        for i in range(p.shape[0]):
            force[i] = ti.math.vec3(0.0)
            if i >= top:
                p[i][2] = height + ti.cast(i == top + 3, ti.f32)

    @ti.kernel
    def consumers(p: vec):
        origin = ti.math.vec3(0.25, 0.125, 0.25)
        contact = tree.closest_point(origin, p)
        s.scatter_add(contact, ti.math.vec3(1, 2, 3), force)
        ray = tree.ray_cast(origin, ti.math.vec3(0, 0, 2), p, 0.0, 2.0)
        xyz = s.interpolate(ray, p)
        out[None] = ti.Vector([contact.face, ray.face, ray.index, ray.t, xyz.x, xyz.y, xyz.z, ray.front_facing])

    g = ti.graph.GraphBuilder()
    arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "pos", ti.math.vec3, ndim=1)
    g.dispatch(move, arg, ti.graph.Arg(ti.graph.ArgKind.SCALAR, "h", ti.f32))
    tree.append_refit(g, arg)
    g.dispatch(consumers, arg)
    graph = g.compile()
    source = s.source_face.to_numpy()
    for h in (2.0, 0.375, 2.0):
        graph.run({"pos": pos, "h": h})
        row = out.to_numpy()
        assert row[0] == (5 if h == 2 else 7)
        assert row[1] == source[int(row[2])] == 7 and row[2] != row[1]
        np.testing.assert_allclose(row[3:], [(h - 0.25) / 2, 0.25, 0.125, h, 1.0])
        np.testing.assert_array_equal(force.to_numpy().sum(0), [1, 2, 3])


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_ray_returns_to_distant_pending_sibling():
    # Only the first and last leaves overlap the ray. The nearer triangle
    # misses, so the walk must return to the other half of the heap.
    n = 64
    tri = np.tile(np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1]], np.float32), (n, 1, 1))
    tri[1:-1, :, 0] += 3
    tri[-1, :, :2] *= 2
    tri[-1, :, 2] = 0.5
    mesh = ti.Mesh(tri.reshape(-1, 3), np.arange(n * 3).reshape(n, 3))
    tree = mesh.faces.build_bvh(mesh.positions)
    tree._order.from_numpy(np.arange(n, dtype=np.int32))
    tree.refit(mesh.positions)

    @ti.kernel
    def query(limit: ti.f32) -> ti.math.ivec2:
        o, d = ti.math.vec3(0.75, 0.75, 2), ti.math.vec3(0, 0, -1)
        hit = tree.ray_cast(o, d, mesh.positions, 0.0, limit)
        blocked = tree.occluded(o, d, mesh.positions, 0.0, limit)
        return ti.math.ivec2(hit.face, ti.cast(blocked, ti.i32))

    np.testing.assert_array_equal(query(1.5).to_numpy(), [n - 1, 1])
    np.testing.assert_array_equal(query(1.25).to_numpy(), [-1, 0])

    # Every sibling now passes the box test, but all nearer triangles
    # still miss. Exhaust the pending mask or hit exactly at the endpoint.
    tri[1:-1] = tri[0]
    mesh.positions.from_numpy(tri.reshape(-1, 3))
    tree.refit(mesh.positions)
    np.testing.assert_array_equal(query(1.5).to_numpy(), [n - 1, 1])
    np.testing.assert_array_equal(query(1.25).to_numpy(), [-1, 0])


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_parallel_axes_on_closed_slab_and_negative_interval():
    tri = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    mesh = ti.Mesh(np.vstack([tri, tri + np.array([3, 0, 0], np.float32)]), [[0, 1, 2], [3, 4, 5]])
    tree = mesh.faces.build_bvh(mesh.positions)

    @ti.kernel
    def query(o: ti.math.vec3, d: ti.math.vec3, upper: ti.f32) -> ti.math.ivec2:
        hit = tree.ray_cast(o, d, mesh.positions, -1.0, upper)
        blocked = tree.occluded(o, d, mesh.positions, -1.0, upper)
        return ti.math.ivec2(hit.face, ti.cast(blocked, ti.i32))

    before = np.nextafter(np.float32(3), np.float32(0))
    for d in ([0.0, -0.0, 1.0], [-0.0, 0.0, 1.0]):
        for x, y, face in [(0, 0.5, 0), (3, 0.5, 1), (4, 0, 1), (before, 0.5, -1), (0, -0.5, -1)]:
            np.testing.assert_array_equal(query([x, y, 1], d, -1.0).to_numpy(), [face, int(face >= 0)])
        # The padded traversal interval must not extend triangle acceptance.
        above = np.nextafter(np.float32(1), np.float32(2))
        np.testing.assert_array_equal(query([0, 0.5, above], d, 0.0).to_numpy(), [-1, 0])
