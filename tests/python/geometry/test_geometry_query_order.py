"""Independent query rows may be scheduled in Morton order."""

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


ARCHS = [ti.cpu, ti.cuda, ti.vulkan]


def _fixture():
    mesh = ti.Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]], [[0, 1, 2], [2, 1, 3]])
    x = np.random.default_rng(7).integers(-8, 25, size=(1025, 3)).astype(np.float32) / 16
    x[::9] = 0.5
    return mesh.positions, mesh.faces.build_bvh(mesh.positions), x


def _expected(x):
    keys = ti.geometry.morton30_numpy(np.clip(x * 1023, 0, 1023).astype(np.int32))
    return np.argsort(keys, kind="stable")


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_query_order_refresh_and_reuse():
    positions, tree, x = _fixture()
    a = ti.Vector.field(3, ti.f32, shape=len(x))
    b = ti.Vector.ndarray(3, ti.f32, shape=len(x))
    a.from_numpy(x)
    b.from_numpy(x[::-1].copy())
    leaves = tree._order.to_numpy()
    order = tree.build_query_order(a)
    assert order.count == len(x)
    out = ti.Vector.field(4, ti.f32, shape=len(x))
    rows = ti.field(ti.i32, shape=len(x))

    @ti.kernel
    def query(points: ti.types.ndarray(ti.math.vec3, 1), ordered: ti.template()):
        for lane in range(order.count):
            i = lane
            if ti.static(ordered):
                i = order.index(lane)
            h = tree.closest_point(points[i], positions)
            out[i] = ti.math.vec4(h.face, h.distance_squared, h.weights.x, h.weights.y)
            rows[lane] = i

    query(b, False)
    expected = out.to_numpy()
    # Even an order computed from old coordinates must cover every row.
    for points, values in ((None, x), (b, x[::-1]), (a, x)):
        if points is not None:
            order.update(points)
        out.fill(-1)
        query(b, True)
        np.testing.assert_array_equal(rows.to_numpy(), _expected(values))
        np.testing.assert_array_equal(out.to_numpy(), expected)
    np.testing.assert_array_equal(tree._order.to_numpy(), leaves)
    np.testing.assert_array_equal(a.to_numpy(), x)
    np.testing.assert_array_equal(b.to_numpy(), x[::-1])
    with pytest.raises(ValueError, match="query count"):
        order.update(ti.Vector.field(3, ti.f32, shape=len(x) - 1))
    with pytest.raises(TypeError, match="device query"):
        tree.build_query_order(x)
    with pytest.raises(TypeError, match="vec3f"):
        order.update(ti.ndarray(ti.f32, len(x)))


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_query_order_box_root_and_odd_lengths():
    boxes = ti.Vector.field(3, ti.f32, shape=2)
    boxes.fill(0)
    tree = ti.geometry.BoxIndex(boxes)
    q = ti.Vector.field(3, ti.f32, shape=3)
    points = np.array([[1, 0, 0], [0, 0, 0], [1, 0, 0]], np.float32)
    q.from_numpy(points)
    order = tree.build_query_order(q)
    np.testing.assert_array_equal(order._rows.to_numpy(), [0, 1, 2])
    for high in (1, -1):
        boxes[1] = [high] * 3
        tree.refit(boxes)
        order.update(q)
        expected = [1, 0, 2] if high == 1 else [0, 1, 2]
        np.testing.assert_array_equal(order._rows.to_numpy(), expected)


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_query_order_graph_writer_and_array_prefix():
    _, tree, x = _fixture()
    q = ti.Vector.field(3, ti.f32, shape=len(x))
    q.from_numpy(x)
    order = tree.build_query_order(q)
    rows = ti.field(ti.i32, shape=len(x))

    @ti.kernel
    def write(points: ti.types.ndarray(ti.math.vec3, 1)):
        for i in q:
            q[i] = points[i]

    @ti.kernel
    def read():
        for lane in rows:
            rows[lane] = order.index(lane)

    arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "points", ti.math.vec3, ndim=1)
    for fixed in (True, False):
        builder = ti.graph.GraphBuilder()
        if fixed:
            builder.dispatch(write, arg)
        order.append_update(builder, q if fixed else arg)
        builder.dispatch(read)
        graph = builder.compile()
        try:
            for values in ((x[::-1], x) if fixed else (x[::-1], x[:33], x[:1], np.vstack((x, x)), x)):
                points = ti.Vector.ndarray(3, ti.f32, shape=len(values))
                points.from_numpy(values.copy())
                graph.run({"points": points})
                expected = np.r_[_expected(values[:order.count]), np.arange(len(values), order.count)]
                np.testing.assert_array_equal(rows.to_numpy(), expected)
        finally:
            graph.close()
