import numpy as np
import pytest

import taichi_forge as ti
from benchmarks.geometry_refit import inspect
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda, ti.vulkan]


@test_utils.test(arch=ARCHS, offline_cache=False)
@pytest.mark.parametrize("tet", [False, True])
def test_graph_writers_and_rebuild(tet):
    report = inspect(tet)
    for path in ("jit", "graph"):
        for case in ("fixed", "swap", "deform"):
            for entry in report[path + "_" + case]:
                counters = entry["delta"]
                assert not any(k.startswith("transfer.") for k in counters)
                assert not counters.get("compiled", 0)
                assert not counters.get("synchronization.program_syncs", 0)
    if ti.cfg.arch in (ti.cuda, ti.vulkan):
        for case in ("graph_swap", "graph_deform"):
            assert any(entry["delta"].get("graph.replays", 0) > 0 for entry in report[case])
    assert report["expected"] != report["stale"]
    assert not any(k.startswith("transfer.") for k in report["device_rebuild"])


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_field_refit_and_stable_device_order():
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    # Non-power-of-two heap with tied Morton codes and nonidentity rows.
    mesh = ti.Mesh(x[[2, 0, 1]], np.tile([0, 1, 2], (5, 1)), vertex_map=[1, 2, 0])
    tree = mesh.faces.build_bvh(mesh.positions)
    initial = tree._order.to_numpy()
    tree.rebuild(mesh.positions, method="device")
    np.testing.assert_array_equal(tree._order.to_numpy(), initial)
    result = ti.field(ti.f32, shape=())

    @ti.kernel
    def query():
        hit = tree.closest_point(ti.math.vec3(0.25, 0.25, 0), mesh.positions)
        result[None] = hit.distance_squared

    builder = ti.graph.GraphBuilder()
    tree.append_refit(builder, mesh.positions)
    builder.dispatch(query)
    graph = builder.compile()
    for h in (2.0, 3.0, 1.0):
        mesh.positions.from_numpy(x[[2, 0, 1]] + np.array([0, 0, h], np.float32))
        graph.run({})
        assert result[None] == h * h
    with pytest.raises(ValueError, match="method"):
        tree.rebuild(mesh.positions, method="unknown")


@test_utils.test(arch=ARCHS, offline_cache=False)
@pytest.mark.parametrize("boxes,n", [(True, 9), (False, 127), (True, 128), (False, 257), (True, 4097)])
def test_refit_across_partial_levels(boxes, n):
    # Cover a complete workgroup and partial rows with leaves at two
    # depths, including trees that require multiple launches.
    rng = np.random.default_rng(721)
    values = rng.uniform(-2, 2, (n, 2 if boxes else 3, 3)).astype("f")
    if boxes:
        values.sort(axis=1)
        x = ti.Vector.field(3, ti.f32, shape=2 * n)
    else:
        x = ti.Vector.ndarray(3, ti.f32, shape=3 * n)
    x.from_numpy(values.reshape(-1, 3))
    if boxes:
        tree = ti.geometry.BoxIndex(x)
    else:
        mesh = ti.Mesh(x, np.arange(3 * n, dtype=np.int32).reshape(-1, 3))
        tree = mesh.faces.build_bvh(x)

    order = tree._order.to_numpy()
    builder = ti.graph.GraphBuilder()
    arg = x if boxes else ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.math.vec3, ndim=1)
    tree.append_refit(builder, arg)
    graph = builder.compile()
    for shift in (3.0, -5.0, 0.0):
        moved = values + np.float32(shift)
        x.from_numpy(moved.reshape(-1, 3))
        graph.run({} if boxes else {"x": x})
        for field, reduction in ((tree._lo, np.minimum), (tree._hi, np.maximum)):
            data = field.to_numpy()
            np.testing.assert_array_equal(data[n:], reduction.reduce(moved[order], axis=1))
            np.testing.assert_array_equal(data[1:n], reduction(data[2::2], data[3::2]))


@test_utils.test(arch=[ti.cuda, ti.vulkan], default_gpu_block_dim=64, offline_cache=False)
def test_refit_respects_configured_group_size():
    # A partially populated leaf row can share one block with its parents.
    # Crossing the configured width requires a separate leaf launch.
    width = ti.cfg.default_gpu_block_dim
    for n in (width - 1, width, width + 1):
        points = np.arange(9 * n, dtype=np.float32).reshape(-1, 3)
        x = ti.Vector.ndarray(3, ti.f32, shape=len(points))
        x.from_numpy(points)
        mesh = ti.Mesh(x, np.arange(len(points), dtype=np.int32).reshape(-1, 3))
        tree = mesh.faces.build_bvh(x)
        tasks = [t for t in tree._fit_array.task_manifest(x) if t.task_type == "range_for"]
        assert (len(tasks) == 1) == (n <= width)
        assert tasks[-1].source_block_size_explicit
        assert tasks[-1].selected_block_size <= width
        np.testing.assert_array_equal(tree._lo.to_numpy()[1], points.min(axis=0))
        np.testing.assert_array_equal(tree._hi.to_numpy()[1], points.max(axis=0))


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_rebuild_reuses_sort_bindings_across_geometry_changes():
    # Point boxes at integral coordinates and span 1023 give exact keys.
    # Repeating the coordinates also checks stable input row order.
    for n in (16, 19):
        points = np.zeros((n, 3), "f")
        points[:, 0] = (np.arange(n) % 5) * 80
        points[-1] = 1023
        boxes = ti.Vector.field(3, ti.f32, shape=2 * n)
        tree = ti.geometry.BoxIndex(boxes)
        order = tree._order
        plan = None
        for current in (points, points[::-1], points):
            boxes.from_numpy(np.repeat(current, 2, axis=0))
            tree.reorder(boxes)
            if plan is None:
                plan = tree._sort_plan
            assert tree._sort_plan is plan and tree._order is order
            assert (tree._rows is order) == (n == 16)
            keys = ti.geometry.morton30_numpy(current.astype("i"))
            expected = np.argsort(keys, kind="stable")
            expected = np.roll(expected, (1 << tree.depth) - n)
            np.testing.assert_array_equal(order.to_numpy(), expected)
            np.testing.assert_array_equal(tree._lo.to_numpy()[n:], current[expected])


@test_utils.test(arch=[ti.cuda, ti.vulkan], default_gpu_block_dim=64, fast_math=False, offline_cache=False)
def test_rebuild_extent_across_partial_groups():
    # Exercise even and odd pass counts. The only far corner is in the
    # partial last group on the first pass. Disabled boxes must not expand it.
    width = ti.cfg.default_gpu_block_dim
    for n in (width + 1, width * width + 1):
        points = np.zeros((n, 3), "f")
        points[:, 1] = np.arange(n) % 17
        points[-1] = 1023
        data = np.repeat(points, 2, axis=0)
        data[2, 0] = np.nan
        data[5, 2] = -1
        points[1:3] = 0
        x = ti.Vector.ndarray(3, ti.f32, shape=2 * n)
        x.from_numpy(data)
        tree = ti.geometry.BoxIndex(x)
        expected = np.argsort(ti.geometry.morton30_numpy(points.astype("i")), kind="stable")
        expected = np.roll(expected, (1 << tree.depth) - n)
        for _ in range(2):
            tree.reorder(x)
            np.testing.assert_array_equal(tree._order.to_numpy(), expected)
            np.testing.assert_array_equal(tree._lo.to_numpy()[1], np.zeros(3))
            np.testing.assert_array_equal(tree._hi.to_numpy()[1], np.full(3, 1023))

        data[::2, 1] = np.inf
        x.from_numpy(data)
        tree.reorder(x)
        np.testing.assert_array_equal(tree._order.to_numpy(), np.roll(np.arange(n), (1 << tree.depth) - n))
        assert np.isposinf(tree._lo.to_numpy()[1:]).all()
        assert np.isneginf(tree._hi.to_numpy()[1:]).all()


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_graph_rebuild_tracks_array_rebinding():
    # A partial bottom level requires the rotation after sorting.
    n = 1025
    faces = np.arange(3 * n, dtype=np.int32).reshape(n, 3)
    points = np.random.default_rng(401).random((3 * n, 3), dtype=np.float32)
    a, b = [ti.Vector.ndarray(3, ti.f32, shape=3 * n) for _ in range(2)]
    a.from_numpy(points)
    b.from_numpy(points[::-1].copy())
    tree = ti.Mesh(a, faces).faces.build_bvh(a)
    builder = ti.graph.GraphBuilder()
    arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.math.vec3, ndim=1)
    tree.append_rebuild(builder, arg)
    definition = builder.freeze()
    fields = (tree._order, tree._lo, tree._hi)

    def check(graph, binding=None):
        for x, other in ((a, b), (b, a), (a, b)):
            tree.rebuild(x, method="device")
            expected = [field.to_numpy() for field in fields]
            tree.rebuild(other, method="device")
            if binding is not None:
                binding.update(x=x)
                graph.run(binding)
            else:
                graph.run({"x": x})
            for field, ref in zip(fields, expected):
                np.testing.assert_array_equal(field.to_numpy(), ref)

    graph = definition.compile()
    try:
        check(graph)
    finally:
        graph.close()

    if ti.cfg.arch == ti.vulkan:
        catalog = definition.recipe_catalog()
        recipe = next(
            entry.recipe
            for entry in catalog.entries()
            if len(entry.recipe.fragments) == 1
            and entry.recipe.fragments[0].provider_namespace.endswith(".binding_frames")
        )
        with definition.materialize(recipe, provider_set=catalog.provider_set) as plan:
            check(plan.executor, plan.executor.bind({"x": b}))


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_graph_reorder_reads_current_box_field():
    # A complete leaf row sorts directly into the order field.
    n = 16
    boxes = ti.Vector.field(3, ti.f32, shape=2 * n)
    index = ti.geometry.BoxIndex(boxes)
    sign_field = ti.field(ti.f32, shape=())
    last = ti.field(ti.f32, shape=())

    @ti.kernel
    def update():
        for i in range(n):
            p = ti.math.vec3(sign_field[None] * (i % 5), 0, 0)
            boxes[2 * i], boxes[2 * i + 1] = p, p

    @ti.kernel
    def read_last():
        last[None] = index._lo[2 * n - 1].x

    builder = ti.graph.GraphBuilder()
    builder.dispatch(update)
    index.append_reorder(builder, boxes)
    builder.dispatch(read_last)
    assert not index._initial_order
    graph = builder.compile()
    try:
        for sign in (1, -1, 1):
            points = np.zeros((n, 3), np.float32)
            points[:, 0] = sign * (np.arange(n) % 5)
            sign_field[None] = sign
            graph.run({})
            assert last[None] == points[:, 0].max()
            expected = np.argsort(points[:, 0], kind="stable")
            np.testing.assert_array_equal(index._order.to_numpy(), expected)
            np.testing.assert_array_equal(index._lo.to_numpy()[n:], points[expected])
            np.testing.assert_array_equal(index._hi.to_numpy()[1], points.max(axis=0))
    finally:
        graph.close()
