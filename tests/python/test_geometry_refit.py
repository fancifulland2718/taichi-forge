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
