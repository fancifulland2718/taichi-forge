"""Device k nearest binding contracts and bounded selection."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.graph._ir import GraphAccess
from tests import test_utils


def inputs():
    return dict(
        positions=ti.ndarray(ti.f32, (3, 2)), groups=ti.ndarray(ti.i32, 3), sources=ti.ndarray(ti.i32, 3),
        offsets=ti.ndarray(ti.i32, 4), neighbors=ti.ndarray(ti.i32, 6), squared_distances=ti.ndarray(ti.f64, 6),
        status=ti.ndarray(ti.i32, 1), workspace=ti.ndarray(ti.i32, 9), extent=ti.DeviceExtent(6), k=2,
    )


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_knn_contract():
    a = inputs()
    for n, dim, rows in ((0, 2, None), (1, 4, 1), (1, 3, 0), (1, 2, 2**28)):
        with pytest.raises(ValueError):
            ti.geometry.device_knn_workspace_size(n, dim, query_capacity=rows)
    with pytest.raises(ValueError, match="byte range"):
        ti.geometry.device_knn(**dict(a, extent=ti.DeviceExtent(2**28)))
    for replacement in (
        dict(k=0), dict(k=True), dict(k=1.25), dict(k=2**30),
        dict(groups=a["sources"]), dict(source_extent=ti.DeviceExtent(4)), dict(query_extent=ti.DeviceExtent(3)),
        dict(squared_distances=ti.ndarray(ti.f32, 6)), dict(workspace=ti.ndarray(ti.i32, 8)),
        dict(query=(a["positions"], a["groups"], a["sources"])), dict(upstream_status=a["status"]),
    ):
        with pytest.raises((TypeError, ValueError)):
            ti.geometry.device_knn(**dict(a, **replacement))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_knn_plans_and_large_k():
    a = inputs()
    q = ti.ndarray(ti.f32, (3, 2)), ti.ndarray(ti.i32, 3), ti.ndarray(ti.i32, 3)
    plans = set()
    for change in (
        {}, dict(k=1), dict(source_extent=ti.DeviceExtent(3)), dict(query=q),
        dict(query=q, query_extent=ti.DeviceExtent(3)), dict(upstream_status=ti.ndarray(ti.i32, 1)),
    ):
        builder = ti.graph.GraphBuilder()
        builder.device_knn(**dict(a, **change))
        with closing(builder.compile()) as graph:
            node = graph._spec.nodes[0].executable
            plans.add(node.graph_physical_plan_id)
            for effect in node.resource_effects:
                key = effect.resource.removeprefix("fixed_device_knn_")
                write = key in ("offsets", "neighbors", "squared_distances", "state", "workspace", "status")
                assert effect.access == (GraphAccess.WRITE if write else GraphAccess.READ)
    assert len(plans) == 6

    # No rows*k allocation or product in the device prefix. Even the largest
    # supported k can use the six available slots for these three points.
    a["positions"].fill(0)
    a["groups"].fill(-1)
    a["sources"].from_numpy(np.array([0, 2**31 - 1, -(2**31)], np.int32))
    ti.geometry.device_knn(**dict(a, k=2**30 - 1))
    assert a["extent"].state.to_numpy().tolist() == [6, 0]
    assert a["neighbors"].to_numpy().tolist() == [2, 1, 2, 0, 0, 1]
    assert a["squared_distances"].to_numpy().tolist() == [0] * 6
    host = np.zeros((3, 2), np.float32)
    host.view(np.uint32)[2, 0] = 1
    a["positions"].from_numpy(host)
    assert a["positions"].to_numpy().view(np.uint32)[2, 0] == 1
    ti.geometry.device_knn(**a)
    assert a["status"][0] == 1
    assert a["extent"].state.to_numpy().tolist() == [0, 1]
    assert np.isposinf(a["squared_distances"].to_numpy()).all()
