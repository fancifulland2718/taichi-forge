"""Contracts for bounded sparse lookup on integer grids."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.graph._ir import GraphAccess
from tests import test_utils


def buffers(n=4, m=4, k=1, dim=2, c=4):
    return dict(
        sources=ti.ndarray(ti.i32, (n, dim + 1)), queries=ti.ndarray(ti.i32, (m, dim + 1)),
        shifts=ti.ndarray(ti.i32, (k, dim)), offsets=ti.ndarray(ti.i32, m + 1),
        columns=ti.ndarray(ti.i32, c), slots=ti.ndarray(ti.i32, c),
        workspace=ti.ndarray(ti.i32, 3 * n), status=ti.ndarray(ti.i32, 1),
        source_extent=ti.DeviceExtent(n), query_extent=ti.DeviceExtent(m), extent=ti.DeviceExtent(c),
    )


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_grid_lookup_bindings():
    a = buffers()
    for change in (
        dict(sources=a["queries"]), dict(slots=a["columns"]), dict(upstream_status=a["status"]),
        dict(source_extent=a["query_extent"]), dict(extent=a["source_extent"]), dict(query_extent=None),
        dict(shifts=ti.ndarray(ti.u32, (1, 2))), dict(shifts=ti.ndarray(ti.i32, (1, 4))),
        dict(queries=ti.ndarray(ti.i32, (4, 4))), dict(workspace=ti.ndarray(ti.i32, 11)),
        dict(offsets=ti.ndarray(ti.i32, 4)), dict(source_extent=ti.DeviceExtent(3)),
    ):
        with pytest.raises((ValueError, TypeError)):
            ti.geometry.device_grid_lookup(**dict(a, **change))
    for name in ("source_extent", "query_extent", "extent"):
        with pytest.raises(ValueError, match="byte range"):
            ti.geometry.device_grid_lookup(**dict(a, **{name: ti.DeviceExtent(2**29)}))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_grid_lookup_identity():
    plans = set()
    for a in (
        buffers(), buffers(n=3), buffers(m=2), buffers(k=2), buffers(dim=3), buffers(c=3),
        dict(buffers(), upstream_status=ti.ndarray(ti.i32, 1)),
    ):
        b = ti.graph.GraphBuilder()
        b.device_grid_lookup(**a)
        with closing(b.compile()) as graph:
            op = graph._spec.nodes[0].executable
            plans.add(op.graph_physical_plan_id)
            reads = ("sources", "queries", "shifts", "source_state", "query_state", "upstream_status")
            for effect in op.resource_effects:
                key = effect.resource.removeprefix("fixed_device_grid_lookup_")
                assert effect.access == (GraphAccess.READ if key in reads else GraphAccess.WRITE)
    assert len(plans) == 7


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_grid_lookup_full_bucket():
    # Find four distinct source rows and one absent row in bucket zero.
    values = []
    for cell in range(256):
        h = (cell * 16777619) & 0xFFFFFFFF
        h = ((h ^ (h >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
        if (h ^ (h >> 15)) % 8 == 0:
            values.append([0, cell, 0])
        if len(values) == 5:
            break
    a = buffers()
    a["shifts"].fill(0)
    a["sources"].from_numpy(np.array(values[:4], np.int32))
    a["queries"].from_numpy(np.array([values[4], values[3], values[0], values[2]], np.int32))
    for key in ("source_extent", "query_extent"):
        a[key].state.from_numpy(np.array([4, 0], np.int32))
    b = ti.graph.GraphBuilder()
    b.device_grid_lookup(**a)
    with closing(b.compile()) as graph:
        bound = graph.bind({})
        for last in (values[3], values[0], values[3]):
            a["sources"].from_numpy(np.array(values[:3] + [last], np.int32))
            graph.submit(bound).wait()
            bad = last == values[0]
            assert a["status"][0] == int(bad)
            assert a["extent"].state.to_numpy().tolist() == ([0, 1] if bad else [3, 0])
            assert a["offsets"].to_numpy().tolist() == ([0] * 5 if bad else [0, 0, 1, 2, 3])
            assert a["columns"].to_numpy().tolist() == ([-1] * 4 if bad else [3, 0, 2, -1])
            assert a["slots"].to_numpy().tolist() == ([-1] * 4 if bad else [0, 0, 0, -1])
