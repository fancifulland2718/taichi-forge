"""Storage, plan identity and structural capacity for block assembly and MINRES."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.graph._ir import GraphAccess
from tests import test_utils


def triple(n=2, cap=4, dtype=ti.f32):
    return ti.ndarray(ti.i32, n + 1), ti.ndarray(ti.i32, cap), ti.ndarray(dtype, cap)


def buffers(dtype=ti.f32):
    return dict(
        a=triple(dtype=dtype), j=triple(1, dtype=dtype), h=triple(1, dtype=dtype), out=triple(3, dtype=dtype),
        a_extent=ti.DeviceExtent(4), j_extent=ti.DeviceExtent(4), h_extent=ti.DeviceExtent(4),
        extent=ti.DeviceExtent(4), status=ti.ndarray(ti.i32, 1),
    )


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_block_contract():
    a = buffers()
    for change in (
        dict(h=a["j"]), dict(out=a["a"]), dict(j_extent=a["extent"]), dict(h_extent=a["a_extent"]),
        dict(a_status=a["status"]), dict(j_status=a["status"]), dict(h_status=a["status"]),
        dict(j=triple()), dict(out=triple(4)), dict(h=triple(1, dtype=ti.f64)),
        dict(a=triple(cap=5)), dict(h_extent=None), dict(extent=ti.DeviceExtent(2**29)),
        dict(a_status=ti.ndarray(ti.i32, 2)), dict(j=(a["j"][0], a["a"][1], a["j"][2])),
    ):
        with pytest.raises((TypeError, ValueError)):
            ti.linalg.device_csr_symmetric_block(**dict(a, **change))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_block_identity():
    a = buffers()
    plans = set()
    variants = [
        a, buffers(ti.f64), dict(a, a_status=ti.ndarray(ti.i32, 1)), dict(a, j_status=ti.ndarray(ti.i32, 1)),
        dict(a, h_status=ti.ndarray(ti.i32, 1)), dict(a, j=triple(1, 3), j_extent=ti.DeviceExtent(3)),
        dict(a, out=triple(3, 7), extent=ti.DeviceExtent(7)), dict(a, a=triple(1), j=triple(2), h=triple(2)),
    ]
    for params in variants:
        b = ti.graph.GraphBuilder()
        b.device_csr_symmetric_block(**params)
        with closing(b.compile()) as graph:
            op = graph._spec.nodes[0].executable
            plans.add(op.graph_physical_plan_id)
            assert op.exclusive_graph_submission
            for effect in op.resource_effects:
                name = effect.resource.removeprefix("fixed_device_csr_block_")
                output = name in ("offsets", "columns", "values", "state", "status")
                assert effect.access == (GraphAccess.WRITE if output else GraphAccess.READ)
    assert len(plans) == len(variants)


def problem():
    rows, columns, values = triple()
    rows.from_numpy(np.array([0, 1, 2], np.int32))
    columns.from_numpy(np.array([1, 0, -1, -1], np.int32))
    values.fill(1)
    extent = ti.DeviceExtent(4)
    extent.state.from_numpy(np.array([2, 0], np.int32))
    return dict(row_offsets=rows, column_indices=columns, values=values, extent=extent, b=ti.ndarray(ti.f32, 2),
                x=ti.ndarray(ti.f32, 2), residual=ti.ndarray(ti.f32, 2), workspace=ti.ndarray(ti.f32, 8),
                limit=ti.ndarray(ti.i32, 1), status=ti.ndarray(ti.i32, 1), iterations=ti.ndarray(ti.i32, 1))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_minres_contract():
    a = problem()
    for change in (dict(workspace=ti.ndarray(ti.f32, 7)), dict(initial=a["x"]), dict(initial=a["b"]),
                   dict(preconditioner="jacobi"), dict(upstream_status=a["limit"])):
        with pytest.raises((TypeError, ValueError)):
            ti.linalg.device_csr_solve(**a, method="minres", **change)
    ids = set()
    for method in ("minres", "cg", "bicgstab"):
        with closing(ti.graph.GraphBuilder().device_csr_solve(**a, method=method).compile()) as graph:
            ids.add(graph._spec.nodes[0].executable.graph_physical_plan_id)
    assert len(ids) == 3


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_minres_cold_and_relative():
    a = problem()
    a["b"].from_numpy(np.array([1, 0], np.float32))
    for limit, relative, code, steps in ((0, 1.0, 0, 0), (1, 0.5, 1, 1), (2, 0, 0, 2)):
        a["limit"].fill(limit)
        ti.linalg.device_csr_solve(**a, method="minres", rtol=relative, atol=0)
        assert (a["status"][0], a["iterations"][0]) == (code, steps)
        assert a["x"].to_numpy().tolist() == ([0, 1] if steps == 2 else [0, 0])
        assert a["residual"].to_numpy().tolist() == ([0, 0] if steps == 2 else [1, 0])
