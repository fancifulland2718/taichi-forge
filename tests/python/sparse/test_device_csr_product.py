"""Storage, plan identity and structural capacity for mutable CSR composition."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.graph._ir import GraphAccess
from tests import test_utils


def triple(n=2, cap=4, dtype=ti.f32):
    return ti.ndarray(ti.i32, n + 1), ti.ndarray(ti.i32, cap), ti.ndarray(dtype, cap)


def buffers(dtype=ti.f32):
    return dict(left=triple(dtype=dtype), right=triple(dtype=dtype), out=triple(dtype=dtype),
                status=ti.ndarray(ti.i32, 1), left_extent=ti.DeviceExtent(4), right_extent=ti.DeviceExtent(4),
                extent=ti.DeviceExtent(4), left_cols=2, right_cols=2)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_product_contract():
    a = buffers()
    for change in (
        dict(left=a["right"]), dict(left=a["out"]), dict(right_extent=a["extent"]),
        dict(left_extent=a["right_extent"]), dict(left_status=a["status"]), dict(right_status=a["status"]),
        dict(right=(a["right"][0], a["left"][1], a["right"][2])),
        dict(right=triple(dtype=ti.f64)), dict(out=triple(cap=3)), dict(right=triple(n=3)),
        dict(out=triple(n=1)), dict(right_cols=0), dict(left_cols=True), dict(transpose_right=1),
        dict(left_extent=ti.DeviceExtent(2**29)), dict(left_cols=2**29, transpose_left=True),
        dict(left_status=ti.ndarray(ti.i32, 2)), dict(extent=None),
    ):
        with pytest.raises((TypeError, ValueError)):
            ti.linalg.device_csr_product(**dict(a, **change))
    for diagonal in (ti.ndarray(ti.f32, 1), ti.ndarray(ti.f64, 2), None):
        with pytest.raises((TypeError, ValueError)):
            ti.linalg.device_csr_gram(a["left"], diagonal, a["out"], a["status"],
                                      source_extent=a["left_extent"], extent=a["extent"], cols=2)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_product_identity():
    plans = set()
    a = buffers()
    variants = [
        a, buffers(ti.f64), dict(a, transpose_left=True), dict(a, transpose_right=True),
        dict(a, right_cols=3), dict(a, left_status=ti.ndarray(ti.i32, 1)),
        dict(a, right_status=ti.ndarray(ti.i32, 1)), dict(a, out=triple(cap=3), extent=ti.DeviceExtent(3)),
    ]
    for params in variants + [None]:
        b = ti.graph.GraphBuilder()
        if params is None:
            b.device_csr_gram(a["left"], ti.ndarray(ti.f32, 2), a["out"], a["status"],
                              source_extent=a["left_extent"], extent=a["extent"], cols=2)
        else:
            b.device_csr_product(**params)
        with closing(b.compile()) as graph:
            op = graph._spec.nodes[0].executable
            plans.add(op.graph_physical_plan_id)
            assert op.exclusive_graph_submission
            for e in op.resource_effects:
                name = e.resource.removeprefix("fixed_device_csr_product_")
                output = name in ("offsets", "columns", "values", "state", "status")
                assert e.access == (GraphAccess.WRITE if output else GraphAccess.READ)
    assert len(plans) == len(variants) + 1


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_single_slot_product():
    a = buffers()
    a.update(out=triple(cap=1), extent=ti.DeviceExtent(1))
    for side in ("left", "right"):
        offsets, columns, values = a[side]
        offsets.from_numpy(np.array([0, 4, 4], np.int32))
        columns.fill(0)
        values.fill(1)
        a[side + "_extent"].state.from_numpy(np.array([4, 0], np.int32))
    for value, expected, code in ((1, 16, 0), (2**125, 0, 4), (0, 0, 0), (-1, -16, 0)):
        a["left"][2].fill(float(value))
        ti.linalg.device_csr_product(**a)
        assert a["status"][0] == code
        assert a["extent"].state.to_numpy().tolist() == ([0, 1] if code else [1, 0])
        assert a["out"][1][0] == (-1 if code else 0)
        assert a["out"][2][0] == expected
