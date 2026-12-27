"""Storage, plan identity and structural capacity for CSR combinations and elimination."""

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
                extent=ti.DeviceExtent(4), coefficients=ti.ndarray(dtype, 2), cols=2)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_combine_contract():
    a = buffers()
    for change in (
        dict(left=a["right"]), dict(left=a["out"]), dict(right_extent=a["extent"]),
        dict(left_extent=a["right_extent"]), dict(left_status=a["status"]), dict(right_status=a["status"]),
        dict(right=(a["right"][0], a["left"][1], a["right"][2])),
        dict(right=triple(dtype=ti.f64)), dict(out=triple(cap=3)), dict(right=triple(n=3)),
        dict(out=triple(n=1)), dict(cols=0), dict(cols=True), dict(left_extent=ti.DeviceExtent(2**29)),
        dict(left_status=ti.ndarray(ti.i32, 2)), dict(extent=None), dict(coefficients=ti.ndarray(ti.f32, 1)),
        dict(coefficients=ti.ndarray(ti.f64, 2)), dict(coefficients=a["out"][2]),
    ):
        with pytest.raises((TypeError, ValueError)):
            ti.linalg.device_csr_combine(**dict(a, **change))


def elimination():
    return dict(source=triple(), source_extent=ti.DeviceExtent(4), rhs=ti.ndarray(ti.f32, 2),
                fixed=ti.ndarray(ti.i32, 2), prescribed=ti.ndarray(ti.f32, 2), out=triple(),
                out_rhs=ti.ndarray(ti.f32, 2), extent=ti.DeviceExtent(4), status=ti.ndarray(ti.i32, 1))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_elimination_contract():
    a = elimination()
    for change in (
        dict(out=a["source"]), dict(rhs=a["out_rhs"]), dict(prescribed=a["rhs"]),
        dict(fixed=a["extent"].state), dict(upstream_status=a["status"]), dict(extent=a["source_extent"]),
        dict(prescribed=ti.ndarray(ti.f64, 2)), dict(rhs=ti.ndarray(ti.f32, 3)),
        dict(fixed=ti.ndarray(ti.f32, 2)), dict(out_rhs=ti.ndarray(ti.f32, 1)),
        dict(out=triple(n=3)), dict(source_extent=ti.DeviceExtent(2)),
    ):
        with pytest.raises((TypeError, ValueError)):
            ti.linalg.device_csr_eliminate(**dict(a, **change))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_system_identity():
    plans = set()
    a, e = buffers(), elimination()
    variants = [
        a, buffers(ti.f64), dict(a, cols=3), dict(a, left_status=ti.ndarray(ti.i32, 1)),
        dict(a, right_status=ti.ndarray(ti.i32, 1)), dict(a, out=triple(cap=3), extent=ti.DeviceExtent(3)),
        e, dict(e, upstream_status=ti.ndarray(ti.i32, 1)), dict(e, source=triple(cap=3), source_extent=ti.DeviceExtent(3)),
    ]
    for params in variants:
        b = ti.graph.GraphBuilder()
        if "left" in params:
            b.device_csr_combine(**params)
        else:
            b.device_csr_eliminate(**params)
        with closing(b.compile()) as graph:
            op = graph._spec.nodes[0].executable
            plans.add(op.graph_physical_plan_id)
            assert op.exclusive_graph_submission
            for effect in op.resource_effects:
                name = effect.resource.removeprefix("fixed_" + op.debug_info["kind"] + "_")
                output = name in ("offsets", "columns", "values", "state", "status", "out_rhs")
                assert effect.access == (GraphAccess.WRITE if output else GraphAccess.READ)
    assert len(plans) == len(variants)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_full_union():
    a = buffers()
    a.update(out=triple(cap=1), extent=ti.DeviceExtent(1))
    for side in ("left", "right"):
        offsets, columns, values = a[side]
        offsets.from_numpy(np.array([0, 4, 4], np.int32))
        columns.fill(0)
        values.fill(1)
        a[side + "_extent"].state.from_numpy(np.array([4, 0], np.int32))
    for value, expected, code in ((1, 8, 0), (2**126, 0, 4), (0, 0, 0), (-1, -8, 0)):
        a["coefficients"].fill(float(value))
        ti.linalg.device_csr_combine(**a)
        assert a["status"][0] == code
        assert a["extent"].state.to_numpy().tolist() == ([0, 1] if code else [1, 0])
        assert a["out"][1][0] == (-1 if code else 0)
        assert a["out"][2][0] == expected
