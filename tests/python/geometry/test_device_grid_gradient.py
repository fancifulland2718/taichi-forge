"""Contracts for physical gradient rows in sparse grid interpolation."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.graph._ir import GraphAccess
from tests import test_utils
from tests.python.geometry.test_device_grid_interpolation import buffers


def gradient(dim=2, c=2, v=4, n=1):
    return dict(buffers(n=n, v=v, dim=dim, c=c), offsets=ti.ndarray(ti.i32, n * (dim + 1) + 1),
                gradient_spacing=ti.ndarray(ti.f32, dim))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_gradient_bindings():
    a = gradient()
    for change in (
        dict(gradient_spacing=a["weights"]), dict(gradient_spacing=ti.ndarray(ti.i32, 2)),
        dict(gradient_spacing=ti.ndarray(ti.f32, 3)), dict(offsets=ti.ndarray(ti.i32, 2)),
        dict(upstream_status=a["status"]), dict(workspace=ti.ndarray(ti.i32, 11)),
    ):
        with pytest.raises((ValueError, TypeError)):
            ti.geometry.device_grid_interpolation(**dict(a, **change))
    with pytest.raises(ValueError, match="byte range"):
        ti.geometry.device_grid_interpolation(**dict(a, point_extent=ti.DeviceExtent(2**29 // 3 + 1)))

    plans = set()
    for params in (buffers(n=1, c=2), gradient(), gradient(dim=3), gradient(v=3), gradient(c=5),
                   gradient(n=2), dict(gradient(), basis="quadratic"), dict(gradient(), upstream_status=a["status"])):
        b = ti.graph.GraphBuilder()
        b.device_grid_interpolation(**params)
        with closing(b.compile()) as graph:
            op = graph._spec.nodes[0].executable
            plans.add(op.graph_physical_plan_id)
            effects = {e.resource.removeprefix("fixed_device_grid_interpolation_"): e.access for e in op.resource_effects}
            if "gradient_spacing" in params:
                assert effects["gradient_spacing"] == GraphAccess.READ
            else:
                assert "gradient_spacing" not in effects
            assert effects["weights"] == effects["node_state"] == GraphAccess.WRITE
    assert len(plans) == 8


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_gradient_knots():
    # A value-only query is still legal in the last cell with just one slot.
    a = buffers(n=1, v=1, dim=3, c=1)
    a["cells"].fill(2**31 - 1)
    a["fractions"].fill(0)
    a["point_extent"].state.from_numpy(np.array([1, 0], np.int32))
    ti.geometry.device_grid_interpolation(**a)
    assert a["status"][0] == 0 and a["weights"][0] == 1

    b = gradient(dim=3, c=7)
    b["fractions"].fill(0)
    b["gradient_spacing"].from_numpy(np.array([2, 1, 0.5], np.float32))
    b["point_extent"].state.from_numpy(np.array([1, 0], np.int32))
    for x in (0, 2**31 - 1, -2**31):
        b["cells"].fill(x)
        ti.geometry.device_grid_interpolation(**b)
        if x == 2**31 - 1:
            assert b["status"][0] == 2 and not b["weights"].to_numpy().any()
        else:
            assert b["status"][0] == 0
            assert b["columns"].to_numpy().tolist() == [0, 0, 1, 0, 2, 0, 3]
            assert b["weights"].to_numpy().tolist() == [1, -0.5, 0.5, -1, 1, -2, 2]


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_gradient_scale():
    # The unscaled center derivative times a transverse tail is below
    # the normal f32 range. Its physical coefficient is well represented.
    a = gradient(dim=2, c=27, v=9)
    a["point_extent"].state.from_numpy(np.array([1, 0], np.int32))
    a["cells"].fill(0)
    tiny = 2.0**-120
    a["fractions"].from_numpy(np.array([[tiny, 0.5 - 2**-10]], np.float32))
    builder = ti.graph.GraphBuilder()
    builder.device_grid_interpolation(**a, basis="quadratic")
    with closing(builder.compile()) as graph:
        bound = graph.bind({})
        for step in (tiny, 1.0, tiny):
            a["gradient_spacing"].from_numpy(np.array([step, 1], np.float32))
            graph.submit(bound).wait()
            if step == tiny:
                assert a["status"][0] == 0
                assert a["offsets"].to_numpy().tolist() == [0, 9, 18, 27]
                assert a["weights"][10] == -(2.0**-20)
            else:
                assert a["status"][0] == 2
                assert not a["weights"].to_numpy().any()
