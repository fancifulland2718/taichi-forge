"""Bounds, configuration and access contracts of the retained radius directory."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.graph._ir import GraphAccess
from tests import test_utils


def inputs():
    return dict(
        positions=ti.ndarray(ti.f32, (2, 2)), groups=ti.ndarray(ti.i32, 2), sources=ti.ndarray(ti.i32, 2),
        offsets=ti.ndarray(ti.i32, 3), neighbors=ti.ndarray(ti.i32, 2), status=ti.ndarray(ti.i32, 1),
        extent=ti.DeviceExtent(2), radius=1.0, workspace=ti.ndarray(ti.i32, 10),
    )


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_radius_bounds_and_aliases():
    args = inputs()
    for n, dim in ((0, 2), (2, 4), (2**27, 2)):
        with pytest.raises(ValueError):
            ti.geometry.device_radius_workspace_size(n, dim)
    for replacement in (
        dict(groups=args["sources"]), dict(neighbors=args["extent"].state), dict(extent=ti.DeviceExtent(3)),
        dict(radius=float("nan")), dict(radius=0), dict(closed=1), dict(workspace=ti.ndarray(ti.i32, 9)),
        dict(radii=ti.ndarray(ti.f64, 2)), dict(positions=ti.ndarray(ti.f32, (2, 4))),
        dict(extent=ti.DeviceExtent(2**29)),
    ):
        with pytest.raises((ValueError, TypeError)):
            ti.geometry.device_radius(**dict(args, **replacement))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_radius_identity_and_access():
    args = inputs()
    ids = set()
    for change in ({}, dict(radius=0.75), dict(closed=False), dict(unordered=True), dict(radii=ti.ndarray(ti.f32, 2))):
        builder = ti.graph.GraphBuilder()
        builder.device_radius(**dict(args, **change))
        with closing(builder.compile()) as graph:
            node = graph._spec.nodes[0].executable
            ids.add(node.graph_physical_plan_id)
            for effect in node.resource_effects:
                key = effect.resource.removeprefix("fixed_device_radius_")
                read = key in ("positions", "groups", "sources", "radii")
                assert effect.access == (GraphAccess.READ if read else GraphAccess.WRITE)
    assert len(ids) == 5


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_radius_default_and_repair():
    args = inputs()
    args["groups"].fill(0)
    args["sources"].from_numpy(np.array([1, -1], np.int32))
    for x, code in ((0, 0), (float("inf"), 1), (2.0**-140, 1), (1, 0)):
        host = np.zeros((2, 2), np.float32)
        if x == 2.0**-140:
            host.view(np.uint32)[1, 1] = 512  # Avoid narrowing a Python float under process flush-to-zero.
        else:
            host[1, 1] = x
        args["positions"].from_numpy(host)
        np.testing.assert_array_equal(args["positions"].to_numpy().view(np.uint32), host.view(np.uint32))
        ti.geometry.device_radius(**args)
        assert args["status"][0] == code, x
        assert args["neighbors"].to_numpy().tolist() == ([-1, -1] if code else [1, 0])
        assert args["extent"].state.to_numpy().tolist() == ([0, 1] if code else [2, 0])
