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


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_radius_prefix_layouts():
    args = inputs()
    source, query = ti.DeviceExtent(2), ti.DeviceExtent(3)
    points, groups, ids = ti.ndarray(ti.f32, (3, 2)), ti.ndarray(ti.i32, 3), ti.ndarray(ti.i32, 3)
    args.update(
        source_extent=source, query=(points, groups, ids), query_extent=query,
        workspace=ti.ndarray(ti.i32, 19), offsets=ti.ndarray(ti.i32, 4), upstream_status=ti.ndarray(ti.i32, 1),
    )
    for replacement in (
        dict(unordered=True), dict(query=None), dict(query_extent=source), dict(query=(points, ids, ids)),
        dict(radii=ti.ndarray(ti.f32, 2)), dict(source_extent=args["extent"]), dict(upstream_status=args["status"]),
        dict(offsets=ti.ndarray(ti.i32, 3)), dict(workspace=ti.ndarray(ti.i32, 10)),
    ):
        with pytest.raises((TypeError, ValueError)):
            ti.geometry.device_radius(**dict(args, **replacement))
    with pytest.raises(ValueError):
        ti.geometry.device_radius_workspace_size(1, 2, query_capacity=2**29)

    # More query rows than source rows. Either extent can be omitted independently.
    args["positions"].fill(0)
    args["groups"].fill(0)
    args["sources"].from_numpy(np.array([0, 1], np.int32))
    args["upstream_status"].fill(0)
    points.fill(0)
    groups.from_numpy(np.array([0, 1, 0], np.int32))
    ids.from_numpy(np.array([0, 0, 1], np.int32))
    source.set(1)
    query.set(1)
    plans = set()
    for change, expected in (
        ({}, [0, 1, 1, 1]), (dict(source_extent=None), [0, 2, 2, 2]), (dict(query_extent=None), [0, 1, 1, 2]),
    ):
        builder = ti.graph.GraphBuilder()
        builder.device_radius(**dict(args, **change))
        with closing(builder.compile()) as graph:
            node = graph._spec.nodes[0].executable
            plans.add(node.graph_physical_plan_id)
            for effect in node.resource_effects:
                key = effect.resource.removeprefix("fixed_device_radius_")
                write = key in ("offsets", "neighbors", "workspace", "state", "status")
                assert effect.access == (GraphAccess.WRITE if write else GraphAccess.READ)
            bound = graph.bind({})
            graph.submit(bound).wait()
            assert args["status"][0] == 0
            assert args["offsets"].to_numpy().tolist() == expected
    assert len(plans) == 3
    for bad in ((4, 0), (-1, 0), (1, -1)):
        query.state.from_numpy(np.array(bad, np.int32))
        ti.geometry.device_radius(**args)
        assert args["status"][0] == 4 and args["extent"].state[1] == 1
        assert args["offsets"].to_numpy().tolist() == [0] * 4
        assert query.state.to_numpy().tolist() == list(bad)
