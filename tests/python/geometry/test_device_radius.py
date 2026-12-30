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
        dict(squared_distances=ti.ndarray(ti.f32, 2)), dict(squared_distances=ti.ndarray(ti.f64, 1)),
    ):
        with pytest.raises((ValueError, TypeError)):
            ti.geometry.device_radius(**dict(args, **replacement))
    with pytest.raises(ValueError, match="byte range"):
        ti.geometry.device_radius(**dict(args, extent=ti.DeviceExtent(2**28)), squared_distances=ti.ndarray(ti.f64, 2))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_radius_identity_and_access():
    args = inputs()
    ids = set()
    for change in (
        {}, dict(radius=0.75), dict(closed=False), dict(unordered=True),
        dict(radii=ti.ndarray(ti.f32, 2)), dict(squared_distances=ti.ndarray(ti.f64, 2)),
    ):
        builder = ti.graph.GraphBuilder()
        builder.device_radius(**dict(args, **change))
        with closing(builder.compile()) as graph:
            node = graph._spec.nodes[0].executable
            ids.add(node.graph_physical_plan_id)
            assert node.debug_info["squared_distances"] == ("squared_distances" in change)
            for effect in node.resource_effects:
                key = effect.resource.removeprefix("fixed_device_radius_")
                read = key in ("positions", "groups", "sources", "radii")
                assert effect.access == (GraphAccess.READ if read else GraphAccess.WRITE)
    assert len(ids) == 6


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


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_device_radius_squared_distances():
    a = inputs()
    a["groups"].fill(0)
    a["sources"].from_numpy(np.array([1, -1], np.int32))
    d2 = ti.ndarray(ti.f64, 2)
    for x in (0.1, 0.0, 1.0, 1.5, np.inf, 0.5):
        positions = np.array([[0, 0], [x, 0]], np.float32)
        a["positions"].from_numpy(positions)
        ti.geometry.device_radius(**a)
        plain = {k: a[k].to_numpy() for k in ("offsets", "neighbors", "status")}
        ti.geometry.device_radius(**a, squared_distances=d2)
        for k, expected in plain.items():
            np.testing.assert_array_equal(a[k].to_numpy(), expected)
        expected = float(positions[1, 0]) ** 2 if x <= 1 else np.inf
        np.testing.assert_array_equal(d2.to_numpy(), [expected, expected])


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_device_radius_rectangular_distances():
    a = inputs()
    q = ti.ndarray(ti.f32, (2, 2)), ti.ndarray(ti.i32, 2), ti.ndarray(ti.i32, 2)
    rows = ti.DeviceExtent(2)
    workspace = ti.geometry.device_radius_workspace_size(2, 2, query_capacity=2)
    d2 = ti.ndarray(ti.f64, 2)
    a.update(query=q, query_extent=rows, workspace=ti.ndarray(ti.i32, workspace), squared_distances=d2,
             radii=ti.ndarray(ti.f32, 2), query_radii=ti.ndarray(ti.f32, 2))
    a["positions"].from_numpy(np.array([[0.25, 0.5], [0, 0]], np.float32))
    a["groups"].fill(0)
    a["sources"].from_numpy(np.array([1, -1], np.int32))
    a["radii"].fill(0.5)
    a["query_radii"].fill(0.5)
    q[0].from_numpy(np.array([[0, 0], [0.75, 0.25]], np.float32))
    q[1].fill(0)
    q[2].from_numpy(np.array([0, 1], np.int32))

    # The first row's farthest edge is first. Adding a second row overflows.
    for count, code in ((1, 0), (2, 3), (1, 0)):
        rows.set(count)
        ti.geometry.device_radius(**a)
        assert a["status"][0] == code
        assert a["neighbors"].to_numpy().tolist() == ([-1, -1] if code else [0, 1])
        np.testing.assert_array_equal(d2.to_numpy(), [np.inf, np.inf] if code else [0.3125, 0])
    a["query_radii"].fill(0)
    ti.geometry.device_radius(**a)
    assert a["status"][0] == 0
    assert a["neighbors"].to_numpy().tolist() == [1, -1]
    np.testing.assert_array_equal(d2.to_numpy(), [0, np.inf])


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_device_radius_large_prefix_id_checks_and_recovery():
    # Use the large GPU schedule with invalid inactive tails on both sides.
    n = 513
    a = inputs()
    positions = np.full((n, 2), np.inf, np.float32)
    positions[:4] = [[1, 0], [-1, 0], [0.5, 0], [0, 0]]
    groups = np.zeros(n, np.int32)
    groups[3] = 1
    ids = np.arange(n, dtype=np.int32)
    src, query = ti.DeviceExtent(n), ti.DeviceExtent(3)
    src.set(4)
    query.set(2)
    q = ti.ndarray(ti.f32, (3, 2)), ti.ndarray(ti.i32, 3), ti.ndarray(ti.i32, 3)
    q[0].from_numpy(np.array([[0, 0], [5, 0], [np.nan, 0]], np.float32))
    q[1].fill(0)
    q[2].from_numpy(np.array([0, 1, 0], np.int32))
    size = ti.geometry.device_radius_workspace_size(n, 2, query_capacity=3)
    a.update(positions=ti.ndarray(ti.f32, (n, 2)), groups=ti.ndarray(ti.i32, n), sources=ti.ndarray(ti.i32, n),
             offsets=ti.ndarray(ti.i32, 4), neighbors=ti.ndarray(ti.i32, 4), squared_distances=ti.ndarray(ti.f64, 4),
             workspace=ti.ndarray(ti.i32, size), extent=ti.DeviceExtent(4), source_extent=src,
             query=q, query_extent=query, upstream_status=ti.ndarray(ti.i32, 1))
    a["positions"].from_numpy(positions)
    a["groups"].from_numpy(groups)
    a["sources"].from_numpy(ids)
    a["upstream_status"].fill(0)

    def check(code):
        ti.geometry.device_radius(**a)
        assert a["status"][0] == code
        assert a["extent"].state.to_numpy().tolist() == ([0, 1] if code else [3, 0])
        assert a["offsets"].to_numpy().tolist() == ([0] * 4 if code else [0, 3, 3, 3])
        assert a["neighbors"].to_numpy().tolist() == ([-1] * 4 if code else [1, 2, 0, -1])
        expected = [np.inf] * 4 if code else [1.0, 0.25, 1.0, np.inf]
        np.testing.assert_array_equal(a["squared_distances"].to_numpy(), expected)

    check(0)
    a["sources"][3] = 0  # Same ID, distinct groups.
    check(0)
    a["sources"][2] = 0
    check(1)
    a["sources"][2] = 2
    q[2][1] = 0
    check(1)
    q[2][1] = -1
    check(0)
    src.set(5)
    check(1)
    a["upstream_status"].fill(42)
    check(5)
    a["upstream_status"].fill(0)
    src.set(4)
    check(0)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_device_radius_staged_cross_query_reuses_output():
    # Query rows outnumber source points. The temporary index is the
    # source row, not its user label, and cannot survive a shorter replay.
    a = inputs()
    rows = 513
    capacity = 2 * rows + 1
    active = ti.DeviceExtent(rows)
    q = ti.ndarray(ti.f32, (rows, 2)), ti.ndarray(ti.i32, rows), ti.ndarray(ti.i32, rows)
    a["positions"].from_numpy(np.array([[0, 0], [4, 0]], np.float32))
    a["groups"].fill(0)
    a["sources"].from_numpy(np.array([43, 57], np.int32))
    indices = np.arange(rows, dtype=np.int32)
    positions = np.zeros((rows, 2), np.float32)
    positions[:, 0] = np.where(indices % 2, 3.5, 0.25)
    q[0].from_numpy(positions)
    q[1].fill(0)
    q[2].from_numpy(indices)
    size = ti.geometry.device_radius_workspace_size(2, 2, query_capacity=rows)
    a.update(query=q, query_extent=active, offsets=ti.ndarray(ti.i32, rows + 1),
             neighbors=ti.ndarray(ti.i32, capacity), squared_distances=ti.ndarray(ti.f64, capacity),
             extent=ti.DeviceExtent(capacity), workspace=ti.ndarray(ti.i32, size))

    for count in (rows, 114, 0, rows):
        active.set(count)
        ti.geometry.device_radius(**a)
        assert a["status"][0] == 0
        np.testing.assert_array_equal(a["offsets"].to_numpy(), np.minimum(np.arange(rows + 1), count))
        expected = np.full(capacity, -1, np.int32)
        expected[:count] = indices[:count] % 2
        np.testing.assert_array_equal(a["neighbors"].to_numpy(), expected)
        ds = np.where(expected == -1, np.inf, np.where(expected == 0, 0.0625, 0.25))
        np.testing.assert_array_equal(a["squared_distances"].to_numpy(), ds)
