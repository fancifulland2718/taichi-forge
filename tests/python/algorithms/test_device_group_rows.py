"""Storage, plan identity and collision cases for stable rows and voxel keys."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.graph._ir import GraphAccess
from tests import test_utils


def rows(width=3, groups=4, members=5):
    return dict(
        keys=ti.ndarray(ti.i32, (5, width)), unique=ti.ndarray(ti.i32, (groups, width)),
        offsets=ti.ndarray(ti.i32, groups + 1), members=ti.ndarray(ti.i32, members),
        inverse=ti.ndarray(ti.i32, 5), status=ti.ndarray(ti.i32, 1), extent=ti.DeviceExtent(5),
        group_extent=ti.DeviceExtent(groups), member_extent=ti.DeviceExtent(members),
    )


def points():
    return dict(
        positions=ti.ndarray(ti.f32, (5, 2)), groups=ti.ndarray(ti.i32, 5), sources=ti.ndarray(ti.i32, 5),
        keys=ti.ndarray(ti.i32, (5, 3)), status=ti.ndarray(ti.i32, 1), workspace=ti.ndarray(ti.i32, 15),
        extent=ti.DeviceExtent(5), radius=1.0,
    )


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_row_storage():
    a = rows()
    for change in (
        dict(keys=ti.ndarray(ti.i32, (5, 2))), dict(unique=ti.ndarray(ti.u32, (4, 3))),
        dict(members=a["inverse"]), dict(extent=a["member_extent"]), dict(upstream_status=a["status"]),
        dict(offsets=ti.ndarray(ti.i32, 4)), dict(extent=ti.DeviceExtent(4)), dict(group_extent=ti.DeviceExtent(3)),
    ):
        with pytest.raises((TypeError, ValueError)):
            ti.algorithms.device_group_rows(**dict(a, **change))
    for name in ("member_extent", "group_extent"):
        with pytest.raises(ValueError, match="byte range"):
            ti.algorithms.device_group_rows(**dict(a, **{name: ti.DeviceExtent(2**29)}))
    b = points()
    for change in (
        dict(groups=b["sources"]), dict(workspace=ti.ndarray(ti.i32, 14)), dict(keys=ti.ndarray(ti.i32, (5, 4))),
        dict(upstream_status=b["status"]), dict(extent=ti.DeviceExtent(6)), dict(radius=0), dict(radius=2**31),
    ):
        with pytest.raises((TypeError, ValueError)):
            ti.geometry.device_voxel_keys(**dict(b, **change))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_collision_chain():
    a = rows()
    # Choose four different complete keys routed to the same bucket.
    values = []
    for value in range(256):
        h = 2166136261
        for item in (0, 0, value):
            h = ((h ^ item) * 16777619) & 0xFFFFFFFF
        if (h ^ (h >> 16)) % 4 == 0:
            values.append(value)
        if len(values) == 4:
            break
    keys = np.zeros((5, 3), np.int32)
    keys[:, -1] = values + [values[0]]
    a["keys"].from_numpy(keys)
    a["extent"].state.from_numpy(np.array([5, 0], np.int32))
    ti.algorithms.device_group_rows(**a)
    assert a["status"][0] == 0
    assert np.array_equal(a["unique"].to_numpy(), keys[:4])
    assert a["offsets"].to_numpy().tolist() == [0, 2, 3, 4, 5]
    assert a["members"].to_numpy().tolist() == [0, 4, 1, 2, 3]
    assert a["inverse"].to_numpy().tolist() == [0, 1, 2, 3, 0]
    a["keys"].fill(0)
    ti.algorithms.device_group_rows(**a)
    assert a["group_extent"].state.to_numpy().tolist() == [1, 0]
    assert a["offsets"].to_numpy().tolist() == [0, 5, 5, 5, 5]
    assert a["members"].to_numpy().tolist() == list(range(5))


@test_utils.test(arch=ti.cpu, offline_cache=False, fast_math=False)
def test_voxel_rounding():
    a = points()
    a["extent"].state.from_numpy(np.array([2, 0], np.int32))
    a["positions"].from_numpy(np.array([[-1.5, 1], [-1, 1.5]] + [[0, 0]] * 3, np.float32))
    a["sources"].from_numpy(np.arange(5, dtype=np.int32))
    a["groups"].fill(-1)
    for radius, expected in ((1 + 2**-25, [[-1, -2, 1], [-1, -1, 1]]), (1 + 2**-23, [[-1, -1, 0]] * 2)):
        ti.geometry.device_voxel_keys(**dict(a, radius=radius))
        assert a["status"][0] == 0
        assert a["keys"].to_numpy().tolist() == expected + [[0, 0, 0]] * 3
    data = np.zeros((5, 2), np.float32)
    data.view(np.uint32)[0, 0] = 1
    a["positions"].from_numpy(data)
    assert a["positions"].to_numpy().view(np.uint32)[0, 0] == 1
    ti.geometry.device_voxel_keys(**a)
    assert a["status"][0] == 1
    assert not a["keys"].to_numpy().any()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_group_plan_contract():
    def identity(args):
        builder = ti.graph.GraphBuilder()
        voxel = "positions" in args
        if voxel:
            builder.device_voxel_keys(**args)
            writes = ("keys", "workspace", "status")
        else:
            builder.device_group_rows(**args)
            writes = ("unique", "offsets", "members", "inverse", "status", "group_state", "member_state")
        with closing(builder.compile()) as graph:
            op = graph._spec.nodes[0].executable
            for effect in op.resource_effects:
                prefix = "fixed_device_voxel_keys_" if voxel else "fixed_device_group_rows_"
                key = effect.resource.removeprefix(prefix)
                assert effect.access == (GraphAccess.WRITE if key in writes else GraphAccess.READ)
            return op.graph_physical_plan_id

    prior = ti.ndarray(ti.i32, 1)
    assert len({identity(a) for a in (
        rows(), rows(4), rows(groups=5), rows(members=4), dict(rows(), upstream_status=prior),
        points(), dict(points(), radius=2), dict(points(), upstream_status=prior),
    )}) == 8
    assert identity(points()) == identity(dict(points(), radius=1 + 2**-25))
