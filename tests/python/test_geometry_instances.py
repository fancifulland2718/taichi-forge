import array

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.examples.features.mesh_instances import (
    Copies,
    rigid_poses,
    transform,
    update_boxes,
    upload,
    world_bounds,
)
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda, ti.vulkan]


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_shared_instances():
    assert ti.Mesh is ti.geometry.Mesh
    data = ti.geometry.SurfaceData.washer(0.4, 1.0, 0.125, 12)
    asset = Copies(data)
    a = np.repeat(np.eye(3, 4, dtype=np.float32)[None], 2, axis=0)
    # Coincident copies compete by reported depth, then global source face.
    b = a.copy()
    b[0, :2, :2] = [[0, -1], [1, 0]]
    b[0, 0, 3] = 4
    poses_a, poses_b = rigid_poses(a), rigid_poses(b)
    boxes = ti.ndarray(ti.f32, (2, 2, 3))
    q = upload([[x, 0.07, 1.125, 0, 0, -2, 0, 1, 0.5] for x in (0.65, 4.65, 0)])
    ids, values = ti.ndarray(ti.i32, (3, 4)), ti.ndarray(ti.f32, (3, 12))

    def trace(poses):
        asset.trace(poses, boxes, q, ids, values)
        return ids.to_numpy()

    update_boxes(poses_a, asset.local, boxes, 0, 2)
    initial = trace(poses_a)
    np.testing.assert_array_equal(initial[:, 0], [0, -1, -1])
    assert initial[0, 2] == 1 and initial[0, 3] == 2
    # Rebinding without updating the changed box loses a real hit.
    assert trace(poses_b)[1, 0] == -1
    update_boxes(poses_b, asset.local, boxes, 0, 1)
    changed = trace(poses_b)
    np.testing.assert_array_equal(changed[:, 0], [1, 0, -1])
    assert changed[0, 1] == initial[0, 1] + len(data.triangles)
    assert changed[1, 1] != initial[0, 1]
    np.testing.assert_allclose(values.to_numpy()[1, 9:12], [4.65, 0.07, 0.125], atol=1e-6)
    update_boxes(poses_a, asset.local, boxes, 0, 1)
    np.testing.assert_array_equal(trace(poses_a), initial)
    for invalid in (-1.0, 0.0, 1.5, np.inf, np.nan):
        b[0, 2, 2] = invalid
        with pytest.raises(ValueError):
            rigid_poses(b)


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_closed_instance_slabs():
    # The ray crosses the x slab despite a tiny, nonzero component.
    data = ti.geometry.SurfaceData.box([0.25, 0.5, 0.5])
    asset = Copies(data)
    poses = rigid_poses([np.eye(3, 4)])
    boxes = ti.ndarray(ti.f32, (1, 2, 3))
    update_boxes(poses, asset.local, boxes, 0, 1)
    o = np.nextafter(np.float32(-0.25), np.float32(-1))
    d = 2.0**-27
    rays = upload(
        [
            [o, 0.1, 6.5, dx, 0, -1, lo, hi, light]
            for dx, lo, hi, light in [(d, 0, 9, 5), (0, 0, 9, 9), (-d, 0, 9, 9), (d, 0, 3, 3), (d, 6, 6, 6)]
        ]
        + [[0, 0, 1.5, 0, 0, -1, 1, 1, 1], [0.25, 0, 1.5, 0, 0, -1, 0, 2, 1]]
    )
    ids, values = ti.ndarray(ti.i32, (7, 4)), ti.ndarray(ti.f32, (7, 12))
    asset.trace(poses, boxes, rays, ids, values)
    ans = ids.to_numpy()
    np.testing.assert_array_equal(ans[:, 0], [0, -1, -1, -1, 0, 0, 0])
    np.testing.assert_array_equal(ans[:, 2], [0, 0, 0, 0, 1, 1, 1])
    # Shared diagonal of the top face, reversed compact order.
    assert ans[5, 1] == 2
    assert values.to_numpy()[0, 0] == 6


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_box_graph_and_archive(tmp_path):
    x = np.float32(1024)
    y = x + np.float32(2051) * np.spacing(x)
    assert (x + y) * np.float32(0.5) - x - (y - x) * np.float32(0.5) > 0

    @ti.kernel
    def project(p: ti.types.ndarray(ti.f32, 3), dst: ti.types.ndarray(ti.f32, 2)):
        for i in range(p.shape[0]):
            r, b = transform(p, i)
            lo, hi = world_bounds(r, b, ti.math.vec3(x, 0, 0), ti.math.vec3(y, 1, 1))
            dst[i, 0], dst[i, 1] = lo.x, hi.x

    builder = ti.graph.GraphBuilder()
    builder.dispatch(
        project,
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "p", ti.f32, ndim=3),
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=2),
    )
    graph = builder.compile()
    pose = np.eye(3, 4, dtype=np.float32)[None]
    pose[0, 0, 3] = -x
    a = rigid_poses(pose)
    shifted = pose.copy()
    shifted[0, 0, 3] += 8
    b = rigid_poses(shifted)
    dst = ti.ndarray(ti.f32, (1, 2))

    def check(row, offset):
        low, high = row
        assert offset - 0.003 < low <= offset and offset + float(y - x) <= high < offset + float(y - x) + 0.003

    for p, offset in [(a, 0), (b, 8), (a, 0)]:
        project(p, dst)
        check(dst.to_numpy()[0], offset)
        graph.run(dict(p=p, dst=dst))
        check(dst.to_numpy()[0], offset)
    a.from_numpy(shifted)
    graph.run(dict(p=a, dst=dst))
    check(dst.to_numpy()[0], 8)
    arch = ti.cfg.arch
    if arch == ti.vulkan:
        module = ti.aot.Module()
    else:
        module = ti.aot.Module(artifact_format="ptx" if arch == ti.cuda else "bc")
    module.add_execution_plan("bounds", graph)
    artifact = tmp_path / "bounds.tcm"
    module.archive(str(artifact))
    with ti.aot.borrow_runtime() as rt, rt.load_module(str(artifact)) as loaded:
        inputs = dict(p=rt.ndarray("f32", (1, 3, 4)), dst=rt.ndarray("f32", (1, 2)))
        with loaded.prepare_execution("bounds", inputs) as run:
            for src, offset in [(pose, 0), (shifted, 8), (pose, 0)]:
                inputs["p"].write(array.array("f", src.ravel()))
                run()
                check(array.array("f", inputs["dst"].read()), offset)


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_rebase_before_inverse():
    # Two rays have distinct world origins but identical inverse f32 origins
    # in a poorly placed local frame. A larger world box cannot separate them.
    x = np.float32(1024)
    delta = np.float32(2**-16)
    assert x - delta == x + delta
    data = ti.geometry.SurfaceData.box([0.125, 0.25, 0.125])
    center = np.array([float(x) + 0.125, 0, 0])
    source = data.positions.astype(float) + center
    r, b = np.eye(3), np.array([-float(x), 0, 0])
    local = source - center
    pose = rigid_poses([np.column_stack((r, b + r @ center))])
    asset = Copies(ti.geometry.SurfaceData(local, data.triangles, data.uv, data.uv_indices, data.normal_indices))
    boxes = ti.ndarray(ti.f32, (1, 2, 3))
    update_boxes(pose, asset.local, boxes, 0, 1)
    rays = upload([[dx, 0.037, 1, 0, 0, -1, 0, 2, 1] for dx in (-delta, delta)])
    ids, values = ti.ndarray(ti.i32, (2, 4)), ti.ndarray(ti.f32, (2, 12))
    asset.trace(pose, boxes, rays, ids, values)
    np.testing.assert_array_equal(ids.to_numpy()[:, 0], [-1, 0])
    np.testing.assert_array_equal(ids.to_numpy()[:, 2], [0, 1])
    np.testing.assert_allclose(values.to_numpy()[1, 9:12], [delta, 0.037, 0.125], atol=1e-7)
