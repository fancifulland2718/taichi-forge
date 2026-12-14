"""External boxes for opaque mesh copies and point/face broad phase.

Run with python -m taichi_forge.examples.features.box_candidates cpu.
"""

import sys

import numpy as np
import taichi_forge as ti

from taichi_forge.examples.features.mesh_instances import Copies, rigid_poses, transform, upload, world_bounds
from taichi_forge.geometry._index.box_index import _BoxIndex


@ti.kernel
def pose_boxes(
    poses: ti.types.ndarray(ti.f32, 3), local: ti.types.ndarray(ti.f32, 2), boxes: ti.types.ndarray(ti.math.vec3, 1)
):
    for i in range(poses.shape[0]):
        r, b = transform(poses, i)
        lo = ti.Vector([local[0, k] for k in ti.static(range(3))])
        hi = ti.Vector([local[1, k] for k in ti.static(range(3))])
        boxes[2 * i], boxes[2 * i + 1] = world_bounds(r, b, lo, hi)


@ti.kernel
def trace(
    asset: ti.template(),
    index: ti.template(),
    poses: ti.types.ndarray(ti.f32, 3),
    rays: ti.types.ndarray(ti.f32, 2),
    ids: ti.types.ndarray(ti.i32, 2),
    values: ti.types.ndarray(ti.f32, 2),
):
    """Same output as Copies.trace. Pose rows are compact, global faces use source IDs."""
    for q in range(rays.shape[0]):
        o = ti.Vector([rays[q, k] for k in ti.static(range(3))])
        d = ti.Vector([rays[q, k + 3] for k in ti.static(range(3))])
        start, stop, light = rays[q, 6], rays[q, 7], rays[q, 8]
        best, owner, face = ti.math.inf, -1, -1
        blocked, candidates = False, 0
        w, uv, normal, point = ti.math.vec3(0), ti.math.vec2(0), ti.math.vec3(0), ti.math.vec3(0)
        cursor = 1
        while cursor:
            item = index.next_ray(cursor, o, d, start, stop)
            cursor = item.cursor
            if item.row >= 0:
                candidates += 1
                r, b = transform(poses, item.row)
                p, v = r.transpose() @ (o - b), r.transpose() @ d
                hit = asset.tree.ray_cast(p, v, asset.x, start, stop)
                if hit.index >= 0:
                    source = item.source * asset.count + hit.face
                    if hit.t < best or (hit.t == best and source < face):
                        owner, face, best = item.source, source, hit.t
                        w, uv = hit.weights, asset.chart.texcoord(hit)
                        normal = (r @ asset.chart.normal(hit)).normalized()
                        point = r @ asset.mesh.faces.interpolate(hit, asset.x) + b
                if not blocked and item.near <= light:
                    blocked = asset.tree.occluded(p, v, asset.x, start, light)
        ids[q, 0], ids[q, 1] = owner, face
        ids[q, 2], ids[q, 3] = ti.cast(blocked, ti.i32), candidates
        values[q, 0] = best
        for k in ti.static(range(3)):
            values[q, k + 1], values[q, k + 6], values[q, k + 9] = w[k], normal[k], point[k]
        values[q, 4], values[q, 5] = uv.x, uv.y


@ti.kernel
def overlap(index: ti.template(), queries: ti.types.ndarray(ti.math.vec3, 1), result: ti.types.ndarray(ti.i32, 2)):
    """Return total count then as many source IDs as fit. Reject and retry overflowing rows."""
    for i in range(result.shape[0]):
        cursor, count = 1, 0
        while cursor:
            item = index.next_overlap(cursor, queries[2 * i], queries[2 * i + 1])
            cursor = item.cursor
            if item.row >= 0:
                count += 1
                if count < result.shape[1]:
                    result[i, count] = item.source
        result[i, 0] = count


@ti.kernel
def swept_faces(
    start: ti.types.ndarray(ti.math.vec3, 1),
    end: ti.types.ndarray(ti.math.vec3, 1),
    faces: ti.types.ndarray(ti.math.ivec3, 1),
    boxes: ti.types.ndarray(ti.math.vec3, 1),
):
    """Enclose linear vertex paths. Endpoint unions do not cover rotating bodies."""
    for i in range(faces.shape[0]):
        ids = faces[i]
        lo, hi = start[ids.x], start[ids.x]
        for j in ti.static(range(3)):
            lo = ti.min(lo, start[ids[j]], end[ids[j]])
            hi = ti.max(hi, start[ids[j]], end[ids[j]])
        boxes[2 * i], boxes[2 * i + 1] = lo, hi


def demo():
    asset = Copies(ti.geometry.SurfaceData.washer(0.36, 0.97, 0.13, 18))
    # The first ray passes through the near washer's hole into two coincident copies.
    a = np.repeat(np.eye(3, 4)[None], 3, axis=0)
    a[1:, 0, 3] = 0.6
    a[1:, 2, 3] = -1
    poses = rigid_poses(a)
    boxes = ti.Vector.ndarray(3, ti.f32, 6)
    pose_boxes(poses, asset.local, boxes)
    index = _BoxIndex(boxes, [8, 19, 3])
    rays = upload([[x, y, 1, 0, 0, -1, 0, 3, 1.3] for x, y in ((0, 0.031), (0.31, 0.48))])
    ids, values = ti.ndarray(ti.i32, (2, 4)), ti.ndarray(ti.f32, (2, 12))
    trace(asset, index, poses, rays, ids, values)
    print("owner, face, blocked, candidates", ids.to_numpy())
    np.testing.assert_array_equal(ids.to_numpy()[:, [0, 2]], [[3, 0], [8, 1]])

    # A different producer supplies two face boxes, padded only on the query side.
    faces = ti.Vector.ndarray(3, ti.f32, 4)
    triangles = ti.Vector.ndarray(3, ti.i32, 2)
    triangles.from_numpy(np.array([[0, 1, 2], [3, 4, 5]], "i"))
    start, end = [ti.Vector.ndarray(3, ti.f32, 6) for _ in range(2)]
    vertices = np.array([[x, y, z] for z in (0, 0.25) for x, y in ((0, 0), (1, 0), (0, 1))], "f")
    start.from_numpy(vertices)
    vertices[3:, 2] = 0.125
    end.from_numpy(vertices)
    swept_faces(start, end, triangles, faces)
    contact = _BoxIndex(faces, [17, 42])
    query = ti.Vector.ndarray(3, ti.f32, 2)
    query.from_numpy(np.array([[0.1, 0.1, 0], [0.2, 0.2, 0.125]], "f"))
    for capacity in (1, 2):
        out = ti.ndarray(ti.i32, (1, capacity + 1))
        overlap(contact, query, out)
        row = out.to_numpy()[0]
        assert row[0] == 2
        if row[0] <= capacity:
            assert sorted(row[1 : 1 + row[0]]) == [17, 42]
            print("face candidates", row[1 : 1 + row[0]])
            break
    else:
        raise RuntimeError("candidate capacity exhausted")


if __name__ == "__main__":
    ti.init(arch=getattr(ti, sys.argv[1] if len(sys.argv) > 1 else "cpu"), enable_fallback=False)
    demo()
