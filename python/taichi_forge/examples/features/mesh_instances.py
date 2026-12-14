"""One local washer BVH, several rigid poses. Run with python -m taichi_forge.examples.features.mesh_instances cpu."""

import sys

import numpy as np

import taichi_forge as ti


def upload(values):
    values = np.ascontiguousarray(values, np.float32)
    result = ti.ndarray(ti.f32, values.shape)
    result.from_numpy(values)
    return result


def rigid_poses(values):
    """Validate the stored [R | translation] rows at the host producer boundary."""
    p = np.asarray(values, np.float32)
    if p.ndim != 3 or p.shape[1:] != (3, 4) or not len(p) or not np.isfinite(p).all():
        raise ValueError("expected finite 3x4 poses")
    r = p[:, :, :3].astype(float)
    if np.max(abs(r @ r.transpose(0, 2, 1) - np.eye(3))) > 1e-6 or np.any(np.linalg.det(r) <= 0):
        raise ValueError("expected proper rotations")
    if np.max(abs(p)) > 1e12:
        raise ValueError("rebase the scene before upload")
    return upload(p)


@ti.func
def transform(poses: ti.template(), i):
    r = ti.Matrix([[poses[i, j, k] for k in ti.static(range(3))] for j in ti.static(range(3))])
    b = ti.Vector([poses[i, j, 3] for j in ti.static(range(3))])
    return r, b


@ti.func
def world_bounds(r, b, low, high):
    """Enclose a finite, normally scaled f32 affine image, including cancellation."""
    lo, hi, magnitude = b, b, ti.abs(b)
    for j, k in ti.static(ti.ndrange(3, 3)):
        a, c = r[j, k] * low[k], r[j, k] * high[k]
        lo[j] += ti.min(a, c)
        hi[j] += ti.max(a, c)
        magnitude[j] += ti.max(ti.abs(a), ti.abs(c))
    # Cover rounding in both the interval and independently evaluated points.
    # The scale includes the uncancelled translation and absolute products.
    guard = 1.0e-6 * magnitude + 1.0e-35
    return lo - guard, hi + guard


@ti.kernel
def update_boxes(
    poses: ti.types.ndarray(ti.f32, 3),
    local: ti.types.ndarray(ti.f32, 2),
    boxes: ti.types.ndarray(ti.f32, 3),
    first: ti.i32,
    stop: ti.i32,
):
    for i in range(first, stop):
        r, b = transform(poses, i)
        lo = ti.Vector([local[0, k] for k in ti.static(range(3))])
        hi = ti.Vector([local[1, k] for k in ti.static(range(3))])
        lower, upper = world_bounds(r, b, lo, hi)
        for j in ti.static(range(3)):
            boxes[i, 0, j], boxes[i, 1, j] = lower[j], upper[j]


@ti.data_oriented
class Copies:
    """Immutable geometry. The caller owns pose snapshots and their world boxes."""

    def __init__(self, data):
        if not np.isfinite(data.positions).all() or np.max(abs(data.positions)) > 1e12:
            raise ValueError("rebase or rescale the local mesh")
        n = len(data.positions)
        self.count = len(data.triangles)
        self.mesh = data.mesh(vertex_map=np.roll(np.arange(n), 3), face_order=np.arange(self.count)[::-1])
        self.x = self.mesh.positions
        self.tree = self.mesh.faces.build_bvh(self.x)
        self.chart = data.corners(self.mesh)
        self.chart.refresh(self.x)
        self.local = upload([data.positions.min(0), data.positions.max(0)])

    @ti.kernel
    def trace(
        self,
        poses: ti.types.ndarray(ti.f32, 3),
        boxes: ti.types.ndarray(ti.f32, 3),
        rays: ti.types.ndarray(ti.f32, 2),
        ids: ti.types.ndarray(ti.i32, 2),
        values: ti.types.ndarray(ti.f32, 2),
    ):
        # Rows contain o, d, lower, primary upper and light upper (<= primary upper).
        for q in range(rays.shape[0]):
            o = ti.Vector([rays[q, k] for k in ti.static(range(3))])
            d = ti.Vector([rays[q, k + 3] for k in ti.static(range(3))])
            start, stop, light = rays[q, 6], rays[q, 7], rays[q, 8]
            best, owner, face = ti.math.inf, -1, -1
            blocked, candidates = False, 0
            w, uv, normal, point = ti.math.vec3(0), ti.math.vec2(0), ti.math.vec3(0), ti.math.vec3(0)
            for i in range(poses.shape[0]):
                lo = ti.Vector([boxes[i, 0, k] for k in ti.static(range(3))])
                hi = ti.Vector([boxes[i, 1, k] for k in ti.static(range(3))])
                broad = ti.geometry.ray_aabb_interval(o, d, lo, hi, start, stop)
                if broad.valid:
                    candidates += 1
                    r, b = transform(poses, i)
                    p, v = r.transpose() @ (o - b), r.transpose() @ d
                    # Unnormalized v preserves t. Padded slab depths never become triangle limits.
                    hit = self.tree.ray_cast(p, v, self.x, start, stop)
                    if hit.index >= 0:
                        source = i * self.count + hit.face
                        if hit.t < best or (hit.t == best and source < face):
                            owner, face, best = i, source, hit.t
                            w, uv = hit.weights, self.chart.texcoord(hit)
                            normal = (r @ self.chart.normal(hit)).normalized()
                            point = r @ self.mesh.faces.interpolate(hit, self.x) + b
                    if not blocked and broad.t_min <= light:
                        blocked = self.tree.occluded(p, v, self.x, start, light)
            ids[q, 0], ids[q, 1] = owner, face
            ids[q, 2], ids[q, 3] = ti.cast(blocked, ti.i32), candidates
            values[q, 0] = best
            for k in ti.static(range(3)):
                values[q, k + 1], values[q, k + 6], values[q, k + 9] = w[k], normal[k], point[k]
            values[q, 4], values[q, 5] = uv.x, uv.y


def demo():
    asset = Copies(ti.geometry.SurfaceData.washer(0.4, 1, 0.15, 16))
    a = np.repeat(np.eye(3, 4)[None], 2, axis=0)
    a[1, 0, 3] = 3
    poses = rigid_poses(a)
    boxes = ti.ndarray(ti.f32, (2, 2, 3))
    rays = upload([[x, 0.04, 2, 0, 0, -2, 0, 2, 0.95] for x in (0, 0.7, 3.7)])
    ids, values = ti.ndarray(ti.i32, (3, 4)), ti.ndarray(ti.f32, (3, 12))
    update_boxes(poses, asset.local, boxes, 0, 2)
    asset.trace(poses, boxes, rays, ids, values)
    print("instance, global face, blocked, candidates", ids.to_numpy())
    print("depth", values.to_numpy()[:, 0])


if __name__ == "__main__":
    ti.init(arch=getattr(ti, sys.argv[1] if len(sys.argv) > 1 else "cpu"), enable_fallback=False)
    demo()
