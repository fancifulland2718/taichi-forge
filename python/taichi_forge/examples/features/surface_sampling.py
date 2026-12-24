"""Follow area samples on two deforming triangles with a UV seam."""

import sys

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._material.triangle_binding import sample_surface


def surface():
    faces = [[0, 1, 2], [1, 0, 3]]
    return ti.geometry.SurfaceData(
        positions=[[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, -3, 0]],
        triangles=faces,
        uv=[[0, 0], [1, 0], [0, 0.25], [1, 1], [0, 1], [1, 0.75]],
        uv_indices=[[0, 1, 2], [3, 4, 5]],
        normal_indices=faces,
    )


def draws():
    # Stratify the face selector. Force two samples onto the same edge
    # midpoint, once on each chart, for a deterministic seam check.
    u = np.random.default_rng(17).random((64, 3))
    u[:, 0] = (np.arange(len(u)) + 0.5) / len(u)
    u[[0, 16], 1:] = [0.25, 0]
    return u


def follow(data, binding):
    """Upload the original source rows once and reuse them for each pose."""
    binding.check(rest=data.positions, triangles=data.triangles, points=binding.points)
    if not len(binding.face) or not binding.covered.all():
        raise ValueError("expected nonempty, fully bound samples")

    def upload(dtype, values):
        table = ti.field(dtype, shape=len(values))
        table.from_numpy(values)
        return table

    vertices = upload(ti.math.ivec3, binding.indices)
    corners = upload(ti.math.ivec3, data.uv_indices[binding.face])
    weights = upload(ti.math.vec3, binding.weights.astype("f"))
    uv = upload(ti.math.vec2, data.uv)
    positions = ti.field(ti.math.vec3, shape=len(data.positions))
    points = ti.field(ti.math.vec3, shape=len(binding.face))
    texcoords = ti.field(ti.math.vec2, shape=len(binding.face))

    @ti.kernel
    def evaluate():
        for i in range(points.shape[0]):
            points[i] = ti.geometry.interpolate(vertices[i], weights[i], positions)
            texcoords[i] = ti.geometry.interpolate_corners(corners[i], weights[i], uv)

    def update(pose):
        positions.from_numpy(pose)
        evaluate()
        return points.to_numpy(), texcoords.to_numpy()

    return update


def run():
    data, u = surface(), draws()
    fixed = sample_surface(data, u)
    update = follow(data, fixed)
    initial, uv = update(data.positions)
    moved = data.positions.copy()
    moved[2:] = [[0, 0, 3], [0, -1, 0]]
    current, current_uv = update(moved)
    fresh = sample_surface(data, u, positions=moved)

    np.testing.assert_allclose(initial, fixed.points, atol=5e-7)
    layout = dict(rest=data.positions, triangles=data.triangles, points=fixed.points)
    np.testing.assert_allclose(current, fixed.gather(moved, **layout), atol=5e-7)
    np.testing.assert_array_equal(current_uv, uv)
    np.testing.assert_array_equal(current[[0, 16]], [[1, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(uv[[0, 16]], [[0.5, 0], [0.5, 1]])
    np.testing.assert_array_equal(np.bincount(fixed.face), [16, 48])
    np.testing.assert_array_equal(np.bincount(fresh.face), [48, 16])
    print("fixed counts", np.bincount(fixed.face), "resampled counts", np.bincount(fresh.face))
    print("edge midpoint UVs", uv[[0, 16]].tolist())


if __name__ == "__main__":
    arch = getattr(ti, sys.argv[1] if len(sys.argv) > 1 else "cpu")
    ti.init(arch=arch, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    run()
