"""Follow area samples on two deforming triangles with a UV seam.

Run with cpu, cuda or vulkan. Append --transfer for the device-resident frame loop.
"""

import sys
from time import perf_counter
from types import SimpleNamespace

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


def device_transfer(data, binding, *, transpose=True):
    """Upload fixed source rows once. Use logical vertex order throughout.

    Update the returned fields in place before each apply(). The inputs are
    positions, UV slots and optional sample vectors. Points and texcoords
    are overwritten. Clear vertex_sum before the first contribution to a
    new result, or leave it intact to accumulate.
    """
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

    vectors = ti.field(ti.math.vec3, shape=len(binding.face)) if transpose else None
    vertex_sum = ti.field(ti.math.vec3, shape=len(data.positions)) if transpose else None

    @ti.kernel
    def apply():
        for i in range(points.shape[0]):
            ids, w = vertices[i], weights[i]
            points[i] = ti.geometry.interpolate(ids, w, positions)
            texcoords[i] = ti.geometry.interpolate_corners(corners[i], w, uv)
            if ti.static(transpose):
                ti.geometry.scatter_add(ids, w, vectors[i], vertex_sum)

    return SimpleNamespace(
        positions=positions,
        uv=uv,
        vectors=vectors,
        points=points,
        texcoords=texcoords,
        vertex_sum=vertex_sum,
        apply=apply,
    )


def follow(data, binding):
    """Host convenience path for gathering positions and corner attributes."""
    fields = device_transfer(data, binding, transpose=False)

    def update(pose):
        fields.positions.from_numpy(pose)
        fields.apply()
        return fields.points.to_numpy(), fields.texcoords.to_numpy()

    return update


def transfer_sequence(data, binding):
    """Synthetic device producer for a seam pair, a dense frame and a zero frame."""
    fields = device_transfer(data, binding)
    rest = ti.field(ti.math.vec3, shape=len(data.positions))
    rest.from_numpy(data.positions)

    @ti.kernel
    def update(frame: ti.i32):
        for j in rest:
            fields.positions[j] = rest[j] + ti.math.vec3(0, 0, 0.25 * frame * (j + 1))
        for i in fields.vectors:
            v = ti.math.vec3(0)
            if frame == 0:
                if i == 0:
                    v = ti.math.vec3(2, 4, -2)
                elif i == 16:
                    v = ti.math.vec3(4, -6, 10)
            elif frame == 1:
                v = ti.math.vec3(i % 7 - 3, i % 11 - 4, i % 13 - 7) * 0.125
            fields.vectors[i] = v

    return fields, update


def run_transfer():
    data = surface()
    fields, update = transfer_sequence(data, sample_surface(data, draws()))

    def frame(index):
        update(index)
        fields.vertex_sum.fill(0)
        fields.apply()

    for i in (0, 1):
        frame(i)
    ti.sync()
    elapsed = []
    for _ in range(9):
        start = perf_counter()
        for i in range(16):
            frame(i % 2)
        ti.sync()
        elapsed.append((perf_counter() - start) / 16)

    # Read back only after the timed batches.
    totals = fields.vertex_sum.to_numpy().sum(0)
    np.testing.assert_allclose(totals, fields.vectors.to_numpy().sum(0), atol=1e-5)
    print("warm update + clear + gather/scatter (us/frame)", round(np.median(elapsed) * 1e6, 2))
    print("vertex totals", totals)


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
    if "--transfer" in sys.argv[2:]:
        run_transfer()
    else:
        run()
