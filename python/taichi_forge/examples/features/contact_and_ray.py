"""A folded sheet. One refit per frame serves contact and visibility."""

import sys

import numpy as np
import taichi_forge as ti


arch = {"cpu": ti.cpu, "cuda": ti.cuda, "vulkan": ti.vulkan}[sys.argv[1] if len(sys.argv) > 1 else "cpu"]
ti.init(arch=arch, enable_fallback=False)
x = np.array([[x, y, z] for x, z in ((0, 0), (1, 0), (1, 2), (0, 2)) for y in (0, 1)], np.float32)
faces = [f for i in (0, 2, 4) for f in ([i, i + 2, i + 1], [i + 1, i + 2, i + 3])]
pos = ti.Vector.ndarray(3, ti.f32, shape=len(x))
pos.from_numpy(x)
mesh = ti.geometry.Mesh(pos, faces)
s = mesh.faces
tree = s.build_bvh(pos)
red = mesh.vertex_field(ti.f32)
red.from_numpy(np.array([0, 0, 0, 0, 1, 1, 1, 1], np.float32))
force = mesh.vertex_field(ti.math.vec3)
out = ti.Vector.field(4, ti.f32, shape=())
vec = ti.types.ndarray(ti.math.vec3, 1)


@ti.kernel
def move(x: vec, height: ti.f32):
    for i in range(x.shape[0]):
        force[i] = ti.math.vec3(0.0)
        if i >= 4:
            x[i].z = height


@ti.kernel
def contact(x: vec):
    hit = tree.closest_point(ti.math.vec3(0.25, 0.125, 0.25), x)
    s.scatter_add(hit, ti.math.vec3(0, 0, -1), force)
    out[None][0] = ti.cast(hit.face, ti.f32)
    out[None][1] = ti.sqrt(hit.distance_squared)


@ti.kernel
def shade(x: vec):
    hit = tree.ray_cast(ti.math.vec3(0.25, 0.125, 3), ti.math.vec3(0, 0, -2), x, 0.0, 2.0)
    if hit.index >= 0:
        out[None][2] = hit.t
        out[None][3] = s.interpolate(hit, red)


builder = ti.graph.GraphBuilder()
binding = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.math.vec3, ndim=1)
height = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "height", ti.f32)
builder.dispatch(move, binding, height)
tree.append_refit(builder, binding)
builder.dispatch(contact, binding)
builder.dispatch(shade, binding)
frame = builder.compile()
print("contact face, gap, ray t, red")
for h in (2.0, 0.375, 2.0):
    frame.run({"x": pos, "height": h})
    print(out[None])  # Only the demonstration reads results each frame.
    np.testing.assert_allclose(force.to_numpy().sum(0), [0, 0, -1])
