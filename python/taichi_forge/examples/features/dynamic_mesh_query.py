"""Run with cpu, cuda or vulkan. Refit the same tree for each changed configuration."""

import sys

import numpy as np
import taichi_forge as ti


arch = {"cpu": ti.cpu, "cuda": ti.cuda, "vulkan": ti.vulkan}[sys.argv[1] if len(sys.argv) > 1 else "cpu"]
ti.init(arch=arch, enable_fallback=False)
x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
a, b = [ti.Vector.ndarray(3, ti.f32, shape=4) for _ in range(2)]
a.from_numpy(x)
b.from_numpy(x + np.array([0, 0, 1], np.float32))
mesh = ti.geometry.Mesh(a, [[0, 1, 2, 3]])
predicted = mesh.with_positions(b)
surface = mesh.boundary
tree = surface.build_bvh(a)
color = mesh.vertex_field(ti.f32)
color.from_numpy(x[:, 0].copy())


@ti.kernel
def contact(pos: ti.types.ndarray(ti.math.vec3, 1)) -> ti.math.vec3:
    hit = tree.closest_point(ti.math.vec3(0.25, 0.25, -0.5), pos, 2.0)
    attr = 0.0
    if hit.index >= 0:
        attr = surface.interpolate(hit, color)
    return ti.math.vec3(hit.face, ti.sqrt(hit.distance_squared), attr)


@ti.kernel
def deform(pos: ti.types.ndarray(ti.math.vec3, 1)):
    pos[1].z += 0.25


print("face, distance, color")
print(contact(a))
for state in (predicted, mesh):
    tree.refit(state.positions)
    print(contact(state.positions))
deform(a)
tree.refit(a)
print(contact(a))
