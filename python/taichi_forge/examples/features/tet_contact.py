"""Run with Python, optionally passing cpu, cuda or vulkan as the first argument."""

import sys

import numpy as np
import taichi_forge as ti


def main(arch=ti.cpu):
    ti.init(arch=arch, enable_fallback=False)
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    mesh = ti.geometry.Mesh(x, [[0, 1, 2, 3]])
    predicted = mesh.with_positions(x + [0, 0, 4])
    cells, surface = mesh.cells, mesh.boundary
    velocity = mesh.vertex_field(ti.math.vec3)
    color = mesh.vertex_field(ti.f32)
    force = mesh.vertex_field(ti.math.vec3)
    velocity.from_numpy(1 + x)
    color.from_numpy(np.array([0, 1, 0, 0], np.float32))

    @ti.kernel
    def step(pos: ti.template()) -> ti.math.vec4:
        v = cells[0]
        a, b, c, d = pos[v[0]], pos[v[1]], pos[v[2]], pos[v[3]]
        volume = (b - a).cross(c - a).dot(d - a) / 6.0
        hit = surface.closest_point(ti.math.vec3(0.25, 0.25, -0.5), pos)
        speed = surface.interpolate(hit, velocity)
        red = surface.interpolate(hit, color)
        surface.scatter_add(hit, ti.math.vec3(2, -3, 4), force)
        return ti.math.vec4(volume, ti.sqrt(hit.distance_squared), speed.x, red)

    for state, dz in ((mesh, 0), (predicted, 4)):
        force.fill(0)
        result = step(state.positions).to_numpy()
        np.testing.assert_allclose(result, [1 / 6, 0.5 + dz, 1.25, 0.25], atol=1e-6)
        f, origin = force.to_numpy(), np.array([-0.5, 1.2, 2.1])
        np.testing.assert_allclose(f.sum(axis=0), [2, -3, 4], atol=1e-6)
        torque = np.cross(state.positions.to_numpy() - origin, f).sum(axis=0)
        np.testing.assert_allclose(torque, np.cross([0.25, 0.25, dz] - origin, [2, -3, 4]), atol=1e-6)
        print("volume, distance, velocity.x, red", result)


if __name__ == "__main__":
    main(getattr(ti, sys.argv[1]) if len(sys.argv) > 1 else ti.cpu)
