"""One accepted surface sample, two camera frames, one physical impulse."""

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry import experimental as geo


def replay():
    x = np.array([[-0.16, -0.16, 1], [0.48, -0.16, 1], [-0.16, 0.48, 1]], "f")
    v = np.array([[1, 2, 3], [0, 1, 0], [-2, 1, 0]], "f")
    mesh = ti.Mesh(x, np.array([[0, 1, 2]], "i"))
    # Per-world physical vertex -> storage row. The old frame is column-major by world.
    current = np.array([[2, 0, 1], [0, 1, 2]])
    history = np.array([[1, 2, 0], [2, 0, 1]])

    def frame(mapping, positions, columns):
        layout = "columns" if columns else "flat"
        shape = (3, 2) if columns else (6,)
        p, u, f = [ti.Vector.field(3, ti.f32, shape=shape) for _ in range(3)]
        for dst, a in ((p, positions), (u, v)):
            packed = np.empty((2, 3, 3), "f")
            for w in range(2):
                packed[w, mapping[w]] = a + ([2 * w, 0, 0] if dst is p else [0, 0, 0])
            dst.from_numpy(
                packed.transpose(1, 0, 2).copy() if columns else packed.reshape(-1, 3)
            )
        view = geo.WorldSurface(
            mesh.faces, 2, p, u, f, layout=layout, physical_to_row=mapping
        )
        view.update_all()
        return view

    now = frame(current, x, False)
    old = frame(history, x + [0.08, 0, 0], True)
    impulse = np.array([1.0, -2.0, 3.0], "f")

    @ti.kernel
    def observe(j: ti.math.vec3) -> ti.types.vector(9, ti.f32):
        origin = ti.math.vec3(0.0)
        ray = ti.math.vec3(0, 0, 1)
        h = now.pick_material(0, origin, ray, 0.0, 2.0)
        track = now.track(h, old, 1)
        f, c = ti.math.vec2(100.0), ti.math.vec2(0.0)
        k = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0])
        pixel = geo.camera.project(track.position, f, c, k, 1.0)
        prev = geo.camera.project(track.previous, f, c, k, 1.0)
        moving = geo.camera.project(
            track.previous - ti.math.vec3(0.03, 0, 0), f, c, k, 1.0
        )
        work = now.velocity(h).dot(j)
        accepted = now.scatter_add(h, j)
        # The other world has independent history and may be reset locally.
        other = now.pick_material(1, ti.math.vec3(2, 0, 0), ray, 0.0, 2.0)
        old.update(1, 0)
        retired = now.track(other, old, 1)
        alive = now.track(h, old, 1)
        old.update(1, 1)
        stale = now.track(other, old, 1)
        now.update(0, 0)
        rejected = now.scatter_add(h, j)
        return ti.Vector(
            [
                prev.pixel.x - pixel.pixel.x,
                moving.pixel.x - pixel.pixel.x,
                work,
                ti.cast(
                    accepted
                    and track.valid
                    and pixel.valid
                    and prev.valid
                    and moving.valid,
                    ti.f32,
                ),
                ti.cast(retired.valid or stale.valid or rejected, ti.f32),
                ti.cast(alive.valid, ti.f32),
                h.weights[0],
                h.weights[1],
                h.weights[2],
            ]
        )

    result = np.array(observe(impulse))
    loads = now.out.to_numpy()
    physical = loads[current[0]]
    np.testing.assert_allclose(
        result[[0, 1, 3, 4, 5, 6, 7, 8]], [8, 5, 1, 0, 1, 0.5, 0.25, 0.25], atol=3e-5
    )
    np.testing.assert_allclose(physical.sum(0), impulse, atol=1e-6)
    np.testing.assert_array_equal(loads[3:], 0)
    pivot = np.array([-0.31, 0.15, 0.81])
    np.testing.assert_allclose(
        np.cross(x - pivot, physical).sum(0),
        np.cross([0, 0, 1] - pivot, impulse),
        atol=1e-6,
    )
    np.testing.assert_allclose((physical * v).sum(), result[2], atol=1e-6)
    # Negative control uses the current row numbers on history.
    wrong = result[6:] @ old.x.to_numpy()[current[0], 0, 0] * 100
    np.testing.assert_allclose(wrong, 24, atol=3e-5)
    return result[:3], wrong


if __name__ == "__main__":
    ti.init(arch=ti.cpu)
    print("Flow, moving-camera flow, work / wrong-row flow", replay())
