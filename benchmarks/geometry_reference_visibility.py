"""Compare exact open-start reference segments with closed f32 BVH intervals."""

import sys

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.features.reference_visibility import CLEAR, visibility


def compare(p, t, source, targets):
    mesh = ti.Mesh(p, t)
    tree = mesh.faces.build_bvh(mesh.positions)
    tree.refit(mesh.positions)
    points = ti.Vector.ndarray(3, ti.f32, len(targets))
    points.from_numpy(targets)
    output = ti.ndarray(ti.i32, len(targets))

    @ti.kernel
    def query(o: ti.math.vec3, lo: ti.f32, q: ti.types.ndarray(ti.math.vec3, 1), result: ti.types.ndarray(ti.i32, 1)):
        for i in range(q.shape[0]):
            result[i] = tree.occluded(o, q[i] - o, mesh.positions, lo, 1.0)

    exact = visibility(p, t, source, targets)
    for start in [0.0, 2.0**-20]:
        query(p[source], start, points, output)
        clear = output.to_numpy() == 0
        print(
            "start",
            start,
            "accepted despite contact",
            np.count_nonzero(clear & (exact != CLEAR)),
            "excluded clear paths",
            np.count_nonzero(~clear & (exact == CLEAR)),
        )
    return exact


def ring():
    d = ti.geometry.SurfaceData.washer(0.75, 2.0, 0.375, segments=24)
    origin = np.argmin(np.linalg.norm(d.positions - [0.75, 0, 0.375], axis=1))
    # Every target is strictly inside the polygonal annulus. A common
    # connected component still includes points across the central bore.
    angles, r, z = np.meshgrid((np.arange(17) + 0.25) * (2 * np.pi / 17), [0.9, 1.4, 1.8], [-0.2, 0.2], indexing="ij")
    q = np.stack((np.cos(angles) * r, np.sin(angles) * r, z), axis=-1).reshape(-1, 3).astype(np.float32)
    status = compare(d.positions, d.triangles, origin, q)
    dist = np.linalg.norm(q.astype(float) - d.positions[origin], axis=1)
    order = np.lexsort((np.arange(len(q)), dist))
    within = order[dist[order] <= 2.0]
    eligible = within[status[within] == CLEAR]
    print(
        "in radius", len(within), "clear", len(eligible), "contacts in closest 16", np.sum(status[order[:16]] != CLEAR)
    )
    assert len(eligible) >= 16 and len(eligible) < len(within)


def tiny_gap():
    # The entry point on the second box precedes the positive lower bound.
    d = ti.geometry.SurfaceData.box([1, 1, 1])
    left = d.positions - [1, 0, 0]
    right = (d.positions + [1, 0, 0]) * [1.0, 2.0, 2.0] + [2.0**-26, 0.0, 0.0]
    p = np.vstack((left, right)).astype(np.float32)
    t = np.vstack((d.triangles, d.triangles + 8))
    row = np.flatnonzero(np.all(p == [0.0, 1.0, 1.0], axis=1))[0]
    targets = np.array([[-1.0, 0.0, 0.0], [1.0, 0.5, -0.125]], np.float32)
    status = compare(p, t, row, targets)
    assert status[0] == CLEAR and status[1] != CLEAR


if __name__ == "__main__":
    arch = {"cpu": ti.cpu, "cuda": ti.cuda, "vulkan": ti.vulkan}[sys.argv[1]]
    ti.init(arch=arch, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    ring()
    tiny_gap()
