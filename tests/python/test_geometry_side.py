from pathlib import Path
from runpy import run_path

import numpy as np
import taichi_forge as ti
from tests import test_utils


demo = run_path(str(Path(ti.__file__).parent / "examples/features/surface_side.py"))
orientation = demo["orientation"]
side = demo["side"]


def surface(v, t):
    slots = np.arange(np.size(t)).reshape(-1, 3)
    return ti.geometry.SurfaceData(v, t, np.zeros((slots.size, 2)), slots, slots)


def test_sign_preconditions():
    cube = ti.geometry.SurfaceData.box([0.5] * 3)
    x, f = cube.positions, cube.triangles
    assert orientation(cube, x) == 0
    assert orientation(cube, x, embedded=True) == 1
    assert orientation(surface(x, f[:, ::-1]), x, embedded=True) == -1
    # Quantization can erase separation even when the original mesh was valid.
    lost = x.astype(float) + [2**26, 0, 0]
    assert cube.topology.measure(lost).zero.size == 0
    assert orientation(cube, lost, embedded=True) == 0
    assert orientation(cube, x * [1, 1, 1e-5], embedded=True) == 0
    flipped = f.copy()
    flipped[0] = flipped[0, ::-1]
    for faces in [flipped, f[1:], np.stack([f[0], f[0, ::-1]])]:
        candidate = surface(x, faces)
        assert orientation(candidate, x, embedded=True) == 0
    assert not candidate.normals().edge.any()
    assert not candidate.normals().vertex.any()
    # A very shallow closed double pyramid has good triangles but
    # almost antiparallel normals across its equator.
    p = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, 0.003], [0, 0, -0.003]])
    faces = [[i, (i + 1) % 4, 4] for i in range(4)] + [[(i + 1) % 4, i, 5] for i in range(4)]
    lens = surface(p, faces)
    assert lens.topology.measure(p).quality.min() > 0.4
    assert lens.topology.diagnostics.components[0].volume_applicable
    assert orientation(lens, p, embedded=True) == 0


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_sign_reuses_hit():
    data = ti.geometry.SurfaceData.box([0.5] * 3)
    order = np.arange(12, dtype=np.int32)[::-1].copy()
    mapping = np.roll(np.arange(8, dtype=np.int32), 3)
    mesh = data.mesh(vertex_map=mapping, face_order=order)
    corners = data.corners(mesh, features=True)
    result = ti.Vector.field(8, ti.f32, shape=7)

    @ti.kernel
    def check(x: ti.template(), q: ti.types.ndarray(ti.math.vec3, 1), sense: ti.i32):
        for i in result:
            p = q[i]
            h = mesh.faces.closest_point(p, x, ti.select(i == 6, 0.0, -1.0))
            r = side(p, h, corners, x, ti.select(i == 5, 0, sense))
            result[i] = ti.Vector(
                [
                    ti.cast(r.valid, ti.f32),
                    r.distance,
                    ti.cast(r.zero, ti.f32),
                    ti.cast(r.local_side, ti.f32),
                    ti.cast(r.signed_valid, ti.f32),
                    r.signed_distance,
                    ti.cast(h.face, ti.f32),
                    ti.cast(h.index, ti.f32),
                ]
            )

    for scale in [1.0, 2.0**-12]:
        x = data.positions * scale
        mesh.positions.from_numpy(x[np.argsort(mapping)])
        corners.refresh(mesh.positions)
        q = (
            np.array(
                [
                    [0.3, 0.07, -0.12],
                    [0.75, 0.75, 0.1],
                    [0.75, 0.75, 0.75],
                    [0.5, 0.125, -0.125],
                    [0.5 + 2**-22, 0.125, -0.125],
                    [0.7, 0, 0],
                    [0.75, 0, 0],
                ],
                np.float32,
            )
            * scale
        )
        check(mesh.positions, q, orientation(data, x, embedded=True))
        z = result.to_numpy()
        np.testing.assert_array_equal(z[:, 0], [1, 1, 1, 1, 1, 1, 0])
        np.testing.assert_array_equal(z[:, 2], [0, 0, 0, 1, 0, 0, 0])
        np.testing.assert_array_equal(z[:, 3], [-1, 1, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(z[:, 4], [1, 1, 1, 0, 0, 0, 0])
        np.testing.assert_allclose(z[:3, 5] / scale, [-0.2, np.sqrt(2) / 4, np.sqrt(3) / 4], atol=1e-6)
        np.testing.assert_allclose(z[5, 1] / scale, 0.2, atol=1e-6)
        np.testing.assert_array_equal(z[:6, 6], order[z[:6, 7].astype(int)])
