import numpy as np
import taichi_forge as ti
from taichi_forge.geometry.experimental import cylinder_path

from tests import test_utils
from tests.python.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_cylinder_path():
    @ti.kernel
    def evaluate(
        a: ti.math.vec3, b: ti.math.vec3, side: ti.i32, out: ti.types.ndarray(ti.f32, 2)
    ):
        r = cylinder_path(a, b, 1.0, side)
        out[0, 0] = ti.cast(r.valid, ti.f32)
        out[0, 1] = r.length
        out[0, 2] = r.sweep
        for i in ti.static(range(3)):
            out[1, i] = r.grad_a[i]
            out[2, i] = r.grad_b[i]
            out[3, i] = r.translation[i]
            out[4, i] = r.rotation[i]
            out[5, i] = r.first[i]
            out[6, i] = r.last[i]

    def ref(a, b, side):
        u, v = np.linalg.norm(a[:2]), np.linalg.norm(b[:2])
        t = (
            side * (np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0]))
            - np.arccos(1 / u)
            - np.arccos(1 / v)
        )
        return np.hypot(
            np.sqrt(u * u - 1) + t % (2 * np.pi) + np.sqrt(v * v - 1), b[2] - a[2]
        )

    a, b = np.array([-2.0, 0.15, -0.3]), np.array([2.0, -0.5, 0.9])
    out = np.zeros((7, 3), "f")
    for side in (-1, 1):
        evaluate(a, b, side, out)
        assert out[0, 0]
        np.testing.assert_allclose(out[0, 1], ref(a, b, side), rtol=1e-6)
        for i, h in enumerate(np.eye(3) * 1e-6):
            for row, (da, db) in enumerate(
                [(h, 0), (0, h), (-h, -h), (-np.cross(h, a), -np.cross(h, b))], 1
            ):
                expected = (
                    ref(a + da, b + db, side) - ref(a - da, b - db, side)
                ) / 2e-6
                np.testing.assert_allclose(out[row, i], expected, atol=8e-7)
        np.testing.assert_allclose(np.linalg.norm(out[5:, :2], axis=1), 1, atol=2e-7)
        P = out.copy()
        evaluate(b, a, -side, out)
        np.testing.assert_allclose(
            P[[0, 1, 2, 3, 4, 5, 6]], out[[0, 2, 1, 3, 4, 6, 5]], atol=1e-6
        )
    for p, q, s in [([0, 0, 0], b, 1), (a, b, 0), ([-1, -1, 0], [1, -1, 0], 1)]:
        evaluate(p, q, s, out)
        assert not out[0, 0]
