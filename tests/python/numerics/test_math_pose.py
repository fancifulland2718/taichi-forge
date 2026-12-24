import numpy as np
import taichi_forge as ti
from taichi_forge.math import rotation as rot

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


def test_pose_host():
    q, valid = rot.normalize(ti.Vector([0.0, 0.0, 0.0, 0.0]), 1e-12)
    assert not valid
    v = ti.Vector([0.4, -0.2, 0.8])
    np.testing.assert_allclose(rot.log(rot.exp(v)).to_numpy(), v.to_numpy(), atol=1e-7)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_pose():
    @ti.kernel
    def run(angle: ti.f32, out: ti.types.ndarray(ti.f32, 2)):
        axis = ti.math.vec3(0, 0, 1)
        q = rot.exp(angle * axis)
        legacy = ti.math.rot_by_axis(axis, angle)
        for i, j in ti.static(ti.ndrange(3, 3)):
            out[6 + i, j] = legacy[i, j] - rot.matrix(q)[j, i]
        r = rot.from_matrix(rot.matrix(q))
        p = ti.math.vec3(0.5, 0.1, 0.7)
        t = ti.math.vec3(2, 1, 3)
        m = rot.slerp(ti.math.vec4(1, 0, 0, 0), -q, 0.5)
        a, b = rot.inverse_pose(q, t)
        c, d = rot.compose(a, b, q, t)
        inv, ok = rot.inverse(3 * q)
        y, valid = rot.normalize(3 * q, 1e-8)
        _, invalid = rot.normalize(0 * q, 1e-8)
        for k in ti.static(range(3)):
            out[0, k] = rot.rotate(r, p)[k]
            out[1, k] = rot.point(c, d, p)[k]
            out[2, k] = rot.rotate(m, p)[k]
            out[3, k] = rot.log(-q)[k]
        out[4, 0] = rot.angle(q, -q)
        out[4, 1] = rot.angle(ti.math.vec4(1, 0, 0, 0), q)
        out[4, 2] = ti.cast(valid and ok and not invalid, ti.f32)
        out[5, 0] = rot.mul(inv, 3 * q)[0]
        out[5, 1] = rot.angle(y, q)

    out = np.zeros((9, 3), "f")
    for angle in (0.0, 1e-7, 1e-4, 0.75, np.pi - 1e-4):
        run(angle, out)

        def ref(t):
            return [
                0.5 * np.cos(t) - 0.1 * np.sin(t),
                0.5 * np.sin(t) + 0.1 * np.cos(t),
                0.7,
            ]

        np.testing.assert_allclose(
            out,
            [
                ref(angle),
                ref(0),
                ref(angle / 2),
                [0, 0, angle],
                [0, angle, 1],
                [1, 0, 0],
                *([[0, 0, 0]] * 3),
            ],
            atol=1e-6,
        )
        assert abs(out[4, 1] - angle) <= 1e-6 * angle
