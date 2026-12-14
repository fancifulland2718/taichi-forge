"""Solve a six-component twist update and test a trial pose without publishing it."""

import numpy as np
import taichi_forge as ti
from taichi_forge.linalg import small
from taichi_forge.math import rotation as rot


@ti.kernel
def trial(
    q: ti.math.vec4, local: ti.math.vec3, target: ti.math.vec3, step: ti.f32
) -> ti.types.vector(10, ti.f32):
    # Translation followed by spatial rotation in the update vector.
    unit, valid = rot.normalize(q, 1e-8)
    p = rot.rotate(unit, local)
    e = p - target
    J = ti.Matrix(
        [
            [1.0, 0.0, 0.0, 0.0, p.z, -p.y],
            [0.0, 1.0, 0.0, -p.z, 0.0, p.x],
            [0.0, 0.0, 1.0, p.y, -p.x, 0.0],
        ]
    )
    A = J.transpose() @ J + ti.Matrix.identity(ti.f32, 6) * 0.125
    factor = small.factor(A)
    delta, ok = small.solve(factor, -J.transpose() @ e)
    dx = ti.math.vec3(delta[0], delta[1], delta[2])
    dw = ti.math.vec3(delta[3], delta[4], delta[5])
    next_q = rot.mul(rot.exp(step * dw), unit)
    inc = ti.math.stable.smooth_increment(e, step * (J @ delta), 0.01)
    residual = rot.point(next_q, step * dx, local) - target
    return ti.Vector(
        [
            ti.cast(valid and ok, ti.f32),
            delta[0],
            delta[1],
            delta[2],
            delta[3],
            delta[4],
            delta[5],
            inc.delta,
            inc.remainder,
            residual.norm(),
        ]
    )


def run():
    q = np.array([0.5, 0.5, 0.5, 0.5], "f")
    local = np.array([0.5, -0.2, 0.1], "f")
    target = np.array([0.2, 0.1, -0.1], "f")
    p = local[[2, 0, 1]].astype(float)
    x, y, z = p
    J = np.column_stack((np.eye(3), [[0, z, -y], [-z, 0, x], [y, -x, 0]]))
    e = p - target
    delta = np.linalg.solve(J.T @ J + 0.125 * np.eye(6), -J.T @ e)
    result = np.array(trial(q, local, target, 1.0))
    assert result[0] and result[-1] < np.linalg.norm(e)
    np.testing.assert_allclose(result[1:7], delta, atol=8e-7)
    for step in (1.0, 1e-4):
        f = np.array(trial(q, local, target, step))
        h = step * J @ delta
        r = np.linalg.norm(np.r_[e, 0.01])
        change = np.linalg.norm(np.r_[e + h, 0.01]) - r
        np.testing.assert_allclose(
            f[7:9], [change, change - e @ h / r], rtol=3e-5, atol=2e-14
        )
    assert not trial(q * 0, local, target, 1.0)[0]
    return result


if __name__ == "__main__":
    ti.init(arch=ti.cpu, fast_math=False)
    print(run())
