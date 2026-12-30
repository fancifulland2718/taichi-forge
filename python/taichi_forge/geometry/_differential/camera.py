"""Local inverse and forward projection on a caller-certified calibration disc."""

import taichi_forge as ti

from .brown_conrady import brown_conrady as distort
from .brown_conrady import project_brown_conrady as project

__all__ = [
    "distort",
    "project",
    "unproject",
]


@ti.func
def unproject(pixel, depth, focal, center, coeff, radius, tolerance, iterations):
    """Invert on a caller-certified disc. tolerance bounds normalized residual.

    depth is optical-axis depth. At depth one the point is a ray direction.
    Jacobian holds depth fixed. Do not consume failed iterates.
    """
    p = ti.math.vec3(0.0)
    J = ti.Matrix.zero(ti.f32, 3, 2)
    error = ti.math.inf
    ok = False
    if (
        focal.min() > 0
        and 0 < depth < ti.math.inf
        and radius > 0
        and tolerance >= 0
        and iterations >= 0
    ):
        target = (pixel - center) / focal
        q = target
        if q.norm() > radius:
            q *= radius / q.norm()
        for i in range(iterations + 1):
            u, D = distort(q, coeff)
            delta = u - target
            error = abs(delta).max()
            if not (D.determinant() > 0 and (abs(D) < ti.math.inf).all()):
                break
            inv = D.inverse()
            if error <= tolerance:
                J = (
                    depth
                    * ti.Matrix([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
                    @ inv
                    @ ti.Matrix([[1.0 / focal[0], 0.0], [0.0, 1.0 / focal[1]]])
                )
                p = depth * ti.Vector([q[0], q[1], 1.0])
                ok = (
                    q.dot(q) <= radius * radius
                    and (abs(J) < ti.math.inf).all()
                    and (abs(p) < ti.math.inf).all()
                )
                break
            if i == iterations:
                break
            q -= inv @ delta
            if q.dot(q) > radius * radius:
                break
    return ti.Struct(valid=ok, point=p, jacobian=J, error=error)
