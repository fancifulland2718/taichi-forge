"""Positive-Z pinhole cameras in local coordinates. All derivatives are local."""

import taichi_forge as ti

__all__ = [
    "distort",
    "project",
    "unproject",
]


@ti.func
def distort(q, coeff):
    """Brown-Conrady in normalized coordinates. Coefficients k1,k2,p1,p2,k3."""
    x, y = q[0], q[1]
    k1, k2, p1, p2, k3 = coeff[0], coeff[1], coeff[2], coeff[3], coeff[4]
    r = q.dot(q)
    radial = 1 + r * (k1 + r * (k2 + r * k3))
    slope = 2 * (k1 + r * (2 * k2 + 3 * r * k3))
    xy = slope * x * y + 2 * (p1 * x + p2 * y)
    J = ti.Matrix(
        [
            [radial + slope * x * x + 2 * p1 * y + 6 * p2 * x, xy],
            [xy, radial + slope * y * y + 6 * p1 * y + 2 * p2 * x],
        ]
    )
    offset = ti.Vector(
        [2 * p1 * x * y + p2 * (r + 2 * x * x), 2 * p2 * x * y + p1 * (r + 2 * y * y)]
    )
    return radial * q + offset, J


@ti.func
def project(p, focal, center, coeff, radius):
    """Return pixel coordinates and d(pixel)/d(XYZ) inside the calibrated disc."""
    pixel = ti.math.vec2(0.0)
    J = ti.Matrix.zero(ti.f32, 2, 3)
    valid = False
    if p[2] > 0 and p[2] < ti.math.inf and focal.min() > 0:
        q = ti.Vector([p[0], p[1]]) / p[2]
        if radius >= 0 and q.dot(q) <= radius * radius:
            u, D = distort(q, coeff)
            pixel = focal * u + center
            J = (
                ti.Matrix([[focal[0], 0.0], [0.0, focal[1]]])
                @ D
                @ ti.Matrix([[1.0, 0.0, -q[0]], [0.0, 1.0, -q[1]]])
                / p[2]
            )
            valid = (abs(pixel) < ti.math.inf).all() and (abs(J) < ti.math.inf).all()
    return ti.Struct(valid=valid, pixel=pixel, jacobian=J)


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
