"""Brown-Conrady lens mapping and positive-Z camera projection."""

import taichi_forge as ti


@ti.func
def brown_conrady(q, coeff):
    """Map a normalized vec2 and return its 2x2 Jacobian.

    Use finite f32 values within the calibrated domain. Coefficients are
    (k1, k2, p1, p2) with an optional fifth radial coefficient k3.
    """
    ti.static_assert(coeff.n == 4 or coeff.n == 5, "expected four or five Brown-Conrady coefficients")
    x, y = q[0], q[1]
    k1, k2, p1, p2 = coeff[0], coeff[1], coeff[2], coeff[3]
    r = q.dot(q)
    if ti.static(coeff.n == 4):
        # Keep the four-coefficient evaluation order used by calibrated cameras.
        p = ti.Vector([p2, p1])
        scale = 1 + r * (k1 + r * k2) + 2 * p.dot(q)
        slope = 2 * k1 + 4 * k2 * r
        xy = slope * x * y + 2 * (p1 * x + p2 * y)
        J = ti.Matrix([
            [scale + slope * x * x + 4 * p2 * x, xy],
            [xy, scale + slope * y * y + 4 * p1 * y],
        ])
        return q * scale + r * p, J
    else:
        k3 = coeff[4]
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
def project_brown_conrady(p, focal, center, coeff, radius):
    """Project an f32 local point at positive Z. Focal lengths and center
    are in pixels. Radius bounds the undistorted normalized coordinates
    on a closed disc. Only use pixel and d(pixel)/d(XYZ) when valid.
    """
    pixel = ti.math.vec2(0.0)
    J = ti.Matrix.zero(ti.f32, 2, 3)
    valid = False
    if p[2] > 0 and p[2] < ti.math.inf and focal.min() > 0:
        q = ti.Vector([p[0], p[1]]) / p[2]
        if 0 <= radius < ti.math.inf and q.dot(q) <= radius * radius:
            u, D = brown_conrady(q, coeff)
            pixel = focal * u + center
            J = (
                ti.Matrix([[focal[0], 0.0], [0.0, focal[1]]])
                @ D
                @ ti.Matrix([[1.0, 0.0, -q[0]], [0.0, 1.0, -q[1]]])
                / p[2]
            )
            valid = (abs(pixel) < ti.math.inf).all() and (abs(J) < ti.math.inf).all()
    return ti.Struct(valid=valid, pixel=pixel, jacobian=J)
