"""Local differentials of an ordered linear tetrahedron."""

import taichi_forge as ti


@ti.func
def signed_tet_volume(a, b, c, d):
    """Signed volume and its four position gradients in input order.

    For 3D floating-point positions, volume = det[b-a, c-a, d-a] / 6.
    The blocks g0..g3 differentiate this volume, including the factor 1/6.
    A coplanar tet can have nonzero gradients. No rest pose is required.
    Pass four vec3s of the same floating-point type. For extra precision
    near coplanarity, cast all four positions to f64 before calling.

    Check valid before consuming the result. It only tests finiteness of
    the computed value and gradients. It does not certify the sign near
    cancellation, invertibility, or a nonzero constraint denominator.
    """
    edges = ti.Matrix.cols([b - a, c - a, d - a])
    cof = ti.linalg.small.cofactor(edges)
    volume = edges[:, 0].dot(cof[:, 0]) / 6.0
    # Moving the common origin changes all three edge columns.
    g0 = -(cof[:, 0] + cof[:, 1] + cof[:, 2]) / 6.0
    g = cof / 6.0
    valid = not (
        ti.math.isnan(volume)
        | ti.math.isinf(volume)
        | (ti.math.isnan(g0) | ti.math.isinf(g0)).any()
        | (ti.math.isnan(g) | ti.math.isinf(g)).any()
    )
    return ti.Struct(volume=volume, g0=g0, g1=g[:, 0], g2=g[:, 1], g3=g[:, 2], valid=valid)
