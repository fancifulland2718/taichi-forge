"""In-kernel fixed-size dense linear algebra. No plan or workspace ownership."""

import taichi_forge as ti

from ._decomposition import svd as _svd

__all__ = [
    "cofactor",
    "cofactor_jvp",
    "det_increment",
    "det_jvp",
    "factor",
    "gram_residual",
    "proper_rotation",
    "signed_svd",
    "solve",
]


@ti.func
def cofactor(a):
    """3x3 derivative of det under the Frobenius product, also at rank loss."""
    x, y, z = a[:, 0], a[:, 1], a[:, 2]
    return ti.Matrix.cols([y.cross(z), z.cross(x), x.cross(y)])


@ti.func
def cofactor_jvp(a, h):
    return ti.Matrix.cols(
        [
            h[:, 1].cross(a[:, 2]) + a[:, 1].cross(h[:, 2]),
            h[:, 2].cross(a[:, 0]) + a[:, 2].cross(h[:, 0]),
            h[:, 0].cross(a[:, 1]) + a[:, 0].cross(h[:, 1]),
        ]
    )


@ti.func
def det_jvp(a, h):
    return (cofactor(a) * h).sum()


@ti.func
def det_increment(a, h):
    """3x3 det(a+h)-det(a) and its remainder after the first variation.

    Both terms are polynomial even at rank loss. Form the higher orders
    directly so an increment below one ulp of det(a) remains observable.
    """
    remainder = det_jvp(h, a) + h.determinant()
    return ti.Struct(delta=det_jvp(a, h) + remainder, remainder=remainder)


@ti.func
def gram_residual(a):
    """Return A.T @ A - I in f32 for a 3x3 matrix. Requires data64.

    Accumulate only the upper triangle and subtract before rounding. A
    separately rounded Gram matrix can erase a near-unit column residual.
    """
    ti.static_assert(a.n == 3 and a.m == 3)
    x = ti.cast(a, ti.f64)
    result = ti.Matrix.zero(ti.f32, 3, 3)
    for i, j in ti.static(ti.ndrange(3, 3)):
        if ti.static(i <= j):
            v = x[0, i] * x[0, j] + x[1, i] * x[1, j] + x[2, i] * x[2, j]
            if ti.static(i == j):
                v -= 1.0
            result[i, j] = ti.cast(v, ti.f32)
            if ti.static(i != j):
                result[j, i] = result[i, j]
    return result


@ti.func
def signed_svd(a, dt: ti.template() = ti.f32):
    """A = U S V^T with proper U,V. Reflection is assigned to S[2,2]."""
    u, s, v = _svd(a, dt)
    if u.determinant() < 0:
        for i in ti.static(range(3)):
            u[i, 2] = -u[i, 2]
        s[2, 2] = -s[2, 2]
    if v.determinant() < 0:
        for i in ti.static(range(3)):
            v[i, 2] = -v[i, 2]
        s[2, 2] = -s[2, 2]
    return u, s, v


@ti.func
def proper_rotation(a, dt: ti.template() = ti.f32):
    u, _, v = signed_svd(a, dt)
    return u @ v.transpose()


@ti.func
def factor(a, pivot_tol=0.0, cholesky: ti.template() = True):
    """Scaled Cholesky or unpivoted symmetric LDL^T, lower triangle authoritative.

    The original matrix is diag(scale) L diag(d) L^T diag(scale).
    failure is the first rejected zero-based pivot or -1. LDL permits
    negative pivots but cannot handle a required two-by-two pivot.
    """
    ti.static_assert(a.n == a.m)
    lmat = a * 0
    d = a[:, 0] * 0 + 1
    scale = d
    failure = -1
    pivot = 0.0
    for i in ti.static(range(a.n)):
        if 0 < abs(a[i, i]) < ti.math.inf:
            scale[i] = ti.sqrt(abs(a[i, i]))
    for j in ti.static(range(a.n)):
        if failure < 0:
            w = a[j, j] / scale[j] / scale[j]
            for k in ti.static(range(j)):
                w -= lmat[j, k] * lmat[j, k] * d[k]
            ok = 0 <= pivot_tol < abs(w) < ti.math.inf
            if ti.static(cholesky):
                ok = ok and w > 0
            if not ok:
                failure, pivot = j, w
            else:
                if ti.static(cholesky):
                    lmat[j, j] = ti.sqrt(w)
                else:
                    d[j] = w
                    lmat[j, j] = 1
                for i in ti.static(range(j + 1, a.n)):
                    z = a[i, j] / scale[i] / scale[j]
                    for k in ti.static(range(j)):
                        z -= lmat[i, k] * lmat[j, k] * d[k]
                    lmat[i, j] = z / (lmat[j, j] * d[j])
    return ti.Struct(lower=lmat, diagonal=d, scale=scale, failure=failure, pivot=pivot)


@ti.func
def solve(f, b):
    """One vector RHS. On failure return zero and False without dividing by a failed pivot."""
    # Keep fractional triangular intermediates even for integer input.
    x = ti.Vector.zero(f.scale.element_type(), b.n)
    if f.failure < 0:
        for i in ti.static(range(b.n)):
            t = b[i] / f.scale[i]
            for j in ti.static(range(i)):
                t -= f.lower[i, j] * x[j]
            x[i] = t / f.lower[i, i]
        for i in ti.static(range(b.n - 1, -1, -1)):
            t = x[i] / f.diagonal[i]
            for j in ti.static(range(i + 1, b.n)):
                t -= f.lower[j, i] * x[j]
            x[i] = t / f.lower[i, i]
        x = x / f.scale
    return x, f.failure < 0
