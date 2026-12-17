"""In-kernel SVD, polar and eigen decompositions for small matrices."""


from taichi_forge.lang import impl, ops
from taichi_forge.lang.impl import get_runtime, static
from taichi_forge.lang.kernel_impl import func
from taichi_forge.lang.matrix import Matrix, Vector
from taichi_forge.types import f32, f64
from taichi_forge.types.annotations import template


@func
def _polar_decompose2d(A, dt):
    """Perform polar decomposition (A=UP) for 2x2 matrix.
    Mathematical concept refers to https://en.wikipedia.org/wiki/Polar_decomposition.

    Args:
        A (ti.Matrix(2, 2)): input 2x2 matrix `A`.
        dt (DataType): date type of elements in matrix `A`, typically accepts ti.f32 or ti.f64.

    Returns:
        Decomposed 2x2 matrices `U` and `P`. `U` is a 2x2 orthogonal matrix
        and `P` is a 2x2 positive or semi-positive definite matrix.
    """
    U = Matrix.identity(dt, 2)
    P = ops.cast(A, dt)
    zero = ops.cast(0.0, dt)
    # if A is a zero matrix we simply return the pair (I, A)
    if A[0, 0] == zero and A[0, 1] == zero and A[1, 0] == zero and A[1, 1] == zero:
        pass
    else:
        detA = A[0, 0] * A[1, 1] - A[1, 0] * A[0, 1]
        adetA = abs(detA)
        B = Matrix(
            [
                [A[0, 0] + A[1, 1], A[0, 1] - A[1, 0]],
                [A[1, 0] - A[0, 1], A[1, 1] + A[0, 0]],
            ],
            dt,
        )

        if detA < zero:
            B = Matrix(
                [
                    [A[0, 0] - A[1, 1], A[0, 1] + A[1, 0]],
                    [A[1, 0] + A[0, 1], A[1, 1] - A[0, 0]],
                ],
                dt,
            )
        # here det(B) != 0 if A is not the zero matrix
        adetB = abs(B[0, 0] * B[1, 1] - B[1, 0] * B[0, 1])
        k = ops.cast(1.0, dt) / ops.sqrt(adetB)
        U = B * k
        P = (A.transpose() @ A + adetA * Matrix.identity(dt, 2)) * k

    return U, P


@func
def _polar_decompose3d(A, dt):
    """Perform polar decomposition (A=UP) for 3x3 matrix.

    Mathematical concept refers to https://en.wikipedia.org/wiki/Polar_decomposition.

    Args:
        A (ti.Matrix(3, 3)): input 3x3 matrix `A`.
        dt (DataType): date type of elements in matrix `A`, typically accepts ti.f32 or ti.f64.

    Returns:
        Decomposed 3x3 matrices `U` and `P`.
    """
    U, sig, V = _svd3d(A, dt)
    return U @ V.transpose(), V @ sig @ V.transpose()


# https://www.seas.upenn.edu/~cffjiang/research/svd/svd.pdf
@func
def _svd2d(A, dt):
    """Perform singular value decomposition (A=USV^T) for 2x2 matrix.

    Mathematical concept refers to https://en.wikipedia.org/wiki/Singular_value_decomposition.

    Args:
        A (ti.Matrix(2, 2)): input 2x2 matrix `A`.
        dt (DataType): date type of elements in matrix `A`, typically accepts ti.f32 or ti.f64.

    Returns:
        Decomposed 2x2 matrices `U`, 'S' and `V`.
    """
    # Normalize before the quadratic products in the polar factorization.
    scale = abs(A).max()
    divisor = ops.select(scale == 0, ops.cast(1, dt), scale)
    R, S = _polar_decompose2d(A / divisor, dt)
    values, V = _symmetric_pair(S[0, 0], S[1, 1], S[0, 1], dt)
    sigma = Matrix.zero(dt, 2, 2)
    sigma[0, 0] = ops.max(values[0], 0) * scale
    sigma[1, 1] = ops.max(values[1], 0) * scale
    return R @ V, sigma, V


@func
def _svd3d_result(dt: template(), entries: template()):
    # These are expressions produced by this invocation of the SVD intrinsic,
    # not Python closure state. Pass them through the normal inline ABI so a
    # deployment capture does not mistake them for undeclared model constants.
    U = Matrix.zero(dt, 3, 3)
    V = Matrix.zero(dt, 3, 3)
    sigma = Matrix.zero(dt, 3, 3)
    for i in static(range(3)):
        for j in static(range(3)):
            U[i, j] = entries[i * 3 + j]
            V[i, j] = entries[9 + i * 3 + j]
        sigma[i, i] = entries[18 + i]
    return U, sigma, V


@func
def _svd3d(A, dt: template(), iters: template() = None):
    # The intrinsic uses absolute cutoffs. Scaling keeps the rotation
    # invariant and preserves the signed 3D singular-value convention.
    B = ops.cast(A, dt)
    scale = abs(B).max()
    divisor = ops.select(scale == 0, ops.cast(1, dt), scale)
    U, sigma, V = _svd3d_unit(B / divisor, dt, iters)
    for i in static(range(3)):
        sigma[i, i] *= scale
    return U, sigma, V


def _svd3d_unit(A, dt, iters):
    """Perform singular value decomposition (A=USV^T) for 3x3 matrix.

    Mathematical concept refers to https://en.wikipedia.org/wiki/Singular_value_decomposition.

    Args:
        A (ti.Matrix(3, 3)): input 3x3 matrix `A`.
        dt (DataType): date type of elements in matrix `A`, typically accepts ti.f32 or ti.f64.
        iters (int): iteration number to control algorithm precision.

    Returns:
        Decomposed 3x3 matrices `U`, 'S' and `V`.
    """
    assert A.n == 3 and A.m == 3
    assert dt in [f32, f64]
    if iters is None:
        if dt == f32:
            iters = 5
        else:
            iters = 8
    if dt == f32:
        rets = get_runtime().compiling_callable.ast_builder().sifakis_svd_f32(A.ptr, iters)
    else:
        rets = get_runtime().compiling_callable.ast_builder().sifakis_svd_f64(A.ptr, iters)
    assert len(rets) == 21
    return _svd3d_result(dt, rets)


@func
def _eig2x2(A, dt):
    """Compute the eigenvalues and right eigenvectors (Av=lambda v) of a 2x2 real matrix.

    Mathematical concept refers to https://en.wikipedia.org/wiki/Eigendecomposition_of_a_matrix.

    Args:
        A (ti.Matrix(2, 2)): input 2x2 matrix `A`.
        dt (DataType): date type of elements in matrix `A`, typically accepts ti.f32 or ti.f64.

    Returns:
        eigenvalues (ti.Matrix(2, 2)): The eigenvalues in complex form. Each row stores one eigenvalue. The first number of the eigenvalue represents the real part and the second number represents the imaginary part.
        eigenvectors: (ti.Matrix(4, 2)): The eigenvectors in complex form. Each column stores one eigenvector. Each eigenvector consists of 2 entries, each of which is represented by two numbers for its real part and imaginary part.
    """
    B = ops.cast(A, dt)
    a, b, c, d = B[0, 0], B[0, 1], B[1, 0], B[1, 1]
    center, delta = a * 0.5 + d * 0.5, a * 0.5 - d * 0.5
    # Form the discriminant around the center. An unrelated large trace
    # must not erase the direction of a nearly repeated pair.
    scale = ops.max(abs(delta), abs(b), abs(c))
    values = Matrix([[center, 0], [center, 0]], dt=dt)
    vectors = Matrix.zero(dt, 4, 2)
    if scale == 0:
        vectors[0, 0], vectors[2, 1] = 1, 1
    else:
        h, u, v = delta / scale, b / scale, c / scale
        # The columns and the roots need different scales. For reciprocal
        # off-diagonals, b*c can be one even when (b/scale)*(c/scale) vanishes.
        radius = ops.max(abs(delta), ops.sqrt(abs(b)) * ops.sqrt(abs(c)))
        divisor = ops.select(radius == 0, ops.cast(1, dt), radius)
        z = delta / divisor
        gap = z * z + (b / divisor) * (c / divisor)
        root = radius * ops.sqrt(abs(gap))
        real = ops.select(gap >= 0, root, ops.cast(0, dt))
        imag = ops.select(gap < 0, root, ops.cast(0, dt))
        dr, di = real / scale, imag / scale
        for i in static(range(2)):
            sign = 1 - 2 * i
            values[i, 0] += sign * real
            values[i, 1] = sign * imag
            # Both columns of A - lambda_other I solve this eigenproblem.
            # Choose the larger one, including for a defective double root.
            left = Vector([h + sign * dr, sign * di, v, 0], dt=dt)
            right = Vector([u, 0, -h + sign * dr, sign * di], dt=dt)
            if right.norm_sqr() > left.norm_sqr():
                left = right
            vectors[:, i] = left.normalized()
        if b == 0 or c == 0:
            # Exact roots of a triangular matrix, including a tiny diagonal.
            values[0, 0], values[1, 0] = ops.max(a, d), ops.min(a, d)
        elif real > 0 and abs(abs(center) - real) < 0.25 * real:
            # Recover the cancelled root by the product identity. Divide
            # the larger factor first when scaling down, the smaller when
            # scaling up, to keep reciprocal off-diagonals in range.
            large = ops.select(center > 0, values[0, 0], values[1, 0])
            if (abs(b) > abs(c)) != (abs(large) > 1):
                b, c = c, b
            if (abs(a) > abs(d)) != (abs(large) > 1):
                a, d = d, a
            small = (a / large) * d - (b / large) * c
            if center > 0:
                values[1, 0] = small
            else:
                values[0, 0] = small
    return values, vectors


@func
def _jacobi_tangent(a, d, b, dt):
    # Use the smaller ratio, so no square exceeds one. Keep the
    # identity rotation when both the gap and coupling vanish.
    delta = d * 0.5 - a * 0.5
    t = ops.cast(0, dt)
    # At b = 0 with distinct diagonals this branch retains the derivative
    # of the rotation tangent with respect to b.
    if abs(delta) > abs(b):
        r = b / delta
        t = r / (1 + ops.sqrt(1 + r * r))
    elif b != 0:
        r = delta / b
        t = ops.select(r < 0, -1, 1) / (abs(r) + ops.sqrt(1 + r * r))
    return t


@func
def _symmetric_pair(a, d, b, dt):
    t = _jacobi_tangent(a, d, b, dt)
    c = 1 / ops.sqrt(1 + t * t)
    s = t * c
    first, second = a - t * b, d + t * b
    vectors = Matrix([[c, s], [-s, c]], dt=dt)
    if first < second:
        first, second = second, first
        vectors = Matrix([[s, -c], [c, s]], dt=dt)
    return Vector([first, second], dt=dt), vectors


@func
def _sym_eig2x2(A, dt):
    """Compute the eigenvalues and right eigenvectors (Av=lambda v) of a 2x2 real symmetric matrix.

    Mathematical concept refers to https://en.wikipedia.org/wiki/Eigendecomposition_of_a_matrix.

    Args:
        A (ti.Matrix(2, 2)): input 2x2 symmetric matrix `A`.
        dt (DataType): date type of elements in matrix `A`, typically accepts ti.f32 or ti.f64.

    Returns:
        eigenvalues (ti.Vector(2)): The eigenvalues. Each entry store one eigen value.
        eigenvectors (ti.Matrix(2, 2)): The eigenvectors. Each column stores one eigenvector.
    """
    assert (A == A.transpose()).all(), "A needs to be symmetric"
    B = ops.cast(A, dt)
    return _symmetric_pair(B[0, 0], B[1, 1], B[0, 1], dt)


@func
def dsytrd3(A, Q, dt):
    Q = Matrix.identity(dt, 3)
    e = Vector([0.0, 0.0, 0.0], dt=dt)
    u = Vector([0.0, 0.0, 0.0], dt=dt)
    q = Vector([0.0, 0.0, 0.0], dt=dt)
    d = Vector([0.0, 0.0, 0.0], dt=dt)
    h = A[0, 1] ** 2 + A[0, 2] ** 2
    g = 0.0
    if A[0, 1] > 0:
        g = -ops.sqrt(h)
    else:
        g = ops.sqrt(h)
    e[0] = g
    f = g * A[0, 1]
    u[1] = A[0, 1] - g
    u[2] = A[0, 2]
    omega = h - f
    if omega > 0.0:
        omega = 1.0 / omega
        K = 0.0
        f = A[1, 1] * u[1] + A[1, 2] * u[2]
        q[1] = omega * f  # p
        K += u[1] * f  # u* A u

        f = A[1, 2] * u[1] + A[2, 2] * u[2]
        q[2] = omega * f  # p
        K += u[2] * f  # u* A u

        K *= 0.5 * omega * omega

        q[1] = q[1] - K * u[1]
        q[2] = q[2] - K * u[2]

        d[0] = A[0, 0]
        d[1] = A[1, 1] - 2.0 * q[1] * u[1]
        d[2] = A[2, 2] - 2.0 * q[2] * u[2]

        for j in range(1, 3):
            f = omega * u[j]
            for i in range(1, 3):
                Q[i, j] = Q[i, j] - f * u[i]

        # Calculate updated A[1, 2] and store it in e[1]
        e[1] = A[1, 2] - q[1] * u[2] - u[1] * q[2]
    else:
        d[0] = A[0, 0]
        d[1] = A[1, 1]
        d[2] = A[2, 2]
        e[1] = A[1, 2]
    return d, e, Q


@func
def dsyevq3(A, Q, w, dt):
    # Compatibility entry for callers of the old fallback. Its workspace
    # arguments can contain partially written candidate vectors.
    values, vectors = _sym_eig3x3(A, dt)
    return vectors, values


@func
def _sym_eig3x3(A, dt):
    """Cyclic Jacobi eigensystem, sorted by ascending eigenvalue.

    Accumulate the rotations into an independent orthonormal basis. The
    off-diagonal entries are the residual in this basis, so the stopping
    test needs neither a second matrix product nor trigonometric functions.
    """
    assert (A == A.transpose()).all(), "A needs to be symmetric"
    B = ops.cast(A, dt)
    Q = Matrix.identity(dt, 3)
    eps = ops.cast(1.1920928955078125e-7, dt)
    if static(dt == f64):
        eps = ops.cast(2.220446049250313e-16, dt)
    sweep = 0
    while sweep < 8:
        changed = 0
        for p, q, k in static(((0, 1, 2), (0, 2, 1), (1, 2, 0))):
            a, d, b = B[p, p], B[q, q], B[p, q]
            if abs(b) > eps * ops.max(abs(a), abs(d)):
                changed = 1
                t = _jacobi_tangent(a, d, b, dt)
                c = 1 / ops.sqrt(1 + t * t)
                s = t * c
                B[p, p], B[q, q] = a - t * b, d + t * b
                B[p, q], B[q, p] = 0, 0
                x, y = B[k, p], B[k, q]
                B[k, p], B[k, q] = c * x - s * y, s * x + c * y
                B[p, k], B[q, k] = B[k, p], B[k, q]
                for i in static(range(3)):
                    x, y = Q[i, p], Q[i, q]
                    Q[i, p], Q[i, q] = c * x - s * y, s * x + c * y
        if changed == 0:
            break
        sweep += 1
    eigenvalues = Vector([B[0, 0], B[1, 1], B[2, 2]], dt=dt)

    if eigenvalues[1] < eigenvalues[0]:
        tmp = eigenvalues[0]
        eigenvalues[0] = eigenvalues[1]
        eigenvalues[1] = tmp
        tmp2 = Q[:, 0]
        Q[:, 0] = Q[:, 1]
        Q[:, 1] = tmp2

    if eigenvalues[2] < eigenvalues[0]:
        tmp = eigenvalues[0]
        eigenvalues[0] = eigenvalues[2]
        eigenvalues[2] = tmp
        tmp2 = Q[:, 0]
        Q[:, 0] = Q[:, 2]
        Q[:, 2] = tmp2

    if eigenvalues[2] < eigenvalues[1]:
        tmp = eigenvalues[1]
        eigenvalues[1] = eigenvalues[2]
        eigenvalues[2] = tmp
        tmp2 = Q[:, 1]
        Q[:, 1] = Q[:, 2]
        Q[:, 2] = tmp2

    return eigenvalues, Q


def polar_decompose(A, dt=None):
    """Perform polar decomposition (A=UP) for arbitrary size matrix.

    Mathematical concept refers to https://en.wikipedia.org/wiki/Polar_decomposition.

    Args:
        A (ti.Matrix(n, n)): input nxn matrix `A`.
        dt (DataType): date type of elements in matrix `A`, typically accepts ti.f32 or ti.f64.

    Returns:
        Decomposed nxn matrices `U` and `P`.
    """
    if dt is None:
        dt = impl.get_runtime().default_fp
    if A.n == 2:
        return _polar_decompose2d(A, dt)
    if A.n == 3:
        return _polar_decompose3d(A, dt)
    raise Exception("Polar decomposition only supports 2D and 3D matrices.")


def svd(A, dt=None):
    """Perform singular value decomposition (A=USV^T) for arbitrary size matrix.

    Mathematical concept refers to https://en.wikipedia.org/wiki/Singular_value_decomposition.

    Args:
        A (ti.Matrix(n, n)): input nxn matrix `A`.
        dt (DataType): date type of elements in matrix `A`, typically accepts ti.f32 or ti.f64.

    Returns:
        Decomposed nxn matrices `U`, 'S' and `V`.
    """
    if dt is None:
        dt = impl.get_runtime().default_fp
    if A.n == 2:
        return _svd2d(A, dt)
    if A.n == 3:
        return _svd3d(A, dt)
    raise Exception("SVD only supports 2D and 3D matrices.")


def eig(A, dt=None):
    """Compute the eigenvalues and right eigenvectors of a real matrix.

    Mathematical concept refers to https://en.wikipedia.org/wiki/Eigendecomposition_of_a_matrix.

    Args:
        A (ti.Matrix(n, n)): 2D Matrix for which the eigenvalues and right eigenvectors will be computed.
        dt (DataType): The datatype for the eigenvalues and right eigenvectors.

    Returns:
        eigenvalues (ti.Matrix(n, 2)): The eigenvalues in complex form. Each row stores one eigenvalue. The first number of the eigenvalue represents the real part and the second number represents the imaginary part.
        eigenvectors (ti.Matrix(n*2, n)): The eigenvectors in complex form. Each column stores one eigenvector. Each eigenvector consists of n entries, each of which is represented by two numbers for its real part and imaginary part.
    """
    if dt is None:
        dt = impl.get_runtime().default_fp
    if A.n == 2:
        return _eig2x2(A, dt)
    raise Exception("Eigen solver only supports 2D matrices.")


def sym_eig(A, dt=None):
    """Compute the eigenvalues and right eigenvectors of a real symmetric matrix.

    Mathematical concept refers to https://en.wikipedia.org/wiki/Eigendecomposition_of_a_matrix.

    Args:
        A (ti.Matrix(n, n)): Symmetric Matrix for which the eigenvalues and right eigenvectors will be computed.
        dt (DataType): The datatype for the eigenvalues and right eigenvectors.

    Returns:
        eigenvalues (ti.Vector(n)): The eigenvalues. Each entry store one eigen value.
        eigenvectors (ti.Matrix(n, n)): The eigenvectors. Each column stores one eigenvector.
    """
    if dt is None:
        dt = impl.get_runtime().default_fp
    if A.n == 2:
        return _sym_eig2x2(A, dt)
    if A.n == 3:
        return _sym_eig3x3(A, dt)
    raise Exception("Symmetric eigen solver only supports 2D and 3D matrices.")
