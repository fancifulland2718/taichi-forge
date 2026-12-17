"""Pivoted single-system solve. Factor reuse is handled by linalg.small."""


from taichi_forge.lang import impl, ops
from taichi_forge.lang.impl import static
from taichi_forge.lang.kernel_impl import func, pyfunc
from taichi_forge.lang.matrix import Matrix, Vector
from taichi_forge.lang.misc import loop_config
from taichi_forge.types import f32, f64
from taichi_forge.types.annotations import template


@pyfunc
def _solve_pivoted(mat: template(), rhs: template()):
    # Runtime loops avoid cubic Python/static expansion. These loops must be
    # serial even when this helper is called at the top level of a kernel.
    n = static(mat.n)
    columns = static(rhs.m)
    a = mat * 1
    result = rhs * 1
    valid = 1
    if static(impl.inside_kernel()):
        loop_config(serialize=True)
    for k in range(n):
        pivot = k
        magnitude = ops.abs(a[k, k])
        for row in range(k + 1, n):
            if ops.abs(a[row, k]) > magnitude:
                magnitude = ops.abs(a[row, k])
                pivot = row
        if magnitude == 0:
            valid = 0
        else:
            if pivot != k:
                for column in range(n):
                    a[k, column], a[pivot, column] = a[pivot, column], a[k, column]
                for column in range(columns):
                    result[k, column], result[pivot, column] = result[pivot, column], result[k, column]
            for row in range(k + 1, n):
                scale = a[row, k] / a[k, k]
                a[row, k] = 0
                for column in range(k + 1, n):
                    a[row, column] -= scale * a[k, column]
                for column in range(columns):
                    result[row, column] -= scale * result[k, column]
    # An explicit device assertion can terminate a CUDA thread, so omit it
    # entirely outside debug mode before executing the NaN fallback.
    if static(not impl.inside_kernel() or impl.current_cfg().debug):
        assert valid != 0, "Matrix is singular in linear solve."
    if valid:
        for reverse_row in range(n):
            row = n - reverse_row - 1
            for column in range(columns):
                for j in range(row + 1, n):
                    result[row, column] -= a[row, j] * result[j, column]
                result[row, column] /= a[row, row]
    else:
        for row in range(n):
            for column in range(columns):
                result[row, column] = _singular_result
    return result


_singular_result = float("nan")


@func
def _solve_large(mat: template(), rhs: template(), dtype: template()):
    n = static(mat.n)
    result = _solve_pivoted(mat.cast(dtype), Matrix([[rhs[i]] for i in static(range(n))], dtype))
    return Vector([result[i, 0] for i in static(range(n))], dtype)


@func
def _gauss_elimination_2x2(Ab, dt):
    if ops.abs(Ab[0, 0]) < ops.abs(Ab[1, 0]):
        Ab[0, 0], Ab[1, 0] = Ab[1, 0], Ab[0, 0]
        Ab[0, 1], Ab[1, 1] = Ab[1, 1], Ab[0, 1]
        Ab[0, 2], Ab[1, 2] = Ab[1, 2], Ab[0, 2]
    if static(impl.current_cfg().debug):
        if Ab[0, 0] == 0.0:
            print("Warning: Matrix is singular in linear solve. First pivot is zero. Returning a zero placeholder.")
            Ab[0, 0], Ab[1, 1] = 1.0, 1.0
            Ab[0, 2], Ab[1, 2] = 0.0, 0.0
    scale = Ab[1, 0] / Ab[0, 0]
    Ab[1, 0] = 0.0
    for k in static(range(1, 3)):
        Ab[1, k] -= Ab[0, k] * scale
    if static(impl.current_cfg().debug):
        if Ab[1, 1] == 0.0:
            print("Warning: Matrix is singular in linear solve. Last pivot is zero. Returning a zero placeholder.")
            Ab[1, 1] = 1.0
            Ab[0, 2], Ab[1, 2] = 0.0, 0.0
    x = Vector.zero(dt, 2)
    # Back substitution
    x[1] = Ab[1, 2] / Ab[1, 1]
    x[0] = (Ab[0, 2] - Ab[0, 1] * x[1]) / Ab[0, 0]
    return x


@func
def _gauss_elimination_3x3(Ab, dt):
    for i in static(range(3)):
        max_row = i
        max_v = ops.abs(Ab[i, i])
        for j in static(range(i + 1, 3)):
            if ops.abs(Ab[j, i]) > max_v:
                max_row = j
                max_v = ops.abs(Ab[j, i])
        assert max_v != 0.0, "Matrix is singular in linear solve."
        if i != max_row:
            if max_row == 1:
                for col in static(range(4)):
                    Ab[i, col], Ab[1, col] = Ab[1, col], Ab[i, col]
            else:
                for col in static(range(4)):
                    Ab[i, col], Ab[2, col] = Ab[2, col], Ab[i, col]
        assert Ab[i, i] != 0.0, "Matrix is singular in linear solve."
        for j in static(range(i + 1, 3)):
            scale = Ab[j, i] / Ab[i, i]
            Ab[j, i] = 0.0
            for k in static(range(i + 1, 4)):
                Ab[j, k] -= Ab[i, k] * scale
    # Back substitution
    x = Vector.zero(dt, 3)
    for i in static(range(2, -1, -1)):
        x[i] = Ab[i, 3]
        for k in static(range(i + 1, 3)):
            x[i] -= Ab[i, k] * x[k]
        x[i] = x[i] / Ab[i, i]
    return x


@func
def _combine(A, b, dt):
    n = static(A.n)
    Ab = Matrix.zero(dt, n, n + 1)
    for i in static(range(n)):
        for j in static(range(n)):
            Ab[i, j] = A[i, j]
    for i in static(range(n)):
        Ab[i, n] = b[i]
    return Ab


def solve(A, b, dt=None):
    """Solve a nonsingular fixed-size square system using pivoted elimination.

    Dimensions other than 2 and 3 use serial runtime loops, without cubic static
    expansion or a fixed upper dimension limit. Use f32 or f64. In debug mode
    a zero pivot warns and returns a zero placeholder for 2x2 systems and
    asserts for other sizes. The runtime-loop path returns NaNs in
    non-debug mode with fast_math=False. No regularization is applied.

    Args:
        A (ti.Matrix(n, n)): input nxn matrix `A`.
        b (ti.Vector(n, 1)): input nx1 vector `b`.
        dt (DataType): The datatype for the `A` and `b`.

    Returns:
        x (ti.Vector(n, 1)): the solution of Ax=b.
    """
    assert A.n == A.m, "Only square matrix is supported"
    assert A.n >= 1, "The matrix dimension must be positive"
    assert A.m == b.n, "Matrix and Vector dimension dismatch"
    assert len(b.get_shape()) == 1, "The right-hand side must be a vector"
    if dt is None:
        dt = impl.get_runtime().default_fp
    if A.n not in (2, 3):
        assert dt in (f32, f64), "Small matrix solve requires f32 or f64"
        return _solve_large(A, b, dt)
    Ab = _combine(A, b, dt)
    if A.n == 2:
        return _gauss_elimination_2x2(Ab, dt)
    if A.n == 3:
        return _gauss_elimination_3x3(Ab, dt)
    raise Exception("Solver only supports 2D and 3D matrices.")
