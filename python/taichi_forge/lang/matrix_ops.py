import taichi_forge.lang.ops as ops_mod
from taichi_forge._lib import core as _ti_core
from taichi_forge.lang import impl
from taichi_forge.lang.impl import static
from taichi_forge.lang.kernel_impl import func, pyfunc
from taichi_forge.lang.matrix import Matrix, Vector
from taichi_forge.linalg._dense_solve import _solve_large as _solve_large, _solve_pivoted
from taichi_forge.lang.matrix_ops_utils import (
    arg_at,
    arg_foreach_check,
    assert_list,
    assert_tensor,
    assert_vector,
    check_matmul,
    check_transpose,
    dim_lt,
    is_int_const,
    preconditions,
    same_shapes,
    square_matrix,
)
from taichi_forge.types.annotations import template
from taichi_forge.types.primitive_types import f32, f64, i64, u64


@preconditions(arg_at(0, assert_tensor))
@pyfunc
def _reduce(mat, fun: template()):
    shape = static(mat.get_shape())
    if static(len(shape) == 1):
        result = mat[0]
        for i in static(range(1, shape[0])):
            result = fun(result, mat[i])
        return result
    result = mat[0, 0]
    for i in static(range(shape[0])):
        for j in static(range(shape[1])):
            if static(i != 0 or j != 0):
                result = fun(result, mat[i, j])
    return result


@pyfunc
def _filled_vector(n: template(), dtype: template(), val: template()):
    return Vector([val for _ in static(range(n))], dtype)


@pyfunc
def _filled_matrix(n: template(), m: template(), dtype: template(), val: template()):
    return Matrix([[val for _ in static(range(m))] for _ in static(range(n))], dtype)


@pyfunc
def _unit_vector(n: template(), i: template(), dtype: template()):
    return Vector([i == j for j in static(range(n))], dtype)


@pyfunc
def _identity_matrix(n: template(), dtype: template()):
    return Matrix([[i == j for j in static(range(n))] for i in static(range(n))], dtype)


@preconditions(
    arg_at(0, lambda xs: same_shapes(*xs)),
    arg_foreach_check(
        0,
        fns=[assert_vector(), assert_list],
        logic="or",
        msg="Cols/rows must be a list of lists, or a list of vectors",
    ),
)
@pyfunc
def rows(rows):  # pylint: disable=W0621
    return Matrix([[x for x in row] for row in rows])


@pyfunc
def cols(cols):  # pylint: disable=W0621
    return rows(cols).transpose()


@pyfunc
def E(mat: template(), x: template(), y: template(), n: template()):
    return mat[x % n, y % n]


@preconditions(square_matrix, dim_lt(0, 5))
@pyfunc
def determinant(mat):
    shape = static(mat.get_shape())
    if static(shape[0] == 1):
        return mat[0, 0]
    if static(shape[0] == 2):
        return mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0]
    if static(shape[0] == 3):
        return (
            mat[0, 0] * (mat[1, 1] * mat[2, 2] - mat[2, 1] * mat[1, 2])
            - mat[1, 0] * (mat[0, 1] * mat[2, 2] - mat[2, 1] * mat[0, 2])
            + mat[2, 0] * (mat[0, 1] * mat[1, 2] - mat[1, 1] * mat[0, 2])
        )
    if static(shape[0] == 4):
        det = mat[0, 0] * 0  # keep type
        for i in static(range(4)):
            det = det + (-1) ** i * (
                mat[i, 0]
                * (
                    E(mat, i + 1, 1, 4)
                    * (E(mat, i + 2, 2, 4) * E(mat, i + 3, 3, 4) - E(mat, i + 3, 2, 4) * E(mat, i + 2, 3, 4))
                    - E(mat, i + 2, 1, 4)
                    * (E(mat, i + 1, 2, 4) * E(mat, i + 3, 3, 4) - E(mat, i + 3, 2, 4) * E(mat, i + 1, 3, 4))
                    + E(mat, i + 3, 1, 4)
                    * (E(mat, i + 1, 2, 4) * E(mat, i + 2, 3, 4) - E(mat, i + 2, 2, 4) * E(mat, i + 1, 3, 4))
                )
            )
        return det
    # unreachable
    return None


@preconditions(square_matrix)
@pyfunc
def inverse(mat):
    shape = static(mat.get_shape())
    if static(shape[0] > 4):
        # Division promotes integer inputs and preserves floating input types.
        floating = mat / 1
        zero = floating[0, 0] * 0
        identity = Matrix([[zero + (i == j) for j in static(range(shape[0]))] for i in static(range(shape[0]))])
        return _solve_pivoted(floating, identity)
    if static(shape[0] == 1):
        return Matrix([[1.0 / mat[0, 0]]])
    # A = D B. Keep the minors and determinant of B in range, then
    # rescale columns of its inverse (A^-1 = B^-1 D^-1). Separate row
    # scales also preserve a tiny row beside an unrelated large one.
    n = static(shape[0])
    floating = mat / 1
    scales = Vector([max(Vector([abs(floating[i, j]) for j in static(range(n))])) for i in static(range(n))])
    factors = 1.0 / ops_mod.select(scales == 0, 1, scales)
    balanced = Matrix([[floating[i, j] * factors[i] for j in static(range(n))] for i in static(range(n))])
    result = _inverse_adjugate(balanced)
    return Matrix([[result[i, j] * factors[j] for j in static(range(n))] for i in static(range(n))])


@pyfunc
def _inverse_adjugate(mat):
    shape = static(mat.get_shape())
    inv_determinant = 1.0 / determinant(mat)
    if static(shape[0] == 2):
        return inv_determinant * Matrix([[mat[1, 1], -mat[0, 1]], [-mat[1, 0], mat[0, 0]]])
    if static(shape[0] == 3):
        return inv_determinant * Matrix(
            [
                [
                    E(mat, i + 1, j + 1, 3) * E(mat, i + 2, j + 2, 3)
                    - E(mat, i + 2, j + 1, 3) * E(mat, i + 1, j + 2, 3)
                    for i in static(range(3))
                ]
                for j in static(range(3))
            ]
        )
    if static(shape[0] == 4):
        return inv_determinant * Matrix(
            [
                [
                    (-1) ** (i + j)
                    * (
                        (
                            E(mat, i + 1, j + 1, 4)
                            * (
                                E(mat, i + 2, j + 2, 4) * E(mat, i + 3, j + 3, 4)
                                - E(mat, i + 3, j + 2, 4) * E(mat, i + 2, j + 3, 4)
                            )
                            - E(mat, i + 2, j + 1, 4)
                            * (
                                E(mat, i + 1, j + 2, 4) * E(mat, i + 3, j + 3, 4)
                                - E(mat, i + 3, j + 2, 4) * E(mat, i + 1, j + 3, 4)
                            )
                            + E(mat, i + 3, j + 1, 4)
                            * (
                                E(mat, i + 1, j + 2, 4) * E(mat, i + 2, j + 3, 4)
                                - E(mat, i + 2, j + 2, 4) * E(mat, i + 1, j + 3, 4)
                            )
                        )
                    )
                    for i in static(range(4))
                ]
                for j in static(range(4))
            ]
        )
    # unreachable
    return None


@preconditions(check_transpose)
@pyfunc
def transpose(mat):
    shape = static(mat.get_shape())
    return Matrix([[mat[i, j] for i in static(range(shape[0]))] for j in static(range(shape[1]))])


@preconditions(arg_at(0, is_int_const))
@pyfunc
def diag(dim: template(), val: template()):
    return Matrix([[val if i == j else 0 for j in static(range(dim))] for i in static(range(dim))])


@preconditions(assert_tensor)
@pyfunc
def sum(mat):  # pylint: disable=W0622
    return _reduce(mat, ops_mod.add)


@preconditions(assert_tensor)
@pyfunc
def norm_sqr(mat):
    return sum(mat * mat)


@pyfunc
def _scaled_norm(mat, eps, inverse: template()):
    # In strict mode move extreme exponents by half the exponent range.
    # Exact powers of two leave ordinary products and their derivatives
    # unchanged. Include the additive squared-norm epsilon in the scale.
    up = f64(static(2.0**512)) if static(mat.element_type() == f64) else f32(static(2.0**64))
    down = f64(static(2.0**-512)) if static(mat.element_type() == f64) else f32(static(2.0**-64))
    peak = ops_mod.max(abs(mat).max(), ops_mod.sqrt(abs(eps)))
    small, large = peak < down * 256, peak > up / 256
    factor = ops_mod.select(small, up, ops_mod.select(large, down, 1.0))
    sq = norm_sqr(mat * factor) + (eps * factor) * factor
    if static(inverse):
        return ops_mod.rsqrt(sq) * factor
    return ops_mod.sqrt(sq) * ops_mod.select(small, down, ops_mod.select(large, up, 1.0))


@preconditions(arg_at(0, assert_tensor))
@pyfunc
def norm(mat, eps=0.0):
    """Return sqrt(sum(mat * mat) + eps). Strict f32/f64 kernels rescale extreme magnitudes."""
    if static(impl.inside_kernel() and _ti_core.is_integral(mat.element_type())):
        # Keep norm_sqr's integer contract, but form floating norms in the
        # configured real precision before the first product.
        if static(mat.element_type() in (i64, u64)):
            # A u64 lane can round up to 2**64 in f32. A fixed binary
            # scale keeps the square representable without a max reduction.
            scaled = ops_mod.cast(mat, float) * (1.0 / 256.0)
            return 256.0 * ops_mod.sqrt(norm_sqr(scaled) + eps * (1.0 / 65536.0))
        return ops_mod.sqrt(norm_sqr(ops_mod.cast(mat, float)) + eps)
    if static(impl.inside_kernel() and not impl.current_cfg().fast_math and mat.element_type() in (f32, f64)):
        return _scaled_norm(mat, eps, False)
    return ops_mod.sqrt(norm_sqr(mat) + eps)


@preconditions(arg_at(0, assert_tensor))
@pyfunc
def norm_inv(mat, eps=0.0):
    """Return the reciprocal norm with the same scaling policy as norm()."""
    if static(impl.inside_kernel() and _ti_core.is_integral(mat.element_type())):
        return 1.0 / norm(mat, eps)
    if static(impl.inside_kernel() and not impl.current_cfg().fast_math and mat.element_type() in (f32, f64)):
        return _scaled_norm(mat, eps, True)
    return ops_mod.rsqrt(norm_sqr(mat) + eps)


@preconditions(arg_at(0, assert_vector()))
@pyfunc
def normalized(vec, eps=0.0):
    invlen = 1 / (norm(vec) + eps)
    return invlen * vec


@preconditions(assert_tensor)
@pyfunc
def any(mat):  # pylint: disable=W0622
    return _reduce(mat != 0, ops_mod.logical_or) and True


@preconditions(assert_tensor)
@pyfunc
def all(mat):  # pylint: disable=W0622
    return _reduce(mat != 0, ops_mod.logical_and) and True


@preconditions(assert_tensor)
@pyfunc
def max(mat):  # pylint: disable=W0622
    return _reduce(mat, ops_mod.max_impl)


@preconditions(assert_tensor)
@pyfunc
def min(mat):  # pylint: disable=W0622
    return _reduce(mat, ops_mod.min_impl)


@preconditions(square_matrix)
@pyfunc
def trace(mat):
    shape = static(mat.get_shape())
    result = mat[0, 0]
    # TODO: get rid of static when
    # CHI IR Tensor repr is ready stable
    for i in static(range(1, shape[0])):
        result = result + mat[i, i]
    return result


@preconditions(arg_at(0, assert_tensor))
@pyfunc
def fill(mat: template(), val):
    shape = static(mat.get_shape())
    if static(len(shape) == 1):
        for i in static(range(shape[0])):
            mat[i] = val
    else:
        for i in static(range(shape[0])):
            for j in static(range(shape[1])):
                mat[i, j] = val


@preconditions(check_matmul)
@pyfunc
def _matmul_helper(mat_x, mat_y):
    shape_x = static(mat_x.get_shape())
    shape_y = static(mat_y.get_shape())
    if static(len(shape_x) == 1 and len(shape_y) == 1):
        return dot(mat_x, mat_y)
    # Seed each dot product independently. A shared product times zero can
    # turn one overflowing term into NaN in every row and column.
    first = (
        Vector([mat_x[i, 0] * mat_y[0] for i in static(range(shape_x[0]))])
        if static(len(shape_y) == 1)
        else Matrix(
            [[mat_x[i, 0] * mat_y[0, j] for j in static(range(shape_y[1]))] for i in static(range(shape_x[0]))]
        )
    )
    # Preserve promotion to at least the default integer width for accumulation.
    result = first + 0 if static(impl.inside_kernel() and _ti_core.is_integral(first.element_type())) else first
    if static(len(shape_y) == 1):
        for i in static(range(shape_x[0])):
            for k in static(range(1, shape_x[1])):
                result[i] = result[i] + mat_x[i, k] * mat_y[k]
    else:
        for i in static(range(shape_x[0])):
            for j in static(range(shape_y[1])):
                for k in static(range(1, shape_x[1])):
                    result[i, j] = result[i, j] + mat_x[i, k] * mat_y[k, j]
    return result


@pyfunc
def matmul(mat_x, mat_y):
    shape_x = static(mat_x.get_shape())
    shape_y = static(mat_y.get_shape())
    if static(len(shape_x) == 1 and len(shape_y) == 2):
        return _matmul_helper(transpose(mat_y), mat_x)
    return _matmul_helper(mat_x, mat_y)


@preconditions(
    arg_at(0, assert_vector("lhs for dot is not a vector")),
    arg_at(1, assert_vector("rhs for dot is not a vector")),
)
@pyfunc
def dot(vec_x, vec_y):
    return sum(vec_x * vec_y)


@preconditions(
    arg_at(0, assert_vector("lhs for cross is not a vector")),
    arg_at(1, assert_vector("rhs for cross is not a vector")),
    same_shapes,
    arg_at(0, dim_lt(0, 4)),
)
@pyfunc
def cross(vec_x, vec_y):
    shape = static(vec_x.get_shape())
    if static(shape[0] == 2):
        return vec_x[0] * vec_y[1] - vec_x[1] * vec_y[0]
    if static(shape[0] == 3):
        return Vector(
            [
                vec_x[1] * vec_y[2] - vec_x[2] * vec_y[1],
                vec_x[2] * vec_y[0] - vec_x[0] * vec_y[2],
                vec_x[0] * vec_y[1] - vec_x[1] * vec_y[0],
            ]
        )
    return None


@preconditions(
    arg_at(0, assert_vector("lhs for outer_product is not a vector")),
    arg_at(1, assert_vector("rhs for outer_product is not a vector")),
)
@pyfunc
def outer_product(vec_x, vec_y):
    shape_x = static(vec_x.get_shape())
    shape_y = static(vec_y.get_shape())
    return Matrix([[vec_x[i] * vec_y[j] for j in static(range(shape_y[0]))] for i in static(range(shape_x[0]))])


@preconditions(assert_tensor)
@func
def cast(mat, dtype: template()):
    return ops_mod.cast(mat, dtype)
