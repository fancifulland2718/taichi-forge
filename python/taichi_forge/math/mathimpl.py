# pylint: disable=W0622
"""
Math functions for glsl-like functions and other stuff.
"""
import math
from typing import Final

from taichi_forge._lib import core as _ti_core
from taichi_forge.lang import impl, ops
from taichi_forge.lang.impl import static, zero
from taichi_forge.lang.kernel_impl import func
from taichi_forge.lang.matrix import Matrix
from taichi_forge.lang.ops import (
    acos,
    asin,
    atan2,
    ceil,
    cos,
    exp,
    floor,
    log,
    max,
    min,
    pow,
    round,
    sin,
    sqrt,
    tan,
    tanh,
)
from taichi_forge.types import matrix, template, vector
from taichi_forge.types.primitive_types import f32, f64, i32, i64, u32, u64

from .rotation import rot_by_axis, rot_yaw_pitch_roll, rotation2d, rotation3d

cfg = impl.default_cfg

e: Final[float] = math.e
"""The mathematical constant e = 2.718281….
Directly imported from the Python standard library `math`.
"""

pi: Final[float] = math.pi
"""The mathematical constant π = 3.141592….
Directly imported from the Python standard library `math`.
"""

inf = math.inf
"""A floating-point positive infinity. (For negative infinity, use `-inf`).
Directly imported from the Python standard library `math`.
"""

nan = math.nan
"""A floating-point "not a number" (NaN) value.
Directly imported from the Python standard library `math`
"""

vec2 = vector(2, cfg().default_fp)
"""2D floating vector type.
"""

vec3 = vector(3, cfg().default_fp)
"""3D floating vector type.
"""

vec4 = vector(4, cfg().default_fp)
"""4D floating vector type.
"""

ivec2 = vector(2, cfg().default_ip)
"""2D signed int vector type.
"""

ivec3 = vector(3, cfg().default_ip)
"""3D signed int vector type.
"""

ivec4 = vector(4, cfg().default_ip)
"""3D signed int vector type.
"""

uvec2 = vector(2, cfg().default_up)
"""2D unsigned int vector type.
"""

uvec3 = vector(3, cfg().default_up)
"""3D unsigned int vector type.
"""

uvec4 = vector(4, cfg().default_up)
"""4D unsigned int vector type.
"""

mat2 = matrix(2, 2, cfg().default_fp)
"""2x2 floating matrix type.
"""

mat3 = matrix(3, 3, cfg().default_fp)
"""3x3 floating matrix type.
"""

mat4 = matrix(4, 4, cfg().default_fp)
"""4x4 floating matrix type.
"""


@func
def mix(x, y, a):
    """Performs a linear interpolation between `x` and `y` using
    `a` to weight between them. The return value is computed as
    `x * (1 - a) + a * y`.

    The arguments can be scalars or :class:`~taichi_forge.Matrix`,
    as long as the operation can be performed.

    This function is similar to the `mix` function in GLSL.

    Args:
        x (:mod:`~taichi_forge.types.primitive_types`, :class:`~taichi_forge.Matrix`): Specify
            the start of the range in which to interpolate.
        y (:mod:`~taichi_forge.types.primitive_types`, :class:`~taichi_forge.Matrix`): Specify
            the end of the range in which to interpolate.
        a (:mod:`~taichi_forge.types.primitive_types`, :class:`~taichi_forge.Matrix`): Specify
            the weight to use to interpolate between x and y.

    Returns:
        (:mod:`~taichi_forge.types.primitive_types`, :class:`~taichi_forge.Matrix`): The linear
            interpolation of `x` and `y` by weight `a`.

    Example::

        >>> x = ti.Vector([1, 1, 1])
        >>> y = ti.Vector([2, 2, 2])
        >>> a = ti.Vector([1, 0, 0])
        >>> ti.math.mix(x, y, a)
        [2.000000, 1.000000, 1.000000]
        >>> x = ti.Matrix([[1, 2], [2, 3]], ti.f32)
        >>> y = ti.Matrix([[3, 5], [4, 5]], ti.f32)
        >>> a = 0.5
        >>> ti.math.mix(x, y, a)
        [[2.000000, 3.500000], [3.000000, 4.000000]]
    """
    return x * (1.0 - a) + y * a


@func
def clamp(x, xmin, xmax):
    """Constrain a value to lie between two further values, element-wise.
    The returned value is computed as `min(max(x, xmin), xmax)`.

    The arguments can be scalars or :class:`~taichi_forge.Matrix`,
    as long as they can be broadcasted to a common shape.

    Args:
        x (:mod:`~taichi_forge.types.primitive_types`, :class:`~taichi_forge.Matrix`): Specify
            the value to constrain.
        y (:mod:`~taichi_forge.types.primitive_types`, :class:`~taichi_forge.Matrix`): Specify
            the lower end of the range into which to constrain `x`.
        a (:mod:`~taichi_forge.types.primitive_types`, :class:`~taichi_forge.Matrix`): Specify
            the upper end of the range into which to constrain `x`.

    Returns:
        The value of `x` constrained to the range `xmin` to `xmax`.

    Example::

        >>> v = ti.Vector([0, 0.5, 1.0, 1.5])
        >>> ti.math.clamp(v, 0.5, 1.0)
        [0.500000, 0.500000, 1.000000, 1.000000]
        >>> x = ti.Matrix([[0, 1], [-2, 2]], ti.f32)
        >>> y = ti.Matrix([[1, 2], [1, 2]], ti.f32)
        >>> ti.math.clamp(x, 0.5, y)
        [[0.500000, 1.000000], [0.500000, 2.000000]]
    """
    return ops.min(xmax, ops.max(xmin, x))


@func
def step(edge, x):
    """Generate a step function by comparing two values, element-wise.

    `step` generates a step function by comparing `x` to edge.
    For element i of the return value, 0.0 is returned if x[i] < edge[i],
    and 1.0 is returned otherwise.

    The two arguments can be scalars or :class:`~taichi_forge.Matrix`,
    as long as they can be broadcasted to a common shape.

    Args:
        edge (:mod:`~taichi_forge.types.primitive_types`, :class:`~taichi_forge.Matrix`): Specify
            the location of the edge of the step function.
        x (:mod:`~taichi_forge.types.primitive_types`, :class:`~taichi_forge.Matrix`): Specify
            the value to be used to generate the step function.

    Returns:
        The return value is computed as `x >= edge`, with type promoted.

    Example::

        >>> x = ti.Matrix([[0, 1], [2, 3]], ti.f32)
        >>> y = 1
        >>> ti.math.step(x, y)
        [[1.000000, 1.000000], [0.000000, 0.000000]]
    """
    return ops.cast(x >= edge, float)


@func
def fract(x):
    """Compute the fractional part of the argument, element-wise.
    It's equivalent to `x - ti.floor(x)`.

    Args:
        x (:mod:`~taichi_forge.types.primitive_types`, :class:`~taichi_forge.Matrix`): The
            input value.

    Returns:
        The fractional part of `x`.

    Example::

        >>> x = ti.Vector([-1.2, -0.7, 0.3, 1.2])
        >>> ti.math.fract(x)
        [0.800000, 0.300000, 0.300000, 0.200000]
    """
    return x - ops.floor(x)


@func
def _integer_smoothstep_ratio(edge0, edge1, x):
    if static(_ti_core.is_integral(edge1.element_type())):
        # Clamp before subtraction. Unsigned differences also cover the
        # full interval from the smallest to the largest signed integer.
        v = clamp(x, edge0, edge1)
        if static(v.element_type() in (i64, u64)):
            lo = ops.cast(edge0, u64)
            return (ops.cast(v, u64) - lo) / (ops.cast(edge1, u64) - lo)
        lo = ops.cast(edge0, u32)
        return (ops.cast(v, u32) - lo) / (ops.cast(edge1, u32) - lo)
    return clamp((max(x, edge0) - edge0) / (edge1 - edge0), 0.0, 1.0)


@func
def smoothstep(edge0, edge1, x):
    """Performs smooth Hermite interpolation between 0 and 1 when
    `edge0 < x < edge1`, element-wise.

    The arguments can be scalars or :class:`~taichi_forge.Matrix`,
    as long as they can be broadcasted to a common shape.

    As in GLSL, each lane requires `edge0 < edge1`. Inputs at or below
    the lower edge return 0, and those at or above the upper edge return 1.
    Integer inputs are bounded before taking the differences.

    Args:
        edge0 (:mod:`~taichi_forge.types.primitive_types`, :class:`~taichi_forge.Matrix`): Specifies
            the value of the lower edge of the Hermite function.
        edge1 (:mod:`~taichi_forge.types.primitive_types`, :class:`~taichi_forge.Matrix`): Specifies
            the value of the upper edge of the Hermite function.
        x (:mod:`~taichi_forge.types.primitive_types`, :class:`~taichi_forge.Matrix`): Specifies
            the source value for interpolation.

    Returns:
        The smoothly interpolated value.

    Example::

        >>> edge0 = ti.Vector([0, 1, 2])
        >>> edge1 = ti.Vector([1, 1.5, 3])
        >>> x = ti.Vector([0.5, 1.5, 2.5])
        >>> ti.math.smoothstep(edge0, edge1, x)
        [0.500000, 1.000000, 0.500000]
    """
    t = (
        _integer_smoothstep_ratio(edge0, edge1, x)
        if static(_ti_core.is_integral(x.element_type()) and _ti_core.is_integral(edge0.element_type()))
        else clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    )
    return t * t * (3.0 - 2.0 * t)


@func
def sign(x):
    """Extract the sign of the parameter, element-wise.

    Args:
        x (:mod:`~taichi_forge.types.primitive_types`, :class:`~taichi_forge.Matrix`): The
            input value.

    Returns:
        -1.0 if `x` is less than 0.0, 0.0 if `x` is equal to 0.0,
        and +1.0 if `x` is greater than 0.0.

    Example::

        >>> x = ti.Vector([-1.0, 0.0, 1.0])
        >>> ti.math.sign(x)
        [-1.000000, 0.000000, 1.000000]
    """
    return ops.cast((x >= 0.0), float) - ops.cast((x <= 0.0), float)


@func
def normalize(v):
    """Calculates the unit vector in the same direction as the
    original vector `v`.

    For f32/f64 kernels, use `fast_math=False` to protect the squared
    length against overflow or underflow. Fast math keeps the direct
    sum of squares. Zero-length vectors have no defined direction.

    It's equivalent to the `normalize` function is GLSL.

    Args:
        x (:class:`~taichi_forge.Matrix`): The vector to normalize.

    Returns:
        The normalized vector :math:`v/|v|`.

    Example::

        >>> v = ti.Vector([1, 2, 3])
        >>> ti.math.normalize(v)
        [0.267261, 0.534522, 0.801784]
    """
    return v / v.norm()


@func
def log2(x):
    """Return the base 2 logarithm of `x`, so that if :math:`2^y=x`,
    then :math:`y=\\log2(x)`.

    This is equivalent to the `log2` function is GLSL.

    Args:
        x (:class:`~taichi_forge.Matrix`): The input value.

    Returns:
        The base 2 logarithm of `x`.

    Example::

        >>> x = ti.Vector([1., 2., 3.])
        >>> ti.math.log2(x)
        [0.000000, 1.000000, 1.584962]
    """
    return ops.log(x) / static(ops.log(2.0))


@func
def reflect(x, n):
    """Calculate the reflection direction for an incident vector.

    For a given incident vector `x` and surface normal `n` this
    function returns the reflection direction calculated as
    :math:`x - 2.0 * dot(x, n) * n`.

    This is equivalent to the `reflect` function is GLSL.

    `n` should be normalized in order to achieve the desired result.

    Args:
        x (:class:`~taichi_forge.Matrix`): The incident vector.
        n (:class:`~taichi_forge.Matrix`): The normal vector.

    Returns:
        The reflected vector.

    Example::

        >>> x = ti.Vector([1., 2., 3.])
        >>> n = ti.Vector([0., 1., 0.])
        >>> ti.math.reflect(x, n)
        [1.000000, -2.000000, 3.000000]
    """
    k = x.dot(n)
    return x - 2.0 * k * n


@func
def degrees(x):
    """Convert `x` in radians to degrees, element-wise.

    Args:
        x (:class:`~taichi_forge.Matrix`): The input angle in radians.

    Returns:
        angle in degrees.

    Example::

        >>> x = ti.Vector([-pi/2, pi/2])
        >>> ti.math.degrees(x)
        [-90.000000, 90.000000]
    """
    if static(x.element_type() == f64):
        return x * f64(static(180.0 / pi))
    return x * static(180.0 / pi)


@func
def radians(x):
    """Convert `x` in degrees to radians, element-wise.

    Args:
        x (:class:`~taichi_forge.Matrix`): The input angle in degrees.

    Returns:
        angle in radians.

    Example::

        >>> x = ti.Vector([-90., 45., 90.])
        >>> ti.math.radians(x) / pi
        [-0.500000, 0.250000, 0.500000]
    """
    if static(x.element_type() == f64):
        return x * f64(static(pi / 180.0))
    return x * static(pi / 180.0)


@func
def distance(x, y):
    """Calculate the distance between two points.

    This function is equivalent to the `distance` function is GLSL.

    Args:
        x (:mod:`~taichi_forge.types.primitive_types`, :class:`~taichi_forge.Matrix`): The first input point.
        y (:mod:`~taichi_forge.types.primitive_types`, :class:`~taichi_forge.Matrix`): The second input point.

    Returns:
        The distance between the two points.

    Example::

        >>> x = ti.Vector([0, 0, 0])
        >>> y = ti.Vector([1, 1, 1])
        >>> ti.math.distance(x, y)
        1.732051
    """
    if static(_ti_core.is_integral(x.element_type()) and _ti_core.is_integral(y.element_type())):
        # Preserve small differences at large coordinates. Unsigned subtraction
        # of the ordered endpoints also covers the full signed range.
        hi, lo = max(x, y), min(x, y)
        if static(hi.element_type() in (i64, u64)):
            return (ops.cast(hi, u64) - ops.cast(lo, u64)).norm()
        return (ops.cast(hi, u32) - ops.cast(lo, u32)).norm()
    return (x - y).norm()


@func
def refract(x, n, eta):
    """Calculate the refraction direction for an incident vector.

    This function is equivalent to the `refract` function in GLSL.

    Args:
        x (:class:`~taichi_forge.Matrix`): The incident vector.
        n (:class:`~taichi_forge.Matrix`): The normal vector.
        eta (float): The ratio of indices of refraction.

    Returns:
        :class:`~taichi_forge.Matrix`: The refraction direction vector.

    Example::

        >>> x = ti.Vector([1., 1., 1.])
        >>> y = ti.Vector([0, 1., 0])
        >>> ti.math.refract(x, y, 2.0)
        [2.000000, -1.000000, 2.000000]
    """
    dxn = x.dot(n)
    result = zero(x)
    k = 1.0 - eta * eta * (1.0 - dxn * dxn)
    if k >= 0.0:
        result = eta * x - (eta * dxn + ops.sqrt(k)) * n
    return result


@func
def dot(x, y):
    """Calculate the dot product of two vectors.

    Args:
        x (:class:`~taichi_forge.Matrix`): The first input vector.
        y (:class:`~taichi_forge.Matrix`): The second input vector.

    Returns:
        The dot product of two vectors.

    Example::

        >>> x = ti.Vector([1., 1., 0.])
        >>> y = ti.Vector([0., 1., 1.])
        >>> ti.math.dot(x, y)
        1.000000
    """
    return x.dot(y)


@func
def cross(x, y):
    """Calculate the cross product of two vectors.

    The two input vectors must have the same dimension :math:`d <= 3`.

    This function calls the `cross` method of :class:`~taichi_forge.Vector`.

    Args:
        x (:class:`~taichi_forge.Matrix`): The first input vector.
        y (:class:`~taichi_forge.Matrix`): The second input vector.

    Returns:
        The cross product of two vectors.

    Example::

        >>> x = ti.Vector([1., 0., 0.])
        >>> y = ti.Vector([0., 1., 0.])
        >>> ti.math.cross(x, y)
        [0.000000, 0.000000, 1.000000]
    """
    return x.cross(y)


@func
def mod(x, y):
    """Compute value of one parameter modulo another, element-wise.

    Args:
        x (:mod:`~taichi_forge.types.primitive_types`, :class:`~taichi_forge.Matrix`): The first input.
        y (:mod:`~taichi_forge.types.primitive_types`, :class:`~taichi_forge.Matrix`): The second input.

    Returns:
        The remainder with the sign of the divisor, using the same rules as
        `x % y`. Integer operands use integer arithmetic. Floating operands
        use `x - y * floor(x / y)`.

    Example::

        >>> x = ti.Vector([-0.5, 0.5, 1.])
        >>> y = 1.0
        >>> ti.math.mod(x, y)
        [0.500000, 0.500000, 0.000000]
    """
    return x % y


@func
def translate(dx, dy, dz):
    """Constructs a translation Matrix with shape (4, 4).

    Args:
        dx (float): delta x.
        dy (float): delta y.
        dz (float): delta z.

    Returns:
        :class:`~taichi_forge.math.mat4`: translation matrix.

    Example::

        >>> ti.math.translate(1, 2, 3)
        [[ 1. 0. 0. 1.]
         [ 0. 1. 0. 2.]
         [ 0. 0. 1. 3.]
         [ 0. 0. 0. 1.]]
    """
    return mat4(
        [
            [1.0, 0.0, 0.0, dx],
            [0.0, 1.0, 0.0, dy],
            [0.0, 0.0, 1.0, dz],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


@func
def scale(sx, sy, sz):
    """Constructs a scale Matrix with shape (4, 4).

    Args:
        sx (float): scale x.
        sy (float): scale y.
        sz (float): scale z.

    Returns:
        :class:`~taichi_forge.math.mat4`: scale matrix.

    Example::

        >>> ti.math.scale(1, 2, 3)
        [[ 1. 0. 0. 0.]
         [ 0. 2. 0. 0.]
         [ 0. 0. 3. 0.]
         [ 0. 0. 0. 1.]]
    """
    return mat4(
        [
            [sx, 0.0, 0.0, 0.0],
            [0.0, sy, 0.0, 0.0],
            [0.0, 0.0, sz, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


@func
def eye(n: template()):
    """Returns the nxn identity matrix.

    Alias for :func:`~taichi_forge.Matrix.identity`.
    """
    return Matrix.identity(float, n)


@func
def length(x):
    """Calculate the length of a vector.

    In f32/f64 kernels `fast_math=False` rescales extreme magnitudes
    before squaring. Fast math keeps the direct sum of squares, which
    may overflow or underflow even for a representable length.

    This function is equivalent to the `length` function in GLSL.
    Args:
        x (:class:`~taichi_forge.Matrix`): The vector of which to calculate the length.

    Returns:
        The Euclidean norm of the vector.

    Example::

        >>> x = ti.Vector([1, 1, 1])
        >>> ti.math.length(x)
        1.732051
    """
    return x.norm()


@func
def determinant(m):
    """Alias for :func:`taichi_forge.Matrix.determinant`."""
    return m.determinant()


@func
def inverse(mat):  # pylint: disable=R1710
    """Calculate the inverse of a matrix.

    This function is equivalent to the `inverse` function in GLSL.

    Args:
        mat (:class:`taichi_forge.Matrix`): The matrix of which to take the inverse. \
            Square matrices larger than 4x4 use pivoted elimination.

    Returns:
        Inverse of the input matrix.

    Example::

        >>> m = ti.math.mat3([(1, 1, 0), (0, 1, 1), (0, 0, 1)])
        >>> ti.math.inverse(m)
        [[1.000000, -1.000000, 1.000000],
         [0.000000, 1.000000, -1.000000],
         [0.000000, 0.000000, 1.000000]]
    """
    return mat.inverse()


@func
def _magnitude_and_infinity_bits(x):
    # Dispatch on the expression's element type, including vector lanes.
    # Widening f16 to f32 preserves its classification.
    if static(x.element_type() == f64):
        return ops.bit_cast(x, u64) & u64(0x7FFFFFFFFFFFFFFF), u64(0x7FF0000000000000)
    return ops.bit_cast(ops.cast(x, f32), u32) & 0x7FFFFFFF, 0x7F800000


@func
def isfinite(x):
    """Classify floating-point values componentwise, including under fast math."""
    magnitude, infinity = _magnitude_and_infinity_bits(x)
    return magnitude < infinity


@func
def checked_update(previous, candidate, lower, upper, rejected: template() = None):
    """Return (value, accepted) for one independent scalar or vector update.

    All components must be finite and inside the inclusive bounds. A failed
    check preserves the complete previous value. An optional scalar i32
    rejected[None] accumulates out-of-bounds (1) and nonfinite (2) bits.
    Clear it before the trial. The caller owns whole-step rollback.
    """
    magnitude, infinity = _magnitude_and_infinity_bits(candidate)
    finite = magnitude < infinity
    inside = (candidate >= lower) & (candidate <= upper)
    valid = finite & inside
    if static(rejected is not None):
        # A NaN is unordered. Infinity can also violate a finite bound.
        outside = (~inside) & (magnitude <= infinity)
        reason = 0
        if static(candidate.is_tensor()):
            reason = ops.cast(outside.any(), i32) | (ops.cast(not finite.all(), i32) << 1)
        else:
            reason = ops.cast(outside, i32) | (ops.cast(not finite, i32) << 1)
        if reason != 0:
            ops.atomic_or(rejected[None], reason)
    if static(candidate.is_tensor()):
        accepted = valid.all()
        return ops.select(accepted, candidate, previous), accepted
    return ops.select(valid, candidate, previous), valid


@func
def _rounded_f32(x):
    # Canonicalize signed zero through integer bits to keep reassociation
    # from erasing the rounding error even with shader fast math enabled.
    bits = ops.bit_cast(x, u32)
    return ops.bit_cast(ops.select(bits == u32(0x80000000), u32(0), bits), f32)


@func
def compensated_add(value, increment, remainder):
    """Advance an f32 scalar or vector and return its new additive remainder.

    Start with a zero remainder. Save and restore both values together.
    For finite increments with finite intermediate sums. Subnormal behavior
    follows the device. No change to ordinary addition or field assignment.
    """
    impl.static_assert(
        value.element_type() == f32 and increment.element_type() == f32 and remainder.element_type() == f32,
        "compensated_add expects f32 inputs",
    )
    # Add the new increment before folding in the previous remainder.
    # Otherwise a large reversing step can swallow the carry before the
    # primary values cancel. FastTwoSum orders each vector lane separately.
    large = abs(value) >= abs(increment)
    hi = ops.select(large, value, increment)
    lo = ops.select(large, increment, value)
    if static(not impl.inside_portable_capture() and impl.current_cfg().arch in (_ti_core.x64, _ti_core.arm64)):
        a, b = ops.cast(hi, f64), ops.cast(lo, f64)
        carry = ops.cast(remainder, f64)
        updated = ops.cast((a + b) + carry, f32)
        # Opposite operands leave exactly the carry. Subtracting a tiny
        # updated value from a first can otherwise count that carry twice.
        rest = ops.cast(((a - ops.cast(updated, f64)) + b) + carry, f32)
        cancel = (ops.bit_cast(value, u32) ^ ops.bit_cast(increment, u32)) == u32(0x80000000)
        return ops.select(cancel, remainder, updated), ops.select(cancel, f32(0.), rest)
    primary = _rounded_f32(value + increment)
    error = _rounded_f32(lo - _rounded_f32(primary - hi))
    tail = _rounded_f32(error + remainder)
    updated = _rounded_f32(primary + tail)
    return updated, tail - _rounded_f32(updated - primary)


@func
def isinf(x):
    """Determines whether the parameter is positive or negative infinity, element-wise.

    Args:
        x (:mod:`~taichi_forge.types.primitive_types`, :class:`taichi_forge.Matrix`): The input.

    Example:

       >>> x = ti.math.vec4(inf, -inf, nan, 1)
       >>> ti.math.isinf(x)
       [1, 1, 0, 0]

    Returns:
        For each element i of the result, returns 1 if x[i] is posititve or negative floating point infinity and 0 otherwise.
    """
    magnitude, infinity = _magnitude_and_infinity_bits(x)
    return magnitude == infinity


@func
def isnan(x):
    """Determines whether the parameter is a number, element-wise.

    Args:
        x (:mod:`~taichi_forge.types.primitive_types`, :class:`taichi_forge.Matrix`): The input.

    Example:

       >>> x = ti.math.vec4(nan, -nan, inf, 1)
       >>> ti.math.isnan(x)
       [1, 1, 0, 0]

    Returns:
        For each element i of the result, returns 1 if x[i] is posititve or negative floating point NaN (Not a Number) and 0 otherwise.
    """
    magnitude, infinity = _magnitude_and_infinity_bits(x)
    return magnitude > infinity


@func
def vdir(ang):
    """Returns the 2d unit vector with argument equals `ang`.

    x (:mod:`~taichi_forge.types.primitive_types`): The input angle in radians.

    Example:

        >>> x = pi / 2
        >>> ti.math.vdir(x)
        [0, 1]

    Returns:
        a 2d vector with argument equals `ang`.
    """
    return vec2(cos(ang), sin(ang))


@func
def popcnt(x):
    return ops.popcnt(x)


@func
def clz(x):
    return ops.clz(x)


__all__ = [
    "acos",
    "asin",
    "atan2",
    "ceil",
    "clamp",
    "checked_update",
    "clz",
    "compensated_add",
    "cos",
    "cross",
    "degrees",
    "determinant",
    "distance",
    "dot",
    "e",
    "exp",
    "eye",
    "floor",
    "fract",
    "inf",
    "inverse",
    "isfinite",
    "isinf",
    "isnan",
    "ivec2",
    "ivec3",
    "ivec4",
    "length",
    "log",
    "log2",
    "mat2",
    "mat3",
    "mat4",
    "max",
    "min",
    "mix",
    "mod",
    "translate",
    "scale",
    "nan",
    "normalize",
    "pi",
    "pow",
    "popcnt",
    "radians",
    "reflect",
    "refract",
    "rot_by_axis",
    "rot_yaw_pitch_roll",
    "rotation2d",
    "rotation3d",
    "round",
    "sign",
    "sin",
    "smoothstep",
    "sqrt",
    "step",
    "tan",
    "tanh",
    "uvec2",
    "uvec3",
    "uvec4",
    "vdir",
    "vec2",
    "vec3",
    "vec4",
]
