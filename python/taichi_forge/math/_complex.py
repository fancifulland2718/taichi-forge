from taichi_forge.lang import ops
from taichi_forge.lang.impl import static
from taichi_forge.lang.kernel_impl import func
from taichi_forge.lang.matrix import Vector
from taichi_forge.types.annotations import template
from taichi_forge.types.primitive_types import f32, f64, i32, i64

from .mathimpl import dot, vec2


@func
def cmul(z1, z2):
    """Performs complex multiplication between two 2d vectors.

    This is equivalent to the multiplication in the complex number field
    when `z1` and `z2` are treated as complex numbers.

    Args:
        z1 (:class:`~taichi_forge.math.vec2`): The first input.
        z2 (:class:`~taichi_forge.math.vec2`): The second input.

    Example::

        >>> @ti.kernel
        >>> def test():
        >>>     z1 = ti.math.vec2(1, 1)
        >>>     z2 = ti.math.vec2(0, 1)
        >>>     ti.math.cmul(z1, z2)  # [-1, 1]

    Returns:
        The complex product in a `vec2` with the configured default floating precision.
    """
    x1, y1 = z1[0], z1[1]
    x2, y2 = z2[0], z2[1]
    return vec2(x1 * x2 - y1 * y2, x1 * y2 + x2 * y1)


@func
def cconj(z):
    """Returns the complex conjugate of a 2d vector.

    If `z=(x, y)` then the conjugate of `z` is `(x, -y)`.

    Args:
        z (:class:`~taichi_forge.math.vec2`): The input.

    Returns:
       The conjugate in a `vec2` with the configured default floating precision.
    """
    return vec2(z[0], -z[1])


@func
def _scaled_reciprocal(z):
    # For nonzero z the squared length of u lies in [1, 2].
    scale = abs(z).max()
    u = z / scale
    return Vector([u[0], -u[1]]) / dot(u, u), scale


@func
def cdiv(z1, z2):
    """Performs complex division between two 2d vectors.

    This is equivalent to the division in the complex number field
    when `z1` and `z2` are treated as complex numbers.

    Args:
        z1 (:class:`~taichi_forge.math.vec2`): The first input.
        z2 (:class:`~taichi_forge.math.vec2`): The second input.

    Example::

        >>> @ti.kernel
        >>> def test():
        >>>     z1 = ti.math.vec2(1, 1)
        >>>     z2 = ti.math.vec2(0, 1)
        >>>     ti.math.cdiv(z1, z2)  # [1, -1]

    Returns:
        The quotient in a vector with the promoted arithmetic precision.
        Two f64 inputs retain f64 even with the default precision set to f32.
    """
    inverse, scale = _scaled_reciprocal(z2)
    # Divide large operands before forming products. For a small divisor,
    # avoid expanding the numerator past its range before cancellation.
    divisor = ops.max(scale, ops.min(1.0, abs(z1).max()))
    a, b = z1 / divisor
    c, d = inverse
    return Vector([a * c - b * d, a * d + b * c]) / (scale / divisor)


@func
def _negative_imag(z):
    if static(z.element_type() == f64):
        return ops.bit_cast(z[1], i64) < 0
    else:
        return ops.bit_cast(ops.cast(z[1], f32), i32) < 0


@func
def _principal_arg(z, u):
    # Some atan2 implementations lose the side of the cut at -0. Reflect
    # both input and output so the derivative at positive real z survives.
    negative = _negative_imag(z)
    angle = ops.atan2(ops.select(negative, -u[1], u[1]), u[0])
    return ops.select(negative, -angle, angle)


@func
def csqrt(z):
    """Returns the principal square root of the complex number represented by `z`.

    The real part is nonnegative. On the negative real axis, an imaginary
    part of +0.0 selects the positive imaginary root and -0.0 selects the
    negative one. At the origin the result has real part +0.0 and keeps
    the sign of the imaginary zero.

    Args:
        z (:class:`~taichi_forge.math.vec2`): The input.

    Example::

        >>> @ti.kernel
        >>> def test():
        >>>     above = ti.math.csqrt(ti.math.vec2(-4.0, 0.0))   # [0, 2]
        >>>     below = ti.math.csqrt(ti.math.vec2(-4.0, -0.0))  # [0, -2]

    Returns:
        :class:`~taichi_forge.math.vec2`: The complex square root.
    """
    magnitude = abs(z)
    scale = magnitude.max()
    result = Vector([magnitude[0] * 0.0, z[1]])
    if scale > 0:
        u = z / scale
        # Compute the larger component without cancellation and recover
        # the smaller from 2 * real * imag = z.imag.
        # At x == 0 use the derivative of the same branch as the result.
        # abs(x) alone has a zero subgradient and loses d/dx on the imaginary axis.
        neg_real = z[0] < 0
        real_size = ops.select(neg_real, -u[0], u[0])
        large = ops.sqrt(scale) * ops.sqrt(0.5 * (ops.sqrt(dot(u, u)) + real_size))
        small = z[1] / (2 * large)
        if neg_real:
            result = Vector([abs(small), ops.select(_negative_imag(z), -large, large)])
        else:
            result = Vector([large, small])
    return result


@func
def cinv(z):
    """Computes the reciprocal of a complex `z`.

    Args:
        z (:class:`~taichi_forge.math.vec2`): The input.

    Example::

        >>> @ti.kernel
        >>> def test():
        >>>     z = ti.math.vec2(1, 1)
        >>>     w = ti.math.cinv(z)  # [0.5, -0.5]

    Returns:
        :class:`~taichi_forge.math.vec2`: The reciprocal of `z`.
    """
    inverse, scale = _scaled_reciprocal(z)
    return inverse / scale


@func
def cpow(z, n: template()):
    """Raises a complex `z` to a real power `n` using the principal argument.

    Args:
        z (:class:`~taichi_forge.math.vec2`): The base.
        n (float): The exponent.

    Example::

        >>> @ti.kernel
        >>> def test():
        >>>     z = ti.math.vec2(1, 1)
        >>>     w = ti.math.cpow(z, 3)  # [-2, 2]

    Returns:
        The complex power. At zero, the first power preserves the identity
        derivative. The previous zero result for nonpositive powers of zero
        is retained as a convention.
    """
    base = z if static(z.element_type() in (f32, f64)) else ops.cast(z, float)
    # Fold literals at the call site. A variable exponent keeps the full
    # polar expression and its derivative with respect to n for nonzero z.
    if static(not ops.is_taichi_expr(n)):
        if static(n == 1):
            return base
        if static(n == 0.5):
            return csqrt(base)
        if static(n == 2):
            x, y = base
            return Vector([x * x - y * y, 2 * (x * y)])

    result = Vector.zero(base.element_type(), 2)
    if base.any():
        if static(not ops.is_taichi_expr(n) and n == -1):
            result = cinv(base)
        else:
            a = _principal_arg(base, base) * n
            scale = abs(base).max()
            # In this interval the largest square is normal and even
            # twice that square is finite. Only the tails need scaling.
            lo = f64(2.0**-511) if static(base.element_type() == f64) else 2.0**-63
            hi = f64(2.0**511) if static(base.element_type() == f64) else 2.0**63
            radius = ops.cast(0.0, base.element_type())
            if scale < lo or scale > hi:
                u = base / scale
                radius = ops.exp(n * (ops.log(scale) + 0.5 * ops.log(dot(u, u))))
            else:
                radius = ops.pow(dot(base, base), 0.5 * n)
            result = radius * Vector([ops.cos(a), ops.sin(a)])
    elif n == 1:
        result = base

    return result


@func
def cexp(z):
    """Returns the complex exponential :math:`e^z`.

    `z` is a 2d vector treated as a complex number.

    Args:
        z (:class:`~taichi_forge.math.vec2`): The exponent.

    Example::

        >>> @ti.kernel
        >>> def test():
        >>>     z = ti.math.vec2(1, 1)
        >>>     w = ti.math.cexp(z)  # [1.468694, 2.287355]

    Returns:
        :class:`~taichi_forge.math.vec2`: The power :math:`exp(z)`
    """
    r = ops.exp(z[0])
    return vec2(r * ops.cos(z[1]), r * ops.sin(z[1]))


@func
def clog(z):
    """Returns the complex logarithm of `z`, so that if :math:`e^w = z`,
    then :math:`log(z) = w`.

    `z` is a 2d vector treated as a complex number. The imaginary part
    lies in [-pi, pi], following the signed zero convention of atan2.

    Args:
        z (:class:`~taichi_forge.math.vec2`): The input.

    Example::

        >>> @ti.kernel
        >>> def test():
        >>>     z = ti.math.vec2(1, 1)
        >>>     w = ti.math.clog(z)  # [0.346574, 0.785398]

    Returns:
        :class:`~taichi_forge.math.vec2`: The logarithm of `z`.
    """
    scale = abs(z).max()
    u = z / ops.select(scale == 0, 1.0, scale)
    radius = ops.log(scale) + 0.5 * ops.log(dot(u, u))
    return Vector([radius, _principal_arg(z, u)])


__all__ = ["cconj", "cdiv", "cexp", "cinv", "clog", "cmul", "cpow", "csqrt"]
