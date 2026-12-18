"""Normal variates in Taichi scope."""

import math

from taichi_forge._lib import core
from taichi_forge.lang import impl, ops
from taichi_forge.lang.kernel_impl import func
from taichi_forge.types import f32, f64


@func
def _randn(dt):
    """
    Generate a random float sampled from univariate standard normal
    (Gaussian) distribution of mean 0 and variance 1, using the
    Box-Muller transformation.
    """
    assert dt == f32 or dt == f64
    u1 = ops.cast(1.0, dt) - ops.random(dt)
    u2 = ops.random(dt)
    r = ops.sqrt(-2 * ops.log(u1))
    c = ops.cos(math.tau * u2)
    return r * c


@func
def _vulkan_polar_f64():
    # Marsaglia polar sampling avoids GLSL.std.450's f32-only cos and log.
    x, s = f64(0.0), f64(0.0)
    while s == 0 or s >= 1:
        x = 2 * ops.random(f64) - 1
        y = 2 * ops.random(f64) - 1
        s = x * x + y * y

    # Center the mantissa on one. With |z| <= 0.172 the omitted terms of
    # log(m) = 2 atanh(z) are bounded by 2 |z|^21 / (21 (1 - z²)).
    m, e = ops.frexp(s)
    if m < f64(0.7071067811865476):
        m *= 2
        e -= 1
    z = (m - 1) / (m + 1)
    p = f64(1.0) / 19
    for i in impl.static(range(17, 0, -2)):
        p = f64(1.0) / i + z * z * p
    log_s = e * f64(0.6931471805599453) + 2 * z * p
    return x * ops.sqrt(-2 * log_s / s)


def randn(dt=None):
    """Generate a random float sampled from univariate standard normal
    (Gaussian) distribution of mean 0 and variance 1, using the
    Box-Muller transformation. Must be called in Taichi scope.

    Args:
        dt (DataType): Data type of the required random number. Default to `None`.
            If set to `None` `dt` will be determined dynamically in runtime.

    Returns:
        The generated random float.

    Example::

        >>> @ti.kernel
        >>> def main():
        >>>     print(ti.randn())
        >>>
        >>> main()
        -0.463608
    """
    if dt is None:
        dt = impl.get_runtime().default_fp
    if dt == f64 and impl.current_cfg().arch == core.Arch.vulkan:
        return _vulkan_polar_f64()
    return _randn(dt)
