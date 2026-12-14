"""Cancellation-resistant scalar operations in Taichi scope."""

import taichi_forge as ti

__all__ = [
    "positive_square_remainder",
    "quadratic",
    "smooth_increment",
    "smooth_increment_with_norm",
]


@ti.func
def smooth_increment(x, step, epsilon):
    """Value difference, directional term and second-order remainder of hypot(x, epsilon).

    The difference also exists at the nonsmooth origin. Test differentiable
    before using linear or remainder. epsilon must be nonnegative.
    """
    _, change = smooth_increment_with_norm(x, step, epsilon)
    return change


@ti.func
def smooth_increment_with_norm(x, step, epsilon):
    """Return the original augmented norm and its increment in one evaluation."""
    scale = ti.max(abs(x).max(), abs(step).max(), abs(epsilon))
    r = 0.0
    diff, linear, remainder = 0.0, 0.0, 0.0
    smooth = False
    if scale > 0:
        a = x / scale
        d = step / scale
        e = epsilon / scale
        r = ti.sqrt(a.dot(a) + e * e)
        b = a + d
        s = ti.sqrt(b.dot(b) + e * e)
        diff = (2 * a.dot(d) + d.dot(d)) / (r + s)
        if r > 0:
            smooth = True
            linear = (a / r).dot(d)
            # Orthogonal part of the augmented increment [d,0].
            t = r + linear
            if t > 0:
                u = d - linear * (a / r)
                z = linear * (e / r)
                remainder = (u.dot(u) + z * z) / (s + t)
            else:
                remainder = s - t
    return scale * r, ti.Struct(
        delta=scale * diff,
        linear=scale * linear,
        remainder=scale * remainder,
        differentiable=smooth,
    )


@ti.func
def positive_square_remainder(x, h):
    """max(x+h,0)^2 minus its linearization about x."""
    ans = ti.max(x + h, 0.0) ** 2
    if x > 0:
        ans = h * h
        if h < -x:
            ans = -x * (x + 2 * h)
    return ans


@ti.func
def quadratic(a, b, c, discriminant):
    """Ordered real roots of a*t^2 + 2*b*t + c with supplied b*b-a*c.

    A caller may use a more accurate geometric discriminant. Requires a>0.
    The sentinel for invalid or nonreal roots is positive infinity.
    """
    x, y = ti.math.inf, ti.math.inf
    if a > 0 and discriminant >= 0:
        q = -b - ti.select(b >= 0, 1.0, -1.0) * ti.sqrt(discriminant)
        x, y = q / a, q / a
        if q != 0 and discriminant > 0:
            y = c / q
    return ti.min(x, y), ti.max(x, y)
