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
    base = ti.max(abs(x).max(), abs(epsilon))
    scale = ti.max(base, abs(step).max())
    zero = ti.f64(0.0) if ti.static(scale.element_type() == ti.f64) else 0.0
    r, diff, linear, remainder = zero, zero, zero, zero
    smooth = False
    if scale > 0:
        # Normalize the original point independently. A much larger step
        # cannot change the differentiability of that point.
        divisor = ti.select(base > 0, base, scale)
        a = x / divisor
        d = step / scale
        e = epsilon / divisor
        r = ti.sqrt(a.dot(a) + e * e)
        ratio = base / scale
        b = ratio * a + d
        s = ti.sqrt(b.dot(b) + (ratio * e) ** 2)
        # Keep one factor in physical units. Squaring d first can underflow
        # even when the rationalized increment is a normal number.
        diff = ((ratio * a + b) / (ratio * r + s)).dot(step)
        if r > 0:
            smooth = True
            linear = (a / r).dot(step)
            # Orthogonal part of the augmented increment [step, 0].
            t = ratio * r + linear / scale
            if t > 0:
                u = step - linear * (a / r)
                z = linear * (e / r)
                remainder = ((u / scale).dot(u) + (z / scale) * z) / (s + t)
            else:
                remainder = scale * (s - t)
    return base * r, ti.Struct(
        delta=diff,
        linear=linear,
        remainder=remainder,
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
    wide = ti.static(a.element_type() == ti.f64 or b.element_type() == ti.f64
                     or c.element_type() == ti.f64 or discriminant.element_type() == ti.f64)
    sentinel = ti.f64(ti.math.inf) if ti.static(wide) else ti.math.inf
    x, y = sentinel, sentinel
    if a > 0 and discriminant >= 0:
        q = -b - ti.select(b >= 0, 1.0, -1.0) * ti.sqrt(discriminant)
        x, y = q / a, q / a
        if q != 0 and discriminant > 0:
            y = c / q
    return ti.min(x, y), ti.max(x, y)
