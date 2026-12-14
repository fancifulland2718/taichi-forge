"""Exact grid partition and isolation of roots on a closed interval."""

from bisect import bisect_right
from fractions import Fraction as F
from math import lcm


def _sign(x):
    return (x > 0) - (x < 0)


def _value(p, x):
    a, b, c, d = p
    return a + x * (b + x * (c + x * d))


def _side(p, x):
    """Signs immediately to either side of an exact isolated zero."""
    _, b, c, d = p
    for parity, v in ((-1, b + x * (2 * c + 3 * x * d)), (1, c + 3 * x * d), (-1, d)):
        if v:
            return parity * _sign(v), _sign(v)
    return 0, 0


def _roots(p):
    """Closed [0,1]. Yield disjoint open brackets or exact points.

    Repeated roots of a rational cubic are rational. Remove that case
    before Descartes subdivision so a double root cannot stall isolation.
    """
    a, b, c, d = p
    repeated = None
    if d:
        delta = c * c - 3 * b * d
        if (
            18 * d * c * b * a
            - 4 * c**3 * a
            + c * c * b * b
            - 4 * d * b**3
            - 27 * d * d * a * a
            == 0
        ):
            repeated = F(9 * d * a - c * b, 2 * delta) if delta else F(-c, 3 * d)
    elif c and b * b == 4 * c * a:
        repeated = F(-b, 2 * c)
    if repeated is not None:
        roots = {repeated}
        if d:
            roots.add(F(-c, d) - 2 * repeated)
        for root in sorted(roots):
            if 0 <= root <= 1:
                yield root, root
        return
    if not c and not d:
        if b:
            root = F(-a, b)
            if 0 <= root <= 1:
                yield root, root
        return
    if not a:
        yield F(0), F(0)
    # Three times the Bernstein ordinates, positive common scale.
    stack = [(0, 1, (3 * a, 3 * a + b, 3 * a + 2 * b + c, 3 * (a + b + c + d)))]
    while stack:
        i, n, (u, v, w, z) = stack.pop()
        signs = [x > 0 for x in (u, v, w, z) if x]
        changes = sum(x != y for x, y in zip(signs, signs[1:]))
        if not changes:
            if not z:
                yield F(i + 1, n), F(i + 1, n)
        elif changes == 1 and u and z and n >= 1 << 64:
            yield F(i, n), F(i + 1, n)
        else:
            if n >= 1 << 160:
                raise ArithmeticError("unresolved cubic cluster")
            mid = u + 3 * v + 3 * w + z
            stack.append(
                (2 * i + 1, 2 * n, (mid, 2 * (v + 2 * w + z), 4 * (w + z), 8 * z))
            )
            stack.append((2 * i, 2 * n, (8 * u, 4 * (u + v), 2 * (u + 2 * v + w), mid)))


def _restrict(box, level, local, step):
    # Nested linear interpolation of exact power coefficients.
    rows = [[F(float(x)) - level] for x in box.flat]
    for u, v in reversed(list(zip(local, step))):
        next_rows = []
        for a, b in zip(rows[::2], rows[1::2]):
            coeff = a + [F(0)]
            for i, (s, t) in enumerate(zip(a, b)):
                coeff[i] += u * (t - s)
                coeff[i + 1] += v * (t - s)
            next_rows.append(coeff)
        rows = next_rows
    scale = lcm(*(x.denominator for x in rows[0]))
    return tuple(int(x * scale) for x in rows[0])


def _partition(axes, o, d, lo, hi):
    cuts = set()
    for x, v, axis in zip(o, d, axes):
        if v:
            times = [(s - x) / v for s in axis]
            lo = max(lo, min(times))
            hi = min(hi, max(times))
            cuts.update(times)
        elif not axis[0] <= x <= axis[-1]:
            return
    if lo <= hi:
        times = [lo] + sorted(x for x in cuts if lo < x < hi) + [hi]
        for a, b in zip(times, times[1:]):
            mid = (a + b) / 2
            idx = tuple(
                max(0, min(len(axis) - 2, bisect_right(axis, x + v * mid) - 1))
                for axis, x, v in zip(axes, o, d)
            )
            yield a, b, idx
