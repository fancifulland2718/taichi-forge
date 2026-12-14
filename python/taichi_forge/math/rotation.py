"""Active rotations on column vectors. Scalar-first quaternions, radians."""

import taichi_forge as ti
from taichi_forge.lang.kernel_impl import pyfunc

__all__ = [
    "angle",
    "canonical",
    "compose",
    "conjugate",
    "exp",
    "from_matrix",
    "inverse",
    "inverse_pose",
    "log",
    "matrix",
    "mul",
    "normalize",
    "point",
    "rotate",
    "slerp",
]


@pyfunc
def normalize(q, threshold=0.0):
    """Return unit q and validity. The identity payload on failure is not a pose."""
    scale = abs(q).max()
    result = ti.Vector([1.0, 0.0, 0.0, 0.0])
    valid = False
    if scale > 0:
        a = q / scale
        length = ti.sqrt(a.dot(a))
        if scale > threshold / length:
            result = a / length
            valid = True
    return result, valid


@pyfunc
def conjugate(q):
    return ti.Vector([q[0], -q[1], -q[2], -q[3]])


@pyfunc
def inverse(q):
    scale = abs(q).max()
    result = ti.Vector([1.0, 0.0, 0.0, 0.0])
    if scale > 0:
        a = q / scale
        result = conjugate(a) / a.dot(a) / scale
    return result, scale > 0


@pyfunc
def mul(q, r):
    """Apply r first, then q. Neither operand is implicitly normalized."""
    a, b, c, d = q[0], q[1], q[2], q[3]
    e, f, g, h = r[0], r[1], r[2], r[3]
    return ti.Vector(
        [
            a * e - b * f - c * g - d * h,
            a * f + b * e + c * h - d * g,
            a * g + c * e + d * f - b * h,
            a * h + d * e + b * g - c * f,
        ]
    )


@pyfunc
def rotate(q, v):
    """Rotate by a unit quaternion."""
    u = ti.Vector([q[1], q[2], q[3]])
    t = 2 * u.cross(v)
    return v + q[0] * t + u.cross(t)


@pyfunc
def matrix(q):
    """Unit quaternion to active rotation matrix."""
    a, x, y, z = q[0], q[1], q[2], q[3]
    return ti.Matrix(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * a), 2 * (x * z + y * a)],
            [2 * (x * y + z * a), 1 - 2 * (x * x + z * z), 2 * (y * z - x * a)],
            [2 * (x * z - y * a), 2 * (y * z + x * a), 1 - 2 * (x * x + y * y)],
        ]
    )


@pyfunc
def canonical(q):
    """Nonnegative scalar. At exactly pi choose a lexicographically positive axis."""
    result = q
    if q[0] < 0 or (
        q[0] == 0
        and (q[1] < 0 or (q[1] == 0 and (q[2] < 0 or (q[2] == 0 and q[3] < 0))))
    ):
        result = -q
    return result


@pyfunc
def from_matrix(m):
    """Inverse of matrix on SO(3). Select a large component near pi."""
    a, b, c = m[0, 0], m[1, 1], m[2, 2]
    q = ti.Vector(
        [1 + a + b + c, m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]]
    )
    if a + b + c <= 0:
        if a >= b and a >= c:
            q = ti.Vector(
                [m[2, 1] - m[1, 2], 1 + a - b - c, m[0, 1] + m[1, 0], m[0, 2] + m[2, 0]]
            )
        elif b >= c:
            q = ti.Vector(
                [m[0, 2] - m[2, 0], m[0, 1] + m[1, 0], 1 - a + b - c, m[1, 2] + m[2, 1]]
            )
        else:
            q = ti.Vector(
                [m[1, 0] - m[0, 1], m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], 1 - a - b + c]
            )
    return canonical(q / ti.sqrt(q.dot(q)))


@pyfunc
def exp(v):
    """Rotation vector to unit quaternion."""
    a = v.dot(v)
    s = 0.5 + a * (-1 / 48 + a / 3840)
    if a > 1e-4:
        r = ti.sqrt(a)
        s = ti.sin(0.5 * r) / r
    return ti.Vector([ti.cos(0.5 * ti.sqrt(a)), s * v[0], s * v[1], s * v[2]])


@pyfunc
def log(q):
    """Principal rotation vector of a unit quaternion."""
    p = canonical(q)
    u = ti.Vector([p[1], p[2], p[3]])
    a = u.dot(u)
    t = 2.0 + a * (1 / 3 + a * 3 / 20)
    if a > 1e-5:
        s = ti.sqrt(a)
        t = 2 * ti.atan2(s, p[0]) / s
    return u * t


@pyfunc
def angle(q, r):
    v = log(mul(conjugate(q), r))
    return ti.sqrt(v.dot(v))


@pyfunc
def slerp(q, r, t):
    """Shortest arc between unit inputs. The representative at t=1 may be -r."""
    return mul(q, exp(t * log(mul(conjugate(q), r))))


@pyfunc
def point(q, translation, x):
    return rotate(q, x) + translation


@pyfunc
def compose(q, t, r, s):
    """Parent pose (q,t) composed with child pose (r,s)."""
    return mul(q, r), point(q, t, s)


@pyfunc
def inverse_pose(q, t):
    r = conjugate(q)
    return r, rotate(r, -t)
