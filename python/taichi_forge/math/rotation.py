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
    "rot_by_axis",
    "rot_yaw_pitch_roll",
    "rotation2d",
    "rotation3d",
    "slerp",
]


@pyfunc
def _identity(q):
    if ti.static(ti.lang.impl.inside_kernel() and q.element_type() == ti.f64):
        return ti.Vector([1, 0, 0, 0], dt=ti.f64)
    else:
        return ti.Vector([1.0, 0.0, 0.0, 0.0])


@pyfunc
def normalize(q, threshold=0.0):
    """Return unit q and validity. The identity payload on failure is not a pose."""
    scale = abs(q).max()
    result = _identity(q)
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
    result = _identity(q)
    valid = False
    if scale > 0:
        a = q / scale
        value = conjugate(a) / a.dot(a) / scale
        if abs(value).max() < ti.math.inf:
            result, valid = value, True
    return result, valid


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
    # Differentiate both factors in squared angle at the identity. A
    # separate cos(sqrt(a)/2) would backpropagate through sqrt(0).
    c = 1.0 + a * (-1.0 / 8 + a / 384)
    s = 0.5 + a * (-1 / 48 + a / 3840)
    if a > 1e-4:
        r = ti.sqrt(a)
        c = ti.cos(0.5 * r)
        s = ti.sin(0.5 * r) / r
    return ti.Vector([c, s * v[0], s * v[1], s * v[2]])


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


# Original homogeneous matrix conventions, shared with ti.math.
@ti.func
def rot_by_axis(axis, ang):
    """Returns the 4x4 matrix representation of a 3d rotation with given axis `axis` and angle `ang`.

    For compatibility this block is the transpose of the active rotation matrix.

    Args:
        axis (vec3): rotation axis
        ang (float): angle in radians unit

    Returns:
        :class:`~taichi_forge.math.mat4`: rotation matrix
    """
    c = ti.cos(ang)
    s = ti.sin(ang)

    axis = ti.math.normalize(axis)
    temp = (1 - c) * axis
    return ti.math.mat4(
        [
            [
                c + temp[0] * axis[0],
                temp[0] * axis[1] + s * axis[2],
                temp[0] * axis[2] - s * axis[1],
                0.0,
            ],
            [
                temp[1] * axis[0] - s * axis[2],
                c + temp[1] * axis[1],
                temp[1] * axis[2] + s * axis[0],
                0.0,
            ],
            [
                temp[2] * axis[0] + s * axis[1],
                temp[2] * axis[1] - s * axis[0],
                c + temp[2] * axis[2],
                0.0,
            ],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


@ti.func
def rot_yaw_pitch_roll(yaw, pitch, roll):
    """Returns a 4x4 homogeneous rotation matrix representing the 3d rotation with Euler angles (rotate with Y axis first, X axis second, Z axis third).

    Args:
        yaw   (float): yaw angle in radians unit
        pitch (float): pitch angle in radians unit
        roll  (float): roll angle in radians unit

    Returns:
        :class:`~taichi_forge.math.mat4`: rotation matrix
    """
    ch = ti.cos(yaw)
    sh = ti.sin(yaw)
    cp = ti.cos(pitch)
    sp = ti.sin(pitch)
    cb = ti.cos(roll)
    sb = ti.sin(roll)

    return ti.math.mat4(
        [
            [ch * cb + sh * sp * sb, sb * cp, -sh * cb + ch * sp * sb, 0.0],
            [-ch * sb + sh * sp * cb, cb * cp, sb * sh + ch * sp * cb, 0.0],
            [sh * cp, -sp, ch * cp, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


@ti.func
def rotation2d(ang):
    """Returns the matrix representation of a 2d counter-clockwise rotation,
    given the angle of rotation.

    Args:
        ang (float): Angle of rotation in radians.

    Returns:
        :class:`~taichi_forge.math.mat2`: 2x2 rotation matrix.

    Example::

        >>>ti.math.rotation2d(ti.math.radians(30))
        [[0.866025, -0.500000], [0.500000, 0.866025]]
    """
    ca, sa = ti.cos(ang), ti.sin(ang)
    return ti.math.mat2([[ca, -sa], [sa, ca]])


@ti.func
def rotation3d(ang_x, ang_y, ang_z):
    """Returns a 4x4 homogeneous rotation matrix for X, Y and Z angles.

    With the same axis convention as `rot_by_axis`, the product is
    `Rz(ang_z) @ Rx(ang_x) @ Ry(ang_y)`. It applies Y, X, then Z to a column vector.

    Args:
        ang_x (float): angle in radians unit around X axis
        ang_y (float): angle in radians unit around Y axis
        ang_z (float): angle in radians unit around Z axis
    Returns:
        :class:`~taichi_forge.math.mat4`: rotation matrix
    Example:

        >>> ti.math.rotation3d(0.52, -0.785, 1.046)
        [[ 0.05048351  0.75103329  0.65833154  0.        ]
        [-0.78816002  0.4348093  -0.4355969   0.        ]
        [-0.61339645 -0.49688014  0.61388511  0.        ]
        [ 0.          0.          0.          1.        ]]
    """
    return rot_yaw_pitch_roll(ang_y, ang_x, ang_z)
