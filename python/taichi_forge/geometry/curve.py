"""Stateless f32 geometry of ordered three-dimensional polyline vertices."""

import taichi_forge as _ti

from ._differential.hinge import dihedral_angle as dihedral_angle
from ._queries.grid import _finite

__all__ = [
    "dihedral_angle",
    "segment",
    "turning_angle",
    "turning_angle_from_tangents",
    "turning_vector",
    "turning_vector_jvp",
    "turning_vector_vjp",
]


@_ti.func
def _valid_squared_length(x):
    # Keep the ordered range as well as the exponent test. With fast
    # math, either check on its own can miss overflow on some targets.
    return _finite(x) and 1.0e-20 < x < _ti.math.inf


@_ti.func
def segment(a, b):
    """Oriented segment ab. Only consume length and tangent when valid."""
    edge = b - a
    squared = edge.norm_sqr()
    valid = _valid_squared_length(squared)
    length, tangent = 0.0, _ti.math.vec3(0.0)
    if valid:
        length = _ti.sqrt(squared)
        tangent = edge / length
    return _ti.Struct(valid=valid, length=length, tangent=tangent)


@_ti.func
def _turn(u, v, left, right, valid):
    smooth = False
    angle = 0.0
    chord = _ti.math.vec3(0.0)
    d0, d2 = _ti.Matrix.zero(_ti.f32, 3, 3), _ti.Matrix.zero(_ti.f32, 3, 3)
    g0, g2 = _ti.math.vec3(0.0), _ti.math.vec3(0.0)
    if valid:
        eye = _ti.Matrix.identity(_ti.f32, 3)
        d0 = (u.outer_product(u) - eye) / left
        d2 = (v.outer_product(v) - eye) / right
        chord, total = u - v, u + v
        # For exact unit vectors the sum and difference are orthogonal.
        # Remove the radial normalization error from the shorter vector
        # before dividing by its length to obtain an angular direction.
        if u.dot(v) >= 0:
            chord -= total * (total.dot(chord) / total.norm_sqr())
        else:
            total -= chord * (chord.dot(total) / chord.norm_sqr())
        s, t = chord.norm(), total.norm()
        angle = 2.0 * _ti.atan2(s, t)
        smooth = s > 1.0e-6 and t > 1.0e-6
        if smooth:
            factor = 2.0 / (s * s + t * t)
            ds = factor * t * (chord / s)
            dt = factor * s * (total / t)
            g0 = d0 @ (ds - dt)
            g2 = d2 @ (ds + dt)
    return _ti.Struct(angle=angle, chord=chord, d0=d0, d2=d2, g0=g0, g2=g2,
                     valid=valid, smooth=smooth, length0=left, length1=right, u=u, v=v)


@_ti.func
def turning_angle(a, b, c):
    """Unsigned turn in radians, lengths, tangents and position derivatives.

    Require finite squared edge lengths above 1e-20. Check valid first.
    u and v point along ab and bc. d0 and d2 differentiate chord = u - v
    with respect to a and c. The b block is their negative sum. g0 and g2
    differentiate angle only when smooth (both |u-v| and |u+v| above 1e-6).
    """
    e, f = segment(a, b), segment(b, c)
    return _turn(e.tangent, f.tangent, e.length, f.length, e.valid and f.valid)


@_ti.func
def turning_angle_from_tangents(u, v, length0, length1):
    """Reuse unit tangents and positive lengths from the same pose.

    Derivatives refer to the three original positions. The squared norm
    tolerance only checks for grossly inconsistent cached data.
    """
    l2, r2 = length0 * length0, length1 * length1
    u2, v2 = u.norm_sqr(), v.norm_sqr()
    valid = (
        0.0 < length0 < 2.0**64 and 0.0 < length1 < 2.0**64
        and _valid_squared_length(l2) and _valid_squared_length(r2)
        and _finite(u2) and _finite(v2)
        and _ti.abs(u2 - 1.0) <= 2.0**-19
        and _ti.abs(v2 - 1.0) <= 2.0**-19
    )
    return _turn(u, v, length0, length1, valid)


@_ti.func
def turning_vector(h):
    """Vector of magnitude h.angle along h.chord (u - v), with position Jacobians.

    Pass a turning_angle result. Check valid for the value and smooth for
    derivatives. The straight limit is smooth. At a reversal the vector
    value exists, but its derivative is masked out for |u+v| <= 1e-6.
    """
    # Keep the differential factored. The chord part has symmetric
    # endpoint blocks. The remaining change is along a single direction.
    value, axis = _ti.math.vec3(0.0), _ti.math.vec3(0.0)
    g0, g2 = _ti.math.vec3(0.0), _ti.math.vec3(0.0)
    scale, radial = 0.0, 0.0
    smooth = False
    if h.valid:
        q = h.chord
        s2 = q.norm_sqr()
        if s2 <= 2.0**-12:
            # f = 2 asin(s/2) / s. The radial coefficient is 2 df/d(s^2).
            # At zero, the rank-one term vanishes and dr = dq.
            scale = 1.0 + s2 * (1.0 / 24.0 + s2 * (3.0 / 640.0))
            radial = 1.0 / 12.0 + s2 * (3.0 / 160.0)
            axis = q
            value = scale * q
            smooth = True
        else:
            # d(n theta) = n dtheta + theta/|q| (I - nn^T) dq.
            axis = q / _ti.sqrt(s2)
            value = h.angle * axis
            if h.smooth:
                scale = h.angle / _ti.sqrt(s2)
                radial = -scale
                g0, g2 = h.g0, h.g2
                smooth = True
    return _ti.Struct(value=value, valid=h.valid, smooth=smooth, axis=axis, scale=scale,
                     radial=radial, chord0=h.d0, chord2=h.d2, g0=g0, g2=g2)


@_ti.func
def turning_vector_jvp(r, da, db, dc):
    """Apply a smooth turning_vector differential to three position rates."""
    a, c = da - db, dc - db
    dq = r.chord0 @ a + r.chord2 @ c
    return r.scale * dq + r.axis * (r.radial * r.axis.dot(dq) + r.g0.dot(a) + r.g2.dot(c))


@_ti.func
def turning_vector_vjp(r, seed):
    """Apply the transpose for a smooth turning_vector in input point order."""
    along = r.axis.dot(seed)
    dq = r.scale * seed + r.axis * (r.radial * along)
    a = r.chord0 @ dq + along * r.g0
    c = r.chord2 @ dq + along * r.g2
    return a, -(a + c), c
