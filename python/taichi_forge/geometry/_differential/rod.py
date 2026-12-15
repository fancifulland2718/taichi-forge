"""Local geometry of two consecutive edges in three dimensions."""

import taichi_forge as ti


@ti.func
def turning_angle(a, b, c):
    """Unsigned f32 turn in [0, pi] and endpoint differentials.

    For unit tangents u along ab and v along bc, chord = u - v.
    d0, d2 are the Jacobians of chord with respect to a, c. They
    remain valid at straight and reversed configurations. g0, g2
    differentiate angle only when smooth. The derivatives at b are
    the negative sums of the respective endpoint derivatives.

    valid requires both squared edge lengths finite and above 1e-20.
    smooth additionally requires both |u-v| and |u+v| above 1e-6.
    """
    e, f = b - a, c - b
    l2, r2 = e.norm_sqr(), f.norm_sqr()
    valid = 1.0e-20 < l2 < ti.math.inf and 1.0e-20 < r2 < ti.math.inf
    smooth = False
    angle = 0.0
    chord = ti.math.vec3(0.0)
    d0, d2 = ti.Matrix.zero(ti.f32, 3, 3), ti.Matrix.zero(ti.f32, 3, 3)
    g0, g2 = ti.math.vec3(0.0), ti.math.vec3(0.0)
    if valid:
        left, right = ti.sqrt(l2), ti.sqrt(r2)
        u, v = e / left, f / right
        eye = ti.Matrix.identity(ti.f32, 3)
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
        # Half-angle form retains the small quantity at either endpoint.
        angle = 2.0 * ti.atan2(s, t)
        smooth = s > 1.0e-6 and t > 1.0e-6
        if smooth:
            factor = 2.0 / (s * s + t * t)
            ds = factor * t * (chord / s)
            dt = factor * s * (total / t)
            g0 = d0 @ (ds - dt)
            g2 = d2 @ (ds + dt)
    return ti.Struct(angle=angle, chord=chord, d0=d0, d2=d2, g0=g0, g2=g2, valid=valid, smooth=smooth)
