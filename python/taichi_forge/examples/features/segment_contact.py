"""Closest and first-contact witnesses on two closed segments, using device f64 on f32 input."""

import sys

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.features.linear_contact import (
    BAND,
    CLEAR,
    CONTACT,
    INITIAL,
    INVALID,
    UNRESOLVED,
    _opposite_signs,
    _ordinary,
)
from taichi_forge.geometry.experimental import closest_point_segment_f64


@ti.func
def _corners(p, q, r, s):
    # Difference of two segments. The first parameter varies fastest.
    a, b, c, d = [ti.cast([p, q, r, s][i], ti.f64) for i in ti.static(range(4))]
    return a - c, b - c, a - d, b - d


@ti.func
def _size(a, b, c, d):
    return ti.max(ti.abs(a), ti.abs(b), ti.abs(c), ti.abs(d)).max()


@ti.func
def _point(a, b, c, d, u, v):
    return (1.0 - v) * ((1.0 - u) * a + u * b) + v * ((1.0 - u) * c + u * d)


@ti.func
def _minimum_projection(a, b, c, d, n):
    return ti.min(a.dot(n), b.dot(n), c.dot(n), d.dot(n))


@ti.func
def _closest(a, b, c, d):
    # The boundary of the parameter square includes every rank-deficient
    # minimum, possibly with multiple equivalent parameterizations.
    zero = ti.Vector.zero(ti.f64, 3)
    u, v = ti.f64(0.0), ti.f64(0.0)
    best = a.dot(a)
    for i in ti.static(range(4)):
        x, y = [a, b, a, c][i], [c, d, b, d][i]
        projection = closest_point_segment_f64(zero, x, y)
        point, w = projection.point, projection.t
        if point.dot(point) < best:
            best = point.dot(point)
            if ti.static(i < 2):
                u, v = ti.cast(i, ti.f64), w
            else:
                u, v = w, ti.cast(i - 2, ti.f64)

    # Solve the interior normal equations using oriented areas. With f32
    # inputs the unscaled products fit f64. Scale the normal by its largest
    # component before contraction. No absolute length or area cutoff.
    e, f = b - a, c - a
    cross = e.cross(f)
    peak = ti.abs(cross).max()
    interior = False
    n = zero
    if peak > 0.0:
        n = cross / peak
        den = n.dot(cross)
        i = f.cross(a).dot(n) / den
        j = a.cross(e).dot(n) / den
        if 0.0 < i < 1.0 and 0.0 < j < 1.0:
            trial = _point(a, b, c, d, i, j)
            if trial.norm() <= ti.sqrt(best) + _size(a, b, c, d) * ti.f64(2.0**-42):
                u, v = i, j
                interior = True

    gap = _point(a, b, c, d, u, v)
    distance = gap.norm()
    direction = gap
    if interior:
        direction = ti.select(n.dot(gap) < 0.0, -n, n)
    return u, v, distance, direction


@ti.func
def closest(p, q, r, s):
    """Return two affine parameters, points, distance and a separating direction.

    The normal points from RS to PQ. Use normal_valid before reading it.
    resolved checks a distance bound, not uniqueness of the parameters.
    """
    a, b, c, d = _corners(p, q, r, s)
    valid = True
    for k in ti.static(range(3)):
        valid = valid and _ordinary(p[k]) and _ordinary(q[k]) and _ordinary(r[k]) and _ordinary(s[k])
    u, v, distance, direction = _closest(a, b, c, d)
    guard = _size(a, b, c, d) * ti.f64(2.0**-42)
    normal = ti.Vector.zero(ti.f64, 3)
    lower = ti.f64(0.0)
    if direction.norm() > 0.0 and distance > guard:
        normal = direction / direction.norm()
        lower = ti.max(lower, _minimum_projection(a, b, c, d, normal))
    resolved = valid and distance <= lower + guard
    p64, q64, r64, s64 = [ti.cast([p, q, r, s][i], ti.f64) for i in ti.static(range(4))]
    return ti.Struct(
        u=u,
        v=v,
        first=(1.0 - u) * p64 + u * q64,
        second=(1.0 - v) * r64 + v * s64,
        distance=distance,
        normal=normal,
        normal_valid=resolved and lower > guard,
        resolved=resolved,
    )


@ti.func
def _prefix(t, direction, a, b, c, d, x, y, z, w, h, error):
    # A candidate direction can be inaccurate. Only the four affine
    # corner projections, never the witness distance, authorize a step.
    nxt = t
    length = direction.norm()
    if length > 0.0:
        n = direction / length
        limit = h + h * ti.f64(2.0**-42) + ti.abs(n).dot(error)
        if _minimum_projection(a, b, c, d, n) > limit:
            nxt = ti.f64(1.0)
            for i in ti.static(range(4)):
                end = [x, y, z, w][i].dot(n) - limit
                if end <= 0.0:
                    start = [a, b, c, d][i].dot(n) - limit
                    nxt = ti.min(nxt, t + (1.0 - t) * (start / (start - end)) - ti.f64(2.0**-46))
    return nxt


@ti.func
def _pierces(a, b, c, d, x, y, z, w, scale):
    # At a coplanarity root require the projected difference parallelogram
    # to contain zero strictly. Check all four oriented edges in cyclic order
    # throughout the bracket using their three Bernstein coefficients.
    eps = ti.f64(2.0**-42) * scale * scale
    crossed = _opposite_signs(a.dot(b.cross(c)), x.dot(y.cross(z)), eps * scale)
    positive = ti.Vector([True, True, True])
    negative = positive
    for i in ti.static(range(4)):
        p, q = [a, b, d, c][i], [b, d, c, a][i]
        r, s = [x, y, w, z][i], [y, w, z, x][i]
        left, right = p.cross(q), r.cross(s)
        mid = (p.cross(s) + r.cross(q)) * 0.5
        positive = positive & (ti.min(left, mid, right) > eps)
        negative = negative & (ti.max(left, mid, right) < -eps)
    return crossed and (positive.any() or negative.any())


@ti.func
def _turn(t, n, u, v, a, b, c, d, x, y, z, w, h, guard, nxt):
    # For two interior points try the area-vector chord from the
    # point/triangle example. A velocity estimate only chooses a horizon.
    best = nxt
    if 0.0 < u < 1.0 and 0.0 < v < 1.0 and n.norm() > 0.0 and nxt < 1.0:
        normal = n / n.norm()
        now = normal.dot(_point(a, b, c, d, u, v))
        closing = now - normal.dot(_point(x, y, z, w, u, v))
        if closing > 0.0 and now > h + guard:
            dt = ti.min(1.0, 2.0 * (now - h - guard) / closing)
            e, f, g, k = a + dt * (x - a), b + dt * (y - b), c + dt * (z - c), d + dt * (w - d)
            first = (b - a).cross(c - a)
            last = (f - e).cross(g - e)
            scale = ti.max(first.norm(), last.norm())
            if scale > 0.0:
                if first.dot(normal) < 0.0:
                    scale = -scale
                m0, m1 = first / scale, last / scale
                start_h = h * m0.norm() + guard
                end_h = h * m1.norm() + guard
                fraction = ti.f64(1.0)
                # Each projection minus the length chord is quadratic.
                # Take the lower of its secant and initial tangent.
                for i in ti.static(range(4)):
                    p, q = [a, b, c, d][i], [e, f, g, k][i]
                    start = m0.dot(p) - start_h
                    end = ti.min(m1.dot(q), m0.dot(q - p) + m1.dot(p)) - end_h
                    if start <= 0.0:
                        fraction = ti.f64(0.0)
                    elif end <= 0.0:
                        fraction = ti.min(fraction, start / (start - end))
                best = ti.max(best, t + (1.0 - t) * dt * fraction - ti.f64(2.0**-46))
    return best


@ti.func
def sweep(p0, q0, r0, s0, p1, q1, r1, s1, thickness, distance_tolerance=1.0e-8):
    """Sweep PQ against RS over [0,1]. Return a bracket or explicit status.

    Use f32 endpoints and nonnegative f32 thickness and distance tolerance.
    Distance and affine parameters refer to lower. Relative velocity is the
    displacement per unit time at those fixed parameters, PQ minus RS.
    """
    tol = ti.cast(distance_tolerance, ti.f32)
    valid = _ordinary(thickness) and thickness >= 0.0 and _ordinary(tol) and tol >= 0.0
    for i in ti.static(range(8)):
        for k in ti.static(range(3)):
            valid = valid and _ordinary([p0, q0, r0, s0, p1, q1, r1, s1][i][k])
    h = ti.cast(thickness, ti.f64)
    a, b, c, d = _corners(p0, q0, r0, s0)
    x, y, z, w = _corners(p1, q1, r1, s1)
    da, db, dc, dd = x - a, y - b, z - c, w - d
    speed = ti.max(da.norm(), db.norm(), dc.norm(), dd.norm())
    scale = ti.max(h, _size(a, b, c, d), _size(x, y, z, w))
    # Errors in the dot product depend on the coordinates along the
    # direction. Large tangential extents should not consume the normal gap.
    error = ti.max(ti.abs(a), ti.abs(b), ti.abs(c), ti.abs(d), ti.abs(x), ti.abs(y), ti.abs(z), ti.abs(w)) * ti.f64(
        2.0**-42
    )
    guard = scale * ti.f64(2.0**-42)
    lo, hi = ti.f64(0.0), ti.f64(1.0)
    u, v, distance = ti.f64(0.0), ti.f64(0.0), ti.f64(0.0)
    residual = ti.Vector.zero(ti.f64, 3)
    state = ti.select(valid, UNRESOLVED, INVALID)
    active, steps = valid, 0
    while active and steps < 32:
        steps += 1
        e, f, g, k = a + lo * da, b + lo * db, c + lo * dc, d + lo * dd
        u, v, distance, direction = _closest(e, f, g, k)
        residual = _point(e, f, g, k, u, v)
        witness_bound = (ti.abs(residual) + error).norm() + h * ti.f64(2.0**-42)
        active = False
        if lo == 1.0:
            state = CLEAR
        elif lo == 0.0 and witness_bound < h:
            state, hi = INITIAL, lo
        else:
            nxt = _prefix(lo, direction, e, f, g, k, x, y, z, w, h, error)
            nxt = _turn(lo, direction, u, v, e, f, g, k, x, y, z, w, h, guard, nxt)
            near = witness_bound <= h + ti.cast(tol, ti.f64)
            state = ti.select(near, BAND, UNRESOLVED)
            if near and (lo > 0.0 or nxt > 0.0):
                # Probe for existence only. A failed probe cannot advance lo.
                dt = ti.f64(5.0e-7)
                if h > 0.0 and speed > 0.0:
                    dt = ti.min(dt, h / speed)
                trial = ti.min(ti.f64(1.0), lo + dt)
                i, j, m, n = a + trial * da, b + trial * db, c + trial * dc, d + trial * dd
                confirmed = False
                if h > 0.0:
                    confirmed = (ti.abs(_point(i, j, m, n, u, v)) + error).norm() + h * ti.f64(2.0**-42) < h
                else:
                    left = ti.max(ti.f64(0.0), lo - dt)
                    confirmed = _pierces(a + left * da, b + left * db, c + left * dc, d + left * dd, i, j, m, n, scale)
                if confirmed:
                    hi, state = trial, CONTACT
            if state != CONTACT and nxt > lo and steps < 32:
                lo, state, active = nxt, UNRESOLVED, True
    normal = ti.Vector.zero(ti.f64, 3)
    if distance > guard:
        normal = residual / distance
    return ti.Struct(
        state=state,
        lower=lo,
        upper=hi,
        distance=distance,
        steps=steps,
        u=u,
        v=v,
        relative_velocity=_point(da, db, dc, dd, u, v),
        normal=normal,
        normal_valid=distance > guard,
    )


@ti.kernel
def query(x: ti.types.ndarray(ti.f32, 3), h: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f64, 2)):
    """Input rows are PQRS at start then PQRS at end. Output is (N,14)."""
    for i in range(x.shape[0]):
        p = [ti.Vector([x[i, j, k] for k in ti.static(range(3))]) for j in ti.static(range(8))]
        q = sweep(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], h[i])
        out[i, 0], out[i, 1], out[i, 2] = ti.cast(q.state, ti.f64), q.lower, q.upper
        out[i, 3], out[i, 4] = q.distance, ti.cast(q.steps, ti.f64)
        out[i, 5], out[i, 6] = q.u, q.v
        out[i, 7] = ti.cast(q.normal_valid, ti.f64)
        for k in ti.static(range(3)):
            out[i, 8 + k], out[i, 11 + k] = q.normal[k], q.relative_velocity[k]


def demo():
    start = np.array([[-1, -2, 1], [3, 6, 1], [-3, 3, 0], [1, -1, 0]], "f")
    end = start.copy()
    end[:2, 2] = -0.5
    x = np.array([np.vstack((start, end)), np.vstack((start, start))], "f") * 2.0**-24
    out = np.empty((2, 14), "d")
    query(x, np.full(2, 2.0**-26, "f"), out)
    np.testing.assert_array_equal(out[:, 0], [CONTACT, CLEAR])
    assert out[0, 1] <= 0.5 <= out[0, 2]
    print("state, lower, upper, distance, samples, u, v")
    print(out[:, :7])


if __name__ == "__main__":
    ti.init(arch=getattr(ti, sys.argv[1] if len(sys.argv) > 1 else "cpu"), enable_fallback=False)
    demo()
