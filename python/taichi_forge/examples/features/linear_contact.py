"""Bounded point/triangle sweeps on stored linear f32 trajectories.

An experimental device example requiring f64 arithmetic. No global dtype
changes. Times are normalized to [0, 1]. See benchmarks/geometry_linear_contact.md.
"""

import sys

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry.experimental import closest_point_triangle_f64

CLEAR, CONTACT, INITIAL, UNRESOLVED, BAND, INVALID = range(6)


@ti.func
def _ordinary(x):
    # Check stored bits rather than relying on floating-point comparisons.
    bits = ti.bit_cast(x, ti.i32) & 0x7FFFFFFF
    return bits == 0 or (bits >= 0x00800000 and bits < 0x7F800000)


@ti.func
def _sample(a, b, c):
    # Work in point-relative coordinates, retaining the mesh projection and
    # its fallback to the three closed segments for zero computed area.
    zero = ti.Vector.zero(ti.f64, 3)
    projection = closest_point_triangle_f64(zero, a, b, c)
    w, gap = projection.weights, projection.delta
    w = ti.max(w, 0.0)
    w = w / w.sum()
    offset = w.x * a + w.y * b + w.z * c
    return w, offset.norm(), -gap


@ti.func
def _opposite_signs(u, v, bound):
    return (u > bound and v < -bound) or (v > bound and u < -bound)


@ti.func
def _pierces(a, b, c, x, y, z, scale):
    # A sign change in volume alone could cross the plane outside the face.
    # For one projection require all quadratic edge functions to have the
    # same strict sign throughout the bracket (three Bernstein coefficients).
    eps = ti.f64(2.0**-42) * scale * scale
    crossed = _opposite_signs(a.dot(b.cross(c)), x.dot(y.cross(z)), eps * scale)
    positive = ti.Vector([True, True, True])
    negative = positive
    for j in ti.static(range(3)):
        u, v, r, s = [a, b, c][j], [b, c, a][j], [x, y, z][j], [y, z, x][j]
        first, last = u.cross(v), r.cross(s)
        middle = (u.cross(s) + r.cross(v)) * 0.5
        positive = positive & (ti.min(first, middle, last) > eps)
        negative = negative & (ti.max(first, middle, last) < -eps)
    return crossed and (positive.any() or negative.any())


@ti.func
def _prefix(t, normal, u, v, r, x, y, z, limit):
    # Scale by a fixed unit direction. The three endpoint projections
    # certify a safe interval even if the nearest feature changes.
    nxt = t
    length = normal.norm()
    if length > 0.0:
        n = normal / length
        now = ti.Vector([n.dot(u), n.dot(v), n.dot(r)]) - limit
        end = ti.Vector([n.dot(x), n.dot(y), n.dot(z)]) - limit
        if now.min() > 0.0:
            nxt = ti.f64(1.0)
            for axis in ti.static(range(3)):
                if end[axis] <= 0.0:
                    fraction = now[axis] / (now[axis] - end[axis])
                    # Round toward the safe side. No minimum progress step.
                    nxt = ti.min(nxt, t + (1.0 - t) * fraction - ti.f64(2.0**-46))
    return nxt


@ti.func
def _rotating_prefix(t, normal, w, u, v, r, x, y, z, h, guard, best):
    """Try a time-dependent separating direction for an interior projection."""
    nxt = best
    if w.min() > 0.0 and normal.norm() > 0.0 and best < 1.0:
        n = normal / normal.norm()
        # The closing speed proposes a horizon only. It cannot certify a step.
        distance = w.dot(ti.Vector([n.dot(u), n.dot(v), n.dot(r)]))
        closing = w.dot(ti.Vector([n.dot(u - x), n.dot(v - y), n.dot(r - z)]))
        if distance > h + guard and closing > 0.0:
            f = ti.min(ti.f64(1.0), 2.0 * (distance - h - guard) / closing)
            a, b, c = u + f * (x - u), v + f * (y - v), r + f * (z - r)
            first, last = (v - u).cross(r - u), (b - a).cross(c - a)
            # Interpolate area vectors with a common scale. The interpolant
            # need not be the actual normal. Its length is bounded by the
            # chord between the two lengths, even if the winding changes.
            scale = ti.max(first.norm(), last.norm())
            if scale > 0.0:
                if first.dot(n) < 0.0:
                    scale = -scale
                left, right = first / scale, last / scale
                start_h = h * left.norm() + guard
                end_h = h * right.norm() + guard
                s = ti.f64(1.0)
                for k in ti.static(range(3)):
                    p, q = [u, v, r][k], [a, b, c][k]
                    start = left.dot(p) - start_h
                    # Each gap after subtracting the length chord is quadratic.
                    # Its secant or its initial tangent is a lower bound.
                    end = right.dot(q) - end_h
                    tangent = left.dot(q - p) + right.dot(p) - end_h
                    bound = ti.min(end, tangent)
                    if start <= 0.0:
                        s = ti.f64(0.0)
                    elif bound <= 0.0:
                        s = ti.min(s, start / (start - bound))
                nxt = ti.max(nxt, t + (1.0 - t) * f * s - ti.f64(2.0**-46))
    return nxt


@ti.func
def sweep(p0, a0, b0, c0, p1, a1, b1, c1, thickness):
    """Return a separation, first-contact bracket or explicit non-success.

    Feed vec3f endpoints and f32 thickness. Weights and distance are at lower,
    which is a safe prefix for CONTACT. BAND has a near witness only and
    cannot be published as a confirmed hit or as clearance.
    """
    valid = _ordinary(thickness) and thickness >= 0.0
    for k in ti.static(range(3)):
        for v in ti.static(range(8)):
            valid = valid and _ordinary([p0, a0, b0, c0, p1, a1, b1, c1][v][k])
    h = ti.cast(thickness, ti.f64)
    a, b, c = [ti.cast(p0, ti.f64) - ti.cast([a0, b0, c0][v], ti.f64) for v in ti.static(range(3))]
    x, y, z = [ti.cast(p1, ti.f64) - ti.cast([a1, b1, c1][v], ti.f64) for v in ti.static(range(3))]
    speed = ti.max((x - a).norm(), (y - b).norm(), (z - c).norm())
    scale = ti.max(h, ti.max(ti.abs(a), ti.abs(b), ti.abs(c), ti.abs(x), ti.abs(y), ti.abs(z)).max())
    # Use the size of the relative operands before interpolation. Guard support and
    # convex witnesses in opposite directions. Never enlarge the thickness.
    guard = scale * ti.f64(2.0**-42)
    lower, upper, distance = ti.f64(0.0), ti.f64(1.0), ti.f64(0.0)
    w = ti.Vector.zero(ti.f64, 3)
    state = ti.select(valid, UNRESOLVED, INVALID)
    steps, active = 0, valid
    while active and steps < 32:
        steps += 1
        u, v, r = a + lower * (x - a), b + lower * (y - b), c + lower * (z - c)
        w, distance, normal = _sample(u, v, r)
        active = False
        if lower == 1.0:
            # Only reachable after proving clearance on the entire suffix.
            state = CLEAR
        elif lower == 0.0 and distance + guard < h:
            state, upper = INITIAL, lower
        else:
            near = distance + guard <= h + ti.f64(1.0e-8)
            nxt = _prefix(lower, normal, u, v, r, x, y, z, h + guard)
            nxt = _rotating_prefix(lower, normal, w, u, v, r, x, y, z, h, guard, nxt)
            state = ti.select(near, BAND, UNRESOLVED)
            # For an ambiguous initial sample, require a strictly separated
            # start before reporting a later crossing.
            if near and (lower > 0.0 or nxt > 0.0):
                # This right-end probe never advances the certified prefix.
                dt = ti.f64(5.0e-7)
                if h > 0.0 and speed > 0.0:
                    dt = ti.min(dt, h / speed)
                trial = ti.min(ti.f64(1.0), lower + dt)
                da, db, dc = x - a, y - b, z - c
                ra, rb, rc = a + trial * da, b + trial * db, c + trial * dc
                confirmed = False
                if h > 0.0:
                    confirmed = (w.x * ra + w.y * rb + w.z * rc).norm() + guard < h
                else:
                    left = ti.max(ti.f64(0.0), lower - dt)
                    confirmed = _pierces(a + left * da, b + left * db, c + left * dc, ra, rb, rc, scale)
                if confirmed:
                    upper = trial
                    state = CONTACT
            if state != CONTACT and nxt > lower and steps < 32:
                lower = nxt
                state = UNRESOLVED
                active = True
    return ti.Struct(state=state, lower=lower, upper=upper, distance=distance, weights=w, steps=steps)


@ti.kernel
def query(x: ti.types.ndarray(ti.f32, 3), h: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f64, 2)):
    """Rows are PABC at start then PABC at end. Write state, bounds, distance, steps, weights."""
    for i in range(x.shape[0]):
        q = [ti.Vector([x[i, j, k] for k in ti.static(range(3))]) for j in ti.static(range(8))]
        hit = sweep(q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], h[i])
        out[i, 0], out[i, 1], out[i, 2] = ti.cast(hit.state, ti.f64), hit.lower, hit.upper
        out[i, 3], out[i, 4] = hit.distance, ti.cast(hit.steps, ti.f64)
        for j in ti.static(range(3)):
            out[i, 5 + j] = hit.weights[j]


def demo():
    # A moving plate and a particle. Their relative motion crosses the
    # thickness shell shortly before the end of the step.
    face = np.array([[-2, -1, 0], [2, -1, 0], [0, 2, 0]], np.float32)
    shift = np.array([0.5, -0.25, 0.125], np.float32)
    start = np.vstack(([0.125, 0, 0.75], face))
    ends = [np.vstack(([0.125, 0, z], face)) + shift for z in (-(2.0**-22), 2.0**-22)]
    x = np.array([np.vstack((start, end)) for end in ends], np.float32)
    h = np.full(2, 2.0**-25, np.float32)
    result = np.empty((len(x), 8), np.float64)
    query(x, h, result)
    np.testing.assert_array_equal(result[:, 0], [CONTACT, CLEAR])
    print("state, time interval, distance at lower, samples, weights")
    print(result)


if __name__ == "__main__":
    ti.init(arch=getattr(ti, sys.argv[1] if len(sys.argv) > 1 else "cpu"), enable_fallback=False)
    demo()
