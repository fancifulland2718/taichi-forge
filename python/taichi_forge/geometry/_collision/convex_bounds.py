"""Bounded distance of two local point hulls at independent explicit poses."""

from typing import Final

import taichi_forge as ti

from .common import CLEAR, HIT, UNKNOWN
from .convex_pairs import _distance, _vertex

UNKNOWN: Final[int]
CLEAR: Final[int]
HIT: Final[int]


@ti.func
def _inspect(vertices: ti.template(), span):
    # Check the final subscript without overflowing an i32 product. This
    # pass reads only the referenced vertices, including strided records.
    start, count, stride = span[0], span[1], span[2]
    valid = 0 <= start < vertices.shape[0] and count > 0 and stride > 0
    if valid:
        valid = count - 1 <= (vertices.shape[0] - 1 - start) // stride
    extent = ti.cast(0.0, ti.f64)
    rank = 0
    if valid:
        origin = _vertex(vertices, 0, span, 0, True)
        edge = ti.Vector.zero(ti.f64, 3)
        normal = ti.Vector.zero(ti.f64, 3)
        for i in range(count):
            p = _vertex(vertices, 0, span, i, True)
            size = ti.abs(p).max()
            if not (ti.abs(p) <= ti.cast(2.0**125, ti.f64) * 8.0).all():
                valid = False
                break
            extent = ti.max(extent, size)
            # Diagnostic only. A line, planar hull or poorly conditioned
            # basis is still queried as the closed hull of all its samples.
            if rank < 3:
                d = p - origin
                guard = (2.0**-40) * ti.abs(d).max()
                if rank == 0:
                    if ti.abs(d).max() > (2.0**-40) * extent:
                        edge, rank = d, 1
                elif rank == 1:
                    n = edge.cross(d)
                    if ti.abs(n).max() > guard * ti.abs(edge).max():
                        normal, rank = n, 2
                elif ti.abs(normal.dot(d)) > guard * ti.abs(normal).max():
                    rank = 3
    return valid, extent, rank


@ti.func
def convex_distance_bounds(
    vertices_a: ti.template(),
    vertices_b: ti.template(),
    span_a,
    span_b,
    center_a,
    rotation_a,
    center_b,
    rotation_b,
    margin,
    tolerance,
    budget,
):
    """Bound the unsigned distance between two explicitly posed convex hulls.

    Use native f64 with fast_math=False. Each 1-D vec3 f32/f64 buffer is
    addressed by an i32 (start, count, stride) span in vector elements.
    World points are center + rotation @ local. The f64 forward maps need
    no inverse. Entries must be finite and at most 2 in magnitude; centers
    and vertices are bounded by 2**128. Input values are the stored numbers.

    margin and tolerance are finite nonnegative absolute lengths. The i32
    budget counts pairs of support scans, including the seed (1..128).
    Each cloud also has one validation pass. No scratch storage is required.

    Returns state, lower, upper, axis, point_a, point_b, ids_a, ids_b,
    weights, calls, reason, error. State is 0 for lower > margin, 1 for
    upper <= margin, -1 for an undecided threshold, -2 for invalid input
    (ignore other fields). Only lower > 0 supplies an A-to-B separating
    axis. It supports lower and need not join the best witnesses. Inactive
    IDs are -1, active IDs are span-relative. The two points share four
    convex weights. Their world-space gap is at most upper + error.

    Reason records the stop independently: 0 tolerance, 1 strict enclosure,
    2 near zero, 4 budget, 5 repeated support, 7 unreliable witness.
    Bit 8 marks a deficient or ill-conditioned affine basis. Zero margin
    touch may remain undecided. No penetration depth or time is computed.
    """
    ca, cb = ti.cast(center_a, ti.f64), ti.cast(center_b, ti.f64)
    ra, rb = ti.cast(rotation_a, ti.f64), ti.cast(rotation_b, ti.f64)
    threshold, width = ti.cast(margin, ti.f64), ti.cast(tolerance, ti.f64)
    limit = ti.cast(2.0**125, ti.f64) * 8.0
    inf = ti.cast(ti.math.inf, ti.f64)
    valid = (
        1 <= budget <= 128 and 0.0 <= threshold < inf and 0.0 <= width < inf
        and (ti.abs(ca) <= limit).all() and (ti.abs(cb) <= limit).all()
        and (ti.abs(ra) <= 2.0).all() and (ti.abs(rb) <= 2.0).all()
    )
    state, calls, reason = -2, 0, -1
    zero = ti.Vector.zero(ti.f64, 3)
    lower, upper, error = ti.cast(0.0, ti.f64), inf, ti.cast(0.0, ti.f64)
    axis, a, b = zero, zero, zero
    ids_a, ids_b = ti.Vector([-1, -1, -1, -1]), ti.Vector([-1, -1, -1, -1])
    weights = ti.Vector.zero(ti.f64, 4)
    if valid:
        ok_a, extent_a, rank_a = _inspect(vertices_a, span_a)
        ok_b, extent_b, rank_b = _inspect(vertices_b, span_b)
        if ok_a and ok_b:
            shift = ca - cb
            # Each mapped coordinate has at most three products with |r|<=2.
            # This scale bounds the absolute sum in the Minkowski difference,
            # even with cancellation. Keep common translations out of GJK.
            # Some GPU f32-to-f64 conversions flush subnormals. The floor
            # gives the 2**-40 pad room for 1024 lost minimum-normal f32s,
            # including both transforms and the determinant sign test.
            m = ti.max(2.0**-76, 16.0 * ti.max(extent_a, extent_b), 4.0 * ti.abs(shift).max())
            lo, hi, keys, w, work, why, normal = _distance(
                vertices_a, vertices_b, ra, rb, span_a, span_b, shift, zero, m,
                ti.cast(0.0, ti.f64), threshold, width, budget - 1, 0, True,
            )
            lower, upper, weights, calls, reason = lo, hi, w, work, why
            if rank_a < 3 or rank_b < 3 or abs(ra.determinant()) < 2.0**-40 or abs(rb.determinant()) < 2.0**-40:
                reason += 8
            if lower > 0.0:
                axis = normal
            for i in ti.static(range(4)):
                if w[i] > 0.0:
                    ids_a[i], ids_b[i] = keys[i, 0], keys[i, 1]
                    a += w[i] * _vertex(vertices_a, 0, span_a, ids_a[i], True)
                    b += w[i] * _vertex(vertices_b, 0, span_b, ids_b[i], True)
            a, b = ca + ra @ a, cb + rb @ b
            # Include final world placement and the residual allowed by a
            # strict enclosure, whose distance interval is exactly [0, 0].
            error = (2.0**-39) * m + (2.0**-48) * ti.max(ti.abs(ca).max(), ti.abs(cb).max())
            state = UNKNOWN
            if lower > threshold:
                state = CLEAR
            elif upper <= threshold:
                state = HIT
    return state, lower, upper, axis, a, b, ids_a, ids_b, weights, calls, reason, error
