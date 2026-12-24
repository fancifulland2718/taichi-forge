"""Optional local feature predicates for a closed f32 triangle."""

import taichi_forge as ti


_Feature = ti.types.struct(hull=ti.i32, feature=ti.i32, index=ti.i32, unique=ti.i32)


@ti.func
def _small_grid(p, a, b, c):
    # A common power-of-two rescaling to integers of magnitude < 2**11
    # makes every difference < 2**12, every cross component < 2**25
    # and every dot of two crosses < 2**52. No snapping.
    peak = ti.max(ti.abs(p), ti.abs(a), ti.abs(b), ti.abs(c)).max()
    exponent = ti.bit_cast(peak, ti.i32) >> 23
    # Move the leading bit to position 10 using the biased f32 exponent.
    scale = ti.bit_cast((2 * 127 + 10 - ti.max(10, exponent)) << 23, ti.f32)
    fits = True
    for v in ti.static([p, a, b, c]):
        scaled = ti.cast(v, ti.f64) * ti.cast(scale, ti.f64)
        fits = fits and (scaled == ti.floor(scaled)).all()
    return fits


@ti.func
def _region(p, a, b, c, margin):
    # Classify by the signs of optimality conditions before any division.
    # A rounded weight alone cannot distinguish an edge from a nearby face.
    ab, bc, ca = b - a, c - b, a - c
    ap, bp, cp = p - a, p - b, p - c
    size = ti.max(ti.abs(ab), ti.abs(bc), ti.abs(ca)).max()
    reach = ti.max(ti.abs(ap), ti.abs(bp), ti.abs(cp)).max()
    normal = ab.cross(c - a)
    area = ti.abs(normal).max()
    # Keep the cross-product error componentwise. A large normal offset
    # in p can inflate across on axes where the normal is exactly zero.
    u, v = ti.abs(ab), ti.abs(c - a)
    area_error = margin * (u.yzx * v.zxy + u.zxy * v.yzx)
    dot_error = margin * size * reach

    # At a vertex, both outgoing edges must have nonpositive dot
    # product with the displacement to the query.
    forward = ti.Vector([ab.dot(ap), bc.dot(bp), ca.dot(cp)])
    backward = -ti.Vector([ca.dot(ap), ab.dot(bp), bc.dot(cp)])
    vertex, count = -1, 0
    for i in ti.static(range(3)):
        if ti.max(forward[i], backward[i]) <= -dot_error:
            # The middle of a collinear triple can also satisfy both
            # inequalities at equality. Its outgoing edges oppose.
            if area > 0.0 or [ab, bc, ca][i].dot([ca, ab, bc][i]) <= 0.0:
                vertex = i
                count += 1

    hull, feature, index, unique = -1, -1, -1, -1
    resolved = area > area_error.max()
    if resolved and (margin == 0.0 or 0.0 < area * dot_error < ti.math.inf):
        if count == 1:
            hull, feature, index, unique = 2, 0, vertex, 1
        else:
            interior = True
            for i in ti.static(range(3)):
                j, k = ti.static((i + 1) % 3, (i + 2) % 3)
                # Signed numerator of the plane projection's i-th weight.
                across = [bc, ca, ab][i].cross([bp, cp, ap][i])
                side = normal.dot(across)
                error = area * dot_error + ti.abs(across).dot(area_error)
                interior = interior and side > error
                # Also require the orthogonal foot to be inside the edge.
                if side <= -error and ti.min(forward[j], backward[k]) > dot_error:
                    hull, feature, index, unique = 2, 1, i, 1
            if interior:
                hull, feature, unique = 2, 2, 1
    elif size == 0.0:
        hull, feature, unique = 0, 0, 0
    elif margin == 0.0:
        # On a segment only a singly represented extreme point has
        # unique weights. A middle vertex lies in the open segment.
        hull = 1
        feature = ti.cast(count == 0, ti.i32)
        unique = ti.cast(count == 1, ti.i32)
        if count == 1:
            index = vertex
    return _Feature(hull, feature, index, unique)


# Keep the optional predicates separate from the f32 projection's arithmetic.
@ti.real_func
def triangle_feature(p: ti.math.vec3, a: ti.math.vec3, b: ti.math.vec3, c: ti.math.vec3) -> _Feature:
    """Classify the nearest feature alongside closest_point_triangle.

    Pass the same four finite vec3f inputs. hull and feature are dimensions
    (2 face, 1 segment, 0 point). index is the input vertex for a vertex
    or the opposite corner for an edge. It is -1 for a face or nonunique
    weights. unique describes the weights, not the projected position.
    A hull of -1 means unresolved. Ignore all fields in that case.

    Requires real_func and native f64. Use ordinary finite f32 scales.
    To resolve sign ties use coordinates on a common power-of-two grid
    with integer magnitudes below 2048. Other ambiguous signs can remain
    unresolved. This does not select among triangles or alter hit weights.
    """
    # 64 machine epsilons in the working precision, scaled by the
    # coordinate products in each sign test. Only refine ambiguous signs.
    result = _region(p, a, b, c, 2.0**-17)
    if result.hull < 0:
        margin = ti.f64(2.0**-46)
        if _small_grid(p, a, b, c):
            margin = ti.f64(0.0)
        result = _region(ti.cast(p, ti.f64), ti.cast(a, ti.f64), ti.cast(b, ti.f64), ti.cast(c, ti.f64), margin)
    return result
