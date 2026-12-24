"""Closest point on a closed triangle at ordinary finite f32 scales.

The projection onto this convex hull is unique. On a collapsed triangle
the returned weights can depend on corner order even for the same point.
"""

import taichi_forge as ti


@ti.func
def dimensions(a, b, c, hit):
    """Dimensions of the hull and its smallest feature containing hit.point.

    2, 1 and 0 mean face, edge and vertex. This CPU example requires f64
    for the rank check. Features use computed weights and can change within
    rounding error of a boundary. They do not certify differentiability.
    """
    # A plain f32 cross product can vanish on thin triangles even when
    # the compensated projection resolves all three positive weights.
    x, y, z = ti.cast(a, ti.f64), ti.cast(b, ti.f64), ti.cast(c, ti.f64)
    hull = 2
    feature = ti.cast(hit.weights > 0.0, ti.i32).sum() - 1
    if ((y - x).cross(z - x) == 0.0).all():
        # A collinear middle vertex may carry unit weight yet lie strictly
        # inside the segment. Test the projected position along the hull.
        lo, hi = ti.min(a, b, c), ti.max(a, b, c)
        hull = ti.cast((lo < hi).any(), ti.i32)
        feature = ti.cast(((lo < hit.point) & (hit.point < hi)).any(), ti.i32)
    return hull, feature


Sample = ti.types.struct(
    point=ti.math.vec3, weights=ti.math.vec3, delta=ti.math.vec3, distance_squared=ti.f32, hull=ti.i32, feature=ti.i32
)


@ti.kernel
def sample(p: ti.math.vec3, a: ti.math.vec3, b: ti.math.vec3, c: ti.math.vec3) -> Sample:
    h = ti.geometry.closest_point_triangle(p, a, b, c)
    hull, feature = dimensions(a, b, c, h)
    # Keep the direct residual. Subtracting a rounded world point can lose a small gap.
    return Sample(h.point, h.weights, h.delta, h.distance_squared, hull, feature)


if __name__ == "__main__":
    ti.init(arch=ti.cpu, cpu_max_num_threads=1)
    a, b, c = [0, 0, 0], [2, 0, 0], [0, 2, 0]
    # A unit sphere touches the face even though all three corners are outside.
    for name, p, tri in (
        ("tangent", [0.5, 0.5, 1], (a, b, c)),
        ("shared edge", [0.5, 0, 1], (a, b, c)),
        ("other side", [0.5, 0, 1], (b, a, [0, -2, 0])),
        ("vertex", [-1, -1, 1], (a, b, c)),
        ("segment", [1, 0, 1], (a, [1, 0, 0], b)),
        ("same segment", [1, 0, 1], (a, b, [1, 0, 0])),
        ("point", [1, 0, 1], (a, a, a)),
    ):
        h = sample(p, *tri)
        print(name, h.point, h.weights, h.distance_squared, h.hull, h.feature)
