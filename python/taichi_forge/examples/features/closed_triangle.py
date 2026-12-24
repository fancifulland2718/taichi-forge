"""Closest point on a closed triangle at ordinary finite f32 scales.

The projection onto this convex hull is unique. On a collapsed triangle
the returned weights can depend on corner order even for the same point.
"""

import taichi_forge as ti
from taichi_forge.geometry._queries.triangle_feature import TriangleWitness, triangle_feature, triangle_witness
from taichi_forge.geometry.experimental import sliding


@ti.func
def material_frame(a, b, c, hit, local, stamp, selected):
    """Use one snapshot. The caller excludes ties between different faces."""
    frame = sliding.contact_frame(a, b, c, hit.weights, -hit.delta, stamp, selected and local.hull == 2)
    if frame.status == sliding.OK:
        # A derivative must follow the same support as the feature query.
        if frame.feature != local.feature + 1:
            frame.status = sliding.UNCERTAIN
        for i in ti.static(range(3)):
            if local.index == i and (hit.weights[i] > 0.0) != (local.feature == 0):
                frame.status = sliding.UNCERTAIN
    return frame


@ti.func
def material_jvp(frame, stamp, rest, dx, dp):
    """Rate of the nearest material point, with fixed rest positions as rows."""
    j = sliding.contact_jvp(frame, stamp, dx, dp, 0.0)
    return ti.Struct(status=j.status, value=rest.transpose() @ j.weights)


@ti.func
def material_vjp(frame, stamp, rest, seed):
    """Use x and center for vertex and query adjoints only when status is OK."""
    zero = ti.math.vec3(0.0)
    return sliding.contact_vjp(frame, stamp, rest @ seed, zero, zero, 0.0)


Sample = ti.types.struct(
    point=ti.math.vec3,
    weights=ti.math.vec3,
    delta=ti.math.vec3,
    distance_squared=ti.f32,
    hull=ti.i32,
    feature=ti.i32,
    index=ti.i32,
    unique=ti.i32,
)


@ti.kernel
def sample(p: ti.math.vec3, a: ti.math.vec3, b: ti.math.vec3, c: ti.math.vec3) -> Sample:
    h = ti.geometry.closest_point_triangle(p, a, b, c)
    local = triangle_feature(p, a, b, c)
    # Keep the direct residual. Subtracting a rounded world point can lose a small gap.
    return Sample(h.point, h.weights, h.delta, h.distance_squared, local.hull, local.feature, local.index, local.unique)


@ti.kernel
def sample_witness(p: ti.math.vec3, a: ti.math.vec3, b: ti.math.vec3, c: ti.math.vec3) -> TriangleWitness:
    raw = ti.geometry.closest_point_triangle(p, a, b, c)
    return triangle_witness(p, a, b, c, raw)


if __name__ == "__main__":
    ti.init(arch=ti.cpu, cpu_max_num_threads=1)
    a, b, c = [0, 0, 0], [2, 0, 0], [0, 2, 0]
    u, v = [-15, 15, 0], [12, -9, 0]
    offset = 2.0**-26
    print("case, point, weights, squared distance, hull, feature, local index, unique weights")
    for name, p, tri in (
        ("tangent", [0.5, 0.5, 1], (a, b, c)),
        ("near hypotenuse", [0.5 - 2.0**-25, 1.5, 0.375], (a, b, c)),
        ("shared edge", [-6, 7, 1], ([2, 2, 0], u, v)),
        ("other side", [-6, 7, 1], (v, u, [-5, 4, 0])),
        ("xy face", [0.5, offset, offset], (a, b, c)),
        ("xz face", [0.5, offset, offset], (b, a, [0, 0, 2])),
        ("vertex", [-1, -1, 1], (a, b, c)),
        ("segment", [1, 0, 1], (a, [1, 0, 0], b)),
        ("same segment", [1, 0, 1], (a, b, [1, 0, 0])),
        ("point", [1, 0, 1], (a, a, a)),
    ):
        h = sample(p, *tri)
        print(name, h.point, h.weights, h.distance_squared, h.hull, h.feature, h.index, h.unique)
        # Compare both paths here. A consumer only needs sample_witness.
        paired = sample_witness(p, *tri)
        if paired.valid:
            print("  interpolation weights", paired.weights, "direct delta", paired.delta)
