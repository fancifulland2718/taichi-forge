"""User-visible namespaces, including device functions hidden by top-level API tests."""

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry import experimental as geo

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


def test_numerics_and_geometry_exports():
    expected = {
        ti.math.rotation: "angle canonical compose conjugate exp from_matrix inverse inverse_pose log matrix mul normalize point rotate rot_by_axis rot_yaw_pitch_roll rotation2d rotation3d slerp",
        ti.math.stable: "positive_square_remainder quadratic smooth_increment smooth_increment_with_norm",
        ti.linalg.small: "cofactor cofactor_jvp det_increment det_jvp factor gram_residual proper_rotation signed_svd solve",
        geo.camera: "distort project unproject",
        geo.shell: "BOUNDARY COLLAPSED HingeTable NONMANIFOLD OK SINGULAR WINDING cross_vjp dihedral_angle face face_jvp face_vjp hinge hinge_jvp hinge_vjp scatter_hinge",
        geo.sliding: "CLIPPED GRAZING OK STALE THIN TRANSITION UNCERTAIN ZERO_DISTANCE attribute_jvp attribute_vjp contact_frame contact_jvp contact_vjp ray_frame ray_jvp ray_vjp scatter_positions",
        geo: "SphereBlocks Tri3 WorldSurface camera convex_distance_bounds cylinder_path shell sliding",
    }
    for module, names in expected.items():
        assert sorted(module.__all__) == sorted(names.split()), module.__name__
        for name in module.__all__:
            assert getattr(module, name) is not None
    assert ti.geometry.brown_conrady is geo.camera.distort
    assert ti.geometry.project_brown_conrady is geo.camera.project
    assert ti.geometry.cylinder_path is geo.cylinder_path
    for name in ("hinge", "hinge_jvp", "hinge_vjp"):
        assert getattr(ti.geometry, name) is getattr(geo.shell, name)
    for name in geo.__all__:
        assert getattr(ti.geometry, name) is getattr(geo, name)
    for name in ("HingeTable", "unproject"):
        assert not hasattr(ti.geometry, name)
    for name in (
        "BoxIndex", "GridRays", "MaterialRows", "RadiusIndex", "TriangleBinding", "bind_triangles",
        "interpolate", "knn", "scatter_add", "perspective", "perspective_jvp",
        "perspective_vjp", "prepare_knn", "segment_box_interval", "triangle_plane_coordinates",
    ):
        assert name in ti.geometry.__all__
        assert not hasattr(geo, name)
    assert ti.Mesh is ti.geometry.Mesh
    for name in ("grid_rays", "gather", "transpose_add", "sample_hit",
                 "closest_point_segment_f64", "closest_point_triangle_f64"):
        assert not hasattr(geo, name)
    ray = ti.geometry.GridRays
    assert (ray.MISS, ray.ENTER, ray.EXIT, ray.TOUCH, ray.LEVEL, ray.ENDPOINT) == tuple(range(6))
    assert (ray.UNCERTAIN, ray.INVALID, ray.EXHAUSTED) == (-1, -2, -3)
    assert sorted(ti.geometry.__all__) == sorted(
        name for name in dir(ti.geometry) if not name.startswith("_")
    )


@test_utils.test(arch=ARCHS, fast_math=False)
def test_explicit_double_projections():
    @ti.kernel
    def run() -> ti.types.vector(8, ti.f64):
        a = ti.Vector.zero(ti.f64, 3)
        b = ti.Vector([ti.f64(1.0), ti.f64(0.0), ti.f64(0.0)])
        c = ti.Vector([ti.f64(0.0), ti.f64(1.0), ti.f64(0.0)])
        p = b * (ti.f64(0.5) + ti.f64(2.0**-30)) + c * 0.25
        p[2] = ti.f64(0.125)
        h = ti.geometry.closest_point_triangle(p, a, b, c, precision="f64")
        s = ti.geometry.closest_point_segment(p, a, b, precision="f64")
        d = ti.geometry.closest_point_segment(p, b, b, precision="f64")
        return ti.Vector(
            [
                h.point.x,
                h.weights.y,
                h.delta.z,
                h.distance_squared,
                s.point.x,
                s.t,
                s.distance_squared,
                d.t,
            ]
        )

    x = 0.5 + 2**-30
    np.testing.assert_array_equal(
        run().to_numpy(), [x, x, 0.125, 0.015625, x, x, 0.078125, 0]
    )


@test_utils.test(arch=ARCHS, fast_math=False)
def test_projection_precision_and_far_witness():
    @ti.kernel
    def project() -> ti.types.vector(6, ti.f64):
        a = ti.Vector([0.0, 0.0, 1.0])
        b, c = a + ti.math.vec3(1, 0, 0), a + ti.math.vec3(0, 1, 0)
        p = ti.Vector([ti.f64(0.25), ti.f64(0.25), ti.f64(2.0**60)])
        h = ti.geometry.closest_point_triangle(p, a, b, c, precision="f64")
        s = ti.geometry.closest_point_segment(p, a, b, precision="f64")
        d = ti.geometry.closest_point_triangle(p, a, b, b, precision="f64")
        f = ti.geometry.closest_point_segment(a, b, b)
        return ti.Vector([h.point.z, h.delta.z, s.delta.y, s.t, d.point.z, f.delta.x])

    np.testing.assert_array_equal(project(), [1, 2**60, 0.25, 0.25, 1, -1])


@test_utils.test(arch=ti.cpu)
def test_projection_rejects_invalid_precision():
    import pytest

    @ti.kernel
    def invalid():
        p = ti.math.vec3(0)
        ti.geometry.closest_point_segment(p, p, p, precision="fast")

    with pytest.raises(ti.TaichiCompilationError, match="projection precision"):
        invalid()


@test_utils.test(arch=ARCHS, fast_math=False)
def test_signed_triangle_plane_coordinates():
    @ti.kernel
    def project(p: ti.math.vec3, flip: ti.i32, height: ti.f32) -> ti.types.vector(8, ti.f32):
        a = ti.math.vec3(2, -1, 3)
        b = a + ti.math.vec3(2, 0, 0)
        c = a + ti.math.vec3(0, height, 0)
        if flip:
            b, c = c, b
        q = ti.geometry.triangle_plane_coordinates(p, a, b, c)
        return ti.Vector([ti.cast(q.valid, ti.f32), q.weights.x, q.weights.y, q.weights.z,
                          q.residual.x, q.residual.y, q.residual.z, q.normal.z])

    np.testing.assert_allclose(project([2.5, 0, 5], 0, 4), [1, .5, .25, .25, 0, 0, 2, 8])
    np.testing.assert_allclose(project([1, 0, 2], 1, 4), [1, 1.25, .25, -.5, 0, 0, -1, -8])
    assert project([2, 0, 1], 0, 0)[0] == 0
    assert project([np.nan, 0, 1], 0, 1)[0] == 0
