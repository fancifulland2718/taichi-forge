import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry import experimental as geo

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_projection():
    @ti.kernel
    def probe(p: ti.math.vec3, out: ti.types.ndarray(ti.f32, 2)):
        f, c = ti.math.vec2(400.0, 300.0), ti.math.vec2(11.0, 20.0)
        k = ti.Vector([0.1, -0.04, 0.003, 0.002, 0.01])
        h = ti.geometry.project_brown_conrady(p, f, c, k, 1.0)
        r = geo.camera.unproject(h.pixel, p[2], f, c, k, 1.0, 1e-7, 8)
        out[0, 0] = ti.cast(h.valid, ti.f32)
        out[0, 1] = ti.cast(r.valid, ti.f32)
        for i in ti.static(range(2)):
            out[1, i] = h.pixel[i]
            for j in ti.static(range(3)):
                out[i + 2, j] = h.jacobian[i, j]
                out[4 + j, i] = r.jacobian[j, i]
        for j in ti.static(range(3)):
            out[7, j] = r.point[j]
        out[8, 0] = ti.cast(
            geo.camera.unproject(h.pixel, p[2], f, c, k, 1.0, 1e-7, 0).valid, ti.f32
        )
        out[8, 1] = ti.cast(
            geo.camera.unproject(h.pixel, p[2], f, c, k, 0.1, 1e-7, 10).valid, ti.f32
        )

    def ref(p):
        x, y = p[:2] / p[2]
        t = x * x + y * y
        u = np.array([x, y]) * (1 + 0.1 * t - 0.04 * t**2 + 0.01 * t**3)
        u += np.array(
            [
                0.006 * x * y + 0.002 * (t + 2 * x * x),
                0.004 * x * y + 0.003 * (t + 2 * y * y),
            ]
        )
        return u * [400, 300] + [11, 20]

    a = np.zeros((9, 3), "f")
    p = np.array([0.5, -0.25, 1.25])
    probe(p, a)
    np.testing.assert_array_equal(a[0, :2], 1)
    np.testing.assert_allclose(a[1, :2], ref(p), atol=3e-5)
    J = np.array([(ref(p + h) - ref(p - h)) / 2e-6 for h in np.eye(3) * 1e-6]).T
    np.testing.assert_allclose(a[2:4], J, atol=7e-5)
    np.testing.assert_allclose(a[7], p, atol=3e-7)
    np.testing.assert_allclose(J @ a[4:7, :2], np.eye(2), atol=1e-6)
    np.testing.assert_array_equal(a[8, :2], 0)
    probe(-p, a)
    assert not a[0, :2].any()


@test_utils.test(arch=ARCHS, fast_math=False)
def test_brown_conrady_four_coefficients():
    @ti.kernel
    def probe(q: ti.math.vec2, k: ti.math.vec4) -> ti.types.vector(9, ti.f32):
        d, J = ti.geometry.brown_conrady(q, k)
        p = ti.geometry.project_brown_conrady(
            ti.math.vec3(2 * q.x, 2 * q.y, 2), ti.math.vec2(120, 230),
            ti.math.vec2(11, 17), k, 1.0
        )
        return ti.Vector([d.x, d.y, J[0, 0], J[0, 1], J[1, 0], J[1, 1],
                          ti.cast(p.valid, ti.f32), p.pixel.x, p.pixel.y])

    for k in ((0, 0, 0, 0), (0.15, -0.03, -0.012, 0.025)):
        def ref(q):
            x, y = q
            k1, k2, p1, p2 = k
            t = x*x + y*y
            return q * (1 + k1*t + k2*t*t) + np.array([
                2*p1*x*y + p2*(3*x*x + y*y), 2*p2*x*y + p1*(x*x + 3*y*y)
            ])

        for q in (np.zeros(2), np.array([-0.4, 0.65]), np.array([1., 0.])):
            d = ref(q)
            J = np.array([(ref(q+h) - ref(q-h)) / 2e-6 for h in np.eye(2)*1e-6]).T
            values = np.array(probe(q, k))
            np.testing.assert_allclose(values[:6], np.r_[d, J.ravel()], atol=2e-7)
            assert values[6] == 1
            np.testing.assert_allclose(values[7:], d * [120, 230] + [11, 17], atol=3e-5)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_projection_domain():
    @ti.kernel
    def valid(x: ti.f32, z: ti.f32, fx: ti.f32, radius: ti.f32) -> ti.i32:
        h = ti.geometry.project_brown_conrady(
            ti.math.vec3(x, 0, z), ti.math.vec2(fx, 2), ti.math.vec2(0),
            ti.math.vec4(0), radius
        )
        return ti.cast(h.valid, ti.i32)

    assert valid(0, 1, 1, 0)
    assert valid(2, 2, 1, 1)
    assert not valid(np.nextafter(np.float32(2), np.float32(3)), 2, 1, 1)
    for z, fx, radius in ((0, 1, 1), (-1, 1, 1), (1, 0, 1), (1, -1, 1),
                          (1, 1, -1), (1, 1, np.inf), (1, 1, np.nan)):
        assert not valid(0, z, fx, radius)


@test_utils.test(arch=ti.cpu)
def test_reject_unsupported_coefficient_width():
    @ti.kernel
    def invalid():
        ti.geometry.brown_conrady(ti.math.vec2(0), ti.Vector.zero(ti.f32, 6))

    with pytest.raises(ti.TaichiCompilationError, match="four or five Brown-Conrady"):
        invalid()


@test_utils.test(arch=ARCHS)
def test_perspective():
    @ti.kernel
    def probe() -> ti.types.vector(9, ti.f32):
        b, z = ti.math.vec3(0.2, 0.3, 0.5), ti.math.vec3(1.0, 3.0, 4.0)
        db, dz = ti.math.vec3(-0.2, 0.1, 0.1), ti.math.vec3(0.1, 0.2, -0.3)
        s = ti.math.vec3(-0.3, 0.2, 2.0)
        h = ti.geometry.perspective(b, z)
        v = ti.geometry.perspective_jvp(h, db, dz)
        x, y = ti.geometry.perspective_vjp(h, s)
        return ti.Vector(
            [
                h.weights.x,
                h.weights.y,
                h.weights.z,
                v.x,
                v.y,
                v.z,
                db.dot(x) + dz.dot(y),
                s.dot(v),
                ti.cast(ti.geometry.perspective(b, -z).valid, ti.f32),
            ]
        )

    def ref(t):
        u = (np.array([0.2, 0.3, 0.5]) + t * np.array([-0.2, 0.1, 0.1])) / (
            np.array([1.0, 3.0, 4.0]) + t * np.array([0.1, 0.2, -0.3])
        )
        return u / u.sum()

    a = np.array(probe())
    np.testing.assert_allclose(a[:3], ref(0), atol=1e-7)
    np.testing.assert_allclose(a[3:6], (ref(1e-5) - ref(-1e-5)) / 2e-5, atol=2e-7)
    assert abs(a[6] - a[7]) < 2e-7 and a[8] == 0


@test_utils.test(arch=ARCHS, fast_math=False)
def test_inverse_residual_is_not_a_uniqueness_certificate():
    # Along +x the normalized projection is x*(1-x**2)**2. Both branches
    # have positive local determinant. The disc is deliberately non-injective.
    @ti.kernel
    def probe() -> ti.math.vec4:
        f, c = ti.math.vec2(1.0), ti.math.vec2(0.0)
        k = ti.Vector([-2.0, 1.0, 0.0, 0.0, 0.0])
        p = geo.camera.project(ti.math.vec3(1.125, 0.0, 1.0), f, c, k, 1.25)
        h = geo.camera.unproject(p.pixel, 1.0, f, c, k, 1.25, 1e-7, 8)
        return ti.Vector([p.pixel.x, ti.cast(h.valid, ti.f32), h.point.x, h.error])

    u, valid, x, err = probe()
    assert u == 1.125 * (1 - 1.125**2) ** 2
    # A future certified inverse may reject the disc. For the local
    # Newton solver, verify the separate small root independently.
    if valid:
        assert 0 < x < 0.1 and err <= 1e-7
        assert abs(float(x) * (1 - float(x) ** 2) ** 2 - u) < 2e-7
