import numpy as np
import taichi_forge as ti
from taichi_forge.geometry import experimental as geo

from tests import test_utils
from tests.python.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_projection():
    @ti.kernel
    def probe(p: ti.math.vec3, out: ti.types.ndarray(ti.f32, 2)):
        f, c = ti.math.vec2(400.0, 300.0), ti.math.vec2(11.0, 20.0)
        k = ti.Vector([0.1, -0.04, 0.003, 0.002, 0.01])
        h = geo.camera.project(p, f, c, k, 1.0)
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
