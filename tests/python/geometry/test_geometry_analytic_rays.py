import numpy as np
import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_round_rays_near_tangency():
    @ti.kernel
    def hits(o: ti.math.vec3, d: ti.math.vec3) -> ti.math.ivec3:
        s = ti.geometry.ray_sphere(o, d, 0.90625, 0., 4096.)
        c = ti.geometry.ray_cylinder(o, d, 0.90625, 1., 0., 4096.)
        k = ti.geometry.ray_capsule(o, d, 0.90625, 1., 0., 4096.)
        return ti.math.ivec3(s.valid, c.valid, k.valid)

    for near, far, direction in (
        ((.03173828125, -1.28076171875), (-639.34326171875, -672.62451171875), (.625, .65625)),
        ((.0311279296875, -1.2813720703125), (-639.3438720703125, -672.6251220703125),
         (.386962890625, .40631103515625)),
        ((-2., .90625), (-1000., .90625), (1., 0.)),
    ):
        dx, dy = direction
        for ox, oy in (near, far):
            expected = int((ox * dy - oy * dx)**2 <= (dx**2 + dy**2) * .90625**2)
            np.testing.assert_array_equal(hits([ox, oy, 0], [dx, dy, 0]).to_numpy(), [expected] * 3)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_round_rays_resolve_small_signed_discriminants():
    @ti.kernel
    def hits(src: ti.types.ndarray(ti.f32, ndim=2), out: ti.types.ndarray(ti.i32, ndim=2)):
        for i in range(src.shape[0]):
            o = ti.math.vec3(src[i, 0], src[i, 1], 0.)
            d = ti.math.vec3(src[i, 2], src[i, 3], 0.)
            r = src[i, 4]
            out[i, 0] = ti.geometry.ray_sphere(o, d, r, 0., 4096.).valid
            out[i, 1] = ti.geometry.ray_cylinder(o, d, r, 1., 0., 4096.).valid
            out[i, 2] = ti.geometry.ray_capsule(o, d, r, 1., 0., 4096.).valid

    # Rational tangents. Use binary direction scales and paired origins
    # on each parallel, so every sign is known before the f32 calculation.
    rays, expected = [], []
    for a, b, c in ((3, 4, 5), (20, 21, 29), (28, 45, 53)):
        scale = 2.0 ** -c.bit_length()
        dx, dy, r = a * scale, b * scale, c * scale
        for dist in (1, 2, 16, 256, 1024):
            for k in (-4, -2, 0, 2, 4):
                delta = k * dist * 2.0**-24
                for speed in (1., 0.543212890625, 1.6875):
                    for shift in (1, dist):
                        rays.append([dy - shift * dx + delta, -dx - shift * dy + delta,
                                     dx * speed, dy * speed, r])
                        expected.append(int(k <= 0))
    inputs = np.asarray(rays, dtype="f")
    np.testing.assert_array_equal(inputs, rays)
    out = np.empty((len(inputs), 3), "i")
    hits(inputs, out)
    np.testing.assert_array_equal(out, np.repeat(np.array(expected)[:, None], 3, axis=1))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_round_rays_near_surface_windows():
    _check_round_surface_windows()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=True, offline_cache=False)
def test_round_rays_near_surface_windows_fast():
    _check_round_surface_windows()


def _check_round_surface_windows():
    @ti.kernel
    def query(x: ti.types.ndarray(ti.f32, 2), out: ti.types.ndarray(ti.f32, 2)):
        for i in range(x.shape[0]):
            o = ti.math.vec3(x[i, 0], x[i, 1], 0.)
            d = ti.math.vec3(x[i, 2], x[i, 3], 0.)
            r, lo, hi = x[i, 4], x[i, 5], x[i, 6]
            a = ti.geometry.ray_sphere(o, d, r, lo, hi)
            b = ti.geometry.ray_cylinder(o, d, r, 2*r, lo, hi)
            c = ti.geometry.ray_capsule(o, d, r, 2*r, lo, hi)
            e = ti.geometry.ray_ellipsoid(o, d, ti.math.vec3(r, r, 2*r), lo, hi)
            for j in ti.static(range(4)):
                hit = [a, b, c, e][j]
                out[i, j] = ti.select(hit.valid, hit.t, ti.math.inf)

    inputs, expected = [], []
    for a, b in ((5, 0), (3, 4)):
        for scale in (2.**-10, 1., 32., 2.**10):
            for power in (8, 10, 12, 13, 14, 16, 18, 20):
                h = 2.**-power
                t = h*h / (1 + np.sqrt(1 - h*h))
                for speed, lo, hi in ((1, 0, 1), (1, t/2, 2*t), (1, 0, t/2), (-1, 0, 1), (4, t/8, t/2)):
                    inputs.append([(a+b*h)*scale, (b-a*h)*scale, -a*scale*speed, -b*scale*speed,
                                   5*scale, lo, hi])
                    expected.append(t/speed if lo <= t/speed <= hi else np.inf)
    out = np.empty((len(inputs), 4), np.float32)
    query(np.asarray(inputs, np.float32), out)
    ref = np.repeat(np.array(expected)[:, None], 4, axis=1)
    np.testing.assert_array_equal(np.isfinite(out), np.isfinite(ref))
    np.testing.assert_allclose(out, ref, rtol=2e-6, atol=0)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_analytic_roots():
    v = ti.math.vec3

    @ti.kernel
    def ray(o: v, d: v, lo: ti.f32, hi: ti.f32, out: ti.types.ndarray(ti.f32, 2)):
        a = ti.geometry.ray_box(o, d, v(1.0), lo, hi)
        b = ti.geometry.ray_sphere(o, d, 1.0, lo, hi)
        c = ti.geometry.ray_capsule(o, d, 1.0, 1.0, lo, hi)
        f = ti.geometry.ray_cylinder(o, d, 1.0, 1.0, lo, hi)
        g = ti.geometry.ray_ellipsoid(o, d, v(1.0, 2.0, 3.0), lo, hi)
        h = ti.geometry.ray_capsule(o, d, 1.0, 0.0, lo, hi)
        box = ti.geometry.ray_aabb_interval(o, d, v(-1.0), v(1.0), lo, hi)
        for j in ti.static(range(6)):
            hit = [a, b, c, f, g, h][j]
            out[j, 0], out[j, 1] = ti.cast(hit.valid, ti.f32), hit.t
            for k in ti.static(range(3)):
                out[j, 2 + k] = hit.normal[k]
        out[6, 0] = ti.cast(box.valid, ti.f32)
        out[6, 1], out[6, 2] = box.t_min, box.t_max

    y = np.empty((7, 5), np.float32)
    for x, dx, lo, hi, t, n in [
        (0, 4, 0.25, 0.25, 0.25, 1),
        (-3, 2, 0, 1, 1, -1),
        (-3, 2, 1.5, 2, 2, 1),
        (3, 2, -2, -1, -2, -1),
        (-3, -2, -1, -1, -1, -1),
    ]:
        ray(v(x, 0, 0), v(dx, 0, 0), lo, hi, y)
        np.testing.assert_allclose(y[:6], np.tile([1, t, n, 0, 0], (6, 1)), atol=1e-6)
        assert y[6, 0] == 1 and y[6, 1] <= t <= y[6, 2]
    for x, dx, lo, hi, solid in [(0, 1, 0, 0.5, 1), (0, 0, 0, 5, 0), (-3, 1, 0, 1, 0), (-3, 1, 4, 2, 0)]:
        ray(v(x, 0, 0), v(dx, 0, 0), lo, hi, y)
        assert y[6, 0] == solid and not y[:6, 0].any() and np.isposinf(y[:6, 1]).all()
    ray(v(0), v(0, 0, -2), 0, 2, y)
    np.testing.assert_allclose(y[:6, 1], [0.5, 0.5, 1, 0.5, 1.5, 0.5])
    np.testing.assert_allclose(y[:6, 4], -1.0)
    ray(v(-2, 1, 0), v(2, 0, 0), 0, 2, y)
    np.testing.assert_allclose(y[[1, 2, 3, 5], 1:], np.tile([1, 0, 1, 0], (4, 1)))
    ray(v(1, 0, 0), v(0, 0, 2), 0.25, 0.25, y)
    np.testing.assert_allclose(y[[0, 2, 3], 1:], np.tile([0.25, 1, 0, 0], (3, 1)))
    ray(v(-2, 0, 1), v(1, 0, 0), 0, 3, y)
    np.testing.assert_allclose(y[[2, 3], 1], 1.0)
    ray(v(0), v(1, 2, 0), 0, 1, y)
    np.testing.assert_allclose(y[4, 2:], [2 / np.sqrt(5), 1 / np.sqrt(5), 0], atol=1e-6)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_prepared_slabs():
    @ti.kernel
    def interval(o: ti.math.vec3, d: ti.math.vec3, hi: ti.math.vec3,
                 t0: ti.f32, t1: ti.f32) -> ti.math.vec3:
        parallel = ti.abs(d) < 1e-8
        inv = 1.0 / ti.select(parallel, 1.0, d)
        hit = ti.geometry.ray_aabb_interval_inv(o, inv, parallel, ti.math.vec3(-1.), hi, t0, t1)
        return ti.Vector([ti.cast(hit.valid, ti.f32), hit.t_min, hit.t_max])

    v = ti.math.vec3
    for x, dx, y, t0, t1, near, far in [
        (-3., 2., 1., 0., 9., 1., 2.),
        (3., -2., -1., 0., 1.5, 1., 1.5),
        (0., 1., 0., -3., 3., -1., 1.),
        (-3., 2., 0., 0., 1., 1., 1.),
        (1., 0., -1., -3., 3., -3., 3.),
    ]:
        a = interval(v(x, y, 0.), v(dx, -0., 1e-9), v(1.), t0, t1)
        np.testing.assert_array_equal(a, [1., near, far])
    for o, hi, t0, t1 in [
        (v(-3., 2., 0.), v(1.), 0., 10.),
        (v(0.), v(1., -2., 1.), 0., 10.),
        (v(0.), v(1.), 1., 0.),
        (v(-3., 0., 0.), v(1.), 0., .99999994),
    ]:
        assert interval(o, v(2., 0., 0.), hi, t0, t1)[0] == 0
