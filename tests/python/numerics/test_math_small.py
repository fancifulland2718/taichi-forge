import numpy as np
import taichi_forge as ti
from taichi_forge.linalg import small

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_determinant_increment():
    @ti.kernel
    def run(a: ti.types.matrix(3, 3, ti.f32), h: ti.types.matrix(3, 3, ti.f32)) -> ti.types.vector(2, ti.f32):
        inc = small.det_increment(a, h)
        return ti.Vector([inc.delta, inc.remainder])

    eps = 2.0**-14
    tiny = np.diag([eps, -eps, 0.0])
    np.testing.assert_array_equal(run(np.eye(3), tiny), [-eps**2, -eps**2])
    rng = np.random.default_rng(311)
    for a in (np.zeros((3, 3)), np.diag([1, 2, 0]), np.diag([-1, 2, 3]), rng.normal(size=(3, 3))):
        h = rng.normal(size=(3, 3))
        delta = np.linalg.det(a + h) - np.linalg.det(a)
        linear = sum(np.linalg.det(np.stack([h[j] if i == j else a[j] for j in range(3)])) for i in range(3))
        np.testing.assert_allclose(run(a, h), [delta, delta - linear], rtol=2e-6, atol=2e-6)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_spectral_and_directional():
    @ti.kernel
    def run(
        x: ti.types.ndarray(ti.f32, 2),
        dx: ti.types.ndarray(ti.f32, 2),
        out: ti.types.ndarray(ti.f32, 3),
    ):
        a = ti.Matrix(
            [[x[i, j] for j in ti.static(range(3))] for i in ti.static(range(3))]
        )
        h = ti.Matrix(
            [[dx[i, j] for j in ti.static(range(3))] for i in ti.static(range(3))]
        )
        u, s, v = small.signed_svd(a)
        c = small.cofactor(a)
        t = small.cofactor_jvp(a, h)
        for i, j in ti.static(ti.ndrange(3, 3)):
            out[0, i, j], out[1, i, j], out[2, i, j] = u[i, j], s[i, j], v[i, j]
            out[3, i, j], out[4, i, j] = c[i, j], t[i, j]
        out[5, 0, 0] = small.det_jvp(a, h)

    rng = np.random.default_rng(1702)
    h = rng.normal(size=(3, 3)).astype("f")
    out = np.empty((6, 3, 3), "f")
    for x in [
        np.diag([2, 3, 0]),
        np.diag([-1, 2, 3]),
        np.eye(3),
        rng.normal(size=(3, 3)),
    ]:
        a = x.astype("f")
        run(a, h, out)
        u, s, v, c, t, d = out
        assert np.linalg.det(u) > 0.999 and np.linalg.det(v) > 0.999
        np.testing.assert_allclose(u @ s @ v.T, a, atol=1e-5)
        if np.linalg.det(a) < 0:
            assert s[2, 2] < 0

        def ref(m):
            return np.stack(
                [np.cross(m[:, (i + 1) % 3], m[:, (i + 2) % 3]) for i in range(3)], 1
            )

        e = 1.0e-5
        p = a.astype(float) + e * h.astype(float)
        m = a.astype(float) - e * h.astype(float)
        np.testing.assert_allclose(c, ref(a), atol=1e-6)
        np.testing.assert_allclose(t, (ref(p) - ref(m)) / (2 * e), atol=2e-6)
        np.testing.assert_allclose(
            d[0, 0], (np.linalg.det(p) - np.linalg.det(m)) / (2 * e), atol=2e-6
        )


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_integer_rhs_keeps_factor_precision():
    @ti.kernel
    def solve(a: ti.f32, d: ti.f32, b: ti.math.ivec2, chol: ti.template()) -> ti.math.vec4:
        f = small.factor(ti.Matrix([[a, 0.0], [0.0, d]]), cholesky=chol)
        x, ok = small.solve(f, b)
        return ti.math.vec4(x[0], x[1], ti.cast(ok, ti.i32), f.failure)

    for chol in (True, False):
        for diagonal, b in [((4, 16), [1, 1]), ((2, 2), [2, 2])]:
            x = solve(*diagonal, b, chol).to_numpy()
            np.testing.assert_array_equal(x[2:], [1, -1])
            np.testing.assert_allclose(diagonal * x[:2], b, rtol=1e-6)
        np.testing.assert_array_equal(solve(4, 0, [1, 1], chol).to_numpy(), [0, 0, 0, 1])


@test_utils.test(arch=ARCHS, fast_math=False)
def test_scaled_factor():
    @ti.kernel
    def run(
        n: ti.template(),
        spd: ti.template(),
        m: ti.types.ndarray(ti.f32, 2),
        out: ti.types.ndarray(ti.f32, 2),
    ) -> ti.i32:
        a = ti.Matrix(
            [[m[i, j] for j in ti.static(range(n))] for i in ti.static(range(n))]
        )
        f = small.factor(a, 1.0e-6, spd)
        for k in range(2):
            b = ti.Vector([ti.cast(i + 1 + k, ti.f32) for i in ti.static(range(n))])
            x, ok = small.solve(f, b)
            for j in ti.static(range(n)):
                out[k, j] = x[j]
        return f.failure

    for n in [3, 6]:
        out = np.empty((2, n), "f")
        x = np.arange(n * n).reshape(n, n) / (n * n)
        a = (x @ x.T + np.eye(n)).astype("f")
        a[0] *= 1e-2
        a[:, 0] *= 1e-2
        assert run(n, True, a, out) == -1
        np.testing.assert_allclose(
            out,
            np.linalg.solve(a.astype(float), np.arange(1, n + 1)[:, None] + [0, 1]).T,
            rtol=1e-4,
            atol=2e-5,
        )
        a[0, 0] *= -1
        assert run(n, True, a, out) == 0
        np.testing.assert_array_equal(out, 0)
        assert run(n, False, a, out) == -1
        np.testing.assert_allclose(
            out,
            np.linalg.solve(a.astype(float), np.arange(1, n + 1)[:, None] + [0, 1]).T,
            rtol=1e-4,
            atol=2e-5,
        )


@test_utils.test(arch=ARCHS, fast_math=False)
def test_increments():
    @ti.kernel
    def run(h: ti.f32) -> ti.math.vec4:
        inc = ti.math.stable.smooth_increment(
            ti.math.vec3(1, 0, 0), ti.math.vec3(0, h, 0), 0.0
        )
        return ti.math.vec4(
            inc.delta,
            inc.remainder,
            ti.math.stable.positive_square_remainder(1.0, h),
            ti.math.stable.positive_square_remainder(1.0, -2.0),
        )

    np.testing.assert_allclose(run(1e-4).to_numpy(), [5e-9, 5e-9, 1e-8, 3.0], rtol=2e-6)


@test_utils.test(arch=[ti.cpu, ti.cuda], fast_math=False)
def test_gram_residual():
    @ti.kernel
    def run(a: ti.math.mat3) -> ti.math.mat3:
        return small.gram_residual(a)

    for a in [np.eye(3), np.diag([1, -2, 0]), [[1, 0, 0], [2**-14, 1, 0], [0, 0, 1]]]:
        x = np.asarray(a, dtype=np.float32).astype(np.float64)
        np.testing.assert_array_equal(run(x).to_numpy(), x.T @ x - np.eye(3))


@test_utils.test(arch=ARCHS, fast_math=False)
def test_radial_increment():
    @ti.kernel
    def run(x: ti.f32, h: ti.f32, e: ti.f32) -> ti.math.vec4:
        norm, inc = ti.math.stable.smooth_increment_with_norm(
            ti.math.vec2(x, 0), ti.math.vec2(h, 0), e
        )
        return ti.math.vec4(norm, inc.delta, inc.remainder, ti.cast(inc.differentiable != 0, ti.i32))

    np.testing.assert_array_equal(run(0, 0, 0).to_numpy(), [0, 0, 0, 0])
    np.testing.assert_array_equal(run(0, 2, 0).to_numpy(), [0, 2, 0, 0])
    np.testing.assert_allclose(run(1, -3, 0).to_numpy(), [1, 1, 4, 1], rtol=2e-6)
    e = 2.0**-15
    # For collinear 1 -> 2, the remainder is e^2/4 + O(e^4).
    np.testing.assert_allclose(run(1, 1, e).to_numpy(), [1, 1, e**2 / 4, 1], rtol=2e-6)
