"""Unclipped support, physical weight derivatives and caller-owned boundaries."""

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.geometry._core.capabilities import has_f64
from taichi_forge.geometry._queries.grid import quadratic_node, quadratic_stencil
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda, ti.vulkan]


@ti.kernel
def _evaluate(
    points: ti.types.ndarray(ti.math.vec3, 1),
    first: ti.math.vec3,
    spacing: ti.math.vec3,
    shape: ti.math.ivec3,
    flags: ti.types.ndarray(ti.i32, 2),
    data: ti.types.ndarray(ti.f32, 3),
):
    for i in range(points.shape[0]):
        st = quadratic_stencil(points[i], first, spacing, shape)
        flags[i, 0] = ti.cast(st.valid, ti.i32)
        flags[i, 1] = ti.cast(st.complete, ti.i32)
        for j, k, l in ti.ndrange(3, 3, 3):
            node = quadratic_node(st, ti.math.ivec3(j, k, l))
            slot = 9 * j + 3 * k + l
            for a in ti.static(range(3)):
                data[i, slot, a] = ti.cast(node.index[a], ti.f32)
                data[i, slot, 5 + a] = node.gradient[a]
            data[i, slot, 3] = ti.cast(node.in_bounds, ti.f32)
            data[i, slot, 4] = node.weight


def _support(points, first, spacing, shape):
    if not has_f64():
        pytest.skip("quadratic stencil localization requires native f64")
    flags = np.empty((len(points), 2), np.int32)
    data = np.empty((len(points), 27, 8), np.float32)
    _evaluate(points, first, spacing, shape, flags, data)
    assert np.isfinite(data).all()
    return flags, data[:, :, :3], data[:, :, 3].astype(bool), data[:, :, 4], data[:, :, 5:]


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_quadratic_grid_moments():
    shape = np.array([8, 9, 10])
    first = np.array([-1.25, 0.14, -3.0], "f")
    h = np.array([0.4, 0.25, 0.75], "f")
    xyz = np.random.default_rng(37).uniform(1, shape - 2, (64, 3)).astype("f")
    p = first + xyz * h
    flags, index, inside, w, grad = _support(p, first, h, shape)
    assert flags.all() and inside.all()

    # Reference coordinates use the positions as stored, including rounding.
    u = (p.astype(float) - first) / h
    delta = index - u[:, None, :]
    np.testing.assert_allclose(w.sum(1), 1, atol=3e-7)
    np.testing.assert_allclose(np.einsum("ij,ija->ia", w, delta), 0, atol=2e-7)
    second = np.einsum("ij,ija,ijb->iab", w, delta, delta)
    np.testing.assert_allclose(second, np.broadcast_to(np.eye(3) / 4, second.shape), atol=2e-7)
    np.testing.assert_allclose(grad.sum(1), 0, atol=1e-6)
    jacobian = np.einsum("ija,ijb->iab", delta * h, grad)
    np.testing.assert_allclose(jacobian, np.broadcast_to(np.eye(3), jacobian.shape), atol=5e-7)


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_quadratic_grid_boundaries():
    shape = np.array([8, 9, 10])
    h = np.array([1, 0.5, 2], "f")
    halves = np.array([-0.5, 0.5, 6.5, 7.5], "f")
    x = np.concatenate(([0.2, -0.2, -2, 9], halves, np.nextafter(halves, -np.inf), np.nextafter(halves, np.inf)))
    points = np.array([[a, 1.25, 4.25] for a in x], "f")
    flags, index, inside, w, grad = _support(points, np.zeros(3, "f"), h, shape)
    u = points.astype(float) / h
    offsets = np.indices((3, 3, 3)).reshape(3, -1).T
    expected = np.floor(u - 0.5)[:, None, :] + offsets
    np.testing.assert_array_equal(index, expected)
    np.testing.assert_array_equal(inside, ((expected >= 0) & (expected < shape)).all(2))
    assert flags[:, 0].all()
    np.testing.assert_array_equal(flags[:, 1], inside.all(1))

    # Evaluate the centered basis by distance, independent of the local slot.
    d = expected - u[:, None, :]
    r = np.abs(d)
    b = np.where(r <= 0.5, 0.75 - d * d, 0.5 * (1.5 - r) ** 2)
    db = np.where(r <= 0.5, 2 * d, np.sign(d) * (1.5 - r)) / h
    np.testing.assert_allclose(w, b.prod(2), rtol=5e-7)
    np.testing.assert_allclose(grad, db * np.roll(b, 1, 2) * np.roll(b, 2, 2), rtol=5e-7)

    # Removing the x=-1 plane loses mass and shifts the normalized centroid.
    # Supplying the linear ghost values instead reproduces the query.
    keep = inside[0]
    np.testing.assert_allclose(w[0, ~keep].sum(), 0.045, atol=1e-7)
    truncated = w[0, keep] @ index[0, keep, 0]
    np.testing.assert_allclose(truncated / w[0, keep].sum(), 0.245 / 0.955, atol=1e-7)
    np.testing.assert_allclose(w[0] @ index[0, :, 0], 0.2, atol=1e-7)


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_quadratic_grid_stored_half_step():
    # A rounded f32 quotient would choose the next support and drop the
    # low derivative. The stored position lies just below the half step.
    first = np.full(3, -1.25, "f")
    h = np.full(3, 0.4, "f")
    p = first + np.float32(3.5) * h
    assert ((p - first) / h == 3.5).all()
    assert ((p.astype(float) - first) / h < 3.5).all()
    flags, index, _, w, grad = _support(p[None, :], first, h, [8] * 3)
    assert flags.all()
    np.testing.assert_array_equal(index[0, 0], [2, 2, 2])
    assert w[0, 4] > 0 and grad[0, 4, 0] < 0

    # Even an f64 quotient can lose a tiny point or origin. At the
    # half step the outer slots switch sides, including the storage mask.
    eps = 2.0**-60
    h = np.ones(3, "f")
    first = np.array([-0.5, -1.5, 0.5], "f")
    points = np.array([[-eps, 0, 0], [0, 0, 0], [eps, 0, 0]], "f")
    flags, index, inside, _, grad = _support(points, first, h, [8] * 3)
    np.testing.assert_array_equal(index[:, 0, 0], [-1, 0, 0])
    assert flags[:, 0].all()
    np.testing.assert_array_equal(inside[:, 4], [False, True, True])
    np.testing.assert_allclose(grad[[0, 2], [4, 22], 0], [-eps / 4, eps / 4], rtol=1e-6)

    points = np.full((1, 3), 0.5, "f")
    _, index, _, _, _ = _support(points, [eps, 0, -eps], h, [8] * 3)
    np.testing.assert_array_equal(index[0, 0], [-1, 0, 0])


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_quadratic_grid_rejects_invalid_inputs():
    zero, one = np.zeros(3, "f"), np.ones(3, "f")
    shape = [8] * 3
    bad = [[0, x, 0] for x in (np.nan, np.inf, -np.inf, 1e30, -1e30)]
    for points, first, h, counts in [
        (bad, zero, one, shape),
        ([zero], [0, np.inf, 0], one, shape),
        ([zero], zero, one, [8, 0, 8]),
        ([zero], zero, one, [8, 8, 2**24 + 1]),
        ([[2**26, 0, 0]], [2**26, 0, 0], one, shape),
        *[([zero], zero, [1, 1, a], shape) for a in (0, -1, np.nan, np.inf, 1e38)],
    ]:
        flags, _, inside, w, grad = _support(np.array(points, "f"), first, h, counts)
        assert not (flags.any() or inside.any() or w.any() or grad.any())


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_quadratic_grid_masked_transfer():
    if not has_f64():
        pytest.skip("quadratic stencil localization requires native f64")

    @ti.kernel
    def transfer(
        p: ti.types.ndarray(ti.math.vec3, 1),
        field: ti.types.ndarray(ti.f32, 3),
        mask: ti.types.ndarray(ti.i32, 3),
        dual: ti.types.ndarray(ti.math.vec4, 1),
        covered: ti.types.ndarray(ti.i32, 2),
        gathered: ti.types.ndarray(ti.math.vec4, 1),
        scattered: ti.types.ndarray(ti.f32, 3),
    ):
        for i in range(p.shape[0]):
            first, h, shape = ti.math.vec3(0), ti.math.vec3(1, 0.5, 2), ti.math.ivec3(field.shape)
            linear = ti.geometry.grid_stencil(p[i], first, h, shape)
            st = quadratic_stencil(p[i], first, h, shape)
            covered[i, 0] = ti.cast(linear.covered, ti.i32)
            covered[i, 1] = ti.cast(st.complete, ti.i32)
            result = ti.math.vec4(0)
            if st.valid:
                for off in ti.grouped(ti.ndrange(3, 3, 3)):
                    node = quadratic_node(st, off)
                    if node.in_bounds:
                        if mask[node.index] != 0:
                            row = ti.math.vec4(node.weight, node.gradient)
                            result += row * field[node.index]
                            scattered[node.index] += row.dot(dual[i])
            gathered[i] = result

    rng = np.random.default_rng(42)
    field = rng.normal(size=(8, 8, 8)).astype("f")
    mask = np.ones(field.shape, np.int32)
    mask[2, 2, 2] = 0
    field[2, 2, 2] = np.nan
    points = np.array([[2, 1, 4], [2.25, 1.1, 4.5], [0.2, 1, 4], [7, 3.5, 14], [-2, 1, 4]], "f")
    dual = rng.normal(size=(len(points), 4)).astype("f")
    gathered = np.empty_like(dual)
    scattered = np.zeros_like(field)
    covered = np.empty((len(points), 2), np.int32)
    transfer(points, field, mask, dual, covered, gathered, scattered)
    # The closed sample hull can contain a query missing spline neighbors.
    np.testing.assert_array_equal(covered, [[1, 1], [1, 1], [1, 0], [1, 0], [0, 0]])
    assert np.isfinite(gathered).all() and scattered[2, 2, 2] == 0
    assert np.linalg.norm(gathered[:-1]) > 0 and not gathered[-1].any()
    lhs = (dual.astype(float) * gathered).sum()
    rhs = (np.nan_to_num(field).astype(float) * scattered).sum()
    np.testing.assert_allclose(lhs, rhs, atol=2e-6)
