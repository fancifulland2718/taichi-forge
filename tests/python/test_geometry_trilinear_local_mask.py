"""Per-query permissions on a shared staggered grid."""

from itertools import product

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.features.staggered_trilinear import MISSING, VALUE, ZERO, sample_face, scatter_face
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda, ti.vulkan]
SHAPE = (9, 8, 8)
FIRST = np.array([0, 0.25, 0.5], "f")
H = np.array([0.25, 0.5, 1], "f")


def _enumerate(p, allowed, last, state, grid, load, back):
    # All these points are strictly between knots. Build world-space
    # coefficients and derivatives independently from distances.
    u = (p.astype(float) - FIRST) / H
    base = np.floor(u).astype(int)
    weights = np.zeros(8)
    derivatives = np.zeros((8, 3))
    data = np.zeros(8)
    positions = []
    for slot, off in enumerate(product(range(2), repeat=3)):
        index = base + off
        positions.append(FIRST + index * H)
        if (allowed & (1 << slot)) == 0 or index[0] > last or (index < 0).any() or (index >= grid.shape).any():
            continue
        kind = state[tuple(index)]
        if kind == MISSING:
            continue
        if kind == VALUE:
            data[slot] = grid[tuple(index)]
        distance = index - u
        factors = 1 - np.abs(distance)
        weights[slot] = factors.prod()
        derivatives[slot] = np.sign(distance) * weights[slot] / (factors * H)

    mass = weights.sum()
    if mass == 0:
        return base, weights, 0.0, np.zeros(3), np.zeros(3)
    alpha = weights / mass
    mean = alpha @ data
    positions = np.asarray(positions)
    centered = positions - alpha @ positions
    first = (alpha * (data - mean)) @ centered
    gradient = (data - mean) @ derivatives / mass
    for slot, off in enumerate(product(range(2), repeat=3)):
        if alpha[slot] > 0:
            back[tuple(base + off)] += alpha[slot] * (load[0] + load[1:] @ centered[slot])
    return base, weights, mean, gradient, first


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_local_rows_and_transpose():
    # The first two points share all eight candidate faces. The third
    # selects nothing, the fourth selects only a missing corner, and the
    # last lies below the first Y sample inside the physical box.
    p = FIRST + H * np.array(
        [[3.25, 3.25, 3.75], [3.75, 3.25, 3.75], [3.25, 3.25, 3.75], [3.25, 3.25, 3.75], [3.25, -0.25, 3.75]], "f"
    )
    bits = np.array([255, 0b10110111, 0, 1 << 2, 255], np.int32)
    limit = np.array([3, 4, 4, 4, 4], np.int32)
    kinds = np.full(SHAPE, VALUE, np.int32)
    kinds[3, 3, 3], kinds[3, 4, 3], kinds[4, 4, 4] = ZERO, MISSING, ZERO
    x, y, z = np.indices(SHAPE)
    grid = (np.where(x < 4, 4, 100) + 2 * y - z).astype("f")
    grid[kinds != VALUE] = np.nan
    loads = np.random.default_rng(8).normal(size=(len(p), 4)).astype("f")

    state = ti.field(ti.i32, shape=SHAPE)
    values = ti.field(ti.f32, shape=SHAPE)
    state.from_numpy(kinds)
    values.from_numpy(grid)
    masks = ti.field(ti.i32, shape=len(p))
    last_x = ti.field(ti.i32, shape=len(p))

    @ti.func
    def allowed(i, base):
        end = last_x[i]
        return masks[i] & ti.select(end < base.x, 0, ti.select(end == base.x, 0x0F, 0xFF))

    @ti.kernel
    def apply(
        points: ti.types.ndarray(ti.math.vec3, 1),
        load: ti.types.ndarray(ti.math.vec4, 1),
        base: ti.types.ndarray(ti.math.ivec3, 1),
        weights: ti.types.ndarray(ti.types.vector(8, ti.f32), 1),
        samples: ti.types.ndarray(ti.math.vec4, 1),
        gradients: ti.types.ndarray(ti.math.vec3, 1),
        scatter: ti.types.ndarray(ti.f32, 3),
        fixed: ti.types.ndarray(ti.f32, 3),
        selector: ti.template(),
    ):
        for i in range(points.shape[0]):
            row = sample_face(
                points[i],
                ti.math.vec3(FIRST),
                ti.math.vec3(H),
                ti.math.ivec3(1),
                ti.math.vec3(0),
                ti.math.vec3(2, 4, 8),
                ti.math.ivec2(1, 0),
                state,
                values,
                moments=True,
                allow_corners=selector,
                query=i,
            )
            base[i], weights[i] = row.base, row.weights
            samples[i] = ti.math.vec4(row.value, row.moments.first)
            gradients[i] = row.gradient
            scatter_face(row, load[i].x, scatter, fixed, load[i].yzw)

    def check(selector=allowed):
        masks.from_numpy(bits)
        last_x.from_numpy(limit)
        bases = np.empty(p.shape, np.int32)
        weights = np.empty((len(p), 8), "f")
        samples, gradients = np.empty_like(loads), np.empty_like(p)
        scatter, fixed = np.zeros_like(grid), np.zeros_like(grid)
        apply(p, loads, bases, weights, samples, gradients, scatter, fixed, selector)
        back = np.zeros(SHAPE)
        for i in range(len(p)):
            base, w, mean, gradient, first = _enumerate(p[i], bits[i], limit[i], kinds, grid, loads[i], back)
            np.testing.assert_array_equal(bases[i], base)
            np.testing.assert_allclose(weights[i], w, atol=1e-7)
            np.testing.assert_allclose(samples[i], np.r_[mean, first], atol=1e-5)
            np.testing.assert_allclose(gradients[i], gradient, atol=5e-5)
        np.testing.assert_allclose(scatter, np.where(kinds == VALUE, back, 0), atol=5e-7)
        np.testing.assert_allclose(fixed, np.where(kinds == ZERO, back, 0), atol=5e-7)
        lhs = np.vdot(samples.astype(float), loads)
        rhs = np.vdot(np.nan_to_num(grid).astype(float), scatter)
        np.testing.assert_allclose(lhs, rhs, atol=3e-5)
        return weights, samples, gradients, scatter, fixed

    w, s, _, _, fixed = check()
    assert s[0, 0] < 12 and s[1, 0] > 50 and fixed.any()
    assert not w[0, 4:].any() and not w[2:4].any() and not s[2:4].any()
    # With only query 0 loaded, even a prescribed zero across the cut
    # must receive nothing. Other queries still sample the far layer.
    saved = loads.copy()
    loads[1:] = 0
    _, _, _, isolated, fixed = check()
    assert not isolated[4:].any() and not fixed[4:].any()
    loads[:] = saved

    limit[0] = 4
    assert check()[1][0, 0] > s[0, 0]
    p[0, 0] += H[0]
    assert not check()[0][0, 4:].any()

    # All bits set must recover the original unfiltered row, including
    # global missing faces, prescribed zeros and out-of-bounds corners.
    limit.fill(8)
    bits.fill(255)
    w, s, g, scatter, fixed = check()
    # Hold storage and kernel layout fixed when comparing specializations.
    old_w, old_s, old_g, old_scatter, old_fixed = check(None)
    np.testing.assert_array_equal(w, old_w)
    np.testing.assert_array_equal(s, old_s)
    np.testing.assert_array_equal(g, old_g)
    np.testing.assert_allclose(scatter, old_scatter, atol=5e-7)
    np.testing.assert_allclose(fixed, old_fixed, atol=5e-7)


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_local_knot_neighbors():
    state = ti.field(ti.i32, shape=SHAPE)
    values = ti.field(ti.f32, shape=SHAPE)
    state.fill(VALUE)
    values.fill(np.nan)
    for x in (2, 3, 4):
        values[x, 3, 3] = x * x
    scatter = ti.field(ti.f32, shape=SHAPE)
    fixed = ti.field(ti.f32, shape=SHAPE)

    @ti.func
    def allowed(include_neighbor, base):
        # At X=3 the queried face has slot 0 on the right, 4 on the left.
        return ti.select(include_neighbor, 0x11, ti.select(base.x == 3, 0x01, 0x10))

    @ti.kernel
    def query(side: ti.i32, both: ti.i32) -> ti.math.vec4:
        row = sample_face(
            ti.math.vec3(0.75, 1.75, 3.5),
            ti.math.vec3(FIRST),
            ti.math.vec3(H),
            ti.math.ivec3(side, 1, 1),
            ti.math.vec3(0),
            ti.math.vec3(2, 4, 8),
            ti.math.ivec2(1, 0),
            state,
            values,
            allow_corners=allowed,
            query=both,
        )
        scatter_face(row, 1.0, scatter, fixed)
        return ti.math.vec4(row.mass, row.value, row.gradient.x, row.edge_count.x)

    for side, diff in ((1, 7), (-1, 5)):
        np.testing.assert_array_equal(np.array(query(side, 1)), [1, 9, diff / H[0], 0])
        np.testing.assert_array_equal(np.array(query(side, 0)), [1, 9, 0, 0])
    # Globally valid but locally blocked payloads must not enter the row.
    values[2, 3, 3] = values[4, 3, 3] = np.nan
    for side in (-1, 1):
        np.testing.assert_array_equal(np.array(query(side, 0)), [1, 9, 0, 0])
    assert scatter[3, 3, 3] == scatter.to_numpy().sum() == 6
    assert not fixed.to_numpy().any()
