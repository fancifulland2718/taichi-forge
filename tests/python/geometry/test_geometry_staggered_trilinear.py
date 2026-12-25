"""Compare masked face transfers with whole-grid tensor products and strict interpolation."""

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.features.staggered_trilinear import MISSING, VALUE, ZERO, face, transfer
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda, ti.vulkan]


def _basis(xyz, q, h, state):
    return np.maximum(1 - np.abs((xyz - q) / h), 0).prod(-1) * (state != MISSING)


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_trilinear_face_support():
    for a in range(3):
        first, h, ijk, p = face(a)
        xyz = first + ijk * h
        base = np.full(3, 2)
        base[a] = 3
        full = np.ones(xyz.shape[:3], np.int32)
        layer = ijk[..., a] == base[a]
        rotation = np.cross([1, 2, 3], np.eye(3))[:, a]
        affine = np.array([[2, -1, 3], [1, 4, -2], [-3, 2, 1]])[a]
        # The four alternating corners span space but share no edges.
        for mask, mass, rank, count in (
            (full, 1, 3, [4, 4, 4]),
            ((ijk != base + 1).any(-1), 55 / 64, 3, [3, 3, 3]),
            (layer, 0.75, 2, (np.arange(3) != a) * 2),
            ((ijk - base).sum(-1) % 2 == 0, 9 / 16, 3, [0, 0, 0]),
            (0 * full, 0, 0, [0, 0, 0]),
        ):
            for slope in (np.zeros(3), rotation, affine):
                field = 1 + xyz @ slope
                r = transfer([p], first, h, mask, np.where(mask, field, np.nan), [1])
                np.testing.assert_array_equal(r.base[0], base)
                assert r.covered[0] and r.supported[0] == (mass > 0)
                assert r.span[0] == rank and r.mass[0] == mass
                np.testing.assert_array_equal(r.edge_count[0], count)
                paired = np.asarray(count) > 0
                np.testing.assert_array_equal(r.edge_mass[0] > 0, paired)
                np.testing.assert_allclose(r.slope[0], paired * slope, atol=1e-6)
                if not mass:
                    assert np.isnan(r.center).all() and not r.scatter.any()
                    assert not r.value.any() and not r.gradient.any()
                    continue
                w = _basis(xyz, p, h, mask)
                center = w.ravel() @ xyz.reshape(-1, 3) / mass
                np.testing.assert_allclose(r.center[0], center)
                np.testing.assert_allclose(r.value[0], 1 + center @ slope, atol=1e-6)
                np.testing.assert_allclose(r.scatter, w / mass, atol=1e-7)
                if mass == 1:
                    np.testing.assert_array_equal(r.center[0], p)
                    np.testing.assert_array_equal(r.gradient[0], slope)
                if mass == 55 / 64 and slope is affine:
                    assert np.linalg.norm(r.gradient[0] - r.slope[0]) > 0.1


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_trilinear_fixed_mask_derivative_and_adjoint():
    rng = np.random.default_rng(5)
    for a in range(3):
        first, h, ijk, p = face(a)
        xyz = first + ijk * h
        state = np.array([ZERO, VALUE, VALUE, MISSING, VALUE])[(ijk @ [1, 2, 3]) % 5]
        data = rng.normal(size=state.shape).astype("f")
        data[state != VALUE] = np.nan
        field = np.nan_to_num(data).astype(float)
        points = np.array([p, p, p + h / 8, p - h / 8, p + 0.625 * h], "f")
        loads = rng.normal(size=len(points)).astype("f")
        r = transfer(points, first, h, state, data, loads)
        assert r.supported.all() and r.zero_load.any()
        assert not r.scatter[state != VALUE].any() and not r.zero_load[state != ZERO].any()

        def sample(q):
            w = _basis(xyz, q, h, state)
            return np.vdot(field, w) / w.sum()

        back = np.zeros_like(field)
        for i, q in enumerate(points.astype(float)):
            w = _basis(xyz, q, h, state)
            back += loads[i] * w / w.sum()
            np.testing.assert_allclose(r.value[i], sample(q), atol=3e-7)
            for axis, step in enumerate(np.diag(h.astype(float) / 16384)):
                derivative = (sample(q + step) - sample(q - step)) / (2 * step[axis])
                np.testing.assert_allclose(r.gradient[i, axis], derivative, atol=3e-6)
                # Every contributing edge has both endpoints in the same row.
                planes = np.moveaxis(w, axis, 0)
                left, right = planes[:-1], planes[1:]
                t = np.where((left > 0) & (right > 0), left + right, 0)
                np.testing.assert_allclose(r.edge_mass[i, axis], t.sum(), atol=1e-7)
                if t.any():
                    diff = np.diff(np.moveaxis(field, axis, 0), axis=0)
                    np.testing.assert_allclose(r.slope[i, axis], np.vdot(diff, t) / (t.sum() * h[axis]), atol=2e-6)
        np.testing.assert_allclose(r.scatter + r.zero_load, back, atol=3e-7)
        np.testing.assert_allclose(np.vdot(r.value.astype(float), loads), np.vdot(field, r.scatter), atol=1e-6)

    # Non-dyadic fractions can leave a large false derivative when a common
    # offset is included in the weighted sum before the quotient rule.
    first, h, ijk, p = face(0)
    mask = (ijk @ [1, 2, 3]) % 5 != 1
    points = p + np.random.default_rng(45).uniform(-0.2, 0.2, (64, 3)) * h
    r = transfer(points, first, h, mask, np.full(mask.shape, 101325, "f"), np.ones(64))
    assert r.supported.all() and (r.value == 101325).all()
    assert not r.gradient.any() and not r.slope.any()


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_trilinear_knots_and_updates():
    @ti.kernel
    def strict(
        x: ti.math.vec3, first: ti.math.vec3, h: ti.math.vec3, side: ti.math.ivec3, grid: ti.types.ndarray(ti.f32, 3)
    ) -> ti.math.vec4:
        st = ti.geometry.grid_stencil(x, first, h, ti.math.ivec3(grid.shape), side)
        s = ti.geometry.sample_grid(grid, st, gradient=True)
        return ti.math.vec4(s.value, s.gradient)

    for a in range(3):
        first, h, ijk, p = face(a)
        field = (ijk[..., a] ** 2).astype("f")
        state = np.full(field.shape, VALUE, np.int32)
        points = p[None].copy()

        def apply(side=(1, 1, 1)):
            return transfer(points, first, h, state, field, [2], side=side)

        for knot, sign, diff in ((0, -1, 1), (3, 1, 7), (3, -1, 5), (8, 1, 15)):
            points[0, a] = first[a] + knot * h[a]
            side = [sign] * 3
            r = apply(side)
            expected = np.array(strict(points[0], first, h, side, field))
            np.testing.assert_array_equal(np.r_[r.value, r.gradient[0]], expected)
            assert r.gradient[0, a] == diff / h[a]
            assert r.edge_count[0, a] == r.edge_mass[0, a] == r.slope[0, a] == 0

        points[0] = first + 3 * h
        state[3, 3, 3] = ZERO
        field[3, 3, 3] = np.nan
        zero = apply()
        assert zero.mass[0] == 1 and zero.value[0] == 0 and zero.span[0] == 0
        assert not zero.scatter.any() and zero.zero_load[3, 3, 3] == 2
        assert not zero.edge_count.any() and zero.gradient[0, a] == 16 / h[a]
        state[3, 3, 3] = MISSING
        empty = apply()
        assert empty.covered[0] and not empty.supported[0] and not empty.zero_load.any()
        points[0] += h / 4
        partial = apply()
        assert partial.mass[0] == 1 - 0.75**3
        state[3, 3, 3] = VALUE
        with pytest.raises(ValueError, match="nonfinite transfer"):
            apply()
        field[3, 3, 3] = 9
        assert apply().mass[0] == 1
        points[0, a] = first[a] - h[a] / 4
        outside = apply()
        assert not outside.covered[0] and not outside.supported[0] and not outside.scatter.any()
        points[0, a] = np.nan
        with pytest.raises(ValueError, match="invalid trilinear stencil"):
            apply()
