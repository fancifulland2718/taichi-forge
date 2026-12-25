"""Centered statistics and the joint transpose on masked trilinear face rows."""

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.features.staggered_trilinear import (
    MISSING,
    VALUE,
    ZERO,
    face,
    sample_face,
    scatter_face,
    transfer,
)
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda, ti.vulkan]


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_centered_unit_cell():
    xyz = np.moveaxis(np.indices((2, 2, 2)), 0, -1)
    slope = np.array([2, -1, 3])
    field = 101325 + xyz @ slope
    state = np.full(field.shape, VALUE, np.int32)
    state[1, 1, 1] = MISSING
    args = ([[0.5] * 3], [0] * 3, [1] * 3, state, field, [2])
    plain = transfer(*args)
    assert plain.first_moment is plain.second_moment is None
    r = transfer(*args, moment_loads=[[0, 0, 0]])
    for name in ("value", "gradient", "offset", "edge_count", "slope", "scatter", "zero_load"):
        np.testing.assert_array_equal(getattr(r, name), getattr(plain, name))
    assert r.mass[0] == 7 / 8
    np.testing.assert_allclose(r.offset, -1 / 14, atol=1e-7)
    expected = (14 * np.eye(3) - 2) / 49
    np.testing.assert_allclose(r.second_moment[0], expected, atol=1e-7)
    np.testing.assert_allclose(r.first_moment[0], expected @ slope, atol=2e-7)

    # Four affinely independent corners can have no usable axial pairs.
    state[:] = xyz.sum(-1) % 2 == 0
    r = transfer(*args, moment_loads=[[1, 2, -1]])
    assert not r.edge_count.any() and r.span[0] == 3
    np.testing.assert_array_equal(r.second_moment[0], np.eye(3) / 4)
    np.testing.assert_array_equal(r.first_moment[0], slope / 4)
    state.fill(MISSING)
    empty = transfer(*args, moment_loads=[[1, 2, -1]])
    assert not empty.supported.any() and not empty.first_moment.any() and not empty.second_moment.any()
    assert not empty.scatter.any() and not empty.zero_load.any()
    with pytest.raises(ValueError, match="first-moment load"):
        transfer(*args, moment_loads=[[1, 2]])


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_wall_to_interior_moments():
    for axis in range(3):
        first, h, ijk, p = face(axis)
        lower = p - 3.25 * h
        t = (axis + 1) % 3
        # Enter the sample hull from either strip. The missing variance
        # becomes small and positive before reaching the mid-cell maximum.
        eps = 2.0**-14
        x = np.array([0.2, 0.5, 0.5 + eps, 0.5 + 1 / 64, 1, 7.5 - eps, 7.5, 7.8])
        points = np.tile(p, (len(x), 1))
        points[:, t] = lower[t] + x * h[t]
        state = np.full(ijk.shape[:3], VALUE, np.int32)
        xyz = first + ijk * h
        for bias, slope in ((101325, np.zeros(3)), (1, np.array([2, -1, 3]))):
            field = bias + xyz @ slope
            r = transfer(
                points,
                first,
                h,
                state,
                field,
                np.zeros(len(x)),
                moment_loads=np.eye(3)[t] * np.ones_like(points),
                domain=(lower, lower + 8 * h),
                closed=(True, False),
            )
            assert r.supported.all()
            missing = [0, 1, 6, 7]
            assert not r.second_moment[missing, t, :].any()
            assert not r.second_moment[missing, :, t].any()
            assert not r.first_moment[missing, t].any()
            variance = r.second_moment[:, t, t] / h[t] ** 2
            f = np.array([0, 0, eps, 1 / 64, 0.5, 1 - eps, 1, 1])
            np.testing.assert_allclose(variance, f * (1 - f), rtol=1e-6, atol=0)
            assert 0 < variance[2] < variance[3] < variance[4]
            if not slope.any():
                assert not r.first_moment.any()
            else:
                np.testing.assert_allclose(r.first_moment, r.second_moment @ slope, atol=2e-7)
                # At the first knot a one-sided derivative can exist with
                # zero variance. A moment is not a coordinate derivative.
                assert r.gradient[1, t] == slope[t]


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_joint_transpose_with_masked_faces():
    rng = np.random.default_rng(17)
    for axis in range(3):
        first, h, ijk, p = face(axis)
        lower = p - 3.25 * h
        upper = lower + 8 * h
        xyz = first + ijk * h
        state = np.array([ZERO, VALUE, VALUE, MISSING, VALUE])[(ijk @ [1, 2, 3]) % 5]
        values = rng.normal(size=state.shape).astype("f")
        values[state != VALUE] = np.nan
        points = np.array([p, p, p + 0.13 * h, p - 0.15 * h, p, p, p], "f")
        t = (axis + 1) % 3
        points[4:, t] = lower[t] + np.array([0.2, 7.8, -0.2]) * h[t]
        a = rng.normal(size=len(points)).astype("f")
        b = rng.normal(size=points.shape).astype("f")
        r = transfer(points, first, h, state, values, a, moment_loads=b, domain=(lower, upper), closed=(True, False))
        assert r.supported[:-1].all() and not r.supported[-1]
        assert not r.first_moment[-1].any() and not r.second_moment[-1].any()
        assert r.zero_load.any()

        # Form dense rows over all stored positions, independent of local
        # corner order and of the two-layer calculation on the device.
        field = np.nan_to_num(values).astype(float)
        back = np.zeros_like(field)
        for i, q in enumerate(points[:-1].astype(float)):
            w = np.maximum(1 - np.abs((xyz - q) / h), 0).prod(-1) * (state != MISSING)
            alpha = w / w.sum()
            mean = np.vdot(alpha, field)
            center = alpha.ravel() @ xyz.reshape(-1, 3)
            d = xyz.reshape(-1, 3) - center
            weighted = d.T * alpha.ravel()
            np.testing.assert_allclose(r.value[i], mean, atol=5e-7)
            np.testing.assert_allclose(r.second_moment[i], weighted @ d, atol=2e-7)
            np.testing.assert_allclose(r.first_moment[i], weighted @ (field.ravel() - mean), atol=2e-7)
            back += alpha * (a[i] + (xyz - center) @ b[i])
        np.testing.assert_allclose(r.scatter, np.where(state == VALUE, back, 0), atol=7e-7)
        np.testing.assert_allclose(r.zero_load, np.where(state == ZERO, back, 0), atol=7e-7)
        work = np.vdot(a.astype(float), r.value) + np.vdot(b.astype(float), r.first_moment)
        np.testing.assert_allclose(work, np.vdot(field, r.scatter), atol=2e-6)


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_joint_device_row():
    # Truncating both tangents leaves just two faces separated by 0.25.
    shape = (9, 8, 8)
    state = ti.field(ti.i32, shape=shape)
    values = ti.field(ti.f32, shape=shape)
    scatter = ti.field(ti.f32, shape=shape)
    zero_load = ti.field(ti.f32, shape=shape)
    state.fill(MISSING)
    values.fill(np.nan)
    state[3, 0, 7], state[4, 0, 7] = VALUE, ZERO
    values[3, 0, 7] = 6

    @ti.kernel
    def apply() -> ti.math.vec4:
        row = sample_face(
            ti.math.vec3(0.875, 0.125, 7.75),
            ti.math.vec3(0, 0.25, 0.5),
            ti.math.vec3(0.25, 0.5, 1),
            ti.math.ivec3(1),
            ti.math.vec3(0),
            ti.math.vec3(2, 4, 8),
            ti.math.ivec2(1, 0),
            state,
            values,
            moments=True,
        )
        scatter_face(row, 2.0, scatter, zero_load, moment_load=ti.math.vec3(4, -1, 2))
        return ti.math.vec4(row.value, row.moments.first.x, row.moments.second[0, 0], row.gradient.x)

    np.testing.assert_array_equal(np.array(apply()), [3, -0.375, 1 / 64, -24])
    assert scatter[3, 0, 7] == 0.75 and zero_load[4, 0, 7] == 1.25
    state[4, 0, 7] = MISSING
    np.testing.assert_array_equal(np.array(apply()), [6, 0, 0, 0])
    assert scatter[3, 0, 7] == scatter.to_numpy().sum() == 2.75
    assert zero_load[4, 0, 7] == zero_load.to_numpy().sum() == 1.25
