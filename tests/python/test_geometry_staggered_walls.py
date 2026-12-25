"""Signed half-cell rows, physical admission and the value transpose."""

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
LOWER = np.array([-1.25, 0.5, -2], "f")


def _basis(xyz, point, h, state):
    # Independent tensor product over all stored samples. No query clamping
    # or indices from the transfer. Admission is tested separately.
    return np.maximum(1 - np.abs((xyz - point) / h), 0).prod(-1) * (state != MISSING)


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_truncated_face_rows():
    for a in range(3):
        first, h, ijk, p = face(a)
        xyz = first + ijk * h
        b, c = (a + 1) % 3, (a + 2) % 3
        box = dict(domain=(LOWER, LOWER + 8 * h), closed=(True, False))
        # Both strips, two simultaneous cuts, repeated destinations, an
        # interior row and two rejected points with geometric overlap.
        points = np.tile(p, (8, 1))
        points[:, b] = LOWER[b] + h[b] * np.array([0.2, 7.8, 0.2, 7.8, 0.2, 3.25, -0.2, 8.2])
        points[2:4, c] = LOWER[c] + h[c] * np.array([7.8, 0.2])
        loads = np.array([1, -2, 1.25, 0.25, -0.5, 2, 3, 4], "f")
        full = np.full(xyz.shape[:3], VALUE, np.int32)
        affine = 1 + xyz @ [2, -1, 3]
        strict = transfer(points, first, h, full, affine, loads)
        assert strict.in_domain is None
        np.testing.assert_array_equal(strict.supported, np.arange(8) == 5)
        r = transfer(points, first, h, full, affine, loads, diagnostics=True, **box)
        np.testing.assert_array_equal(r.covered, strict.covered)
        np.testing.assert_array_equal(r.in_domain, np.arange(8) < 6)
        np.testing.assert_array_equal(r.supported, r.in_domain)
        np.testing.assert_allclose(r.mass, [0.7, 0.7, 0.49, 0.49, 0.7, 1, 0, 0], atol=5e-7)
        np.testing.assert_allclose(r.offset[:2, b] / h[b], [0.3, -0.3], atol=5e-7)
        np.testing.assert_array_equal(r.base[:2, b], [-1, 7])
        np.testing.assert_array_equal(r.span, [2, 2, 1, 1, 2, 3, 0, 0])
        np.testing.assert_array_equal(r.edge_count[0, [a, b, c]], [2, 0, 2])
        np.testing.assert_array_equal(r.edge_count[2, [a, b, c]], [1, 0, 0])
        np.testing.assert_allclose(r.slope[0], np.array([2, -1, 3]) * (np.arange(3) != b), atol=1e-6)
        np.testing.assert_allclose(r.value[:6], 1 + r.center[:6] @ [2, -1, 3], atol=2e-6)
        np.testing.assert_allclose(r.weights.sum(1), r.mass, atol=1e-7)
        assert np.isnan(r.offset[6:]).all() and not r.weights[6:].any()

        mixed = np.array([ZERO, VALUE, VALUE, MISSING, VALUE])[(ijk @ [1, 2, 3]) % 5]
        for state, data in ((full, np.full_like(affine, 7)), (full, affine), (mixed, affine)):
            field = np.where(state == VALUE, data, 0)
            grid = np.where(state == VALUE, data, np.nan)
            row = transfer(points, first, h, state, grid, loads, **box)
            assert row.weights is row.base is row.span is None
            if data is affine and state is full:
                for name in ("value", "mass", "offset", "gradient", "edge_count", "edge_mass", "slope"):
                    np.testing.assert_allclose(getattr(row, name), getattr(r, name), atol=2e-6)
            back = np.zeros_like(field)

            def sample(q):
                w = _basis(xyz, q, h, state)
                return np.vdot(w, field) / w.sum()

            for i, q in enumerate(points.astype(float)):
                w = _basis(xyz, q, h, state)
                if i >= 6:
                    assert _basis(xyz, q, h, full).any()
                    assert not row.supported[i] and row.value[i] == row.mass[i] == 0
                    continue
                assert row.supported[i] and w.any()
                back += w / w.sum() * loads[i]
                offset = w.ravel() @ (xyz - q).reshape(-1, 3) / w.sum()
                np.testing.assert_allclose(row.offset[i], offset, atol=2e-7)
                np.testing.assert_allclose(row.value[i], sample(q), atol=2e-6)
                for axis, step in enumerate(np.diag(h.astype(float) / 16384)):
                    d = (sample(q + step) - sample(q - step)) / (2 * step[axis])
                    np.testing.assert_allclose(row.gradient[i, axis], d, atol=7e-6)
            np.testing.assert_allclose(row.scatter, np.where(state == VALUE, back, 0), atol=3e-7)
            np.testing.assert_allclose(row.zero_load, np.where(state == ZERO, back, 0), atol=3e-7)
            np.testing.assert_allclose(np.vdot(row.value.astype(float), loads), np.vdot(row.scatter, field), atol=3e-6)
            if state is mixed:
                assert row.zero_load.any()


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_half_cell_sides_and_wall_endpoints():
    for a in range(3):
        first, h, ijk, p = face(a)
        upper = LOWER + 8 * h
        b = (a + 1) % 3
        field = (ijk[..., b] ** 2).astype("f")
        state = np.full(field.shape, VALUE, np.int32)
        points = np.tile(p, (6, 1))
        points[:4, b] = LOWER[b] + h[b] * np.array([0.5, 7.5, 0, 8])
        points[4:, a] = [LOWER[a], upper[a]]

        def apply(closed, sign=1):
            return transfer(
                points, first, h, state, field, np.ones(6), side=[sign] * 3, domain=(LOWER, upper), closed=closed
            )

        # At either sample hull endpoint the outward side has a single
        # surviving layer. The inward side sees the next sample's derivative.
        for sign, differences in ((-1, [0, 13]), (1, [1, 0])):
            r = apply((True, True), sign)
            assert r.in_domain.all() and r.supported.all()
            np.testing.assert_array_equal(r.covered, [True, True, False, False, True, True])
            np.testing.assert_array_equal(r.mass, [1, 1, 0.5, 0.5, 1, 1])
            np.testing.assert_array_equal(r.gradient[:2, b] * h[b], differences)
            assert not r.edge_count[:4, b].any() and not r.slope[:4, b].any()
            np.testing.assert_array_equal(r.value[:4], [0, 49, 0, 49])
        for lower, high in ((True, False), (False, True), (False, False)):
            r = apply((lower, high))
            np.testing.assert_array_equal(r.in_domain, [True, True, lower, high, lower, high])
            np.testing.assert_array_equal(r.supported, r.in_domain)
            assert r.covered[4:].all()
        state.fill(MISSING)
        field.fill(np.nan)
        empty = apply((True, True))
        assert empty.in_domain.all() and not empty.supported.any()
        assert not empty.scatter.any() and not empty.zero_load.any()
        assert not empty.gradient.any() and np.isnan(empty.offset).all()


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_device_wall_row_and_fixed_zero():
    # Two truncated directions leave just the edge (3,0,7)--(4,0,7).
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
    def apply() -> ti.types.vector(8, ti.f32):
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
        )
        scatter_face(row, 2.0, scatter, zero_load)
        return ti.Vector(
            [
                row.mass,
                row.value,
                row.offset.x,
                row.offset.y,
                row.offset.z,
                row.gradient.x,
                row.gradient.y,
                row.gradient.z,
            ]
        )

    np.testing.assert_array_equal(np.array(apply()), [0.5625, 3, 0, 0.125, -0.25, -24, 0, 0])
    assert scatter[3, 0, 7] == zero_load[4, 0, 7] == 1
    state[4, 0, 7] = MISSING
    np.testing.assert_array_equal(np.array(apply()), [0.28125, 6, -0.125, 0.125, -0.25, 0, 0, 0])
    assert scatter[3, 0, 7] == scatter.to_numpy().sum() == 3
    assert zero_load[4, 0, 7] == zero_load.to_numpy().sum() == 1


def test_explicit_box_arguments():
    first, h, ijk, p = face(0)
    data = np.ones(ijk.shape[:3])
    args = ([p], first, h, data, data, [1])
    with pytest.raises(ValueError, match="supply closed"):
        transfer(*args, domain=(LOWER, LOWER + 8 * h))
    with pytest.raises(ValueError, match="ordered"):
        transfer(*args, domain=(LOWER, LOWER), closed=(True, True))
    with pytest.raises(ValueError, match="requires a domain"):
        transfer(*args, closed=(True, False))
