"""Independent distance-based checks for masked face transfers."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._core.capabilities import has_f64
from tests import test_utils

example = run_path(str(Path(ti.__file__).parent / "examples/features/staggered_support.py"))
transfer = example["transfer"]
ARCHS = [ti.cpu, ti.cuda, ti.vulkan]


def _face(axis):
    if not has_f64():
        pytest.skip("quadratic stencil localization requires native f64")
    first, h, ijk = example["face"](axis)
    normal = np.eye(3)[axis]
    np.testing.assert_array_equal(first, (1 - normal) * h / 2)
    np.testing.assert_array_equal(ijk.shape[:3], 8 + normal)
    return first, h, ijk


def _weights(xyz, p, h, mask):
    # Evaluate the spline on the entire stored lattice in f64. No base
    # indices, local slots or derivatives from the device implementation.
    d = np.abs((xyz - p) / h)
    b = np.where(d <= 0.5, 0.75 - d**2, 0.5 * np.maximum(1.5 - d, 0) ** 2)
    return b.prod(-1) * mask


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_face_moments_and_affine_bias():
    for axis in range(3):
        first, h, ijk = _face(axis)
        xyz = first + ijk * h
        p = 3.25 * h
        edge = p.copy()
        edge[axis] = 0.2 * h[axis]
        t = ijk[..., (axis + 1) % 3]
        full = np.ones(t.shape, bool)
        plane = t == 3
        line = plane & (ijk[..., axis] == 3)
        single = (ijk == 3).all(-1)
        rotation = np.cross([1, 2, 3], np.eye(3))[:, axis]
        affine = np.array([[2, -1, 3], [1, 4, -2], [-3, 2, 1]])[axis]
        for point, mask, mass, outside, masked, rank in (
            (p, full, 1, 0, 0, 3),
            (p, t >= 3, 23 / 32, 0, 9, 3),
            (p, plane, 22 / 32, 0, 18, 2),
            (p, line, (22 / 32) ** 2, 0, 24, 1),
            (p, single, (22 / 32) ** 3, 0, 26, 0),
            (p, ~full, 0, 0, 27, 0),
            (edge, full, 0.955, 9, 0, 3),
            (edge, t >= 3, 0.955 * 23 / 32, 9, 6, 3),
        ):
            for slope in (np.zeros(3), rotation, affine):
                values = 1 + xyz @ slope
                r = transfer([point], first, h, mask, values, [[1, 0, 0, 0]], normalize=True)
                assert (r.outside[0], r.masked[0], r.rank[0]) == (outside, masked, rank)
                assert r.supported[0] == (mass > 0)
                np.testing.assert_allclose(r.totals[0, 0], mass, atol=3e-7)
                if not mass:
                    assert np.isnan(r.center).all() and np.isnan(r.moment).all()
                    assert not r.samples.any() and not r.scatter.any()
                    continue

                w = _weights(xyz, point, h, mask).ravel()
                w /= w.sum()
                center = w @ xyz.reshape(-1, 3)
                delta = xyz.reshape(-1, 3) - center
                np.testing.assert_allclose(r.center[0], center, atol=1e-7)
                np.testing.assert_allclose(r.moment[0], (delta.T * w) @ delta, atol=1e-7)
                bias = r.samples[0, 0] - (1 + point @ slope)
                np.testing.assert_allclose(bias, (center - point) @ slope, atol=5e-6)
                if mass == 1:
                    np.testing.assert_allclose(r.moment[0], np.diag(h**2 / 4))
                    np.testing.assert_allclose(r.samples[0, 1:], slope, atol=3e-6)
                if masked == 9 and slope.any():
                    assert abs(bias) > 0.05  # Full rank still allows a biased centroid.
                if not slope.any():
                    np.testing.assert_allclose(r.samples[0, 1:], 0, atol=2e-6)
                    if masked == 9:
                        assert np.linalg.norm(r.totals[0, 1:] / mass) > 0.5


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_face_world_derivatives_and_transpose():
    rng = np.random.default_rng(7)
    for axis in range(3):
        first, h, ijk = _face(axis)
        origin = np.array([-1.25, 0.5, -2], "f")
        first += origin
        xyz = first + ijk * h
        mask = (ijk @ [1, 2, 3]) % 5 != 1
        grid = rng.normal(size=mask.shape).astype("f")
        grid[~mask] = np.nan
        p = 3.25 * h
        p[axis] = 0.2 * h[axis]
        # Repeated and overlapping destinations, an interior query, an upper
        # boundary query and a fully outside query share the same mask.
        points = np.array([p, p, p + 0.125 * h, 3.25 * h, 8 * h - p, -2 * h], "f")
        points += origin
        loads = rng.normal(size=(len(points), 4)).astype("f")
        for normalize in (False, True):
            r = transfer(points, first, h, mask, grid, loads, normalize=normalize)
            assert r.outside[0] == 9 and r.masked[0] > 0
            assert r.outside[-1] == 27 and r.masked[-1] == 0 and not r.supported[-1]
            assert not r.scatter[~mask].any()

            def coefficients(q):
                w = _weights(xyz, q, h, mask)
                return w / w.sum() if normalize and w.any() else w

            ref = np.zeros_like(grid, dtype=float)
            field = np.nan_to_num(grid).astype(float)
            for i, q in enumerate(points.astype(float)):
                rows = [coefficients(q)]
                for step in np.diag(h.astype(float) / 16384):
                    rows.append((coefficients(q + step) - coefficients(q - step)) / (2 * step.sum()))
                matrix = np.stack(rows).reshape(4, -1)
                np.testing.assert_allclose(r.samples[i], matrix @ field.ravel(), atol=3e-6)
                ref += (loads[i] @ matrix).reshape(grid.shape)
            np.testing.assert_allclose(r.scatter, ref, atol=4e-6)
            lhs = np.vdot(r.samples.astype(float), loads)
            rhs = np.vdot(field, r.scatter)
            np.testing.assert_allclose(lhs, rhs, atol=6e-6)


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_face_updates_and_zero_endpoints():
    first, h, ijk = _face(0)
    points = (first + 2.5 * h)[None]
    grid = np.ones(ijk.shape[:3], "f")
    mask = np.ones(grid.shape, np.int32)

    def apply():
        return transfer(points, first, h, mask, grid, [[1, 0, 0, 0]], normalize=True)

    assert apply().rank[0] == 3
    mask[:] = ijk[..., 0] == 4  # Only a zero-weight endpoint remains.
    empty = apply()
    assert empty.masked[0] == 18 and not empty.supported[0]
    assert not empty.scatter.any() and not empty.samples.any()
    points[0, 0] += 2 * h[0]
    plane = apply()
    assert plane.rank[0] == 2 and plane.totals[0, 0] == 0.5
    np.testing.assert_array_equal(plane.center[0], [4 * h[0], *points[0, 1:]])
    mask.fill(1)
    np.testing.assert_array_equal(apply().center, points)
    points[0, 0] = np.nan
    with pytest.raises(ValueError, match="invalid quadratic stencil"):
        apply()
