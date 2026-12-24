from decimal import Decimal

import numpy as np
import pytest
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_threshold import DEFERRED, INELIGIBLE, LIMIT, threshold

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


def _unit():
    return Heightfield(np.array([[0, 0], [0, 1]], "f"), (0, 1), (0, 1))


@test_utils.test(arch=ARCHS, fast_math=False)
def test_hull_contains_axis_without_intersection():
    f = _unit()
    s = Decimal(".5")
    for _ in range(8):
        s -= (s**3 + Decimal(".625") * s - Decimal(".5")) / (
            3 * s * s + Decimal(".625")
        )
    d = float((2 * (s - Decimal(".5")) ** 2 + (s * s - Decimal(".375")) ** 2).sqrt())
    assert abs(d - 0.100607265574) < 1e-12
    radius = np.float32(d)
    radii = [
        0.0625,
        0.109375,
        np.nextafter(radius, np.float32(0)),
        np.nextafter(radius, np.float32(1)),
    ]
    q = np.array([[0, 1, 0.375, 1, 0, 0.375, r] for r in radii], "f")
    np.testing.assert_equal(
        np.array([3, 1, 1, 3]) @ f.vertices / 8, (q[0, :3] + q[0, 3:6]) / 2
    )
    ref = (q[:, 6].astype(float) > d).astype("i")
    for rows in (q, q[:, [3, 4, 5, 0, 1, 2, 6]]):
        r = threshold(f, rows).check()
        assert np.all(r.initial < 0)
        np.testing.assert_equal(r.raw[:2], [0, 1])
        assert np.all((r.raw < 0) | (r.raw == ref))
        np.testing.assert_equal(r.state, ref)
        np.testing.assert_equal(threshold(f, rows, patch_budget=0).check().state, ref)
        assert np.all(threshold(f, rows, depth=0, review_budget=0).check().state < 0)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_side_and_compact_review():
    f = _unit()
    q = np.array([[0, 1, z, 1, 0, z, 0.109375] for z in (0.375, 0.25, 0.125)], "f")
    # A feasible witness is insufficient if another part of the axis crosses.
    q = np.vstack(
        (
            q,
            [
                [0, 0, 0.5, 0, 0, 0.5, 0.25],
                [1, 1, 1.125, 1, 1, 1.125, 0.125],
                [0, 0, -0.25, 0, 0, -0.25, 0.3],
                [1.1, 0.5, 0.6, 0.9, 0.5, 0.6, 0.1],
            ],
        )
    ).astype("f")
    order = [3, 6, 0, 1, 5, 4, 2]
    truth = np.array([1, -1, -1, 0, 1, -1, -1])
    batch = threshold(f, q)
    r = batch.check()
    np.testing.assert_equal(r.state, truth)
    np.testing.assert_equal(r.reason[[1, 2, 5, 6]], INELIGIBLE)
    np.testing.assert_equal(threshold(f, q[order]).check().state, truth[order])
    first = threshold(f, q[order], cell_budget=0, review_budget=1).check()
    np.testing.assert_equal(first.reviewed_ids, [0])
    np.testing.assert_equal(first.state, [0, -1, -1, -1, -1, -1, -1])
    assert (first.reason[1:] == DEFERRED).all()
    limited = threshold(f, q[:1], patch_budget=1, host_budget=0).check()
    assert (
        limited.reason[0] == LIMIT and limited.state[0] < 0 and limited.patches[0] == 1
    )
    assert threshold(f, q[:1], patch_budget=0, host_budget=1).check().state[0] < 0
    f.replace(np.zeros((2, 2), "f"), (0, 1), (0, 1))
    with pytest.raises(ValueError):
        batch.check()


@test_utils.test(arch=ARCHS, fast_math=False)
def test_short_axes_and_closed_boundaries():
    f = Heightfield(np.zeros((2, 2), "f"), (-1, 0), (-1, 0))
    q = np.array(
        [
            [0, 0, 0.5, -(2.0**-100), 0, 0.5, 0.25],
            [0, 0, 0.5, 0, 0, 0.5, 0.25],
            [0, 0, 0.5, 2.0**-60, 0, 0.5, 0.25],
        ],
        "f",
    )
    for m, state in ((0.25 - 2.0**-30, 0), (0.25, 1), (0.25 + 2.0**-30, 1)):
        np.testing.assert_equal(threshold(f, q, m).check().state, [state, state, -1])
    with pytest.raises(ValueError):
        threshold(f, q, depth=21)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_public_bilinear_batch():
    yy, xx = np.mgrid[-1:1:19j, -1:1:17j]
    f = Heightfield(
        (0.04 * np.sin(3 * xx + yy) * np.cos(5 * yy)).astype("f"), (-1, 1), (-1, 1)
    )
    q = (
        np.random.default_rng(48)
        .uniform(
            [-0.6, -0.6, 0.05, -0.6, -0.6, 0.05, 0.04],
            [0.6, 0.6, 0.12, 0.6, 0.6, 0.12, 0.09],
            (96, 7),
        )
        .astype("f")
    )
    for m, count in ((0.0, 52), (0.01, 61)):
        r = threshold(f, q, m).check()
        assert sum(r.state == 1) == count and (r.state >= 0).all()
        assert r.state[51] == r.state[56] == 1
        assert len(r.reviewed_ids) < sum(r.initial < 0)
        reverse = threshold(f, q[::-1][:, [3, 4, 5, 0, 1, 2, 6]], m).check()
        np.testing.assert_equal(reverse.state, r.state[::-1])


@test_utils.test(arch=ARCHS, fast_math=False)
def test_limited_review_uses_world_radius():
    # The sphere and its XY slab lie inside one cell near the far corner.
    f = Heightfield(np.zeros((17, 17), "f"), (-1, 1), (-1, 1))
    q = np.array(
        [[0.9375, 0.9375, z, 0.9375, 0.9375, z, 0.03125] for z in (0.03125, 0.0625)],
        "f",
    )
    r = threshold(f, q, 0.01, cell_budget=0, host_budget=1).check()
    np.testing.assert_equal(r.host_patches, [1, 1])
    np.testing.assert_equal(r.state, [1, 0])
    # Irrational minimizers, exact equality. Do not turn exhaustion into separation.
    saddle = Heightfield(np.array([[1, -1], [-1, 1]], "f"), (0, 1), (0, 1))
    eq = np.array([[0.5, 0.5, 0.625, 0.5, 0.5, 0.625, 0.5]], "f")
    y = threshold(saddle, eq, depth=4, host_budget=16).check()
    assert y.state[0] < 0 and y.reason[0] == LIMIT
