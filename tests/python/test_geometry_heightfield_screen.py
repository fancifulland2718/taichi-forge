import numpy as np
import pytest
from taichi_forge.geometry._heightfield import Heightfield
from taichi_forge.geometry._heightfield_screen import (
    BELOW,
    CLEAR,
    DEPTH,
    EXHAUSTED,
    HIT,
    INELIGIBLE,
    INPUT,
    OUTSIDE,
    RANGE,
    SIDE,
    STRADDLE,
    UNKNOWN,
    WORK,
    Screen,
)

from tests import test_utils
from tests.python.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_two_minima_and_depth_limit():
    terrain = Heightfield(np.array([[1, -1], [-1, 1]], "f"), (0, 1), (0, 1))
    radius = np.float32(0.5)
    radii = [np.nextafter(radius, np.float32(t)) for t in (0, 0.5, 1)]
    q = np.array([[0.5, 0.5, 0.625, r] for r in radii], "f")
    ref = terrain.gaps(q, tolerance=1e-9).check()
    # Two distinct minimizers with z=3/8 and x=y=1/2 +/- sqrt(3/32).
    assert [r.active() for r in ref] == [False, None, True]
    assert all(not r.normal_valid for r in ref)
    screen = Screen(terrain)
    ans = screen.classify(q).check()
    np.testing.assert_equal(ans.raw, [CLEAR, UNKNOWN, HIT])
    assert ans.reason[1] == DEPTH and ans.review[1] == STRADDLE
    shallow = screen.classify(q, depth=2).check()
    np.testing.assert_equal(shallow.raw, [UNKNOWN] * 3)
    np.testing.assert_equal(shallow.state, ans.raw)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_compaction_and_terrain_lifetime():
    terrain = Heightfield(
        np.tile(np.array([0, 0, 0.75, 0, 0], "f"), (4, 1)), (-0.5, 0.5), (-3, 3)
    )
    screen = Screen(terrain)
    q = np.array(
        [
            [-0.27, 0.2, 0.5, 0.2],
            [-0.27, 0.2, 0.5, 0.02],
            [0, 0, 0.5, 0.5],
            [1.0, 0, 0.4, 0.1],
            [-0.4, 0, 0.2, 0.3],
        ],
        "f",
    )
    # The projection in XY is over a flat cell, the closest point is on a nearby slope.
    assert terrain.gaps(q[:1]).check()[0].sites[0].cell[1] == 1
    before = screen.classify(q)
    expected = np.array([HIT, CLEAR, UNKNOWN, UNKNOWN, HIT])
    np.testing.assert_equal(before.check().raw, expected)
    order = [2, 4, 1, 3, 0]
    partial = screen.classify(
        q[order], budget=[0, 0, 0, 1, 512], review_budget=1
    ).check()
    np.testing.assert_equal(partial.reason, [BELOW, WORK, WORK, OUTSIDE, 0])
    np.testing.assert_equal(partial.reviewed_ids, [1])
    np.testing.assert_equal(partial.state, [UNKNOWN, HIT, UNKNOWN, UNKNOWN, HIT])
    assert (
        screen.classify(q, budget=0, reference_budget=0).check().review[0] == EXHAUSTED
    )
    full = screen.classify(q[order], budget=0).check()
    np.testing.assert_equal(full.state, expected[order])
    np.testing.assert_equal(before.check().raw, expected)
    newer = terrain.replace(np.zeros((4, 5), "f"), (-0.5, 0.5), (-3, 3))
    with pytest.raises(ValueError):
        before.check()
    with pytest.raises(ValueError):
        screen.classify(q)
    assert Screen(newer).classify(q[:1]).check().state[0] == CLEAR


@test_utils.test(arch=ARCHS, fast_math=False)
def test_side_input_and_threshold_arithmetic():
    screen = Screen(Heightfield(np.array([[0, 1], [0, 1]], "f"), (-1, 0), (-1, 1)))
    q = np.array(
        [
            [2**-60, 0, 1, 0.1],
            [-0.5, 0, 0.5, 0.1],
            [-0.5, 0, 0.499, 0.1],
            [-0.5, 0, np.nan, 0.1],
            [-0.5, 0, 1.0, -1],
            [0, 0, 2.0, 0.0],
        ],
        "f",
    )
    # Construct stored subnormals by bits even when the host flushes on conversion.
    q.view(np.uint32)[5, 3] = 512
    res = screen.classify(q).check()
    np.testing.assert_equal(res.reason, [OUTSIDE, SIDE, BELOW, INPUT, INPUT, RANGE])
    np.testing.assert_equal(
        res.state, [UNKNOWN, HIT, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN]
    )
    assert res.review[0] == res.review[5] == INELIGIBLE
    xy = np.zeros((2, 2), "f")
    xy.view(np.uint32)[:, 0] = [1, 0x80000001]
    np.testing.assert_equal(screen.field.sample(xy).check()["covered"], [False, True])
    # An exact power of two plus a sub-ulp margin must not become a false separation.
    row = np.array([[0, 0, 2.0, 1.0]], "f")
    assert screen.classify(row, 2.0**-48).check().state[0] == HIT
    assert screen.classify(row, 2.0**-140).check().raw[0] == UNKNOWN
    with pytest.raises(ValueError):
        screen.classify(q, budget=-1)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_translated_steep_plane():
    # The entire translated graph is planar on its actual dyadic knots.
    h = np.tile(8 * np.linspace(-1, 1, 17, dtype="f"), (6, 1))
    terrain = Heightfield(h, (4095, 4097), (-0.25, 0.25), base=1024.0)
    screen = Screen(terrain)
    rng = np.random.default_rng(46)
    q = rng.uniform(
        [4095.5, -0.15, 0.1, 0.01], [4096.5, 0.15, 0.5, 0.1], (192, 4)
    ).astype("f")
    q[:, 2] += 8 * (q[:, 0] - 4096) + 1024
    x, y, z, r = q.astype(float).T
    true_d = (z - 1024 - 8 * (x - 4096)) / np.sqrt(65)
    for m in (0.0, 0.01):
        result = screen.classify(q, m).check()
        truth = (true_d <= r + m).astype("i")
        decided = result.raw != UNKNOWN
        np.testing.assert_equal(result.raw[decided], truth[decided])
        np.testing.assert_equal(result.state, truth)
        assert decided.any()


@test_utils.test(arch=ARCHS, fast_math=False)
def test_dyadic_scale_and_binary64_margin():
    # A float32 sum (or a downcast margin) collapses both strict cases to equality.
    for power in (-80, 0, 80):
        s = 2.0**power
        screen = Screen(Heightfield(np.zeros((2, 2), "f"), (0, s), (0, s)))
        q = np.array([[0, 0, s, s / 2]], "f")
        for direction, state in ((-1, CLEAR), (1, HIT)):
            margin = s * (0.5 + direction * 2.0**-28)
            result = screen.classify(q, margin, review_budget=0).check()
            assert result.raw[0] == state
        equal = screen.classify(q, s / 2).check()
        assert equal.raw[0] == UNKNOWN and equal.state[0] == UNKNOWN
