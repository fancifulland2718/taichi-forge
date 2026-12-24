from decimal import Decimal as D
from fractions import Fraction as F

import numpy as np
import pytest
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_entry import entries
from taichi_forge.geometry._terrain.heightfield_sweep import Point
from taichi_forge.geometry._collision.sweep import CLEAR, CONTACT, INITIAL, UNKNOWN

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


def _adjacent(row):
    q = np.tile(np.array(row, "f"), (3, 1))
    q[1:, 6] = np.nextafter(q[0, 6], np.array([0, 1], "f"))
    return q


@test_utils.test(arch=ARCHS, fast_math=False)
def test_knot_before_later_ridge_and_true_edge():
    h = np.zeros((3, 17), "f")
    h[:, 10] = 1 / 8
    h[1, 6] = 7 / 64
    f = Heightfield(h, (-1, 1), (-1, 1))
    q = _adjacent([-0.5, 0, 3 / 16, 0.5, 0, 3 / 16, 5 / 64])
    saved = entries(f, q)
    hit, small, large = saved.check().hits
    assert hit.state == small.state == large.state == CONTACT
    assert hit.lower <= 0.25 == hit.upper and hit.proof.zero_weight in (1, 2)
    assert 0 < hit.safe32 < hit.lower and hit.position32[0] < -0.25
    for z, row, center, height in ((small, q[1], 0.75, 4), (large, q[2], 0.25, 5)):
        exact = D(center) - (D(float(row[6])) ** 2 - (D(height) / 64) ** 2).sqrt()
        assert D(z.lower) <= exact <= D(z.upper)
        assert z.upper - z.lower <= 1e-6 and z.safe32 > 0
        assert D(float(z.position32[0])) + D(".5") < exact
    # A whole crest with twisted incident cells. The contact point
    # lies inside an edge, neither at a node nor on a display diagonal.
    h[:, 6] = 7 / 64
    h[2, 5] = h[2, 7] = -1 / 32
    f = f.replace(h, (-1, 1), (-1, 1))
    with pytest.raises(ValueError):
        saved.check()
    q[:, 1] = q[:, 4] = 0.25
    z = entries(f, q[:1]).check().hits[0]
    assert z.state == CONTACT and z.upper == 0.25 and z.proof.zero_weight in (1, 2)
    assert (
        entries(f, q[:1], patch_budget=1, host_budget=1).check().hits[0].state
        == UNKNOWN
    )


@test_utils.test(arch=ARCHS, fast_math=False)
def test_isolated_saddle_and_adjacent_radii():
    q = _adjacent([0, 1, 1 / 16, 1, 0, 1 / 16, 1 / 16])
    for k, h in enumerate(([[0.25, -0.25], [-0.25, 0.25]], [[2, -4], [-1, 2]])):
        f = Heightfield(np.array(h, "f"), (0, 1), (0, 1))
        exact, small, large = entries(f, q).check().hits
        assert small.state == CLEAR and small.safe32 == 1
        assert (
            large.state == CONTACT
            and 0 < large.safe32 < large.lower <= large.upper < 1 / (k + 2)
        )
        assert 2 * (large.upper - large.lower) <= 1e-6
        # At a nearby entry symmetry puts the minimizer at X=-w,Y=w.
        # The normal equation eliminates time. Solve for w independently.
        b = D((1, 9)[k])
        r = D(1) / 16
        radius = D(float(q[2, 6]))
        lo, hi = D(0), D(".001")
        for _ in range(72):
            w = (lo + hi) / 2
            if (1 + 2 * b * b * w * w) * (r + b * w * w) ** 2 < radius**2:
                lo = w
            else:
                hi = w
        t = D(1) / (k + 2) - w * (1 + b * (r + b * w * w))
        assert D(large.lower) <= t <= D(large.upper)
        if not k:
            assert exact.state == CONTACT and exact.lower <= 0.5 == exact.upper
        else:
            # The only contact has non-dyadic coordinates.
            assert exact.state == UNKNOWN and not exact.safe32 and exact.proof is None


@test_utils.test(arch=ARCHS, fast_math=False)
def test_stationary_endpoints_offset_and_limits():
    f = Heightfield(np.zeros((2, 2), "f"), (0, 1), (0, 1))
    q = np.array(
        [
            [0, 0, 0.25, 0, 0, 0.25, 0.25],
            [0, 0, 0.5, 1, 1, 0.25, 0.25],
            [0, 0, 0.5, 1, 1, -0.5, 0.25],
            [1, 1, 0.5, 1, 1, 0.5, 0.25],
            [0, 0, -1, 1, 1, 0.5, 0.25],
            [0, 0, 0.25, -1, 0, 0.25, 0.25],
        ],
        "f",
    )
    z = entries(f, q).check().hits
    assert [a.state for a in z] == [INITIAL, CONTACT, CONTACT, CLEAR, UNKNOWN, UNKNOWN]
    assert z[1].upper == 1 and z[1].position32[2] > 0.25
    assert z[2].lower <= 0.25 <= z[2].upper and z[2].normal == (0, 0, 1)
    assert z[4].reason == "below" and z[5].reason == "outside"
    # Exactly represent the offset even when the sum rounds to radius in f64.
    assert entries(f, q[:2], -(2.0**-58)).check().hits[1].state == CLEAR
    assert entries(f, q[:1], 2.0**-58).check().hits[0].state == INITIAL
    short = q[1:2].copy()
    short[0, :6] = [0, 0, 0.25 + 3 * 2**-25, 0, 0, 0.25 - 2**-25]
    short_hit = entries(f, short).check().hits[0]
    assert short_hit.lower <= 0.75 <= short_hit.upper and 0 < short_hit.safe32 < 0.75
    assert 0.25 < short_hit.position32[2] < short[0, 2]
    with pytest.raises(ValueError):
        entries(f, q, -1)
    limited = entries(f, q, patch_budget=0, review_budget=1).check()
    assert list(limited.reviewed_ids) == [0]
    assert all(a.state == UNKNOWN and not a.safe32 for a in limited.hits[1:])


@test_utils.test(arch=ARCHS, fast_math=False)
def test_device_certificate_and_separate_advance():
    f = Heightfield(np.array([[0, 0], [0, 1]], "f"), (0, 1), (0, 1))
    q = np.array(
        [
            [0.5, 0.5, 1, 0.5, 0.5, -1, 1 / 16],
            [1, 0, 2, 1, 0, 2, 0.5],
            [0, 0, 0.01, 0, 0, 0.5, 0.1],
        ],
        "f",
    )
    out = entries(f, q, review_budget=0).check()
    z, a, b = out.hits
    assert (z.state, a.state, b.state) == (CONTACT, CLEAR, INITIAL)
    assert out.work[0, 1] > 0 and 0 < z.safe32 < z.lower and isinstance(z.proof, Point)
    u, v = map(F, z.proof.uv)
    assert (u - F(1, 2)) ** 2 + (v - F(1, 2)) ** 2 + (
        u * v - 1 + 2 * F(z.upper)
    ) ** 2 <= F(1, 256)
    assert entries(f, q[::-1], review_budget=0).check().hits == out.hits[::-1]
