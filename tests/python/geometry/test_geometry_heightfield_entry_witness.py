from dataclasses import replace
from fractions import Fraction as F

import numpy as np
import pytest
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_entry import entries
from taichi_forge.geometry._terrain.heightfield_entry_witness import _row, contacts
from taichi_forge.geometry._terrain.heightfield_witness import FINE
from taichi_forge.geometry._collision.sweep import CONTACT, UNKNOWN

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_valley_competition_and_role_of_time():
    h = np.array([[0.75, 0, 0.75]] * 2, "f")
    tiny = 2**-25
    shifts = [0, tiny, -tiny, 2**-12, -(2**-12)]
    rows = np.array(
        [[-0.125 - e, 0, 1.03125, 0.125 - e, 0, 0.53125, 0.625] for e in shifts], "f"
    )
    for swap in (False, True):
        f = Heightfield(h.T.copy() if swap else h, (-1, 1), (-1, 1))
        q = rows[:, [1, 0, 2, 4, 3, 5, 6]] if swap else rows
        out = contacts(f, q, limits=FINE).check()
        tie = out.witnesses[0]
        assert (
            tie.status == "multiple"
            and not tie.axis
            and not tie.point
            and not tie.support
        )
        assert tie.normal_speed[0] <= -0.55 and tie.normal_speed[1] >= -0.25
        for s in out.witnesses[1:]:
            e = F(shifts[s.row])
            t = F(1, 2) + (-12 * e / 5 if e > 0 else 12 * e / 11)
            hit = out.decisions.hits[s.row]
            assert hit.lower <= t <= hit.upper
            assert s.status == "unique" and s.motion == "approach"
            assert s.axis[int(swap)] == (0.6 if e > 0 else -0.6)
            speed = F(-1, 4) if e > 0 else F(-11, 20)
            assert s.normal_speed[0] <= speed <= s.normal_speed[1]
        assert contacts(f, q[::-1]).check().witnesses[-1].status == "multiple"
    # A legitimate bracket can extend past the switch. This is a
    # constructed upper endpoint, independent of the actual kernel output.
    t = 0.5 + 5 * tiny
    assert t - (0.5 - 12 * tiny / 5) < 1e-6
    p = rows[1, :3].astype(float) + t * (rows[1, 3:6].astype(float) - rows[1, :3])
    assert p[0] > 0 and (0.8 * p[2] - 0.6 * p[0]) < (0.8 * p[2] + 0.6 * p[0])
    assert np.degrees(np.arccos(0.8**2 - 0.6**2)) > 73
    f = Heightfield(h, (-1, 1), (-1, 1))
    entry = entries(f, rows[1:2]).check().hits[0]
    interval = replace(entry, upper=t)
    first = _row(f, 0, rows[1], interval, F(0), FINE, 16)
    assert first.cell == (0, 0) and first.axis == (0.6, 0.0, 0.8)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_only_requested_entries_and_physical_radius():
    h = np.zeros((2, 2), "f")
    f = Heightfield(h, (0, 1), (0, 1))
    q = np.array(
        [
            [0, 0, 1, 1, 1, -1, 0.25],
            [0.5, 0.5, 0.125, 0.5, 0.5, 0.5, 0.25],
            [0, 0, 1, 1, 1, 1, 0.25],
            [0, 0, 0.5, 0, 0, -0.5, 0.25],
        ],
        "f",
    )
    for m in (-0.125, 0.125):
        batch = contacts(f, q, m, request=[True, True, True, False])
        out = batch.check()
        assert out.decisions.hits == entries(f, q, m).check().hits
        (w,) = out.witnesses
        assert w.row == 0 and w.axis == (0, 0, 1) and w.point[2] == 0
        assert w.support[2] == m and w.normal_speed == (-2.0, -2.0)
        assert not contacts(f, q, m, request=False).check().witnesses
        low = contacts(f, q, m, budget=0).check()
        assert low.decisions.hits == out.decisions.hits
        assert all(a.status == "unresolved" and not a.axis for a in low.witnesses)
    zero = contacts(f, q[:1], -0.25).check()
    assert zero.decisions.hits[0].state == CONTACT
    assert zero.witnesses[0].status == "zero" and not zero.witnesses[0].axis
    f.replace(h, (0, 1), (0, 1))
    with pytest.raises(ValueError, match="stale"):
        batch.check()


@test_utils.test(arch=ARCHS, fast_math=False)
def test_isolated_corner_edge_and_saddle():
    h = np.zeros((3, 17), "f")
    h[1, 6] = 7 / 64
    h[:, 10] = 0.125
    for y in (0.0, 0.25):
        if y:
            h[:, 6] = 7 / 64
            h[2, 5] = h[2, 7] = -1 / 32
        f = Heightfield(h, (-1, 1), (-1, 1))
        q = np.array([[-0.5, y, 3 / 16, 0.5, y, 3 / 16, 5 / 64]], "f")
        (w,) = contacts(f, q, limits=FINE).check().witnesses
        assert w.status == "unique" and w.point == (-0.25, y, 7 / 64)
        assert w.motion == "grazing" and w.normal_speed == (0.0, 0.0)
    q = np.array([[0, 1, 1 / 16, 1, 0, 1 / 16, 1 / 16]], "f")
    f = Heightfield(np.array([[0.25, -0.25], [-0.25, 0.25]], "f"), (0, 1), (0, 1))
    (w,) = contacts(f, q).check().witnesses
    assert w.point == w.support == (0.5, 0.5, 0.0) and w.motion == "grazing"
    g = f.replace(np.array([[2, -4], [-1, 2]], "f"), (0, 1), (0, 1))
    out = contacts(g, q).check()
    assert out.decisions.hits[0].state == UNKNOWN and not out.witnesses
    q[0, -1] = np.nextafter(q[0, -1], np.float32(1))
    (w,) = contacts(g, q, limits=FINE).check().witnesses
    assert w.status == "cluster" and w.motion == "approach" and w.support
    strict = contacts(g, q, limits=(FINE[0], FINE[1], 1e-12)).check().witnesses[0]
    assert strict.point and not strict.axis and not strict.support


@test_utils.test(arch=ARCHS, fast_math=False)
def test_non_dyadic_plane_and_uncertain_speed():
    f = Heightfield(np.array([[0, 1], [0, 1]], "f"), (0, 1), (0, 1))
    q = np.array([[0.25, 0.25, 1, 0.5, 0.375, 0.5, 0.125]], "f")
    (witness,) = contacts(f, q, limits=FINE).check().witnesses
    t = 1 - np.sqrt(2) / 6
    point = (
        q[0, :3]
        + (q[0, 3:6].astype(float) - q[0, :3]) * t
        + 0.125 * np.array([1.0, 0.0, -1.0]) / np.sqrt(2)
    )
    assert np.linalg.norm(point - witness.point) < witness.position_error + 1e-15
    assert witness.normal_speed[0] <= -0.75 / np.sqrt(2) <= witness.normal_speed[1]
    # Tilt the graph. An exact edge event supplies a time, but the
    # horizontal grazing certificate does not apply.
    g = f.replace(np.array([[-0.125, 0.125], [-0.625, 0.625]], "f"), (0, 1), (0, 1))
    p = np.array([0.5 - 3 / 64, 0.5, 4 / 64])
    v = np.array([0.25, -0.25, 3 / 16])
    q = np.array([[*(p - 0.5 * v), *(p + 0.5 * v), 5 / 64]], "f")
    (w,) = contacts(g, q, limits=FINE).check().witnesses
    assert w.motion == "unknown" and w.normal_speed[0] < 0 < w.normal_speed[1]
