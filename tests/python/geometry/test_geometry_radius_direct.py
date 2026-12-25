import numpy as np
import pytest
import taichi_forge as ti

from benchmarks.geometry_radius_direct import (
    DirectPairs,
    PairCapacityError,
    _add_missing,
    _pair_count,
    ordered,
    reference,
)
from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_direct_f32_boundaries_and_reordering():
    # The first pair crosses a cell boundary. Rounding the subtraction
    # in f32 puts it inside the open ball despite its f64 distance.
    x = np.zeros((10, 3), "f")
    x[:, 0] = [9 * 2.0**-28, 1, 0, 0, -1, -2.0**-26, 1, 0, 0, 3]
    x[1, 1] = 18 * 2.0**-16
    g = np.array([2, 2, 2, 2, 2, -1, -1, 7, 7, 7], "i")
    ids = np.array([8, -4, 0, 7, -2, 8, -4, 0, 7, 8], "i")
    r = np.array([0.5, 0.5, 0.25, 0.125, 0.5, 0.5, 0.5, 0, 0, 0.25], "f")
    assert np.linalg.norm(x[0].astype(float) - x[1]) > 1
    assert np.linalg.norm(x[0] - x[1]) < 1
    assert np.linalg.norm(x[5] - x[6]) == 1
    field = ti.field(ti.f32, shape=len(x))
    m = ti.geometry.RadiusIndex(len(x), 3, 1, buckets=1)
    for order in (np.arange(len(x)), np.array([6, 2, 1, 8, 7, 9, 0, 4, 5, 3])):
        m.rebuild(x[order], g[order], ids[order])
        for sizes in (None, r, r * np.float32(0.5)):
            radii = None
            if sizes is not None:
                field.from_numpy(sizes[order])
                radii = field
            want = reference(x, g, ids, 1, sizes)
            if sizes is None or sizes is r:
                assert [2, -4, 8] in want.tolist()
            assert [-1, -4, 8] not in want.tolist()
            assert [2, 0, 7] in want.tolist()
            short = DirectPairs(len(want) - 1)
            with pytest.raises(PairCapacityError) as exc:
                short.query(m, radii=radii)
            assert exc.value.required == len(want)
            m.check()
            exact = DirectPairs(exc.value.required)
            np.testing.assert_array_equal(ordered(exact.query(m, radii=radii)), want)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_direct_movement_and_failure_recovery():
    x = np.array([[0, 0], [0.5, 0], [1.5, 0], [0, 0]], "f")
    g, ids = np.array([-3, -3, -3, 4], "i"), np.array([7, -9, 5, 7], "i")
    m = ti.geometry.RadiusIndex(4, 2, 1)
    small = DirectPairs(3)
    with pytest.raises(ValueError, match="invalid"):
        small.query(m)
    m.rebuild(x, g, ids)
    saved = small.query(m)
    original = reference(x, g, ids, 1)
    assert len(original) == 2
    positions = ti.Vector.field(2, ti.f32, shape=4)
    for p in (1.25, 0.75, 1.5):
        x[2, 0] = p
        positions.from_numpy(x)
        m.move(positions)
        want = reference(x, g, ids, 1)
        if len(want) > 3:
            with pytest.raises(PairCapacityError) as exc:
                small.query(m)
            assert exc.value.required == len(want)
            result = DirectPairs(exc.value.required).query(m)
        else:
            result = small.query(m)
        np.testing.assert_array_equal(ordered(result), want)
    np.testing.assert_array_equal(ordered(saved), original)

    positions[0] = [np.inf, 0]
    with pytest.raises(ValueError, match="invalid"):
        m.move(positions)
    with pytest.raises(ValueError, match="invalid"):
        small.query(m)
    positions.from_numpy(x)
    m.move(positions)
    np.testing.assert_array_equal(ordered(small.query(m)), original)
    bad = g.copy()
    bad[3] = g[0]  # Same source ID now appears twice in the same group.
    with pytest.raises(ValueError, match="duplicate"):
        m.rebuild(x, bad, ids)
    with pytest.raises(ValueError, match="invalid"):
        small.query(m)
    g[1] = 4
    m.rebuild(x, g, ids)
    np.testing.assert_array_equal(ordered(small.query(m)), reference(x, g, ids, 1))


@test_utils.test(arch=ARCHS, fast_math=False)
def test_direct_radius_validation_and_zero_capacity():
    x = np.array([[0, 0], [0.5, 0], [4, 0]], "f")
    g, ids = np.zeros(3, "i"), np.array([7, 3, -8], "i")
    m = ti.geometry.RadiusIndex(3, 2, 1)
    m.rebuild(x, g, ids)
    radii = ti.field(ti.f32, shape=3)
    radii.fill(0.25)
    empty = DirectPairs(0)
    assert empty.query(m, radii=radii).shape == (0, 3)
    radii[0] = 0.375
    with pytest.raises(PairCapacityError) as exc:
        empty.query(m, radii=radii)
    assert exc.value.required == 1
    one = DirectPairs(1)
    assert one.query(m, radii=radii).tolist() == [[0, 3, 7]]
    values = np.array([0.375, 0.25, 0], "f")
    for bits in (0x7FC00000, 0x7F800000, 0xBF800000, 0x3F000001, 0x00000200):
        # Set the bits directly so host float conversion cannot flush a
        # subnormal input to zero before the device can inspect it.
        values.view(np.uint32)[2] = bits
        radii.from_numpy(values)
        assert radii.to_numpy().view(np.uint32)[2] == bits
        with pytest.raises(ValueError, match="radii"):
            one.query(m, radii=radii)
    radii[2] = 0
    assert one.query(m, radii=radii).tolist() == [[0, 3, 7]]
    with pytest.raises(ValueError, match="radius"):
        one.query(m, radii=ti.field(ti.f32, shape=2))
    for capacity in (-1, 2**31 // 12 + 1):
        with pytest.raises(ValueError, match="capacity"):
            DirectPairs(capacity)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_direct_overflow_counts_all_rejected_hits():
    n = 37
    m = ti.geometry.RadiusIndex(n, 3, 1, buckets=1)
    m.rebuild(np.zeros((n, 3), "f"), np.zeros(n, "i"), np.arange(n, dtype="i"))
    with pytest.raises(PairCapacityError) as exc:
        DirectPairs(1).query(m)
    assert exc.value.required == n * (n - 1)
    # Cross the u32 boundary without allocating or walking billions of edges.
    counter = ti.ndarray(ti.u32, shape=3)
    counter.fill(0)

    @ti.kernel
    def overflow(counts: ti.types.ndarray(ti.u32, 1)) -> ti.i64:
        counts[0] = ti.u32(12)
        for _ in range(11):
            _add_missing(counts, 2**30 - 1)
        return _pair_count(counts, 1)

    # The low word also has its sign bit set. Exercise the device's
    # unsigned-to-i64 conversion and the final host return.
    assert overflow(counter) == 1 + 11 * (2**30 - 1)
