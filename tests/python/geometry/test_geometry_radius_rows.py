import numpy as np
import pytest
import taichi_forge as ti

from benchmarks.geometry_radius_direct import PairCapacityError, open_ball
from benchmarks.geometry_radius_rows import OrderedRows, reference, sum_differences, sum_values
from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_ordered_rows_cancellation_and_retry():
    x = np.array([[0, 0], [-0.25, -0.25], [-0.25, 0.25], [0.25, -0.25]], "f")
    g, sources = np.zeros(4, "i"), np.array([22, -3, 9, 0], "i")
    m = ti.geometry.RadiusIndex(4, 2, 1, buckets=1)
    m.rebuild(x, g, sources)
    rows = OrderedRows(m, open_ball)
    ids = ti.ndarray(ti.i32, shape=12)
    values, sums, differences = [ti.ndarray(ti.f32, shape=4) for _ in range(3)]
    values.from_numpy(np.array([0, 2**24, 1, -(2**24)], "f"))

    def consume():
        sum_values(rows, ids, values, sums)
        sum_differences(rows, ids, sums, differences)

    # Center 0 sees [1, 3, 2] in stencil order, also in signed ID order.
    # That order gives 1 instead of 0 at the first addition chain.
    assert rows.run(ids, consume) == 12
    assert sums.to_numpy()[0] == 0
    saved = differences.to_numpy()
    ids.fill(-7)
    with pytest.raises(PairCapacityError) as exc:
        rows.run(ids, consume, capacity=11)
    assert exc.value.required == 12
    assert np.all(ids.to_numpy() == -7)
    assert not np.any(sums.to_numpy()) and not np.any(differences.to_numpy())
    assert rows.run(ids, consume, capacity=exc.value.required) == 12
    np.testing.assert_array_equal(differences.to_numpy(), saved)
    consume()
    assert not np.any(sums.to_numpy()) and not np.any(differences.to_numpy())


@test_utils.test(arch=ARCHS, fast_math=False)
def test_ordered_rows_motion_and_identity():
    # The first two rows straddle the cell boundary. Their f32 distance
    # is below one and their f64 distance is above it.
    x = np.zeros((8, 3), "f")
    x[:, 0] = [9 * 2.0**-28, 1, 0, 0, -1, 0.25, 0.5, 1.25]
    x[1, 1] = 18 * 2.0**-16
    g = np.array([3, 3, 3, 3, 3, -8, -8, -8], "i")
    source = np.array([21, 1, -5, -1, 8, -5, 8, -1], "i")
    weights = np.array([1, -9, 2**24, -(2**24), 7, 0.25, -2, 1], "f")
    n = len(x)
    m = ti.geometry.RadiusIndex(n, 3, 1, buckets=1)
    rows = OrderedRows(m, open_ball)
    positions = ti.Vector.field(3, ti.f32, shape=n)
    ids = ti.ndarray(ti.i32, shape=32)
    values, sums, differences = [ti.ndarray(ti.f32, shape=n) for _ in range(3)]

    def consume():
        sum_values(rows, ids, values, sums)
        sum_differences(rows, ids, sums, differences)

    def verify(order):
        expected, first, second = reference(x[order], g[order], 1, weights[order])
        assert rows.run(ids, consume) == sum(map(len, expected))
        spans, data = rows._ranges.to_numpy(), ids.to_numpy()
        keys = []
        labels = m.source.to_numpy()
        for i, (lo, hi) in enumerate(spans):
            np.testing.assert_array_equal(data[lo:hi], expected[i], err_msg=f"row {i}")
            keys.extend((g[order[i]], labels[i], labels[j]) for j in data[lo:hi])
        np.testing.assert_array_equal(sums.to_numpy(), first)
        np.testing.assert_array_equal(differences.to_numpy(), second)
        return sorted(keys)

    order = np.arange(n)
    m.rebuild(x, g, source)
    values.from_numpy(weights)
    baseline = verify(order)
    assert (3, 21, 1) in baseline and (3, -5, -1) in baseline
    assert (3, -5, 8) not in baseline and (-8, -5, -1) not in baseline
    for endpoint in (1.125, 0.875, 1.25):
        x[7, 0] = endpoint
        positions.from_numpy(x)
        m.move(positions)
        assert ((-8, -5, -1) in verify(order)) == (endpoint < 1.25)
    order = np.array([2, 5, 6, 0, 4, 7, 3, 1])
    m.rebuild(x[order], g[order], source[order])
    values.from_numpy(weights[order])
    assert verify(order) == baseline
    g[0] = -8
    m.rebuild(x[order], g[order], source[order])
    assert verify(order) != baseline


@test_utils.test(arch=ARCHS, fast_math=False)
def test_ordered_rows_custom_filter_and_late_failure():
    x = np.array([[0, 0], [1, 2.0**-40], [0.25, 0]], "f")
    m = ti.geometry.RadiusIndex(3, 2, 1)
    g, source = np.zeros(3, "i"), np.array([5, 3, -7], "i")

    @ti.func
    def near(m: ti.template(), i, j):
        return (m.x[i] - m.x[j]).norm_sqr() < ti.f32(0.25)

    rows = OrderedRows(m, near)
    ids = ti.ndarray(ti.i32, shape=2)
    result = ti.field(ti.i32, shape=3)

    @ti.kernel
    def gather(data: ti.types.ndarray(ti.i32, 1)):
        for i in range(3):
            lo, hi = rows.span(i)
            s = 0
            for k in range(lo, hi):
                s += m.source[data[k]]
            result[i] = s

    @ti.kernel
    def unresolved():
        result[1] = m.within(0, 1)

    def fail_late():
        gather(ids)
        unresolved()

    m.rebuild(x, g, source)
    assert rows.run(ids, lambda: gather(ids)) == 2
    np.testing.assert_array_equal(result.to_numpy(), [-7, 0, 5])
    with pytest.raises(ValueError, match="unresolved"):
        rows.run(ids, fail_late)
    gather(ids)
    assert not np.any(result.to_numpy())
    m.rebuild(x, g, source)
    with pytest.raises(RuntimeError, match="already in use"):
        rows.run(ids, lambda: rows.run(ids, lambda: gather(ids)))
    gather(ids)
    assert not np.any(result.to_numpy())
    bad = x.copy()
    bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        m.rebuild(bad, g, source)
    with pytest.raises(ValueError, match="invalid"):
        rows.run(ids, lambda: gather(ids))
    assert not np.any(result.to_numpy())
    m.rebuild(x, g, source)
    assert rows.run(ids, lambda: gather(ids)) == 2
    np.testing.assert_array_equal(result.to_numpy(), [-7, 0, 5])


@test_utils.test(arch=ARCHS, fast_math=False)
def test_ordered_rows_bounds_and_count_carries():
    m = ti.geometry.RadiusIndex(2, 2, 1)
    rows = OrderedRows(m, open_ball)
    ids = ti.ndarray(ti.i32, shape=1)
    m.rebuild(np.array([[0, 0], [1, 0]], "f"), np.zeros(2, "i"), np.arange(2, dtype="i"))
    assert rows.run(ids, lambda: None, capacity=0) == 0
    for limit in (-1, 2):
        with pytest.raises(ValueError, match="capacity"):
            rows.run(ids, lambda: None, capacity=limit)
    with pytest.raises(ValueError, match="flat i32"):
        rows.run(ti.ndarray(ti.f32, shape=2), lambda: None)

    @ti.kernel
    def wrapped() -> ti.i64:
        rows._size[0], rows._size[1] = ti.u32(0), ti.u32(0)
        for _ in range(11):
            rows._reserve(2**30 - 1, 1)
        return rows._total()

    assert wrapped() == 11 * (2**30 - 1)
