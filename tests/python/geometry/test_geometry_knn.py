import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._core.capabilities import has_f64, has_i64

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


def check(x, g, ids, k, queries=None):
    result = ti.geometry.knn(x, g, ids, k, query_rows=queries)
    assert result.method == ("device" if has_f64() else "host")
    host = ti.geometry.knn(x, g, ids, k, query_rows=queries, method="host")
    assert host.method == "host"
    for a, b in zip(result[:3], host[:3]):
        assert not a.flags.writeable
        np.testing.assert_array_equal(a, b)
    if queries is None:
        queries = range(len(x))
    assert result.rows.shape == result.squared_distances.shape == (len(queries), k)
    for q, i in enumerate(queries):
        expected = []
        for j in range(len(x)):
            if i != j and g[i] == g[j]:
                d2 = sum((float(a) - float(b)) ** 2 for a, b in zip(x[i], x[j]))
                expected.append((d2, int(ids[j]), j))
        best = sorted(expected)[:k]
        n = len(best)
        assert result.counts[q] == n
        np.testing.assert_array_equal(result.rows[q, :n], [j for _, _, j in best])
        np.testing.assert_array_equal(result.squared_distances[q, :n], [d for d, _, _ in best])
        assert np.all(result.rows[q, n:] == -1)
        assert np.all(np.isposinf(result.squared_distances[q, n:]))
    return result


@test_utils.test(arch=ARCHS, fast_math=False)
def test_knn_coincident_ties_and_short_groups():
    x = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [0, 0], [0, 0], [2048, 0], [0, 0]], "f")
    g = np.array([7] * 6 + [-1, -1, 0], "i")
    ids = np.array([0, 9, 2, -1, -(2**31), 17, 0, 17, 0], "i")
    out = check(x, g, ids, 3)
    np.testing.assert_array_equal(out.rows[0], [5, 4, 3])
    np.testing.assert_array_equal(out.counts[6:], [1, 1, 0])
    assert out.rows[6, 0] == 7  # No adjacent-cell cutoff.
    perm = np.array([4, 2, 5, 8, 0, 7, 6, 1, 3])
    shuffled = check(x[perm], g[perm], ids[perm], 3, np.array([4, 0, 4, 6, 3]))
    np.testing.assert_array_equal(perm[shuffled.rows[0]], out.rows[0])
    check(x[:1], g[:1], ids[:1], 2)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_knn_precision_and_strided_inputs():
    # f32 accumulation makes the first two candidates tie. In f64 the
    # larger source ID wins because its distance really is smaller.
    x = np.array([[0, 0, 0], [1, 0, 2**-14], [1, 0, 0], [2**80, 0, 0]], "f")
    g, ids = np.zeros(4, "i"), np.array([10, -1, 5, 9], "i")
    result = check(x, g, ids, 1)
    assert result.rows[0, 0] == 2
    rng = np.random.default_rng(23)
    x = rng.integers(-8, 9, size=(73, 3)).astype("f") / 8
    g = rng.integers(-2, 3, size=len(x), dtype="i")
    ids = rng.permutation(len(x)).astype("i")
    check(x[::-1], g[::-1], ids[::-1], 7)
    check(x, g, ids, 4, np.empty(0, dtype="i"))


def test_knn_host_and_rejections():
    x = np.array([[0, 0], [1, 0]], "f")
    g, ids = np.zeros(2, "i"), np.array([-1, 1], "i")
    result = ti.geometry.knn(x, g, ids, 1, method="host")
    assert result.method == "host"
    np.testing.assert_array_equal(result.rows, [[1], [0]])
    for k in (0, -1, 2**29):
        with pytest.raises(ValueError, match="positive k"):
            ti.geometry.knn(x, g, ids, k)
    for invalid in ([-1], [2], [0.5], [[0]]):
        with pytest.raises(ValueError, match="row indices"):
            ti.geometry.knn(x, g, ids, 1, query_rows=invalid)
    with pytest.raises(ValueError, match="duplicate"):
        ti.geometry.knn(x, g, g, 1)
    with pytest.raises(ValueError, match="f32"):
        ti.geometry.knn(x.astype(float), g, ids, 1)
    with pytest.raises(ValueError, match="method|auto"):
        ti.geometry.knn(x, g, ids, 1, method="approximate")
    for bad in [np.nan, np.inf, np.nextafter(np.float32(0), np.float32(1))]:
        x[0, 0] = bad
        with pytest.raises(ValueError, match="nonfinite or subnormal"):
            ti.geometry.knn(x, g, ids, 1)


@test_utils.test(arch=[ti.opengl, ti.gles], fast_math=False)
def test_knn_explicit_host_route():
    x = np.array([[0, 0], [1, 0], [0, 1]], "f")
    g, ids = np.zeros(3, "i"), np.array([0, 2, -1], "i")
    result = ti.geometry.knn(x, g, ids, 1)
    assert result.method == "host"
    np.testing.assert_array_equal(result.rows[:, 0], [2, 0, 0])
    with pytest.raises(RuntimeError, match="f64"):
        ti.geometry.knn(x, g, ids, 1, method="device")
    with pytest.raises(RuntimeError, match="f64"):
        ti.geometry.prepare_knn(x, g, ids, 1, batch_size=1)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_prepared_knn_reuse_padding_and_rejection():
    if not has_f64():
        pytest.skip("prepared queries require f64")
    x = np.array([[0, 0], [1, 0], [-1, 0], [9, 0]], "f")
    g, ids = np.array([7, 7, 7, -1], "i"), np.array([0, 5, -2, 0], "i")
    for size in (0, -1, 2**29):
        with pytest.raises(ValueError):
            ti.geometry.prepare_knn(x, g, ids, 2, batch_size=size)
    plan = ti.geometry.prepare_knn(x, g, ids, 2, batch_size=5)
    # Both the input snapshot and the regular API's host output are owned.
    host = ti.geometry.knn(x, g, ids, 2)
    x.fill(1)
    ids.fill(0)
    g.fill(0)
    full = np.zeros(5, dtype="i")
    first = plan.run(full)
    saved = first.rows.to_numpy()
    np.testing.assert_array_equal(saved, [[2, 1]] * 5)
    mixed = np.array([3, 0, 3, 2, 1], dtype=np.int64)
    for q in (mixed, full, mixed[::-1]):
        result = plan.run(q)
        assert result.rows is first.rows
        np.testing.assert_array_equal(result.queries.to_numpy(), q)
        np.testing.assert_array_equal(result.rows.to_numpy(), host.rows[q])
        np.testing.assert_array_equal(result.squared_distances.to_numpy(), host.squared_distances[q])
        np.testing.assert_array_equal(result.counts.to_numpy(), host.counts[q])
    for bad in (full[:-1], np.empty(0, dtype="i"), [0, 1, 2, 3, 4]):
        with pytest.raises(ValueError):
            plan.run(bad)
        assert np.all(first.counts.to_numpy() == 0)
        assert np.all(first.rows.to_numpy() == -1)
        assert np.all(np.isposinf(first.squared_distances.to_numpy()))
        np.testing.assert_array_equal(plan.run(full).rows.to_numpy(), saved)
    np.testing.assert_array_equal(host.rows[0], [2, 1])


@test_utils.test(arch=ARCHS, fast_math=False)
def test_voxel_order_knn_attribute_round_trip():
    if not (has_f64() and has_i64()):
        pytest.skip("RadiusIndex requires f64 and i64")
    rng = np.random.default_rng(623)
    n, k = 1024, 8
    perm = rng.permutation(n)
    # Four interleaved groups with the same geometry and source range.
    cloud = rng.integers(-32, 33, size=(256, 3), dtype=np.int32)
    cloud[1:12] = cloud[0]
    ticks = np.tile(cloud, (4, 1))[perm]
    x = ticks.astype("f") / 16
    g = np.repeat(np.array([-9, 0, 4, 2**30], "i"), 256)[perm]
    ids = np.tile(np.arange(-128, 128, dtype="i"), 4)[perm]
    attribute = rng.integers(-500, 501, size=(n, 2), dtype=np.int32)
    m = ti.geometry.RadiusIndex(n, 3, 0.75)
    m.rebuild(x, g, ids)
    v = m.voxel_groups()
    result = ti.geometry.knn(x, g, v.sources, k, query_rows=v.members, method="device")
    assert result.method == "device" and np.all(result.counts == k)
    assert not np.array_equal(v.members, np.arange(n))
    # Consume in voxel order, then scatter the attributes back by input row.
    gathered = np.empty((n, k, 2), dtype=attribute.dtype)
    gathered[v.members] = attribute[result.rows]
    rows = np.empty_like(result.rows)
    rows[v.members] = result.rows
    distances = np.empty_like(result.squared_distances)
    distances[v.members] = result.squared_distances
    for i in range(n):
        other = np.flatnonzero((g == g[i]) & (ids != ids[i]))
        d2 = ((ticks[other] - ticks[i]) ** 2).sum(axis=1)
        order = np.lexsort((ids[other], d2))[:k]
        expected = other[order]
        np.testing.assert_array_equal(rows[i], expected)
        np.testing.assert_array_equal(distances[i], d2[order] / 256)
        np.testing.assert_array_equal(gathered[i], attribute[expected])
