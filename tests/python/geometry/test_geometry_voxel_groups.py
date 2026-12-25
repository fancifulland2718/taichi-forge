import numpy as np
import pytest
import taichi_forge as ti

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


def check_groups(index, points, groups, sources):
    result = index.voxel_groups()
    cells = np.floor(points.astype(np.float64) / index.width).astype(np.int32)
    expected = {}
    for i, cell in enumerate(cells):
        key = (groups[i], *cell)
        expected.setdefault(key, []).append(i)
    np.testing.assert_array_equal(result.keys, list(expected))
    np.testing.assert_array_equal(result.keys[result.inverse], np.column_stack((groups, cells)))
    np.testing.assert_array_equal(result.sources, sources)
    assert result.offsets[0] == 0 and result.offsets[-1] == len(points)
    for v, rows in enumerate(expected.values()):
        np.testing.assert_array_equal(result.members[result.offsets[v] : result.offsets[v + 1]], rows)
    for array in result:
        assert array.dtype == np.int32 and not array.flags.writeable
    return result


@test_utils.test(arch=ARCHS, fast_math=False)
def test_voxel_full_keys_and_first_occurrence():
    # Every point hashes to the same bucket, even across signed groups.
    x = np.zeros((9, 3), "f")
    x[:, 0] = [1.25, -1, 1, -0.0, -0.5, 1, 1.5, np.nextafter(np.float32(-1), np.float32(-2)), -1]
    x[6, 2] = 1
    g = np.array([3, 3, 3, -7, 3, -7, 3, 3, -7], "i")
    ids = np.array([9, -2, -3, 1, 0, -3, 2, 8, -2], "i")
    m = ti.geometry.RadiusIndex(len(x), 3, 0.75, buckets=1)
    assert m.width == 1
    with pytest.raises(ValueError, match="invalid"):
        m.voxel_groups()
    m.rebuild(x, g, ids)
    first = check_groups(m, x, g, ids)
    np.testing.assert_array_equal(first.inverse, [0, 1, 0, 2, 1, 3, 4, 5, 6])
    order = np.array([7, 8, 4, 2, 6, 5, 0, 1, 3])
    m.rebuild(x[order], g[order], ids[order])
    second = check_groups(m, x[order], g[order], ids[order])
    np.testing.assert_array_equal(second.keys[second.inverse], first.keys[first.inverse[order]])
    np.testing.assert_array_equal(first.sources, ids)
    with pytest.raises(ValueError, match="duplicate"):
        m.rebuild(x, g, np.zeros_like(ids))
    with pytest.raises(ValueError, match="invalid"):
        m.voxel_groups()
    with pytest.raises(ValueError, match="f32"):
        m.rebuild(x.astype(float), g, ids)
    with pytest.raises(ValueError, match="invalid"):
        m.voxel_groups()


@test_utils.test(arch=ARCHS, fast_math=False)
def test_voxel_motion_rejection_and_recovery():
    x = np.array([[-0.25, 0], [0.5, 0], [3, 0]], "f")
    g, ids = np.zeros(3, "i"), np.array([2, 0, 1], "i")
    field = ti.Vector.field(2, ti.f32, shape=3)
    m = ti.geometry.RadiusIndex(3, 2, 1, capacity=2)
    m.rebuild(x, g, ids)
    assert m.cache() == 2
    saved = check_groups(m, x, g, ids)
    m.check(cached=True)
    x[0, 0] = 0.25
    bad = x.copy()
    bad[2, 1] = np.inf
    field.from_numpy(bad)
    with pytest.raises(ValueError, match="invalid"):
        m.move(field)
    with pytest.raises(ValueError, match="invalid"):
        m.voxel_groups()
    field.from_numpy(x)
    m.move(field)
    recovered = check_groups(m, x, g, ids)
    np.testing.assert_array_equal(recovered.inverse, [0, 0, 1])
    x[2, 0] = 0.75
    field.from_numpy(x)
    m.move(field)
    with pytest.raises(ValueError, match="capacity"):
        m.cache()
    with pytest.raises(ValueError, match="capacity"):
        m.voxel_groups()
    m.move(field)
    np.testing.assert_array_equal(check_groups(m, x, g, ids).offsets, [0, 3])
    np.testing.assert_array_equal(saved.inverse, [0, 1, 2])
    np.testing.assert_array_equal(recovered.inverse, [0, 0, 1])
