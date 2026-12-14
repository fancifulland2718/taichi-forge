import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._index.overlap_pairs import BoxRows, OverlapPairs

from tests import test_utils
from tests.python.test_geometry import ARCHS


def boxes(data, labels, worlds):
    x = ti.Vector.field(3, ti.f32, shape=2 * worlds * len(labels))
    x.from_numpy(np.tile(np.asarray(data, "f").reshape(-1, 3), (worlds, 1)))
    return BoxRows(x, labels, ti.field(ti.i32, shape=worlds))


@test_utils.test(arch=ARCHS, fast_math=False)
def test_closed_join():
    a = boxes([[[0] * 3, [1] * 3], [[1] * 3, [2] * 3], [[0] * 3, [2] * 3]], [[3, 7], [1, 7], [1, 4]], 2)
    b = boxes([[[1] * 3, [1] * 3], [[9] * 3, [10] * 3]], [[9, 2], [9, 3]], 2)
    for indexed in (False, True):
        q = OverlapPairs(a, capacity=5, indexed=indexed, order=np.arange(6)[::-1])
        q.run()
        np.testing.assert_array_equal(q.report(), [1, 6])
        with pytest.raises(OverflowError):
            q.require()
        r = OverlapPairs(a, capacity=6, indexed=indexed, order=np.arange(6)[::-1])
        r.run()
        assert r.require() == 6
        np.testing.assert_array_equal(r.offset.to_numpy(), [0, 0, 1, 3, 3, 4, 6])
        assert sorted(map(tuple, r.rows.to_numpy())) == [(1, 0), (2, 0), (2, 1), (4, 3), (5, 3), (5, 4)]
        j = OverlapPairs(a, b, capacity=6, indexed=indexed)
        j.count()
        b.version[1] += 1
        j.emit()
        with pytest.raises(ValueError):
            j.require()
        j.run()
        assert j.require() == 6
        np.testing.assert_array_equal(j.rows.to_numpy()[:, 1], [0, 0, 0, 2, 2, 2])
        b.version[0] += 1
        with pytest.raises(ValueError):
            j.require()
    b.boxes.fill(20.0)
    b.version.fill(3)
    empty = OverlapPairs(a, b, capacity=0, indexed=True)
    empty.run()
    assert empty.require() == 0
