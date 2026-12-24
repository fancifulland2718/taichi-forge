import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._index.overlap_pairs import BoxRows, OverlapPairs

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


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
        q.rows.fill(-1)
        q.run()
        np.testing.assert_array_equal(q.report(), [1, 6])
        assert (q.rows.to_numpy() == -1).all()
        with pytest.raises(OverflowError):
            q.require()
        r = OverlapPairs(a, capacity=6, indexed=indexed, order=np.arange(6)[::-1])
        r.run()
        assert r.require() == 6
        np.testing.assert_array_equal(r.offset.to_numpy(), [0, 0, 1, 3, 3, 4, 6])
        assert sorted(map(tuple, r.rows.to_numpy())) == [(1, 0), (2, 0), (2, 1), (4, 3), (5, 3), (5, 4)]
        j = OverlapPairs(a, b, capacity=6, indexed=indexed)
        j.rows.fill(-1)
        j.count()
        b.version[1] += 1
        j.emit()
        np.testing.assert_array_equal(j.report(), [2, 6])
        assert (j.rows.to_numpy() == -1).all()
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


@test_utils.test(arch=ARCHS, fast_math=False)
def test_indexed_world_subtrees():
    # Each left row sees every enabled right row in its own world.
    # Keep the supplied (interleaved) order within that world.
    worlds = 5
    a = boxes([[[0] * 3, [20] * 3], [[3] * 3, [4] * 3]], [[2, 3], [7, 1]], worlds)
    for n in (1, 8, 11):
        p = np.broadcast_to(np.arange(n, dtype="f")[:, None, None], (n, 2, 3))
        b = boxes(p, np.column_stack((np.zeros(n, "i"), np.arange(n))), worlds)
        order = np.arange(b.size).reshape(worlds, n).T[::-1].ravel()
        q = OverlapPairs(a, b, capacity=a.size * n, indexed=True, order=order)

        def check(ordered):
            q.run()
            total = q.require()
            pairs = q.rows.to_numpy()[:total]
            offsets = q.offset.to_numpy()
            lo, hi = a.boxes.to_numpy().reshape(-1, 2, 3).transpose(1, 0, 2)
            right = b.boxes.to_numpy().reshape(-1, 2, 3)
            assert offsets[0] == 0 and offsets[-1] == total
            for i in range(a.size):
                rows = order[order // n == i // a.n]
                low, high = right[rows, 0], right[rows, 1]
                keep = (low <= high).all(1) & (low <= hi[i]).all(1) & (high >= lo[i]).all(1)
                expected = rows[keep]
                actual = pairs[offsets[i] : offsets[i + 1]]
                assert (actual[:, 0] == i).all()
                if not ordered:
                    expected = np.sort(expected)
                np.testing.assert_array_equal(actual[:, 1] if ordered else np.sort(actual[:, 1]), expected)

        check(True)
        if n == 11:
            # Invalidate a row and move another without changing the order.
            changed = b.boxes.to_numpy().reshape(-1, 2, 3)
            changed[n + 2, 0, 0] = np.nan
            changed[-1] = 3.0
            b.boxes.from_numpy(changed.reshape(-1, 3))
            b.version.fill(1)
            check(True)
            # Explicit Morton sorting can put several worlds in one subtree.
            q.tree.reorder(b.boxes)
            check(False)
