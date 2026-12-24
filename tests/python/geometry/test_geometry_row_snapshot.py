import numpy as np
import pytest
import taichi_forge as ti

from benchmarks.geometry_row_snapshot import Snapshot
from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


@test_utils.test(arch=ARCHS)
def test_checked_snapshot():
    mask = ti.field(ti.i32, shape=9)
    ids = ti.field(ti.i32, shape=9)
    v = ti.Vector.field(3, ti.f32, shape=9)
    count = [ti.field(ti.i32, shape=()) for _ in range(2)]
    order = [ti.field(ti.i32, shape=4) for _ in range(2)]

    def reader(i, limit=3):
        base = 1 + i * 4
        return Snapshot(
            mask, base, 4, count[i], order[i], [(ids, base), (v, base)], limit=limit
        )

    a, b = reader(0), reader(1)
    keys = np.arange(9, dtype="i") + 2**25
    ids.from_numpy(keys)
    f = np.arange(27, dtype="f").reshape(9, 3)
    f[1:4, 0] = [1, 2**-55, -1]
    f[2, 1] = -0.0
    v.from_numpy(f)
    flags = np.array([1, 1, 1, 1, 0, 0, 1, 0, 1], "i")
    mask.from_numpy(flags)
    count[0][None] = 3
    count[1][None] = 2
    order[0].from_numpy(np.array([0, 2, 1, 99], "i"))
    order[1].from_numpy(np.array([3, 1, 88, 99], "i"))

    def check(r, base, method, reason=None):
        idx, cols, why, payload = r.read(method)
        assert why == reason
        active = np.flatnonzero(flags[base : base + 4])
        np.testing.assert_array_equal(idx, active)
        np.testing.assert_array_equal(cols[0], keys[active + base])
        np.testing.assert_array_equal(cols[1].view("i"), f[active + base].view("i"))
        return cols, payload

    for method in ("full", "bounded", "prefix"):
        check(a, 1, method)
        check(b, 5, method)
    old, size = check(a, 1, "bounded")
    assert size == 4 * 5 * 4
    assert check(b, 5, "prefix")[1] == 4 + 3 * 5 * 4
    assert check(reader(0, 2), 1, "bounded", "overflow")[1] == (3 + 5) * 5 * 4

    # Sorting before host reduction matters even in double precision.
    def reduce(values):
        value = np.zeros(1)
        np.add.at(value, [0, 0, 0], values.astype(float))
        return value[0]

    assert reduce(old[1][:, 0]) == 0
    assert reduce(old[1][[0, 2, 1], 0]) == 2**-55
    for bad in ([0, 1, 1, 2], [0, 1, 3, 2], [0, -1, 2, 3], [0, 1, 4, 2]):
        order[0].from_numpy(np.array(bad, "i"))
        check(a, 1, "bounded", "membership")
        check(a, 1, "prefix", "membership")
    for bad in (-1, 0, 2, 5):
        count[0][None] = bad
        check(a, 1, "bounded", "count")
        check(a, 1, "prefix", "count")
    # Same count, new membership and new values. The stale list fails
    # even though every index is unique and within capacity.
    flags[1], flags[4] = 0, 1
    mask.from_numpy(flags)
    f[1:5] += 10
    v.from_numpy(f)
    count[0][None] = 3
    order[0].from_numpy(np.arange(4, dtype="i"))
    check(a, 1, "bounded", "membership")
    order[0].from_numpy(np.array([3, 2, 1, 0], "i"))
    check(a, 1, "bounded")
    flags[1:5] = 0
    mask.from_numpy(flags)
    count[0][None] = 0
    for method in ("full", "prefix", "bounded"):
        check(a, 1, method)
        check(b, 5, method)
    assert old[1][0, 0] == 1
    with pytest.raises(ValueError):
        Snapshot(mask, 6, 4, count[0], order[0], [(v, 1)], limit=1)
    with pytest.raises(ValueError):
        Snapshot(mask, 1, 4, count[0], order[0], [(v, -1)], limit=1)


def test_retired_runtime():
    ti.init(arch=ti.cpu, enable_fallback=False)
    mask = ti.field(ti.i32, shape=2)
    n = ti.field(ti.i32, shape=())
    order = ti.field(ti.i32, shape=2)
    reader = Snapshot(mask, 0, 2, n, order, [(mask, 0)], limit=1)
    reader.read()
    ti.reset()
    with pytest.raises(RuntimeError, match="retired"):
        reader.read("prefix")
