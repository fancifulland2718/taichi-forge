import numpy as np
import taichi_forge as ti

from tests import test_utils


@ti.kernel
def _reserve_tiles(
    values: ti.types.ndarray(ti.i32, 1),
    extent: ti.types.ndarray(ti.i32, 1),
    overflow: ti.types.ndarray(ti.i32, 0),
    capacity: ti.i32,
    cursor: ti.types.ndarray(ti.i32, 0),
    amount: ti.i32,
):
    cursor[None] = 0
    for i in range(9):
        row = ti.algorithms.device_worklist_reserve(
            values, extent, cursor, overflow, capacity, amount
        )
        if row >= 0:
            for j in range(amount):
                values[row + j] = i


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_direct_worklist_whole_runs():
    work = ti.algorithms.DeviceWorklist(
        17, ti.i32, telemetry=False, transition_mode="direct"
    )
    cursor = ti.ndarray(ti.i32, shape=())
    for amount in (3, 21, 1):
        work.prepare_next()
        _reserve_tiles(*work.append_arguments(), cursor, amount)
        work.commit_next()
        snapshot = work.snapshot()
        assert snapshot.extent.count == min(9, 17 // amount) * amount
        assert snapshot.extent.overflow == (9 * amount > 17)
        assert cursor[None] == 9 * amount
        a = snapshot.values.reshape(-1, amount)
        assert (a == a[:, :1]).all()
        assert len(np.unique(a)) == len(a)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_worklist_reserve_prefix():
    cursor = ti.field(ti.i64, shape=())
    rows = ti.field(ti.i32, shape=18)

    @ti.kernel
    def fill():
        for i in range(9):
            start, n = ti.algorithms.device_worklist_reserve_prefix(cursor, 17, 3)
            for j in range(n):
                rows[start + j] = i

    @ti.kernel
    def take(cap: ti.i32, amount: ti.i32) -> ti.math.ivec2:
        start, n = ti.algorithms.device_worklist_reserve_prefix(cursor, cap, amount)
        return ti.Vector([start, n])

    rows.fill(-1)
    fill()
    a = rows.to_numpy()
    assert cursor[None] == 27 and a[-1] == -1 and np.all(a[:17] >= 0)
    assert sorted(np.unique(a[:17], return_counts=True)[1]) == [2, 3, 3, 3, 3, 3]
    for cap, request, expected in [(17, 0, [0, 0]), (-1, 1, [-1, 0]), (1, -1, [-1, 0])]:
        np.testing.assert_array_equal(take(cap, request), expected)
    assert cursor[None] == 27
    cursor[None] = 2**32 + 1
    np.testing.assert_array_equal(take(17, 9), [17, 0])
    assert cursor[None] == 2**32 + 10


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_worklist_reserve_prefix_i32():
    cursor = ti.field(ti.i32, shape=())

    @ti.kernel
    def reserve() -> ti.math.ivec2:
        start, count = ti.algorithms.device_worklist_reserve_prefix(cursor, 4, 7)
        return ti.Vector([start, count])

    np.testing.assert_array_equal(reserve(), [0, 4])
    assert cursor[None] == 7
