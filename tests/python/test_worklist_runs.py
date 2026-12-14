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
