import numpy as np
import taichi_forge as ti

from tests import test_utils


@test_utils.test(arch=[ti.cuda, ti.vulkan])
def test_cooperative_scan():
    width = 128
    result = ti.Vector.field(4, ti.i32, shape=256)

    @ti.kernel
    def run():
        ti.loop_config(block_dim=width)
        for i in range(256):
            x = ti.select(i < 141, i % 7, 0)
            p, n = ti.algorithms.workgroup_exclusive_sum(x, width)
            q, m = ti.algorithms.workgroup_exclusive_sum(1, width)
            result[i] = ti.Vector([p, n, q, m])

    run()
    x = np.arange(256) % 7
    x[141:] = 0
    for begin in (0, 128):
        y = x[begin : begin + 128]
        np.testing.assert_array_equal(
            result.to_numpy()[begin : begin + 128],
            np.stack(
                [
                    np.cumsum(y) - y,
                    np.full(128, y.sum()),
                    np.arange(128),
                    np.full(128, 128),
                ],
                axis=1,
            ),
        )


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_reserve_runs():
    values = ti.field(ti.i32, shape=91)
    state = ti.field(ti.i32, shape=2)
    attempted = ti.field(ti.i32, shape=())
    overflow = ti.field(ti.i32, shape=())
    direct = ti.field(ti.i32, shape=512)

    @ti.kernel
    def run():
        for i in range(512):
            n = 2 * (1 + i % 3)
            start = ti.algorithms.device_worklist_reserve(
                values, state, attempted, overflow, 91, n
            )
            if start < 0:
                direct[i] = 1
            else:
                for k in range(n):
                    values[start + k] = i

    values.fill(-1)
    run()
    end = state[0]
    assert 86 <= end <= 90 and state[1] == overflow[None] == 1
    assert attempted[None] == sum(2 * (1 + i % 3) for i in range(512))
    data = values.to_numpy()
    assert np.all(data[end:] == -1)
    ids = np.arange(512)
    counts = 2 * (1 + ids % 3)
    np.testing.assert_array_equal(
        np.bincount(data[:end], minlength=512) + direct.to_numpy() * counts, counts
    )
    for i in np.unique(data[:end]):
        assert np.ptp(np.flatnonzero(data == i)) == counts[i] - 1


@test_utils.test(arch=[ti.cuda, ti.vulkan])
def test_ranked_graph():
    cap = 2049
    keys, values = ti.ndarray(ti.i32, cap), ti.ndarray(ti.i32, cap)
    count = ti.ndarray(ti.i32, 1)
    plan = ti.algorithms.prepare_sort(keys, values, count=count, rank_width=16)
    assert plan.report()["merge_passes"] == 8
    b = ti.graph.GraphBuilder()
    b.append_native(plan.record(), admission="auto")
    graph = b.compile()
    x = np.arange(cap, dtype=np.int32) % 11
    x[:5] = [1, 0, 1, 0, 9]
    ids = np.arange(cap, dtype=np.int32)[::-1].copy()
    ids[:5] = [3, 2, 0, 1, 4]
    for n in (4, cap, 129, 0, cap + 1):
        keys.from_numpy(x)
        values.from_numpy(ids)
        count.from_numpy(np.array([n], np.int32))
        graph.run({})
        order = np.arange(cap)
        if n <= cap:
            order[:n] = np.argsort(x[:n], kind="stable")
        np.testing.assert_array_equal(values.to_numpy(), ids[order])
        np.testing.assert_array_equal(keys.to_numpy(), x[order])
