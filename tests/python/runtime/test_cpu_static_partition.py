"""CPU partitions eliminate empty work without specializing call values."""

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=ti.cpu, cpu_max_num_threads=4, offline_cache=False)
def test_legacy_adaptive_flag_does_not_mutate_global_configuration(monkeypatch):
    from taichi_forge.lang import misc

    messages = []
    monkeypatch.setattr(misc._logging, "warn", messages.append)

    @ti.kernel
    def run() -> ti.i32:
        value = 0
        ti.loop_config(block_dim_adaptive=False, parallelize=2)
        for i in range(17):
            value += i
        return value

    assert run() == 136
    assert len(messages) == 1 and "has no effect" in messages[0]
    assert ti.lang.impl.current_cfg().cpu_block_dim_adaptive
    assert run() == 136
    assert len(messages) == 1  # Never warn from the warm execution path.


@test_utils.test(arch=ti.cpu, cpu_max_num_threads=16, offline_cache=False)
def test_static_chunks_preserve_parallelize_and_dynamic_calls():
    output = ti.ndarray(ti.i32, 1025)

    @ti.kernel
    def fixed(out: ti.types.ndarray(ti.i32, 1)):
        ti.loop_config(parallelize=4)
        for i in range(-17, 1008):
            out[i + 17] = i * 3

    @ti.kernel
    def dynamic(out: ti.types.ndarray(ti.i32, 1), end: ti.i32):
        ti.loop_config(parallelize=4)
        for i in range(-17, end):
            out[i + 17] = i * 3

    fixed(output)
    ti.profiler.set_cpu_scheduler_telemetry(True, reset=True)
    try:
        fixed(output)
        stats = ti.profiler.query_cpu_scheduler_telemetry()
        assert stats["tasks_requested"] == 3
        assert stats["tasks_completed"] == 3
        assert stats["max_requested_threads"] == 4
    finally:
        ti.profiler.set_cpu_scheduler_telemetry(False)
    expected = np.arange(-17, 1008, dtype=np.int32) * 3
    np.testing.assert_array_equal(output.to_numpy(), expected)
    for end in (-17, -16, 512, 1008):
        output.fill(-91)
        dynamic(output, end)
        reference = np.full(1025, -91, dtype=np.int32)
        reference[:end + 17] = expected[:end + 17]
        np.testing.assert_array_equal(output.to_numpy(), reference)


@pytest.mark.parametrize("use_sqrt,shared,expected_tasks", [(True, False, 8), (False, False, 1), (True, True, 1)])
@test_utils.test(arch=ti.cpu, cpu_max_num_threads=8, offline_cache=False)
def test_partition_static_nested_math(use_sqrt, shared, expected_tasks):
    output = ti.field(ti.f32, shape=257)
    total = ti.field(ti.i32, shape=())

    @ti.kernel
    def evaluate():
        for i in range(-5, 252):
            value = 0.0
            for j in range(512):
                x = ti.cast(j + 1 + (i + 5) % 7, ti.f32)
                if ti.static(use_sqrt):
                    x = ti.sqrt(x)
                value += x
            output[i + 5] = value
            if ti.static(shared):
                total[None] += 1

    evaluate()
    total.fill(0)
    ti.profiler.set_cpu_scheduler_telemetry(True, reset=True)
    try:
        evaluate()
        stats = ti.profiler.query_cpu_scheduler_telemetry()
        assert stats["tasks_requested"] == stats["tasks_completed"] == expected_tasks
    finally:
        ti.profiler.set_cpu_scheduler_telemetry(False)
    x = np.arange(1, 513, dtype=np.float32) + (np.arange(257) % 7).astype(np.float32)[:, None]
    expected = (np.sqrt(x) if use_sqrt else x).sum(axis=1)
    np.testing.assert_allclose(output.to_numpy(), expected, rtol=2e-6)
    assert total[None] == (257 if shared else 0)


@test_utils.test(arch=ti.cpu, cpu_max_num_threads=16, offline_cache=False)
def test_static_reduction_and_serial_side_effects(tmp_path):
    @ti.kernel
    def sum_range(out: ti.types.ndarray(ti.i32, 1)):
        out[0] = 9
        for i in range(-17, 1008):
            ti.atomic_add(out[0], i)
        ti.loop_config(serialize=True)
        for i in range(3):
            out[0] = out[0] * 2 + i

    expected = 9 + sum(range(-17, 1008))
    for i in range(3):
        expected = expected * 2 + i
    output = ti.ndarray(ti.i32, 1)
    sum_range(output)
    np.testing.assert_array_equal(output.to_numpy(), [expected])
    builder = ti.graph.GraphBuilder()
    builder.dispatch(sum_range, ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "out", ti.i32, ndim=1))
    graph = builder.compile()
    graph.run(dict(out=output))
    np.testing.assert_array_equal(output.to_numpy(), [expected])
    module = ti.aot.Module()
    module.add_execution_plan("sum", graph)
    archive = tmp_path / "sum.tcm"
    module.archive(str(archive))
    with ti.aot.borrow_runtime() as runtime, runtime.load_module(archive) as loaded:
        target = runtime.ndarray("i32", (1,))
        try:
            with loaded.prepare_execution("sum", dict(out=target)) as call:
                call()
                call()
            np.testing.assert_array_equal(np.frombuffer(target.read(), np.int32), [expected])
        finally:
            target.close()
    graph.close()


@test_utils.test(arch=ti.cpu, cpu_max_num_threads=8, offline_cache=False)
def test_dynamic_chunks_track_device_bounds_and_empty_replay():
    rows = ti.ndarray(ti.i32, 8192)
    bounds = ti.ndarray(ti.i32, 2)

    @ti.kernel
    def write(a: ti.types.ndarray(ti.i32, 1), span: ti.types.ndarray(ti.i32, 1)):
        for i in range(span[0], span[1]):
            a[i + 17] = i

    builder = ti.graph.GraphBuilder()
    kind = ti.graph.ArgKind.NDARRAY
    builder.dispatch(write, ti.graph.Arg(kind, "a", ti.i32, ndim=1), ti.graph.Arg(kind, "span", ti.i32, ndim=1))
    graph = builder.compile()
    try:
        binding = graph.bind(dict(a=rows, span=bounds))
        for run in (lambda: write(rows, bounds), lambda: graph.run(binding)):
            for begin, length, tasks in (
                (5, -1, 0), (-17, 0, 0), (3, 1, 1), (-4, 512, 1), (0, 513, 2),
                (2, 1025, 3), (-17, 8192, 8), (11, 0, 0), (2**31 - 1, 0, 0),
            ):
                bounds.from_numpy(np.array([begin, begin + length], np.int32))
                rows.fill(-100)
                ti.sync()
                ti.profiler.set_cpu_scheduler_telemetry(True, reset=True)
                try:
                    run()
                    ti.sync()
                    stats = ti.profiler.query_cpu_scheduler_telemetry()
                finally:
                    ti.profiler.set_cpu_scheduler_telemetry(False)
                assert stats["jobs_submitted"] == int(tasks > 0)
                assert stats["tasks_requested"] == stats["tasks_completed"] == tasks
                expected = np.full(8192, -100, np.int32)
                if length > 0:
                    expected[begin + 17:begin + 17 + length] = np.arange(begin, begin + length)
                np.testing.assert_array_equal(rows.to_numpy(), expected)
    finally:
        graph.close()
