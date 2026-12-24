import warnings

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.profiler.kernel_profiler import get_default_kernel_profiler
from tests import test_utils
from tests.python.graph.test_graph_cuda_while_region import _require_conditional


@pytest.mark.parametrize(
    "route", ["direct", "flat", "while", "embedded_while", "nested_while"]
)
@test_utils.test(arch=ti.cuda, offline_cache=False, kernel_profiler=True)
def test_cuda_profiler_coverage_clear_replay_and_mixed(route, capsys):
    if "while" in route:
        _require_conditional()
    state = ti.field(ti.i32, shape=8192)
    tail = ti.field(ti.i32, shape=())
    counter = ti.ndarray(ti.i32, shape=1)
    predicate = ti.ndarray(ti.i32, shape=1)

    @ti.kernel
    def reset_counter(c: ti.types.ndarray(ti.i32, 1)):
        c[0] = 0

    @ti.kernel
    def condition(
        p: ti.types.ndarray(ti.i32, 1), c: ti.types.ndarray(ti.i32, 1), limit: ti.i32
    ):
        p[0] = ti.cast(c[0] < limit, ti.i32)

    @ti.kernel
    def payload():
        for i in state:
            state[i] += 1

    @ti.kernel
    def advance(c: ti.types.ndarray(ti.i32, 1)):
        c[0] += 1

    @ti.kernel
    def finish():
        tail[None] += 1

    pc = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "counter", ti.i32, ndim=1)
    pp = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "predicate", ti.i32, ndim=1)
    limit = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "limit", ti.i32)
    builder = ti.graph.GraphBuilder()
    step = (
        builder.create_sequential()
        if route in ("embedded_while", "nested_while")
        else builder
    )
    step.dispatch(reset_counter, pc)
    if "while" in route:
        cond, body = builder.create_sequential(), builder.create_sequential()
        cond.dispatch(condition, pp, pc, limit)
        body.dispatch(payload)
        body.dispatch(advance, pc)
        step.while_loop(
            cond,
            body,
            predicate=pp,
            counter=pc,
            max_iterations=4,
            masked_execution=True,
            lowering_mode="native_required",
            name="coverage",
        )
    else:
        for _ in range(3):
            step.dispatch(payload)
            step.dispatch(advance, pc)
    step.dispatch(finish)
    if route == "embedded_while":
        builder.append(step)
    if route == "nested_while":
        outer_counter, outer_predicate = (ti.ndarray(ti.i32, shape=1) for _ in range(2))
        oc = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "outer_counter", ti.i32, ndim=1)
        op = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "outer_predicate", ti.i32, ndim=1)
        outer_cond, outer_body = builder.create_sequential(), step
        outer_cond.dispatch(
            condition,
            op,
            oc,
            ti.graph.Arg(ti.graph.ArgKind.SCALAR, "outer_limit", ti.i32),
        )
        outer_body.dispatch(advance, oc)
        builder.dispatch(reset_counter, oc)
        builder.while_loop(
            outer_cond,
            outer_body,
            predicate=op,
            counter=oc,
            max_iterations=3,
            masked_execution=True,
            lowering_mode="native_required",
            name="outer_coverage",
        )
    graph = builder.compile()

    def run(iterations):
        if route == "direct":
            reset_counter(counter)
            for _ in range(3):
                payload()
                advance(counter)
            finish()
        else:
            args = {"counter": counter}
            if "while" in route:
                args.update(predicate=predicate, limit=iterations)
            if route == "nested_while":
                args.update(
                    outer_counter=outer_counter,
                    outer_predicate=outer_predicate,
                    outer_limit=2,
                )
            graph.run(args)

    assert ti.profiler.set_kernel_profiler_toolkit("default")
    run(3)
    ti.sync()
    for iterations in (3, 1, 0):
        state.fill(0)
        tail[None] = 0
        ti.sync()
        ti.profiler.clear_kernel_profiler_info()
        empty = ti.profiler.get_kernel_profiler_coverage()
        assert empty.complete and empty.recorded_tasks == 0
        assert empty.backend_graph_launches == 0
        for _ in range(5):
            run(iterations)
        ti.sync()
        coverage = ti.profiler.get_kernel_profiler_coverage()
        assert coverage == ti.profiler.get_kernel_profiler_coverage()
        if route == "direct":
            assert coverage.status == "complete" and coverage.complete
            assert coverage.backend_graph_launches == 0
            assert ti.profiler.query_kernel_profiler_info("payload").counter == 15
            assert ti.profiler.get_kernel_profiler_total_time() > 0
        else:
            assert coverage.status == "partial" and not coverage.complete
            assert coverage.backend_graph_launches >= 5
            assert coverage.recorded_graphs == coverage.backend_graph_launches
            assert coverage.recorded_tasks == 0
            assert coverage.graph_time_seconds > 0
            summary = ti.profiler.kernel_profiler_summary(include_records=True)
            assert summary["coverage"]["total_time_complete"]
            assert not summary["coverage"]["complete"]
            assert summary["replay_path"] == "native_replay_observed"
            assert all(row["kind"] == "graph_replay" for row in summary["records"])
            assert summary["sum_ms"] == pytest.approx(coverage.graph_time_seconds * 1000)
            assert coverage.total_time_complete
            assert coverage.reasons == ("cuda_graph_node_timing_unavailable",)
            total = ti.profiler.get_kernel_profiler_total_time()
            assert total == pytest.approx(coverage.graph_time_seconds)
            assert (
                ti.profiler.query_kernel_profiler_info("__cuda_graph_replay__").counter
                == coverage.recorded_graphs
            )
            with pytest.warns(RuntimeWarning, match="not zero execution time"):
                assert ti.profiler.query_kernel_profiler_info("payload").counter == 0
            with warnings.catch_warnings(record=True) as caught:
                assert ti.profiler.query_kernel_profiler_info("payload").counter == 0
                ti.profiler.get_kernel_profiler_total_time()
            assert not caught  # Warn once per coverage reason and clear interval.
            ti.profiler.print_kernel_profiler_info()
            ti.profiler.print_kernel_profiler_info("trace")
            printed = capsys.readouterr().out
            assert "coverage: partial" in printed
            assert "CUDA Graph aggregate timing:" in printed
        # Read back only after coverage queries, since accessor kernels are timed.
        count = iterations if "while" in route else 3
        repeats = 10 if route == "nested_while" else 5
        np.testing.assert_array_equal(state.to_numpy(), np.full(8192, repeats * count))
        assert tail[None] == repeats
        assert counter.to_numpy()[0] == count
        if route != "direct":
            payload()
            mixed = ti.profiler.get_kernel_profiler_coverage()
            assert mixed.status == "partial" and not mixed.complete
            assert mixed.total_time_complete
            assert mixed.recorded_graphs == coverage.recorded_graphs
            assert mixed.graph_time_seconds == coverage.graph_time_seconds
            assert ti.profiler.query_kernel_profiler_info("payload").counter == 1
            assert ti.profiler.get_kernel_profiler_total_time() > 0


@test_utils.test(arch=[ti.cpu, ti.vulkan], offline_cache=False, kernel_profiler=True)
def test_direct_profiler_coverage_and_missing_statistics(monkeypatch):
    value = ti.field(ti.i32, shape=())

    @ti.kernel
    def increment():
        value[None] += 1

    increment()
    ti.sync()
    coverage = ti.profiler.get_kernel_profiler_coverage()
    assert coverage.complete and coverage.recorded_tasks > 0
    profiler = get_default_kernel_profiler()
    monkeypatch.setattr(profiler, "_coverage_snapshot", lambda: None)
    assert profiler.get_coverage().status == "unknown"
    with pytest.warns(
        RuntimeWarning, match="runtime_submission_statistics_unavailable"
    ):
        profiler.query_info("increment")


def test_profiler_coverage_disabled_and_new_program():
    ti.reset()
    assert not ti.profiler.get_kernel_profiler_coverage().complete
    try:
        for _ in range(2):
            ti.init(arch=ti.cpu, kernel_profiler=True, offline_cache=False)
            coverage = ti.profiler.get_kernel_profiler_coverage()
            assert coverage.complete and coverage.backend_graph_launches == 0
            assert coverage.recorded_tasks == 0
            ti.reset()
        assert ti.profiler.get_kernel_profiler_coverage().status == "disabled"
        ti.init(arch=ti.cpu, kernel_profiler=False)
        summary = ti.profiler.kernel_profiler_summary(include_records=True)
        assert summary["window_state"] == "disabled" and summary["sum_ms"] is None
        assert summary["coverage"]["backend"] in ("x64", "arm64")
        assert summary["records"] == []
    finally:
        ti.reset()


@test_utils.test(arch=ti.cuda, offline_cache=False, kernel_profiler=True)
def test_profiler_coverage_marks_native_submissions():
    values = ti.ndarray(ti.i32, shape=4)
    values.from_numpy(np.array([3, 1, 2, 1], dtype=np.int32))
    with ti.algorithms.prepare_sort(values) as plan:
        plan.run()
        ti.sync()
        ti.profiler.clear_kernel_profiler_info()
        plan.run()
        ti.sync()
        coverage = ti.profiler.get_kernel_profiler_coverage()
        assert not coverage.complete
        assert coverage.native_submissions > 0
        assert "native_submission_timing_not_qualified" in coverage.reasons
        with pytest.warns(
            RuntimeWarning, match="native_submission_timing_not_qualified"
        ):
            ti.profiler.get_kernel_profiler_total_time()
    np.testing.assert_array_equal(values.to_numpy(), [1, 1, 2, 3])


@pytest.mark.parametrize("arch", [ti.cpu, ti.cuda, ti.vulkan])
def test_periodic_sampling_reset_and_unscaled_summary(arch, monkeypatch, capsys):
    if arch not in test_utils.expected_archs() or not ti.lang.misc.is_arch_supported(arch):
        pytest.skip("backend unavailable")
    monkeypatch.setenv("TI_KERNEL_PROFILER_SAMPLE_EVERY", "3")
    ti.init(arch=arch, kernel_profiler=True, offline_cache=False, enable_fallback=False)
    try:
        state = ti.field(ti.i32, shape=())

        @ti.kernel
        def advance():
            state[None] += 1

        advance()
        for _ in range(2):
            ti.profiler.clear_kernel_profiler_info()
            empty = ti.profiler.kernel_profiler_summary()
            assert empty["window_state"] == "empty" and empty["sum_ms"] is None
            assert empty["coverage"]["sampling_opportunities"] == 0
            ti.profiler.print_kernel_profiler_info("trace")
            with ti.profiler.dispatch_label("private/{sweep}"):
                for _ in range(9):
                    advance()
            summary = ti.profiler.kernel_profiler_summary()
            syncs = ti.runtime.stats().synchronization.program_syncs
            assert summary == ti.profiler.kernel_profiler_summary()
            assert ti.runtime.stats().synchronization.program_syncs == syncs
            assert summary["coverage"]["recorded_tasks"] == 3
            assert summary["coverage"]["sample_every"] == 3
            assert summary["coverage"]["sampling_opportunities"] == 9
            raw = ti.profiler.kernel_profiler_summary(include_records=True)
            assert raw["recorded_intervals"] == len(raw["records"]) == 3
            assert raw["window_state"] == "recorded"
            assert sum(row["duration_ms"] for row in raw["records"]) == pytest.approx(summary["sum_ms"])
            assert all("name" not in row for row in raw["records"])
            if arch == ti.vulkan:
                assert 0 < raw["timestamp_valid_bits"] <= 64 and raw["timestamp_period_ns"] > 0
            assert not summary["coverage"]["total_time_complete"]
            assert "periodic_sampling" in summary["coverage"]["reasons"]
            assert "name" not in summary["intervals"][0]
            assert summary["sum_ms"] == summary["intervals"][0]["sum_ms"]
            ti.profiler.print_kernel_profiler_info("trace")
            printed = capsys.readouterr().out
            assert "start.time" not in printed and "private/{sweep}" in printed
        assert state[None] == 19
    finally:
        ti.reset()


@pytest.mark.parametrize("stride", [2, 16])
def test_even_sampling_period_reaches_alternating_tasks(monkeypatch, stride):
    if ti.cpu not in test_utils.expected_archs():
        pytest.skip("CPU excluded")
    monkeypatch.setenv("TI_KERNEL_PROFILER_SAMPLE_EVERY", str(stride))
    ti.init(arch=ti.cpu, kernel_profiler=True, offline_cache=False)
    try:
        state = ti.field(ti.i32, shape=())

        @ti.kernel
        def first():
            state[None] += 1

        @ti.kernel
        def second():
            state[None] += 2

        first()
        second()
        ti.profiler.clear_kernel_profiler_info()
        for _ in range(16):
            first()
            second()
        summary = ti.profiler.kernel_profiler_summary(include_names=True)
        assert summary["coverage"]["sampling_opportunities"] == 32
        assert summary["coverage"]["recorded_tasks"] == 32 // stride
        assert len(summary["intervals"]) == 2
        # Repeating an identical tiny window always selects its first slot.
        # Only a continuous window allows the sampling phase to advance.
        for _ in range(5):
            ti.profiler.clear_kernel_profiler_info()
            first()
            second()
            short = ti.profiler.kernel_profiler_summary(include_names=True)
            assert short["coverage"]["sampling_opportunities"] == 2
            assert len(short["intervals"]) == 1 and "first" in short["intervals"][0]["name"]
        assert state[None] == 66
    finally:
        ti.reset()


@test_utils.test(arch=ti.cuda, offline_cache=False, kernel_profiler=True)
def test_native_provider_prevents_total_coverage_of_mixed_replay():
    state = ti.field(ti.i32, shape=())
    keys = ti.ndarray(ti.i32, shape=4)
    keys.from_numpy(np.array([3, 1, 2, 1], dtype=np.int32))

    @ti.kernel
    def advance():
        state[None] += 1

    builder = ti.graph.GraphBuilder()
    builder.dispatch(advance)
    builder.dispatch(advance)
    graph = builder.compile()
    with ti.algorithms.prepare_sort(keys) as plan:
        graph.run({})
        advance()
        plan.run()
        ti.sync()
        ti.profiler.clear_kernel_profiler_info()
        graph.run({})
        advance()
        plan.run()
        summary = ti.profiler.kernel_profiler_summary(include_records=True)
        coverage = summary["coverage"]
        assert coverage["recorded_graphs"] == coverage["backend_graph_launches"] == 1
        assert coverage["recorded_tasks"] >= 1 and coverage["native_submissions"] > 0
        assert not coverage["complete"] and not coverage["total_time_complete"]
        assert "native_submission_timing_not_qualified" in coverage["reasons"]
        assert sum(row["duration_ms"] for row in summary["records"]) == pytest.approx(summary["sum_ms"])
        assert state[None] == 6
    np.testing.assert_array_equal(keys.to_numpy(), [1, 1, 2, 3])
