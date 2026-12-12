import hashlib
import json

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_trace_correlates_without_exporting_application_text(tmp_path):
    @ti.kernel
    def advance(x: ti.types.ndarray(ti.i32, ndim=1)):
        for i in x:
            x[i] += 1

    path = tmp_path / "trace.json"
    label = "sensitive/{run}/步"
    with ti.runtime.trace(path) as trace:
        x = ti.ndarray(ti.i32, 8)
        with ti.profiler.dispatch_label(label):
            advance(x)
        completion = ti.lang.impl.get_runtime().prog._record_runtime_completion()
        completion.wait()
        ti.sync()
    tasks = advance.task_manifest(x)
    before = ti.runtime.stats().synchronization
    report = ti.runtime.diagnostic_report(tasks=tasks, error=ValueError(label))
    assert ti.runtime.stats().synchronization == before
    assert report["statistics"]["program_domain"] == trace.summary.program_domain
    assert report["last_allocated_sequence"] > 0
    assert report["completions"]["failed"] == 0
    assert report["exception"] == {"type": "ValueError"}
    assert label not in json.dumps(report, ensure_ascii=False)
    assert tasks[0].task_name not in json.dumps(report)
    assert report["extension_file"]["bytes"] > 0
    text = path.read_text(encoding="utf-8")
    assert "sensitive" not in text
    events = json.loads(text)["traceEvents"]
    names = {event["name"] for event in events}
    assert {"runtime.ndarray.create", "runtime.kernel.prepare", "runtime.completion.record"} <= names
    calls = [event for event in events if event["name"] == "runtime.kernel.submit"]
    assert len(calls) == 1
    assert calls[0]["dur"] > 0
    assert calls[0]["args"]["specializationTag"] == report["tasks"][0]["specialization_tag"] != 0
    assert calls[0]["args"]["labelTag"] == ti.runtime.trace_tag(label)
    np.testing.assert_array_equal(x.to_numpy(), np.ones(8))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_report_after_fatal_error_never_admits_submission():
    prog = ti.lang.impl.get_runtime().prog
    prog._debug_inject_runtime_fault(-4, "private-op", "private-path")
    before = ti.runtime.fault_snapshot()
    report = ti.runtime.diagnostic_report(collect_profiler=True)
    assert ti.runtime.fault_snapshot() == before
    assert "private-op" not in json.dumps(report)
    assert "private-path" not in json.dumps(report)
    assert report["fault"]["first_fault"]["origin_confirmed"] is False
    assert "profiler" in report["unavailable"]
    full = ti.runtime.diagnostic_report(include_sensitive=True)
    assert full["fault"]["first_fault"]["message"] == "private-path"


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_check_names_the_failed_contract():
    values = ti.ndarray(ti.f32, 4)
    values.from_numpy(np.array([0, np.nan, np.inf, 3], dtype=np.float32))
    with pytest.raises(ti.TaichiAssertionError, match=r"velocity.*not_finite.*size=4.*count=2"):
        ti.algorithms.all_finite(values).assert_ok("velocity")
    indices = ti.ndarray(ti.i32, 4)
    indices.from_numpy(np.array([-1, 0, 1, 2], dtype=np.int32))
    with pytest.raises(ti.TaichiAssertionError, match=r"neighbors.*allowed=\[0, 2\).*count=2"):
        ti.algorithms.index_bounds_check(indices, upper=2).assert_ok("neighbors")
    ti.algorithms.index_bounds_check(indices, lower=-1, upper=3).assert_ok()


@test_utils.test(arch=ti.cpu, debug=True, offline_cache=False)
def test_failed_kernel_keeps_original_message_and_observation(tmp_path):
    @ti.kernel
    def verify(x: ti.i32):
        assert x > 0, "positive required"

    path = tmp_path / "failed.json"
    with pytest.raises(ti.TaichiAssertionError, match="positive required") as error:
        with ti.runtime.trace(path):
            verify(-1)
    assert "Observed during kernel call" in str(error.value)
    assert "test_execution_diagnostics.py" in str(error.value)
    events = json.loads(path.read_text(encoding="utf-8"))["traceEvents"]
    assert any(e["name"] == "runtime.kernel.submit" and e["args"]["failed"] for e in events)


def test_standalone_aot_report_has_no_artifact_path(tmp_path):
    from taichi_forge_runtime.aot import AotError, Runtime

    artifact = tmp_path / "do-not-share.tcm"
    artifact.write_bytes(b"test")
    with Runtime("cpu") as rt:
        report = rt.diagnostic_report(artifact=artifact, error=AotError("do-not-share", -4, "do-not-share"))
    assert report["exception"] == {"type": "AotError", "code": -4}
    assert report["artifact"]["sha256"] == hashlib.sha256(b"test").hexdigest()
    assert report["mode"] == "aot"
    assert "native_abi_revision" in report["build"]
    assert "do-not-share" not in json.dumps(report)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_graph_and_native_trace_have_distinct_scopes(tmp_path):
    counter = ti.field(ti.i32, shape=())

    @ti.kernel
    def tick():
        counter[None] += 1

    builder = ti.graph.GraphBuilder()
    builder.dispatch(tick, label="private-first")
    builder.dispatch(tick, label="private-second")
    graph = builder.compile()
    tasks = graph.task_manifest()
    keys = ti.ndarray(ti.i32, shape=4)
    keys.from_numpy(np.array([3, 1, 2, 1], dtype=np.int32))
    path = tmp_path / "graph.json"
    with ti.algorithms.prepare_sort(keys) as plan:
        plan.run()
        ti.sync()
        before = ti.runtime.stats().submission
        with ti.runtime.trace(path):
            graph.run({})
            plan.run()
            ti.sync()
        after = ti.runtime.stats().submission
    report = ti.runtime.diagnostic_report(tasks=tasks)
    assert {row["dispatch_index"] for row in report["tasks"]} == {0, 1}
    assert {row["label_tag"] for row in report["tasks"]} == {
        ti.runtime.trace_tag("private-first"),
        ti.runtime.trace_tag("private-second"),
    }
    assert "private-" not in json.dumps(report)
    assert "private-" not in path.read_text(encoding="utf-8")
    events = json.loads(path.read_text(encoding="utf-8"))["traceEvents"]
    runs = [e for e in events if e["name"] == "runtime.graph.run"]
    assert len(runs) == 1 and runs[0]["ph"] == "X"
    assert runs[0]["args"]["staticDispatches"] == 2
    native = [e for e in events if e["name"] == "runtime.native.submit"]
    assert len(native) == after.native_submissions - before.native_submissions == 1
    assert native[0]["ph"] == "X"
    assert counter[None] == 2
    np.testing.assert_array_equal(keys.to_numpy(), [1, 1, 2, 3])


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_frontend_error_preserves_the_original_reason():
    @ti.kernel
    def invalid():
        ti.static_assert(False, "invalid resource shape")

    with pytest.raises(ti.TaichiCompilationError) as error:
        invalid()
    assert "invalid resource shape" in str(error.value)
    assert "Observed during kernel compile" in str(error.value)
    assert "test_execution_diagnostics.py" in str(error.value)


@test_utils.test(arch=ti.cpu, kernel_profiler=True, offline_cache=False)
def test_collection_fault_is_reported_before_more_backend_queries(monkeypatch):
    prog = ti.lang.impl.get_runtime().prog

    def fail(**kwargs):
        prog._debug_inject_runtime_fault(-9, "private-wait", "private-original")
        raise RuntimeError("private-error")

    monkeypatch.setattr(ti.profiler, "kernel_profiler_summary", fail)
    monkeypatch.setattr(ti.profiler, "query_cpu_scheduler_telemetry", lambda: pytest.fail("post-fault access"))
    report = ti.runtime.diagnostic_report(collect_profiler=True, error=ValueError("primary"))
    assert report["exception"] == {"type": "ValueError"}
    assert report["fault"]["first_fault"]["backend_code"] == -9
    assert report["unavailable_reasons"]["profiler"] == "collection_failed"
    assert report["unavailable_reasons"]["statistics"] == "runtime_faulted"
    assert "private-" not in json.dumps(report)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_ticket_report_does_not_poll_or_reassign_an_old_sequence(monkeypatch):
    arch = ti.lang.impl.current_cfg().arch
    value = ti.field(ti.i32, shape=())

    @ti.kernel
    def tick():
        value[None] += 1

    builder = ti.graph.GraphBuilder()
    builder.dispatch(tick)
    graph = builder.compile()
    ticket = graph.submit({})
    with monkeypatch.context() as patch:
        patch.setattr(type(ticket), "wait", lambda self: pytest.fail("report waited"))
        patch.setattr(type(ticket), "done", lambda self: pytest.fail("report polled"))
        report = ti.runtime.diagnostic_report(ticket=ticket)
    assert report["ticket"]["same_program"] and not report["ticket"]["origin_confirmed"]
    assert report["program_domain"] == ticket.program_domain
    assert report["ticket"]["sequence"] == ticket.sequence
    ticket.wait()
    assert value[None] == 1
    ti.reset()
    ti.init(arch=arch, enable_fallback=False)
    fresh = ti.runtime.diagnostic_report(ticket=ticket)
    assert not fresh["ticket"]["same_program"]
    assert fresh["ticket"]["program_domain"] == report["program_domain"]


def test_aot_load_failure_keeps_code_but_hides_paths(tmp_path):
    from taichi_forge_runtime.aot import AotError, Runtime

    bad = tmp_path / "private-broken.tcm"
    bad.write_bytes(b"invalid archive")
    with Runtime("cpu") as rt:
        with pytest.raises(AotError) as exc:
            rt.load_module(bad)
        report = rt.diagnostic_report(artifact=bad, error=exc.value)
        assert report["exception"] == {"type": "AotError", "code": exc.value.code}
        assert exc.value.code != 0 and "private-broken" not in json.dumps(report)
        assert rt.diagnostic_report(error=exc.value, include_sensitive=True)["exception"]["message"] == str(exc.value)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_device_capabilities_are_optional_in_a_failure_report(monkeypatch):
    prog = ti.lang.impl.get_runtime().prog

    def unavailable(self):
        raise AttributeError("missing device properties")

    monkeypatch.setattr(type(prog), "_vulkan_runtime_diagnostics", unavailable)
    report = ti.runtime.diagnostic_report(error=ValueError("primary"))
    assert report["exception"] == {"type": "ValueError"}
    assert report["unavailable_reasons"]["device_capabilities"] == "AttributeError"
    assert report["fault"]["state"] == "healthy"
    assert "statistics" in report


@pytest.fixture
def graph_bench():
    from pathlib import Path
    import runpy

    return runpy.run_path(str(Path(__file__).resolve().parents[2] / "benchmarks/execution_diagnostics_bench.py"))


def test_graph_benchmark_distinguishes_replay_from_timestamp_validity(graph_bench):
    bench = graph_bench
    compare = bench["replay_comparison"]
    assert compare("ordinary", "ordinary") == "baseline_not_qualified"
    assert compare("replay", "slot_saturation") == "unverified"
    assert compare("replay", "ordinary") == "lost_replay"
    assert compare("replay", "replay_with_capture") == "replay_with_capture"
    graph = dict(replays=1, captures=0, recaptures=0, ordinary_fallbacks=0, replay_slot_saturation_fallbacks=0)
    ticket = dict(gpu_timestamp_status="unsupported", gpu_timestamp_scope="whole_ticket",
                  gpu_timestamp_exact=False, gpu_measurement_path_changed=True, gpu_duration_ns=None)
    batch = dict(tickets=[ticket], telemetry_wait_calls=1,
                 collection_counters=dict(synchronization=dict(backend_waits=0, completion_wait_ns=15)))
    result = dict(calls=1, rounds=1, batches=[batch], median_run_us=1, median_collect_us=1,
                  median_with_clear_us=2, counters=dict(graph=graph, submission=dict(
                      graph_submissions=1, failed_submissions=0)))
    evidence = bench["graph_evidence"](result)
    assert evidence["route"] == "replay" and evidence["median_gpu_ns"] is None
    assert evidence["measurement_path_changed"]
    assert evidence["collection_wait_calls"] == 1 and evidence["collection_backend_waits"] == [0]
    graph.update(replays=0, ordinary_fallbacks=1, replay_slot_saturation_fallbacks=1)
    ticket.update(gpu_timestamp_exact=True, gpu_timestamp_status="instrumented_exact", gpu_duration_ns=0)
    evidence = bench["graph_evidence"](result)
    assert evidence["route"] == "slot_saturation" and evidence["median_gpu_ns"] == 0
    ticket["gpu_timestamp_scope"] = "unavailable"
    assert bench["graph_evidence"](result)["median_gpu_ns"] is None


@pytest.mark.parametrize("replays,captures,recaptures,ordinary,saturated,route,reason,gap", [
    (8, 0, 0, 0, 0, "replay", None, 0),
    (7, 1, 0, 0, 0, "replay_with_capture", None, 0),
    (7, 1, 1, 0, 0, "replay_with_capture", None, 0),
    (6, 1, 1, 0, 0, "unverified", "route_count_mismatch", 1),
    (8, 1, 0, 0, 0, "unverified", "route_count_mismatch", -1),
    (8, 0, 1, 0, 0, "unverified", "recaptures_exceed_captures", 0),
    (7, 0, 0, 1, 2, "unverified", "saturation_exceeds_fallbacks", 0),
    (7, 0, 0, 1, 1, "slot_saturation", None, 0),
    (7, 0, 0, 1, 0, "mixed", None, 0),
    (0, 0, 0, 8, 0, "ordinary", None, 0),
    (0, 8, 7, 0, 0, "unverified", "capture_only", 0),
])
def test_graph_benchmark_flat_vulkan_accounting(
    graph_bench, replays, captures, recaptures, ordinary, saturated, route, reason, gap
):
    graph = dict(replays=replays, captures=captures, recaptures=recaptures, ordinary_fallbacks=ordinary,
                 replay_slot_saturation_fallbacks=saturated)
    result = _flat_graph_case(graph)
    evidence = graph_bench["graph_evidence"](result)
    assert (evidence["route"], evidence["route_reason"]) == (route, reason)
    assert evidence["graph"] == graph
    assert evidence["accounting"] == dict(
        expected_submissions=8, graph_submissions=8, failed_submissions=0, submission_gap=0,
        accounted_submissions=8 - gap, unaccounted_submissions=gap,
    )
    assert evidence["median_gpu_ns"] is None and evidence["measurement_path_changed"] is None


def _flat_graph_case(graph):
    return dict(backend="vulkan", workload="graph", calls=4, rounds=2, batches=[],
                median_run_us=1, median_collect_us=0, median_with_clear_us=1,
                counters=dict(graph=graph, submission=dict(graph_submissions=8, failed_submissions=0)))


def test_graph_benchmark_incomplete_or_failed_counts(graph_bench):
    graph = dict(replays=8, captures=0, recaptures=0, ordinary_fallbacks=0, replay_slot_saturation_fallbacks=0)
    result = _flat_graph_case(graph)
    for fields in result["counters"].values():
        for key in list(fields):
            original = fields.pop(key)
            assert graph_bench["graph_evidence"](result)["route_reason"] == "missing_" + key
            for invalid in (None, -1, False, 1.5):
                fields[key] = invalid
                evidence = graph_bench["graph_evidence"](result)
                assert evidence["route"] == "unverified"
                assert evidence["route_reason"] == ("missing_" if invalid is None else "invalid_") + key
                assert evidence["accounting"]["unaccounted_submissions"] is None
            fields[key] = original
    sub = result["counters"]["submission"]
    sub["failed_submissions"] = 1
    assert graph_bench["graph_evidence"](result)["route_reason"] == "failed_submissions"
    sub.update(failed_submissions=0, graph_submissions=7)
    evidence = graph_bench["graph_evidence"](result)
    assert evidence["route_reason"] == "submission_count_mismatch"
    assert evidence["accounting"]["submission_gap"] == 1
    sub["graph_submissions"] = 8
    result.update(backend="cuda")
    graph.update(replays=7, captures=1, recaptures=1)
    assert graph_bench["graph_evidence"](result)["route"] == "replay_with_capture"
    graph.update(captures=0, recaptures=0, ordinary_fallbacks=1, replay_slot_saturation_fallbacks=1)
    assert graph_bench["graph_evidence"](result)["route_reason"] == "unexpected_cuda_slot_saturation"
    result.update(workload="periodic")
    assert graph_bench["graph_evidence"](result)["route"] == "unverified"


def test_graph_benchmark_summary_links_the_unexplained_case(graph_bench, monkeypatch, tmp_path):
    from types import SimpleNamespace

    def child(command):
        timestamps = command[command.index("--graph-entry") + 1] == "timestamps"
        graph = dict(replays=6 if timestamps else 8, captures=int(timestamps), recaptures=int(timestamps),
                     ordinary_fallbacks=0, replay_slot_saturation_fallbacks=0)
        result = _flat_graph_case(graph)
        result["identity"] = dict(device={}, adapter_tag="same", runtime_file={}, extension_file={}, program_domain=1)
        return json.dumps(result).encode()

    monkeypatch.setattr(graph_bench["subprocess"], "check_output", child)
    directory = tmp_path / "compare"
    args = SimpleNamespace(arch="vulkan", workload="graph", graph_entry="run", mode="off",
                           inspect=False, compare_dir=directory, calls=4, rounds=2)
    graph_bench["compare_graph"](args, None)
    report = json.loads((directory / "comparison.json").read_text(encoding="utf-8"))
    case = report["cases"]["D"]
    assert report["replay_comparison"]["D_vs_B"] == "unverified"
    assert case["route_reason"] == "route_count_mismatch"
    assert case["accounting"]["unaccounted_submissions"] == 1
    assert case["source_file"] == "D.json"
    raw = json.loads((directory / case["source_file"]).read_text(encoding="utf-8"))
    assert raw["counters"]["graph"] == case["graph"]
    assert "program_domain" not in report["identity"]
