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


def test_graph_benchmark_distinguishes_replay_from_timestamp_validity():
    from pathlib import Path
    import runpy

    bench = runpy.run_path(str(Path(__file__).resolve().parents[2] / "benchmarks/execution_diagnostics_bench.py"))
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
