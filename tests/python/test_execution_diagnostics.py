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
