import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
import taichi_forge as ti
from taichi_forge._lib import utils as runtime_utils
from tests import test_utils


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_aot_load_preserves_metadata_failure(tmp_path):
    import json

    from taichi_forge_runtime.aot import Runtime
    from taichi_forge_runtime.aot._c_api import AotError

    @ti.kernel
    def plus_one(value: ti.i32) -> ti.i32:
        return value + 1

    module = ti.aot.Module()
    module.add_kernel(plus_one)
    good = tmp_path / "valid.tcm"
    module.archive(str(good))
    with ZipFile(good) as src, Runtime("vulkan") as runtime:
        plain = tmp_path / "ordinary.txt"
        plain.write_text("ordinary text")
        with pytest.raises(AotError, match=r"ZIP archive signature.*ordinary\.txt"):
            runtime.load_module(plain)
        original = json.loads(src.read("metadata.json"))
        for key, value, message in (
            ("metadata_version", 999, "Unsupported GFX AOT metadata version 999"),
            ("kernel_metadata", [], "kernel metadata count 0 does not match kernel count 1"),
        ):
            invalid = tmp_path / f"{key}.tcm"
            with ZipFile(invalid, "w") as dst:
                for entry in src.namelist():
                    data = (json.dumps({**original, key: value}).encode()
                            if entry == "metadata.json" else src.read(entry))
                    dst.writestr(entry, data)
            with pytest.raises(AotError, match=message):
                runtime.load_module(invalid)
        with runtime.load_module(good) as loaded:
            assert loaded.kernel("plus_one") is not None


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_graph_export_reports_failed_output(tmp_path):
    @ti.kernel
    def step(a: ti.types.ndarray(ti.i32, ndim=1)):
        a[0] = 7

    builder = ti.graph.GraphBuilder()
    builder.dispatch(step, ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "a", dtype=ti.i32, ndim=1))
    module = ti.aot.Module()
    module.add_graph("step", builder.compile())
    target = tmp_path / "graphs.json"
    target.mkdir()
    with pytest.raises(RuntimeError, match=r"open AOT Graph output .*graphs\.json"):
        module.save(str(tmp_path))
    target.rmdir()
    module.save(str(tmp_path))
    assert '"step"' in target.read_text()


@pytest.mark.parametrize("artifact_format", ["bc", "unified-bc-library", "x64-bitcode", "unified-bitcode-library"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_cpu_aot_real_function_references_in_standalone_process(tmp_path, artifact_format):
    if artifact_format == "x64-bitcode" and ti.cfg.arch != ti.x64:
        pytest.skip("x64 format requires an x64 producer")
    @ti.real_func
    def add_one(value: ti.i32) -> ti.i32:
        return value + 1

    @ti.real_func
    def add_ten(value: ti.i32) -> ti.i32:
        return value + 10

    @ti.real_func
    def add_ref(destination: ti.ref(ti.i32), source: ti.ref(ti.i32)):
        destination += source

    @ti.kernel
    def first(value: ti.i32) -> ti.i32:
        return add_one(value)

    @ti.kernel
    def second(value: ti.i32) -> ti.i32:
        return add_ten(value)

    @ti.kernel
    def references(source: ti.types.ndarray(ti.i32, 1), destination: ti.types.ndarray(ti.i32, 1)):
        for i in source:
            temporary = 2
            add_ref(temporary, source[i])
            add_ref(destination[i], temporary)

    # Export from already-lowered definitions, then consume without the Python
    # frontend. This also exercises reference arguments in retained helper IR.
    assert first(8) == 9
    assert second(8) == 18
    source, destination = ti.ndarray(ti.i32, 1), ti.ndarray(ti.i32, 1)
    source[0], destination[0] = 3, 5
    references(source, destination)
    assert destination[0] == 10

    module = ti.aot.Module(artifact_format=artifact_format)
    for kernel in (first, second, references):
        module.add_kernel(kernel)
    artifact = tmp_path / "references.tcm"
    module.archive(str(artifact))
    root = Path(__file__).resolve().parents[4]
    environment = dict(os.environ, PYTHONPATH=str(root / "packaging/runtime/src"),
                       TAICHI_RUNTIME_DIR=runtime_utils._runtime_bitcode_dir())
    native = runtime_utils._loaded_native_runtime_path
    if native is not None:
        environment["TAICHI_NATIVE_RUNTIME_DIR"] = str(Path(native).parent)
    result = subprocess.run(
        [sys.executable, "-S", str(Path(__file__).with_name("aot_reference_probe.py")), str(artifact)],
        env=environment, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"frontend_imported": false' in result.stdout


@pytest.mark.parametrize("options, native_index", [({}, 0xFFFFFFFF), ({"device_index": 0}, 0), ({"device_index": 1}, 1)])
def test_vulkan_runtime_distinguishes_automatic_and_explicit_adapter(monkeypatch, options, native_index):
    from taichi_forge_runtime.aot import _runtime

    api = Mock()
    monkeypatch.setattr(_runtime.abi, "Api", lambda _: api)
    with _runtime.Runtime("vulkan", **options):
        api.call.assert_called_once_with(api.ti_create_runtime, 1, native_index)


@test_utils.test(arch=[ti.cpu, ti.cuda], debug=True, offline_cache=False)
def test_lightweight_runtime_debug_assertion_polling(tmp_path):
    from taichi_forge_runtime.aot import Runtime

    @ti.kernel
    def checked(value: ti.i32):
        assert value > 0, "developer assertion"

    module = ti.aot.Module()
    module.add_kernel(checked)
    module.save(tmp_path)
    arch = "cuda" if ti.lang.impl.current_cfg().arch == ti.cuda else "cpu"
    # Independent runtimes opt in explicitly; a borrowed runtime inherits the
    # Program's debug setting. Release waits do not poll device assertion state.
    with Runtime(arch, debug=True) as runtime:
        with runtime.load_module(tmp_path) as loaded:
            loaded.kernel("checked").run(1)
            runtime.wait()
            loaded.kernel("checked").run(-1)
            with pytest.raises(RuntimeError, match="developer assertion"):
                runtime.wait()
    with ti.aot.borrow_runtime() as runtime:
        with runtime.load_module(tmp_path) as loaded:
            loaded.kernel("checked").run(-1)
            with pytest.raises(RuntimeError, match="developer assertion"):
                runtime.wait()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_resource_calls_only_query_message_size_on_failure(monkeypatch):
    from taichi_forge_runtime.aot import Runtime
    from taichi_forge_runtime.aot._c_api import AotError

    with Runtime(ti.cfg.arch.name) as runtime:
        api = runtime._api
        status = api.ti_get_last_error
        queries = []

        def trace(length, buffer):
            queries.append((length is not None, buffer is not None))
            return status(length, buffer)

        monkeypatch.setattr(api, "ti_get_last_error", trace)
        message = "invalid member " + "λ" * 256

        def fail():
            api.ti_set_last_error(-4, message.encode("utf-8"))

        with pytest.raises(AotError) as exc:
            api.call(fail)
        assert exc.value.operation == "fail" and exc.value.code == -4
        assert message in str(exc.value)
        assert queries == [(False, False), (True, False), (True, True)]

        # A new allocation clears the stale error and checks its own status.
        queries.clear()
        array = runtime.ndarray("i32", 4)
        array.close()
        assert queries and all(query == (False, False) for query in queries)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_lightweight_array_allocation_usages():
    from tests.python.aot.graphics.aot_optix_probe import read, write

    with ti.aot.borrow_runtime() as runtime:
        value = runtime.ndarray("f32", 3, usage=("storage", "vertex", "uniform", "index", "indirect"))
        write(value, [1, 2, 3])
        assert read(value) == [1, 2, 3]
        value.close()
        for invalid in ((), "vertex", ("unknown",), (1,)):
            with pytest.raises(ValueError, match="usage"):
                runtime.ndarray("f32", 1, usage=invalid)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_lightweight_aot_consumer_and_jit_coexistence(tmp_path):
    # The ordinary monolithic build does not contain the shared-runtime C API.
    native = runtime_utils._loaded_native_runtime_path
    if native is None or not hasattr(runtime_utils._native_library_handles[-1], "ti_copy_memory_from_host_ext"):
        pytest.skip("Requires a split runtime built with TI_WITH_RUNTIME_C_API=ON")
    arch = str(ti.lang.impl.current_cfg().arch).split(".")[-1]
    if arch in ("x64", "arm64"):
        arch = "cpu"

    @ti.kernel
    def forward(
        x: ti.types.ndarray(dtype=ti.f32, ndim=1, needs_grad=True),
        y: ti.types.ndarray(dtype=ti.f32, ndim=1, needs_grad=True),
    ):
        for i in x:
            y[i] = x[i] * x[i] + 2 * x[i]

    @ti.kernel
    def adjust(scale: ti.f32, offset: ti.i32, out: ti.types.ndarray(dtype=ti.math.vec2, ndim=1)):
        for i in out:
            out[i] = ti.Vector([scale * i + offset, scale * i + offset - 1])

    @ti.kernel
    def scalar_widths(a: ti.i8, b: ti.u64, c: ti.f16, d: ti.f64, out: ti.types.ndarray(dtype=ti.f64, ndim=1)):
        out[0], out[1], out[2], out[3] = a, b, c, d

    module = ti.aot.Module()
    module.add_kernel(forward)
    module.add_kernel(forward.grad, name="backward")
    module.add_kernel(adjust)
    if arch == "cpu":
        module.add_kernel(scalar_widths)
        scalar_graph = ti.graph.GraphBuilder()
        scalar_graph.dispatch(
            scalar_widths,
            ti.graph.Arg(ti.graph.ArgKind.SCALAR, "a", ti.i8),
            ti.graph.Arg(ti.graph.ArgKind.SCALAR, "b", ti.u64),
            ti.graph.Arg(ti.graph.ArgKind.SCALAR, "c", ti.f16),
            ti.graph.Arg(ti.graph.ArgKind.SCALAR, "d", ti.f64),
            ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "out", ti.f64, ndim=1),
        )
        module.add_graph("scalar_graph", scalar_graph.compile())
    builder = ti.graph.GraphBuilder()
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.f32, ndim=1)
    y = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "y", ti.f32, ndim=1)
    builder.dispatch(forward, x, y)
    builder.dispatch(forward.grad, x, y)
    module.add_graph("differentiate", builder.compile())
    module.add_execution_plan(
        "snapshot",
        ti.aot.ExecutionPlan(
            [
                {"kind": "fill32", "destination": "dx", "value": 0},
                {"kind": "fill32", "destination": "dy", "value": 1065353216},
                {"kind": "kernel", "entry": "forward", "arguments": ["x", "y"]},
                {"kind": "copy", "source": "y", "destination": "snapshot"},
                {"kind": "kernel", "entry": "backward", "arguments": ["x", "y"]},
            ]
        ),
    )
    module.save(tmp_path)
    original = {
        path.relative_to(tmp_path).as_posix(): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()
    }
    module.archive(str(tmp_path / "packed.tcm"))
    omitted = {"metadata.json", "metadata.lock"} if arch != "vulkan" else set()
    with ZipFile(tmp_path / "packed.tcm") as archive:
        assert {name: archive.read(name) for name in archive.namelist()} == {
            name: data for name, data in original.items() if name not in omitted
        }
    module.archive(str(tmp_path / "debug.tcm"), include_debug_metadata=True)
    with ZipFile(tmp_path / "debug.tcm") as archive:
        assert {name: archive.read(name) for name in archive.namelist()} == original

    root = Path(__file__).resolve().parents[4]
    environment = os.environ.copy()
    environment.update(
        PYTHONPATH=os.pathsep.join([str(root / "packaging/runtime/src"), *sys.path]),
        TAICHI_NATIVE_RUNTIME_DIR=str(Path(native).parent),
        TAICHI_RUNTIME_DIR=runtime_utils._runtime_bitcode_dir(),
        TI_ENABLE_VERSION_CHECK="0",
    )
    for order, source in (
        ("pure", tmp_path / "packed.tcm"),
        ("aot-first", tmp_path),
        ("jit-first", tmp_path),
    ):
        result = subprocess.run(
            [sys.executable, str(Path(__file__).with_name("aot_consumer_probe.py")), arch, str(source), order],
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stdout + result.stderr
