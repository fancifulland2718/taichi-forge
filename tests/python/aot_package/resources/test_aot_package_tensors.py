"""Model tensors, captures, deferred dimensions and private workspaces."""

import os
import sys
import textwrap

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import SOURCE, _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.resources import MODEL_LOCAL_TENSOR_SOURCE

DEFERRED_DIMENSION_SOURCE = """
import taichi_forge as ti
from types import SimpleNamespace
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, worlds: int, dof: int, mutate=False):
        global constructors
        constructors += 1
        self.layout = SimpleNamespace(dof=dof)
        self.worlds = worlds
        w, d = self.worlds, self.layout.dof
        scope = ti.experimental.ResourceScope(self)
        scope.dim('worlds')
        record = scope.record('layout', self.layout)
        record.static('dof', choices=(self.layout.dof,))
        if mutate:
            self.layout.dof += 1
        scope.rows = scope.struct_field({'H': ti.types.vector(d, ti.f32)}, shape=(w, d))

    @ti.kernel
    def step(self, gain: ti.f32):
        for world, row in self.rows.H:
            for col in range(self.layout.dof):
                self.rows.H[world, row][col] = gain * (world + row + col)
"""


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_resolves_early_dimension_aliases_and_checks_snapshots(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, DEFERRED_DIMENSION_SOURCE)
    manifest = ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cfg.arch)
    assert manifest["version"] == 34
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert len([entry for entry in manifest["entries"].values() if entry["definition"].endswith("Model.step")]) == 1
    assert not manifest["entry_families"]
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as library:
        original = package.Model(2, 3)
        original.step(2.0)
        first = library.host.Model(2, 3)
        second = library.host.Model(3, 17)
        first.step(2.0)
        second.step(-1.0)
        np.testing.assert_array_equal(first.rows.H.to_numpy(), original.rows.H.to_numpy())
        np.testing.assert_array_equal(second.rows.H.to_numpy(), -np.indices((3, 17, 17)).sum(axis=0))
        before = set(runtime._resources)
        with pytest.raises(ValueError, match="Dimension alias 'd'"):
            library.host.Model(2, 3, mutate=True)
        assert set(runtime._resources) == before
    probe = tmp_path / "consume_dimensions.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc, sys, numpy as np
        class NoFrontend(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoFrontend())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as library:
            owner = library.host.Model(2, 65)
            owner.step(3.0)
            np.testing.assert_array_equal(owner.rows.H.to_numpy(), 3 * np.indices((2, 65, 65)).sum(axis=0))
        print('DIMENSION_ALIAS_SOURCE_FREE_OK')
    """),
        encoding="utf8",
    )
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "DIMENSION_ALIAS_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize("change", ["d = dof", "del d", "d = self.layout.dof + 1"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_rebound_early_dimension_aliases(tmp_path, monkeypatch, change):
    source = DEFERRED_DIMENSION_SOURCE.replace("        scope.rows =", "        " + change + "\n        scope.rows =")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="declared dimensions"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


MODEL_STATIC_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, dof: int):
        global constructors
        constructors += 1
        self.n = n
        self.dof = dof
        self.vector = ti.Vector.field(self.dof, ti.i32, shape=self.n)
        self.result = ti.field(ti.i32, shape=self.n)

    @ti.func
    def evaluate(self):
        count = ti.static(self.dof * (self.dof + 1) // 2)
        extra = ti.static(5 if self.dof == 1 else 7)
        extra_check = ti.static((self.dof == 1 and 5) or 7)
        result = extra
        if extra != extra_check:
            result += 10000
        for j in ti.static(range(count)):
            result += 1
        for j, k in ti.static(ti.ndrange(self.dof, 2)):
            result += j + k
        for j in ti.static(range(3)):
            result += (1, 3, 5)[j]
        if ti.static(self.dof > 32 and self.dof < 128):
            result += 2
        else:
            result += 3
        if ti.static(self.dof and False and self.missing):
            result += 999
        return result

    @ti.kernel
    def step(self):
        for i in range(self.n):
            self.result[i] = self.evaluate()

    @ti.kernel
    def ordered(self):
        self.result[0] = 0
        for j in ti.static(range(self.dof)):
            self.result[0] = (self.result[0] * 5 + j) % 97
        for j in ti.static(range(self.dof, self.dof - 1)):
            self.result[0] = -1

    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step)
        return builder.compile()
"""


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_nested_model_guard_keeps_serial_helper_conditional(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, parallel: bool):
        scope = ti.experimental.ResourceScope(self)
        self.n, self.parallel = n, parallel
        scope.static('parallel', choices=(False, True), kernel_only=True)
        scope.values = scope.field(ti.i32, shape=scope.dim('n'))
    @ti.func
    def update_serial(self):
        for i in range(self.n):
            self.values[i] += 3
    @ti.kernel
    def step(self):
        if ti.static(self.parallel):
            for i in range(self.n):
                self.values[i] += 1
        for once in range(1):
            if ti.static(not self.parallel):
                self.update_serial()
"""
    package = _source_package(tmp_path, monkeypatch, source)
    fmt = "bc-library" if ti.cfg.arch == ti.cuda else "bc"
    manifest = ti.aot.export_package(package, tmp_path / "sdk", artifact_format=fmt)
    steps = [entry for entry in manifest["entries"].values() if entry["definition"].endswith(".Model.step")]
    assert len(steps) == 1
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for parallel in (True, False):
            reference, packaged = package.Model(7, parallel), code.host.Model(7, parallel)
            for count in (1, 2):
                reference.step()
                packaged.step()
                np.testing.assert_array_equal(reference.values.to_numpy(), count * (1 if parallel else 3))
                np.testing.assert_array_equal(packaged.values.to_numpy(), reference.values.to_numpy())


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_uniform_model_conditions_preserve_parallel_loops(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, mode: int):
        self.n, self.mode = n, mode
        scope = ti.experimental.ResourceScope(self)
        scope.dim('mode')
        scope.values = scope.field(ti.i32, shape=(scope.dim('n'), 2))
    @ti.kernel
    def step(self):
        ti.loop_config(block_dim=128)
        if ti.static(self.mode == 1):
            for i in range(self.n):
                self.values[i, 0] = 1
        if ti.static(self.mode == 1):
            for i in range(2, self.n + 2):
                self.values[i - 2, 1] = 2
        if ti.static(self.mode == 1):
            for i, j in ti.ndrange(self.n, 2):
                self.values[i, j] += 4
        if ti.static(self.mode == 1):
            for I in ti.grouped(ti.ndrange(self.n, 2)):
                self.values[I] += 8
        if ti.static(self.mode == 1):
            for i, j in self.values:
                self.values[i, j] += 16
        if ti.static(self.mode == 1):
            for I in ti.grouped(self.values):
                self.values[I] += 32
        if ti.static(self.mode == 1):
            if self.n > 1:
                for j in range(2):
                    self.values[0, j] += 128
                self.values[0, 0] += 7
            if ti.static(True):
                for i in range(self.n):
                    self.values[i, 1] += 1
                self.values[0, 1] += 3
    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step)
        return builder.compile()
"""
    from taichi_forge.aot._component import _ComponentCode

    tasks = []
    original_export = _ComponentCode.export

    def export(code, module, name):
        result = original_export(code, module, name)
        if code.entry_definition[1] == "Model.step":
            tasks.extend(code.runtime.prog._kernel_task_manifest(code.kernel.compiled_kernels[code.key]))
        return result

    monkeypatch.setattr(_ComponentCode, "export", export)
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cfg.arch)
    # Assert actual backend task geometry, not just equal numerical output:
    # The loop inside the ordinary device if remains serial. The seven
    # model-guarded loops, including the static arm, remain parallel.
    parallel = [task for task in tasks if task["task_type"] == "range_for"]
    assert len(parallel) == 7, tasks
    assert not manifest["entry_families"]
    if ti.cfg.arch == ti.cuda:
        assert parallel[0]["selected_block_size"] == 128
    expected = package.Model(19, 1)
    expected.step()
    reference = np.tile([61, 63], (19, 1))
    reference[0] += [135, 131]
    np.testing.assert_array_equal(expected.values.to_numpy(), reference)
    probe = tmp_path / "consume_uniform_loops.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc, sys, numpy as np
        class NoSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as library:
            for n in (3, 19):
                active, absent = library.host.Model(n, 1), library.host.Model(n, 2)
                reference = np.tile([61, 63], (n, 1))
                reference[0] += [135, 131]
                with active.graph().bind({}) as call:
                    active.mode = 2
                    absent.step()
                    call.run()
                    np.testing.assert_array_equal(active.values.to_numpy(), reference)
                    np.testing.assert_array_equal(absent.values.to_numpy(), 0)
                    active.step()
                    np.testing.assert_array_equal(active.values.to_numpy(), reference)
        print('UNIFORM_LOOPS_SOURCE_FREE_OK')
    """),
        encoding="utf8",
    )
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "UNIFORM_LOOPS_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize("grouped", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_model_static_control_uses_one_implementation(tmp_path, monkeypatch, grouped):
    source = MODEL_STATIC_SOURCE
    if grouped:
        source = source.replace("for j, k in ti.static(ti.ndrange(self.dof, 2)):\n            result += j + k",
                                "for I in ti.static(ti.grouped(ti.ndrange(self.vector.n, 2))):\n"
                                "            result += I[0] + I[1]")
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cfg.arch)
    assert sys.modules["definition_fixture.model"].constructors == 0
    for name in ("step", "ordered"):
        entries = [entry for entry in manifest["entries"].values()
                   if entry["definition"].endswith("Model." + name)]
        assert len(entries) == 1
    expected = package.Model(2, 17)
    expected.step()
    np.testing.assert_array_equal(expected.result.to_numpy(), 461)
    probe = tmp_path / "consume_control.py"
    probe.write_text(textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class NoFrontend(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoFrontend())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            models = [code.host.Model(2, dof) for dof in (1, 17, 65, 129)]
            graphs = [model.graph() for model in models]
            calls = [graph.bind({}) for graph in graphs]
            for model in reversed(models):
                model.step()
                n = model.dof
                expected = n*(n+1)//2 + n*n + 9 + (5 if n == 1 else 7) + (2 if 32 < n < 128 else 3)
                np.testing.assert_array_equal(model.result.to_numpy(), expected)
                model.ordered()
                ordered = 0
                for j in range(n):
                    ordered = (ordered * 5 + j) % 97
                assert model.result.to_numpy()[0] == ordered
            for call in reversed(calls):
                call.run()
            calls[0].close()
            for model, call in zip(models[1:], calls[1:]):
                call.run()
                n = model.dof
                expected = n*(n+1)//2 + n*n + 16 + (2 if 32 < n < 128 else 3)
                np.testing.assert_array_equal(model.result.to_numpy(), expected)
                call.close()
            # The final triangular count fits i32 at 50000, but its multiply
            # does not. Check the exact submission snapshot before any work.
            from taichi_forge_runtime.aot import _package, _package_graph
            # A stable call already owns a validated snapshot and need not
            # recapture it. Inject at a fresh binding to exercise admission.
            fresh = code.host.Model(2, 17)
            for bindings, action in ((_package, fresh.step),
                                     (_package_graph, lambda: graphs[1].bind({}))):
                original = bindings.capture_value
                def changed(owner, spec):
                    value = original(owner, spec)
                    return 50000 if spec['name'] == 'dof' else value
                bindings.capture_value = changed
                try:
                    action()
                except ValueError as error:
                    assert 'i32 intermediate range' in str(error), str(error)
                else:
                    raise AssertionError('overflowing static loop expression submitted')
                finally:
                    bindings.capture_value = original
            models[1].step()
            np.testing.assert_array_equal(models[1].result.to_numpy(), 461)
        print('MODEL_STATIC_CONTROL_OK')
    """), encoding="utf8")
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    backend = {ti.cpu: "cpu", ti.cuda: "cuda", ti.vulkan: "vulkan"}[ti.cfg.arch]
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        backend,
        cwd=tmp_path,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "MODEL_STATIC_CONTROL_OK" in result.stdout


@pytest.mark.parametrize("condition", ["self.result[0] > 0", "self.dof + self.result[0] > 0", "mutable > 0"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_model_static_control_rejects_device_or_mutable_values(tmp_path, monkeypatch, condition):
    source = MODEL_STATIC_SOURCE.replace("        count = ti.static", "        mutable = self.dof\n        count = ti.static")
    source = source.replace("self.dof > 32 and self.dof < 128", condition)
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(Exception, match="Input to ti.static must be compile-time"):
        ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cpu)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_plain_dimension_static_alias_uses_runtime_control(tmp_path, monkeypatch):
    source = SOURCE.replace(
        "        self.gain = gain",
        "        self.gain = gain\n" "        scope = ti.experimental.ResourceScope(self)\n" "        scope.dim('n')",
    )
    source = source.replace(
        "        for i in range(self.n):",
        "        count = ti.static(self.n)\n" "        for i in ti.static(range(count)):",
    )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert len([entry for entry in manifest["entries"].values() if entry["definition"].endswith(".initialize")]) == 1
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as loaded:
        a, b = loaded.host.Model(7, 2.0), loaded.host.Model(129, -3.0)
        for owner in (b, a):
            np.testing.assert_array_equal(owner.values.to_numpy(), np.arange(owner.n) * owner.gain + 0.5)


@test_utils.test(arch=[ti.cpu, ti.vulkan], offline_cache=False)
def test_package_model_workgroup_binds_at_consumption(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti

@ti.data_oriented
class Model:
    def __init__(self, n: int, width: int, scratch: int):
        self.n, self.width, self.scratch = n, width, scratch
        scope = ti.experimental.ResourceScope(self)
        scope.dim('width')
        scope.dim('scratch')
        scope.result = scope.field(ti.i32, shape=scope.dim('n'))

    @ti.kernel
    def step(self, gain: ti.i32):
        width = ti.static(self.width)
        ti.loop_config(block_dim=width)
        for i in range(self.n * width):
            lane, group = i % width, i // width
            if ti.static(ti.lang.impl.current_cfg().arch == ti.vulkan):
                values = ti.simt.block.SharedArray((2, self.scratch), ti.i32)
                values[1, lane] = group * gain + lane
                ti.simt.block.sync()
                if lane == 0:
                    self.result[group] = values[1, width - 1]
            else:
                if lane == width - 1:
                    self.result[group] = group * gain + lane

    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.i32))
        return builder.compile()
"""
    arch = ti.cfg.arch
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk", arch=arch)
    roots = [entry for entry in manifest["entries"].values() if entry["definition"].endswith("Model.step")]
    assert len(roots) == 1 and roots[0]["model_blocks"]
    device_index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", 0)) if arch == ti.vulkan else 0
    with Runtime(manifest["target"], device_index=device_index) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        models = [code.host.Model(7, width, scratch) for width, scratch in ((8, 8), (64, 64), (8, 13))]
        for model in models:
            for gain in (3, 4):
                model.step(gain)
                np.testing.assert_array_equal(model.result.to_numpy(), gain * np.arange(7) + model.width - 1)
        calls = [model.graph().bind({"gain": 5}) for model in models]
        for model, call in zip(reversed(models), reversed(calls)):
            call.run()
            np.testing.assert_array_equal(model.result.to_numpy(), 5 * np.arange(7) + model.width - 1)
            call.close()
        if arch == ti.vulkan:
            for width, scratch, message in ((65536, 65536, "workgroup"), (8, 1048576, "shared")):
                oversized = code.host.Model(1, width, scratch)
                with pytest.raises((RuntimeError, ValueError), match=message):
                    oversized.step(1)
            models[0].step(7)
            np.testing.assert_array_equal(models[0].result.to_numpy(), 7 * np.arange(7) + 7)


MODEL_SHARED_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, dof: int):
        global constructors
        constructors += 1
        self.n = n
        self.dof = dof
        self.vector = ti.Vector.field(self.dof, ti.f32, shape=self.n)
        self.result = ti.field(ti.f32, shape=self.n)

    @ti.func
    def shared_sum(self, matrix, extra, fixed):
        return matrix[self.dof - 1, 1] + extra[self.dof] + fixed[0] + extra[0]

    @ti.kernel
    def step(self, gain: ti.f32):
        ti.loop_config(block_dim=32)
        for i in range(self.n * 32):
            lane, world = i % 32, i // 32
            matrix = ti.simt.block.SharedArray((self.dof, 2), ti.f32)
            extra = ti.simt.block.SharedArray((self.dof + 1,), ti.f32)
            fixed = ti.simt.block.SharedArray((1,), ti.f32)
            if lane == 0:
                fixed[0] = gain
                extra[0] = 0.0
            ti.simt.block.sync()
            j = lane
            while j < self.dof:
                matrix[j, 1] = gain * (world + j + 1)
                extra[j + 1] = gain * (j + 1)
                ti.atomic_add(extra[0], gain)
                j += 32
            ti.simt.block.sync()
            if lane == 0:
                self.result[world] = self.shared_sum(matrix, extra, fixed)

    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32))
        return builder.compile()
"""


@pytest.mark.parametrize("square", [False, True])
@pytest.mark.parametrize("model_block", [False, True])
@pytest.mark.parametrize("standalone", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_model_shared_arrays_bind_native_storage(tmp_path, monkeypatch, square, model_block, standalone):
    import ctypes as C
    driver = C.WinDLL("nvcuda.dll") if sys.platform == "win32" else C.CDLL("libcuda.so.1")
    device, capacity = C.c_int(), C.c_int()
    assert driver.cuDeviceGet(C.byref(device), 0) == 0
    if driver.cuDeviceGetAttribute(C.byref(capacity), 97, device) != 0:
        assert driver.cuDeviceGetAttribute(C.byref(capacity), 8, device) == 0
    source = MODEL_SHARED_SOURCE
    if standalone:
        source = source.replace(
            "self.vector = ti.Vector.field(self.dof, ti.f32, shape=self.n)\n"
            "        self.result = ti.field(ti.f32, shape=self.n)",
            "scope = ti.experimental.ResourceScope(self)\n"
            "        scope.dim('dof')\n"
            "        scope.result = scope.field(ti.f32, shape=scope.dim('n'))",
        )
    if model_block:
        source = source.replace("ti.loop_config(block_dim=32)",
                                "workers = ti.static(128 if self.dof > 32 else 32)\n"
                                "        ti.loop_config(block_dim=workers)")
        source = source.replace("self.n * 32", "self.n * workers").replace(
            "i % 32, i // 32", "i % workers, i // workers").replace("j += 32", "j += workers")
        # This allocation ties prepare geometry to the same selector used by
        # device indexing; no per-DOF compilation or fixed shared-array proxy.
        source = source.replace("(self.dof + 1,)", "(self.dof + workers,)")
        source = source.replace("            matrix = ti.simt.block.SharedArray",
                                "            local = ti.Vector.zero(ti.f32, (self.dof + workers - 1) // workers)\n"
                                "            local[0] = gain\n"
                                "            matrix = ti.simt.block.SharedArray")
        source = source.replace("self.shared_sum(matrix, extra, fixed)",
                                "self.shared_sum(matrix, extra, fixed) + local[0] - gain")
    if square:
        source = source.replace("(self.dof, 2)", "(self.dof, self.dof + 1)")
        if model_block:
            source = source.replace("128 if self.dof > 32", "64 if self.dof > 32")
            source = source.replace("    @ti.kernel\n    def step(self, gain: ti.f32):",
                                    "    @ti.func\n    def shared_step(self, gain: ti.f32):")
            source = source.replace("    def graph(self):", "    @ti.kernel\n"
                                    "    def step(self, gain: ti.f32):\n"
                                    "        self.shared_step(gain)\n\n    def graph(self):")
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cuda)
    assert sys.modules["definition_fixture.model"].constructors == 0
    entries = [entry for entry in manifest["entries"].values() if entry["definition"].endswith("Model.step")]
    assert len(entries) == 1
    if model_block:
        assert manifest["version"] >= 29
        assert entries[0]["model_blocks"]
    expected = package.Model(3, 17)
    expected.step(2.0)
    np.testing.assert_array_equal(expected.result.to_numpy(), 2 * (np.arange(3) + 52))
    probe = tmp_path / "consume_shared.py"
    probe.write_text(textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class NoFrontend(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoFrontend())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime('cuda') as runtime, load_package(runtime, sys.argv[1]) as code:
            capacity = int(sys.argv[3])
            cases = ((1, 1), (3, 17), (2, 32), (4, 33), (7, 65))
            if sys.argv[2] == 'False':
                cases += ((5, 129),)
                if capacity >= 60528:
                    cases += ((2, 5000),)  # exceeds the historical 48 KiB cap
            elif capacity >= 68128:
                cases += ((5, 129),)
            elif capacity >= 49304:
                cases += ((5, 110),)
            models = [code.host.Model(n, dof) for n, dof in cases]
            for model in reversed(models):
                model.step(3.0)
            for model in models:
                np.testing.assert_array_equal(model.result.to_numpy(), 3 * (np.arange(model.n) + 3 * model.dof + 1))
            calls = [model.graph().bind({'gain': 5.0}) for model in models]
            for call in reversed(calls):
                call.run()
            for model in models:
                np.testing.assert_array_equal(model.result.to_numpy(), 5 * (np.arange(model.n) + 3 * model.dof + 1))
            calls[0].close()
            calls[1].run()
            for call in calls[1:]:
                call.close()
            oversized = code.host.Model(1, capacity // 4 + 1)
            for action in (lambda: oversized.step(1.0), lambda: oversized.graph().bind({'gain': 1.0})):
                try:
                    action()
                except (RuntimeError, ValueError) as error:
                    assert 'shared memory' in str(error), str(error)
                else:
                    raise AssertionError('oversized shared allocation was submitted')
            models[1].step(7.0)
            np.testing.assert_array_equal(models[1].result.to_numpy(), 7 * (np.arange(3) + 52))
        print('MODEL_SHARED_SOURCE_FREE_OK')
    """), encoding="utf8")
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        str(square),
        str(capacity.value),
        cwd=tmp_path,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "MODEL_SHARED_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize("invalid", ["device_extent", "serial_scope", "device_block", "nested_block", "serial_block"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_model_shared_arrays_reject_unproven_storage(tmp_path, monkeypatch, invalid):
    source = MODEL_SHARED_SOURCE
    if invalid == "device_extent":
        source = source.replace("(self.dof, 2)", "(ti.cast(self.result[0], ti.i32), 2)")
        message = "immutable declared dimensions"
    elif invalid == "serial_scope":
        source = source.replace("        ti.loop_config(block_dim=32)",
                                "        unused = ti.simt.block.SharedArray((self.dof,), ti.f32)\n"
                                "        ti.loop_config(block_dim=32)")
        message = "parallel kernel range"
    elif invalid == "device_block":
        source = source.replace("block_dim=32", "block_dim=ti.cast(self.result[0], ti.i32)")
        message = "immutable AOT model expression"
    elif invalid == "nested_block":
        source = source.replace("            lane, world =", "            ti.loop_config(block_dim=self.dof)\n"
                                "            lane, world =")
        message = "outer kernel range"
    else:
        source = source.replace("block_dim=32", "serialize=True, block_dim=self.dof")
        message = "parallel range"
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(Exception, match=message):
        ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cuda)
    assert not (tmp_path / "sdk" / "package.json").exists()


BOUNDED_LOCAL_TENSOR_SOURCE = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, width: int):
        self.n = n
        self.width = width
        self.active = ti.field(ti.i32, shape=())
        self.output = ti.field(ti.f32, shape=n)
    @ti.kernel
    def step(self):
        for i in range(1, ti.min(self.active[None], self.n)):
            values = ti.Vector.zero(ti.f32, self.width)
            for j in range(self.width):
                values[j] = (i + 1) * (j + 1)
            self.output[i] = values[self.width - 1]
    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step)
        return builder.compile()
"""


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_device_range_uses_model_workspace_bound(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, BOUNDED_LOCAL_TENSOR_SOURCE)
    manifest = ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cfg.arch)
    assert sum(entry["definition"].endswith("Model.step") for entry in manifest["entries"].values()) == 1
    reference = package.Model(7, 3)
    reference.active[None] = 4
    reference.step()
    np.testing.assert_array_equal(reference.output.to_numpy(), [0, 6, 9, 12, 0, 0, 0])
    probe = tmp_path / "consume_bounded_range.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class NoFrontend(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoFrontend())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            models = [code.host.Model(7, 3), code.host.Model(19, 65)]
            calls = [model.graph().bind({}) for model in models]
            for model, call in zip(models, calls):
                assert call.info['resource_bytes'] == (model.n - 1) * model.width * 4
                for count in (-1, 0, 4, model.n + 8):
                    for prepared in (False, True):
                        model.active.from_numpy(np.array(count, np.int32))
                        model.output.from_numpy(np.full(model.n, -1., np.float32))
                        call.run() if prepared else model.step()
                        indices = np.arange(model.n)
                        expected = np.where((indices >= 1) & (indices < count),
                                            (indices + 1) * model.width, -1.)
                        np.testing.assert_array_equal(model.output.to_numpy(), expected)
            for call in calls:
                call.close()
        print('BOUNDED_LOCAL_SOURCE_FREE_OK')
    """),
        encoding="utf8",
    )
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        cwd=tmp_path,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "BOUNDED_LOCAL_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize("bound", ["self.active[None]", "ti.min(self.active[None], self.n) + self.active[None]"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_unbounded_device_local_workspace(tmp_path, monkeypatch, bound):
    source = BOUNDED_LOCAL_TENSOR_SOURCE.replace("ti.min(self.active[None], self.n)", bound)
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="declared range/ndrange iteration domain"):
        ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cfg.arch)


MODEL_TENSOR_COPY_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, dof: int):
        global constructors
        constructors += 1
        self.n = n
        self.dof = dof
        self.values = ti.Vector.field(self.dof, ti.f32, shape=self.n)
        self.output = ti.Vector.field(self.dof, ti.f32, shape=self.n)
        self.result = ti.field(ti.f32, shape=self.n)

    @ti.func
    def copy(self, i, gain):
        self.output[i] = ti.Vector.zero(ti.f32, self.dof)
        self.values[i] = gain
        for j in range(self.dof):
            self.values[i][j] += i + 2 * j
        left = right = self.values[i]
        left[0] += 2.0
        self.values[i] = 0.0
        self.output[i] = right
        # Both RHS elements must be read before either destination changes.
        self.values[i], self.output[i] = self.output[i], self.values[i]
        right = self.output[i]
        return left[0] + right[0]

    @ti.kernel
    def step(self, gain: ti.f32):
        for i in range(self.n):
            self.result[i] = self.copy(i, gain)

    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32))
        return builder.compile()
"""


@pytest.mark.parametrize("matrix", [False, True])
@pytest.mark.parametrize("helper_kind", ["func", "real_func"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_model_tensor_value_copies(tmp_path, monkeypatch, matrix, helper_kind):
    source = MODEL_TENSOR_COPY_SOURCE
    if matrix:
        source = source.replace("ti.Vector.field(self.dof,", "ti.Matrix.field(self.dof, 2,")
        source = source.replace("ti.Vector.zero(ti.f32, self.dof)", "ti.Matrix.zero(ti.f32, self.dof, 2)")
        source = source.replace("for j in range(self.dof):\n            self.values[i][j] += i + 2 * j",
                                "for j, k in ti.ndrange(self.dof, 2):\n            self.values[i][j, k] += i + 2 * j + 3 * k")
        source = source.replace("left[0]", "left[0, 1]").replace("right[0]", "right[0, 1]")
    if helper_kind == "real_func":
        source = source.replace("@ti.func\n    def copy(self, i, gain):",
                                "@ti.real_func\n    def copy(self, i: ti.i32, gain: ti.f32) -> ti.f32:")
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cfg.arch)
    assert sys.modules["definition_fixture.model"].constructors == 0
    entries = [entry for entry in manifest["entries"].values() if entry["definition"].endswith("Model.step")]
    assert len(entries) == 1
    # One constructor, chained local copies, two swap snapshots, reassignment.
    assert sum(item["kind"] == "local_tensor_workspace" for item in entries[0]["captures"]) == 6
    expected = package.Model(7, 3)
    expected.step(4.0)
    values = 4.0 + np.arange(7)[:, None] + 2 * np.arange(3)[None, :]
    if matrix:
        values = values[:, :, None] + 3 * np.arange(2)
    np.testing.assert_array_equal(expected.values.to_numpy(), values)
    np.testing.assert_array_equal(expected.output.to_numpy(), 0.0)
    np.testing.assert_array_equal(expected.result.to_numpy(), 6.0 + np.arange(7) + (3 if matrix else 0))
    probe = tmp_path / "consume_copies.py"
    probe.write_text(textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class NoFrontend(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoFrontend())
        from taichi_forge_runtime.aot import Runtime, load_package
        def check(model, gain):
            values = gain + np.arange(model.n)[:, None] + 2 * np.arange(model.dof)[None, :]
            if sys.argv[3] == '2':
                values = values[:, :, None] + 3 * np.arange(2)
            np.testing.assert_array_equal(model.values.to_numpy(), values)
            np.testing.assert_array_equal(model.output.to_numpy(), 0.)
            np.testing.assert_array_equal(model.result.to_numpy(),
                gain + 2. + np.arange(model.n) + (3 if sys.argv[3] == '2' else 0))
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            models = [code.host.Model(7, 3), code.host.Model(19, 65)]
            calls = []
            for model, gain in zip(models, (4., 7.)):
                model.step(gain)
                check(model, gain)
                call = model.graph().bind({'gain': gain + 1.})
                assert call.info['resource_bytes'] == model.n * model.dof * int(sys.argv[3]) * 4 * 6
                calls.append(call)
            original_array, original_wait = runtime.ndarray, runtime.wait
            def forbidden(*args, **kwargs):
                raise AssertionError('prepared copy allocated or waited on the Host')
            runtime.ndarray = runtime.wait = forbidden
            try:
                for unused in range(2):
                    for call in reversed(calls):
                        call.run()
            finally:
                runtime.ndarray, runtime.wait = original_array, original_wait
            calls[0].close()
            calls[1].run()
            for model, gain in zip(models, (5., 8.)):
                check(model, gain)
            calls[1].close()
        print('MODEL_TENSOR_COPIES_SOURCE_FREE_OK')
    """), encoding="utf8")
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        '2' if matrix else '1',
        cwd=tmp_path,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "MODEL_TENSOR_COPIES_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize("mismatch", ["extent", "dtype", "rank"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_model_tensor_copy_rejects_incompatible_values(tmp_path, monkeypatch, mismatch):
    source = MODEL_TENSOR_COPY_SOURCE
    replacement = {
        "extent": "ti.Vector.field(self.n, ti.f32, shape=self.n)",
        "dtype": "ti.Vector.field(self.dof, ti.i32, shape=self.n)",
        "rank": "ti.Matrix.field(self.dof, 2, ti.f32, shape=self.n)",
    }[mismatch]
    source = source.replace("self.output = ti.Vector.field(self.dof, ti.f32, shape=self.n)",
                            "self.output = " + replacement)
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="matching element type and extent relations"):
        ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cfg.arch)
    assert not (tmp_path / "sdk" / "package.json").exists()


@pytest.mark.parametrize("ndrange", [False, True])
@pytest.mark.parametrize("helper_kind", ["func", "real_func", "nested_real_func", "library"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_model_local_tensors_use_invocation_workspace(tmp_path, monkeypatch, ndrange, helper_kind):
    source = MODEL_LOCAL_TENSOR_SOURCE
    if helper_kind == "library" and ti.cfg.arch not in (ti.x64, ti.cuda):
        pytest.skip("bc-library requires x64 or CUDA")
    if helper_kind != "func":
        decorator = "func" if helper_kind == "library" else "real_func"
        source = source.replace("@ti.func\n    def solve(self, i, gain):",
                                f"@ti.{decorator}\n    def solve(self, i: ti.i32, gain: ti.f32) -> ti.f32:")
        if helper_kind == "nested_real_func":
            source = source.replace("def solve(self,", "def inner(self,")
            source += """
    @ti.real_func
    def solve(self, i: ti.i32, gain: ti.f32) -> ti.f32:
        return self.inner(i, gain)
"""
    if ndrange:
        source = source.replace("for i in range(1, self.n):", "for i, unused in ti.ndrange((1, self.n), 1):")
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cfg.arch,
                                     artifact_format='bc-library' if helper_kind == 'library' else None)
    assert manifest["version"] == 27
    assert sys.modules["definition_fixture.model"].constructors == 0
    entries = [entry for entry in manifest["entries"].values() if entry["definition"].endswith("Model.step")]
    assert len(entries) == 1
    captures = entries[0]["captures"]
    workspaces = [item for item in captures if item["kind"] == "local_tensor_workspace"]
    assert len(workspaces) == 3  # vector, matrix, independent value copy
    expected = package.Model(7, 3)
    expected.step(2.0)
    answer = np.where(np.arange(7) % 2 == 1, (np.arange(7) + 1) * 5 * 4, 0)
    np.testing.assert_array_equal(expected.result.to_numpy(), answer)
    probe = tmp_path / "consume_locals.py"
    probe.write_text(textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class NoFrontend(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoFrontend())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            models = [code.host.Model(7, 3), code.host.Model(19, 65), code.host.Model(11, 129)]
            gains = [2.0, 4.0, 7.0]
            original_wait, waits = runtime.wait, []
            def observed_wait():
                waits.append(True)
                return original_wait()
            runtime.wait = observed_wait
            for model, gain in zip(models, gains):
                model.step(gain)
            runtime.wait = original_wait
            assert not waits, 'void local workspace call added a Runtime.wait'
            for model, gain in zip(models, gains):
                indices = np.arange(model.n)
                expected = np.where(indices % 2 == 1, (indices + 1) * (2 * gain + 1) * (model.dof + 1), 0)
                np.testing.assert_array_equal(np.frombuffer(model.result.read(), np.float32), expected)
            runtime.wait()
            def resource_snapshot():
                # A binding may retain one alternate scalar frame. Neither
                # frame may own extra scratch or leave retired handles behind.
                prepared_handles = set()
                for model in models:
                    current, = model._forge_package_calls.values()
                    other = current._alternate
                    if other is not None:
                        assert other._alternate is None
                        assert other.workspaces == current.workspaces
                    for frame in (current, other):
                        if frame is not None and frame.prepared is not None:
                            prepared_handles.add(frame.prepared._handle)
                assert {h for kind, h in runtime._resources if kind == 'prepared'} == prepared_handles
                return {item for item in runtime._resources if item[0] != 'prepared'}
            resources = resource_snapshot()
            original_array = runtime.ndarray
            def no_hot_allocation(*args, **kwargs):
                raise AssertionError('ordinary replay allocated unchanged workspace')
            runtime.ndarray = no_hot_allocation
            try:
                for model in models:
                    model.step(3.0)  # Scalar rebinding reuses the same scratch.
            finally:
                runtime.ndarray = original_array
            runtime.wait()
            assert resource_snapshot() == resources, 'workspace resources leaked'
            import struct
            try:
                models[0].step('invalid scalar')
            except (TypeError, ValueError, struct.error):
                pass
            else:
                raise AssertionError('invalid scalar accepted')
            models[0].step(3.0)  # Failed rebind must not retire the cached scratch.
            runtime.wait()
            assert resource_snapshot() == resources
            from taichi_forge_runtime.aot import _package
            original_capture = _package.capture_value
            def changed_after_snapshot(owner, spec):
                value = original_capture(owner, spec)
                if owner is models[0] and spec['name'] == 'dof':
                    owner.dof = 2**30
                return value
            _package.capture_value = changed_after_snapshot
            try:
                models[0].step(2.0)
            finally:
                _package.capture_value = original_capture
                models[0].dof = 3
            indices = np.arange(7)
            np.testing.assert_array_equal(models[0].result.to_numpy(),
                np.where(indices % 2 == 1, (indices + 1) * 5 * 4, 0))
            runtime.wait()
            assert resource_snapshot() == resources
            model = models[0]
            original_dof = model.dof
            for invalid in (0, 2**30):
                model.dof = invalid
                try:
                    model.step(1.0)
                except ValueError as error:
                    assert 'tensor axes' in str(error) or 'indexing range' in str(error)
                else:
                    raise AssertionError('invalid workspace extent accepted')
                assert resource_snapshot() == resources
            model.dof = original_dof
            model.n = 1
            model.step(1.0)  # empty range, no model-sized scratch allocation
            runtime.wait()
            assert resource_snapshot() == resources
            model.n = 7
            runtime.ndarray = no_hot_allocation
            try:
                model.step(1.0)  # Regrowth within retained capacity is also free.
            finally:
                runtime.ndarray = original_array
            runtime.wait()
            assert resource_snapshot() == resources
            graphs = [model.graph(mixed=True) for model in models]
            prepared = [graph.bind({'gain': gain}) for graph, gain in zip(graphs, gains)]
            for call, model in zip(prepared, models):
                assert call.info['resource_bytes'] == (model.n - 1) * (5 * model.dof + 1) * 4
            # A second bind of the same Graph also owns independent scratch.
            extra = graphs[0].bind({'gain': 9.0})
            from taichi_forge_runtime.aot import _package_graph
            original_graph_capture = _package_graph.capture_value
            _package_graph.capture_value = changed_after_snapshot
            try:
                frozen = graphs[0].bind({'gain': 2.0})
            finally:
                _package_graph.capture_value = original_graph_capture
                models[0].dof = 3
            original_array = runtime.ndarray
            def no_allocation(*args, **kwargs):
                raise AssertionError('prepared replay allocated a Python workspace')
            runtime.ndarray = no_allocation
            waits.clear()
            runtime.wait = observed_wait
            try:
                for _ in range(2):
                    extra.run()
                    frozen.run()
                    for call in reversed(prepared):
                        call.run()
            finally:
                runtime.ndarray = original_array
                runtime.wait = original_wait
            assert not waits, 'prepared replay added a Runtime.wait'
            # Closing an in-flight instance must leave the others usable.
            extra.close()
            frozen.close()
            prepared[0].close()
            prepared[1].run()
            for model, gain in zip(models, gains):
                indices = np.arange(model.n)
                expected = np.where(indices % 2 == 1, (indices + 1) * (2 * gain + 1) * (model.dof + 1), 0)
                expected += np.where(indices >= 1, (indices + 1) * gain * (model.dof + 1), 0)
                np.testing.assert_array_equal(model.result.to_numpy(), expected)
            for call in prepared[1:]:
                call.close()
            runtime.wait()
            assert resource_snapshot() == resources, 'prepared workspaces leaked'
            for invalid in (0, 2**30):
                models[0].dof = invalid
                try:
                    graphs[0].bind({'gain': 1.0})
                except ValueError as error:
                    assert 'tensor axes' in str(error) or 'indexing range' in str(error)
                else:
                    raise AssertionError('invalid Graph workspace extent accepted')
                assert resource_snapshot() == resources
            models[0].dof = 3
        print('MODEL_LOCAL_TENSOR_SOURCE_FREE_OK')
    """), encoding="utf8")
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        cwd=tmp_path,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "MODEL_LOCAL_TENSOR_SOURCE_FREE_OK" in result.stdout


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_real_local_workspaces_share_code_across_call_ranges(tmp_path, monkeypatch):
    source = MODEL_LOCAL_TENSOR_SOURCE.replace(
        "@ti.func\n    def solve(self, i, gain):",
        "@ti.real_func\n    def solve(self, i: ti.i32, gain: ti.f32) -> ti.f32:",
    )
    begin = source.index("    @ti.kernel\n    def step")
    end = source.index("    @ti.kernel\n    def accumulate")
    source = source[:begin] + """
    @ti.kernel
    def step(self, gain: ti.f32):
        for i in range(self.n):
            self.result[i] = self.solve(i, gain)
        for i in range(1, self.n):
            self.result[i] += self.solve(i, gain)
        self.result[0] += self.solve(0, gain)

""" + source[end:]
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cfg.arch)
    entry = next(item for item in manifest["entries"].values() if item["definition"].endswith("Model.step"))
    assert len([item for item in entry["captures"] if item["kind"] == "local_tensor_workspace"]) == 3
    expected = package.Model(7, 3)
    expected.step(2.0)
    np.testing.assert_array_equal(expected.result.to_numpy(), (np.arange(7) + 1) * 16)
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for n, dof in ((1, 3), (19, 65), (11, 129)):
            model = code.host.Model(n, dof)
            with model.graph().bind({"gain": 3.0}) as prepared:
                assert prepared.info["resource_bytes"] == n * dof * 4 * 4
                prepared.run()
                np.testing.assert_array_equal(model.result.to_numpy(), (np.arange(n) + 1) * 6 * (dof + 1))


@pytest.mark.parametrize("failure", ["device_extent", "mutable_alias", "device_range", "real_device_range", "recursive_real_func"])
@test_utils.test(arch=[ti.cpu, ti.vulkan], offline_cache=False)
def test_package_rejects_unproven_model_local_workspaces(tmp_path, monkeypatch, failure):
    source = MODEL_LOCAL_TENSOR_SOURCE
    if failure == "device_extent":
        source = source.replace("ti.Vector.zero(ti.f32, self.dof)", "ti.Vector.zero(ti.f32, ti.cast(self.result[0], ti.i32))")
        message = "immutable declared dimensions"
    elif failure == "mutable_alias":
        source = source.replace("forward = ti.Vector.zero(ti.f32, self.dof)",
                                "size = self.dof\n        forward = ti.Vector.zero(ti.f32, size)")
        message = "immutable declared dimensions"
    elif failure in ("device_range", "real_device_range"):
        source = source.replace("range(1, self.n)", "range(1, ti.cast(self.result[0], ti.i32))", 1)
        if failure == "real_device_range":
            source = source.replace("@ti.func\n    def solve(self, i, gain):",
                                    "@ti.real_func\n    def solve(self, i: ti.i32, gain: ti.f32) -> ti.f32:")
        message = "declared range/ndrange iteration domain"
    else:
        source = source.replace("@ti.func\n    def solve(self, i, gain):",
                                "@ti.real_func\n    def solve(self, i: ti.i32, gain: ti.f32) -> ti.f32:")
        source = source.replace("forward = ti.Vector.zero(ti.f32, self.dof)",
                                "if i > 0:\n            return self.solve(i - 1, gain)\n        forward = ti.Vector.zero(ti.f32, self.dof)")
        message = "Recursive real_func captures"
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match=message):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()
