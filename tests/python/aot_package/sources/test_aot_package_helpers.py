"""Callable helpers, effect summaries and portable library bodies."""

import json
import os
from pathlib import Path
import sys
import zipfile

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _source_package
from tests.python.aot_package.support.resources import RESOURCE_FACTORY_SOURCE, _shader_bytes


@test_utils.test(arch=ti.cuda, offline_cache=False)
@pytest.mark.parametrize("fail_export", [False, True])
@pytest.mark.parametrize("cleanup", [None, False, True])
def test_package_bitcode_library_preserves_jit_functions(tmp_path, monkeypatch, fail_export, cleanup):
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation

    original_compile = PackageCompilation.compile
    original_release = PackageCompilation._release_functions
    original_attach = PackageCompilation.attach
    sealed_units = []
    retired = []

    def attach(transaction, module, **kwargs):
        if cleanup is not None:
            module._aot_builder._set_ir_cleanup_for_testing(cleanup)
        return original_attach(transaction, module, **kwargs)

    def release(transaction, keep=()):
        definitions = {(function, key): native for function in transaction.functions.values() if function is not None
                       for key, native in function.taichi_functions.items()}
        original_release(transaction, keep)
        assert all(native._definition_retired() == (key not in keep) for key, native in definitions.items())
        retired.extend(definitions.values())

    def observe(transaction, code):
        if fail_export and code.entry_definition[1].endswith('.second'):
            raise RuntimeError('injected package export failure')
        original_compile(transaction, code)
        stats = transaction.module._aot_builder._streaming_export_statistics()
        sealed_units.append(stats['shared_code_units'])
        # Ordinary production does not enable compiler lifecycle telemetry.
        assert stats['compiler_invocations'] == stats['disk_loads'] == stats['memory_cache_hits'] == 0
        assert ('aot_cleaned_units' in stats) == (cleanup is not False)

    monkeypatch.setattr(PackageCompilation, 'compile', observe)
    monkeypatch.setattr(PackageCompilation, '_release_functions', release)
    monkeypatch.setattr(PackageCompilation, 'attach', attach)
    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        s = ti.experimental.ResourceScope(self)
        s.dim('n')
        s.out = s.field(ti.i32, shape=s.dim('n'))
    @ti.func
    def untyped(self, value):
        return value * 3
    @ti.func
    def leaf(self, value: ti.i32) -> ti.i32:
        return value + 4
    @ti.func
    def shared(self, value: ti.i32):
        for i in range(self.n):
            self.out[i] = self.untyped(value) + self.leaf(i) + self.leaf(i) - i - 8
    @ti.kernel
    def first(self, value: ti.i32):
        for _ in range(1):
            self.shared(value)
    @ti.kernel
    def second(self, value: ti.i32):
        for _ in range(1):
            self.shared(value + 1)
    @ti.func
    def cooperative(self):
        ti.loop_config(block_dim=32)
        for i in range(self.n):
            values = ti.simt.block.SharedArray((32,), ti.i32)
            values[i % 32] = i
            ti.simt.block.sync()
            self.out[i] = values[(i + 1) % 32]
    @ti.kernel
    def parallel(self):
        self.cooperative()
'''
    package = _source_package(tmp_path, monkeypatch, source)
    functions = [package.model.Model.shared.func, package.model.Model.untyped.func]
    assert all(not f.is_real_function for f in functions)
    normal = package.model.Model(5)
    normal.first(2)
    expected = normal.out.to_numpy()
    if fail_export:
        from taichi_forge.aot._package import PackageExportError

        with pytest.raises(PackageExportError, match='injected package export failure'):
            ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library')
        assert retired and all(native._definition_retired() for native in retired)
        normal.first(4)
        np.testing.assert_array_equal(normal.out.to_numpy(), 12 + np.arange(5))
        return
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library')
    assert retired and all(native._definition_retired() for native in retired)
    # Function-local cleanup preserves both shared bodies for consumption.
    assert max(sealed_units) == 2
    assert all(not f.is_real_function and not f.taichi_functions for f in functions)
    with zipfile.ZipFile(tmp_path / 'sdk/code.tcm') as archive:
        units = [n for n in archive.namelist() if n.startswith('code_units/')]
        assert len(units) == 2
        import re
        references = [set(re.findall(rb'__ti_unit_[0-9a-f]{64}', archive.read(n))) for n in units]
        assert sorted(map(len, references)) == [1, 2]
        assert len(set.union(*references)) == 2
    normal.first(4)
    np.testing.assert_array_equal(normal.out.to_numpy(), 12 + np.arange(5))
    with Runtime('cuda') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        a, b = code.host.Model(5), code.host.Model(9)
        a.first(2)
        b.second(6)
        np.testing.assert_array_equal(a.out.to_numpy(), expected)
        np.testing.assert_array_equal(b.out.to_numpy(), 21 + np.arange(9))
        a.second(8)
        np.testing.assert_array_equal(a.out.to_numpy(), 27 + np.arange(5))
        np.testing.assert_array_equal(b.out.to_numpy(), 21 + np.arange(9))
        c = code.host.Model(64)
        c.parallel()
        expected = np.arange(64) // 32 * 32 + (np.arange(64) + 1) % 32
        np.testing.assert_array_equal(c.out.to_numpy(), expected)


def test_portable_helper_checks_optional_field_behind_static_branch():
    from taichi_forge.lang._jit_function_library import FunctionDependencyAnalysis

    def fallback():
        raise AssertionError("dependency inspection executed a Python default")

    @ti.data_oriented
    class Mesh:
        def __init__(self):
            self.mixed = False
            self.sidedness = None

        @ti.func
        def sided(self, i: ti.i32) -> ti.i32:
            value = 1
            if ti.static(self.mixed):
                value = self.sidedness[i]
            return value

        @ti.func
        def with_fallback(self) -> ti.i32:
            return ti.static(getattr(self, "mixed", fallback()))

        @ti.func
        def record_phase(self, state: ti.template(), phase: ti.template()):
            if ti.static(phase == 1 and self.mixed):
                state.total += self.sidedness[0]

        @ti.func
        def with_local_record(self, i: ti.i32) -> ti.i32:
            state = ti.Struct(total=i)
            for phase in ti.static(range(2)):
                self.record_phase(state, phase)
            return state.total

    mesh = Mesh()
    source = Mesh.sided.func
    args = (mesh, 0)
    assert FunctionDependencyAnalysis(allow_fields=True).dependencies(source, args) is not None
    assert FunctionDependencyAnalysis(allow_fields=False).dependencies(source, args) is None
    portable = FunctionDependencyAnalysis(allow_fields=False, package_fields=True)
    assert portable.dependencies(Mesh.with_local_record.func, args) is None
    declared = FunctionDependencyAnalysis(
        allow_fields=False, package_fields=True,
        declared_static=lambda owner, path: owner is mesh and path == ("mixed",))
    assert declared.dependencies(source, args) is not None
    assert declared.dependencies(Mesh.with_fallback.func, (mesh,)) is None


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_retains_helpers_for_declared_owner_branches(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
import taichi_forge as ti

@ti.data_oriented
class Model:
    def __init__(self, n: int, extra: bool):
        self.n = n
        self.extra = extra
        s = ti.experimental.ResourceScope(self)
        s.static('extra', choices=(False, True))
        s.out = s.field(ti.i32, shape=s.dim('n'))
        self.bias = None
        if self.extra:
            s.bias = s.field(ti.i32, shape=s.dim('n'), initialization='zero')

    @ti.func
    def sample(self, i: ti.i32, x: ti.i32) -> ti.i32:
        if ti.static(getattr(self, 'extra', False)):
            return ti.Vector([self.bias[(i + j) % self.n] + x for j in ti.static(range(2))]).sum()
        else:
            return x + 3

    @ti.kernel
    def step(self, x: ti.i32):
        for i in range(self.n):
            self.out[i] = self.sample(i, x) + self.sample(i, i)
""")
    def run(model):
        values = []
        for x in (1, 7, -2):
            if model.extra:
                model.bias.from_numpy(x + np.arange(5, dtype=np.int32))
            model.step(x)
            values.append(model.out.to_numpy())
        return values

    expected = [run(package.Model(5, extra)) for extra in (False, True)]
    sdk = tmp_path / 'sdk'
    ti.aot.export_package(package, sdk)
    with zipfile.ZipFile(sdk / 'code.tcm') as archive:
        calls = []
        for name in archive.namelist():
            if name.removesuffix('.b4').endswith('.spv'):
                words = np.frombuffer(_shader_bytes(archive, name), dtype='<u4')
                callees = []
                pos = 5
                while pos < len(words):
                    width, opcode = divmod(int(words[pos]), 1 << 16)
                    assert width
                    if opcode == 57:  # OpFunctionCall
                        callees.append(words[pos + 3])
                    pos += width
                if callees:
                    calls.append(callees)
        assert len(calls) == 2
        assert all(len(callees) == 2 and len(set(callees)) == 1 for callees in calls)
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", 0))
    with Runtime("vulkan", device_index=device) as runtime, load_package(runtime, sdk) as code:
        for extra, reference in zip((False, True), expected):
            np.testing.assert_array_equal(run(code.host.Model(5, extra)), reference)


def test_portable_helper_keeps_owner_flags_live_when_forwarded():
    from taichi_forge.lang._jit_function_library import FunctionDependencyAnalysis

    @ti.func
    def leaf(cooperative: ti.template() = False) -> ti.i32:
        if ti.static(cooperative):
            ti.simt.block.sync()
        return 1

    @ti.func
    def early(short: ti.template()) -> ti.i32:
        if ti.static(short):
            return 2
        return 1

    @ti.data_oriented
    class Owner:
        flag = False

        @ti.func
        def literal(self) -> ti.i32:
            return leaf(cooperative=False)

        @ti.func
        def mixed(self) -> ti.i32:
            return leaf(False) + leaf(self.flag)

    analysis = FunctionDependencyAnalysis(allow_fields=False, package_fields=True)
    owner = Owner()
    assert analysis.dependencies(Owner.literal.func, (owner,)) is not None
    assert analysis.dependencies(Owner.mixed.func, (owner,)) is None
    assert analysis.dependencies(leaf.func, (True,)) is None
    assert analysis.dependencies(early.func, (False,)) is not None
    assert analysis.dependencies(early.func, (True,)) is None


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_portable_helper_records_compiler_target_queries():
    from taichi_forge.lang._jit_function_library import FunctionDependencyAnalysis

    @ti.func
    def by_capability(x: ti.i32) -> ti.i32:
        y = x
        if ti.static(ti.lang.misc.is_extension_supported(ti.lang.impl.current_cfg().arch, ti.extension.data64)):
            y = x + 1
        return y

    @ti.func
    def by_target(x: ti.i32) -> ti.i32:
        y = x
        if ti.static(ti.lang.impl.current_cfg().arch == ti.vulkan):
            y = x + 2
        return y

    @ti.func
    def native_level(x: ti.i32) -> ti.i32:
        if ti.static(ti.lang.impl.get_runtime().prog.get_device_caps().get(ti.DeviceCapability.spirv_has_float64)):
            x += 1
        return x

    @ti.func
    def terminal(flag: ti.template(), owner: ti.template()) -> ti.i32:
        if ti.static(flag):
            return 3
        else:
            return owner.missing[0]

    def other_cfg():
        raise AssertionError("dependency analysis called an application config getter")

    @ti.func
    def by_owner(x: ti.i32) -> ti.i32:
        y = x
        if ti.static(other_cfg().arch == ti.vulkan):
            y = x + 2
        return y

    analysis = FunctionDependencyAnalysis(allow_fields=False, package_fields=True)
    target = int(ti.vulkan)
    supported = ti.lang.misc.is_extension_supported(ti.vulkan, ti.extension.data64)
    assert ("extension", target, int(ti.extension.data64), supported) in analysis.dependencies(by_capability.func, (1,))
    assert ("arch", target) in analysis.dependencies(by_target.func, (1,))
    assert analysis.dependencies(by_owner.func, (1,)) is None
    cap = ti.DeviceCapability.spirv_has_float64
    level = ti.lang.impl.get_runtime().prog.get_device_caps().get(cap)
    assert ("device_capability", cap, level) in analysis.dependencies(native_level.func, (1,))
    assert analysis.dependencies(terminal.func, (True, object())) is not None
    assert analysis.dependencies(terminal.func, (False, object())) is None


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_retains_atomic_array_effects_in_helpers(tmp_path, monkeypatch):
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation
    from taichi_forge.lang._jit_function_library import FunctionDependencyAnalysis

    @ti.func
    def local_atomic(local: ti.template()) -> ti.i32:
        return ti.atomic_or(local[0], 1)

    analysis = FunctionDependencyAnalysis(allow_fields=False, package_fields=True)
    assert analysis.dependencies(local_atomic.func, (object(),)) is None
    package = _source_package(tmp_path, monkeypatch, """
import taichi_forge as ti

@ti.func
def advance(state: ti.types.ndarray(dtype=ti.i32, ndim=1)) -> ti.i32:
    result = 0
    if state[0] < 0:
        print("negative", state[0])
    ti.atomic_or(state[2], ti.pow(2, 3))
    cell = ti.Matrix([[1, 2], [3, 4]])
    for i, j in ti.static(ti.ndrange(2, 2)):
        row = cell[i, :]
        result += ti.atomic_add(state[0], row[j])
    return result

@ti.kernel
def step(state: ti.types.ndarray(dtype=ti.i32, ndim=1)):
    for i in range(1):
        advance(state)
        state[1] = advance(state)
""", initializer="from .model import step\n")
    retained = set()
    original = PackageCompilation.library_function

    def observe(compilation, source, args, **options):
        unit = original(compilation, source, args, **options)
        if unit is not None:
            retained.add(source.func.__name__)
        return unit

    monkeypatch.setattr(PackageCompilation, "library_function", observe)
    sdk = tmp_path / "sdk"
    ti.aot.export_package(package, sdk)
    assert "advance" in retained
    with Runtime("vulkan", device_index=int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", 0))) as runtime, \
            load_package(runtime, sdk) as code:
        state = runtime.ndarray("i32", (3,))
        result = np.zeros(3, dtype=np.int32)
        state.write(result)
        for expected in ([20, 50, 8], [40, 130, 8]):
            code.host.step(state)
            state.read_into(result)
            np.testing.assert_array_equal(result, expected)


def test_portable_helper_distinguishes_none_template_from_optional_resource():
    from taichi_forge.lang._jit_function_library import FunctionDependencyAnalysis

    @ti.func
    def update(state: ti.template() = None) -> ti.i32:
        value = 1
        if ti.static(state is not None):
            state.value += 1
            value = state.value
        return value

    @ti.data_oriented
    class Owner:
        def __init__(self):
            self.optional = None

        @ti.func
        def default(self) -> ti.i32:
            return update()

        @ti.func
        def forwarded(self) -> ti.i32:
            return update(self.optional)

    @ti.func
    def rebound(state: ti.template()) -> ti.i32:
        state = 1
        value = 0
        if ti.static(state is None):
            value = 1
        return value

    analysis = FunctionDependencyAnalysis(allow_fields=False, package_fields=True)
    owner = Owner()
    assert analysis.dependencies(Owner.default.func, (owner,)) is not None
    assert analysis.dependencies(Owner.forwarded.func, (owner,)) is None
    assert analysis.dependencies(update.func, (object(),)) is None
    assert analysis.dependencies(rebound.func, (None,)) is None


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_keeps_local_template_writes_at_the_call_site(tmp_path, monkeypatch):
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation

    package = _source_package(tmp_path, monkeypatch, """
import taichi_forge as ti

@ti.func
def make_state(x):
    return ti.Struct(total=x)

@ti.func
def update(x: ti.i32, state: ti.template() = None) -> ti.i32:
    value = x
    if ti.static(state is None):
        value += 2
    else:
        state.total += x
    return value

@ti.func
def increment(state: ti.template(), phase: ti.template()):
    if ti.static(phase == 1):
        state.total += 3
    else:
        state.total -= 1

@ti.func
def solve(x: ti.i32) -> ti.i32:
    state = make_state(x)
    for phase in ti.static((1, 2)):
        increment(state, phase)
    for phase_index in ti.static(range(2)):
        increment(state, phase_index)
    return state.total

@ti.kernel
def step(a: ti.types.ndarray(dtype=ti.i32, ndim=1)):
    for i in range(a.shape[0]):
        state = ti.Struct(total=a[i])
        update(update(a[i]), state)
        a[i] = solve(state.total)
""", initializer="from .model import step\n")
    sdk = tmp_path / "state"
    retained = set()
    original = PackageCompilation.library_function

    def observe(compilation, source, args, **options):
        unit = original(compilation, source, args, **options)
        if unit is not None:
            retained.add(source.func.__name__)
        return unit

    monkeypatch.setattr(PackageCompilation, "library_function", observe)
    ti.aot.export_package(package, sdk)
    assert "solve" in retained and "increment" not in retained
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", 0))
    with Runtime("vulkan", device_index=device) as runtime, load_package(runtime, sdk) as code:
        array = runtime.ndarray("i32", (4,))
        initial = np.array([-1, 0, 3, 7], dtype=np.int32)
        array.write(initial)
        for _ in range(2):
            code.host.step(array)
        result = np.empty_like(initial)
        array.read_into(result)
        np.testing.assert_array_equal(result, 4 * initial + 18)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_defers_value_helper_until_materialization(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
import taichi_forge as ti

@ti.func
def deferred_adjust(value: ti.i32, bias: ti.i32) -> ti.i32:
    return value * 3 + bias

@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        s = ti.experimental.ResourceScope(self)
        s.dim("n")
        s.out = s.field(ti.i32, shape=s.dim("n"))
    @ti.kernel
    def step(self, gain: ti.i32):
        for i in range(self.n):
            self.out[i] = deferred_adjust(i, gain) + deferred_adjust(gain, self.n)

    @ti.func
    def read_output(self, i: ti.i32) -> ti.i32:
        return self.out[i]

    @ti.func
    def add_to_output(self, i: ti.i32, delta: ti.i32, state: ti.template() = None) -> ti.i32:
        if ti.static(state is None):
            if (ti.Vector([delta, -delta]) != 0).any() and not ti.math.isinf(delta) and not ti.math.isnan(delta):
                self.out[i] = self.read_output(i) + delta
        else:
            state.value += delta
        return self.read_output(i)

    @ti.func
    def bump_one(self, i: ti.i32):
        self.add_to_output(i, 1)

    @ti.func
    def bump_first(self):
        self.bump_one(0)

    @ti.kernel
    def bump(self):
        for i in range(self.n):
            if i == 0:
                self.bump_first()
            else:
                self.bump_one(i)
""")
    jit = package.Model(5)
    jit.step(3)
    expected = jit.out.to_numpy()
    sdk = tmp_path / 'sdk'
    ti.aot.export_package(package, sdk)
    with zipfile.ZipFile(sdk / 'code.tcm') as archive:
        if ti.cfg.arch == ti.vulkan:
            # OpFunctionCall carries the callee ID after result type and ID.
            import struct

            task_calls = []
            for name in archive.namelist():
                if name.removesuffix('.b4').endswith('.spv'):
                    callees = []
                    function_types = set()
                    data = _shader_bytes(archive, name)
                    words = struct.unpack(f'<{len(data) // 4}I', data)
                    pos = 5
                    while pos < len(words):
                        width, opcode = divmod(words[pos], 1 << 16)
                        assert width
                        if opcode == 5:  # OpName
                            value_name = data[(pos + 2) * 4 : (pos + width) * 4]
                            assert not (value_name.startswith(b'tmp') and value_name[3:4].isdigit())
                        if opcode == 57:
                            callees.append(words[pos + 3])
                        if opcode == 33:  # OpTypeFunction, including void()
                            signature = words[pos + 2:pos + width]
                            assert signature not in function_types
                            function_types.add(signature)
                        pos += width
                    if callees:
                        task_calls.append(callees)
            # step calls the same value unit twice. bump calls a resource
            # writer which in turn reads the same bound field twice.
            assert sorted((len(calls), len(set(calls))) for calls in task_calls) == [(2, 1), (6, 4)]
        else:
            assert any(b'deferred_adjust_' in archive.read(name)
                       for name in archive.namelist() if name.endswith('.bc'))
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", 0)) if ti.cfg.arch == ti.vulkan else 0
    with Runtime(ti.cfg.arch.name, device_index=device) as runtime, load_package(runtime, sdk) as code:
        a, b = code.host.Model(5), code.host.Model(11)
        a.step(3)
        np.testing.assert_array_equal(a.out.to_numpy(), expected)
        binding = next(iter(a._forge_package_calls.values()))
        assert binding.constant_args
        with binding.call.prepare(specialize=True, constant_args=binding.constant_args) as ready:
            b.step(2)
            a.step(7)
            np.testing.assert_array_equal(a.out.to_numpy(), 3 * np.arange(5) + 33)
            ready.run()
            np.testing.assert_array_equal(a.out.to_numpy(), expected)
            np.testing.assert_array_equal(b.out.to_numpy(), 3 * np.arange(11) + 19)
        b.bump()
        np.testing.assert_array_equal(b.out.to_numpy(), 3 * np.arange(11) + 20)
        a.bump()
        b.bump()
        np.testing.assert_array_equal(a.out.to_numpy(), expected + 1)
        np.testing.assert_array_equal(b.out.to_numpy(), 3 * np.arange(11) + 21)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_function_descriptors_follow_each_call_site(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
import taichi_forge as ti

@ti.func
def increment(a: ti.types.ndarray(dtype=ti.i32, ndim=1), i: ti.i32, delta: ti.i32) -> ti.i32:
    previous = a[i]
    a[i] = previous + delta
    return previous

@ti.func
def forward(a: ti.types.ndarray(dtype=ti.i32, ndim=1), i: ti.i32, delta: ti.i32) -> ti.i32:
    return increment(a, i, delta)

@ti.kernel
def mix(left: ti.types.ndarray(dtype=ti.i32, ndim=1), right: ti.types.ndarray(dtype=ti.i32, ndim=1), delta: ti.i32):
    for i in range(left.shape[0]):
        old = forward(left, i, delta)
        forward(right, i, old)
""", initializer="from .model import mix\n")
    sdk = tmp_path / "descriptors"
    ti.aot.export_package(package, sdk)
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", 0))
    with Runtime("vulkan", device_index=device) as rt, load_package(rt, sdk) as code:
        left, right = rt.ndarray("i32", (5,)), rt.ndarray("i32", (5,))
        initial = np.arange(5, dtype=np.int32)
        left.from_numpy(initial)
        right.from_numpy(initial + 10)
        code.host.mix(left, right, 3)
        np.testing.assert_array_equal(left.to_numpy(), initial + 3)
        np.testing.assert_array_equal(right.to_numpy(), 2 * initial + 10)
        code.host.mix(right, left, 7)
        np.testing.assert_array_equal(right.to_numpy(), 2 * initial + 17)
        np.testing.assert_array_equal(left.to_numpy(), 3 * initial + 13)
        code.host.mix(left, left, 1)
        np.testing.assert_array_equal(left.to_numpy(), 6 * initial + 27)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_late_scope_roles_use_host_projection(tmp_path, monkeypatch):
    source = RESOURCE_FACTORY_SOURCE + '''
@ti.data_oriented
class Model:
    def __init__(self):
        self.flag, self.gain = False, 2
    def select(self, flag, gain):
        self.flag, self.gain = flag, gain
        resource_scope(self, requires=('static',)).static('flag', choices=(False, True))
        resource_scope(self, requires=('value',)).value('gain', ti.i32)
    @ti.kernel
    def compute(self) -> ti.i32:
        value = self.gain
        if ti.static(self.flag):
            value += 7
        return value
'''
    package = _source_package(tmp_path, monkeypatch, source)
    ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime('x64') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        model = code.host.Model()
        for flag, gain in ((False, 3), (True, 5), (False, 11)):
            model.select(flag, gain)
            assert model.compute() == gain + (7 if flag else 0)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_streams_private_definitions_and_preserves_caller_cache(tmp_path, monkeypatch):
    import gc
    import weakref
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation

    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, first: bool, second: bool):
        self.n, self.first, self.second = n, first, second
        s = ti.experimental.ResourceScope(self)
        s.dim('n')
        s.static('first', choices=(False, True))
        s.static('second', choices=(False, True))
        s.out = s.field(ti.i32, shape=s.dim('n'))
    @ti.kernel
    def step(self, gain: ti.i32):
        for i in self.out:
            v = gain * i
            if ti.static(self.first):
                v += 3
            if ti.static(self.second):
                v -= 7
            self.out[i] = v
'''
    package = _source_package(tmp_path, monkeypatch, source)
    normal = package.model.Model(5, True, False)
    normal.step(2)
    component = ti.aot.Component.from_owner(normal)
    captured = component.compile(normal.step, 2)
    captured.run(component, normal, 2)
    np.testing.assert_array_equal(normal.out.to_numpy(), 2*np.arange(5)+3)
    original_kernel = normal.step._primal
    original_cache = dict(original_kernel.compiled_kernels)
    runtime = ti.lang.impl.get_runtime()
    runtime.collect_unused_kernel_definitions(force=True)
    baseline = runtime.prog._debug_kernel_definition_count()
    baseline_trees = runtime.prog._debug_snode_metadata_stats()['active_tree_count']
    compile_one = PackageCompilation.compile
    automatic_gc = gc.isenabled()
    observed = []
    build_stats = []

    def observe(transaction, code):
        assert not gc.isenabled()
        assert code.kernel is not original_kernel
        source = weakref.ref(code.kernel.compiled_kernels[code.key])
        compile_one(transaction, code)
        # Native source leases, not just the Python dictionary, are reclaimed
        # before the next static combination is materialized.
        observed.append(runtime.prog._debug_kernel_definition_count())
        assert source() is None
        assert observed[-1] == baseline
        assert original_kernel.compiled_kernels == original_cache
        stats = transaction.module._aot_builder._streaming_export_statistics()
        if stats:
            assert stats['resident_ir_modules'] == stats['resident_templates'] == 0
            assert stats['serialized_code_bytes'] > 0
        build_stats.append(stats)

    monkeypatch.setattr(PackageCompilation, 'compile', observe)
    runtime.set_kernel_executable_lifecycle_telemetry_enabled(True)
    for attempt in range(2):
        runtime.debug_kernel_executable_lifecycle_stats(True)
        output = tmp_path / f'sdk{attempt}'
        manifest = ti.aot.export_package(package, output)
        assert gc.isenabled() == automatic_gc
        assert runtime.prog._debug_snode_metadata_stats()['active_tree_count'] == baseline_trees
        assert not runtime._pending_aot_snode_trees
        assert len(manifest['entries']) == 2  # one step plus the fixture's unused kernel
        steps = [item for item in manifest['entries'].values() if item['definition'].endswith('.Model.step')]
        assert len(steps) == 1
        assert {c['name'] for c in steps[0]['captures'] if c.get('prepare_static')} == {'first', 'second'}
        # Write facts must come from those AOT assets, without another compile
        # using the producer JIT target/options just to inspect their effects.
        assert runtime.debug_kernel_executable_lifecycle_stats()['compiler_invocations'] <= 2
        if build_stats[-1]:
            assert build_stats[-1]['compiler_invocations'] <= 2
            assert build_stats[-1]['physical_code_entries'] == 2
        for item in manifest['entries'].values():
            if item['definition'].endswith('.Model.step'):
                assert item['resource_effects'] == dict(precision='compiler_proven', arguments={'1': 'write'})
        with Runtime(manifest['target']) as target, load_package(target, output) as code:
            for n, first, second in ((3, False, False), (7, True, False), (2, False, True), (11, True, True)):
                owner = code.host.Model(n, first, second)
                owner.step(4)
                np.testing.assert_array_equal(owner.out.to_numpy(), 4*np.arange(n)+3*first-7*second)
        normal.step(4)
        captured.run(component, normal, 6)
        np.testing.assert_array_equal(normal.out.to_numpy(), 6*np.arange(5)+3)
        assert original_kernel.compiled_kernels == original_cache
    assert len(observed) == 4

    def fail_after_export(transaction, code):
        observe(transaction, code)
        raise RuntimeError('injected export failure')

    monkeypatch.setattr(PackageCompilation, 'compile', fail_after_export)
    with pytest.raises(ValueError, match='injected export failure'):
        ti.aot.export_package(package, tmp_path / 'failed')
    assert gc.isenabled() == automatic_gc
    assert not (tmp_path / 'failed').exists()
    assert original_kernel.compiled_kernels == original_cache
    assert runtime.prog._debug_kernel_definition_count() == baseline
    assert runtime.prog._debug_snode_metadata_stats()['active_tree_count'] == baseline_trees
    assert not runtime._pending_aot_snode_trees
    captured.run(component, normal, 8)
    np.testing.assert_array_equal(normal.out.to_numpy(), 8*np.arange(5)+3)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_preserves_disabled_automatic_gc(tmp_path, monkeypatch):
    import gc
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation

    package = _source_package(tmp_path, monkeypatch, '''
import taichi_forge as ti
@ti.kernel
def value() -> ti.i32:
    return 5
''', initializer='from .model import value\n')
    automatic_gc = gc.isenabled()
    try:
        gc.disable()
        manifest = ti.aot.export_package(package, tmp_path / 'sdk')
        assert not gc.isenabled()
        with Runtime(manifest['target']) as target, load_package(target, tmp_path / 'sdk') as code:
            assert code.host.value() == 5

        def fail(transaction, code):
            raise RuntimeError('injected export failure')

        monkeypatch.setattr(PackageCompilation, 'compile', fail)
        with pytest.raises(ValueError, match='injected export failure'):
            ti.aot.export_package(package, tmp_path / 'failed')
        assert not gc.isenabled()
    finally:
        if automatic_gc:
            gc.enable()


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_retires_witnesses_when_owner_construction_fails(tmp_path, monkeypatch):
    from taichi_forge.aot._package_export.resources import fields as _package_fields

    package = _source_package(tmp_path, monkeypatch, '''
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        s = ti.experimental.ResourceScope(self)
        s.values = s.field(ti.i32, shape=s.dim('n'))
    @ti.kernel
    def fill(self):
        for i in self.values:
            self.values[i] = i + 5
''')
    caller = ti.field(ti.i32)
    builder = ti.FieldsBuilder()
    builder.dense(ti.i, 3).place(caller)
    caller_tree = builder._finalize_for_aot()
    runtime = ti.lang.impl.get_runtime()
    runtime.materialize(for_aot=True)
    baseline = runtime.prog._debug_snode_metadata_stats()['active_tree_count']
    pending = tuple(runtime._pending_aot_snode_trees)
    created = []
    construct = _package_fields.construct_fields

    def fail_after_fields(owner, *args, **kwargs):
        result = construct(owner, *args, **kwargs)
        created.extend(getattr(owner, '_forge_package_field_trees', ()))
        if created:
            raise RuntimeError('injected owner construction failure')
        return result

    with monkeypatch.context() as patch:
        patch.setattr(_package_fields, 'construct_fields', fail_after_fields)
        with pytest.raises(RuntimeError, match='injected owner construction failure'):
            ti.aot.export_package(package, tmp_path / 'failed')
    assert created and all(tree.destroyed for tree in created)
    assert runtime.prog._debug_snode_metadata_stats()['active_tree_count'] == baseline
    assert tuple(runtime._pending_aot_snode_trees) == pending
    assert not caller_tree.destroyed

    # Retry in the same Program, then resume the caller's compile-only layout.
    ti.aot.export_package(package, tmp_path / 'retry')
    assert runtime.prog._debug_snode_metadata_stats()['active_tree_count'] == baseline
    assert tuple(runtime._pending_aot_snode_trees) == pending
    caller[0] = 19
    assert caller[0] == 19
    caller_tree.destroy()


@pytest.mark.parametrize("failure", [False, True])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_witness_retirement_batches_cache_cleanup(monkeypatch, failure):
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation
    from taichi_forge._snode.snode_tree import SNodeTree

    caller = ti.field(ti.i32, shape=3)

    @ti.kernel
    def fill(value: ti.i32):
        for i in caller:
            caller[i] = value + i

    fill(7)
    caller_cache = dict(fill._primal.compiled_kernels)
    runtime = ti.lang.impl.get_runtime()
    baseline = runtime.prog._debug_snode_metadata_stats()["active_tree_count"]
    compilation = PackageCompilation()
    for n in (2, 4, 8):
        field = ti.field(ti.i32)
        builder = ti.FieldsBuilder()
        builder.dense(ti.i, n).place(field)
        compilation.field_trees.append(builder._finalize_for_aot())
    trees = tuple(compilation.field_trees)
    clear, destroy = runtime.clear_compiled_functions, SNodeTree._destroy
    flushes = []

    def clear_once():
        flushes.append(sum(tree.destroyed for tree in trees))
        clear()

    def destroy_with_failure(tree, **kwargs):
        if failure and tree is trees[1]:
            raise RuntimeError("injected private tree retirement failure")
        return destroy(tree, **kwargs)

    monkeypatch.setattr(runtime, "clear_compiled_functions", clear_once)
    monkeypatch.setattr(SNodeTree, "_destroy", destroy_with_failure)
    if failure:
        with pytest.raises(RuntimeError, match="injected private tree retirement"):
            compilation._release()
        assert flushes == [1]
        assert compilation.field_trees == list(trees[:2])
        assert not trees[0].destroyed and not trees[1].destroyed and trees[2].destroyed
        assert trees[2] not in runtime._pending_aot_snode_trees
        monkeypatch.setattr(SNodeTree, "_destroy", destroy)
    compilation._release()
    assert flushes == ([1, 3] if failure else [3])
    compilation._release()
    assert flushes == ([1, 3] if failure else [3])
    assert not compilation.field_trees
    assert all(tree.destroyed for tree in trees)
    assert runtime.prog._debug_snode_metadata_stats()["active_tree_count"] == baseline
    assert fill._primal.compiled_kernels == caller_cache
    fill(11)
    np.testing.assert_array_equal(caller.to_numpy(), np.arange(3) + 11)


@pytest.mark.parametrize('failure', ('transient', 'persistent', 'archive'))
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_publication_preserves_completed_output(tmp_path, monkeypatch, failure):
    from taichi_forge.aot import _package
    from taichi_forge.aot.module import Module

    package = _source_package(tmp_path, monkeypatch, '''
import taichi_forge as ti
@ti.kernel
def value() -> ti.i32:
    return 7
''', initializer='from .model import value\n')
    output = tmp_path / 'sdk'
    rename = Path.rename
    archive = Module.archive
    attempts, archives, sleeps = [], [], []
    monkeypatch.setattr(_package.time, 'sleep', sleeps.append)

    def save(module, path, **kwargs):
        archives.append(path)
        if failure == 'archive':
            Path(path).write_bytes(b'incomplete archive')
            raise OSError('injected archive failure')
        return archive(module, path, **kwargs)

    def publish(path, destination):
        if Path(destination) == output:
            attempts.append(path)
            assert (path / 'package.json').is_file()
            if failure == 'persistent' or len(attempts) <= 2:
                error = PermissionError('injected Windows sharing denial')
                error.winerror = 5
                raise error
        return rename(path, destination)

    monkeypatch.setattr(Module, 'archive', save)
    monkeypatch.setattr(Path, 'rename', publish)
    if failure == 'archive':
        with pytest.raises(OSError, match='injected archive failure'):
            ti.aot.export_package(package, output)
        assert not output.exists()
        assert not list(tmp_path.glob('.forge-package-*'))
        assert len(archives) == 1 and not attempts
        return
    if failure == 'persistent':
        with pytest.raises(_package.PackageExportError, match='complete package is preserved') as failure_info:
            ti.aot.export_package(package, output)
        assert len(attempts) == 6
        assert not output.exists()
        staged, = tmp_path.glob('.forge-package-*')
        assert str(staged) in str(failure_info.value)
        # Recover the existing archive without invoking the compiler or exporter.
        rename(staged, output)
    else:
        ti.aot.export_package(package, output)
        assert len(attempts) == 3
    assert len(archives) == 1
    assert sleeps and not list(tmp_path.glob('.forge-package-*'))
    manifest = json.loads((output / 'package.json').read_text())
    with Runtime(manifest['target']) as target, load_package(target, output) as code:
        assert code.host.value() == 7


@pytest.mark.parametrize('change_source', [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_layout_only_owners_retire_before_publication(tmp_path, monkeypatch, change_source):
    import weakref
    from taichi_forge.aot import _package
    from taichi_forge.aot._package_export.owners.owner_graph import OwnerGraph
    from taichi_forge.aot.module import Module

    package = _source_package(tmp_path, monkeypatch, '''
import taichi_forge as ti
@ti.data_oriented
class Storage:
    def __init__(self, n: int):
        self.n = n
        s = ti.experimental.ResourceScope(self)
        s.values = s.field(ti.i32, shape=s.dim('n'), initialization='zero')
    @ti.kernel
    def fill(self, value: ti.i32):
        for i in self.values:
            self.values[i] = value + i
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        s = ti.experimental.ResourceScope(self)
        s.storage = Storage(n)
@ti.kernel
def answer() -> ti.i32:
    return 7
''', initializer='from .model import Model, answer\n')
    caller = ti.field(ti.i32, shape=3)
    caller[0] = 19
    runtime = ti.lang.impl.get_runtime()
    baseline = runtime.prog._debug_snode_metadata_stats()['active_tree_count']
    archive, publish = Module.archive, _package._publish_package
    boundaries, storage_constructions, graphs = [], [], []
    construct = OwnerGraph.construct

    def construct_once(graph, identity, **kwargs):
        if not graphs:
            graphs.append(weakref.ref(graph))
        if identity == 'definition_fixture.model.Storage' and not kwargs.get('path'):
            storage_constructions.append(identity)
        return construct(graph, identity, **kwargs)

    def save(module, path, **kwargs):
        # Storage's own layout is sufficient; Model must not construct another
        # Storage allocation just to publish its ordinary Host constructor.
        assert runtime.prog._debug_snode_metadata_stats()['active_tree_count'] == baseline + 1
        # The numerical Storage owner also supplies its Host layout contract.
        assert len(storage_constructions) == 1
        boundaries.append('archive')
        result = archive(module, path, **kwargs)
        if change_source:
            source = Path(sys.modules['definition_fixture.model'].__file__)
            with source.open('a', encoding='utf8') as stream:
                stream.write('\n# concurrent source change\n')
        return result

    def publish_released(*args):
        assert graphs[0]() is None
        assert runtime.prog._debug_snode_metadata_stats()['active_tree_count'] == baseline
        assert caller[0] == 19
        boundaries.append('publish')
        return publish(*args)

    monkeypatch.setattr(Module, 'archive', save)
    monkeypatch.setattr(_package, '_publish_package', publish_released)
    monkeypatch.setattr(OwnerGraph, 'construct', construct_once)
    output = tmp_path / 'sdk'
    if change_source:
        with pytest.raises(_package.PackageExportError, match='Source changed during export'):
            ti.aot.export_package(package, output)
        assert boundaries == ['archive'] and not output.exists()
        assert not list(tmp_path.glob('.forge-package-*'))
    else:
        manifest = ti.aot.export_package(package, output)
        assert boundaries == ['archive', 'publish']
        with Runtime(manifest['target']) as target, load_package(target, output) as code:
            assert code.host.answer() == 7
            for n in (3, 7):
                model = code.host.Model(n)
                np.testing.assert_array_equal(model.storage.values.to_numpy(), np.zeros(n, dtype=np.int32))
                model.storage.fill(n)
                np.testing.assert_array_equal(model.storage.values.to_numpy(), n + np.arange(n))
    assert runtime.prog._debug_snode_metadata_stats()['active_tree_count'] == baseline
    assert caller[0] == 19
