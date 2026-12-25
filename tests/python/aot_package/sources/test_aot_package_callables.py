"""Compound signatures, real functions and device helpers."""

import json
import subprocess
import sys
import textwrap
import zipfile

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import AotError, Runtime, load_package

from tests.python.aot_package.support.fixtures import SOURCE, _package_runtime_env, _source_package

COMPOUND_SOURCE = """
import taichi_forge as ti
Vec = ti.types.vector(3, ti.f32)
Mat = ti.types.matrix(2, 2, ti.f32)
@ti.dataclass
class Record:
    value: ti.f32
    vector: Vec
    matrix: Mat

    @ti.func
    def total(self):
        return self.value + self.vector[2] + self.matrix[1, 1]

@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.records = ti.ndarray(Record, shape=n)
        self.vectors = ti.ndarray(Vec, shape=n)
        self.matrices = ti.ndarray(Mat, shape=n)
        self.output = ti.ndarray(ti.f32, shape=n)

    @ti.kernel
    def advance(self, records: ti.types.ndarray(Record, 1), vectors: ti.types.ndarray(Vec, 1),
                matrices: ti.types.ndarray(Mat, 1), output: ti.types.ndarray(ti.f32, 1),
                vector: Vec, matrix: Mat, scalar_record: Record):
        for i in output:
            records[i].value = i + scalar_record.value
            records[i].vector = vector
            records[i].matrix = matrix
            vectors[i] = vector * 2
            matrices[i] = matrix * 3
            output[i] = records[i].total() + scalar_record.vector[0]

    def step(self):
        self.advance(self.records, self.vectors, self.matrices, self.output,
                     Vec(2, 3, 4), Mat([[1, 2], [3, 5]]),
                     Record(value=7, vector=Vec(11, 13, 17), matrix=Mat(0)))
"""


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_uses_native_struct_layout_and_compound_values(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, COMPOUND_SOURCE)
    result = ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cfg.arch.name)
    ordinary = package.Model(7)
    ordinary.step()
    expected = ordinary.output.to_numpy()
    with Runtime(result["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as library:
        a, b = library.host.Model(7), library.host.Model(19)
        a.step()
        b.step()
        np.testing.assert_array_equal(np.frombuffer(a.output.read(), np.float32), expected)
        np.testing.assert_array_equal(np.frombuffer(b.output.read(), np.float32), np.arange(19) + 27)
        assert a.records.dtype.element_stride == b.records.dtype.element_stride
        np.testing.assert_array_equal(np.frombuffer(b.vectors.read(), np.float32).reshape(19, 3), [[4, 6, 8]] * 19)
        np.testing.assert_array_equal(
            np.frombuffer(b.matrices.read(), np.float32).reshape(19, 2, 2), [[[3, 6], [9, 15]]] * 19
        )
        vector = np.array([2, 3, 4], np.float32)
        matrix = np.array([[1, 2], [3, 5]], np.float32)
        record = dict(value=7, vector=np.array([11, 13, 17], np.float32), matrix=np.zeros((2, 2), np.float32))
        a.advance(a.records, a.vectors, a.matrices, a.output, vector, matrix, record)
        vector[2], matrix[1, 1], record["vector"][0] = 9, 12, 13
        a.advance(a.records, a.vectors, a.matrices, a.output, vector, matrix, record)
        np.testing.assert_array_equal(np.frombuffer(a.output.read(), np.float32), np.arange(7) + 41)
        np.testing.assert_array_equal(np.frombuffer(b.output.read(), np.float32), np.arange(19) + 27)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_array_rebind_preserves_guarded_dense_selection(tmp_path, monkeypatch):
    from contextlib import closing
    from taichi_forge_runtime.aot import _package

    package = _source_package(tmp_path, monkeypatch, """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, add: bool):
        self.n, self.add = n, add
        scope = ti.experimental.ResourceScope(self)
        scope.static("add", choices=(False, True))
        scope.state = scope.field(ti.i32, shape=scope.dim("n"), initialization="zero")

    @ti.kernel
    def apply(self, data: ti.types.ndarray(ti.i32, 1)):
        for i in data:
            if ti.static(self.add):
                self.state[i] += data[i]
            else:
                self.state[i] -= data[i]
""")
    arch = ti.cfg.arch
    ti.aot.export_package(package, tmp_path / "sdk", artifact_format="unified-bc-library", arch=[arch])
    ti.reset()
    with Runtime(arch.name) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        first, second = code.host.Model(7, True), code.host.Model(7, False)
        admit = _package.check_admission
        admissions = []

        def observe(owner, *args, **kwargs):
            admissions.append(owner)
            return admit(owner, *args, **kwargs)

        monkeypatch.setattr(_package, "check_admission", observe)
        with closing(runtime.ndarray("i32", (7,))) as a, closing(runtime.ndarray("i32", (4,))) as b:
            x = np.arange(7, dtype=np.int32)
            y = np.arange(4, dtype=np.int32) + 5
            a.write(x.tobytes())
            b.write(y.tobytes())
            for values in (a, b, a):
                first.apply(values)
                second.apply(values)
            expected = 2 * x
            expected[:4] += y
            np.testing.assert_array_equal(first.state.to_numpy(), expected)
            np.testing.assert_array_equal(second.state.to_numpy(), -expected)
            assert admissions == [first, second]

            # Switching both the receiver's static selection and the explicit
            # array must reenter admission before the next launch.
            first.add = False
            first.apply(b)
            assert admissions == [first, second, first]
            np.testing.assert_array_equal(first.state.to_numpy(), 2 * x)
            np.testing.assert_array_equal(second.state.to_numpy(), -expected)
            b.close()
            first.apply(a)
            with pytest.raises(RuntimeError, match="AOT resource is closed"):
                first.apply(b)
            np.testing.assert_array_equal(first.state.to_numpy(), x)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_alternating_value_frames_share_only_the_resource_binding(tmp_path, monkeypatch):
    from contextlib import closing

    from taichi_forge_runtime.aot import _runtime

    package = _source_package(tmp_path, monkeypatch, """
import taichi_forge as ti

def allocate():
    return ti.ndarray(ti.i32, shape=5)

@ti.kernel
def step(out: ti.types.ndarray(ti.i32, 1), mode: ti.i32, p: ti.types.vector(2, ti.i32)):
    for i in out:
        out[i] = out[i] * p[0] + p[1] + mode
""", initializer="from .model import allocate, step\n")
    arch = ti.cfg.arch
    ti.aot.export_package(package, tmp_path / "sdk", artifact_format="unified-bc-library", arch=[arch])
    ti.reset()
    prepared = []
    prepare = _runtime.BoundCall.prepare

    def observe(call, **kwargs):
        result = prepare(call, **kwargs)
        prepared.append(result)
        return result

    monkeypatch.setattr(_runtime.BoundCall, "prepare", observe)
    with Runtime(arch.name) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        scope = code.storage_scope()
        with scope.capture():
            a, b = code.host.allocate(), code.host.allocate()
        zeros = np.zeros(5, np.int32)
        a.from_numpy(zeros)
        b.from_numpy(zeros)
        from taichi_forge_runtime.aot._value import ArgumentLayout

        encoded = []
        encode = ArgumentLayout.encode

        def observe_encoding(layout, index, value, buffers):
            encoded.append(index)
            return encode(layout, index, value, buffers)

        monkeypatch.setattr(ArgumentLayout, "encode", observe_encoding)
        p = np.zeros(2, np.int32)
        expected = zeros.copy()
        for mode in (0, 1, 0, 1, 1, 0):
            p[:] = (1 + mode, 3 - 4 * mode)
            code.host.step(a, mode, p)
            expected = expected * p[0] + p[1] + mode
        np.testing.assert_array_equal(a.to_numpy(), expected)
        assert encoded == [2] * 6
        assert len(prepared) == 2
        with pytest.raises(ValueError, match="shape"):
            code.host.step(a, 1, np.ones(3, np.int32))
        a.from_numpy(zeros + 9)
        code.host.step(a, 1, [2, -1])
        np.testing.assert_array_equal(a.to_numpy(), zeros + 18)
        assert len(prepared) == 2

        # A different resource must revoke both prepared calls. Streaming
        # values never create a history of fixed frames.
        encoded.clear()
        for mode in range(16):
            code.host.step(b, mode, [1, 1])
        assert encoded == [2] * 16
        assert len(prepared) == 2
        assert all(call._handle is None for call in prepared)
        np.testing.assert_array_equal(b.to_numpy(), zeros + 136)
        for mode in (14, 15, 14, 15):
            code.host.step(b, mode, [1, 1])
        np.testing.assert_array_equal(b.to_numpy(), zeros + 198)
        assert len(prepared) == 4
        b.close()
        # The first repeat after a switch and a switch back must both
        # reject a closed binding before entering native replay.
        for mode in (15, 14, 14):
            with pytest.raises(RuntimeError, match="AOT resource is closed"):
                code.host.step(b, mode, [1, 1])
        # A closed previous array may be replaced. Validate the new array
        # independently, including changed extents and Host transfers.
        encoded.clear()
        p[:] = (1, 2)
        code.host.step(a, 0, p)
        with closing(runtime.ndarray("i32", (9,))) as c:
            c.write(np.arange(9, dtype=np.int32).tobytes())
            p[:] = (3, 4)
            code.host.step(c, 2, p)
            np.testing.assert_array_equal(np.frombuffer(c.read(), np.int32), np.arange(9) * 3 + 6)
            with pytest.raises(RuntimeError, match="AOT resource is closed"):
                code.host.step(b, 2, p)
            p[:] = (2, 1)
            code.host.step(c, 3, p)
            np.testing.assert_array_equal(np.frombuffer(c.read(), np.int32), np.arange(9) * 6 + 16)
        assert encoded == [2] * 4
        np.testing.assert_array_equal(a.to_numpy(), zeros + 20)
        # Two observations of each replacement should not create a handle
        # that must be retired on the very next switch. Stable calls still
        # prepare once, and a closed resource invalidates future submissions.
        with closing(runtime.ndarray("i32", (5,))) as d:
            d.write(zeros.tobytes())
            for out in (a, d, a, d):
                for _ in range(2):
                    code.host.step(out, 0, [1, 1])
            assert len(prepared) == 4
            for _ in range(3):
                code.host.step(d, 0, [1, 1])
            assert len(prepared) == 5
            np.testing.assert_array_equal(np.frombuffer(d.read(), np.int32), zeros + 7)
            np.testing.assert_array_equal(a.to_numpy(), zeros + 24)
        with pytest.raises(RuntimeError):
            code.host.step(d, 0, [1, 1])
        host = np.arange(7, dtype=np.int32)
        code.host.step(host, 3, p)
        np.testing.assert_array_equal(host, np.arange(7) * 2 + 4)
        scope.close()
        assert all(call._handle is None for call in prepared)
        assert not code._call_caches


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
@pytest.mark.parametrize("artifact_format", ["bc", "bc-library"])
def test_package_live_value_snapshots_share_specialized_code(tmp_path, monkeypatch, artifact_format):
    from taichi_forge_runtime.aot import _runtime

    if artifact_format == "bc-library" and ti.cfg.arch not in (ti.x64, ti.cuda):
        pytest.skip("bc-library requires x64 or CUDA")
    package = _source_package(tmp_path, monkeypatch, """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.output = scope.field(ti.f32, shape=scope.dim('n'))
    @ti.kernel
    def update(self, slot: ti.i32, p: ti.types.vector(3, ti.f32),
               q: ti.types.vector(4, ti.f32), gain: ti.f32):
        for i in range(self.n):
            if i == slot:
                self.output[i] = p[0] + 2*p[1] + 3*p[2] + q[0] + q[3] + gain
    @ti.kernel
    def read(self, slot: ti.i32) -> ti.f32:
        return self.output[slot]
""")
    ti.aot.export_package(package, tmp_path / "sdk", artifact_format=artifact_format)
    jit = package.Model(8)
    prepares = []
    prepare = _runtime.BoundCall.prepare

    def observed(call, **kwargs):
        prepares.append(call)
        return prepare(call, **kwargs)

    monkeypatch.setattr(_runtime.BoundCall, "prepare", observed)
    with Runtime(ti.cfg.arch.name) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(8), code.host.Model(11)
        p = np.array([1, 2, 3], dtype=np.float32)
        q = np.array([1, 0, 0, 0], dtype=np.float32)
        a.update(0, p, q, 1.0)
        b.update(0, p, q, -1.0)
        jit.update(0, p, q, 1.0)
        assert len(prepares) == 2
        original = next(iter(a._forge_package_calls.values()))
        # Explicit preparations keep their existing immutable value semantics.
        with original.call.prepare(specialize=True, constant_args=original.constant_args) as fixed:
            before = len(prepares)
            if ti.cfg.arch == ti.cuda:
                from taichi_forge._lib import core
                loaded = core.query_int64("cuda_artifact_entry_points_loaded")
            for i in range(1, 8):
                p[:] = [i, i+1, -i]
                q[3] = i
                a.update(i, p, q, float(i))
                b.update(i, p, q, -float(i))
                jit.update(i, p, q, float(i))
            # No intermediate waits: every launch must retain its own value
            # snapshot even when the same numpy objects are overwritten.
            assert len(prepares) == before
            np.testing.assert_array_equal(a.output.to_numpy(), jit.output.to_numpy())
            expected_b = np.zeros(11, dtype=np.float32)
            expected_b[:8] = jit.output.to_numpy() - 2*np.arange(8)
            expected_b[0] -= 2
            np.testing.assert_array_equal(b.output.to_numpy(), expected_b)
            if ti.cfg.arch == ti.cuda:
                assert core.query_int64("cuda_artifact_entry_points_loaded") == loaded
            # Equal bytes in a new vector object can reuse/promote the binding.
            a.update(7, p.copy(), q.copy(), 7.0)
            assert len(prepares) == before + 1
            a.update(7, p.copy(), q.copy(), 7.0)
            assert len(prepares) == before + 1
            # Invalid changed values reject before any submission or retirement.
            with pytest.raises(ValueError, match="shape"):
                a.update(7, np.zeros(4), q, 7.0)
            assert len(prepares) == before + 1
            # Mutable nested Python sequences have the same by-value contract.
            pv, qv = p.tolist(), q.tolist()
            pv[0] = -23
            a.update(7, pv, qv, 7.0)
            jit.update(7, pv, qv, 7.0)
            pv[0] = -31
            a.update(6, pv, qv, 6.0)
            jit.update(6, pv, qv, 6.0)
            for slot in (7, 6, 0):
                assert a.read(slot) == jit.read(slot)
            fixed.run()
            assert a.read(0) == 16.0
        # Closing with ordinary launches still pending follows normal leases.
        a.update(4, p, q, 4.0)


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize("constructor", [
    "ti.Vector.ndarray(n, ti.f32, shape=n)",
    "ti.Matrix.ndarray(2, 2, ti.f32, shape=n, m=2)",
])
def test_package_tensor_ndarray_rejects_unproven_elements(tmp_path, monkeypatch, constructor):
    source = COMPOUND_SOURCE.replace("ti.ndarray(Vec, shape=n)", constructor)
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="Runtime projection"):
        ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cpu)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_tensor_ndarray_constructors_preserve_element_and_shape(tmp_path, monkeypatch):
    source = COMPOUND_SOURCE.replace("ti.ndarray(Vec, shape=n)", "ti.Vector.ndarray(3, ti.f32, n)")
    source = source.replace("ti.ndarray(Mat, shape=n)", "ti.Matrix.ndarray(2, m=2, dtype=ti.f32, shape=n)")
    source += """
def scratch(n):
    seen = []
    def extent():
        seen.append(n)
        return n, 2
    values = ti.Vector.ndarray(shape=extent(), dtype=ti.i32, n=4)
    return values, seen
"""
    package = _source_package(tmp_path, monkeypatch, source)
    output = tmp_path / "sdk"
    ti.aot.export_package(package, output, arch=ti.cpu, artifact_format="unified-bc-library")
    ti.reset()
    with Runtime("x64") as runtime, load_package(runtime, output) as code:
        for n in (3, 7):
            model = code.host.Model(n)
            model.step()
            np.testing.assert_array_equal(model.vectors.to_numpy(), [[4, 6, 8]] * n)
            np.testing.assert_array_equal(model.matrices.to_numpy(), [[[3, 6], [9, 15]]] * n)
            values, seen = code.host.model.scratch(n)
            assert seen == [n]
            assert values.shape == (n, 2) and values.element_shape == (4,)
            assert values.to_numpy().dtype == np.int32


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_preserves_host_ndarray_annotations_without_frontend(tmp_path, monkeypatch):
    source = COMPOUND_SOURCE
    aliases = {}
    for element in ("Record", "Vec", "Mat", "ti.f32"):
        alias = element.replace(".", "_") + "Array"
        annotation = f"ti.types.ndarray({element}, 1)"
        source = source.replace(annotation, alias)
        aliases[alias] = annotation
    source = source.replace(
        "@ti.data_oriented", "\n".join(f"{k} = {v}" for k, v in aliases.items()) + "\n@ti.data_oriented"
    )
    source += "\ndef accept_array(value: VecArray) -> VecArray:\n    return value\n"
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 9  # Host tensor type factories need only logical Runtime metadata.
    original = package.Model(7)
    original.step()
    np.testing.assert_array_equal(original.output.to_numpy(), np.arange(7) + 27)
    script = tmp_path / "consume_annotations.py"
    script.write_text(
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
            module = code.host.model
            assert module.VecArray.ndim == 1
            assert module.VecArray.dtype.spec['element_shape'] == [3]
            assert module.ti_f32Array.dtype == 'f32'
            assert module.VecArray.boundary == 'UNSAFE'
            assert module.accept_array.__annotations__['value'] is module.VecArray
            for n in (7, 19):
                model = code.host.Model(n)
                model.step()
                assert module.accept_array(model.vectors) is model.vectors
                np.testing.assert_array_equal(np.frombuffer(model.output.read(), np.float32), np.arange(n) + 27)
                np.testing.assert_array_equal(np.frombuffer(model.vectors.read(), np.float32).reshape(n, 3), [[4, 6, 8]] * n)
            assert not any(name.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture') for name in sys.modules)
    """),
        encoding="utf8",
    )
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = subprocess.run(
        [sys.executable, "-B", str(script), str(tmp_path / "sdk"), manifest["target"]],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_incomplete_host_ndarray_annotations(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, SOURCE + "\nUnknown = ti.types.ndarray(ti.f32)\n")
    with pytest.raises(ti.aot.PackageExportError, match="fixed rank"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


REAL_SOURCE = """
import taichi_forge as ti

@ti.real_func
def sum_to(n: ti.i32) -> ti.i32:
    result = 0
    if n > 0:
        result = n + sum_to(n - 1)
    return result

@ti.kernel
def sum_kernel(n: ti.i32) -> ti.i32:
    return sum_to(n)

@ti.data_oriented
class Model:
    def __init__(self, n: int, gain: float):
        self.gain = gain
        self.values = ti.ndarray(ti.f32, shape=n)

    @ti.real_func
    def write(self, i: ti.i32):
        self.values[i] = sum_to(i) * self.gain

    @ti.real_func
    def nested(self, i: ti.i32):
        self.write(i)

    @ti.kernel
    def run(self):
        for i in range(self.values.shape[0]):
            self.nested(i)
"""


@pytest.mark.parametrize("recursive", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_real_functions_keep_nested_array_captures_and_explicit_recursion(tmp_path, monkeypatch, recursive):
    source = (
        REAL_SOURCE if recursive else REAL_SOURCE.replace("result = n + sum_to(n - 1)", "result = n * (n + 1) // 2")
    )
    # Keep device recursion shallow: standalone Runtime currently has no CUDA
    # stack-limit setting. Sizes still vary independently of the call depth.
    source = source.replace("sum_to(i) * self.gain", "sum_to(i % 3) * self.gain")
    package = _source_package(tmp_path, monkeypatch, source)
    result = ti.aot.export_package(package, tmp_path / "sdk")
    # Ordinary JIT requires ndarrays to be explicit arguments. Deployment
    # capture supplies those hidden arguments; it does not alter that JIT rule.
    ordinary = sys.modules["definition_fixture.model"].sum_kernel
    assert ordinary(6) == 21
    with Runtime(result["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as library:
        a, b = library.host.Model(7, 2.0), library.host.Model(19, -3.0)
        a.run()
        b.run()
        small, large = np.arange(7) % 3, np.arange(19) % 3
        np.testing.assert_array_equal(np.frombuffer(a.values.read(), np.float32), small * (small + 1))
        np.testing.assert_array_equal(np.frombuffer(b.values.read(), np.float32), large * (large + 1) * -1.5)
        a.gain = 4.0
        a.run()
        np.testing.assert_array_equal(np.frombuffer(a.values.read(), np.float32), small * (small + 1) * 2)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_recursive_real_function_hidden_captures(tmp_path, monkeypatch):
    source = REAL_SOURCE.replace(
        "self.values[i] = sum_to(i) * self.gain",
        "if i > 0:\n            self.write(i - 1)\n        self.values[i] = self.gain",
    )
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="Recursive real_func captures"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_real_function_tail_return(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
        import taichi_forge as ti

        @ti.real_func
        def triangular(n: ti.i32, acc: ti.i32) -> ti.i32:
            if n <= 0:
                return acc
            return triangular(n - 1, acc + n)

        @ti.kernel
        def run(n: ti.i32) -> ti.i32:
            return triangular(n, 13)
    """, initializer="from .model import run\n")
    dest = tmp_path / "sdk"
    ti.aot.export_package(package.model, dest, artifact_format="vulkan-spirv")
    with Runtime("vulkan") as runtime, load_package(runtime, dest) as library:
        run = library.module("definition_fixture.model").run
        for n in (0, 7, 4096):
            assert run(n) == 13 + n * (n + 1) // 2


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_real_function_tail_return_array_effects(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
        import taichi_forge as ti
        arr = ti.types.ndarray(ti.i32, ndim=1)

        @ti.real_func
        def scan(src: arr, dst: arr, i: ti.i32, acc: ti.i32) -> ti.i32:
            if i >= src.shape[0]:
                return acc
            acc_next = acc + src[i]
            dst[i] = acc_next
            return scan(src, dst, i + 1, acc_next)

        @ti.kernel
        def run(a: arr, b: arr) -> ti.i32:
            return scan(a, b, 0, 13)
    """, initializer="from .model import run\n")
    dest = tmp_path / "sdk"
    ti.aot.export_package(package.model, dest, artifact_format="vulkan-spirv")
    with zipfile.ZipFile(dest / "code.tcm") as archive:
        kernel, = json.loads(archive.read("metadata.json"))["kernels"]
        effects = kernel["ctx_attribs"]["arr_access"]
        assert sorted((item["key"], item["value"]) for item in effects) == [([0], 1), ([1], 2)]

    with Runtime("vulkan") as runtime, load_package(runtime, dest) as library:
        run = library.module("definition_fixture.model").run
        for size in (7, 257):
            src, dst = runtime.ndarray("i32", size), runtime.ndarray("i32", size)
            values = np.arange(size, dtype=np.int32)
            src.write(values.tobytes())
            assert run(src, dst) == 13 + values.sum()
            np.testing.assert_array_equal(np.frombuffer(dst.read(), np.int32), 13 + values.cumsum())


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_real_function_recursive_dispatch(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
        import taichi_forge as ti
        arr = ti.types.ndarray(ti.i32, ndim=1)

        @ti.real_func
        def even(n: ti.i32, x: ti.i32, y: ti.i32) -> ti.i32:
            if n <= 0:
                return x
            return odd(n - 1, y, x + 1)

        @ti.real_func
        def odd(n: ti.i32, x: ti.i32, y: ti.i32) -> ti.i32:
            if n <= 0:
                return -x
            return even(n - 1, y, x + 1)

        @ti.real_func
        def walk(a: arr, b: arr, n: ti.i32) -> ti.i32:
            if n <= 0:
                return a[0] + a.shape[0]
            a[0] += n
            return walk(b, a, n - 1)

        @ti.real_func
        def total(n: ti.i32) -> ti.i32:
            if n <= 0:
                return 3
            return total(n - 1) + n

        @ti.kernel
        def run(a: arr, b: arr, n: ti.i32) -> ti.i32:
            return walk(a, b, n) + even(n, 2, 5) + odd(n, 11, 17) + total(n)
    """, initializer="from .model import run\n")
    dest = tmp_path / "sdk"
    ti.aot.export_package(package.model, dest, artifact_format="vulkan-spirv")
    with zipfile.ZipFile(dest / "code.tcm") as archive:
        kernel, = json.loads(archive.read("metadata.json"))["kernels"]
        effects = kernel["ctx_attribs"]["arr_access"]
        assert sorted((item["key"], item["value"]) for item in effects) == [([0], 3), ([1], 3), ([2], 0)]
    with Runtime("vulkan") as runtime, load_package(runtime, dest) as library:
        run = library.module("definition_fixture.model").run
        for n in (0, 1, 7, 4096):
            a, b = runtime.ndarray("i32", 3), runtime.ndarray("i32", 5)
            a.write(np.full(3, 4, np.int32).tobytes())
            b.write(np.full(5, 9, np.int32).tobytes())
            x = 4 + sum(range(n, 0, -2))
            y = 9 + sum(range(n - 1, 0, -2))
            selected = y + 5 if n % 2 else x + 3
            parity = 17 - 5 if n % 2 else 2 - 11
            assert run(a, b, n) == selected + parity + 3 + n * (n + 1) // 2
            np.testing.assert_array_equal(np.frombuffer(a.read(), np.int32), [x, 4, 4])
            np.testing.assert_array_equal(np.frombuffer(b.read(), np.int32), [y, 9, 9, 9, 9])


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_real_function_descriptor_rotation(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
        import taichi_forge as ti
        arr = ti.types.ndarray(ti.i32, ndim=1)

        @ti.real_func
        def rotate(a: arr, b: arr, c: arr, n: ti.i32) -> ti.i32:
            if n <= 0:
                return a[0] + a.shape[0]
            a[0] += n
            return rotate(b, c, a, n - 1)

        @ti.kernel
        def run(a: arr, b: arr, c: arr, n: ti.i32) -> ti.i32:
            return rotate(a, b, c, n)
    """, initializer="from .model import run\n")
    dest = tmp_path / "sdk"
    ti.aot.export_package(package.model, dest, artifact_format="vulkan-spirv")
    with zipfile.ZipFile(dest / "code.tcm") as archive:
        kernel, = json.loads(archive.read("metadata.json"))["kernels"]
        effects = kernel["ctx_attribs"]["arr_access"]
        assert sorted((item["key"], item["value"]) for item in effects) == [
            ([0], 3), ([1], 3), ([2], 3), ([3], 0)
        ]
    with Runtime("vulkan") as runtime, load_package(runtime, dest) as library:
        run = library.module("definition_fixture.model").run
        sizes = (2, 3, 5)
        arrays = [runtime.ndarray("i32", size) for size in sizes]
        for n in (0, 1, 2, 3, 7, 4096):
            for i, array in enumerate(arrays):
                array.write(np.full(sizes[i], 10 * i, np.int32).tobytes())
            values = [10 * i + sum(range(n - i, 0, -3)) for i in range(3)]
            assert run(*arrays, n) == values[n % 3] + sizes[n % 3]
            for i, array in enumerate(arrays):
                expected = np.full(sizes[i], 10 * i, np.int32)
                expected[0] = values[i]
                np.testing.assert_array_equal(np.frombuffer(array.read(), np.int32), expected)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_real_function_ordered_return(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
        import taichi_forge as ti
        arr = ti.types.ndarray(ti.f32, ndim=1)

        @ti.real_func
        def fold(src: arr, dst: arr, n: ti.i32, pos: ti.i32) -> ti.f32:
            if n <= 0:
                return 1.0
            previous = fold(src, dst, n - 1, pos + 1)
            value = previous + src[pos]
            dst[n - 1] = value
            return value

        @ti.kernel
        def run(src: arr, dst: arr, n: ti.i32) -> ti.f32:
            return fold(src, dst, n, 0)
    """, initializer="from .model import run\n")
    dest = tmp_path / "sdk"
    ti.aot.export_package(package.model, dest, artifact_format="vulkan-spirv")
    with zipfile.ZipFile(dest / "code.tcm") as archive:
        kernel, = json.loads(archive.read("metadata.json"))["kernels"]
        effects = kernel["ctx_attribs"]["arr_access"]
        assert sorted((item["key"], item["value"]) for item in effects) == [
            ([0], 1), ([1], 2), ([2], 0)
        ]
    with Runtime("vulkan") as runtime, load_package(runtime, dest) as library:
        run = library.module("definition_fixture.model").run
        data = np.tile(np.array([1e8, 0.1, -1e8, 0.2], np.float32), 1024)
        src, dst = [runtime.ndarray("f32", len(data)) for _ in range(2)]
        src.write(data.tobytes())
        for n in (0, 1, 7, len(data)):
            expected = np.full_like(data, -1)
            dst.write(expected.tobytes())
            sums = np.cumsum(np.concatenate(([np.float32(1)], data[:n][::-1])), dtype=np.float32)
            assert run(src, dst, n) == sums[n]
            expected[:n] = sums[1:n + 1]
            np.testing.assert_array_equal(np.frombuffer(dst.read(), np.float32), expected)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_real_function_void_return(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
        import taichi_forge as ti
        arr = ti.types.ndarray(ti.i32, ndim=1)

        @ti.real_func
        def visit(trace: arr, n: ti.i32):
            if n >= 8:
                return
            trace[0] = trace[0] * 10 + n
            visit(trace, n + 2)
            trace[0] = trace[0] * 10 + n

        @ti.kernel
        def run(trace: arr, n: ti.i32):
            visit(trace, n)
    """, initializer="from .model import run\n")
    dest = tmp_path / "sdk"
    ti.aot.export_package(package.model, dest, artifact_format="vulkan-spirv")
    with Runtime("vulkan") as runtime, load_package(runtime, dest) as library:
        run = library.module("definition_fixture.model").run
        trace = runtime.ndarray("i32", 1)
        for n, expected in ((1, 13577531), (4, 4664), (8, 0)):
            trace.write(np.zeros(1, np.int32).tobytes())
            run(trace, n)
            assert np.frombuffer(trace.read(), np.int32)[0] == expected


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_real_function_converging_bindings(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
        import taichi_forge as ti
        arr = ti.types.ndarray(ti.i32, ndim=1)

        @ti.real_func
        def visit(a: arr, b: arr, n: ti.i32) -> ti.i32:
            if n <= 0:
                return a[0] + b.shape[0]
            a[0] += n
            if n % 2 == 0:
                return visit(b, a, n - 1)
            return visit(b, b, n - 1)

        @ti.kernel
        def run(a: arr, b: arr, n: ti.i32) -> ti.i32:
            return visit(a, b, n)
    """, initializer="from .model import run\n")
    dest = tmp_path / "sdk"
    ti.aot.export_package(package.model, dest, artifact_format="vulkan-spirv")
    with zipfile.ZipFile(dest / "code.tcm") as archive:
        kernel, = json.loads(archive.read("metadata.json"))["kernels"]
        effects = kernel["ctx_attribs"]["arr_access"]
        assert sorted((item["key"], item["value"]) for item in effects) == [([0], 3), ([1], 3), ([2], 0)]
    with Runtime("vulkan") as runtime, load_package(runtime, dest) as library:
        run = library.module("definition_fixture.model").run
        a, b = runtime.ndarray("i32", 2), runtime.ndarray("i32", 5)
        for n in (0, 1, 2, 3, 8, 4096):
            values = [np.full(2, 4, np.int32), np.full(5, 9, np.int32)]
            a.write(values[0].tobytes())
            b.write(values[1].tobytes())
            x, y = values
            for i in range(n, 0, -1):
                x[0] += i
                x, y = (y, x) if i % 2 == 0 else (y, y)
            assert run(a, b, n) == x[0] + len(y)
            for actual, expected in zip((a, b), values):
                np.testing.assert_array_equal(np.frombuffer(actual.read(), np.int32), expected)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_unified_real_function_recursive_descriptor_binding(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
        import taichi_forge as ti
        arr = ti.types.ndarray(ti.i32, ndim=1)

        @ti.real_func
        def collapse(a: arr, b: arr, n: ti.i32) -> ti.i32:
            if n <= 0:
                return a[0] + a.shape[0]
            return collapse(b, b, n - 1)

        @ti.kernel
        def run(a: arr, b: arr, n: ti.i32) -> ti.i32:
            return collapse(a, b, n)
    """, initializer="from .model import run\n")
    arch = ti.cfg.arch
    dest = tmp_path / "sdk"
    ti.aot.export_package(package.model, dest, arch=[arch], artifact_format="unified-bc-library")
    ti.reset()
    with Runtime(arch.name) as runtime, load_package(runtime, dest) as library:
        run = library.module("definition_fixture.model").run
        a, b = runtime.ndarray("i32", 1), runtime.ndarray("i32", 3)
        a.write(np.array([1], np.int32).tobytes())
        b.write(np.array([10, 0, 0], np.int32).tobytes())
        assert [run(a, b, i) for i in (0, 1, 2, 0)] == [2, 13, 13, 2]


@pytest.mark.parametrize("artifact", ["vulkan-spirv", "unified-bc-library"])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_real_function_resumes_live_frames(tmp_path, monkeypatch, artifact):
    package = _source_package(tmp_path, monkeypatch, """
        import taichi_forge as ti

        @ti.real_func
        def fib(n: ti.i32) -> ti.i32:
            if n <= 1:
                return n
            return fib(n - 1) + fib(n - 2)

        @ti.real_func
        def visit(a: ti.types.ndarray(ti.i32, ndim=1), n: ti.i32) -> ti.i32:
            if n <= 0:
                return 1
            saved = a[0]
            a[0] = n
            previous = visit(a, n - 1)
            return previous - saved

        @ti.real_func
        def select_saved(a: ti.types.ndarray(ti.i32, ndim=1), n: ti.i32) -> ti.i32:
            if n <= 0:
                return 1
            saved = ti.Vector([a[0], a[0] + n, n * 2])
            a[0] = n
            previous = select_saved(a, n - 1)
            return previous + saved[n % 3]

        @ti.real_func
        def conditional(n: ti.i32) -> ti.i32:
            if n <= 0:
                return 0
            saved = n * 7
            previous = conditional(n - 1)
            if n % 2:
                saved = 1
            return previous + saved

        @ti.kernel
        def branch(n: ti.i32) -> ti.i32:
            return conditional(n)

        @ti.kernel
        def indexed(a: ti.types.ndarray(ti.i32, ndim=1), n: ti.i32) -> ti.i32:
            return select_saved(a, n)

        @ti.kernel
        def run(n: ti.i32) -> ti.i32:
            return fib(n)

        @ti.kernel
        def apply(a: ti.types.ndarray(ti.i32, ndim=1), n: ti.i32) -> ti.i32:
            return visit(a, n)
    """, initializer="from .model import run, apply, indexed, branch\n")
    dest = tmp_path / "sdk"
    ti.aot.export_package(package.model, dest, arch=ti.vulkan, artifact_format=artifact)
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, dest) as library:
        model = library.module("definition_fixture.model")
        assert [model.run(n) for n in (0, 1, 10, 7)] == [0, 1, 55, 13]
        a = runtime.ndarray("i32", 1)
        a.write(np.array([7], np.int32).tobytes())
        assert model.indexed(a, 3) == 15
        # A conditional overwrite cannot discard the old value on even levels.
        assert model.branch(97) == sum(1 if i % 2 else i * 7 for i in range(1, 98))
        for n in (2, 65, 257, 1024):
            a.write(np.array([7], np.int32).tobytes())
            assert model.apply(a, n) == 1 - 7 - sum(range(2, n + 1))
            assert np.frombuffer(a.read(), np.int32)[0] == 1
        with pytest.raises(AotError, match="real_func stack overflow.*capacity 1024 "):
            model.apply(a, 1025)
            runtime.wait()
        assert model.run(6) == 8


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_unified_real_function_mutual_frames(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
        import taichi_forge as ti

        @ti.real_func
        def left(n: ti.i32) -> ti.i32:
            if n <= 0:
                return 2
            return right(n - 1) - n

        @ti.real_func
        def right(n: ti.i32) -> ti.i32:
            if n <= 0:
                return 5
            return n - left(n - 1)

        @ti.kernel
        def run(n: ti.i32) -> ti.i32:
            return left(n)
    """, initializer="from .model import run\n")
    arch = ti.cfg.arch
    dest = tmp_path / "sdk"
    ti.aot.export_package(package.model, dest, arch=[arch], artifact_format="unified-bc-library")
    ti.reset()
    with Runtime(arch.name) as runtime, load_package(runtime, dest) as library:
        run = library.module("definition_fixture.model").run
        assert [run(n) for n in range(5)] == [2, 4, -3, -5, 2]


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_unified_real_function_void_base_case(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
        import taichi_forge as ti
        arr = ti.types.ndarray(ti.i32, ndim=1)

        @ti.real_func
        def visit(a: arr, n: ti.i32):
            if n <= 0:
                return
            saved = a[0]
            a[0] = n
            visit(a, n - 1)
            a[0] += saved

        @ti.kernel
        def run(a: arr, n: ti.i32) -> ti.i32:
            visit(a, n)
            return a[0]
    """, initializer="from .model import run\n")
    arch = ti.cfg.arch
    data = np.array([7], np.int32)
    assert package.model.run(data, 2) == 10
    dest = tmp_path / "sdk"
    ti.aot.export_package(package.model, dest, arch=[arch], artifact_format="unified-bc-library")
    ti.reset()
    with Runtime(arch.name) as runtime, load_package(runtime, dest) as library:
        run = library.module("definition_fixture.model").run
        a = runtime.ndarray("i32", 1)
        a.write(np.array([7], np.int32).tobytes())
        assert run(a, 0) == 7
        assert run(a, 2) == 10


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_real_function_recursive_serial_loops(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
        import taichi_forge as ti
        arr = ti.types.ndarray(ti.i32, ndim=1)

        @ti.real_func
        def visit(a: arr, n: ti.i32) -> ti.i32:
            s = 1
            for i in range(n):
                a[0] += 1
                s += visit(a, i)
                a[0] += 2
                s += i
            return s

        @ti.real_func
        def nest(n: ti.i32) -> ti.i32:
            s = 1
            for i in range(n):
                for j in range(2):
                    s += nest(i)
                    s += j
            return s

        @ti.real_func
        def loop(n: ti.i32) -> ti.i32:
            i = n
            s = 1
            while i > 0:
                i -= 1
                s += loop(i)
                if i > 0:
                    continue
                s += 10
            return s

        @ti.kernel
        def run(a: arr, n: ti.i32) -> ti.i32:
            return visit(a, n) + nest(n) + loop(n)
    """, initializer="from .model import run\n")
    sdk = tmp_path / "sdk"
    ti.aot.export_package(package.model, sdk, artifact_format="vulkan-spirv")
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as library:
        run = library.module("definition_fixture.model").run
        a = runtime.ndarray("i32", 1)
        a.write(np.array([7], np.int32).tobytes())
        assert run(a, 0) == 3
        assert run(a, 2) == 5 + 13 + 24
        assert np.frombuffer(a.read(), np.int32)[0] == 16


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_real_function_shared_frame_columns(tmp_path, monkeypatch):
    from tests.python.aot_package.support.resources import _shader_bytes

    package = _source_package(tmp_path, monkeypatch, """
        import taichi_forge as ti
        arr = ti.types.ndarray(ti.i32, 1)

        @ti.real_func
        def keep(a: arr, n: ti.i32, salt: ti.i32, tag: ti.i32) -> ti.i32:
            if n <= 0:
                return 7
            if n % 2:
                before = a[n]
                c = a[n + 1]
                return (keep(a, n - 1, salt, tag) - before) ^ c
            x = a[n] * tag
            y = a[n + 1] + salt
            return (keep(a, n - 1, salt, tag) ^ x) - y

        @ti.kernel
        def run(a: arr, n: ti.i32, salt: ti.i32, tag: ti.i32) -> ti.i32:
            return keep(a, n, salt, tag)
    """, initializer="from .model import run\n")
    sdk = tmp_path / "sdk"
    ti.aot.export_package(package.model, sdk, artifact_format="vulkan-spirv")
    ti.reset()
    with zipfile.ZipFile(sdk / "code.tcm") as archive:
        shader, = [name for name in archive.namelist() if name.endswith((".spv", ".spv.b4"))]
        words = np.frombuffer(_shader_bytes(archive, shader), dtype="<u4")
        arrays, pointers = set(), set()
        columns = 0
        pos = 5
        while pos < len(words):
            width, opcode = divmod(int(words[pos]), 1 << 16)
            assert width > 0
            if opcode == 28:  # OpTypeArray
                arrays.add(words[pos + 1])
            elif opcode == 32 and words[pos + 3] in arrays:  # OpTypePointer
                pointers.add(words[pos + 1])
            elif opcode == 59 and words[pos + 3] == 7 and words[pos + 1] in pointers:  # Function OpVariable
                columns += 1
            pos += width
        # One return location and two live i32 values, shared by both branches.
        assert columns <= 3

    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as library:
        run = library.module("definition_fixture.model").run
        a = runtime.ndarray("i32", 344)
        a.write(np.arange(344, dtype=np.int32).tobytes())
        for depth, salt, tag in ((341, 3, 2), (64, 3, 2), (17, 5, 7), (1, 0, 1)):
            expected = 7
            for n in range(1, depth + 1):
                if n % 2:
                    expected = (expected - n) ^ (n + 1)
                else:
                    expected = (expected ^ (n * tag)) - (n + 1 + salt)
            assert run(a, depth, salt, tag) == expected
        with pytest.raises(AotError, match="real_func stack overflow.*capacity 341 "):
            run(a, 342, 3, 2)
            runtime.wait()


@pytest.mark.parametrize("artifact", ["vulkan-spirv", "unified-bc-library"])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_real_function_mixed_tail_calls(tmp_path, monkeypatch, artifact):
    package = _source_package(tmp_path, monkeypatch, """
        import taichi_forge as ti

        @ti.real_func
        def walk(n: ti.i32) -> ti.i32:
            if n <= 0:
                return 5
            if n % 1024 == 0:
                return n - walk(n - 1)
            return walk(n - 1)

        @ti.kernel
        def run(n: ti.i32) -> ti.i32:
            return walk(n)
    """, initializer="from .model import run\n")
    sdk = tmp_path / "sdk"
    ti.aot.export_package(package.model, sdk, arch=ti.vulkan, artifact_format=artifact)
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as library:
        run = library.module("definition_fixture.model").run
        # 4097 calls, only four have work left on the way back.
        assert [run(n) for n in (0, 1023, 1024, 4097)] == [5, 5, 1019, 2053]


@pytest.mark.parametrize("artifact", ["vulkan-spirv", "unified-bc-library"])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_real_function_mixed_recursive_results(tmp_path, monkeypatch, artifact):
    package = _source_package(tmp_path, monkeypatch, """
        import taichi_forge as ti

        @ti.real_func
        def left(n: ti.i32) -> ti.i32:
            if n <= 0:
                return 2
            a, b = right(n - 1, 3.5, n)
            return a + ti.cast(b, ti.i32)

        @ti.real_func
        def right(n: ti.i32, x: ti.f32, y: ti.i32) -> tuple[ti.i32, ti.f32]:
            if n <= 0:
                return y, x
            return left(n - 1) + y, x + 2.0

        @ti.kernel
        def run(n: ti.i32) -> ti.i32:
            return left(n)
    """, initializer="from .model import run\n")
    sdk = tmp_path / "sdk"
    ti.aot.export_package(package.model, sdk, arch=ti.vulkan, artifact_format=artifact)
    ti.reset()
    with Runtime("vulkan") as runtime, load_package(runtime, sdk) as library:
        run = library.module("definition_fixture.model").run
        assert [run(n) for n in range(5)] == [2, 4, 9, 12, 18]


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_real_function_limits_before_publication(tmp_path, monkeypatch):
    source = REAL_SOURCE.replace("if n > 0:\n        result = n + sum_to(n - 1)", "result = sum_to(n)")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="recursive real_func has no exit"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_real_function_array_bindings(tmp_path, monkeypatch):
    source = REAL_SOURCE.replace("n + sum_to(n - 1)", "n * (n + 1) // 2")
    package = _source_package(tmp_path, monkeypatch, source)
    result = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(result["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as library:
        a, b = library.host.Model(7, 2.0), library.host.Model(19, -3.0)
        a.run()
        b.run()
        small, large = np.arange(7), np.arange(19)
        np.testing.assert_array_equal(np.frombuffer(a.values.read(), np.float32), small * (small + 1))
        a.gain = 4.0
        a.run()
        np.testing.assert_array_equal(np.frombuffer(a.values.read(), np.float32), small * (small + 1) * 2)
        np.testing.assert_array_equal(np.frombuffer(b.values.read(), np.float32), large * (large + 1) * -1.5)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_real_function_array_effects(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
        import taichi_forge as ti
        arr = ti.types.ndarray(ti.i32, ndim=1)

        @ti.real_func
        def fetch(a: arr, i: ti.i32) -> ti.i32:
            return a[i] + a.shape[0]

        @ti.real_func
        def move(src: arr, dst: arr, i: ti.i32):
            dst[i] = fetch(src, i)

        @ti.kernel
        def run(left: arr, right: arr, x: arr, y: arr):
            for i in range(x.shape[0]):
                move(left, x, i)
                move(right, y, i)
    """, initializer="from .model import run\n")
    dest = tmp_path / "sdk"
    ti.aot.export_package(package.model, dest, artifact_format="vulkan-spirv")
    with zipfile.ZipFile(dest / "code.tcm") as archive:
        kernel, = json.loads(archive.read("metadata.json"))["kernels"]
        effects = kernel["ctx_attribs"]["arr_access"]
        assert sorted((item["key"], item["value"]) for item in effects) == [
            ([0], 1), ([1], 1), ([2], 2), ([3], 2)
        ]

    with Runtime("vulkan") as runtime, load_package(runtime, dest) as library:
        run = library.module("definition_fixture.model").run
        left, right = runtime.ndarray("i32", 12), runtime.ndarray("i32", 16)
        left.write(np.arange(12, dtype=np.int32).tobytes())
        right.write(np.arange(16, dtype=np.int32).tobytes())
        x, y = runtime.ndarray("i32", 9), runtime.ndarray("i32", 9)
        for a, b, n, m in ((left, right, 12, 16), (right, left, 16, 12), (left, left, 12, 12)):
            run(a, b, x, y)
            runtime.wait()
            np.testing.assert_array_equal(np.frombuffer(x.read(), np.int32), np.arange(9) + n)
            np.testing.assert_array_equal(np.frombuffer(y.read(), np.int32), np.arange(9) + m)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_real_function_workgroup_and_control_flow(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
        import taichi_forge as ti

        @ti.real_func
        def exchange(i: ti.i32) -> ti.i32:
            a = ti.simt.block.SharedArray(32, ti.i32)
            lane = ti.simt.block.thread_idx()
            a[lane] = i
            ti.simt.block.sync()
            value = a[31 - lane]
            ti.simt.block.sync()
            return value

        @ti.real_func
        def total(n: ti.i32) -> ti.i32:
            j, value = n, 0
            while j > 0:
                if j <= 2:
                    break
                value += j
                j -= 1
            return value

        @ti.kernel
        def run(dst: ti.types.ndarray(ti.i32, ndim=1)):
            ti.loop_config(block_dim=32)
            for i in range(128):
                dst[i] = total(exchange(i)) + exchange(i + 3)
    """, initializer="from .model import run\n")
    dest = tmp_path / "sdk"
    ti.aot.export_package(package.model, dest, artifact_format="vulkan-spirv")
    with zipfile.ZipFile(dest / "code.tcm") as archive:
        kernel, = json.loads(archive.read("metadata.json"))["kernels"]
        task, = kernel["tasks_attribs"]
        # Both calls use the same workgroup storage in the same shader.
        assert task["static_shared_array_bytes"] == 32 * 4
    with Runtime("vulkan") as runtime, load_package(runtime, dest) as library:
        dst = runtime.ndarray("i32", 128)
        run = library.module("definition_fixture.model").run
        ids = np.arange(128).reshape(-1, 32)[:, ::-1].flatten()
        expected = [sum(range(3, i + 1)) + i + 3 for i in ids]
        for _ in range(2):
            run(dst)
            runtime.wait()
            np.testing.assert_array_equal(np.frombuffer(dst.read(), np.int32), expected)


MODEL_WORKGROUP_SOURCE = """
import taichi_forge as ti

@ti.data_oriented
class Model:
    def __init__(self, n: int, width: int, scratch: int):
        self.n, self.width, self.scratch = n, width, scratch
        scope = ti.experimental.ResourceScope(self)
        scope.dim('width')
        scope.dim('scratch')
        scope.bias = scope.field(ti.i32, shape=scope.dim('n'))
        scope.result = scope.field(ti.i32, shape=scope.dim('n'))

    @ti.real_func
    def exchange(self, index: ti.types.vector(2, ti.i32), gain: ti.i32) -> ti.i32:
        # Put a resource descriptor and flattened vector before the dimensions.
        bias = self.bias[index[0]]
        values = ti.simt.block.SharedArray((2, self.scratch + 1), ti.i32)
        sums = ti.simt.block.SharedArray((self.scratch + self.width,), ti.i32)
        lane = index[1]
        values[1, lane] = index[0] * gain + lane + bias
        if lane == 0:
            sums[self.scratch] = 0
        ti.simt.block.sync()
        ti.atomic_add(sums[self.scratch], 1)
        ti.simt.block.sync()
        value = values[1, self.width - 1] + sums[self.scratch]
        ti.simt.block.sync()
        return value

    @ti.real_func
    def nested(self, gain: ti.i32, group: ti.i32, lane: ti.i32) -> ti.i32:
        return self.exchange(ti.Vector([group, lane]), gain)

    @ti.kernel
    def step(self, gain: ti.i32):
        width = ti.static(self.width)
        ti.loop_config(block_dim=width)
        for i in range(self.n * width):
            lane, group = i % width, i // width
            a = self.nested(gain, group, lane)
            b = self.exchange(ti.Vector([group, lane]), gain + 1)
            if lane == 0:
                self.result[group] = a + b

    @ti.kernel
    def mixed(self, offset: ti.i32, gain: ti.i32):
        width = ti.static(self.width)
        ti.loop_config(block_dim=width)
        for i in range(self.n * width):
            lane, group = i % width, i // width
            pad = ti.simt.block.SharedArray((self.width,), ti.i32)
            pad[lane] = offset + lane
            ti.simt.block.sync()
            value = self.nested(gain, group, lane)
            if lane == 0:
                self.result[group] = value + pad[width - 1]

    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.i32))
        return builder.compile()
"""


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_real_function_model_workgroup(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, MODEL_WORKGROUP_SOURCE)
    dest = tmp_path / "sdk"
    ti.aot.export_package(package, dest, artifact_format="vulkan-spirv")
    with zipfile.ZipFile(dest / "code.tcm") as archive:
        kernels = json.loads(archive.read("metadata.json"))["kernels"]
        # Both calls in step use the same two allocations. In mixed the
        # enclosing kernel owns slot zero before lowering the same helper.
        arrays = [
            t["model_shared_arrays"] for k in kernels for t in k["tasks_attribs"] if t.get("model_shared_arrays")
        ]
        assert sorted([a["allocation_id"] for a in group] for group in arrays) == [[0, 1], [0, 1, 2]]
    with Runtime("vulkan") as runtime, load_package(runtime, dest) as code:
        models = [code.host.Model(7, width, scratch) for width, scratch in ((8, 8), (64, 64), (8, 13))]
        for model in reversed(models):
            model.bias.from_numpy(np.arange(7, dtype=np.int32))
            model.step(3)
            np.testing.assert_array_equal(model.result.to_numpy(), 9 * np.arange(7) + 4 * model.width - 2)
        oversized = code.host.Model(1, 8, 1048576)
        for submit in (lambda: oversized.step(1), lambda: oversized.graph().bind({"gain": 1})):
            with pytest.raises((RuntimeError, ValueError), match="shared"):
                submit()
        for model in models:
            model.mixed(9, 4)
            np.testing.assert_array_equal(model.result.to_numpy(), 5 * np.arange(7) + 3 * model.width + 7)
            with model.graph().bind({"gain": 5}) as call:
                call.run()
            np.testing.assert_array_equal(model.result.to_numpy(), 13 * np.arange(7) + 4 * model.width - 2)


@pytest.mark.parametrize("failure", ["serial", "serialized_loop", "device"])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_real_function_rejects_unproven_workgroup(tmp_path, monkeypatch, failure):
    if failure == "serial":
        # The parallel call already lowered both bodies before this call.
        source = MODEL_WORKGROUP_SOURCE.replace(
            "    @ti.kernel\n    def mixed",
            "        self.result[0] = self.nested(gain, 0, 0)\n\n    @ti.kernel\n    def mixed",
        )
        message = "parallel kernel range"
    elif failure == "serialized_loop":
        source = MODEL_WORKGROUP_SOURCE.replace("ti.loop_config(block_dim=width)", "ti.loop_config(serialize=True)", 1)
        message = "parallel kernel range"
    else:
        source = MODEL_WORKGROUP_SOURCE.replace("self.scratch + 1", "index[1] + 1")
        message = "immutable declared dimensions"
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match=message):
        ti.aot.export_package(package, tmp_path / "sdk", artifact_format="vulkan-spirv")
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_real_function_values(tmp_path, monkeypatch):
    source = REAL_SOURCE.split("    @ti.real_func")[0].replace("n + sum_to(n - 1)", "n * 2") + """
    @ti.real_func
    def nested(self, i: ti.i32) -> ti.f32:
        return sum_to(i) * self.gain

    @ti.kernel
    def run(self, offset: ti.i32):
        for i in range(self.values.shape[0]):
            self.values[i] = self.nested(i + offset)

    @ti.kernel
    def shifted(self, offset: ti.i32):
        for i in range(self.values.shape[0]):
            self.values[i] = self.nested(i + offset + 7)
"""
    package = _source_package(tmp_path, monkeypatch, source)
    result = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].sum_kernel(6) == 12
    with Runtime(result["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as library:
        a, b = library.host.Model(7, 2.0), library.host.Model(19, -3.0)
        a.run(-2)
        b.shifted(1)
        np.testing.assert_array_equal(np.frombuffer(a.values.read(), np.float32), np.maximum(np.arange(7) - 2, 0) * 4)
        a.gain = 4.0
        a.shifted(0)
        np.testing.assert_array_equal(np.frombuffer(a.values.read(), np.float32), (np.arange(7) + 7) * 8)
        np.testing.assert_array_equal(np.frombuffer(b.values.read(), np.float32), (np.arange(19) + 8) * -6)


PYFUNC_SOURCE = """
import taichi_forge as ti

@ti.pyfunc
def twice(x: ti.i32) -> ti.i32:
    return x * 2

@ti.data_oriented
class Model:
    def __init__(self, bias: int):
        self.bias = bias

    @ti.pyfunc
    def adjust(self, x: ti.i32) -> ti.i32:
        return twice(x) + self.bias

    @ti.kernel
    def run(self, x: ti.i32) -> ti.i32:
        return self.adjust(x)

    def host(self, x):
        return self.adjust(x) + twice(x + 1)
"""


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_typed_pyfunc_is_available_from_host_and_device(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, PYFUNC_SOURCE)
    original = package.Model(3)
    expected = original.host(5)
    assert original.run(5) == 13
    result = ti.aot.export_package(package, tmp_path / "sdk")
    projected = (tmp_path / "sdk/host/model.py").read_text(encoding="utf8")
    assert "return x * 2" not in projected and "return twice(x) + self.bias" not in projected
    with Runtime(result["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as library:
        a, b = library.host.Model(3), library.host.Model(-7)
        assert a.host(5) == expected and a.run(5) == 13
        assert b.host(5) == expected - 10 and b.run(5) == 3
        a.bias = 9
        assert a.host(5) == expected + 6


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_pyfunc_without_declared_domain_does_not_sample_calls(tmp_path, monkeypatch):
    source = PYFUNC_SOURCE.replace("def twice(x: ti.i32)", "def twice(x)")
    package = _source_package(tmp_path, monkeypatch, source)
    # Calling it before export does not establish a production signature.
    assert package.Model(3).host(5) == 25
    with pytest.raises(ti.aot.PackageExportError, match="pyfunc export requires explicit parameter types"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_scope_dependent_pyfunc(tmp_path, monkeypatch):
    source = PYFUNC_SOURCE.replace("return x * 2", "return x * 2 if ti.lang.impl.inside_kernel() else x * 3")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="scope-dependent pyfunc"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_submodule_device_imports_and_host_graph_share_code(tmp_path, monkeypatch):
    package = _source_package(
        tmp_path,
        monkeypatch,
        SOURCE + """

def record(builder):
    builder.dispatch(unused_public_function, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'x', ti.i32))
""",
    )
    module = sys.modules["definition_fixture.model"]
    # Select one source module, not the parent package: its relative helper is
    # compiler-only and must not leak a dependency on the private parent.
    result = ti.aot.export_package(module, tmp_path / "sdk")
    assert len(result["entries"]) == 4
    assert ".device_helpers" not in (tmp_path / "sdk/host/__init__.py").read_text(encoding="utf8")
    with Runtime(result["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as library:
        builder = library.host.ti.graph.GraphBuilder()
        library.host.record(builder)
        graph = builder.compile()
        with graph.bind(dict(x=4)) as binding:
            binding.run()
        with pytest.raises(ValueError, match="differs from the entry's type"):
            builder.dispatch(
                library.host.unused_public_function,
                library.host.ti.graph.Arg(library.host.ti.graph.ArgKind.SCALAR, "wrong", "f32"),
            )
        # Host recording references the same compiled definition; it never
        # creates another artifact for this sequence or argument value.
        assert len(library.manifest["entries"]) == 4
