"""Package discovery and isolated, hybrid and multi-root execution."""

import importlib
import json
import os
from pathlib import Path
import sys
import textwrap
import zipfile

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge._lib import utils
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import SOURCE, _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.owners import OWNER_INPUT_SOURCE
from tests.python.aot_package.support.resources import RESOURCE_FACTORY_SOURCE


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_fault_query_preserves_teardown_without_frontend(tmp_path, monkeypatch):
    from dataclasses import asdict
    source = '''
import taichi_forge as ti
from dataclasses import asdict
def retire():
    fault = ti.runtime.fault_snapshot()
    if fault.first_fault is None:
        ti.sync()
    return asdict(fault)
@ti.kernel
def value(x: ti.i32) -> ti.i32:
    return x + 3
'''
    package = _source_package(tmp_path, monkeypatch, source, initializer='from .model import retire, value\n')
    output = tmp_path/'sdk'
    manifest = ti.aot.export_package(package.model, output)
    assert manifest['version'] == 87
    assert manifest['runtime_requirements'] == ['fault_snapshot']
    arch = ti.cfg.arch.name
    probe = tmp_path/'consume_fault.py'
    probe.write_text(textwrap.dedent('''
        import importlib.abc, sys
        class NoSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            assert code.host.value(8) == 11
            assert code.host.retire() == dict(state='healthy', first_fatal_faults=0,
                                             rejected_submissions=0, first_fault=None)
        print('FAULT_SOURCE_FREE_OK')
    '''), encoding='utf8')
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(output),
        arch,
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'FAULT_SOURCE_FREE_OK' in result.stdout
    with Runtime(arch) as runtime:
        with monkeypatch.context() as patch:
            def missing():
                raise NotImplementedError('missing native fault query')
            patch.setattr(runtime, '_require_fault_snapshot', missing)
            with pytest.raises(NotImplementedError, match='missing native fault query'):
                load_package(runtime, output)
        path = output/'package.json'
        manifest['version'] = 86
        path.write_text(json.dumps(manifest), encoding='utf8')
        try:
            with pytest.raises(ValueError, match='version 87'):
                load_package(runtime, output)
        finally:
            manifest['version'] = 87
            path.write_text(json.dumps(manifest), encoding='utf8')
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as code:
        assert code.host.retire() == package.retire()
        ti.lang.impl.get_runtime().prog._debug_inject_runtime_fault(-1, 'test_teardown', 'do not synchronize')
        # The normal JIT and projected Host branches both avoid sync after a fault.
        assert code.host.retire() == package.retire() == asdict(runtime.fault_snapshot())
        # Submission rejection may close the borrower's call scope; cold diagnosis
        # still reports its first fault instead of entering that scope again.
        with pytest.raises(RuntimeError):
            code.host.value(2)
        assert code.host.retire()['first_fault']['operation'] == 'test_teardown'
    ti.reset()


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_host_preparation_arrays_are_not_owner_declaration_methods(tmp_path, monkeypatch):
    source = SOURCE.replace("        self.initialize(self.values, 0.5)",
        "        self.initialize(self.values, 0.5)\n        self.reference = self.prepare_reference(n, 0.75)")
    source = source.replace(
        "    @ti.func\n    def affine",
        """    def prepare_reference(self, n, offset):
        temporary = ti.ndarray(ti.f32, shape=n)
        self.initialize(temporary, offset)
        return temporary.to_numpy()

    @ti.func
    def affine""",
    )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not any(
        item.get("definition", "").endswith(".prepare_reference") for item in manifest.get("declaration_factories", ())
    )
    assert len(manifest["entries"]) == 5
    original = package.Model(7, 2.0)
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7, 2.0), code.host.Model(19, -3.0)
        np.testing.assert_array_equal(a.reference, original.reference)
        np.testing.assert_array_equal(b.reference, -3 * np.arange(19) + 0.75)
        a.step(True, 1.0)
        np.testing.assert_array_equal(a.reference, original.reference)
        np.testing.assert_array_equal(a.values.to_numpy(), 2 * np.arange(7) + 1.5)


@pytest.mark.parametrize("discovery", ("path", "installed", "root"))
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_execution_session_keeps_normal_imports(tmp_path, monkeypatch, discovery):
    from taichi_forge_runtime import ExecutionSession

    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        scope = ti.experimental.ResourceScope(self)
        self.n = n
        scope.values = scope.field(ti.i32, shape=scope.dim('n'))
    @ti.kernel
    def step(self, bias: ti.i32):
        for i in self.values:
            self.values[i] = i + bias
"""
    source_root = tmp_path / "source"
    source_root.mkdir()
    package = _source_package(source_root, monkeypatch, source)
    output = tmp_path / "forge_aot" / "fixture"
    manifest = ti.aot.export_package(package, output, source_root=source_root)
    # This session reuses an already initialized JIT runtime without owning it.
    with ExecutionSession(mode="jit", arch=manifest["target"]):
        from definition_fixture.model import Model

        original = Model(7)
        original.step(5)
        expected = original.values.to_numpy()
    assert ti.lang.impl.get_runtime().prog is not None
    with pytest.raises(RuntimeError, match="before importing"):
        with ExecutionSession(mode="aot", arch=manifest["target"], package_paths=[output]):
            pass
    if discovery == "installed":
        # A real dist-info RECORD exercises automatic wheel discovery without
        # importing a provider or rebuilding/installing a native environment.
        installed = tmp_path / "site"
        installed.mkdir()
        output.rename(installed / "sdk_payload")
        metadata_dir = installed / "fixture_sdk-1.0.dist-info"
        metadata_dir.mkdir()
        (metadata_dir / "METADATA").write_text("Metadata-Version: 2.1\nName: fixture-sdk\nVersion: 1.0\n")
        (metadata_dir / "RECORD").write_text("sdk_payload/package.json,,\n")
    probe = tmp_path / "consume_normal_import.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class NoFrontend(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge'):
                    raise AssertionError('frontend imported: ' + fullname)
        sys.meta_path.insert(0, NoFrontend())
        from taichi_forge_runtime import ExecutionSession
        with ExecutionSession(arch=sys.argv[1]) as session:
            assert session.runtime is None
            from definition_fixture import model as from_parent
            from definition_fixture.model import Model
            import definition_fixture.model as module
            assert from_parent is module
            assert from_parent.__name__ == 'definition_fixture.model'
            assert module.__name__ == 'definition_fixture.model'
            assert module.Model is Model
            first, second = Model(7), Model(19)
            first.step(5)
            second.step(2)
            np.testing.assert_array_equal(first.values.to_numpy(), np.arange(7) + 5)
            np.testing.assert_array_equal(second.values.to_numpy(), np.arange(19) + 2)
            assert len(session.loaded_packages) == 1
            session._discover = lambda: (_ for _ in ()).throw(AssertionError('rescanned'))
            from definition_fixture.model import Model as Again
            assert Again is Model
            try:
                import definition_fixture.not_exported
            except ModuleNotFoundError:
                pass
            else:
                raise AssertionError('missing package silently fell back')
        assert 'definition_fixture.model' not in sys.modules
        assert not any(name.startswith('_forge_package_loaded_') for name in sys.modules)
        print('NORMAL_IMPORT_SOURCE_FREE_OK')
    """),
        encoding="utf8",
    )
    env = dict(
        os.environ,
        FORGE_EXECUTION_MODE="aot",
        FORGE_AOT_PACKAGE_PATH="",
        PYTHONPATH=os.pathsep.join(
            (
                str(Path(__file__).resolve().parents[4] / "packaging/runtime/src"),
                (
                    str(tmp_path / "site")
                    if discovery == "installed"
                    else str(output if discovery == "root" else tmp_path)
                ),
            )
        ),
        TAICHI_NATIVE_RUNTIME_DIR=str(Path(utils._loaded_native_runtime_path).parent),
        TAICHI_RUNTIME_DIR=utils._runtime_bitcode_dir(),
    )
    result = _run_package_probe(
        probe,
        manifest['target'],
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "NORMAL_IMPORT_SOURCE_FREE_OK" in result.stdout
    np.testing.assert_array_equal(expected, np.arange(7) + 5)
    ti.reset()
    with ExecutionSession(mode="jit", arch=manifest["target"], jit_options={"offline_cache": False}):
        from definition_fixture.model import Model

        cold = Model(7)
        cold.step(5)
        np.testing.assert_array_equal(cold.values.to_numpy(), expected)
    assert ti.lang.impl.get_runtime().prog is None


def test_package_execution_discovery_rejects_ambiguous_or_wrong_target(tmp_path, monkeypatch):
    from taichi_forge_runtime import ExecutionSession
    from taichi_forge_runtime import execution

    monkeypatch.setattr(execution.metadata, "distributions", lambda: ())
    monkeypatch.setenv("FORGE_AOT_PACKAGE_PATH", str(tmp_path))
    for name, target in (("first", "cuda"), ("other", "vulkan")):
        path = tmp_path / name
        path.mkdir()
        (path / "package.json").write_text(
            json.dumps(
                dict(
                    kind="forge_definition_package_prototype",
                    target=target,
                    entry_module="discovery_fixture.core",
                    application_modules=["discovery_fixture.core"],
                    files={},
                )
            )
        )
    with ExecutionSession(mode="aot", arch="cuda") as session:
        assert session._resolve("discovery_fixture.core") == tmp_path / "first"
        assert session.runtime is None
        with pytest.raises(ModuleNotFoundError, match="No AOT package"):
            import discovery_fixture.missing
    with ExecutionSession(mode="aot", arch="cpu") as session:
        with pytest.raises(ModuleNotFoundError, match="available targets"):
            import discovery_fixture.core
        assert session.runtime is None
    import shutil

    shutil.copytree(tmp_path / "first", tmp_path / "duplicate")
    with ExecutionSession(mode="aot", arch="cuda") as session:
        with pytest.raises(ValueError, match="Ambiguous"):
            import discovery_fixture.core
        assert session.runtime is None


def test_package_discovery_resolves_every_explicit_root(tmp_path, monkeypatch):
    from taichi_forge_runtime import ExecutionSession, execution

    monkeypatch.setattr(execution.metadata, "distributions", lambda: ())
    monkeypatch.delenv("FORGE_AOT_PACKAGE_PATH", raising=False)
    primary, secondary = "module_a.project", "module_b.stress"

    def write_index(directory, roots, modules):
        directory.mkdir()
        manifest = dict(kind="forge_definition_package_prototype", target="x64",
                        entry_module=roots[0], module_roots=roots, application_modules=modules)
        (directory / "package.json").write_text(json.dumps(manifest), encoding="utf8")

    joint = tmp_path / "joint"
    other = tmp_path / "other"
    child = secondary + ".grid"
    dependency = "shared.geometry"
    write_index(joint, [primary, secondary], [primary, "module_b", secondary, child, dependency])
    write_index(other, ["module_b.flow"], ["module_b", "module_b.flow", secondary, child, dependency])
    with ExecutionSession(mode="aot", arch="x64", package_paths=[tmp_path]) as session:
        import module_b
        assert session._resolve(secondary) == joint
        assert session._resolve(child) == joint
        assert session._resolve("module_b.flow") == other
        with pytest.raises(ValueError, match="Ambiguous AOT package"):
            session._resolve(dependency)
        assert session.runtime is None

    nested = tmp_path / "nested"
    write_index(nested, [child], [child])
    write_index(tmp_path / "duplicate", [secondary], [secondary, child])
    with ExecutionSession(mode="aot", arch="x64", package_paths=[tmp_path]) as session:
        assert session._resolve(child) == nested
        with pytest.raises(ValueError, match="Ambiguous AOT package"):
            import module_b.stress
        assert session.runtime is None


def test_package_execution_independent_roots_share_only_namespace(tmp_path, monkeypatch):
    from taichi_forge_runtime import ExecutionSession, execution

    monkeypatch.setattr(execution.metadata, "distributions", lambda: ())
    monkeypatch.delenv("FORGE_AOT_PACKAGE_PATH", raising=False)
    for name in ("solver", "renderer"):
        path = tmp_path / name
        path.mkdir()
        (path / "package.json").write_text(
            json.dumps(
                dict(
                    kind="forge_definition_package_prototype",
                    target="cuda",
                    entry_module="namespace_fixture." + name,
                    application_modules=["namespace_fixture", "namespace_fixture." + name],
                    files={},
                )
            )
        )
    with ExecutionSession(mode="aot", arch="cuda", package_paths=tmp_path) as session:
        import namespace_fixture

        assert namespace_fixture.__path__ == []
        assert session.module("namespace_fixture") is namespace_fixture
        assert namespace_fixture.__all__ == ["renderer", "solver"]
        assert {"renderer", "solver"} <= set(dir(namespace_fixture))
        with pytest.raises(AttributeError):
            _ = namespace_fixture.unknown
        assert session.runtime is None
        assert session._resolve("namespace_fixture.solver") == tmp_path / "solver"
        assert session._resolve("namespace_fixture.renderer") == tmp_path / "renderer"
        # A normal attribute import exposes the public facade exactly once.
        # These synthetic manifests have no device code to load.
        from types import ModuleType
        projected = ModuleType("private_fixture_solver")
        projected.__file__ = "solver.py"
        projected.answer = 42
        session._modules["namespace_fixture.solver"] = projected
        assert namespace_fixture.solver.answer == 42
        assert importlib.import_module("namespace_fixture.solver") is namespace_fixture.solver
        assert "namespace_fixture.renderer" not in sys.modules
        with pytest.raises(RuntimeError, match="already active"):
            with ExecutionSession(mode="aot", arch="cuda", package_paths=tmp_path):
                pass
        with pytest.raises(RuntimeError, match="active AOT"):
            with ExecutionSession(mode="jit", arch="cuda"):
                pass
    assert "namespace_fixture" not in sys.modules
    assert "namespace_fixture.solver" not in sys.modules


@pytest.mark.parametrize("configuration", ("keyword", "environment"))
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_hybrid_init_connects_script_and_independent_libraries(tmp_path, monkeypatch, configuration):
    first = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        self.values = None
    def prepare(self, values):
        scope = ti.experimental.ResourceScope(self)
        scope.borrow('values', values, external=True, dtype=ti.f32, shape=scope.dim('n'))
    @ti.kernel
    def update(self, gain: ti.f32):
        for i in self.values:
            self.values[i] += gain * i
    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.update, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32), template_args={'self': self})
        return builder.compile()
"""
    second = """
import taichi_forge as ti
@ti.kernel
def scale(values: ti.types.ndarray(ti.f32, 1), factor: ti.f32):
    for i in values:
        values[i] *= factor
"""
    script = """
import taichi_forge as ti
from .model import Model
from .second import scale
@ti.kernel
def prepare(values: ti.template(), offset: ti.f32):
    for i in values:
        values[i] = i + offset
@ti.kernel
def finish(values: ti.template()):
    for i in values:
        values[i] += 5
def run():
    results = []
    frames = []
    for n in (7, 19):
        builder = ti.FieldsBuilder()
        values, unrelated = ti.field(ti.f32), ti.field(ti.i32)
        builder.dense(ti.i, n).place(values, unrelated)
        tree = builder.finalize()
        model = Model(n)
        model.prepare(values)
        frames.append((model, values, ti.experimental.ndarray_view(values), tree))
    for step in (0, 1):
        for model, values, view, tree in reversed(frames):
            prepare(values, step + .5)
            if step:
                model.graph().run({'gain': 3.0})
            else:
                model.update(3.0)
            scale(view, 2.0)
            finish(values)
            results.append(values.to_numpy())
    extra = ti.ndarray(ti.f32, 11)
    extra.fill(2)
    scale(extra, 3.0)
    results.append(extra.to_numpy())
    return results, frames
"""
    source_root = tmp_path / "src"
    source_root.mkdir()
    package = _source_package(
        source_root, monkeypatch, first, initializer="", extra_modules={"second": second, "script": script}
    )
    import importlib

    first_module = importlib.import_module("definition_fixture.model")
    second_module = importlib.import_module("definition_fixture.second")
    first_manifest = ti.aot.export_package(first_module, tmp_path / "forge_aot/first", source_root=source_root)
    ti.aot.export_package(second_module, tmp_path / "forge_aot/second", source_root=source_root)
    assert "definition_fixture.script" not in first_manifest["application_modules"]
    caller = importlib.import_module("definition_fixture.script")
    expected, frames = caller.run()
    arch = ti.cfg.arch
    ti.reset()
    del frames, caller, package, first_module, second_module
    for name in tuple(sys.modules):
        if name == "definition_fixture" or name.startswith("definition_fixture."):
            monkeypatch.delitem(sys.modules, name)
    # Only the ordinary front script and package directory remain importable.
    (source_root / "definition_fixture/model.py").rename(tmp_path / "model.producer")
    (source_root / "definition_fixture/second.py").rename(tmp_path / "second.producer")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delenv("FORGE_AOT_PACKAGE_PATH", raising=False)
    importlib.import_module("definition_fixture")  # An existing plain parent may coexist with AOT children.
    options = {"execution_mode": "hybrid"} if configuration == "keyword" else {}
    monkeypatch.setenv("FORGE_EXECUTION_MODE", "hybrid" if configuration == "environment" else "jit")
    ti.init(arch=arch, offline_cache=False, **options)
    session = ti.lang.impl.get_runtime()._package_execution_session
    assert session.runtime._frontend_program is ti.lang.impl.get_runtime().prog
    assert session.loaded_packages == ()
    from definition_fixture import script as mixed_script

    actual, frames = mixed_script.run()
    for reference, value in zip(expected, actual):
        np.testing.assert_array_equal(value, reference)
    assert len(session.loaded_packages) == 2
    assert mixed_script.__file__ == str(source_root / "definition_fixture/script.py")
    cache_size = len(session.runtime._package_array_adapter._cache)
    model, values, view, tree = frames[0]
    model.update(1)
    assert len(session.runtime._package_array_adapter._cache) == cache_size
    bad = ti.field(ti.i32, shape=7)
    with pytest.raises(ValueError, match="dtype"):
        model.prepare(bad)
    assert model.values is values
    tree.destroy()
    with pytest.raises((ValueError, RuntimeError), match="retir|destroy|invalid|closed|released"):
        model.update(1)
    ti.reset()
    assert session._closed
    assert "definition_fixture.model" not in sys.modules
    assert "definition_fixture.second" not in sys.modules
    assert sys.modules["definition_fixture.script"] is mixed_script
    # Reset retires numerical modules; it does not delete arbitrary JIT scripts.
    for name in tuple(sys.modules):
        if name == "definition_fixture" or name.startswith("definition_fixture."):
            monkeypatch.delitem(sys.modules, name)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_hybrid_failed_startup_releases_program(monkeypatch):
    from taichi_forge_runtime import execution

    program = ti.lang.impl.get_runtime().prog
    with pytest.raises(ValueError, match="execution_mode"):
        ti.init(arch=ti.cpu, execution_mode="invalid")
    assert ti.lang.impl.get_runtime().prog is program
    monkeypatch.setattr(execution.ExecutionSession, "_discover", lambda session: setattr(session, "_index", ()))
    with pytest.raises(ModuleNotFoundError, match="No definition packages"):
        ti.init(arch=ti.cpu, execution_mode="hybrid")
    assert ti.lang.impl.get_runtime().prog is None
    assert execution._import_session is None
    ti.init(arch=ti.cpu, execution_mode="jit", offline_cache=False)
    values = ti.ndarray(ti.i32, 3)
    values.fill(4)
    np.testing.assert_array_equal(values.to_numpy(), [4, 4, 4])


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
@pytest.mark.parametrize("specialize", [False, True])
def test_package_natural_calls_reuse_bindings_and_observe_changes(tmp_path, monkeypatch, specialize):
    from taichi_forge_runtime.aot import _package, _runtime

    package = _source_package(tmp_path, monkeypatch, """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        s = ti.experimental.ResourceScope(self)
        s.output = s.field(ti.f32, shape=s.dim('n'))
        self.input = None
    def prepare(self, values):
        s = ti.experimental.ResourceScope(self)
        s.borrow(
            'input', values, external=True, dtype=ti.f32, shape=s.dim('n'), optional=True)
    @ti.kernel
    def step(self, gain: ti.f32):
        for i in range(self.n):
            self.output[i] += gain
            if ti.static(self.input is not None):
                self.output[i] += self.input[i]
    @ti.kernel
    def read(self, i: ti.i32) -> ti.f32:
        return self.output[i]
""")
    ti.aot.export_package(package, tmp_path / "sdk")
    counts = dict(admission=0, bind=0, prepare=0)
    admission, bind = _package.check_admission, _runtime.Kernel.bind
    prepare = _runtime.BoundCall.prepare

    def checked(*args, **kwargs):
        counts["admission"] += 1
        return admission(*args, **kwargs)

    def bound(*args, **kwargs):
        counts["bind"] += 1
        return bind(*args, **kwargs)

    def prepared(*args, **kwargs):
        counts["prepare"] += 1
        assert kwargs["specialize"] is True  # Natural calls select it without an adapter.
        if not specialize:
            kwargs.update(specialize=False, constant_args=())
        return prepare(*args, **kwargs)

    monkeypatch.setattr(_package, "check_admission", checked)
    monkeypatch.setattr(_runtime.Kernel, "bind", bound)
    monkeypatch.setattr(_runtime.BoundCall, "prepare", prepared)
    if not specialize:
        monkeypatch.setattr(_runtime.BoundCall, "_run_specialized", lambda call, _: call.run())
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7), code.host.Model(13)
        a.prepare(None)
        b.prepare(None)
        a.step(2)
        b.step(3)
        assert counts["prepare"] == 2
        a.step(2)
        b.step(3)
        initial = counts.copy()
        assert initial["prepare"] == 2
        if specialize:
            cached = next(iter(a._forge_package_calls.values()))
            assert cached.constant_args  # The declared n, never ordinary gain.
            assert 0 not in cached.constant_args
        for _ in range(2):
            a.step(gain=2)
            b.step(3)
        assert counts == initial  # Natural syntax reuses binding on each instance.
        np.testing.assert_array_equal(a.output.to_numpy(), np.full(7, 8))
        np.testing.assert_array_equal(b.output.to_numpy(), np.full(13, 12))
        if ti.cfg.arch == ti.cuda:
            from taichi_forge._lib import core
            code_count = core.query_int64("cuda_artifact_entry_points_loaded")
        a.step(5)
        # Scalar frame updates reuse the prepared resource bindings.
        assert counts["bind"] == initial["bind"]
        assert counts["prepare"] == initial["prepare"]
        assert counts["admission"] == initial["admission"]
        if ti.cfg.arch == ti.cuda:
            assert core.query_int64("cuda_artifact_entry_points_loaded") == code_count
        data = runtime.ndarray("f32", 7)
        data.write(np.full(7, 10, dtype=np.float32))
        a.prepare(data)
        a.step(1)
        count = counts.copy()
        data.write(np.full(7, 20, dtype=np.float32))
        a.step(1)
        assert counts == {**count, "prepare": count["prepare"] + 1}
        # Device contents remain live whether preparation was first-use or reuse.
        np.testing.assert_array_equal(a.output.to_numpy(), np.full(7, 45))
        a.n = 8
        with pytest.raises(ValueError, match="shape|dimension|Dimension|layout"):
            a.step(1)
        a.n = 7
        a.input = None  # Bypassing Host preparation must still be rejected.
        with pytest.raises(ValueError, match="presence"):
            a.step(1)
        a.input = data
        data.close()
        with pytest.raises(RuntimeError, match="closed|retired dependency"):
            a.step(1)
        prepared_count = counts["prepare"]
        if ti.cfg.arch == ti.cuda:
            code_count = core.query_int64("cuda_artifact_entry_points_loaded")
        for gain in (4, 5, 6):
            b.step(gain)
        assert counts["prepare"] == prepared_count
        if ti.cfg.arch == ti.cuda:
            # New value frames share code; ordinary gain is not a code fact.
            assert core.query_int64("cuda_artifact_entry_points_loaded") == code_count
        assert b.read(0) == 27
        assert b.read(0) == 27  # Promoted calls preserve ordinary return semantics.
        b.step(7)
        assert b.read(0) == 34  # Prepared result storage is refreshed, not memoized.
        if specialize:
            fields = ti.FieldsBuilder()
            values, sentinel = ti.field(ti.f32), ti.field(ti.i32)
            if ti.cfg.arch == ti.vulkan:
                fields.dense(ti.i, 13).place(values)
                fields.dense(ti.i, 13).place(sentinel)
            else:
                fields.dense(ti.i, 13).place(values, sentinel)
            tree = fields.finalize()
            values.fill(10)
            sentinel.fill(73)
            view = runtime.import_dense_view(ti.experimental.ndarray_view(values))
            b.prepare(view)
            b.step(1)
            b.step(1)
            values.fill(20)
            b.step(1)
            np.testing.assert_array_equal(b.output.to_numpy(), np.full(13, 77))
            np.testing.assert_array_equal(sentinel.to_numpy(), np.full(13, 73))
            # Rebinding an equal-shaped but contiguous array must use its own
            # stride facts, without invalidating another instance's code.
            contiguous = runtime.ndarray("f32", 13)
            contiguous.write(np.full(13, 30, dtype=np.float32))
            b.prepare(contiguous)
            b.step(1)
            b.step(1)
            np.testing.assert_array_equal(b.output.to_numpy(), np.full(13, 139))
            view.close()
            contiguous.close()
            tree.destroy()


@test_utils.test(arch=ti.vulkan)
def test_package_caches_referenced_host_shader_bytes(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
        from pkgutil import get_data
        import taichi_forge as ti

        def read_shader():
            return get_data(__package__, "shaders/pass.spv")

        @ti.kernel
        def value() -> ti.i32:
            return 17
    """, initializer="from .model import read_shader\n")
    shaders = Path(package.__file__).parent / "shaders"
    shaders.mkdir()
    (shaders / "unused.spv").write_bytes(b"unreferenced")
    assets = Path(__file__).parents[2] / "assets"
    for index, name in enumerate(("hardware_graphics_depth_only.frag.spv", "hardware_graphics_blend.frag.spv")):
        expected = (assets / name).read_bytes()
        (shaders / "pass.spv").write_bytes(expected)
        output = tmp_path / f"package-{index}"
        manifest = ti.aot.export_package(package, output, build_cache=tmp_path / "cache")
        assert [key for key in manifest["files"] if key.endswith(".spv")] == ["host/shaders/pass.spv"]
        device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", 0))
        with Runtime("vulkan", device_index=device) as runtime, load_package(runtime, output) as loaded:
            assert loaded.host.read_shader() == expected


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize("resource_owners", [False, True])
def test_package_check_shares_export_preflight_without_compilation(tmp_path, monkeypatch, resource_owners):
    source = OWNER_INPUT_SOURCE if resource_owners else """
import taichi_forge as ti
@ti.dataclass
class Pair:
    x: ti.i32
@ti.real_func
def twice(x: ti.i32) -> ti.i32:
    return x * 2
@ti.pyfunc
def plus(x: ti.i32) -> ti.i32:
    return x + 1
@ti.data_oriented
class Model:
    def __init__(self):
        raise AssertionError('preflight must not instantiate an application')
    @ti.kernel
    def value(self, x: ti.i32) -> ti.i32:
        return twice(plus(x))
"""
    package = _source_package(tmp_path, monkeypatch, source)
    before = set(tmp_path.rglob("*"))
    compiled = ti.lang.impl.get_runtime().get_num_compiled_functions()

    def no_builder(*args, **kwargs):
        raise AssertionError("check_package must stop before AOT compilation")

    with monkeypatch.context() as patch:
        patch.setattr(ti.aot.Module, "__init__", no_builder)
        report = ti.aot.check_package(package, arch="cpu", source_root=tmp_path)
    assert set(tmp_path.rglob("*")) == before
    cache = tmp_path / "build-cache"
    with monkeypatch.context() as patch:
        patch.setattr(ti.aot.Module, "__init__", no_builder)
        for _ in range(2):
            assert ti.aot.check_package(package, arch="cpu", source_root=tmp_path, build_cache=cache) == report
    assert (cache / "preflight.sqlite3").is_file()
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == compiled
    assert report["declaration_check"] == "passed"
    assert report["compilation"] == report["consumption"] == "not_run"
    assert report["host_projection"] == "not_run"
    json.dumps(report)  # Reusable structured coverage, not Python/AST objects.
    definitions = [item for module in report["modules"].values() for item in module["definitions"]]
    assert any(item["name"].endswith(".unimported.available_without_a_test") for item in definitions)
    assert any(item["kind"] == "func" for item in definitions)
    if not resource_owners:
        assert {item["kind"] for item in definitions} >= {"kernel", "func", "real_func", "pyfunc"}
        assert {item["kind"] for module in report["modules"].values() for item in module["types"]} == {
            "dataclass", "data_oriented"
        }
    manifest = ti.aot.export_package(package, tmp_path.parent / (tmp_path.name + "-export"),
                                     arch="cpu", source_root=tmp_path)
    declared = {item["name"] for item in definitions}
    assert all(entry["definition"] in declared for entry in manifest["entries"].values())
    with pytest.raises(ValueError, match="differs"):
        ti.aot.check_package(package, arch="cuda")


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_check_and_export_reject_the_same_declaration(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
import taichi_forge as ti
@ti.pyfunc
def untyped(x):
    return x + 1
""", initializer="")
    with pytest.raises(ti.aot.PackageExportError) as check:
        ti.aot.check_package(package)
    with pytest.raises(ti.aot.PackageExportError) as export:
        ti.aot.export_package(package, tmp_path / "sdk")
    assert str(check.value) == str(export.value)
    assert "explicit parameter types" in str(check.value)
    assert not (tmp_path / "sdk").exists()


def _engine_source_roots(tmp_path, monkeypatch):
    source_root = tmp_path / "engine_src"
    files = {
        "engine_left/__init__.py": "from engine_shared import Model\n",
        "engine_right/__init__.py": "from engine_shared import Model\n",
        "engine_right/unimported.py": """import taichi_forge as ti
@ti.kernel
def value(x: ti.i32) -> ti.i32:
    return x * 7
""",
        "engine_shared/__init__.py": """import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        global constructors
        constructors += 1
        self.n = n
        self.values = ti.ndarray(ti.f32, n)
    @ti.kernel
    def step(self, bias: ti.f32):
        for i in range(self.n):
            self.values[i] = i + bias
""",
        "engine_unselected/__init__.py": "raise AssertionError('outside selected source roots')\n",
    }
    for relative, text in files.items():
        path = source_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf8")
        name = relative.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.syspath_prepend(str(source_root))
    return source_root, tuple(importlib.import_module(name) for name in ("engine_left", "engine_right"))


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_multiple_roots_share_code_and_normal_hybrid_imports(tmp_path, monkeypatch):
    source_root, roots = _engine_source_roots(tmp_path, monkeypatch)
    selected = (*roots, roots[0])  # Repeated roots are one source, not a second code owner.
    report = ti.aot.check_package(selected, source_root=source_root)
    assert report["module_roots"] == ["engine_left", "engine_right"]
    assert set(report["modules"]) == {"engine_left", "engine_right", "engine_right.unimported", "engine_shared"}
    assert sys.modules["engine_shared"].constructors == 0
    output = tmp_path / "forge_aot" / "engine"
    manifest = ti.aot.export_package(selected, output, source_root=source_root)
    assert manifest["module_roots"] == report["module_roots"]
    assert set(manifest["sources"]) == set(report["modules"])
    assert len(manifest["entries"]) == 2
    assert {entry["definition"] for entry in manifest["entries"].values()} == {
        "engine_shared.Model.step", "engine_right.unimported.value"
    }
    with zipfile.ZipFile(output / "code.tcm") as archive:
        assert len([name for name in archive.namelist() if name.endswith(".bc")]) == 2
    assert sys.modules["engine_shared"].constructors == 0

    probe = tmp_path / "consume_engine.py"
    probe.write_text(textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class NoFrontend(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge'):
                    raise AssertionError('frontend imported: ' + fullname)
        sys.meta_path.insert(0, NoFrontend())
        from taichi_forge_runtime import ExecutionSession
        with ExecutionSession(mode='aot', arch=sys.argv[1]) as session:
            import engine_left, engine_right
            from engine_right.unimported import value
            assert engine_left.Model is engine_right.Model
            a, b = engine_left.Model(7), engine_right.Model(19)
            for bias in (2, 5):
                a.step(bias)
                b.step(-bias)
                np.testing.assert_array_equal(a.values.to_numpy(), np.arange(7) + bias)
                np.testing.assert_array_equal(b.values.to_numpy(), np.arange(19) - bias)
            assert value(3) == 21
            assert len(session.loaded_packages) == 1
        print('ENGINE_ROOTS_SOURCE_FREE_OK')
    """), encoding="utf8")
    env = dict(
        os.environ,
        FORGE_AOT_PACKAGE_PATH="",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join((str(Path(__file__).resolve().parents[4] / "packaging/runtime/src"), str(tmp_path))),
        TAICHI_NATIVE_RUNTIME_DIR=str(Path(utils._loaded_native_runtime_path).parent),
        TAICHI_RUNTIME_DIR=utils._runtime_bitcode_dir(),
    )
    result = _run_package_probe(
        probe,
        manifest['target'],
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ENGINE_ROOTS_SOURCE_FREE_OK" in result.stdout

    # Select hybrid once; both original import roots use the same loaded code.
    arch = ti.cfg.arch
    ti.reset()
    for name in report["modules"]:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != str(source_root)])
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delenv("FORGE_AOT_PACKAGE_PATH", raising=False)
    ti.init(arch=arch, execution_mode="hybrid", offline_cache=False)
    try:
        left, right = (importlib.import_module(name) for name in ("engine_left", "engine_right"))
        assert left.Model is right.Model
        a, b = left.Model(11), right.Model(23)
        for bias in (1.5, 3.5):
            a.step(bias)
            b.step(-bias)
            np.testing.assert_array_equal(a.values.to_numpy(), np.arange(11) + bias)
            np.testing.assert_array_equal(b.values.to_numpy(), np.arange(23) - bias)
        session = ti.lang.impl.get_runtime()._package_execution_session
        assert len(session.loaded_packages) == 1
    finally:
        ti.reset()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_hybrid_public_lazy_exports_allow_caller_siblings(tmp_path, monkeypatch):
    initializer = '''from importlib import import_module
_EXPORTS = {'value': ('.model', 'value'), 'caller': ('.caller', 'call'), 'call_sibling': ('.caller', 'call')}
def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    target, attribute = _EXPORTS[name]
    return getattr(import_module(target, __name__), attribute)
'''
    source_root = tmp_path / 'source'
    source_root.mkdir()
    package = _source_package(source_root, monkeypatch, '''import taichi_forge as ti
from .device_helpers import scale
@ti.kernel
def value(x: ti.i32) -> ti.i32:
    return scale(x, 3)
def use_caller(x):
    from definition_fixture import call_sibling
    return call_sibling(x)
''', initializer=initializer)
    parent = Path(package.__file__).parent
    (parent / 'caller.py').write_text(
        'import taichi_forge as ti\nfrom .device_helpers import scale\nfrom .model import value\n'
        '@ti.kernel\ndef double(x: ti.i32) -> ti.i32:\n    return scale(x, 2)\n'
        'def call(x):\n    return value(x) + double(1)\n', encoding='utf8')
    core = importlib.import_module('definition_fixture.model')
    manifest = ti.aot.export_package(core, tmp_path / 'sdk', source_root=source_root)
    assert 'definition_fixture.caller' not in manifest['application_modules']
    assert 'definition_fixture.device_helpers' in manifest['jit_dependency_modules']
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        root = code.module('definition_fixture')
        # The standalone/private namespace must not borrow caller-side source.
        with pytest.raises(ImportError):
            root.caller
        with pytest.raises(ImportError):
            code.module('definition_fixture.model').use_caller(7)
    ti.reset()
    for name in tuple(sys.modules):
        if name == 'definition_fixture' or name.startswith('definition_fixture.'):
            monkeypatch.delitem(sys.modules, name, raising=False)
    ti.init(arch=ti.cpu, execution_mode='hybrid', offline_cache=False,
            aot_package_paths=[tmp_path / 'sdk'])
    try:
        public = importlib.import_module('definition_fixture')
        assert public.value(5) == 15
        assert public.caller(7) == 23
        assert importlib.import_module('definition_fixture.model').use_caller(7) == 23
        loaded = public.value.package
        session = ti.lang.impl.get_runtime()._package_execution_session
        assert tuple(session._packages.values()) == (loaded,)
        assert importlib.import_module('definition_fixture.caller').value is public.value
        with pytest.raises(ImportError):
            loaded.module('definition_fixture').caller
    finally:
        ti.reset()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_multiple_roots_require_valid_common_sources(tmp_path, monkeypatch):
    from types import ModuleType

    source_root, roots = _engine_source_roots(tmp_path, monkeypatch)
    for invalid in ([], "engine_left", (roots[0], object())):
        with pytest.raises(TypeError, match="module"):
            ti.aot.check_package(invalid, source_root=source_root)
    with pytest.raises(ValueError, match="common application source_root"):
        ti.aot.check_package(roots)
    foreign = ModuleType("engine_left")
    foreign.__file__ = str(tmp_path / "wrong_origin.py")
    with pytest.raises(ValueError, match="Conflicting package root origins"):
        ti.aot.check_package((roots[0], foreign), source_root=source_root)
    with pytest.raises(ValueError, match="origin does not match"):
        ti.aot.check_package((roots[1], foreign), source_root=source_root)
    # An unsupported declaration in the second root must fail before building.
    (source_root / "engine_right/unimported.py").write_text(
        "import taichi_forge as ti\n@ti.pyfunc\ndef bad(x):\n    return x\n", encoding="utf8"
    )
    monkeypatch.delitem(sys.modules, "engine_right.unimported", raising=False)
    with pytest.raises(ti.aot.PackageExportError) as check:
        ti.aot.check_package(roots, source_root=source_root)
    with pytest.raises(ti.aot.PackageExportError) as export:
        ti.aot.export_package(roots, tmp_path / "rejected", source_root=source_root)
    assert str(check.value) == str(export.value)
    assert "engine_right.unimported" in str(check.value)
    assert not (tmp_path / "rejected").exists()


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
@pytest.mark.parametrize("factory", [False, True])
def test_package_discarded_scope_keeps_owner_registry_and_validation(tmp_path, monkeypatch, factory):
    source = """
import taichi_forge as ti
class HostState:
    def __init__(self):
        SCOPE(self)
        self.calls = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        SCOPE(self)
        self.n = n
        self.values = ti.ndarray(ti.i32, n)
    @ti.kernel
    def step(self, bias: ti.i32):
        for i in range(self.n):
            self.values[i] = i + bias
""".replace("SCOPE", "resource_scope" if factory else "ti.experimental.ResourceScope")
    if factory:
        source = RESOURCE_FACTORY_SOURCE + source
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        assert code.host.model.HostState().calls == 0
        first, second = code.host.Model(7), code.host.Model(19)
        first.step(2)
        second.step(5)
        np.testing.assert_array_equal(first.values.to_numpy(), np.arange(7) + 2)
        np.testing.assert_array_equal(second.values.to_numpy(), np.arange(19) + 5)


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize("declaration", ["if n:\n            scope(self)", "scope(other)"])
def test_package_discarded_scope_rejects_conditional_or_foreign_owner(tmp_path, monkeypatch, declaration):
    source = """
import taichi_forge as ti
def scope(owner):
    return ti.experimental.ResourceScope(owner)
@ti.data_oriented
class Model:
    def __init__(self, n: int, other=None):
        DECLARATION
    @ti.kernel
    def step(self):
        pass
""".replace("DECLARATION", declaration)
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="ResourceScope"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()
