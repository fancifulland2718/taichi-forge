"""Write discovery and external effects."""

import subprocess
import sys
import textwrap

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.inventory import (
    CYCLIC_WRITE_INVENTORY_SOURCE,
    INVENTORY_FIELD_INPUT_SOURCE,
    RECORD_INVENTORY_RECIPE,
    _CACHED_INVENTORY_METHOD,
)
from tests.python.aot_package.support.owners import TYPED_OWNER_INPUT_SOURCE
from tests.python.aot_package.support.resources import MODEL_TENSOR_SOURCE, RESOURCE_FACTORY_SOURCE


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_write_inspection_uses_compiler_facts_without_execution(tmp_path, monkeypatch):
    source = TYPED_OWNER_INPUT_SOURCE.replace(
        "    def graph(self):\n        builder = ti.graph.GraphBuilder()",
        "    def record(self, builder):",
    ).replace(
        "        return builder.compile()",
        "    def graph(self):\n        builder = ti.graph.GraphBuilder()\n"
        "        self.record(builder)\n        return builder.compile()\n"
        "    def writes(self):\n        return ti.aot.written_resources(self, self.record)",
    )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 48
    assert sys.modules["definition_fixture.model"].constructors == 0
    original = package.Model(7, 5)
    assert {id(field) for field in original.writes()} == {id(original.first.output), id(original.second.output)}
    np.testing.assert_array_equal(original.first.output.to_numpy(), 0)
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(13, 9), code.host.Model(3, 4)
        graph = a.graph()
        expected = {id(a.first.output), id(a.second.output)}
        allocated = set(runtime._resources)
        assert {id(field) for field in graph.written_resources()} == expected
        assert {id(field) for field in a.writes()} == expected
        assert {id(field) for field in b.writes()} == {id(b.first.output), id(b.second.output)}
        assert set(runtime._resources) == allocated
        np.testing.assert_array_equal(a.first.output.to_numpy(), 0)
        # Incomplete/opaque evidence must keep possible writers, not drop them.
        selected = [entry for entry in code.manifest["entries"].values() if entry["definition"].endswith(".step")]
        for entry in selected:
            assert entry["resource_effects"]["precision"] == "compiler_proven"
            entry["resource_effects"]["precision"] = "conservative"
        assert {id(field) for field in graph.written_resources()} == expected | {
            id(a.scalar.values),
            id(a.vector.values),
        }
        for entry in selected:
            del entry["resource_effects"]
        assert {id(field) for field in graph.written_resources()} == expected | {
            id(a.scalar.values),
            id(a.vector.values),
        }
        selected[0]["resource_effects"] = dict(precision="compiler_proven", arguments={})
        with pytest.raises(ValueError, match="complete compiler effect"):
            graph.written_resources()
        with pytest.raises(ValueError, match="bound recording"):
            from taichi_forge_runtime.aot._package import _ModuleBinding

            _ModuleBinding(code).written_resources(a, b.record)
    probe = tmp_path / "consume_write_facts.py"
    probe.write_text(
        """
import importlib.abc, sys
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
class RejectSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise ImportError('Numerical source unavailable: ' + fullname)
sys.meta_path.insert(0, RejectSource())
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    model = code.host.Model(17, 11)
    assert {id(x) for x in model.writes()} == {id(model.first.output), id(model.second.output)}
    np.testing.assert_array_equal(model.first.output.to_numpy(), 0)
    model.graph().run(dict(gain=2.0))
    np.testing.assert_array_equal(model.first.output.to_numpy(), 6.0)
    np.testing.assert_array_equal(model.second.output.to_numpy(), -10.0)
print('SOURCE_FREE_WRITE_FACTS_OK')
""",
        encoding="utf8",
    )
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        cwd=tmp_path,
        env=_package_runtime_env(resolve=False, no_bytecode=False),
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SOURCE_FREE_WRITE_FACTS_OK" in result.stdout


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_write_inspection_rejects_unbound_external_writes(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
from taichi_forge.aot import written_resources as writers
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.output = scope.field(ti.f32, shape=scope.dim('n'), initialization='zero')
    @ti.kernel
    def read(self, data: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in self.output:
            self.output[i] = data[i]
    @ti.kernel
    def write(self, data: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in self.output:
            data[i] = self.output[i]
    def record_read(self, builder):
        builder.dispatch(self.read, ti.graph.Arg(ti.graph.ArgKind.NDARRAY, 'data', ti.f32, ndim=1))
    def record_write(self, builder):
        builder.dispatch(self.write, ti.graph.Arg(ti.graph.ArgKind.NDARRAY, 'data', ti.f32, ndim=1))
    def writes(self, external=False):
        return writers(self, self.record_write if external else self.record_read)
"""
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    original = package.Model(7)
    assert original.writes() == (original.output,)
    with pytest.raises(ValueError, match="explicit writable"):
        original.writes(True)
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        model = code.host.Model(11)
        assert model.writes() == (model.output,)
        with pytest.raises(ValueError, match="explicit writable"):
            model.writes(True)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_write_inspection_returns_model_members_not_abi_views(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, MODEL_TENSOR_SOURCE, initializer="from .model import Model, Rows\n")
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for dof in (3, 65):
            rows = code.host.Rows(2, dof)
            fields = rows.graph().written_resources()
            assert {id(field) for field in fields} == {id(rows.rows.J), id(rows.rows.fixed), id(rows.rows.result)}
            assert rows.rows.J._forge_package_model_scalar_view not in fields


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_owner_sequence_reuses_normal_source_inventory(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, INVENTORY_FIELD_INPUT_SOURCE)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert len(manifest["input_families"]["definition_fixture.model.Checkpoint"]) == 2
    assert not any("domain" in item for item in manifest["entry_families"].values())
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(5, 3, 0), code.host.Model(11, 7, 1)
        assert len(a.groups) == 1 and len(b.groups) == 2
        for model, n in ((a, 5), (b, 11)):
            expected = np.arange(n, dtype=np.float32)
            model.storage.scalar.from_numpy(expected)
            model.save()
            model.storage.scalar.from_numpy(expected * 0)
            model.restore()
            np.testing.assert_array_equal(model.storage.scalar.to_numpy(), expected)
    probe = tmp_path / "consume_inventory.py"
    probe.write_text(
        """
import importlib.abc, sys
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
class RejectSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise ImportError(fullname)
sys.meta_path.insert(0, RejectSource())
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    a, b = code.host.Model(7, 3, 0), code.host.Model(17, 5, 1)
    assert len(a.groups) == 1 and len(b.groups) == 2
    for model, n in ((a, 7), (b, 17)):
        values = np.arange(n, dtype=np.float32)
        model.storage.scalar.from_numpy(values)
        model.save()
        model.storage.scalar.from_numpy(values * 0)
        model.restore()
        np.testing.assert_array_equal(model.storage.scalar.to_numpy(), values)
print('INVENTORY_SOURCE_FREE_OK')
""",
        encoding="utf8",
    )
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        cwd=tmp_path,
        env=_package_runtime_env(resolve=False, no_bytecode=False),
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "INVENTORY_SOURCE_FREE_OK" in result.stdout


@test_utils.test(arch=[ti.cpu], offline_cache=False)
@pytest.mark.parametrize("argument, independent", [("ti.Vector([self.values[i]])", True), ("self.values", False)])
def test_graph_inventory_tracks_tensor_formula_resource_arguments(tmp_path, monkeypatch, argument, independent):
    from taichi_forge.aot._package import _package_source_inputs, _preflight_package
    from taichi_forge_build._numerical_slice import HostDeclarationQueries

    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace("constructors = 0", """constructors = 0
@ti.func
def first_value(q):
    return ti.Vector([q[0]])
""").replace("self.values[i] += 1", f"self.values[i] += first_value({argument})[0]")
    package = _source_package(tmp_path, monkeypatch, source)
    inputs = _package_source_inputs(package, ti.cpu, None)
    helper = package.model.first_value
    identity = f"{helper.__module__}.{helper.__qualname__}"
    queries = HostDeclarationQueries(("baseline", "edited"), identity, inputs[0], None)
    _preflight_package(package, inputs=inputs, portable=True, host_queries=queries)
    record, = queries.record["queries"]
    assert record[0][0] == "inventory"
    assert (package.Model.__module__ + ".Model", ("values",)) in record[1]
    assert (identity not in record[-1]) == independent


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
@pytest.mark.parametrize('source_form', ['direct', 'repeated', 'mapping', 'prepared', 'preparation', 'tuple', 'generator'])
def test_package_write_inventory_resolves_before_its_own_checkpoint(tmp_path, monkeypatch, source_form):
    source = CYCLIC_WRITE_INVENTORY_SOURCE
    if source_form == 'repeated':
        source = source.replace('        append_step(self, builder)\n',
                                '        append_step(self, builder)\n' * 16)
    if source_form == 'generator':
        source = source.replace('def append_step(solver, builder):\n    builder.dispatch(solver.step)', '''
def single(solver):
    return (('step', getattr(solver, 'step')),)

def prefix(solver, include):
    if include and getattr(solver, 'n', 0) > 0:
        yield from single(solver=solver)

def operations(solver):
    yield from prefix(solver, include=True)
    for iteration in range(solver.n):
        if solver.n > 0:
            yield 'step', solver.step

def append_step(solver, builder):
    for name, operation in operations(solver):
        builder.dispatch(operation)
''')
    if source_form in ('prepared', 'preparation', 'tuple'):
        source = source.replace('''def __init__(self, solver):
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference('solver', solver)
        sources = ti.aot.written_resources(solver, solver.record)''', '''def __init__(self, sources):
        scope = ti.experimental.ResourceScope(self)''')
        query = '(self.values,)' if source_form == 'tuple' else 'ti.aot.written_resources(self, self.record)'
        source = source.replace('scope.checkpoint = Checkpoint(self)',
                                'scope.checkpoint = Checkpoint(' + query + ')')
        if source_form == 'preparation':
            source = source.replace('scope.checkpoint = Checkpoint(' + query + ')', 'prepare_checkpoint(self)')
            source += '''
def prepare_checkpoint(solver):
    scope = ti.experimental.ResourceScope(solver)
    scope.checkpoint = Checkpoint(ti.aot.written_resources(solver, solver.record))
'''
    if source_form == 'mapping':
        source = source.replace('def append_step(solver, builder):\n    builder.dispatch(solver.step)', '''
from dataclasses import dataclass
@dataclass(frozen=True)
class Resource:
    compile_value: object
def dispatch(builder, kernel, templates):
    inputs = {name: value.compile_value if isinstance(value, Resource) else value
              for name, value in templates.items()}
    builder.dispatch(kernel, template_args=inputs)
def append_step(solver, builder):
    dispatch(builder, getattr(solver, 'step'), dict(self=solver))
''')
    package = _source_package(tmp_path, monkeypatch, source)
    before = ti.lang.impl.get_runtime().get_num_compiled_functions()
    assert ti.aot.check_package(package)['declaration_check'] == 'passed'
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == before
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert package.model.constructors == 0
    assert not manifest.get('input_families')  # Only the used f32 allocation, not unrelated i32 or copies.
    normal = package.Model(5)
    normal.step()
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        a, b = code.host.Model(5), code.host.Model(13)
        for model, n in ((a, 5), (b, 13)):
            assert len(model.checkpoint.copies) == 1
            backup = model.checkpoint.copies[0]
            assert backup.source is model.values
            model.step()
            np.testing.assert_array_equal(model.values.to_numpy(), np.ones(n))
            backup.save()
            model.step()
            backup.restore()
            np.testing.assert_array_equal(model.values.to_numpy(), np.ones(n))
        np.testing.assert_array_equal(a.values.to_numpy(), normal.values.to_numpy())
        a.values._group_owner.close()
        b.step()
        np.testing.assert_array_equal(b.values.to_numpy(), np.full(13, 2))
    probe = tmp_path / 'consume_checkpoint_inventory.py'
    probe.write_text(textwrap.dedent('''
        import importlib.abc, sys
        import numpy as np
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, Block())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            model = code.host.Model(19)
            model.step()
            backup, = model.checkpoint.copies
            backup.save()
            model.step()
            backup.restore()
            np.testing.assert_array_equal(model.values.to_numpy(), np.ones(19))
        print('CHECKPOINT_INVENTORY_SOURCE_FREE_OK')
    '''), encoding='utf8')
    result = subprocess.run(
        [sys.executable, '-B', str(probe), str(tmp_path / 'sdk'), manifest['target']],
        cwd=tmp_path, capture_output=True, text=True, timeout=90,
        env=_package_runtime_env(resolve=True, no_bytecode=True))
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'CHECKPOINT_INVENTORY_SOURCE_FREE_OK' in result.stdout


@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("iteration", [False, True])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_input_analysis_releases_namespaces_without_gc(tmp_path, monkeypatch, failure, iteration):
    import gc
    import weakref
    from taichi_forge.aot._package_export.owners import function_inputs as inputs
    from taichi_forge.aot._package_export.sources.source_sequences import SourceSequences

    class Namespace(dict):
        pass

    references = []
    projectors = []
    original = inputs.source_function_namespace
    original_projector = SourceSequences.__init__

    def projector(self, *args, **kwargs):
        original_projector(self, *args, **kwargs)
        projectors.append(weakref.ref(self))

    def namespace(*args, **kwargs):
        result = Namespace(original(*args, **kwargs))
        references.append(weakref.ref(result))
        return result

    monkeypatch.setattr(inputs, "source_function_namespace", namespace)
    monkeypatch.setattr(SourceSequences, "__init__", projector)
    source = CYCLIC_WRITE_INVENTORY_SOURCE
    if iteration:
        recipe = '''def append_step(solver, builder):
    operations = (solver.step,)
    aliases = operations
    for operation in aliases:
        builder.dispatch(operation)
'''
        if failure:
            recipe += '        builder.dispatch(solver.missing)\n'
        source = source.replace('def append_step(solver, builder):\n    builder.dispatch(solver.step)', recipe)
    elif failure:
        source = source.replace("builder.dispatch(solver.step)", "builder.dispatch(solver.missing)")
    package = _source_package(tmp_path, monkeypatch, source)
    automatic = gc.isenabled()
    gc.disable()
    try:
        if failure:
            with pytest.raises(ValueError, match="write inventory dispatch has no proven Kernel"):
                ti.aot.check_package(package)
        else:
            assert ti.aot.check_package(package)["declaration_check"] == "passed"
        assert references and all(reference() is None for reference in references)
        if iteration:
            assert projectors and all(reference() is None for reference in projectors)
        assert package.model.constructors == 0
        assert ti.lang.impl.get_runtime().get_num_compiled_functions() == 0
    finally:
        if automatic:
            gc.enable()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_input_analysis_reuses_repeated_dispatch_contexts(tmp_path, monkeypatch):
    import cProfile

    counts = []
    for repeats in (1, 32):
        root = tmp_path / str(repeats)
        root.mkdir()
        source = CYCLIC_WRITE_INVENTORY_SOURCE.replace(
            '        append_step(self, builder)\n', '        append_step(self, builder)\n' * repeats
        )
        package = _source_package(root, monkeypatch, source)
        with cProfile.Profile() as profile:
            assert ti.aot.check_package(package)['declaration_check'] == 'passed'
        # Measure analysis work, not a flaky wall-clock limit. Repeating the
        # same Graph edge does not add another function/input source context.
        counts.append(sum(
            entry.callcount for entry in profile.getstats()
            if getattr(entry.code, 'co_name', None) == 'build_context'
            and entry.code.co_filename.replace('\\', '/').endswith('/_package_export/owners/function_inputs.py')
        ))
        assert package.model.constructors == 0
        assert ti.lang.impl.get_runtime().get_num_compiled_functions() == 0
    assert counts[0] > 0
    assert counts[1] == counts[0], counts


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('change', ['unknown', 'effect', 'rebound', 'index', 'input_rebound', 'import_rebound'])
def test_package_write_inventory_rejects_unproven_iteration(tmp_path, monkeypatch, change):
    operation = 'solver.missing' if change == 'unknown' else 'index' if change == 'index' else 'solver.step'
    effect = "    print('must not execute')\n" if change == 'effect' else ''
    rebind = '        operation = solver.unrelated\n' if change == 'rebound' else ''
    replacement = f'''def operations(solver):
{effect}    for index in range(solver.n):
        yield 'step', {operation}

def append_step(solver, builder):
    for name, operation in operations(solver):
{rebind}        builder.dispatch(operation)
'''
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace(
        'def append_step(solver, builder):\n    builder.dispatch(solver.step)', replacement)
    if change == 'input_rebound':
        source = source.replace('for index in range(solver.n):', 'for solver in range(solver.n):')
    elif change == 'import_rebound':
        source = source.replace('def operations(solver):', 'def operations(solver):\n    import builtins as solver')
    package = _source_package(tmp_path, monkeypatch, source)
    before = ti.lang.impl.get_runtime().get_num_compiled_functions()
    with pytest.raises(ValueError, match='write inventory dispatch has no proven Kernel'):
        ti.aot.check_package(package)
    assert package.model.constructors == 0
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == before


CONDITIONAL_INVENTORY_RECIPE = '''def operations(solver):
    if solver.n > 8:
        names = ['step']
    else:
        names = ['unrelated']
    alias = names
    if solver.n > 16:
        alias.append('step')
    names.extend(('step' if solver.n > 16 else 'unrelated',))
    return tuple((name, getattr(solver, name)) for name in names)

def append_step(solver, builder):
    for name, operation in operations(solver):
        builder.dispatch(operation)
'''


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
@pytest.mark.parametrize('missing_control', [False, True])
def test_package_write_inventory_resolves_forwarded_control_before_type_family(tmp_path, monkeypatch, missing_control):
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace('def __init__(self, source):',
        'def __init__(self, source, demand):').replace("scope.borrow('source', source, source_scope=True)",
        "scope.borrow('source', source, source_scope=True)\n        scope.borrow('demand', demand, source_scope=True)")
    source = source.replace('self.source[i] = self.backup[i]',
        'if self.demand[0] != 0:\n                self.source[i] = self.backup[i]')
    source = source.replace('''def __init__(self, solver):
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference('solver', solver)
        sources = ti.aot.written_resources(solver, solver.record)''', '''def __init__(self, sources, demand):
        scope = ti.experimental.ResourceScope(self)
        scope.borrow('demand', demand, source_scope=True)''')
    source = source.replace('Copy(source) for source', 'Copy(source, self.demand) for source')
    source = source.replace('scope.checkpoint = Checkpoint(self)', '''scope.demand = scope.field(ti.i32, shape=1)
        scope.checkpoint = Checkpoint(ti.aot.written_resources(self, self.record), self.demand)''')
    source = source.replace('    builder.dispatch(solver.step)',
        '    builder.dispatch(solver.step)\n    builder.dispatch(solver.unrelated)')
    if missing_control:
        source = source.replace('self.record), self.demand)', 'self.record), self.missing)')
    package = _source_package(tmp_path, monkeypatch, source)
    before = ti.lang.impl.get_runtime().get_num_compiled_functions()
    if missing_control:
        with pytest.raises(ValueError, match='proven source'):
            ti.aot.check_package(package)
        assert package.model.constructors == 0
        assert ti.lang.impl.get_runtime().get_num_compiled_functions() == before
        return
    assert ti.aot.check_package(package)['declaration_check'] == 'passed'
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == before
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert package.model.constructors == 0
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for n in (5, 13):
            normal, loaded = package.Model(n), code.host.Model(n)
            assert len(loaded.checkpoint.copies) == 2
            assert all(copy.demand is loaded.demand for copy in loaded.checkpoint.copies)
            for model in (normal, loaded):
                model.step()
                model.unrelated()
                for backup in model.checkpoint.copies:
                    backup.save()
                model.step()
                model.unrelated()
                model.demand.from_numpy(np.array([0], dtype=np.int32))
                for backup in model.checkpoint.copies:
                    backup.restore()
                np.testing.assert_array_equal(model.values.to_numpy(), np.full(n, 2))
                model.demand.from_numpy(np.array([1], dtype=np.int32))
                for backup in model.checkpoint.copies:
                    backup.restore()
            np.testing.assert_array_equal(loaded.values.to_numpy(), normal.values.to_numpy())
            np.testing.assert_array_equal(loaded.unused.to_numpy(), normal.unused.to_numpy())


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_write_inventory_record_scalar_keeps_receiver(tmp_path, monkeypatch):
    recipe = '''from dataclasses import dataclass
@dataclass(frozen=True, slots=True)
class Directed:
    owner: object
    kernel: object
    gain: int
    def record(self, builder):
        region = builder.create_sequential(private_scope=True)
        self.owner.dispatch(region, self.kernel,
            region.private_scalar('gain', ti.i32, self.gain))
        builder.append(region)

def append_step(solver, builder):
    Directed(solver, solver.step, -1).record(builder)
    Directed(solver, solver.step, 5).record(builder)
'''
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace(
        'def append_step(solver, builder):\n    builder.dispatch(solver.step)', recipe)
    source = source.replace('    def step(self):', '    def step(self, gain: ti.i32):')
    source = source.replace('            self.update(i)', '            self.values[i] += gain')
    source = source.replace('    def record(self, builder):\n        append_step(self, builder)', '''    def record(self, builder):
        append_step(self, builder)
    def dispatch(self, builder, kernel, gain):
        builder.dispatch(kernel, gain, template_args={'self': self})
    def graph(self):
        builder = ti.graph.GraphBuilder()
        self.record(builder)
        return builder.compile()''')
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for n in (5, 19):
            normal, loaded = package.Model(n), code.host.Model(n)
            assert len(loaded.checkpoint.copies) == 1
            assert loaded.checkpoint.copies[0].source is loaded.values
            normal.graph().run({})
            loaded.graph().run({})
            np.testing.assert_array_equal(loaded.values.to_numpy(), normal.values.to_numpy())
            np.testing.assert_array_equal(loaded.values.to_numpy(), np.full(n, 4))


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('recipe_kind', ['factory', 'mixed', 'filtered', 'forwarded', 'forwarded_many', 'direct_choice'])
def test_package_write_inventory_resolves_optional_record_recipes(tmp_path, monkeypatch, recipe_kind):
    recipe = RECORD_INVENTORY_RECIPE
    if recipe_kind == 'direct_choice':
        start = recipe.index('def append_step(solver, builder):')
        recipe = recipe[:start] + '''def append_step(solver, builder):
    record_selected(builder, solver.step if solver.n > 8 else solver.unrelated)

def record_selected(builder, kernel):
    if not callable(kernel):
        raise ValueError('not callable')
    metadata = getattr(kernel, '_primal', kernel)
    has_region = hasattr(builder, 'create_sequential')
    builder.dispatch(kernel)
'''
    if recipe_kind.startswith('forwarded'):
        if recipe_kind == 'forwarded_many':
            start, end = recipe.index('def operations(solver):'), recipe.index('def append_step(solver, builder):')
            choices = '\n'.join(
                f"        (('step', solver.step) if solver.n > {8 + index % 8} else "
                "('composite', Operation(solver.unrelated, solver.record_unrelated, solver.step))),"
                for index in range(20)
            )
            recipe = recipe[:start] + 'def operations(solver):\n    return (\n' + choices + '\n    )\n\n' + recipe[end:]
        recipe = recipe.replace('''def append_step(solver, builder):
    recipe = operations(solver)''', '''def append_step(solver, builder):
    record_operations(builder, operations(solver))

def record_operations(builder, recipe):''')
    if recipe_kind == 'mixed':
        start, end = recipe.index('def operations(solver):'), recipe.index('def append_step(solver, builder):')
        recipe = recipe[:start] + '''def operations(solver):
    item = (('step', solver.step) if solver.n > 8 else
            ('composite', Operation(solver.unrelated, solver.record_unrelated, solver.step)))
    return (item,)

''' + recipe[end:]
    elif recipe_kind == 'filtered':
        start, end = recipe.index('def operations(solver):'), recipe.index('def append_step(solver, builder):')
        recipe = recipe[:start] + '''@dataclass(frozen=True, slots=True)
class Entry:
    name: str
    kernel: object
    enabled: bool

def operations(solver):
    entries = tuple(entry for entry in (
        Entry('step', solver.step, solver.n > 8),
        Entry('unrelated', solver.unrelated, solver.n <= 8)) if entry.enabled)
    steps: list = []
    found = False
    for entry in entries:
        steps.append((entry.name, entry.kernel))
        if entry.name == 'step':
            found = True
    if found and any(entry.name == 'step' for entry in entries):
        steps.extend([('step', solver.step)] * solver.n)
    return tuple(steps)

''' + recipe[end:]
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace(
        'def append_step(solver, builder):\n    builder.dispatch(solver.step)', recipe)
    source = source.replace('    def record(self, builder):', '''    def record_step(self, builder):
        builder.dispatch(self.step)
    def record(self, builder):''')
    package = _source_package(tmp_path, monkeypatch, source)
    before = ti.lang.impl.get_runtime().get_num_compiled_functions()
    assert ti.aot.check_package(package)['declaration_check'] == 'passed'
    assert package.model.constructors == 0
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == before
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for n, expected in ((5, 'unused'), (19, 'values')):
            normal, model = package.Model(n), code.host.Model(n)
            assert len(model.checkpoint.copies) == 1
            assert model.checkpoint.copies[0].source is getattr(model, expected)
            for owner in (normal, model):
                owner.step()
                owner.unrelated()
                owner.checkpoint.copies[0].save()
                owner.step()
                owner.unrelated()
                owner.checkpoint.copies[0].restore()
            for name in ('values', 'unused'):
                np.testing.assert_array_equal(getattr(model, name).to_numpy(), getattr(normal, name).to_numpy())


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('change', ['unknown_callback', 'exception_effect', 'escaped_recipe', 'direct_missing_branch', 'escaped_metadata'])
def test_package_write_inventory_rejects_unproven_record_recipes(tmp_path, monkeypatch, change):
    recipe = RECORD_INVENTORY_RECIPE
    if change == 'unknown_callback':
        recipe = recipe.replace('Directed(solver.step).record', 'solver.missing')
    elif change == 'exception_effect':
        recipe = recipe.replace("ValueError('negative size')", 'ValueError(solver.step())')
    elif change == 'direct_missing_branch':
        recipe = recipe[:recipe.index('def append_step(solver, builder):')] + '''def append_step(solver, builder):
    builder.dispatch(solver.step if solver.n > 8 else solver.missing)
'''
    elif change == 'escaped_metadata':
        recipe = recipe.replace('    recipe = operations(solver)',
            "    opaque(getattr(solver.step, '_primal', solver.step))\n    recipe = operations(solver)")
    else:
        recipe = recipe.replace('    recipe = operations(solver)', '    recipe = operations(solver)\n    opaque(recipe)')
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace(
        'def append_step(solver, builder):\n    builder.dispatch(solver.step)', recipe)
    package = _source_package(tmp_path, monkeypatch, source)
    before = ti.lang.impl.get_runtime().get_num_compiled_functions()
    with pytest.raises(ValueError):
        ti.aot.check_package(package)
    assert package.model.constructors == 0
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == before


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('cleanup', ['reraise', 'swallow', 'early_return'])
def test_package_construction_method_preserves_reraising_cleanup(tmp_path, monkeypatch, cleanup):
    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n, fail=False):
        self.n = n
        self.tree = None
        try:
            self.allocate()
            if fail:
                raise ValueError('construction failed')
        except BaseException:
            self.close()
            raise
    def allocate(self):
        fields = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=fields)
        scope.values = scope.field(ti.i32, shape=scope.dim('n'), initialization='zero')
        self.tree = fields.finalize()
    def close(self):
        if self.tree is not None:
            self.tree.destroy()
            self.tree = None
    @ti.kernel
    def fill(self):
        for i in self.values:
            self.values[i] = i + 5
'''
    if cleanup == 'swallow':
        source = source.replace('            raise\n', '            pass\n')
    elif cleanup == 'early_return':
        source = source.replace('            raise\n', '            if fail:\n                return\n            raise\n')
    package = _source_package(tmp_path, monkeypatch, source)
    if cleanup != 'reraise':
        with pytest.raises(ValueError, match='direct statement|declared owner guard'):
            ti.aot.check_package(package)
        return
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        before = set(runtime._resources)
        with pytest.raises(ValueError, match='construction failed'):
            code.host.Model(9, True)
        assert set(runtime._resources) == before
        normal, loaded = package.Model(7), code.host.Model(7)
        normal.fill()
        loaded.fill()
        np.testing.assert_array_equal(loaded.values.to_numpy(), normal.values.to_numpy())
        normal.close()
        loaded.close()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_owner_input_keeps_allocation_dimensions_without_device_reads(tmp_path, monkeypatch):
    source = '''import taichi_forge as ti
@ti.data_oriented
class Source:
    def __init__(self, n):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
@ti.data_oriented
class Query:
    def __init__(self, source: Source):
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference('source', source)
        scope.work = scope.field(ti.i32, shape=scope.owner_dim('source', 'n'))
    @ti.kernel
    def run(self, value: ti.i32):
        for i in self.work:
            self.work[i] = i + value
@ti.data_oriented
class Model:
    def __init__(self, n):
        scope = ti.experimental.ResourceScope(self)
        scope.source = Source(n)
        scope.query = Query(self.source)
'''
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for n in (7, 19):
            original, loaded = package.Model(n), code.host.Model(n)
            original.query.run(5)
            loaded.query.run(5)
            assert loaded.query.source is loaded.source
            np.testing.assert_array_equal(loaded.query.work.to_numpy(), original.query.work.to_numpy())


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_child_query_forwarding_does_not_expand_host_backreferences(tmp_path, monkeypatch):
    source = '''import taichi_forge as ti
@ti.data_oriented
class Query:
    def __init__(self, source: 'Source'):
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference('source', source)
        scope.work = scope.field(ti.i32, shape=scope.owner_dim('source', 'n'), initialization='zero')
    @ti.func
    def sample(self, index):
        source = self.source
        return source.values[index]
@ti.data_oriented
class Source:
    def __init__(self, n):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.values = scope.field(ti.i32, shape=scope.dim('n'), initialization='zero')
        scope.query = Query(self)
@ti.data_oriented
class Model:
    def __init__(self, n):
        scope = ti.experimental.ResourceScope(self)
        scope.source = Source(n)
        scope.owner_reference('query', self.source.query)
    @ti.func
    def write(self, query, value):
        for i in query.work:
            query.work[i] = query.sample(i) + value
    @ti.kernel
    def run(self, value: ti.i32):
        self.write(query=self.query, value=value)
'''
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for n in (7, 19):
            original, loaded = package.Model(n), code.host.Model(n)
            for value in (5, 11):
                original.source.values.from_numpy(np.arange(n, dtype=np.int32) * value)
                loaded.source.values.from_numpy(np.arange(n, dtype=np.int32) * value)
                original.run(value)
                loaded.run(value)
                assert loaded.query is loaded.source.query
                np.testing.assert_array_equal(loaded.query.work.to_numpy(), original.query.work.to_numpy())


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('escaped', [False, True])
def test_package_write_inventory_public_callable_signature(tmp_path, monkeypatch, escaped):
    source = 'import inspect\n' + CYCLIC_WRITE_INVENTORY_SOURCE.replace(
        'def append_step(solver, builder):\n    builder.dispatch(solver.step)',
        '''def append_step(solver, builder):
    signature = inspect.signature(solver.step)
    parameters = signature.parameters
    builder.dispatch(solver.step)
''')
    if escaped:
        source = source.replace('    parameters = signature.parameters',
                                '    opaque(signature)\n    parameters = signature.parameters')
    package = _source_package(tmp_path, monkeypatch, source)
    before = ti.lang.impl.get_runtime().get_num_compiled_functions()
    if escaped:
        with pytest.raises(ValueError, match='proven source'):
            ti.aot.check_package(package)
    else:
        assert ti.aot.check_package(package)['declaration_check'] == 'passed'
    assert package.model.constructors == 0
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == before


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('operation', ['definition_signature', 'graph_type', 'fixed_scalar'])
@pytest.mark.parametrize('escaped', [False, True])
def test_package_write_inventory_graph_compatibility_metadata(tmp_path, monkeypatch, operation, escaped):
    expressions = {
        'definition_signature': "definition = getattr(getattr(solver.step, '_primal', None), 'func', None)\n    if callable(definition):\n        metadata = inspect.signature(definition)",
        'graph_type': 'metadata = type(builder)',
        'fixed_scalar': "region = builder.create_sequential()\n    if hasattr(region, 'private_scalar'):\n        metadata = region.private_scalar('fixed', ti.i32, 1)\n    else:\n        metadata = region._bind_internal_scalar('fixed', ti.i32, 1)",
    }
    statement = expressions[operation]
    if escaped:
        # Unknown uses of callable metadata and Graph instances still expose
        # their owner/recording; recognizing the read must not erase that fact.
        statement += '\n    opaque(' + ('definition' if operation == 'definition_signature' else 'builder') + ')'
    source = 'import inspect\n' + CYCLIC_WRITE_INVENTORY_SOURCE.replace(
        'def append_step(solver, builder):\n    builder.dispatch(solver.step)',
        'def append_step(solver, builder):\n    ' + statement + "\n    builder.dispatch(solver.step, template_args={'self': solver})")
    step_args = ()
    if operation == 'fixed_scalar':
        source = source.replace("builder.dispatch(solver.step, template_args={'self': solver})",
                                "region.dispatch(solver.step, metadata, template_args={'self': solver})\n    builder.append(region)")
        source = source.replace('def step(self):', 'def step(self, amount: ti.i32):')
        source = source.replace('self.update(i)', 'self.values[i] += amount')
        step_args = (1,)
    package = _source_package(tmp_path, monkeypatch, source)
    if escaped:
        with pytest.raises(ValueError, match='proven source'):
            ti.aot.check_package(package)
        return
    # Capture ordinary execution before export, then compare the loaded recipe.
    normal = package.Model(5)
    builder = ti.graph.GraphBuilder()
    normal.record(builder)
    graph = builder.compile()
    try:
        graph.run({})
        reference = normal.values.to_numpy()
    finally:
        graph.close()
    np.testing.assert_array_equal(reference, np.ones(5))
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        model = code.host.Model(5)
        model.step(*step_args)
        backup, = model.checkpoint.copies
        backup.save()
        model.step(*step_args)
        backup.restore()
        np.testing.assert_array_equal(model.values.to_numpy(), reference)


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('use', ['metadata', 'effectful', 'escaped'])
def test_package_write_inventory_proves_scope_factory_metadata(tmp_path, monkeypatch, use):
    factory = RESOURCE_FACTORY_SOURCE
    if use == 'effectful':
        factory = factory.replace('    factory = getattr', '    opaque(owner)\n    factory = getattr')
    source = factory + CYCLIC_WRITE_INVENTORY_SOURCE.replace(
        'def append_step(solver, builder):',
        'def append_step(solver, builder):\n    scope = resource_scope(solver)')
    if use == 'escaped':
        source = source.replace('scope = resource_scope(solver)', 'scope = resource_scope(solver)\n    opaque(scope)')
    package = _source_package(tmp_path, monkeypatch, source)
    before = ti.lang.impl.get_runtime().get_num_compiled_functions()
    if use != 'metadata':
        with pytest.raises(ValueError, match='proven source|ResourceScope use'):
            ti.aot.check_package(package)
    else:
        assert ti.aot.check_package(package)['declaration_check'] == 'passed'
    assert package.model.constructors == 0
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == before


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_write_inventory_tracks_dispatch_with_terminal_alternative(tmp_path, monkeypatch):
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace("constructors = 0", """
from typing import NoReturn
def unsupported(reason) -> NoReturn:
    raise RuntimeError(reason)
constructors = 0
""").replace("    builder.dispatch(solver.step)", """
    selected = solver.unavailable if solver.n > 8 else solver.step
    builder.dispatch(selected)
""").replace("    @ti.kernel\n    def unrelated(self):", """
    @ti.kernel
    def unavailable(self):
        unsupported("unavailable target")
    @ti.kernel
    def unrelated(self):""")
    package = _source_package(tmp_path, monkeypatch, source)
    assert ti.aot.check_package(package)["declaration_check"] == "passed"
    assert package.model.constructors == 0


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
@pytest.mark.parametrize('predicate', ['attribute', 'method'])
def test_package_write_inventory_joins_conditional_local_sequences(tmp_path, monkeypatch, predicate):
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace(
        'def append_step(solver, builder):\n    builder.dispatch(solver.step)', CONDITIONAL_INVENTORY_RECIPE)
    if predicate == 'method':
        source = source.replace('solver.n > 16', 'solver.large()').replace('@ti.data_oriented\nclass Model:', '''class Routing:
    def large(self):
        return bool(getattr(self, 'n', 0) > 16)
@ti.data_oriented
class Model(Routing):''')
    package = _source_package(tmp_path, monkeypatch, source)
    before = ti.lang.impl.get_runtime().get_num_compiled_functions()
    assert ti.aot.check_package(package)['declaration_check'] == 'passed'
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == before
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert package.model.constructors == 0
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for n, expected in ((5, {'unused'}), (13, {'values', 'unused'}), (19, {'values'})):
            normal, model = package.Model(n), code.host.Model(n)
            assert {name for name in ('values', 'unused')
                    if any(copy.source is getattr(model, name) for copy in model.checkpoint.copies)} == expected
            for owner in (normal, model):
                owner.step()
                owner.unrelated()
                for copy in owner.checkpoint.copies:
                    copy.save()
                owner.step()
                owner.unrelated()
                for copy in owner.checkpoint.copies:
                    copy.restore()
            for name in ('values', 'unused'):
                np.testing.assert_array_equal(getattr(model, name).to_numpy(), getattr(normal, name).to_numpy())
                np.testing.assert_array_equal(getattr(model, name).to_numpy(),
                    np.full(n, (1 if name == 'values' else 3) * (1 if name in expected else 2)))


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('change', ['missing_branch', 'unknown_name', 'positional_domain', 'conditional_alias'])
def test_package_write_inventory_rejects_unproven_branch_sources(tmp_path, monkeypatch, change):
    recipe = CONDITIONAL_INVENTORY_RECIPE
    if change == 'missing_branch':
        recipe = recipe.replace("        names = ['unrelated']", '        pass')
    elif change == 'unknown_name':
        recipe = recipe.replace("'unrelated'", "'missing'")
    elif change == 'conditional_alias':
        recipe = recipe.replace('    alias = names', '''    alias = names
    if solver.n > 8:
        names = ['step']''')
    else:
        recipe = recipe.replace('    alias = names', '    first, second = names\n    alias = names')
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace(
        'def append_step(solver, builder):\n    builder.dispatch(solver.step)', recipe)
    package = _source_package(tmp_path, monkeypatch, source)
    before = ti.lang.impl.get_runtime().get_num_compiled_functions()
    with pytest.raises(ValueError, match='write inventory dispatch has no proven Kernel'):
        ti.aot.check_package(package)
    assert package.model.constructors == 0
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == before


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('change', ['effect', 'shadowed_bool', 'unknown_method'])
def test_package_write_inventory_rejects_unproven_source_method(tmp_path, monkeypatch, change):
    recipe = CONDITIONAL_INVENTORY_RECIPE.replace('solver.n > 16', 'solver.large()')
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace(
        'def append_step(solver, builder):\n    builder.dispatch(solver.step)', recipe)
    statement = "        return bool(getattr(self, 'n', 0) > 16)"
    if change == 'effect':
        statement = "        print('must not run')\n" + statement
    elif change == 'shadowed_bool':
        statement = "        bool = self.step\n" + statement
    source = source.replace('class Model:', 'class Model:\n    def large(self):\n' + statement)
    if change == 'unknown_method':
        source = source.replace('solver.large()', 'solver.missing()')
    package = _source_package(tmp_path, monkeypatch, source)
    before = ti.lang.impl.get_runtime().get_num_compiled_functions()
    with pytest.raises(ValueError, match='write inventory dispatch has no proven Kernel'):
        ti.aot.check_package(package)
    assert package.model.constructors == 0
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == before


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('change', ['effect', 'mutable', 'rebound', 'recursive', 'index', 'overwrite'])
def test_package_write_inventory_rejects_unproven_cached_sequence(tmp_path, monkeypatch, change):
    method = _CACHED_INVENTORY_METHOD
    if change == 'effect':
        method = method.replace('def operations(self):', "def operations(self):\n        print('must not execute')")
    elif change == 'mutable':
        method = method.replace('return tuple(sequence)', 'return sequence')
    elif change == 'rebound':
        method = method.replace('reverse = ((sweep + 1) // 2) % 2', 'self = sweep')
    elif change == 'recursive':
        method = method.replace('return tuple(sequence)', 'return tuple(self.operations)')
    elif change == 'index':
        method = method.replace('self.step if reverse else self.unrelated', 'sweep')
    source = 'from functools import cached_property\n' + CYCLIC_WRITE_INVENTORY_SOURCE
    source = source.replace('class Model:', 'class Model:\n' + method)
    if change == 'overwrite':
        source = source.replace('scope.checkpoint = Checkpoint(self)',
                                'self.operations = (self.unrelated,)\n        scope.checkpoint = Checkpoint(self)')
    source = source.replace('def append_step(solver, builder):\n    builder.dispatch(solver.step)', '''
def append_step(solver, builder):
    for kernel in solver.operations:
        builder.dispatch(kernel)
''')
    package = _source_package(tmp_path, monkeypatch, source)
    before = ti.lang.impl.get_runtime().get_num_compiled_functions()
    with pytest.raises(ValueError, match='write inventory dispatch has no proven Kernel'):
        ti.aot.check_package(package)
    assert package.model.constructors == 0
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == before


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('change', ['mutable', 'rebound', 'non_field'])
def test_package_checkpoint_sequence_rejects_unproven_sources(tmp_path, monkeypatch, change):
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace('''def __init__(self, solver):
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference('solver', solver)
        sources = ti.aot.written_resources(solver, solver.record)''', '''def __init__(self, sources):
        scope = ti.experimental.ResourceScope(self)''')
    query = '[self.values]' if change == 'mutable' else '(7,)' if change == 'non_field' else '(self.values,)'
    source = source.replace('scope.checkpoint = Checkpoint(self)', 'scope.checkpoint = Checkpoint(' + query + ')')
    if change == 'rebound':
        source = source.replace('def __init__(self, sources):', 'def __init__(self, sources):\n        sources = (7,)')
    package = _source_package(tmp_path, monkeypatch, source)
    before = ti.lang.impl.get_runtime().get_num_compiled_functions()
    with pytest.raises(ValueError):
        ti.aot.check_package(package)
    assert package.model.constructors == 0
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == before


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
@pytest.mark.parametrize('present', [False, True])
@pytest.mark.parametrize('form', ['branch', 'conditional_kernel'])
def test_package_write_inventory_optional_host_input(tmp_path, monkeypatch, present, form):
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace('''def append_step(solver, builder):
    builder.dispatch(solver.step)''', '''def append_step(solver, builder, extra=None):
    if solver.n > 0 and extra is not None:
        builder.dispatch(solver.write_optional, template_args={'extra': extra})
    builder.dispatch(solver.step)''')
    if form == 'conditional_kernel':
        source = source.replace('''def append_step(solver, builder, extra=None):
    if solver.n > 0 and extra is not None:
        builder.dispatch(solver.write_optional, template_args={'extra': extra})
    builder.dispatch(solver.step)''', '''def dispatch(builder, kernel, extra=None):
    if extra is None:
        builder.dispatch(kernel)
    else:
        builder.dispatch(kernel, template_args={'extra': extra})

def append_step(solver, builder, extra=None):
    args = () if extra is None else (extra,)
    dispatch(builder, solver.step if extra is None else solver.write_optional, *args)
    if extra is not None:
        builder.dispatch(solver.step)''')
    source = source.replace('    def record_unrelated(self, builder):\n        builder.dispatch(self.unrelated)', '''    @ti.kernel
    def write_optional(self, extra: ti.template()):
        for i in extra:
            extra[i] += 2
    def record_unrelated(self, builder):
        append_step(self, builder, self.unused)''')
    if present:
        source = source.replace('append_step(self, builder)\n', 'append_step(self, builder, self.unused)\n')
    source += '''
    def update_optional(self):
        self.write_optional(self.unused)
    def graph(self):
        builder = ti.graph.GraphBuilder()
        self.record(builder)
        return builder.compile()
'''
    package = _source_package(tmp_path, monkeypatch, source)
    before = ti.lang.impl.get_runtime().get_num_compiled_functions()
    assert ti.aot.check_package(package)['declaration_check'] == 'passed'
    assert package.model.constructors == 0
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == before
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        model = code.host.Model(7)
        assert len(model.checkpoint.copies) == (2 if present else 1)
        graph = model.graph()
        graph.run({})
        for backup in model.checkpoint.copies:
            backup.save()
        graph.run({})
        for backup in model.checkpoint.copies:
            backup.restore()
        np.testing.assert_array_equal(model.values.to_numpy(), np.ones(7))
        np.testing.assert_array_equal(model.unused.to_numpy(), np.full(7, 2 if present else 0))


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('lookup', ['literal', 'static_names', 'static_indices'])
def test_package_write_inventory_tracks_named_field_reads(tmp_path, monkeypatch, lookup):
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace('''def append_step(solver, builder):
    builder.dispatch(solver.step)''', '''def append_step(solver, builder):
    if getattr(solver, '_host_enabled', True):
        builder.dispatch(solver.step)''')
    if lookup != 'literal':
        loop = "for name in ti.static(NAMES):" if lookup == 'static_names' else "for index in ti.static(range(len(NAMES))):"
        name = "'val' + name" if lookup == 'static_names' else 'NAMES[index]'
        source = source.replace('    @ti.kernel\n    def step(self):\n        for i in self.values:\n            self.update(i)', f'''    @ti.kernel
    def step(self):
        {loop}
            for i in getattr(self, {name}):
                getattr(self, {name})[i] += 1''')
        source = 'from typing import Final\nNAMES: Final = ' + repr(('ues',) if lookup == 'static_names' else ('values',)) + '\n' + source
        assert loop in source
    package = _source_package(tmp_path, monkeypatch, source)
    before = ti.lang.impl.get_runtime().get_num_compiled_functions()
    assert ti.aot.check_package(package)['declaration_check'] == 'passed'
    assert package.model.constructors == 0
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == before
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        model = code.host.Model(7)
        copy, = model.checkpoint.copies
        assert copy.source is model.values
        model.step()
        copy.save()
        model.step()
        copy.restore()
        np.testing.assert_array_equal(model.values.to_numpy(), np.ones(7))


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('unknown', [False, True])
def test_package_write_inventory_tracks_nested_graphs(tmp_path, monkeypatch, unknown):
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace('''    def record(self, builder):
        append_step(self, builder)''', '''    @staticmethod
    def record_into(solver, builder):
        region = builder.create_sequential(private_scope=True)
        region.private_scalar('cap', ti.i32, 3)
        region.private_ndarray('scratch', ti.i32, (2,))
        region.dispatch(solver.step)
        builder.append(region)
    def record(self, builder):
        self.record_into(self, builder)''')
    if unknown:
        source = source.replace('builder.append(region)', 'builder.append(solver.unknown_graph)')
    package = _source_package(tmp_path, monkeypatch, source)
    if unknown:
        with pytest.raises(ValueError, match='proven source|inventory dispatch'):
            ti.aot.check_package(package)
        return
    assert ti.aot.check_package(package)['declaration_check'] == 'passed'
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        model = code.host.Model(9)
        copy, = model.checkpoint.copies
        assert copy.source is model.values
        model.step()
        copy.save()
        model.step()
        copy.restore()
        np.testing.assert_array_equal(model.values.to_numpy(), np.ones(9))


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('rebound', [False, True])
def test_package_write_inventory_does_not_assume_unknown_input_absent(tmp_path, monkeypatch, rebound):
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace('''def append_step(solver, builder):
    builder.dispatch(solver.step)''', '''def append_step(solver, builder, extra=None):
    if extra is not None:
        builder.dispatch(solver.write_optional, template_args={'extra': extra})
    builder.dispatch(solver.step)''')
    source = source.replace('    def record_unrelated(self, builder):', '''    @ti.kernel
    def write_optional(self, extra: ti.template()):
        for i in extra:
            extra[i] += 2
    def record_unrelated(self, builder):''')
    if rebound:
        source = source.replace('def append_step(solver, builder, extra=None):',
                                'def append_step(solver, builder, extra=None):\n    extra = solver.unknown')
    else:
        source = source.replace('append_step(self, builder)\n', 'append_step(self, builder, self.unknown)\n')
    package = _source_package(tmp_path, monkeypatch, source)
    before = ti.lang.impl.get_runtime().get_num_compiled_functions()
    with pytest.raises(ValueError, match='unproven template inputs: extra'):
        ti.aot.check_package(package)
    assert package.model.constructors == 0
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == before


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_write_inventory_keeps_nested_and_conditional_resources(tmp_path, monkeypatch):
    state = '''
@ti.data_oriented
class State:
    def __init__(self, n):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.backup = scope.field(ti.i32, shape=self.n)
    @ti.kernel
    def update(self):
        for i in self.backup:
            self.backup[i] += 3
'''
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace('@ti.data_oriented\nclass Model:', state + '\n@ti.data_oriented\nclass Model:')
    source = source.replace('        scope.checkpoint = Checkpoint(self)',
                            '        scope.state = State(n)\n        scope.checkpoint = Checkpoint(self)')
    source = source.replace('        append_step(self, builder)',
                            '        append_step(self, builder)\n        if self.n > 6:\n            builder.dispatch(self.state.update)')
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert len(manifest['input_families']['definition_fixture.model.Copy']) == 2
    assert package.model.constructors == 0
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        a, b = code.host.Model(5), code.host.Model(17)
        assert len(a.checkpoint.copies) == 1
        assert len(b.checkpoint.copies) == 2
        for model, n in ((a, 5), (b, 17)):
            model.step()
            model.state.update()
            for backup in model.checkpoint.copies:
                backup.save()
            model.step()
            model.state.update()
            for backup in model.checkpoint.copies:
                backup.restore()
            np.testing.assert_array_equal(model.values.to_numpy(), np.ones(n))
            # A name such as "backup" does not exempt a used nested allocation.
            np.testing.assert_array_equal(model.state.backup.to_numpy(), np.full(n, 6 if n == 5 else 3))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_write_inventory_retains_sequence_storage_choices(tmp_path, monkeypatch):
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace(
        "@ti.data_oriented\nclass Model:\n    def __init__(self, n):", """@ti.data_oriented
class Step:
    def __init__(self, owns, source=None):
        self.owns = owns
        scope = ti.experimental.ResourceScope(self)
        scope.static("owns", choices=(False, True))
        scope.shared = scope.field(ti.i32, shape=1)
        scope.other_type = scope.field(ti.f32, shape=1)
        scope.other_rank = scope.field(ti.i32, shape=())
        if self.owns:
            scope.state = scope.field(ti.i32, shape=1)
        else:
            scope.borrow("state", source, source_scope=True, dtype=ti.i32, shape=(1,))
    @ti.kernel
    def advance(self):
        self.state[0] += 2

@ti.data_oriented
class Model:
    steps: tuple[Step, ...]
    def __init__(self, n, steps):"""
    ).replace("        scope.checkpoint = Checkpoint(self)", """        self.steps = tuple(steps)
        scope.owner_sequence("steps", self.steps)
        scope.checkpoint = Checkpoint(self)""").replace("        append_step(self, builder)", """        append_step(self, builder)
        for step in self.steps:
            builder.dispatch(step.advance)""")
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import Model, Step\n")
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    # The numerical port can name private storage or another element's
    # matching allocation. Neither incompatible sibling can supply it.
    assert len(manifest["input_families"]["definition_fixture.model.Copy"]) == 3
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        owned = code.host.Step(True)
        alias = code.host.Step(False, owned.shared)
        model = code.host.Model(5, [owned, alias])
        copies = model.checkpoint.copies
        assert {id(c.source) for c in copies} == {id(model.values), id(owned.state), id(owned.shared)}
        for c in copies:
            c.save()
        for step in model.steps:
            step.advance()
        assert owned.state[0] == owned.shared[0] == 2
        for c in copies:
            c.restore()
        assert owned.state[0] == owned.shared[0] == 0


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize("escape", ["none", "mapping", "other_read", "last", "parent"])
def test_package_write_inventory_direct_sequence_preserves_children(tmp_path, monkeypatch, escape):
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace(
        """@ti.data_oriented
class Model:
    def __init__(self, n):""", """@ti.data_oriented
class Step:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.state = scope.field(ti.i32, shape=())
        scope.spare = scope.field(ti.f32, shape=())
    @ti.kernel
    def advance(self):
        self.state[None] += 2

@ti.data_oriented
class Model:
    steps: tuple[Step, ...]
    def __init__(self, n, steps):"""
    ).replace("        scope.checkpoint = Checkpoint(self)", """        self.steps = tuple(steps)
        scope.owner_sequence("steps", self.steps)
        scope.checkpoint = Checkpoint(self)""").replace("        append_step(self, builder)", """        append_step(self, builder)
        for step in self.steps:
            builder.dispatch(step.advance)""")
    if escape == "mapping":
        source = source.replace(
            "def append_step(solver, builder):",
            "def forward(builder, kernel, inputs):\n    builder.dispatch(kernel, template_args=inputs)\n"
            "def append_step(solver, builder):",
        ).replace(
            "    def record(self, builder):",
            "    @ti.kernel\n    def advance_step(self, item: ti.template()):\n        item.state[None] += 2\n"
            "    def record(self, builder: ti.graph.GraphBuilder):",
        ).replace("builder.dispatch(step.advance)", "forward(builder, self.advance_step, {'self': self, 'item': step})")
    elif escape == "other_read":
        source = source.replace("builder.dispatch(step.advance)", "builder.dispatch(step.advance)\n            id(step)")
    elif escape == "last":
        source = source.replace("builder.dispatch(step.advance)", "builder.dispatch(step.advance)\n        if self.n > 6:\n            id(step)")
    elif escape == "parent":
        source = source.replace("        append_step(self, builder)", "        vars(self)\n        append_step(self, builder)")
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import Model, Step\n")
    if escape == "parent":
        with pytest.raises(ValueError, match="proven source"):
            ti.aot.check_package(package)
        return
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert package.model.constructors == 0
    expected = 3 if escape in ("other_read", "last") else 2
    assert len(manifest["input_families"]["definition_fixture.model.Copy"]) == expected
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for count in (0, 2):
            steps = [code.host.Step() for _ in range(count)]
            model = code.host.Model(5, steps)
            copies = model.checkpoint.copies
            assert {id(c.source) for c in copies} == {id(model.values), *(id(s.state) for s in steps)}
            for c in copies:
                c.save()
            for s in steps:
                if escape == "mapping":
                    model.advance_step(s)
                else:
                    s.advance()
                assert s.state[None] == 2
            for c in copies:
                c.restore()
            assert all(s.state[None] == 0 for s in steps)


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('body', ['vars(self)\n        append_step(self, builder)',
                                  'builder.dispatch(self.checkpoint.copies[0].save)'])
def test_package_write_inventory_does_not_drop_opaque_or_recursive_sources(tmp_path, monkeypatch, body):
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace('        append_step(self, builder)', '        ' + body)
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match='proven source|inventory dispatch'):
        ti.aot.check_package(package)
    assert package.model.constructors == 0
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == 0
