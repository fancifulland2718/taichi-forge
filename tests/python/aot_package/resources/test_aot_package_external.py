"""External dtype and conditional resource ports."""

import json
import sys
import textwrap

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _run_package_probe, _source_package

EXTERNAL_DTYPE_CHOICE_SOURCE = '''
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, integer: bool, batched: bool):
        self.n, self.integer, self.batched = n, integer, batched
        scope = ti.experimental.ResourceScope(self)
        scope.static('integer', choices=(False, True))
        scope.static('batched', choices=(False, True))
        scope.out = scope.field(ti.f32, shape=scope.dim('n'))
    def prepare(self, values):
        scope = ti.experimental.ResourceScope(self)
        shape = (2, scope.dim('n')) if self.batched else (scope.dim('n'),)
        element = ti.f32 if not self.integer else ti.i32
        scope.borrow('values', values, external=True, dtype=element, shape=shape)
    @ti.kernel
    def update(self, gain: ti.f32):
        for i in range(self.n):
            if ti.static(self.batched):
                self.out[i] = gain * self.values[1, i]
            else:
                self.out[i] = gain * self.values[i]
'''


@pytest.mark.parametrize('optional', [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_external_dtype_choice_preserves_layout_and_live_data(tmp_path, monkeypatch, optional):
    source = EXTERNAL_DTYPE_CHOICE_SOURCE
    if optional:
        source = source.replace('dtype=element, shape=shape)', 'dtype=element, shape=shape, optional=True)')
    package = _source_package(tmp_path, monkeypatch, source)
    options = {'artifact_format': 'bc-library'} if ti.cfg.arch == ti.cuda else {}
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', **options)
    assert manifest['version'] == 89
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        owners = []
        for n, integer, batched in ((5, False, False), (7, True, False), (9, False, True), (11, True, True)):
            shape = (2, n) if batched else (n,)
            data = np.arange(np.prod(shape), dtype=np.int32 if integer else np.float32).reshape(shape)
            jit_values = ti.field(ti.i32 if integer else ti.f32, shape=shape)
            jit_values.from_numpy(data)
            normal = package.model.Model(n, integer, batched)
            normal.prepare(jit_values)
            normal.update(2)
            expected = normal.out.to_numpy()
            owner = code.host.Model(n, integer, batched)
            values = runtime.ndarray('i32' if integer else 'f32', shape)
            values.from_numpy(data)
            owner.prepare(values)
            owner.update(2)
            np.testing.assert_array_equal(owner.out.to_numpy(), expected)
            wrong = runtime.ndarray('f32' if integer else 'i32', shape)
            try:
                with pytest.raises(ValueError, match='dtype|element'):
                    owner.prepare(wrong)
            finally:
                wrong.close()
            assert owner.values is values
            if optional:
                owner.prepare(None)
                with pytest.raises(ValueError, match='presence'):
                    owner.update(2)
                owner.prepare(values)
            values.from_numpy(data + 3)
            owner.update(2)
            np.testing.assert_array_equal(owner.out.to_numpy(), expected + 6)
            owners.append((owner, expected + 6))
        for owner, expected in owners:
            np.testing.assert_array_equal(owner.out.to_numpy(), expected)
    probe = tmp_path / 'consume_external_dtypes.py'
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
            for integer in (False, True):
                owner = code.host.Model(13, integer, True)
                values = runtime.ndarray('i32' if integer else 'f32', (2, 13))
                data = np.arange(26, dtype=np.int32 if integer else np.float32).reshape(2, 13)
                values.from_numpy(data)
                owner.prepare(values)
                owner.update(3)
                np.testing.assert_array_equal(owner.out.to_numpy(), data[1] * 3)
        print('EXTERNAL_DTYPES_SOURCE_FREE_OK')
    '''), encoding='utf8')
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        ti.cfg.arch.name,
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'EXTERNAL_DTYPES_SOURCE_FREE_OK' in result.stdout
    manifest_path = tmp_path / 'sdk' / 'package.json'
    stored = json.loads(manifest_path.read_text())
    stored['version'] = 88
    manifest_path.write_text(json.dumps(stored))
    with Runtime(manifest['target']) as runtime:
        with pytest.raises(ValueError, match='External dtype selection.*89'):
            load_package(runtime, tmp_path / 'sdk')


@pytest.mark.parametrize('tensor', ['vector', 'matrix'])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_external_tensor_dtype_choice_keeps_shape_and_live_data(tmp_path, monkeypatch, tensor):
    # A preparation-time dtype is legal under the same predicate as its port.
    source = '''
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, batched: bool):
        self.n, self.batched, self.enabled = n, batched, True
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        scope.static('batched', choices=(False, True))
        scope.out = scope.field(ti.types.vector(3, ti.f32), shape=scope.dim('n'))
    def prepare(self, values):
        scope = ti.experimental.ResourceScope(self)
        if self.enabled:
            self.wide = values.dtype == ti.f64
            scope.static('wide', choices=(False, True))
            shape = (2, scope.dim('n')) if self.batched else (scope.dim('n'),)
            element = ti.types.vector(3, ti.f64) if self.wide else ti.types.vector(3, ti.f32)
            scope.borrow('values', values, external=True, dtype=element, shape=shape)
    @ti.kernel
    def update(self, gain: ti.f32):
        if ti.static(self.enabled):
            for i in range(self.n):
                if ti.static(self.batched):
                    self.out[i] = gain * self.values[1, i]
                else:
                    self.out[i] = gain * self.values[i]
'''
    factory = 'ti.types.vector(3, {})' if tensor == 'vector' else 'ti.types.matrix(2, 3, {})'
    for dtype in ('ti.f32', 'ti.f64'):
        source = source.replace('ti.types.vector(3, ' + dtype + ')', factory.format(dtype))
    package = _source_package(tmp_path, monkeypatch, source)
    shape = (3,) if tensor == 'vector' else (2, 3)
    references = []
    for n, dtype, batched in ((5, ti.f32, False), (7, ti.f64, True)):
        extent = (2, n) if batched else (n,)
        data = np.arange(np.prod((*extent, *shape)), dtype=np.float64 if dtype == ti.f64 else np.float32).reshape((*extent, *shape))
        field = ti.Vector.field(3, dtype, extent) if tensor == 'vector' else ti.Matrix.field(2, 3, dtype, extent)
        field.from_numpy(data)
        model = package.model.Model(n, batched)
        model.prepare(field)
        model.update(2)
        references.append((n, batched, data, model.out.to_numpy()))
    output = tmp_path / 'sdk'
    options = {'artifact_format': 'bc-library'} if ti.cfg.arch == ti.cuda else {}
    ti.aot.export_package(package, output, **options)
    with Runtime(ti.cfg.arch.name) as runtime, load_package(runtime, output) as code:
        for n, batched, data, expected in references:
            model = code.host.Model(n, batched)
            values = runtime.ndarray('f64' if batched else 'f32', data.shape[:-len(shape)], element_shape=shape)
            values.from_numpy(data)
            model.prepare(values)
            model.update(2)
            np.testing.assert_array_equal(model.out.to_numpy(), expected)
            values.from_numpy(data + 3)
            model.update(2)
            np.testing.assert_array_equal(model.out.to_numpy(), expected + 6)


@pytest.mark.parametrize('change', ['kernel_only', 'model_condition', 'vector_branch', 'tensor_shape'])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_external_dtype_rejects_unproved_choice(tmp_path, monkeypatch, change):
    source = EXTERNAL_DTYPE_CHOICE_SOURCE
    if change == 'kernel_only':
        source = source.replace("scope.static('integer', choices=(False, True))",
                                "scope.static('integer', choices=(False, True), kernel_only=True)")
    elif change == 'model_condition':
        source = source.replace('if not self.integer else', 'if self.n > 4 else')
    elif change == 'vector_branch':
        source = source.replace('else ti.i32', 'else ti.types.vector(3, ti.i32)')
    else:
        source = source.replace('ti.f32 if not self.integer else ti.i32',
                                'ti.types.vector(3, ti.f32) if not self.integer else ti.types.vector(4, ti.f64)')
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match='Field dtype (selection|choices)'):
        ti.aot.export_package(package, tmp_path / 'sdk')


@pytest.mark.parametrize("side_effect", [False, True])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_forwarded_layout_requires_static_guard_and_dimension_branches(tmp_path, monkeypatch, side_effect):
    source = """
        import taichi_forge as ti
        def declare(scope, owner, data):
            shape = (scope.dim('rows'), 2) if owner.batched else (2,)
            scope.borrow('data', data, external=True, dtype=ti.i32, shape=shape)
        @ti.data_oriented
        class Model:
            def __init__(self, data, batched: bool):
                self.batched = batched
                self.rows = 2
                scope = ti.experimental.ResourceScope(self)
                declare(scope, self, data)
    """
    reason = "Field shape selection requires a declared boolean static"
    if side_effect:
        source = source.replace("scope.dim('rows')", "scope.value('rows', ti.i32)")
        reason = "conditional layouts may only call dimension operations"
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match=reason):
        ti.aot.check_package(package)


@pytest.mark.parametrize("forwarded", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_external_shape_choice_preserves_rank_and_live_data(tmp_path, monkeypatch, forwarded):
    source = '''
import taichi_forge as ti
@ti.data_oriented
class Reader:
    def __init__(self, n: int, rows: int, batched: bool):
        self.n, self.rows, self.batched = n, rows, batched
        scope = ti.experimental.ResourceScope(self)
        scope.static('batched', choices=(False, True))
        scope.dim('rows')
        scope.out = scope.vector_field(3, ti.f32, shape=scope.dim('n'))
    def prepare(self, values):
        scope = ti.experimental.ResourceScope(self)
        shape = (scope.dim('rows'), scope.dim('n')) if self.batched else (scope.dim('n'),)
        scope.borrow('values', values, external=True, dtype=ti.types.vector(3, ti.f32), shape=shape)
    @ti.kernel
    def update(self, gain: ti.f32):
        for i in range(self.n):
            if ti.static(self.batched):
                self.out[i] = gain * self.values[self.rows - 1, i]
            else:
                self.out[i] = gain * self.values[i]
    def graph(self):
        b = ti.graph.GraphBuilder()
        b.dispatch(self.update, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32))
        return b.compile()
@ti.data_oriented
class Model:
    def __init__(self, n: int, rows: int, batched: bool):
        scope = ti.experimental.ResourceScope(self)
        scope.reader = Reader(n, rows, batched)
    @ti.kernel
    def update(self, gain: ti.f32):
        for i in range(self.reader.n):
            if ti.static(self.reader.batched):
                self.reader.out[i] = gain * self.reader.values[self.reader.rows - 1, i]
            else:
                self.reader.out[i] = gain * self.reader.values[i]
'''
    if forwarded:
        start = source.index("        shape =")
        end = source.index("    @ti.kernel", start)
        helper = textwrap.dedent(source[start:end]).replace("self.batched", "owner.batched")
        source = (source[:start] + "        declare_values(scope, self, values)\n" + source[end:]
                  + "\ndef declare_values(scope, owner, values):\n" + textwrap.indent(helper, "    "))
    package = _source_package(tmp_path, monkeypatch, source)
    options = {'artifact_format': 'bc-library'} if ti.cfg.arch == ti.cuda else {}
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', **options)
    assert manifest['version'] == 88
    original = package.model
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        owners = []
        for n, rows, batched in ((5, 2, False), (7, 3, True)):
            shape = (rows, n) if batched else (n,)
            initial = np.arange(np.prod(shape) * 3, dtype=np.float32).reshape(*shape, 3)
            jit_values = ti.Vector.field(3, ti.f32, shape=shape)
            jit_values.from_numpy(initial)
            normal = original.Model(n, rows, batched)
            normal.reader.prepare(jit_values)
            normal.update(2)
            expected = normal.reader.out.to_numpy()
            owner = code.host.Model(n, rows, batched)
            values = runtime.ndarray('f32', shape, element_shape=(3,))
            values.from_numpy(initial)
            owner.reader.prepare(values)
            owner.update(2)
            np.testing.assert_array_equal(owner.reader.out.to_numpy(), expected)
            old = owner.reader.graph().bind({'gain': 2})
            replacement = runtime.ndarray('f32', shape, element_shape=(3,))
            replacement.from_numpy(initial + 10)
            owner.reader.prepare(replacement)
            wrong = runtime.ndarray('f32', (n + 1,), element_shape=(3,))
            try:
                with pytest.raises(ValueError, match='shape'):
                    owner.reader.prepare(wrong)
            finally:
                wrong.close()
            assert owner.reader.values is replacement
            values.from_numpy(initial + 3)
            old.run()
            np.testing.assert_array_equal(owner.reader.out.to_numpy(), expected + 6)
            owner.update(-1)
            final = -(initial[-1] if batched else initial) - 10
            np.testing.assert_array_equal(owner.reader.out.to_numpy(), final)
            owners.append((owner, final))
        for owner, expected in owners:
            np.testing.assert_array_equal(owner.reader.out.to_numpy(), expected)
    probe = tmp_path / 'consume_external_shapes.py'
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
            for n, batched in ((13, True), (9, False)):
                owner = code.host.Model(n, 2, batched)
                shape = (2, n) if batched else (n,)
                data = np.arange(np.prod(shape)*3, dtype=np.float32).reshape(*shape, 3)
                values = runtime.ndarray('f32', shape, element_shape=(3,))
                values.from_numpy(data)
                owner.reader.prepare(values)
                owner.update(3)
                np.testing.assert_array_equal(owner.reader.out.to_numpy(), 3*(data[-1] if batched else data))
        print('EXTERNAL_SHAPES_SOURCE_FREE_OK')
    '''), encoding='utf8')
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        ti.cfg.arch.name,
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'EXTERNAL_SHAPES_SOURCE_FREE_OK' in result.stdout
    manifest_path = tmp_path / 'sdk' / 'package.json'
    stored = json.loads(manifest_path.read_text())
    stored['version'] = 87
    manifest_path.write_text(json.dumps(stored))
    with Runtime(manifest['target']) as runtime:
        with pytest.raises(ValueError, match='version 88'):
            load_package(runtime, tmp_path / 'sdk')


CONDITIONAL_EXTERNAL_RECORD_SOURCE = '''
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool, packet):
        self.n, self.enabled = n, enabled
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        scope.out = scope.field(ti.f32, shape=scope.dim('n'), initialization='zero')
        record = scope.record('packet', packet)
        if self.enabled:
            record.derived_dim('n', record.parent_dim('n'))
            record.static('batched', choices=(False, True))
            shape = (record.dim('rows'), record.dim('n')) if record.batched else (record.dim('n'),)
            record.borrow('values', packet.values, external=True, dtype=ti.f32, shape=shape)
    @ti.kernel
    def update(self, gain: ti.f32):
        for i in range(self.n):
            if ti.static(self.enabled):
                if ti.static(self.packet.batched):
                    self.out[i] = gain * self.packet.values[self.packet.rows - 1, i]
                else:
                    self.out[i] = gain * self.packet.values[i]
            else:
                self.out[i] = -7
    def graph(self):
        b = ti.graph.GraphBuilder()
        b.dispatch(self.update, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32))
        return b.compile()
'''


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_conditional_external_record_preserves_layout_and_absence(tmp_path, monkeypatch):
    from types import SimpleNamespace
    package = _source_package(tmp_path, monkeypatch, CONDITIONAL_EXTERNAL_RECORD_SOURCE)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert manifest['version'] == 90
    values = ti.field(ti.f32, shape=(2, 5))
    values.from_numpy(np.arange(10, dtype=np.float32).reshape(2, 5))
    original = package.Model(5, True, SimpleNamespace(n=5, rows=2, batched=True, values=values))
    original.update(3)
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        disabled = code.host.Model(5, False, SimpleNamespace())
        disabled.update(1)
        np.testing.assert_array_equal(disabled.out.to_numpy(), -7)
        arrays = []
        for n, batched in ((5, True), (11, False)):
            shape = (2, n) if batched else (n,)
            array = runtime.ndarray('f32', shape)
            arrays.append(array)
            data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
            array.from_numpy(data)
            packet = SimpleNamespace(n=n, rows=2, batched=batched, values=array)
            model = code.host.Model(n, True, packet)
            assert model.packet is packet and model.packet.values is array
            saved = model.graph().bind({'gain': 3})
            saved.run()
            np.testing.assert_array_equal(model.out.to_numpy(), 3 * (data[-1] if batched else data))
            if batched:
                np.testing.assert_array_equal(model.out.to_numpy(), original.out.to_numpy())
            array.from_numpy(data + 13)
            saved.run()
            np.testing.assert_array_equal(model.out.to_numpy(), 3 * ((data[-1] if batched else data) + 13))
            saved.close()
            with pytest.raises(ValueError, match='[Dd]imension|[Dd]erived|shape'):
                code.host.Model(n + 1, True, packet)
        disabled.update(1)
        np.testing.assert_array_equal(disabled.out.to_numpy(), -7)
    probe = tmp_path / 'consume_conditional_record.py'
    probe.write_text('''
import importlib.abc, sys
from types import SimpleNamespace
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
class NoSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise ImportError(fullname)
sys.meta_path.insert(0, NoSource())
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    absent = code.host.Model(3, False, SimpleNamespace())
    absent.update(2)
    np.testing.assert_array_equal(absent.out.to_numpy(), -7)
    for batched in (False, True):
        shape = (2, 3) if batched else (3,)
        array = runtime.ndarray('f32', shape)
        data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        array.from_numpy(data)
        model = code.host.Model(3, True, SimpleNamespace(n=3, rows=2, batched=batched, values=array))
        model.update(4)
        np.testing.assert_array_equal(model.out.to_numpy(), 4 * (data[-1] if batched else data))
        array.close()
print('CONDITIONAL_RECORD_SOURCE_FREE_OK')
''', encoding='utf8')
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        cwd=tmp_path,
        env=_package_runtime_env(resolve=False, no_bytecode=True),
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'CONDITIONAL_RECORD_SOURCE_FREE_OK' in result.stdout
    manifest_path = tmp_path / 'sdk' / 'package.json'
    stored = json.loads(manifest_path.read_text())
    stored['version'] = 89
    manifest_path.write_text(json.dumps(stored))
    with Runtime(manifest['target']) as runtime:
        with pytest.raises(ValueError, match='Conditional external inputs.*90'):
            load_package(runtime, tmp_path / 'sdk')


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('case', ['unknown_guard', 'unknown_layout', 'escaped_shape', 'escaped_record'])
def test_package_conditional_external_record_requires_declared_branch(tmp_path, monkeypatch, case):
    source = CONDITIONAL_EXTERNAL_RECORD_SOURCE
    if case == 'unknown_guard':
        source = source.replace("        scope.static('enabled', choices=(False, True))\n", '')
    elif case == 'unknown_layout':
        source = source.replace("if record.batched else", "if record.unregistered else")
    elif case == 'escaped_record':
        # A proven layout selector cannot authorize another use of the same scope.
        source = source.replace("            record.borrow(", "            self.leak = record\n            record.borrow(")
    else:
        source = source.replace("            record.borrow('values'", "        record.borrow('values'")
    package = _source_package(tmp_path, monkeypatch, source)
    diagnostic = 'ResourceScope use' if case == 'escaped_record' else 'declared boolean|declaration branch'
    with pytest.raises(ValueError, match=diagnostic):
        ti.aot.check_package(package)
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == 0


@pytest.mark.parametrize("tensor", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_typed_external_borrow_uses_caller_storage_contract(tmp_path, monkeypatch, tensor):
    source = """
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
            self.values[i] += gain * (i + 1)
    def graph(self):
        b = ti.graph.GraphBuilder()
        b.dispatch(self.update, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32))
        return b.compile()
"""
    if tensor:
        source = source.replace("dtype=ti.f32", "dtype=ti.types.vector(2, ti.f32)")
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    caller = ti.Vector.field(2, ti.f32, shape=7) if tensor else ti.field(ti.f32, shape=7)
    caller.fill(2)
    original = package.Model(7)
    original.prepare(caller)
    original.update(3)
    expected = caller.to_numpy()
    assert manifest["version"] == 59
    assert manifest["field_groups"] == {}
    assert len([entry for entry in manifest["entries"].values() if entry["definition"].endswith(".update")]) == 1
    del original, package
    for name in tuple(sys.modules):
        if name == "definition_fixture" or name.startswith("definition_fixture."):
            monkeypatch.delitem(sys.modules, name)
    (tmp_path / "definition_fixture").rename(tmp_path / "producer_sources")
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / "sdk") as code:
        owner = code.host.Model(7)
        with pytest.raises(ValueError, match="imported"):
            owner.prepare(caller)
        first = runtime.import_dense_view(ti.experimental.ndarray_view(caller))
        owner.prepare(first)
        old_call = owner.graph().bind({"gain": 2})
        builder = ti.FieldsBuilder()
        values = ti.Vector.field(2, ti.f32) if tensor else ti.field(ti.f32)
        unused = ti.field(ti.i32)
        builder.dense(ti.i, 7).place(unused, values)
        tree = builder.finalize()
        values.fill(10)
        second = runtime.import_dense_view(ti.experimental.ndarray_view(values))
        owner.prepare(second)
        new_call = owner.graph().bind({"gain": -1})
        wrong_dtype = runtime.ndarray("i32", (7,), element_shape=(2,) if tensor else ())
        with pytest.raises(ValueError, match="dtype"):
            owner.prepare(wrong_dtype)
        assert owner.values is second
        wrong_dtype.close()
        old_call.run()
        new_call.run()
        runtime.wait()
        offsets = np.arange(7)[:, None].repeat(2, axis=1) + 1 if tensor else np.arange(7) + 1
        np.testing.assert_array_equal(caller.to_numpy(), expected + 2 * offsets)
        np.testing.assert_array_equal(values.to_numpy(), 10 - offsets)
        other = runtime.ndarray("f32", (19,), element_shape=(2,) if tensor else ())
        with pytest.raises(ValueError, match="shape"):
            owner.prepare(other)
        assert owner.values is second
        owner.n = 19
        with pytest.raises(ValueError, match="shape"):
            owner.update(1)
        other.from_numpy(np.zeros((19, 2) if tensor else (19,), dtype=np.float32))
        owner.prepare(other)
        owner.update(4)
        offsets19 = np.arange(19)[:, None].repeat(2, axis=1) + 1 if tensor else np.arange(19) + 1
        np.testing.assert_array_equal(other.to_numpy(), 4 * offsets19)
        owner.n = 7
        tree.destroy()
        with pytest.raises((ValueError, RuntimeError), match="retir|destroy|invalid|closed|released"):
            new_call.run()
        old_call.close()
        new_call.close()
        first.close()
        second.close()
        other.close()


@pytest.mark.parametrize(
    "change, diagnostic",
    [
        (("external=True", "external=False"), "external=True"),
        (("scope.dim('n')", "unknown_shape()"), "dimension|shape|expression"),
        (("dtype=ti.f32", "dtype=ti.types.struct(x=ti.f32)"), "scalar/vector/matrix"),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_typed_external_borrow_rejects_ambiguous_contracts(tmp_path, monkeypatch, change, diagnostic):
    source = """
import taichi_forge as ti
class Model:
    def __init__(self, n: int, values):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.borrow('values', values, external=True, dtype=ti.f32, shape=scope.dim('n'))
    @ti.kernel
    def update(self):
        for i in self.values:
            self.values[i] += 1
"""
    package = _source_package(tmp_path, monkeypatch, source.replace(*change))
    with pytest.raises((ValueError, TypeError), match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_nested_external_borrow_checks_child_dimensions(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
class Inputs:
    def __init__(self, n: int, values):
        self.n = n
        s = ti.experimental.ResourceScope(self)
        s.borrow('values', values, external=True, dtype=ti.f32, shape=s.dim('n'))
@ti.data_oriented
class Model:
    def __init__(self, n: int, values):
        s = ti.experimental.ResourceScope(self)
        s.inputs = Inputs(n, values)
    @ti.kernel
    def update(self):
        for i in self.inputs.values:
            self.inputs.values[i] += i
"""
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert not manifest["field_groups"]
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        values = runtime.ndarray("f32", (13,))
        values.from_numpy(np.zeros(13, dtype=np.float32))
        owner = code.host.Model(13, values)
        owner.update()
        np.testing.assert_array_equal(values.to_numpy(), np.arange(13))
        owner.inputs.n = 12
        with pytest.raises(ValueError, match="shape"):
            owner.update()
        values.close()


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_optional_external_ports_preserve_old_prepared_calls(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        self.values = None
        s = ti.experimental.ResourceScope(self)
        s.counter = s.field(ti.i32, shape=())
    def prepare(self, values):
        s = ti.experimental.ResourceScope(self)
        s.borrow('values', values, external=True, dtype=ti.f32, shape=s.dim('n'), optional=True)
    @ti.kernel
    def update(self):
        self.counter[None] += 1
        if ti.static(self.values is not None):
            for i in self.values:
                self.values[i] += i + 1
    def graph(self):
        b = ti.graph.GraphBuilder()
        b.dispatch(self.update)
        return b.compile()
    @ti.kernel
    def required(self):
        for i in self.values:
            self.values[i] += 100
"""
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 63
    assert not manifest["entry_families"]
    assert len([entry for entry in manifest["entries"].values() if entry["definition"].endswith(".update")]) == 1
    assert len([entry for entry in manifest["entries"].values() if entry["definition"].endswith(".required")]) == 1
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / "sdk") as code:
        caller = ti.field(ti.f32, shape=13)
        caller.fill(0)
        original = package.Model(13)
        original.prepare(None)
        original.update()
        assert original.counter[None] == 1
        original.prepare(caller)
        original.update()
        expected = caller.to_numpy()
        imported = runtime.import_dense_view(ti.experimental.ndarray_view(caller))
        owner = code.host.Model(13)
        owner.prepare(None)
        owner.update()
        with pytest.raises(ValueError, match="presence"):
            owner.required()
        owner.prepare(imported)
        previous = owner.graph().bind({})
        owner.prepare(None)
        owner.graph().run({})
        previous.run()
        runtime.wait()
        np.testing.assert_array_equal(caller.to_numpy(), expected + np.arange(13) + 1)
        assert int(owner.counter.to_numpy()) == 3
        owner.values = imported
        with pytest.raises(ValueError, match="presence"):
            owner.update()
        owner.prepare(imported)
        owner.update()
        np.testing.assert_array_equal(caller.to_numpy(), expected + 2 * (np.arange(13) + 1))
        previous.close()
        imported.close()


@pytest.mark.parametrize("function", ["func", "real_func", "library"])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_optional_arrays_share_code_and_check_branch_requirements(tmp_path, monkeypatch, function):
    if function == "library" and ti.cfg.arch not in (ti.x64, ti.cuda):
        pytest.skip("bc-library requires x64 or CUDA")
    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        self.a, self.b = None, None
        s = ti.experimental.ResourceScope(self)
        s.out = s.field(ti.f32, shape=s.dim('n'))
    def prepare(self, a, b):
        s = ti.experimental.ResourceScope(self)
        s.borrow('a', a, external=True, dtype=ti.f32, shape=s.dim('n'), optional=True)
        s.borrow('b', b, external=True, dtype=ti.f32, shape=s.dim('n'), optional=True)
    @ti.real_func
    def contribution(self, i: ti.i32) -> ti.f32:
        value = 0.
        if ti.static(self.a is not None):
            value += self.a[i]
        if ti.static(self.b is not None):
            value += 2 * self.b[i]
        return value
    @ti.kernel
    def step(self):
        for i in self.out:
            self.out[i] = self.contribution(i)
    @ti.kernel
    def dependency(self):
        for i in self.out:
            if ti.static(self.a is not None):
                self.out[i] = self.b[i]
            else:
                self.out[i] = -1
    @ti.kernel
    def both(self):
        for i in self.out:
            if ti.static(self.a is None or self.b is None):
                self.out[i] = -2
            else:
                self.out[i] = self.a[i] + self.b[i]
    @ti.kernel
    def required(self):
        for i in self.out:
            self.out[i] = self.contribution(i) + self.b[i]
    @ti.kernel
    def query(self):
        if ti.static(self.a is not None):
            self.out[0] = 1
        else:
            self.out[0] = 0
    @ti.kernel
    def reset_input(self):
        if ti.static(self.a is not None):
            self.a[0] = 1
    def reset_graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.reset_input)
        return builder.compile()
    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step)
        return builder.compile()
""".replace("@ti.real_func", "@ti." + ("func" if function == "library" else function))
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cfg.arch,
                                     artifact_format='bc-library' if function == 'library' else None)
    assert manifest["version"] == 63 and not manifest["entry_families"]
    for name in ("step", "dependency", "both", "required", "query"):
        assert (
            len([entry for entry in manifest["entries"].values() if entry["definition"].endswith(".Model." + name)])
            == 1
        )
    probe = tmp_path / "consume_optional_arrays.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc, sys, numpy as np
        class NoSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            for n in (3, 19):
                model = code.host.Model(n)
                a, b = runtime.ndarray('f32', n), runtime.ndarray('f32', n)
                av, bv = np.arange(n,dtype=np.float32), np.arange(n,dtype=np.float32) + 10
                a.write(av.tobytes()); b.write(bv.tobytes())
                for pa,pb in ((False,False),(True,False),(False,True),(True,True)):
                    model.prepare(a if pa else None, b if pb else None)
                    reset = model.reset_graph()
                    before = len(code._empty_inputs)
                    assert reset.written_resources() == ((a,) if pa else ())
                    assert len(code._empty_inputs) == before
                    reset.close()
                    model.step()
                    np.testing.assert_array_equal(model.out.to_numpy(), (av if pa else 0) + (2*bv if pb else 0))
                    model.both()
                    np.testing.assert_array_equal(model.out.to_numpy(), av+bv if pa and pb else -2)
                    before = model.out.to_numpy().copy()
                    if pa and not pb:
                        try: model.dependency()
                        except ValueError as error: assert 'presence' in str(error)
                        else: raise AssertionError('missing dependent input accepted')
                        np.testing.assert_array_equal(model.out.to_numpy(), before)
                    else:
                        model.dependency()
                        np.testing.assert_array_equal(model.out.to_numpy(), bv if pa else -1)
                    if not pb:
                        try: model.required()
                        except ValueError as error: assert 'presence' in str(error)
                        else: raise AssertionError('unguarded required input accepted')
                    model.query()
                    assert model.out.to_numpy()[0] == int(pa)
                model.prepare(a,b)
                graph = model.graph()
                with graph.bind({}) as previous:
                    graph.run({})
                    av = av + 1
                    a.write(av.tobytes())
                    graph.run({})
                    np.testing.assert_array_equal(model.out.to_numpy(), av+2*bv)
                    model.prepare(None,None)
                    graph.run({})
                    np.testing.assert_array_equal(model.out.to_numpy(), np.zeros_like(av))
                    previous.run()
                    np.testing.assert_array_equal(model.out.to_numpy(), av+2*bv)
                a.close(); b.close()
            assert len(code._empty_inputs) == 1
            assert next(iter(code._empty_inputs.values())).shape == (0,)
        print('OPTIONAL_ARRAY_BRANCHES_OK')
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
    assert "OPTIONAL_ARRAY_BRANCHES_OK" in result.stdout


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_optional_inputs_keep_nested_owners_and_typed_empty_descriptors(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        self.values, self.bias = None, None
        s = ti.experimental.ResourceScope(self)
        s.out = s.field(ti.types.vector(3, ti.f32), shape=s.dim('n'))
    def prepare(self, values, bias):
        s = ti.experimental.ResourceScope(self)
        s.borrow('values', values, external=True, dtype=ti.types.vector(3, ti.f32), shape=s.dim('n'), optional=True)
        s.borrow('bias', bias, external=True, dtype=ti.f32, shape=(), optional=True)
    @ti.func
    def value(self, i):
        value = ti.Vector.zero(ti.f32, 3)
        if ti.static(self.values is not None):
            value += self.values[i]
        if ti.static(self.bias is not None):
            value += self.bias[None]
        return value
    @ti.kernel
    def step(self):
        for i in self.out:
            self.out[i] = self.value(i)
@ti.data_oriented
class Holder:
    def __init__(self, n: int):
        s = ti.experimental.ResourceScope(self)
        s.worker = Model(n)
    @ti.kernel
    def step(self):
        for i in self.worker.out:
            self.worker.out[i] = self.worker.value(i)
"""
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cfg.arch)
    assert not manifest["entry_families"]
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        module = code.module("definition_fixture.model")
        for instance in (module.Model(3), module.Holder(19)):
            model = getattr(instance, "worker", instance)
            values = runtime.ndarray("f32", model.n, element_shape=(3,))
            bias = runtime.ndarray("f32", ())
            values.write(np.arange(model.n * 3, dtype=np.float32).tobytes())
            bias.write(np.array(5.0, np.float32).tobytes())
            for present in (False, True, False):
                model.prepare(values if present else None, bias if present else None)
                instance.step()
                np.testing.assert_array_equal(
                    model.out.to_numpy(), np.arange(model.n * 3).reshape(model.n, 3) + 5 if present else 0
                )
            values.close()
            bias.close()
        assert {(value.shape, value.element_shape, value._memory.size) for value in code._empty_inputs.values()} == {
            ((0,), (3,), 0),
            ((), (), 4),
        }


@pytest.mark.parametrize(
    "helper, padding",
    (
        (False, 0),
        (True, 2),
        pytest.param("record", 0, id="record_helper"),
        pytest.param("invalid_record", 0, id="invalid_record_helper"),
    ),
)
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_optional_record_borrows_caller_arrays(tmp_path, monkeypatch, helper, padding):
    source = """
from dataclasses import dataclass
import taichi_forge as ti
@dataclass(frozen=True)
class Packet:
    count: int
    offsets: object
    values: object
    gain: float = 2.0
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        self.packet = None
        s = ti.experimental.ResourceScope(self)
        s.counter = s.field(ti.i32, shape=())
    def prepare(self, packet):
        s = ti.experimental.ResourceScope(self)
        record = s.record('packet', packet, optional=True)
        if packet is not None:
            record.value('gain', ti.f32)
            record.borrow('offsets', packet.offsets, external=True, dtype=ti.i32, shape=record.dim('count') + 1)
            record.borrow('values', packet.values, external=True, dtype=ti.types.vector(3, ti.f32),
                          shape=record.parent_dim('n'))
            record.require_le('enough_offsets', record.parent_dim('n'), record.dim('count'), when='offsets')
    @ti.real_func
    def offset(self, i: ti.i32) -> ti.f32:
        return self.packet.offsets[i + 1] + self.packet.gain
    @ti.kernel
    def update(self):
        self.counter[None] += 1
        if ti.static(self.packet is not None):
            for i in range(self.packet.count):
                self.packet.values[i] += self.offset(i)
    def graph(self):
        b = ti.graph.GraphBuilder()
        b.dispatch(self.update)
        return b.compile()
"""
    if padding:
        source = source.replace(
            "record.parent_dim('n'), record.dim('count'), when", "record.parent_dim('n') + 2, record.dim('count'), when"
        )
        source = source.replace("range(self.packet.count)", "range(self.packet.count - 2)")
    if helper in ("record", "invalid_record"):
        start = source.index("        record = s.record")
        end = source.index("    @ti.real_func", start)
        body = textwrap.dedent(source[start:end])
        if helper == "invalid_record":
            body = body.replace("if packet is not None:", "if packet.gain is not None:")
        (tmp_path / "port_declarations.py").write_text(
            "import taichi_forge as ti\ndef declare_packet(s, packet):\n" + textwrap.indent(body, "    "),
            encoding="utf8",
        )
        monkeypatch.delitem(sys.modules, "port_declarations", raising=False)
        source = (
            "from port_declarations import declare_packet\n"
            + source[:start]
            + "        declare_packet(s, packet)\n"
            + source[end:]
        )
    elif helper:
        start = source.index("            record.borrow")
        end = source.index("    @ti.real_func", start)
        body = textwrap.dedent(source[start:end]).replace("ti.", "dsl.")
        (tmp_path / "port_declarations.py").write_text(
            "import taichi_forge as dsl\ndef declare_packet(record, packet):\n" + textwrap.indent(body, "    "),
            encoding="utf8",
        )
        monkeypatch.delitem(sys.modules, "port_declarations", raising=False)
        source = source[:start] + "            declare_packet(record, packet)\n" + source[end:]
        source = "from port_declarations import declare_packet\n" + source
    package = _source_package(tmp_path, monkeypatch, source)
    if helper == "invalid_record":
        with pytest.raises(ti.aot.PackageExportError, match="declared boolean"):
            ti.aot.export_package(package, tmp_path / "sdk")
        assert not (tmp_path / "sdk").exists()
        return
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] >= 64 and not manifest["entry_families"]
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for n in (5, 17):
            offsets = ti.field(ti.i32, shape=n + padding + 1)
            values = ti.Vector.field(3, ti.f32, shape=n)
            offsets.from_numpy(np.arange(n + padding + 1, dtype=np.int32))
            values.fill(0)
            original = package.Model(n)
            original.prepare(sys.modules["definition_fixture.model"].Packet(n + padding, offsets, values))
            original.update()
            expected = values.to_numpy()
            imported = [runtime.import_dense_view(ti.experimental.ndarray_view(field)) for field in (offsets, values)]
            owner = code.host.Model(n)
            owner.update()
            packet = code.module("definition_fixture.model").Packet(n + padding, *imported)
            owner.packet = packet
            with pytest.raises(ValueError, match="presence changed outside"):
                owner.update()
            owner.prepare(packet)
            previous = owner.graph().bind({})
            owner.prepare(None)
            owner.update()
            previous.run()
            runtime.wait()
            np.testing.assert_array_equal(values.to_numpy(), expected * 2)
            assert int(owner.counter.to_numpy()) == 3
            short_offsets = runtime.ndarray("i32", (n + padding,))
            invalid = code.module("definition_fixture.model").Packet(n + padding - 1, short_offsets, imported[1])
            with pytest.raises(ValueError, match="enough_offsets"):
                owner.prepare(invalid)
            short_offsets.close()
            previous.close()
            for array in imported:
                array.close()
    if not helper or helper == "record":
        probe = tmp_path / "consume_optional_record.py"
        probe.write_text(
            textwrap.dedent("""
            import importlib.abc, sys, numpy as np
            class NoSource(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture', 'port_declarations'):
                        raise AssertionError(fullname)
            sys.meta_path.insert(0, NoSource())
            from taichi_forge_runtime.aot import Runtime, load_package
            with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
                model = code.host.Model(7)
                model.update()
                offsets = runtime.ndarray('i32', 8)
                values = runtime.ndarray('f32', 7, element_shape=(3,))
                offsets.from_numpy(np.arange(8, dtype=np.int32))
                values.from_numpy(np.zeros((7,3), dtype=np.float32))
                packet = code.module('definition_fixture.model').Packet(7, offsets, values, 3.)
                model.prepare(packet)
                with model.graph().bind({}) as call:
                    model.prepare(None)
                    model.update()
                    call.run()
                    np.testing.assert_array_equal(values.to_numpy(), np.repeat((np.arange(7)+4)[:,None],3,axis=1))
                offsets.close(); values.close()
            print('OPTIONAL_RECORD_SOURCE_FREE_OK')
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
        assert "OPTIONAL_RECORD_SOURCE_FREE_OK" in result.stdout


def test_package_requires_inputs_only_on_distinct_reachable_paths():
    from itertools import product
    from taichi_forge.aot._package import _input_requirement_paths

    present = (("dim", "parent"), True)
    enabled = (("dim", "member"), True)
    disabled = (enabled[0], False)
    other = (("dim", "other"), False)
    paths = {
        (present, present, enabled),
        (present, enabled, other),
        (present, disabled, enabled),
        (other, present, other),
    }
    reduced = _input_requirement_paths(json.loads(json.dumps(list(paths))))
    assert reduced == sorted([(present, enabled), (other, present)], key=repr)
    assert _input_requirement_paths({(enabled, disabled)}) == []
    assert _input_requirement_paths(paths | {()}) == [[]]
    for flags in product((True, False), repeat=3):
        values = dict(zip(("parent", "member", "other"), flags))

        def required(conditions):
            return any(all(values[expr[1]] == truth for expr, truth in path) for path in conditions)

        assert required(paths) == required(reduced)


def test_package_owner_guard_resolves_dimension_once_per_expression_tree():
    from types import SimpleNamespace

    from taichi_forge_runtime.aot._package_calls import OwnerGuard

    class Paths(dict):
        def get(self, name, default):
            lookups.append(name)
            return super().get(name, default)

    def record(name):
        return dict(dimensions={"n": {"path": [name]}}, required_when=conditions)

    lookups = []
    expr = ["add", ["dim", "n"], ["dim", "n"]]
    conditions = [[[expr, True]], [[expr, False]]]
    # A relation is local to its own declaration. The unqualified expression
    # must still observe the current owner's path, even after a qualified one.
    admission = dict(input_records=dict(left=record("a"), right=record("b"),
                                        plain=dict(required_when=conditions)),
                     optional=dict(presence_conditions=[dict(path=["active"])],
                                   required_when=[[[["dim", "unused"], True]]]))
    contract = dict(admission=admission, captures=[])
    package = SimpleNamespace(_manifest={})
    for fallback in ("c", "d"):
        owner = SimpleNamespace(a=1, b=2, c=3, d=4, active=False,
                                _forge_package_dimension_paths=Paths(n=(fallback,)))
        lookups.clear()
        guard = OwnerGuard.for_graph(package, owner, [contract])
        assert lookups == ["n"]
        assert guard.matches(owner)
        for name in ("a", "b", fallback, "active"):
            original = getattr(owner, name)
            setattr(owner, name, True if name == "active" else original + 1)
            assert not guard.matches(owner)
            setattr(owner, name, original)
            assert guard.matches(owner)


def test_package_graph_admission_tracks_instance_and_contract_per_snapshot():
    from types import SimpleNamespace
    from taichi_forge_runtime.aot._package_graph import GraphBuilder

    primary = dict(admission=dict(constraints={}, dimensions={},
                                  input_presence=dict(x=dict(path=["x"], present=False))))
    secondary = dict(admission=dict(constraints={}, dimensions={},
                                    input_presence=dict(y=dict(path=["y"], present=False))))
    first, second = (SimpleNamespace(x=None, y=None) for _ in range(2))
    entries = dict(step=dict(arguments=[], captures=[]))
    package = SimpleNamespace(_graph_ids=iter([0]), _graphs=set(), runtime=SimpleNamespace(arch="x64"),
                              _check=lambda: None, _module=None, _manifest=dict(entries=entries))
    builder = GraphBuilder(package)
    builder._admissions = [(first, primary), (second, primary), (first, primary), (first, secondary)]
    builder.operations = [dict(kind="kernel", entry="step", arguments=[]) for _ in builder._admissions]
    graph = builder.compile()
    assert len(json.loads(graph.plan.to_json())["operations"]) == 4
    assert len(graph.admissions) == 3
    assert graph.admissions[0][0] is first and graph.admissions[1][0] is second
    assert graph.written_resources() == ()
    second.x = object()
    with pytest.raises(ValueError, match="presence changed"):
        graph.prepare({})
    second.x = None
    first.y = object()
    with pytest.raises(ValueError, match="presence changed"):
        graph.written_resources()
    first.y = None
    assert graph.written_resources() == ()
    graph.close()

    builder._admissions.insert(1, (first, dict(native_storage=[dict(slot="slot")])))
    native_graph = builder.compile()
    assert native_graph.admissions == builder._admissions
    native_graph.close()


def test_package_admission_reads_record_guards_only_on_reached_branches():
    from types import SimpleNamespace

    from taichi_forge_runtime.aot._package_values import check_admission

    present = ["dim", "primary_present"]
    selected = ["cmp_eq", ["dim", "primary_kind"], ["const", 1]]
    owner = SimpleNamespace(primary=None, aux=None, primary_present=False, aux_present=False)
    contract = {"admission": {
        "constraints": {}, "dimensions": {},
        "input_guard_values": {"primary_kind": {"path": ["primary", "kind"]}},
        "dynamic_input_presence": {
            "primary_present": {"path": ["primary"], "flag_path": ["primary_present"]},
            "aux_present": {"path": ["aux"], "flag_path": ["aux_present"]},
        },
        # The dependency precedes its source record in the serialized mapping.
        "input_records": {
            "aux": {"path": ["aux"], "required_when": [[[present, True], [selected, True]]]},
            "primary": {"path": ["primary"], "required_when": [[[present, True]]]},
        },
    }}
    check_admission(owner, contract)
    owner.primary, owner.primary_present = SimpleNamespace(kind=0), True
    check_admission(owner, contract)
    owner.primary.kind = 1
    with pytest.raises(ValueError, match="record presence is required"):
        check_admission(owner, contract)
    owner.aux, owner.aux_present = object(), True
    check_admission(owner, contract)
    owner.aux, owner.aux_present = None, False
    owner.primary.kind = None
    with pytest.raises(TypeError):
        check_admission(owner, contract)
    owner.primary.kind = 2**31
    with pytest.raises(ValueError, match="i32"):
        check_admission(owner, contract)
    owner.primary = None  # Changing presence without preparing remains invalid.
    with pytest.raises(ValueError, match="presence changed outside"):
        check_admission(owner, contract)
    owner.primary_present = False
    # A nested conditional scalar uses the same inactive zero as its capture
    # ABI, including inside an eager scalar select. No absent member is read.
    contract["admission"]["input_guard_values"]["primary_kind"]["nullable_booleans"] = [
        {"path": ["primary_present"]}
    ]
    contract["admission"]["input_records"]["aux"]["required_when"] = [[
        [["select", present, selected, ["const", 0]], True]
    ]]
    check_admission(owner, contract)
    owner.primary, owner.primary_present = SimpleNamespace(kind=2**31), True
    with pytest.raises(ValueError, match="i32"):
        check_admission(owner, contract)
    owner.primary, owner.primary_present = None, False
    contract["admission"]["input_records"]["primary"]["required_when"] = [[]]
    with pytest.raises(ValueError, match="record presence is required"):
        check_admission(owner, contract)


@pytest.mark.parametrize("guard", ("plain", "and_backend", "or_false", "record_value"))
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_optional_records_keep_required_branch_dependencies(tmp_path, monkeypatch, guard):
    source = """
from dataclasses import dataclass
import taichi_forge as ti
@dataclass(frozen=True)
class Packet:
    values: object
@ti.data_oriented
class Model:
    def __init__(self, empty: bool):
        self.empty = empty
        self.primary = self.aux = None
        scope = ti.experimental.ResourceScope(self)
        scope.static('empty', choices=(False, True), kernel_only=True)
        scope.output = scope.field(ti.i32, shape=())
    def prepare(self, primary, aux):
        scope = ti.experimental.ResourceScope(self)
        first = scope.record('primary', primary, optional=True)
        if primary is not None:
            first.borrow('values', primary.values, external=True, dtype=ti.i32, shape=1)
        second = scope.record('aux', aux, optional=True)
        if aux is not None:
            second.borrow('values', aux.values, external=True, dtype=ti.i32, shape=1)
    @ti.kernel
    def step(self):
        if ti.static(self.primary is not None):
            self.output[None] = self.primary.values[0] + self.aux.values[0]
        elif ti.static(self.aux is not None):
            self.output[None] = self.aux.values[0]
        else:
            if ti.static(self.empty):
                self.output[None] = 7
            else:
                self.output[None] = self.aux.values[0]
    @ti.kernel
    def required(self):
        self.output[None] = self.aux.values[0]
    def graph(self):
        b = ti.graph.GraphBuilder()
        b.dispatch(self.step)
        return b.compile()
"""
    if guard == "and_backend":
        source = source.replace(
            "self.primary is not None):", "self.primary is not None and ti.lang.impl.current_cfg().arch != ti.vulkan):"
        )
    elif guard == "or_false":
        source = source.replace("self.primary is not None):", "self.primary is not None or False):")
    elif guard == "record_value":
        source = source.replace("    values: object", "    values: object\n    kind: int = 1")
        source = source.replace(
            "        if primary is not None:",
            "        if primary is not None:\n            first.value('kind', ti.i32, affects_plan=True)",
        )
        source = source.replace(
            "            self.output[None] = self.primary.values[0] + self.aux.values[0]",
            "            if ti.static(self.primary.kind == 1):\n"
            "                self.output[None] = self.primary.values[0] + self.aux.values[0]\n"
            "            else:\n                self.output[None] = 5",
        )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    # The whole entry is shared. Binding selects the allowed "empty" value
    # and checks record presence on the reached execution branch.
    assert manifest["version"] == (94 if guard == "record_value" else 81)
    step, = (entry for entry in manifest["entries"].values() if entry["definition"].endswith(".Model.step"))
    empty, = (capture for capture in step["captures"] if capture["name"] == "empty")
    assert {tuple(value) for value in empty["prepare_static"]} == {("bool", False), ("bool", True)}
    for name in tuple(sys.modules):
        if name == "definition_fixture" or name.startswith("definition_fixture."):
            monkeypatch.delitem(sys.modules, name)
    (tmp_path / "definition_fixture").rename(tmp_path / "producer_sources")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        module = code.module("definition_fixture.model")
        values = runtime.ndarray("i32", (1,))
        values.from_numpy(np.array([11], dtype=np.int32))
        packet = module.Packet(values)
        valid = [
            (packet, packet, False, 22),
            (None, packet, False, 11),
            (None, None, True, 7),
        ]
        if guard == "record_value":
            valid.append((module.Packet(values, 0), None, False, 5))
        for primary, aux, empty, expected in valid:
            owner = module.Model(empty)
            owner.prepare(primary, aux)
            owner.step()
            assert int(owner.output.to_numpy()) == expected
            with owner.graph().bind({}) as call:
                call.run()
            assert int(owner.output.to_numpy()) == expected
        if guard == "record_value":
            import struct

            owner = module.Model(True)
            owner.prepare(None, None)
            absent = owner.graph()
            with absent.bind({}) as prepared:
                owner.prepare(packet, packet)
                with pytest.raises(ValueError, match="Plan parameter"):
                    absent.bind({})
                prepared.run()
                assert int(owner.output.to_numpy()) == 7
            present = owner.graph()
            owner.prepare(None, None)
            with pytest.raises(ValueError, match="Plan parameter"):
                present.bind({})
            for invalid_kind in (None, 2**31):
                owner.output.from_numpy(np.array(99, dtype=np.int32))
                owner.prepare(module.Packet(values, invalid_kind), packet)
                # With both records present, ordinary scalar binding still
                # rejects invalid values before numerical work is submitted.
                with pytest.raises((TypeError, ValueError, struct.error)):
                    owner.step()
                with pytest.raises((TypeError, ValueError, struct.error)):
                    owner.graph().bind({})
                assert int(owner.output.to_numpy()) == 99
        for primary, aux, empty in ((packet, None, True), (None, None, False)):
            owner = module.Model(empty)
            owner.output.from_numpy(np.array(99, dtype=np.int32))
            owner.prepare(primary, aux)
            with pytest.raises(ValueError, match="variant|configuration|presence|supported|selection"):
                owner.step()
            with pytest.raises(ValueError, match="variant|configuration|presence|supported|selection"):
                owner.graph().bind({})
            assert int(owner.output.to_numpy()) == 99
        with pytest.raises(ValueError, match="variant|configuration|presence|supported|selection"):
            owner.required()
        values.close()


@pytest.mark.parametrize("namespace_lookup", (False, True))
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_native_sort_reuses_provider_and_workspace(tmp_path, monkeypatch, namespace_lookup):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        s = ti.experimental.ResourceScope(self)
        s.keys = s.field(ti.i32, shape=s.dim('n'))
        s.values = s.field(ti.i32, shape=s.dim('n'))
        self.workspace = ti.algorithms.SortWorkspace(max_items=n)
    @ti.kernel
    def initialize(self):
        for i in self.keys:
            self.keys[i] = (self.n - i) % 7
            self.values[i] = i
    def sort(self, descending=False):
        ti.algorithms.sort(self.keys, self.values, workspace=self.workspace, descending=descending)
    def graph(self):
        b = ti.graph.GraphBuilder()
        b.dispatch(self.initialize)
        sequence = ti.algorithms.primitive_sequence().sort(self.keys, self.values, workspace=self.workspace)
        b.append_native(sequence, prewarm=True)
        return b.compile()
"""
    if namespace_lookup:
        source = source.replace("ti.algorithms", "getattr(ti, 'algorithms')")
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 61
    assert {item["definition"] for item in manifest["entries"].values()} == {
        "definition_fixture.model.Model.initialize",
        "definition_fixture.unimported.available_without_a_test",
    }  # The native provider is not copied into a numerical TCM.
    original = package.Model(19)
    original.initialize()
    original.sort()
    np.testing.assert_array_equal(original.values.to_numpy(), np.argsort((19 - np.arange(19)) % 7, kind="stable"))
    (tmp_path / "definition_fixture").rename(tmp_path / "producer_hidden")
    probe = tmp_path / "native_sort_consumer.py"
    probe.write_text(
        textwrap.dedent("""
        import sys
        import numpy as np
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            a, b = code.host.Model(19), code.host.Model(129)
            for owner in (a, b):
                expected = np.argsort((owner.n - np.arange(owner.n)) % 7, kind='stable')
                owner.initialize(); owner.sort()
                np.testing.assert_array_equal(owner.values.to_numpy(), expected)
                first = owner.workspace._prepared
                owner.initialize(); owner.sort()
                assert owner.workspace._prepared is first
                np.testing.assert_array_equal(owner.values.to_numpy(), expected)
                owner.keys.from_numpy(np.full(owner.n, 99, np.int32))
                graph = owner.graph()
                assert set(map(id, graph.written_resources())) == {id(owner.keys), id(owner.values)}
                prepared = graph.bind({})
                np.testing.assert_array_equal(owner.keys.to_numpy(), 99)
                # Clearing the separate immediate-call cache cannot retire Graph bindings.
                owner.workspace.clear()
                prepared.run(); runtime.wait()
                np.testing.assert_array_equal(owner.values.to_numpy(), expected)
                prepared.close()
                try:
                    owner.sort(descending=True)
                except ValueError:
                    pass
                else:
                    raise AssertionError('unsupported ordering was silently changed')
            a.initialize(); b.initialize(); a.sort(); b.sort()
            np.testing.assert_array_equal(a.values.to_numpy(), np.argsort((19-np.arange(19))%7, kind='stable'))
            np.testing.assert_array_equal(b.values.to_numpy(), np.argsort((129-np.arange(129))%7, kind='stable'))
            a.keys.close()
            try:
                a.sort()
            except RuntimeError:
                pass
            else:
                raise AssertionError('retired input was accepted')
        assert 'taichi_forge' not in sys.modules and 'taichi' not in sys.modules
        print('NATIVE_SORT_PACKAGE_OK')
    """),
        encoding="utf8",
    )
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        cwd=tmp_path,
        env=_package_runtime_env(resolve=True, no_bytecode=True),
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "NATIVE_SORT_PACKAGE_OK" in result.stdout


@pytest.mark.parametrize("dtype,tensor", (("f32", False), ("f32", True), ("u64", False)))
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_workspace_dtype_uses_declared_resource(tmp_path, monkeypatch, dtype, tensor):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        s = ti.experimental.ResourceScope(self)
        s.values = s.field(ti.DTYPE, shape=s.dim('n'))
        s.borrow('alias', self.values, source_scope=True)
        s.scratch = s.field(self.alias.dtype, shape=s.dim('n'))
    @ti.kernel
    def run(self):
        for i in self.scratch:
            self.scratch[i] = self.values[i] * 2
""".replace("DTYPE", dtype)
    if tensor:
        source = source.replace("s.values = s.field(", "s.values = s.vector_field(3, ")
        source = source.replace("self.values[i] * 2", "self.values[i][1] * 2")
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for n in (3, 17):
            original, owner = package.Model(n), code.host.Model(n)
            values = np.arange(n, dtype=np.float32 if dtype == "f32" else np.uint64)
            if tensor:
                values = np.repeat(values[:, None], 3, axis=1)
            original.values.from_numpy(values)
            owner.values.from_numpy(values)
            original.run()
            owner.run()
            np.testing.assert_array_equal(owner.scratch.to_numpy(), original.scratch.to_numpy())
            assert owner.scratch.dtype == dtype


@pytest.mark.parametrize("cycle", (False, True))
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_workspace_dtype_rejects_unknown_or_cyclic_source(tmp_path, monkeypatch, cycle):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self):
        s = ti.experimental.ResourceScope(self)
        s.values = s.field(self.missing.dtype, shape=3)
    @ti.kernel
    def run(self):
        self.values[0] = 1
"""
    if cycle:
        source = source.replace(
            "    @ti.kernel", "        s.missing = s.field(self.values.dtype, shape=3)\n    @ti.kernel"
        )
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match="unknown or cyclic resource"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()
