"""Field sequences, storage views and template inputs."""

import json
import sys

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.owners import FREE_RECEIVER_SOURCE, INDEPENDENT_OWNER_INPUTS_SOURCE
from tests.python.aot_package.support.resources import _resource_context_fixture

FINITE_FIELD_SEQUENCE_SOURCE = '''
import taichi_forge as ti
@ti.kernel
def transfer(owner: ti.template(), src: ti.template(), dst: ti.template(), gain: ti.f32):
    for i in dst:
        dst[i] = src[i] * gain

@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.a = scope.field(ti.f32, shape=scope.dim('n'))
        scope.b = scope.field(ti.f32, shape=scope.dim('n'))
    def pairs(self):
        return ((self.a, self.b), (self.b, self.a))
    def update(self, gain):
        for src, dst in self.pairs():
            transfer(self, src, dst, gain)
    def graph(self):
        builder = ti.graph.GraphBuilder()
        gain = ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32)
        for src, dst in self.pairs():
            builder.dispatch(transfer, gain, template_args=dict(owner=self, src=src, dst=dst))
        return builder.compile()
'''


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_host_kernel_selection_preserves_bound_receiver(tmp_path, monkeypatch):
    source = INDEPENDENT_OWNER_INPUTS_SOURCE + '''
    @ti.kernel
    def subtract(self, source: ti.template(), gain: ti.f32):
        for i in self.values:
            self.values[i] = source.values[i % source.n] - gain
    def select(self, source: 'Model', gain, add):
        kernel = self.add if add else self.subtract
        kernel(source, gain)
'''
    # Both entries keep their normal self/source template and live scalar ABI.
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        output, source = code.host.model.Model(11), code.host.model.Model(3)
        source.values.from_numpy(np.full(3, 5, dtype=np.float32))
        output.values.from_numpy(np.ones(11, dtype=np.float32))
        output.select(source, 2, True)
        np.testing.assert_array_equal(output.values.to_numpy(), np.full(11, 11))
        output.select(source, 2, False)
        np.testing.assert_array_equal(output.values.to_numpy(), np.full(11, 3))


@pytest.mark.parametrize('type_checking', [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_public_typed_host_inputs_use_existing_array_ports(tmp_path, monkeypatch, type_checking):
    source = INDEPENDENT_OWNER_INPUTS_SOURCE.replace(
        'constructors = 0', 'constructors = 0\nInput = ti.types.ndarray(dtype=ti.f32, ndim=1)')
    source += '''
    def external(self, source: 'Model | Alternate', field: Input, gain):
        combine(self, source, field, gain)

    def external_selected(self, source: 'Model | Alternate', fields, index, gain):
        self.external(source, fields[index], gain)

class Alternate(Model):
    pass
'''
    if type_checking:
        source = source.replace('class Alternate(Model):\n    pass', '')
        source = 'from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from .variant import Alternate\n' + source
    package = _source_package(
        tmp_path, monkeypatch, source,
        initializer=('from .model import Model\nfrom .variant import Alternate\n' if type_checking
                     else 'from .model import Model\n'),
        extra_modules=({'variant': 'from .model import Model\nclass Alternate(Model):\n    pass\n'}
                       if type_checking else None))
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert manifest['version'] == 92
    assert package.model.constructors == 0
    reference = package.Model(7)
    variant = package if type_checking else package.model
    source_model = variant.Alternate(3)
    source_model.values.from_numpy(np.full(3, 5, dtype=np.float32))
    field = ti.field(ti.f32, shape=4)
    field.from_numpy(np.full(4, 3, dtype=np.float32))
    reference.external(source_model, field, 2)
    expected = reference.values.to_numpy()
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        output = code.host.model.Model(7)
        field = runtime.ndarray('f32', (4,))
        field.write(np.full(4, 3, dtype=np.float32))
        variant = code.host if type_checking else code.host.model
        for cls in (code.host.model.Model, variant.Alternate):
            source_model = cls(3)
            source_model.values.from_numpy(np.full(3, 5, dtype=np.float32))
            output.external(source_model, field, 2)
            np.testing.assert_array_equal(output.values.to_numpy(), expected)
        field.write(np.full(4, 9, dtype=np.float32))
        output.external_selected(source_model, [field], 0, 2)
        np.testing.assert_array_equal(output.values.to_numpy(), np.full(7, 19))
        with pytest.raises(ValueError, match='compatible definition|input'):
            output.external(source_model, runtime.ndarray('f32', (2, 2)), 2)
        with pytest.raises(ValueError, match='compatible definition|input'):
            output.external_selected(source_model, [runtime.ndarray('i32', (4,))], 0, 2)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_host_optional_owner_return_preserves_input_presence(tmp_path, monkeypatch):
    source = '''
import taichi_forge as ti
@ti.kernel
def publish(output: ti.template(), source: ti.template()):
    for i in output.values:
        if ti.static(source is not None):
            output.values[i] = source.values[i % source.n] + 1
        else:
            output.values[i] = 3
class Model:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.field(ti.f32, shape=scope.dim('n'))
class Driver:
    def __init__(self, n: int, m: int):
        scope = ti.experimental.ResourceScope(self)
        scope.output = Model(n)
        scope.input = Model(m)
    def select(self, enabled):
        if enabled:
            return self.input
        return None
    def run(self, enabled):
        publish(self.output, self.select(enabled))
    def graph(self, enabled):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(publish, template_args=dict(output=self.output, source=self.select(enabled)))
        return builder.compile()
'''
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        driver = code.host.model.Driver(11, 3)
        driver.input.values.from_numpy(np.full(3, 5, dtype=np.float32))
        driver.run(True)
        np.testing.assert_array_equal(driver.output.values.to_numpy(), np.full(11, 6))
        driver.run(False)
        np.testing.assert_array_equal(driver.output.values.to_numpy(), np.full(11, 3))
        with driver.graph(True).bind({}) as call:
            driver.input.values.from_numpy(np.full(3, 9, dtype=np.float32))
            call.run()
            np.testing.assert_array_equal(driver.output.values.to_numpy(), np.full(11, 10))


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_finite_host_field_sequence_preserves_order_and_live_data(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, FINITE_FIELD_SEQUENCE_SOURCE)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        first = code.host.model.Model(7)
        second = code.host.model.Model(11)
        first.a.from_numpy(np.full(7, 2, dtype=np.float32))
        first.update(3)
        np.testing.assert_array_equal(first.a.to_numpy(), np.full(7, 18))
        np.testing.assert_array_equal(first.b.to_numpy(), np.full(7, 6))
        with second.graph().bind(dict(gain=2)) as call:
            for value in (4, 7):
                second.a.from_numpy(np.full(11, value, dtype=np.float32))
                call.run()
                np.testing.assert_array_equal(second.a.to_numpy(), np.full(11, value * 4))
                np.testing.assert_array_equal(second.b.to_numpy(), np.full(11, value * 2))
        np.testing.assert_array_equal(first.a.to_numpy(), np.full(7, 18))


@pytest.mark.parametrize('change', ['mutable', 'rebound', 'unknown'])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_host_field_sequence_rejects_unproven_sources(tmp_path, monkeypatch, change):
    source = FINITE_FIELD_SEQUENCE_SOURCE
    if change == 'mutable':
        source = source.replace('return ((self.a, self.b), (self.b, self.a))',
                                'return [(self.a, self.b), (self.b, self.a)]')
    elif change == 'rebound':
        source = source.replace('            transfer(self, src, dst, gain)',
                                '            src = object()\n            transfer(self, src, dst, gain)')
    else:
        source = source.replace('return ((self.a, self.b), (self.b, self.a))', 'return object()')
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match='unproven template input'):
        ti.aot.export_package(package, tmp_path / 'sdk')
    assert not (tmp_path / 'sdk').exists()


@pytest.mark.parametrize('vector', [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_independent_field_template_uses_live_shape_and_storage(tmp_path, monkeypatch, vector):
    source = INDEPENDENT_OWNER_INPUTS_SOURCE.replace(
        "def update(self, source: 'Model', gain):", "def update(self, source: 'Model', other: 'Model', gain):"
    ).replace('combine(self, source, source.values, gain)', 'combine(self, source, other.values, gain)')
    source = source.replace("def graph(self, source: 'Model'):", "def graph(self, source: 'Model', other: 'Model'):")
    source = source.replace("'field': source.values", "'field': other.values")
    source = source.replace('field[0]', 'field[i % field.shape[0]]')
    source += '''
    @ti.kernel
    def copy_into(self, values: ti.template()):
        for i in self.values:
            self.values[i] = values[i % values.shape[0]]
    def copy_from(self, other: 'Model'):
        self.copy_into(other.values)
    @ti.kernel
    def write_into(self, target: ti.template()):
        for i in target:
            target[i] = self.values[i % self.n]
    def publish(self, other: 'Model'):
        self.write_into(other.values)
'''
    if vector:
        source = source.replace('scope.field(ti.f32,', 'scope.field(ti.types.vector(3, ti.f32),')

    def data(values):
        values = np.asarray(values, dtype=np.float32)
        return np.repeat(values[:, None], 3, axis=1) if vector else values

    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert manifest['version'] == 92
    ref, b, c = package.Model(7), package.Model(3), package.Model(5)
    b.values.from_numpy(data(np.arange(3) + 2))
    c.values.from_numpy(data(np.arange(5) + 11))
    ref.update(b, c, 3)
    expected = ref.values.to_numpy()
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        a, b, c = code.host.Model(7), code.host.Model(3), code.host.Model(5)
        b.values.from_numpy(data(np.arange(3) + 2))
        c.values.from_numpy(data(np.arange(5) + 11))
        a.update(b, c, 3)
        np.testing.assert_array_equal(a.values.to_numpy(), expected)
        view = next(iter(a._forge_package_function_contexts.values()))
        first = next(iter(view._forge_package_calls.values()))
        a.update(b, c, 3)
        assert next(iter(view._forge_package_calls.values())) is first
        prepared = a.graph(b, c).bind(dict(gain=2))
        a.update(b, b, 1)
        c.values.from_numpy(data(np.full(5, 17)))
        prepared.run()
        np.testing.assert_array_equal(a.values.to_numpy(), data(2 * (np.arange(7) % 3 + 2) + 17))
        prepared.close()
        a.copy_from(c)
        np.testing.assert_array_equal(a.values.to_numpy(), data(np.full(7, 17)))
        extra = runtime.ndarray('f32', (4,), element_shape=(3,) if vector else ())
        extra.from_numpy(data(np.arange(4) + 30))
        code.host.model.combine(a, b, extra, 2)
        np.testing.assert_array_equal(a.values.to_numpy(), data(2 * (np.arange(7) % 3 + 2) + np.arange(7) % 4 + 30))
        a.publish(c)
        np.testing.assert_array_equal(c.values.to_numpy(), a.values.to_numpy()[:5])
        wrong = runtime.ndarray('i32', (5,))
        with pytest.raises(ValueError, match='template inputs'):
            code.host.model.combine(a, b, wrong, 1)
        wrong.close()
    probe = tmp_path / 'independent_field_consume.py'
    probe.write_text('''
import importlib.abc, sys
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
class RejectSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise ImportError(fullname)
sys.meta_path.insert(0, RejectSource())
def data(n, value):
    return np.full((n, 3) if sys.argv[3] == 'True' else (n,), value, dtype=np.float32)
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    a, b, c = code.host.Model(19), code.host.Model(2), code.host.Model(7)
    b.values.from_numpy(data(2, 3))
    c.values.from_numpy(data(7, 5))
    a.update(b, c, 2)
    np.testing.assert_array_equal(a.values.to_numpy(), data(19, 11))
    with a.graph(b, c).bind(dict(gain=4)) as call:
        c.values.from_numpy(data(7, 9))
        call.run()
        np.testing.assert_array_equal(a.values.to_numpy(), data(19, 21))
    a.publish(c)
    np.testing.assert_array_equal(c.values.to_numpy(), data(7, 21))
print('INDEPENDENT_FIELD_SOURCE_FREE_OK')
''', encoding='utf8')
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        str(vector),
        cwd=tmp_path,
        env=_package_runtime_env(resolve=False, no_bytecode=False),
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'INDEPENDENT_FIELD_SOURCE_FREE_OK' in result.stdout
    if not vector and manifest['target'] == 'x64':
        for change in ('version', 'rank', 'element'):
            malformed = json.loads(json.dumps(manifest))
            case = next(iter(malformed['function_entries']['definition_fixture.model.combine']['owners'].values()))[0]
            if change == 'version':
                malformed['version'] = 91
            elif change == 'rank':
                case['fields']['field']['ndim'] = -1
            else:
                case['fields']['field']['element']['element_shape'] = [2]
            (tmp_path / 'sdk/package.json').write_text(json.dumps(malformed), encoding='utf8')
            with Runtime(manifest['target']) as runtime:
                with pytest.raises(ValueError, match='independent Field'):
                    load_package(runtime, tmp_path / 'sdk')


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_call_context_keeps_forwarded_owner_fields(tmp_path, monkeypatch):
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model='''
import taichi_forge as ti
from resource_contexts import resource_group
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        with resource_group(self, 'workspace') as fields:
            fields.current = fields.field(ti.f32, shape=fields.dim('n'))
            fields.trial = fields.field(ti.f32, shape=fields.dim('n'))
        with resource_group(self, 'output') as fields:
            fields.result = fields.field(ti.f32, shape=fields.dim('n'))

    @ti.kernel
    def add(self, local: ti.template(), other: ti.template()):
        for i in self.result:
            self.result[i] = local[i] + other[i % other.shape[0]]

    def update(self, external: 'Model', trial: bool):
        if trial:
            self.add(self.trial, external.result)
        else:
            self.add(self.current, external.result)

    def update_local(self):
        self.add(self.current, self.trial)
''')
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        model, external = code.host.Model(5), code.host.Model(2)
        model.current.from_numpy(np.arange(5, dtype=np.float32))
        model.trial.from_numpy(np.arange(5, dtype=np.float32) + 20)
        external.result.from_numpy(np.array([2, 4], dtype=np.float32))
        for trial in (False, True, False):
            model.update(external, trial)
            np.testing.assert_array_equal(model.result.to_numpy(), np.array([2, 5, 4, 7, 6]) + 20 * trial)
        model.update_local()
        np.testing.assert_array_equal(model.result.to_numpy(), 20 + 2 * np.arange(5))


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_independent_field_template_keeps_optional_source_admission(tmp_path, monkeypatch):
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model='''
import taichi_forge as ti
from resource_contexts import resource_group
@ti.data_oriented
class Input:
    def __init__(self, n, present=True):
        self.n, self.present = n, present
        self.values = None
        scope = ti.experimental.ResourceScope(self)
        scope.static('present', choices=(False, True))
        if self.present:
            with resource_group(self, 'input') as fields:
                fields.values = fields.vector_field(3, ti.f32, shape=fields.dim('n'))
@ti.data_oriented
class Model:
    def __init__(self, n):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.out = scope.vector_field(3, ti.f32, shape=scope.dim('n'))
    @ti.kernel
    def add(self, values: ti.template(), gain: ti.f32):
        for i in self.out:
            self.out[i] = values[i % values.shape[0]] * gain
    def update(self, source: Input, gain):
        self.add(source.values, gain)
''')
    reference, source = package.Model(7), package.model.Input(3)
    values = np.arange(9, dtype=np.float32).reshape(3, 3)
    source.values.from_numpy(values)
    reference.update(source, 2)
    expected = reference.out.to_numpy()
    output = tmp_path / 'sdk'
    manifest = ti.aot.export_package(package, output)
    assert len([entry for entry in manifest['entries'].values()
                if entry['definition'].endswith('Model.add')]) == 1
    with Runtime(manifest['target']) as runtime, load_package(runtime, output) as code:
        model, source = code.host.Model(7), code.host.model.Input(3)
        absent = code.host.model.Input(3, False)
        assert absent.values is None
        source.values.from_numpy(values)
        model.update(source, 2)
        np.testing.assert_array_equal(model.out.to_numpy(), expected)
        with pytest.raises(ValueError, match='template inputs'):
            model.update(absent, 2)
        wrong = runtime.ndarray('i32', (3,), element_shape=(3,))
        original = source.values
        source.values = wrong
        with pytest.raises(ValueError, match='template inputs'):
            model.update(source, 2)
        source.values = runtime.ndarray('f32', (3, 1), element_shape=(3,))
        with pytest.raises(ValueError, match='template inputs'):
            model.update(source, 2)
        source.values = original
        other = code.host.model.Input(5)
        other.values.from_numpy(np.full((5, 3), 11, np.float32))
        model.update(other, 3)
        np.testing.assert_array_equal(model.out.to_numpy(), np.full((7, 3), 33))
        source.values.from_numpy(values + 1)
        model.update(source, 2)
        np.testing.assert_array_equal(model.out.to_numpy(), 2 * (values + 1)[np.arange(7) % 3])


@pytest.mark.parametrize('change', ['version', 'type', 'context', 'path'])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_independent_owner_inputs_reject_malformed_contract(tmp_path, monkeypatch, change):
    package = _source_package(tmp_path, monkeypatch, INDEPENDENT_OWNER_INPUTS_SOURCE)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    case = next(iter(manifest['function_entries']['definition_fixture.model.combine']['owners'].values()))[0]
    if change == 'version':
        manifest['version'] = 90
    elif change == 'type':
        case['inputs']['source'] = 'unknown.Owner'
    elif change == 'context':
        case['context'] = 'definition_fixture.model.Model'
    else:
        case['resources']['field'] = ['_arg_source', 'n']
    (tmp_path / 'sdk/package.json').write_text(json.dumps(manifest), encoding='utf8')
    with Runtime(manifest['target']) as runtime:
        with pytest.raises(ValueError, match='input context|resource path'):
            load_package(runtime, tmp_path / 'sdk')


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_whole_storage_view_reuses_typed_input_and_graph(tmp_path, monkeypatch):
    source = '''
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.control = scope.field(ti.f32, shape=())
        scope.output = scope.field(ti.f32, shape=scope.dim('n'))
    @ti.kernel
    def step(self, control: ti.types.ndarray(dtype=ti.f32, ndim=0)):
        for i in self.output:
            self.output[i] = control[None] + i
    def run(self):
        self.step(ti.experimental.ndarray_view(self.control))
    def graph(self):
        builder = ti.graph.GraphBuilder()
        control = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, 'control', ti.f32, ndim=0)
        builder.dispatch(self.step, control, template_args={'self': self})
        return builder.compile()
    def graph_inputs(self):
        return {'control': ti.experimental.ndarray_view(self.control)}
'''
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert manifest['version'] == 75
    reference = package.Model(7)
    reference.control[None] = 3
    reference.run()
    expected = reference.output.to_numpy()
    reference.graph().run(reference.graph_inputs())
    np.testing.assert_array_equal(reference.output.to_numpy(), expected)
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        a, b = code.host.Model(7), code.host.Model(19)
        a.control[None], b.control[None] = 3, 11
        assert a.graph_inputs()['control'] is a.control
        a.run()
        b.run()
        np.testing.assert_array_equal(a.output.to_numpy(), expected)
        np.testing.assert_array_equal(b.output.to_numpy(), np.arange(19) + 11)
        with a.graph().bind(a.graph_inputs()) as call:
            a.control[None] = 17
            call.run()
            np.testing.assert_array_equal(a.output.to_numpy(), np.arange(7) + 17)
        resources = {key for key in runtime._resources if key[0] == 'memory'}
        a.run()
        a.run()
        assert {key for key in runtime._resources if key[0] == 'memory'} == resources
    probe = tmp_path / 'whole_view_consume.py'
    probe.write_text('''
import importlib.abc, sys
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
class RejectSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise ImportError(fullname)
sys.meta_path.insert(0, RejectSource())
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    model = code.host.Model(11)
    model.control[None] = 7
    model.run()
    np.testing.assert_array_equal(model.output.to_numpy(), np.arange(11) + 7)
    with model.graph().bind(model.graph_inputs()) as call:
        model.control[None] = 19
        call.run()
        np.testing.assert_array_equal(model.output.to_numpy(), np.arange(11) + 19)
print('WHOLE_VIEW_SOURCE_FREE_OK')
''', encoding='utf8')
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        cwd=tmp_path,
        env=_package_runtime_env(resolve=False, no_bytecode=False),
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'WHOLE_VIEW_SOURCE_FREE_OK' in result.stdout


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_free_kernel_receiver_preserves_shared_code_and_instance_binding(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, FREE_RECEIVER_SOURCE)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 68  # constructor owner contracts are included in the package
    assert sys.modules["definition_fixture.model"].constructors == 0
    function = manifest["function_entries"]["definition_fixture.model.publish"]
    assert function["receiver"] == "solver" and function["parameters"] == ["gain", "solver"]
    assert len(function["owners"]) == 2
    assert len({case["symbol"] for cases in function["owners"].values() for case in cases}) == 1
    assert len([item for item in manifest["entries"].values() if item["definition"].endswith(".publish")]) == 1
    host = (tmp_path / "sdk/host/model.py").read_text()
    assert "def forward" in host and "def update" in host
    assert "solver.values[i]" not in host and "@ti.kernel" not in host
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(5), code.host.model.Derived(11)
        assert a.writes() == (a.values,)
        a.update(2)
        code.host.model.publish(gain=3, solver=b)
        with pytest.raises(TypeError):
            code.host.model.publish(3, b, solver=a)
        with pytest.raises(TypeError):
            code.host.model.publish(solver=a)
        prepared = a.graph().bind(dict(gain=4))
        b.update(7)
        prepared.run()
        prepared.close()
        np.testing.assert_array_equal(a.values.to_numpy(), 4 * (np.arange(5) + 5))
        np.testing.assert_array_equal(b.values.to_numpy(), 7 * (np.arange(11) + 11))
        with pytest.raises(ValueError, match="declared receiver"):
            code.host.model.publish(1, object())
        with load_package(runtime, tmp_path / "sdk") as other:
            with pytest.raises(ValueError, match="same package"):
                code.host.model.publish(1, other.host.Model(3))
    probe = tmp_path / "free_receiver_consume.py"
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
    a, b = code.host.Model(17), code.host.model.Derived(65)
    assert a.writes() == (a.values,)
    prepared = a.graph().bind(dict(gain=3))
    b.update(5)
    prepared.run()
    prepared.close()
    np.testing.assert_array_equal(a.values.to_numpy(), 3 * (np.arange(17) + 17))
    np.testing.assert_array_equal(b.values.to_numpy(), 5 * (np.arange(65) + 65))
print('FREE_RECEIVER_SOURCE_FREE_OK')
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
    assert "FREE_RECEIVER_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize(
    "change",
    [
        "unknown",
        "rebound",
        "uncovered",
        "starred",
        "host_starred",
        "keyword_expansion",
        "recursive_context",
        "cyclic_receiver",
        "cyclic_alias",
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_free_receiver_rejects_unproven_call_domains(tmp_path, monkeypatch, change):
    source = FREE_RECEIVER_SOURCE
    if change == "unknown":
        source = source.replace("forward(alias, gain)", "forward(object(), gain)")
    elif change == "rebound":
        source = source.replace("forward(alias, gain)", "alias = object()\n        forward(alias, gain)")
    elif change == "uncovered":
        source += "\ndef arbitrary(receiver):\n    publish(1.0, receiver)\n"
    elif change == "host_starred":
        source = source.replace("forward(alias, gain)", "forward(*unknown_arguments(), alias, gain)")
    elif change == "keyword_expansion":
        source = source.replace("publish(gain, solver=receiver)", "publish(gain, solver=receiver, **unknown_options())")
    elif change == "recursive_context":
        source = source.replace(
            "def forward(receiver, gain):", "def forward(receiver, gain):\n    forward((receiver,), gain)"
        )
    elif change == "cyclic_receiver":
        source = source.replace(
            "def forward(receiver, gain):", "def forward(receiver, gain):\n    receiver = receiver.next()"
        )
    elif change == "cyclic_alias":
        source = source.replace(
            "def forward(receiver, gain):",
            "def forward(receiver, gain):\n    other = receiver.next()\n    receiver = other.next()",
        )
    else:
        source = source.replace("publish(gain, solver=receiver)", "publish(*unknown_arguments())")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(
        ti.aot.PackageExportError, match="template input|receiver|argument sources|recursive Kernel input"
    ):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize("change", ["version", "receiver", "owner", "abi", "missing_code"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_free_receiver_rejects_malformed_contract_before_loading(tmp_path, monkeypatch, change):
    package = _source_package(tmp_path, monkeypatch, FREE_RECEIVER_SOURCE)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    function = manifest["function_entries"]["definition_fixture.model.publish"]
    if change == "version":
        manifest["version"] = 48
    elif change == "receiver":
        function["receiver"] = "missing"
    elif change == "owner":
        function["owners"]["unknown.Owner"] = next(iter(function["owners"].values()))
    elif change == "abi":
        function["parameters"][0] = "other"
    else:
        function["owners"][next(iter(function["owners"]))][0]["symbol"] = "missing"
    (tmp_path / "sdk/package.json").write_text(json.dumps(manifest), encoding="utf8")
    with Runtime(manifest["target"]) as runtime:

        def must_not_load(*args, **kwargs):
            raise AssertionError("Invalid binding reached native code loading")

        monkeypatch.setattr(runtime, "load_module", must_not_load)
        with pytest.raises(ValueError, match="receiver|numerical|format|ABI"):
            load_package(runtime, tmp_path / "sdk")
