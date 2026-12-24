"""Host receivers, declared kernel inputs and independent numerical owners."""

import importlib
import json
import sys
import textwrap

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.owners import FREE_RECEIVER_SOURCE, INDEPENDENT_OWNER_INPUTS_SOURCE

TARGET_FIELDS_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, redirect=False):
        global constructors
        constructors += 1
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        self.arch = ti.lang.impl.current_cfg().arch
        if redirect:
            self.redirect()
        if self.arch == ti.cuda:
            extent = scope.dim('n') * 2
            scope.a = scope.field(ti.f32, shape=extent)
        else:
            extent = tuple(scope.dim(name) + 1 for name in ('n',))
            scope.a = scope.field(ti.f32, shape=extent)

    def redirect(self):
        self.arch = ti.cpu if self.arch == ti.cuda else ti.cuda

    def backend_name(self):
        return self.arch.name

    @ti.kernel
    def step(self, gain: ti.f32):
        for i in self.a:
            self.a[i] = gain * (i + self.n)
"""


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_selects_backend_resource_branches_with_runtime_guards(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, TARGET_FIELDS_SOURCE)
    manifest = ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cfg.arch)
    assert manifest["version"] == 6
    assert sys.modules["definition_fixture.model"].constructors == 0
    selections = manifest["target_selections"]["definition_fixture.model"]
    assert len(selections) == 1 and selections[0]["taken"] == (ti.cfg.arch == ti.cuda)
    expected = package.Model(7)
    expected.step(2.0)
    probe = tmp_path / "consume_target.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class NoPrivateSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoPrivateSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            a, b = code.host.Model(7), code.host.Model(19)
            for model in (a, b):
                model.step(2.0)
                count = model.n * 2 if runtime.arch == 'cuda' else model.n + 1
                assert model.a.shape == (count,)
                assert model.backend_name() == runtime.arch
                np.testing.assert_array_equal(np.frombuffer(model.a.read(), np.float32), 2 * (np.arange(count) + model.n))
            registered = set(runtime._resources)
            try:
                code.host.Model(3, redirect=True)
            except ValueError as error:
                assert 'Host backend condition changed after export' in str(error)
            else:
                raise AssertionError('Changed backend branch silently selected another layout')
            assert runtime._resources == registered
        print('TARGET_FIELDS_SOURCE_FREE_OK')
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
    assert "TARGET_FIELDS_SOURCE_FREE_OK" in result.stdout
    count = 14 if ti.cfg.arch == ti.cuda else 8
    np.testing.assert_array_equal(expected.a.to_numpy(), 2 * (np.arange(count) + 7))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_does_not_compile_other_backend_resources_or_select_model_branches(tmp_path, monkeypatch):
    source = TARGET_FIELDS_SOURCE.replace(
        "scope.a = scope.field(ti.f32, shape=extent)",
        "scope.a = scope.field(ti.f32, shape=extent, placement=None)",
        1,
    )
    package = _source_package(tmp_path, monkeypatch, source)
    ti.aot.export_package(package, tmp_path / "sdk")  # CUDA-only unsupported placement is absent.
    module = tmp_path / "definition_fixture/model.py"
    module.write_text(source.replace("if self.arch == ti.cuda:", "if n > 4:"), encoding="utf8")
    monkeypatch.delitem(sys.modules, "definition_fixture.model")
    importlib.import_module("definition_fixture.model")
    with pytest.raises(ti.aot.PackageExportError, match="unconditional declared boolean owner static"):
        ti.aot.export_package(package, tmp_path / "model_branch")
    assert not (tmp_path / "model_branch").exists()


@pytest.mark.parametrize("retained", [False, True])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_backend_private_kernel_factory_requires_a_domain_when_referenced(tmp_path, monkeypatch, retained):
    factory = """
def _cuda_update(field):
    @ti.kernel
    def update():
        field[0] = 1
    return update
"""
    source = TARGET_FIELDS_SOURCE.replace("@ti.data_oriented", factory + "\n@ti.data_oriented")
    allocation = "            scope.a = scope.field(ti.f32, shape=extent)"
    source = source.replace(allocation, allocation + "\n            self.update = _cuda_update(self.a)", 1)
    if retained:
        source += "\ndef get_factory():\n    return _cuda_update\n"
    package = _source_package(tmp_path, monkeypatch, source)
    if retained:
        with pytest.raises(ti.aot.PackageExportError, match="Cold kernel factory has no declared input domain"):
            ti.aot.export_package(package, tmp_path / "sdk")
    else:
        manifest = ti.aot.export_package(package, tmp_path / "sdk")
        assert not any("_cuda_update" in item["definition"] for item in manifest["entries"].values())


@pytest.mark.parametrize("shadow", ["frontend", "tuple_argument", "tuple_global"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_shadowed_backend_and_dimension_names(tmp_path, monkeypatch, shadow):
    source = TARGET_FIELDS_SOURCE
    if shadow == "frontend":
        source = source.replace("redirect=False):", "redirect=False, ti=None):")
        message = "shadowed frontend name"
    else:
        source = (
            source.replace("redirect=False):", "redirect=False, tuple=None):")
            if shadow == "tuple_argument"
            else "tuple = list\n" + source
        )
        message = "Field shape requires declared dimensions"
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match=message):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_external_host_selects_complete_graph_by_owners(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, FREE_RECEIVER_SOURCE)
    normal = package.Model(5)
    builder = ti.graph.GraphBuilder.for_owners(normal)
    normal.record(builder)
    builder.compile().run({'gain': 3})
    reference = normal.values.to_numpy()
    ti.aot.export_package(package, tmp_path / 'sdk')
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        first, second = code.host.Model(5), code.host.Model(11)
        builder = ti.graph.GraphBuilder.for_owners(first, second)
        for owner in (first, second):
            region = builder.create_sequential()
            owner.record(region)
            builder.append(region)
        graph = builder.compile()
        # One native Plan, including both owners and their consumer facts.
        assert len(json.loads(graph.plan.to_json())['operations']) == 2
        assert graph._prepare_ordered_replay({'gain': 3}) == (ti.lang.impl.current_cfg().arch == ti.cuda)
        graph.run({'gain': 3})
        np.testing.assert_array_equal(first.values.to_numpy(), reference)
        np.testing.assert_array_equal(second.values.to_numpy(), 3 * (np.arange(11) + 11))
        with pytest.raises(ValueError, match="submission telemetry"):
            graph.submit({'gain': 99}, telemetry=True)
        graph.submit({'gain': 7}, telemetry=False).wait()
        np.testing.assert_array_equal(first.values.to_numpy(), 7 * (np.arange(5) + 5))
        np.testing.assert_array_equal(second.values.to_numpy(), 7 * (np.arange(11) + 11))
        assert code.host.model.ti.graph.GraphBuilder.for_owners(first).package is code
        with pytest.raises(ValueError, match='loaded package'):
            code.host.model.ti.graph.GraphBuilder.for_owners(normal)
        with pytest.raises(ValueError, match='same loaded package'):
            ti.graph.GraphBuilder.for_owners(first, normal)
        with load_package(runtime, tmp_path / 'sdk') as other:
            foreign = other.host.Model(3)
            with pytest.raises(ValueError, match='same loaded package'):
                ti.graph.GraphBuilder.for_owners(first, foreign)
        with pytest.raises(RuntimeError, match='closed'):
            ti.graph.GraphBuilder.for_owners(foreign)


NUMERICAL_OWNER_CHILDREN_SOURCE = '''
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Leaf:
    def __init__(self, n):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.field(ti.f32, shape=scope.dim('n'))
    @ti.func
    def sample(self):
        return self.values[0]
@ti.data_oriented
class ScaledLeaf(Leaf):
    @ti.func
    def sample(self):
        return 2 * self.values[0]
class Unused:
    def __init__(self, n):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.field(ti.f32, shape=scope.dim('n'))
@ti.data_oriented
class SourceBase:
    def __init__(self, n, enabled, scaled, indirect, producer: Leaf):
        global constructors
        constructors += 1
        self.enabled, self.scaled, self.indirect = enabled, scaled, indirect
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        scope.static('scaled', choices=(False, True))
        scope.static('indirect', choices=(False, True))
        scope.owner_reference('producer', producer)
        if self.enabled:
            if self.scaled:
                scope.environment = ScaledLeaf(n)
            else:
                scope.environment = Leaf(n)
        else:
            scope.record('environment', None, optional=True)
        if self.indirect:
            scope.fixed_gi = Leaf(n)
        else:
            scope.record('fixed_gi', None, optional=True)
        scope.host_only = Unused(n)
    @ti.func
    def sample(self):
        return self.sample_environment()
    @ti.func
    def sample_environment(self):
        value = 1.0
        if ti.static(self.environment is not None):
            value += self.environment.sample()
        return value
    @ti.kernel
    def prepare_host_only(self):
        # This producer is exported independently, but consumers of sample()
        # must not construct its unrelated child merely to call the query.
        self.host_only.values[0] = 7.0
        self.producer.values[0] = 9.0
@ti.data_oriented
class Source(SourceBase):
    pass
@ti.func
def query(source: ti.template()):
    return source.sample()
@ti.kernel
def compose(output: ti.template(), lighting: ti.template(), gain: ti.f32):
    for i in output.values:
        value = lighting.sample()
        if ti.static(lighting.fixed_gi is not None):
            value += lighting.fixed_gi.values[0]
        output.values[i] = value * gain
@ti.data_oriented
class Model:
    def __init__(self, n):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.field(ti.f32, shape=scope.dim('n'))
    def apply(self, source: Source, gain):
        compose(self, source, gain)
    def graph(self, source: Source):
        builder = ti.graph.GraphBuilder()
        gain = ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32)
        builder.dispatch(compose, gain, template_args={'output': self, 'lighting': source})
        return builder.compile()
'''


@pytest.mark.parametrize('call_style', ['direct', 'free', 'unresolved', 'method'])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_numerical_owner_inputs_keep_used_children_without_host_tree(tmp_path, monkeypatch, call_style):
    from taichi_forge.aot._package_export.owners.owner_graph import OwnerGraph

    source_text = NUMERICAL_OWNER_CHILDREN_SOURCE
    if call_style == 'free':
        source_text = source_text.replace('value = lighting.sample()', 'value = query(lighting)')
    elif call_style == 'unresolved':
        # Preserve the complete input view for an indirect device call.
        source_text = source_text.replace('value = lighting.sample()',
                                          'dispatch = ti.static(query)\n        value = dispatch(lighting)')
    elif call_style == 'method':
        start = source_text.index('@ti.kernel\ndef compose(')
        end = source_text.index('@ti.data_oriented\nclass Model:', start)
        source_text = source_text[:start] + source_text[end:]
        source_text = source_text.replace('    def apply(self, source: Source, gain):\n        compose(self, source, gain)', '''
    @ti.func
    def relay(self, source):
        return self.nested(lighting=source)
    @ti.func
    def nested(self, lighting):
        return lighting.sample()
    @ti.kernel
    def compose(self, lighting: ti.template(), gain: ti.f32):
        for i in self.values:
            value = self.relay(lighting)
            if ti.static(lighting.fixed_gi is not None):
                value += lighting.fixed_gi.values[0]
            self.values[i] = value * gain
    def apply(self, source: Source, gain):
        self.compose(source, gain)''')
        source_text = source_text.replace("builder.dispatch(compose, gain, template_args={'output': self, 'lighting': source})",
                                          "builder.dispatch(self.compose, gain, template_args={'lighting': source})")
    package = _source_package(tmp_path, monkeypatch, source_text)
    construct = OwnerGraph.construct
    borrowed = []

    def observed(self, identity, **kwargs):
        if (kwargs.get('resource_only') and kwargs.get('numerical_paths') is not None
                and kwargs.get('path', ())[0].startswith('_arg_')):
            if call_style != 'unresolved':
                assert not identity.endswith('.Unused'), 'numerical input constructed its unrelated Host subtree'
                assert kwargs['path'][-1] != 'producer', 'query constructed its producer-only input'
            borrowed.append((identity, kwargs.get('path')))
        return construct(self, identity, **kwargs)

    monkeypatch.setattr(OwnerGraph, 'construct', observed)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert package.model.constructors == 0
    assert any(name.endswith('.ScaledLeaf') for name, _ in borrowed)
    assert any(path[-1] == 'fixed_gi' for _, path in borrowed)
    if call_style == 'unresolved':
        assert any(name.endswith('.Unused') for name, _ in borrowed)
        assert any(path[-1] == 'producer' for _, path in borrowed)
    output = package.Model(7)
    expected = []
    for enabled, scaled, indirect in ((False, False, False), (True, False, True), (True, True, True)):
        source = package.model.Source(3, enabled, scaled, indirect, package.model.Leaf(2))
        if enabled:
            source.environment.values.fill(3)
        if indirect:
            source.fixed_gi.values.fill(5)
        output.apply(source, 2)
        expected.append(output.values.to_numpy().tolist())
    probe = tmp_path / 'numerical_children_consume.py'
    probe.write_text('''
import importlib.abc, json, sys
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
class RejectSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise ImportError(fullname)
sys.meta_path.insert(0, RejectSource())
expected = json.loads(sys.argv[3])
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    output = code.host.Model(7)
    for index, (enabled, scaled, indirect) in enumerate(((False, False, False), (True, False, True), (True, True, True))):
        source = code.host.model.Source(3, enabled, scaled, indirect, code.host.model.Leaf(2))
        if enabled:
            source.environment.values.from_numpy(np.full(3, 3, dtype=np.float32))
        if indirect:
            source.fixed_gi.values.from_numpy(np.full(3, 5, dtype=np.float32))
        output.apply(source, 2)
        np.testing.assert_array_equal(output.values.to_numpy(), expected[index])
    with output.graph(source).bind(dict(gain=3)) as call:
        source.environment.values.from_numpy(np.full(3, 7, dtype=np.float32))
        source.fixed_gi.values.from_numpy(np.full(3, 11, dtype=np.float32))
        other = code.host.Model(11)
        other.apply(source, 4)
        call.run()
        np.testing.assert_array_equal(output.values.to_numpy(), np.full(7, 78))
        np.testing.assert_array_equal(other.values.to_numpy(), np.full(11, 104))
print('NUMERICAL_CHILDREN_SOURCE_FREE_OK')
''', encoding='utf8')
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        json.dumps(expected),
        cwd=tmp_path,
        env=_package_runtime_env(resolve=False, no_bytecode=False),
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'NUMERICAL_CHILDREN_SOURCE_FREE_OK' in result.stdout


DECLARED_KERNEL_INPUTS_SOURCE = '''
from typing import overload
import taichi_forge as ti
constructors = 0
Input = ti.types.ndarray(dtype=ti.f32, ndim=1)
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        global constructors
        constructors += 1
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.field(ti.f32, shape=scope.dim('n'))
    @overload
    def apply(self, source: 'Model', field: Input, gain: ti.f32): ...
    @ti.kernel
    def apply(self, source: ti.template(), field: ti.template(), gain: ti.f32):
        for i in self.values:
            self.values[i] = source.values[i % source.n] * gain + field[0]

@overload
def combine(output: Model, source: Model, field: Input, gain: ti.f32): ...
@ti.kernel
def combine(output: ti.template(), source: ti.template(), field: ti.template(), gain: ti.f32):
    for i in output.values:
        output.values[i] = source.values[i % source.n] * gain + field[0]
'''


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_uncalled_kernel_input_declarations_preserve_direct_and_graph(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, DECLARED_KERNEL_INPUTS_SOURCE)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert package.model.constructors == 0
    assert len([item for item in manifest['entries'].values()
                if item['definition'].endswith(('.Model.apply', '.combine'))]) == 2
    a, b = package.Model(7), package.Model(3)
    b.values.from_numpy(np.arange(3, dtype=np.float32) + 2)
    field = ti.field(ti.f32, shape=4)
    field.fill(3)
    a.apply(b, field, 2)
    expected = a.values.to_numpy()
    builder = ti.graph.GraphBuilder()
    gain = ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32)
    builder.dispatch(package.model.combine, gain, template_args={'output': a, 'source': b, 'field': field})
    builder.compile().run(dict(gain=2))
    np.testing.assert_array_equal(a.values.to_numpy(), expected)
    probe = tmp_path / 'declared_inputs_consume.py'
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
    a, b = code.host.Model(7), code.host.Model(3)
    b.values.from_numpy(np.arange(3, dtype=np.float32) + 2)
    field = runtime.ndarray('f32', (4,))
    field.write(np.full(4, 3, dtype=np.float32))
    a.apply(b, field, 2)
    np.testing.assert_array_equal(a.values.to_numpy(), 2 * (np.arange(7) % 3 + 2) + 3)
    ti = code.host.model.ti
    builder = ti.graph.GraphBuilder()
    gain = ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32)
    builder.dispatch(code.host.model.combine, gain, template_args={'output': a, 'source': b, 'field': field})
    with builder.compile().bind(dict(gain=4)) as call:
        b.values.from_numpy(np.full(3, 5, dtype=np.float32))
        field.write(np.full(4, 7, dtype=np.float32))
        call.run()
        np.testing.assert_array_equal(a.values.to_numpy(), np.full(7, 27))
    c = code.host.Model(11)
    c.apply(b, field, 3)
    np.testing.assert_array_equal(c.values.to_numpy(), np.full(11, 22))
    try:
        c.apply(b, runtime.ndarray('i32', (4,)), 3)
    except ValueError:
        pass
    else:
        raise AssertionError('incompatible input was admitted')
print('DECLARED_INPUTS_SOURCE_FREE_OK')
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
    assert 'DECLARED_INPUTS_SOURCE_FREE_OK' in result.stdout


@pytest.mark.parametrize('change, error', [
    (('source: Model, field: Input', 'renamed: Model, field: Input'), 'preserve implementation parameters'),
    (('source: Model, field: Input', 'source: Model, field: object'), 'declared owner or fixed array'),
    (('field: Input, gain: ti.f32): ...', 'field: Input, gain: ti.i32): ...'), 'preserve non-template'),
])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_kernel_input_declarations_reject_incompatible_signatures(tmp_path, monkeypatch, change, error):
    package = _source_package(tmp_path, monkeypatch, DECLARED_KERNEL_INPUTS_SOURCE.replace(*change))
    with pytest.raises(ValueError, match=error):
        ti.aot.export_package(package, tmp_path / 'sdk')
    assert package.model.constructors == 0


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_independent_owner_inputs_preserve_binding_and_graph(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, INDEPENDENT_OWNER_INPUTS_SOURCE)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert manifest['version'] == 91
    assert sys.modules['definition_fixture.model'].constructors == 0
    assert len([item for item in manifest['entries'].values()
                if item['definition'].endswith(('.combine', '.Model.add'))]) == 2
    ref, source = package.Model(7), package.Model(3)
    source.values.from_numpy(np.arange(3, dtype=np.float32) + 2)
    ref.update(source, 3)
    ref.update_method(source, 2)
    expected = ref.values.to_numpy()
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        a, b, c = code.host.Model(7), code.host.Model(3), code.host.Model(5)
        b.values.from_numpy(np.arange(3, dtype=np.float32) + 2)
        c.values.from_numpy(np.arange(5, dtype=np.float32) + 11)
        a.update(b, 3)
        view = next(iter(a._forge_package_function_contexts.values()))
        first_call = next(iter(view._forge_package_calls.values()))
        a.update(b, 3)
        assert next(iter(view._forge_package_calls.values())) is first_call
        assert first_call.prepared is not None
        a.update_method(b, 2)
        np.testing.assert_array_equal(a.values.to_numpy(), expected)
        prepared = a.graph(b).bind(dict(gain=4))
        a.update(c, 5)
        b.values.from_numpy(np.full(3, 9, dtype=np.float32))
        prepared.run()
        np.testing.assert_array_equal(a.values.to_numpy(), np.full(7, 45))
        prepared.close()
        # Same object in two typed slots must preserve the original alias.
        b.update_method(b, 2)
        np.testing.assert_array_equal(b.values.to_numpy(), np.full(3, 27))
        count = len(code._call_caches)
        for other in (b, c, b, c):
            a.update(other, 2)
        assert len(code._call_caches) == count
        np.testing.assert_array_equal(a.values.to_numpy(), 2 * (11 + np.arange(7) % 5) + 11)
        with pytest.raises(ValueError, match='template inputs'):
            code.host.model.combine(a, b, c.values, 1)
        with load_package(runtime, tmp_path / 'sdk') as other:
            with pytest.raises(ValueError, match='template inputs'):
                a.update(other.host.Model(3), 1)
    probe = tmp_path / 'independent_inputs_consume.py'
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
    a, b = code.host.Model(19), code.host.Model(2)
    b.values.from_numpy(np.full(2, 7, dtype=np.float32))
    a.update(b, 3)
    np.testing.assert_array_equal(a.values.to_numpy(), np.full(19, 28))
    with a.graph(b).bind(dict(gain=2)) as call:
        b.values.from_numpy(np.full(2, 11, dtype=np.float32))
        call.run()
        np.testing.assert_array_equal(a.values.to_numpy(), np.full(19, 33))
print('INDEPENDENT_INPUTS_SOURCE_FREE_OK')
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
    assert 'INDEPENDENT_INPUTS_SOURCE_FREE_OK' in result.stdout


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_independent_owner_inputs_keep_static_selection(tmp_path, monkeypatch):
    source = INDEPENDENT_OWNER_INPUTS_SOURCE.replace(
        'self.n = n', 'self.n = n\n        self.enabled = False')
    source = source.replace("scope.values = scope.field", "scope.static('enabled', choices=(False, True), kernel_only=True)\n        scope.values = scope.field")
    source = source.replace('self.values[i] += source.values[i % source.n] * gain',
                            'if ti.static(source.enabled):\n                self.values[i] += source.values[i % source.n] * gain')
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        a, b = code.host.Model(11), code.host.Model(3)
        a.values.from_numpy(np.zeros(11, dtype=np.float32))
        b.values.from_numpy(np.full(3, 7, dtype=np.float32))
        a.update_method(b, 2)
        np.testing.assert_array_equal(a.values.to_numpy(), np.zeros(11))
        b.enabled = True
        a.update_method(b, 2)
        np.testing.assert_array_equal(a.values.to_numpy(), np.full(11, 14))
        b.enabled = False
        a.update_method(b, 3)
        np.testing.assert_array_equal(a.values.to_numpy(), np.full(11, 14))


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_host_forwarder_receives_types_from_actual_call_sites(tmp_path, monkeypatch):
    source = INDEPENDENT_OWNER_INPUTS_SOURCE.replace("source: 'Model'", 'source')
    source += '''

@ti.data_oriented
class Driver:
    def __init__(self, n: int, m: int):
        scope = ti.experimental.ResourceScope(self)
        scope.output = Model(n)
        scope.input = Model(m)
    def run(self, gain):
        self.output.update(self.input, gain)
        self.output.update_method(self.input, gain)
    def graph(self):
        return self.output.graph(self.input)
'''
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        driver = code.host.model.Driver(11, 3)
        driver.input.values.from_numpy(np.full(3, 5, dtype=np.float32))
        driver.run(2)
        np.testing.assert_array_equal(driver.output.values.to_numpy(), np.full(11, 25))
        with driver.graph().bind(dict(gain=3)) as call:
            driver.input.values.from_numpy(np.full(3, 7, dtype=np.float32))
            call.run()
            np.testing.assert_array_equal(driver.output.values.to_numpy(), np.full(11, 28))


@pytest.mark.parametrize('unproven', ['another_site', 'another_receiver', 'rebound'])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_host_forwarder_requires_each_concrete_source(tmp_path, monkeypatch, unproven):
    source = INDEPENDENT_OWNER_INPUTS_SOURCE.replace("source: 'Model'", 'source')
    source += '''

@ti.data_oriented
class Driver:
    def __init__(self, n: int):
        scope = ti.experimental.ResourceScope(self)
        scope.output = Model(n)
        scope.input = Model(n)
    def run(self, gain):
        self.output.update(self.input, gain)
        self.output.update_method(self.input, gain)
    def graph(self):
        return self.output.graph(self.input)
'''
    if unproven == 'another_site':
        source += '''
    def unknown(self, source, gain):
        combine(self.output, source, source.values, gain)
'''
    elif unproven == 'another_receiver':
        source += '\nclass UncalledModel(Model):\n    pass\n'
    else:
        source = source.replace('combine(self, source, source.values, gain)',
                                'source = object()\n        combine(self, source, source.values, gain)')
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match='unproven template input'):
        ti.aot.export_package(package, tmp_path / 'sdk')
    assert not (tmp_path / 'sdk').exists()
