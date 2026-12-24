"""Host module projection, query slicing and declaration bindings."""

import ast

import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _source_package
from tests.python.aot_package.support.inventory import CYCLIC_WRITE_INVENTORY_SOURCE


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_input_syntax_reuse_keeps_contexts_and_passes_separate(tmp_path, monkeypatch):
    from taichi_forge.aot import _package
    from taichi_forge.aot._package_export.owners import function_inputs as inputs

    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace(
        'def append_step(solver, builder):\n    builder.dispatch(solver.step)',
        'def append_step(solver, builder, enabled):\n'
        '    if enabled:\n        builder.dispatch(solver.step)\n'
        '    else:\n        builder.dispatch(solver.unrelated)'
    ).replace('        append_step(self, builder)\n',
              '        append_step(self, builder, True)\n        append_step(self, builder, False)\n')
    package = _source_package(tmp_path, monkeypatch, source)
    result = _package._preflight_package(package)
    sources, imported = result[0], result[4]
    module = package.model.__name__
    owner = module + '.Model'
    tree = next(item[4] for item in sources if item[0] == module)
    helper = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'append_step')
    original = ast.dump(helper, include_attributes=True)
    built = []
    original_init = inputs._FunctionSyntax.__init__

    def initialize(self, node):
        built.append(node)
        original_init(self, node)

    monkeypatch.setattr(inputs._FunctionSyntax, '__init__', initialize)
    inventory, failures = inputs.discover(sources, imported, resource_inventory=(owner, 'record'))
    assert not failures
    assert inventory == {(owner, ('values',)), (owner, ('unused',))}
    assert sum(node is helper for node in built) == 1
    assert ast.dump(helper, include_attributes=True) == original

    # A later discovery pass must observe current source, even if the function
    # object and original AST identities remain the same.
    for node in ast.walk(helper):
        if isinstance(node, ast.Attribute) and node.attr == 'step':
            node.attr = 'unrelated'
    built.clear()
    inventory, failures = inputs.discover(sources, imported, resource_inventory=(owner, 'record'))
    assert not failures
    assert inventory == {(owner, ('unused',))}
    assert sum(node is helper for node in built) == 1
    assert package.model.constructors == 0
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == 0


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_projects_all_host_modules_before_compilation(tmp_path, monkeypatch):
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation

    package = _source_package(tmp_path, monkeypatch, '''
import taichi_forge as ti
@ti.kernel
def value(x: ti.i32) -> ti.i32:
    return x + 2
def unavailable():
    return ti.unknown_projection()
''', initializer='from .model import value\nimport taichi_forge as ti\ndef unavailable():\n    return ti.another_unknown()\n')

    def forbidden(*args, **kwargs):
        raise AssertionError('Host failure must precede numerical compilation')

    monkeypatch.setattr(PackageCompilation, 'compile', forbidden)
    with pytest.raises(ti.aot.PackageExportError, match='before numerical compilation') as failure:
        ti.aot.export_package(package, tmp_path / 'sdk')
    assert 'unknown_projection' in str(failure.value)
    assert 'another_unknown' in str(failure.value)
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == 0
    assert not (tmp_path / 'sdk').exists()


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_projects_host_once_and_binds_late_entries(tmp_path, monkeypatch):
    from collections import Counter
    from taichi_forge.aot import _package

    package = _source_package(tmp_path, monkeypatch, '''
import taichi_forge as ti
@ti.kernel
def value(x: ti.i32) -> ti.i32:
    return x + 2
class NativeOnly:
    def resize(self):
        try:
            if ti.lang.impl.current_cfg().arch == ti.vulkan:
                return ti.hardware.graphics
            else:
                raise NotImplementedError('Vulkan only')
        finally:
            self.visited = True
def diagnostics():
    return ti.runtime.stats()
''', initializer='from .model import value, NativeOnly, diagnostics\n')
    calls = Counter()
    project = _package._host_projection

    def observed(name, *args, **kwargs):
        calls[name] += 1
        return project(name, *args, **kwargs)

    monkeypatch.setattr(_package, '_host_projection', observed)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert set(calls.values()) == {1}
    assert set(calls) == set(manifest['sources'])
    assert any(item['operation'] == 'runtime.stats' for item in manifest['producer_only'])
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        assert code.host.value(17) == 19
        native = code.host.NativeOnly()
        with pytest.raises(NotImplementedError, match='Vulkan only'):
            native.resize()
        assert native.visited is True
        with pytest.raises(RuntimeError, match='ti.runtime.stats.*producer-only'):
            code.host.diagnostics()


def test_package_slices_keep_static_choice_guards_without_unrelated_domains():
    from taichi_forge.aot._package_export.resources.resource_slice import AllocationSchema

    index = AllocationSchema({
        "mode": dict(kind="static"),
        "enabled": dict(kind="static", excluded_static_pairs=[("mode", True, True)]),
        "extra": dict(kind="static"),
        "detail": dict(kind="static", excluded_static_groups=[(("enabled", "extra"), False, True)]),
        "other": dict(kind="static", excluded_static_pairs=[("mode", False, True)]),
        "work": dict(kind="dense_field", shape=[1], conditions={"detail": True}),
    })
    query, _ = index.select_query([("detail",)])
    borrowed, _ = index.select([("work",)])
    assert set(query) == {"mode", "enabled", "extra", "detail"}
    assert set(borrowed) == {*query, "work"}


def test_package_query_slice_keeps_native_groups_and_declared_dependencies():
    from taichi_forge.aot._package_export.resources.resource_slice import AllocationSchema

    schema = {
        'present': dict(kind='static'),
        'n': dict(kind='dimension'),
        'pose_mode': dict(kind='static'),
        'poses': dict(kind='ndarray', shape_policy=dict(condition='pose_mode', if_true=['n', 'n'], if_false=['n'])),
        'query': dict(kind='owner_input', conditions={'present': True}),
        'record': dict(kind='record'),
        'value': dict(kind='dense_field', path=['record', 'value'], group='cache', shape=['n']),
        'sibling': dict(kind='dense_field', group='cache', shape=['n']),
        'producer': dict(kind='dense_field', group='unrelated', shape=[10]),
        'input_present': dict(kind='value'),
        'external': dict(kind='ndarray', shape_expressions=[('dim', 'n')], input_presence_attribute='input_present'),
    }
    index = AllocationSchema(schema)
    selected, children = index.select_query([('query', 'sample'), ('record', 'value')])
    assert set(selected) == {'query', 'present', 'record', 'value', 'sibling', 'n'}
    # Query methods are numerical dependencies, not native allocation members.
    assert children == {}
    selected, children = index.select_query([('query', 'sample')], [('record', 'value')])
    assert set(selected) == {'query', 'present', 'record', 'value', 'sibling', 'n'}
    assert children == {}
    selected, _ = index.select_query([('external', 'shape')])
    assert set(selected) == {'external', 'n', 'input_present'}
    selected, _ = index.select_query([('poses',)])
    assert set(selected) == {'poses', 'n', 'pose_mode'}
    for paths in ([()], [('unknown',)], [('record',)]):
        assert index.select_query(paths) is None


def test_package_query_paths_follow_exact_helpers_and_literal_static_branches():
    import ast
    from types import ModuleType

    from taichi_forge.aot._package_export.owners.owner_graph import _MethodInputPaths

    def source(text):
        return ast.parse(text).body[0]

    module, foreign = ModuleType('query_fixture'), ModuleType('other_fixture')
    module.ti = ModuleType('forge_fixture')
    module.ti.static = object()
    module.sample = object()
    module.imported_alias = module.sample
    foreign.sample = object()
    module.foreign = foreign
    helper = source('''
def sample(owner, channel, *, gradient=None):
    if ti.static(gradient is not None and owner.mipmaps):
        return getattr(owner, channel + '_mips')[0]
    return getattr(owner, 'has_' + channel + '_texture') + getattr(owner, channel + '_values')[0]
''')
    other_helper = source('''
def sample(owner, channel):
    return owner.other_values[0]
''')
    methods = {node.name: node for node in ast.parse('''
def query(self, provider):
    return self.wrap('alpha') + sample(provider, 'base') + imported_alias(owner=provider, channel='mask')
def wrap(self, channel):
    return sample(self, channel)
def other(self, provider):
    return foreign.sample(provider, 'alpha')
def dynamic(self, provider, channel):
    return sample(provider, channel)
def unknown(self, provider):
    return external(provider)
def shadowed(self, provider, sample):
    return sample(provider, 'alpha')
def rebound(self, provider):
    provider = replacement
    return provider.values[0]
def rebound_literal(self, channel):
    channel = unknown_channel
    return sample(self, channel)
def literal_caller(self):
    return self.rebound_literal('alpha')
def keyword(self, provider):
    return self.forward(value=provider)
def forward(self, value):
    return value.depth[0]
def footprint(self, provider, gradient):
    return sample(provider, 'base', gradient=gradient)
def boolean(self, flag):
    if ti.static(flag is True):
        return self.boolean_value[0]
    else:
        return self.integer_value[0]
def recursive_literal(self, channel):
    return self.recursive_literal(channel + 'x')

def child(self):
    return self.forward(value=self.inputs.query) + sample(self.material, 'base')

def unknown_child(self):
    return external(self.inputs.query)

def child_alias(self):
    child = self.inputs.query
    again = child
    return self.forward(value=again)

def receiver_alias(self):
    owner = self
    return owner.forward(value=owner.inputs.query)

def changed_alias(self):
    child = self.inputs.query
    child = replacement
    return self.forward(value=child)

def conditional_alias(self, flag):
    if flag:
        child = self.inputs.query
    return self.forward(value=child)

def unknown_alias(self):
    child = self.inputs.query
    return external(child)
''').body}
    nodes = [*methods.values(), helper, other_helper]
    reader = _MethodInputPaths(
        {'Owner': methods}, {id(node): module for node in nodes},
        {id(module.sample): helper, id(foreign.sample): other_helper}, module.ti.static)
    assert reader.parameter('Owner', 'query', 'self') == {('has_alpha_texture',), ('alpha_values',)}
    assert reader.parameter('Owner', 'query', 'provider') == {
        ('has_base_texture',), ('base_values',), ('has_mask_texture',), ('mask_values',)}
    assert reader.parameter('Owner', 'other', 'provider') == {('other_values',)}
    assert reader.parameter('Owner', 'keyword', 'provider') == {('depth',)}
    assert reader.parameter('Owner', 'child', 'self') == {
        ('inputs', 'query', 'depth'), ('material', 'has_base_texture'), ('material', 'base_values')}
    assert reader.parameter('Owner', 'unknown_child', 'self') == {('inputs', 'query')}
    for method in ('child_alias', 'receiver_alias'):
        assert reader.parameter('Owner', method, 'self') == {('inputs', 'query', 'depth')}
    for method in ('changed_alias', 'conditional_alias', 'unknown_alias'):
        assert ('inputs', 'query') in reader.parameter('Owner', method, 'self')
    assert reader.parameter('Owner', 'footprint', 'provider') == {
        ('mipmaps',), ('base_mips',), ('has_base_texture',), ('base_values',)}
    assert reader.parameter('Owner', 'boolean', 'self', literals=(('flag', True),)) == {('boolean_value',)}
    assert reader.parameter('Owner', 'boolean', 'self', literals=(('flag', 1),)) == {('integer_value',)}
    assert () in reader.parameter('Owner', 'recursive_literal', 'self', literals=(('channel', ''),))
    for method, parameter in [('dynamic', 'provider'), ('unknown', 'provider'), ('shadowed', 'provider'),
                              ('rebound', 'provider'), ('literal_caller', 'self')]:
        assert () in reader.parameter('Owner', method, parameter)


def test_package_declaration_imports_follow_current_bindings():
    import ast
    from types import ModuleType

    from taichi_forge.aot._package_export.owners.function_inputs import reuse_declaration_syntax, source_function_namespace

    def entry(shadow):
        pass

    tree = ast.parse("def entry(shadow):\n from target_module import query, other as shadow").body[0]
    target = ModuleType("target_module")
    target.query, target.other = object(), object()
    with reuse_declaration_syntax():
        namespace = source_function_namespace(entry, tree, {"target_module": target})
        assert namespace["query"] is target.query and "shadow" not in namespace
        target.query = object()
        assert source_function_namespace(entry, tree, {"target_module": target})["query"] is target.query
        assert "query" not in source_function_namespace(entry, tree, {})


def test_package_source_iterations_preserve_call_sites():
    import ast

    from taichi_forge.aot._package_export.owners.function_inputs import _InventoryIteration
    from taichi_forge.aot._package_export.sources.source_sequences import SourceSequences

    projector = SourceSequences([], {}, inventory=True)
    source = ast.parse("submit(item, poll())").body[0]
    first, second = (
        _InventoryIteration(projector, {"item": ast.Constant(item)}).visit(source)
        for item in (1, 2)
    )
    assert isinstance(source.value.args[0], ast.Name)
    assert [part.value.args[0].value for part in (first, second)] == [1, 2]

    def calls(tree):
        return tree.value, tree.value.args[1]

    for original, left, right in zip(calls(source), calls(first), calls(second)):
        assert left is not right and left._package_call_site == right._package_call_site == id(original)
        assert not hasattr(original, "_package_call_site")


def test_package_inventory_branches_copy_nested_mutable_aliases():
    import ast

    from taichi_forge.aot._package_export.sources.source_sequences import Sequence, SourceSequences

    item = ast.Name("value", ast.Load())
    shared = Sequence([item], mutable=True)
    env = {"direct": shared, "nested": Sequence([shared])}
    branch = SourceSequences.fork_environment(env)
    branch["nested"].values[0].values.append(ast.Constant(3))
    assert branch["direct"] is branch["nested"].values[0]
    assert len(branch["direct"].values) == 2 and shared.values == [item]


def test_package_method_declarations_follow_transitive_sources_and_live_bindings(monkeypatch):
    import ast
    from types import ModuleType, SimpleNamespace

    from taichi_forge.aot._package_export.owners.owner_graph import _MethodDeclarationCache, _MethodInputPaths

    module = ModuleType("owner_module")
    module.library = ModuleType("query_library")
    module.library.query = object()

    def analyze(previous, leaf, *, expect_hit=False):
        entry = ast.parse("def entry(self): return self.helper()").body[0]
        helper = ast.parse("def helper(self): return library.query(self)").body[0]
        target = ast.parse(leaf).body[0]
        reader = _MethodInputPaths({"Owner": {"entry": entry, "helper": helper}},
                                   {id(n): module for n in (entry, helper, target)},
                                   {id(module.library.query): target}, object())
        expected = reader.parameter("Owner", "entry", "self")
        reader.cache.clear()
        if expect_hit:
            monkeypatch.setattr(reader, "parameter", lambda *args: pytest.fail("repeated method analysis"))
        store = SimpleNamespace(previous={"method_inputs": previous}, method_inputs={})
        result = _MethodDeclarationCache(store, reader).parameters("Owner", "entry", entry, ["self"])
        assert result == {"self": expected}
        return store.method_inputs, expected

    original = "def query(owner): return getattr(owner, 'depth')"
    first, paths = analyze({}, original)
    assert paths == {("depth",)}
    analyze(first, original, expect_hit=True)
    changed, paths = analyze(first, original.replace("depth", "normal"))
    assert paths == {("normal",)} and first.keys().isdisjoint(changed)
    module.getattr = None
    shadowed, paths = analyze(first, original)
    assert paths == {()} and first.keys().isdisjoint(shadowed)


def test_package_entry_query_paths_respect_selected_owner_and_unknown_override():
    from taichi_forge.aot._package_export.owners.owner_graph import OwnerGraph

    graph = object.__new__(OwnerGraph)
    graph.module = None
    graph._device_methods = {
        'Root': {'entry': {('query', 'read'), ('other', 'value')}},
        'First': {'read': {('value',)}},
        'Second': {'read': {('different',)}},
        'HostOverride': {},
    }
    schema = {
        'query': dict(kind='owner_input', owner_type='First'),
        'value': dict(kind='dense_field'),
        'different': dict(kind='dense_field'),
        'other': dict(kind='owner_input', owner_type='First'),
        'other_value': dict(kind='dense_field'),
    }
    paths = {'query': ('query',), 'value': ('query', 'value'), 'different': ('query', 'different'),
             'other': ('other',), 'other_value': ('other', 'value')}
    reads, unknown = graph.entry_query_paths('Root', 'entry', schema, paths)
    assert ('query', 'value') in reads and ('query', 'different') not in reads and not unknown
    schema['query']['owner_type'] = 'Second'
    reads, unknown = graph.entry_query_paths('Root', 'entry', schema, paths)
    assert ('query', 'different') in reads and ('query', 'value') not in reads and not unknown
    schema['query']['owner_type'] = 'HostOverride'
    reads, unknown = graph.entry_query_paths('Root', 'entry', schema, paths)
    assert ('other', 'value') in reads and unknown == {('query',)}
    assert graph.entry_query_paths('Root', 'unresolved', schema, paths) is None
