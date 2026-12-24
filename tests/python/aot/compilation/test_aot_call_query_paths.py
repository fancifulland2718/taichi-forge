"""Query projections of kernels with independent owner parameters."""

import ast

import numpy as np
import taichi_forge as ti
from taichi_forge.aot._package_export.owners.owner_graph import OwnerGraph, _MethodInputPaths
from taichi_forge_runtime.aot import Runtime, load_package

from tests import test_utils
from tests.python.aot_package.support.fixtures import _source_package


def test_equal_input_ports_keep_forwarded_fields_and_opaque_reads():
    graph = OwnerGraph([], {}, None, field_trees={})
    identity = 'demo.__call_1'
    for node, field in zip(ast.parse("""
def read(a, b, field):
    return a.x + field[0]
def read(a, b, field):
    return b.y + field[0]
def opaque(a, b, field):
    return consume(a) + getattr(b, choose())
""").body, ('first', 'last', 'first')):
        graph.register_call_context(identity, {'a': 'Input', 'b': 'Input'}, {}, node, [('_arg_a', field)])

    schema = dict(graph.definitions[identity][2])
    paths = {name: (name,) for name in schema}
    for slot, member in (('_arg_a', 'x'), ('_arg_b', 'y'), ('_arg_a', 'first'), ('_arg_a', 'last')):
        schema[member] = dict(kind='dense_field')
        paths[member] = slot, member
    reads, unknown = graph.entry_query_paths(identity, 'read', schema, paths)
    assert not unknown and set(paths.values()) <= reads
    _, unknown = graph.entry_query_paths(identity, 'opaque', schema, paths)
    assert unknown == {('_arg_a',), ('_arg_b',)}


def test_nullable_input_alias_does_not_hide_an_escape():
    methods = {node.name: node for node in ast.parse("""
def read(self, provider):
    alias = provider
    if alias is not None:
        return alias.value
def escape(self, provider):
    alias = provider
    if alias is not None:
        return alias.value + external(alias)
""").body}
    inputs = _MethodInputPaths({'Caller': methods})
    assert inputs.parameter('Caller', 'read', 'provider') == {('value',)}
    assert inputs.parameter('Caller', 'escape', 'provider') == {(), ('value',)}


def test_method_scan_reuses_syntax_but_resolves_aliases_per_input(monkeypatch):
    methods = {node.name: node for node in ast.parse("""
def read(self, left, right):
    channel = left.child
    alias = channel
    other = right
    return alias.x + other.y
def deleted(self, port):
    alias = port
    del alias
    return alias.value
def nested(self, port):
    alias = port
    return (lambda: alias.value)()
def derived(self, port):
    return super().read(port) + port.x
""").body}
    reader = _MethodInputPaths({'Caller': methods})
    walk = ast.walk
    visited = []

    def count_walk(node):
        visited.append(node)
        return walk(node)

    with monkeypatch.context() as scoped:
        scoped.setattr(ast, 'walk', count_walk)
        assert reader.parameter('Caller', 'read', 'right') == {('y',)}
        visited.clear()
        assert reader.parameter('Caller', 'read', 'left') == {('child', 'x')}
        assert not visited
    for method in ('deleted', 'nested', 'derived'):
        assert () in reader.parameter('Caller', method, 'port')


def test_sibling_receiver_is_specific_to_the_declared_port():
    methods = {node.name: node for node in ast.parse("""
def read(self, port, data):
    return self.forward(data, port)
def forward(self, table, sampler):
    return sampler.sample(source=table)
def rebound(self, port, data):
    port = replacement
    return port.sample(data)
""").body}
    owners = {'Caller': methods, 'Opaque': {}}
    for name in ('left', 'right'):
        owners[name] = {'sample': ast.parse(f'def sample(self, source): return source.{name}').body[0]}
    reader = _MethodInputPaths(owners)

    def reads(method, kind):
        return reader._parameter('Caller', methods[method], 'data', frozenset(), (), True, (('port', kind),))

    assert reads('read', 'left') == {('left',)}
    assert reads('read', 'right') == {('right',)}
    assert reads('read', 'Opaque') == reads('rebound', 'left') == {()}
    assert reader.parameter('Caller', 'read', 'data') == {()}


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_equal_input_ports_project_only_the_selected_query(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
import taichi_forge as ti
@ti.data_oriented
class Table:
    def __init__(self, wide: bool):
        self.wide = wide
        scope = ti.experimental.ResourceScope(self)
        scope.static('wide', choices=(False, True))
        scope.values = scope.field(ti.f64 if self.wide else ti.f32, shape=())
        scope.bias = scope.field(ti.f32, shape=())
@ti.data_oriented
class Query:
    def __init__(self, table: Table = None):
        self.enabled = table is not None
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        if self.enabled:
            scope.owner_reference('table', table)
        else:
            scope.owner_reference('table', None, optional=True)
    @ti.func
    def sample(self):
        result = 0.0
        if ti.static(self.enabled):
            result += self.table.bias[None]
        return result
@ti.data_oriented
class Model:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.field(ti.f32, shape=())
    @ti.func
    def transfer(self, data: ti.template()):
        return data.sample()
    @ti.kernel
    def read(self, peer: ti.template(), query: ti.template()) -> ti.f32:
        result = self.values[None]
        if ti.static(query is not None):
            result += peer.transfer(query)
        return result
    @ti.kernel
    def full(self, peer: ti.template(), query: ti.template()) -> ti.f32:
        result = self.values[None]
        if ti.static(query.enabled):
            result += ti.cast(query.table.values[None], ti.f32)
        return result
    def evaluate(self, query: Query):
        return self.read(self, query), self.full(self, query)
""")
    output = tmp_path / 'sdk'
    manifest = ti.aot.export_package(package, output, artifact_format='bc')
    # Only full() reads Table.values. Model.values has the same leaf name.
    entries = [entry['definition'].split('.')[-1] for entry in manifest['entries'].values()]
    assert entries.count('read') == 1
    assert entries.count('full') == 3
    with Runtime(manifest['target']) as runtime, load_package(runtime, output) as code:
        model = code.host.Model()
        model.values.from_numpy(np.array(1, np.float32))
        assert model.evaluate(code.host.model.Query()) == (1, 1)
        for wide in (False, True):
            table = code.host.model.Table(wide)
            table.bias.from_numpy(np.array(3, np.float32))
            table.values.from_numpy(np.array(7, np.float64 if wide else np.float32))
            assert model.evaluate(code.host.model.Query(table)) == (4, 8)
