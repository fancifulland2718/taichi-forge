"""An absent inline argument and a guarded Field have different sources of presence."""

import numpy as np
import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime, load_package

from tests import test_utils
from tests.python.aot_package.support.fixtures import _source_package
from tests.python.aot_package.support.resources import _resource_context_fixture


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_absent_inline_arguments_preserve_none_and_value_semantics(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
import taichi_forge as ti
@ti.func
def sample(basis=None):
    result = 4.0
    if ti.static(basis is not None):
        basis[0] += 3.0
        result = basis[0]
    return result
@ti.func
def forward(value=None):
    return sample(value)
@ti.func
def offset(y=None):
    if ti.static(y is None):
        y = 3.0
    y += 1.0
    return y
@ti.kernel
def absent() -> ti.f32:
    return sample() + forward(None) + forward() + offset() + offset(6.)
@ti.kernel
def present(value: ti.types.vector(2, ti.f32)) -> ti.f32:
    return forward(value) + value[0]
""", initializer='from .model import absent, present\n')
    assert package.absent() == 23
    assert package.present(ti.Vector([5., 3.])) == 13
    output = tmp_path / 'sdk'
    ti.aot.export_package(package, output, artifact_format='unified-bitcode-library')
    ti.reset()
    with Runtime('x64') as runtime, load_package(runtime, output) as code:
        for x in (5., -2.):
            assert code.host.absent() == 23
            assert code.host.present([x, 3.]) == 2 * x + 3


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_none_test_on_a_field_uses_its_declared_presence(tmp_path, monkeypatch):
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model="""
import taichi_forge as ti
from resource_contexts import resource_group
@ti.data_oriented
class Table:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.weights = None
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        if self.enabled:
            with resource_group(self, 'optional', initialization='zero') as block:
                block.weights = block.field(ti.f32, shape=())
@ti.data_oriented
class Model:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.bias = scope.field(ti.f32, shape=(), initialization='zero')
    @ti.kernel
    def read(self, table: ti.template()) -> ti.f32:
        result = self.bias[None]
        if ti.static(table.weights is not None):
            result += table.weights[None]
        if ti.static(None is table.weights):
            result -= 1
        return result
    def apply(self, table: Table):
        return self.read(table)
""")
    output = tmp_path / 'sdk'
    manifest = ti.aot.export_package(package, output, artifact_format='bc')
    assert sum(e['definition'].endswith('Model.read') for e in manifest['entries'].values()) == 1
    with Runtime('x64') as runtime, load_package(runtime, output) as code:
        owner = code.host.Model()
        for enabled in (False, True, False):
            table = code.host.model.Table(enabled)
            if enabled:
                table.weights.from_numpy(np.array(5., np.float32))
            assert owner.apply(table) == (5 if enabled else -1)
