"""A declared model predicate is resolved at Prepare, including through an imported helper."""

import json

import pytest
import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime, load_package
from taichi_forge_runtime.aot._package_manifest import decode_manifest

from tests import test_utils
from tests.python.test_aot_package import _source_package


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_renamed_helper_assertion_checks_only_the_selected_plan(tmp_path, monkeypatch):
    helper = """
import taichi_forge as ti

@ti.func
def opaque_only(model: ti.template(), x: ti.i32) -> ti.i32:
    ti.static_assert(not model.transparent, "Expected an opaque surface")
    return x + 4
"""
    source = """
import taichi_forge as ti
from .helpers import opaque_only as contribution

@ti.data_oriented
class Model:
    def __init__(self, enabled: bool, transparent: bool):
        self.enabled, self.transparent = enabled, transparent
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        scope.static('transparent', choices=(False, True))
        scope.out = scope.field(ti.i32, shape=(), initialization='zero')

    @ti.kernel
    def step(self):
        result = 2
        if ti.static(self.enabled):
            result = contribution(self, result)
        self.out[None] = result

    def graph(self):
        graph = ti.graph.GraphBuilder()
        graph.dispatch(self.step)
        return graph.compile()
"""
    package = _source_package(tmp_path, monkeypatch, source, extra_modules={'helpers': helper})
    normal = package.Model(False, True)
    normal.step()
    assert normal.out[None] == 2
    with pytest.raises(ti.TaichiCompilationError, match="Expected an opaque surface"):
        package.Model(True, True).step()
    path = tmp_path / 'sdk'
    ti.aot.export_package(package, path, artifact_format='unified-bitcode-library')
    manifest = decode_manifest(json.loads((path / 'package.json').read_bytes())['base'])
    steps = [entry for entry in manifest['entries'].values() if entry['definition'].endswith("Model.step")]
    assert len(steps) == 1
    assert {item['name'] for item in steps[0]['captures'] if item.get('prepare_static')} == {'enabled', 'transparent'}
    ti.reset()
    with Runtime('x64') as runtime, load_package(runtime, path) as code:
        model = code.host.Model(False, True)
        model.step()
        assert model.out.to_numpy() == 2
        graph = model.graph()
        previous = graph.bind({})
        model.enabled = True
        with pytest.raises(ValueError, match="Expected an opaque surface"):
            model.step()
        with pytest.raises(ValueError, match="Expected an opaque surface"):
            model.graph().bind({})
        assert model.out.to_numpy() == 2
        model.transparent = False
        model.step()
        assert model.out.to_numpy() == 6
        previous.run()
        assert model.out.to_numpy() == 2
        model.graph().bind({}).run()
        assert model.out.to_numpy() == 6


@pytest.mark.parametrize("condition", ["False", "live > 0"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unconditional_failure_and_live_assertions_do_not_become_plan_guards(tmp_path, monkeypatch, condition):
    source = f'''
import taichi_forge as ti
@ti.kernel
def step(live: ti.i32) -> ti.i32:
    ti.static_assert({condition}, "Invalid invariant")
    return live
'''
    package = _source_package(tmp_path, monkeypatch, source, initializer='from .model import step\n')
    with pytest.raises(ti.aot.PackageExportError, match='Invalid invariant|non-static condition'):
        ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc')
