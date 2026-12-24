"""Prepared static value choices and receiver-specific analysis."""

import ast

import numpy as np
import taichi_forge as ti
from taichi_forge.aot._package_export.compilation.static import StaticPreparation
from taichi_forge.tools._compiled_host import decorator_resolver
from taichi_forge_runtime.aot import Runtime, load_package

from tests import test_utils
from tests.python.aot_package.support.fixtures import _source_package


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, vk_api_version="1.3")
def test_terminal_static_values_share_code_and_preserve_effects(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, fast: bool, bump: bool, mode: int):
        self.fast, self.bump, self.mode = fast, bump, mode
        scope = ti.experimental.ResourceScope(self)
        scope.static('fast', choices=(False, True))
        scope.static('bump', choices=(False, True))
        scope.static('mode', choices=(0, 1, 2, 3), kernel_only=True)
        scope.out = scope.field(ti.f32, shape=8)
        scope.visits = scope.field(ti.i32, shape=8, initialization='zero')

    @ti.func
    def choose(self, x):
        if ti.static(self.bump):
            return x * 2
        return x + 1

    @ti.func
    def shade(self, i, x) -> ti.math.vec3:
        if ti.static(self.fast):
            self.visits[i] += 1
            return ti.Vector([x, x, 3.0])
        self.visits[i] += 4
        color = ti.Vector([x, x, 2.0])
        for j in range(3):
            color[j] += j
        return color

    @ti.func
    def bias(self, i) -> ti.f32:
        if ti.static(self.bump):
            return i
        else:
            return 0.5

    @ti.kernel
    def step(self, value: ti.i32):
        for i in range(8):
            mode = ti.cast(ti.static(self.mode), ti.i32)
            x = ti.cast(self.choose(value + i + mode), ti.f32)
            self.out[i] = self.shade(i, x).sum() + self.bias(i)
""")
    root = tmp_path / 'sdk'
    fmt = 'bc-library' if ti.cfg.arch == ti.cuda else 'bc' if ti.cfg.arch == ti.cpu else None
    manifest = ti.aot.export_package(package, root, artifact_format=fmt)
    entries = [item for item in manifest['entries'].values() if item['definition'].endswith('.Model.step')]
    assert len(entries) == 1
    assert {slot['name'] for slot in entries[0]['captures'] if 'prepare_static' in slot} == {'fast', 'bump', 'mode'}
    with Runtime(manifest['target']) as runtime, load_package(runtime, root) as code:
        loaded = code.host.Model(False, False, 0)
        total = 0
        for fast, bump in ((False, False), (True, False), (True, True), (False, True), (False, False)):
            loaded.fast, loaded.bump = fast, bump
            loaded.mode = 2 * int(fast) + int(bump)
            jit = package.Model(fast, bump, loaded.mode)
            for value in (3, -7):
                jit.step(value)
                loaded.step(value)
                total += 1 if fast else 4
                np.testing.assert_array_equal(loaded.out.to_numpy(), jit.out.to_numpy())
                np.testing.assert_array_equal(loaded.visits.to_numpy(), np.full(8, total))


def test_typed_owner_arguments_follow_real_method_receivers():
    source = """import taichi_forge as ti
class Numeric:
    @ti.func
    def shade(self):
        x = 0
        if ti.static(self.mode):
            x += 1
        return x
class Layout:
    @ti.func
    def shade(self):
        return ti.Vector.zero(ti.i32, self.mode)
class Reader:
    @ti.func
    def draw(self, light):
        return light.shade()
    @ti.kernel
    def run(self, owner: ti.template()):
        return self.draw(light=owner)
    @ti.kernel
    def indirect(self, owner: ti.template()):
        return self.draw(owner)
"""
    tree = ast.parse(source)
    proof = StaticPreparation(
        [('model', None, None, source, tree, decorator_resolver(tree), None, None)],
        method_implementations={f'model.{name}': {method: f'model.{name}.{method}'}
                                for name, method in [('Reader', 'draw'), ('Numeric', 'shade'), ('Layout', 'shade')]},
    )
    inputs = {('_arg_self',): 'model.Reader', ('_arg_owner',): 'model.Numeric'}
    for entry in ('model.Reader.run', 'model.Reader.indirect'):
        assert proof.entry_uses(entry, inputs)['mode'] == {'prepare_condition'}
        assert proof.entry_uses(entry, {('_arg_self',): 'model.Reader'})['mode'] != {'prepare_condition'}
        assert proof.entry_uses(entry, {**inputs, ('_arg_owner',): 'model.Layout'})['mode'] != {'prepare_condition'}
