"""Discovery of helpers, declarations and static dependencies."""

import ast
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _source_package


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_constant_divisor_field_witness_preserves_consumer_dimensions(tmp_path, monkeypatch):
    source = '''
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, wrong=False):
        global constructors
        constructors += 1
        self.n = n
        self.half = n // 2
        self.rows = self.half // 3 + int(wrong)
        scope = ti.experimental.ResourceScope(self)
        half = scope.derived_dim('half', scope.dim('n') // 2)
        rows = scope.derived_dim('rows', half // 3)
        scope.output = scope.field(ti.i32, shape=(rows, scope.dim('n')))
        scope.intermediate = scope.field(ti.i32, shape=half)
    @ti.kernel
    def step(self, gain: ti.i32):
        for i, j in self.output:
            self.output[i, j] = i * self.n + j + gain
        for i in self.intermediate:
            self.intermediate[i] = i + self.rows
'''
    package = _source_package(tmp_path, monkeypatch, source)
    arch = ti.cfg.arch.name
    manifest = ti.aot.export_package(package.model, tmp_path/'sdk',
        **({'artifact_format': 'bc-library'} if arch == 'cuda' else {}))
    assert package.model.constructors == 0
    assert len(manifest['entries']) == 1
    with Runtime(arch) as runtime, load_package(runtime, tmp_path/'sdk') as code:
        models = [(package.Model(n), code.host.Model(n)) for n in (12, 29)]
        for gain in (3, 17):
            for original, loaded in reversed(models):
                original.step(gain)
                loaded.step(gain)
                assert loaded.output.shape == (loaded.n // 6, loaded.n)
                np.testing.assert_array_equal(loaded.output.to_numpy(), original.output.to_numpy())
                np.testing.assert_array_equal(loaded.intermediate.to_numpy(), original.intermediate.to_numpy())
        registered = set(runtime._resources)
        for n, wrong in ((1, False), (12, True)):
            with pytest.raises((ValueError, RuntimeError), match='positive i32|does not match'):
                code.host.Model(n, wrong)
            assert set(runtime._resources) == registered


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_extent_tuple_projection_keeps_consumer_dimensions(tmp_path, monkeypatch):
    source = '''
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n, m):
        self.n, self.m = n, m
        scope = ti.experimental.ResourceScope(self)
        tiles = tuple((scope.dim(name) + 7) // 8 for name in ('n', 'm'))
        scope.output = scope.field(ti.i32, shape=tiles[0] * tiles[-1])
    @ti.kernel
    def step(self, value: ti.i32):
        for i in self.output:
            self.output[i] = i + value
'''
    package = _source_package(tmp_path, monkeypatch, source)
    arch = ti.cfg.arch.name
    ti.aot.export_package(package.model, tmp_path / 'sdk',
        **({'artifact_format': 'bc-library'} if arch == 'cuda' else {}))
    with Runtime(arch) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for n, m in ((9, 17), (33, 7)):
            original, loaded = package.Model(n, m), code.host.Model(n, m)
            for value in (3, 19):
                original.step(value)
                loaded.step(value)
                assert loaded.output.shape == (((n + 7) // 8) * ((m + 7) // 8),)
                np.testing.assert_array_equal(loaded.output.to_numpy(), original.output.to_numpy())


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('index', ['2', '-3', 'n', 'True'])
def test_package_extent_tuple_projection_rejects_unproven_index(tmp_path, monkeypatch, index):
    package = _source_package(tmp_path, monkeypatch, '''
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n, m):
        self.n, self.m = n, m
        scope = ti.experimental.ResourceScope(self)
        axes = (scope.dim('n'), scope.dim('m'))
        scope.output = scope.field(ti.i32, shape=axes[INDEX])
    @ti.kernel
    def clear(self):
        for i in self.output:
            self.output[i] = 0
'''.replace('INDEX', index))
    before = ti.lang.impl.get_runtime().get_num_compiled_functions()
    with pytest.raises(ti.aot.PackageExportError, match='shape requires declared dimensions'):
        ti.aot.export_package(package.model, tmp_path / 'sdk')
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == before


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_type_only_import_does_not_enter_runtime_closure(tmp_path, monkeypatch):
    source_root = tmp_path / 'src'
    source_root.mkdir()
    package = _source_package(source_root, monkeypatch, '''
from typing import TYPE_CHECKING
import taichi_forge as ti
if TYPE_CHECKING:
    from .type_only import Simulator
def describe(value: 'Simulator | None' = None):
    return value is None
@ti.kernel
def increment(value: ti.i32) -> ti.i32:
    return value + 1
''', initializer="from .model import increment\n",
        extra_modules={"type_only": "raise RuntimeError('Type-only module must not be imported or compiled')\n"})
    manifest = ti.aot.export_package(package.model, tmp_path/'sdk', source_root=source_root)
    assert 'definition_fixture.type_only' not in manifest['sources']
    assert 'definition_fixture.type_only' not in sys.modules
    with Runtime('cpu') as runtime, load_package(runtime, tmp_path/'sdk') as code:
        assert code.module('definition_fixture.model').describe()
        assert code.module('definition_fixture.model').increment(7) == 8


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_selects_only_reachable_static_inputs(tmp_path, monkeypatch):
    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, mode: int, child: bool):
        self.n, self.z_mode, self.a_child = n, mode, child
        s = ti.experimental.ResourceScope(self)
        s.static('z_mode', choices=(0, 1, 2))
        s.static('a_child', choices=(False, True))
        s.out = s.field(ti.i32, shape=s.dim('n'))
    @ti.kernel
    def step(self):
        for i in range(self.n):
            if ti.static(self.z_mode == 0):
                self.out[i] = 1
            elif ti.static(self.z_mode == 1):
                if ti.static(self.a_child):
                    self.out[i] = 3
                else:
                    self.out[i] = 2
            else:
                self.out[i] = 4
'''
    package = _source_package(tmp_path, monkeypatch, source)
    output = tmp_path / 'sdk'
    manifest = ti.aot.export_package(package, output)
    assert sum(e["definition"].endswith(".Model.step") for e in manifest["entries"].values()) == 1
    assert not manifest["entry_families"]
    assert manifest["version"] >= 107
    runtime = ti.lang.impl.get_runtime()
    if ti.cfg.arch == ti.vulkan:
        assert not runtime._pending_aot_snode_trees
    else:
        assert runtime._pending_aot_snode_trees
        assert runtime.prog._debug_snode_runtime_directory_stats()["active_tree_count"] == 0
    with Runtime(manifest['target']) as runtime, load_package(runtime, output) as code:
        for mode, child in ((0, False), (1, False), (1, True), (2, True)):
            jit, aot = package.model.Model(3, mode, child), code.host.Model(3, mode, child)
            if mode != 1:
                del jit.a_child
                del aot.a_child
            jit.step()
            aot.step()
            np.testing.assert_array_equal(aot.out.to_numpy(), jit.out.to_numpy())
        # The cached guard must observe the selector even while the child
        # is absent. A prepared graph keeps its own original snapshot.
        aot = code.host.Model(3, 0, False)
        del aot.a_child
        step = aot.step
        step()
        step()
        builder = code.graph_builder()
        builder.dispatch(aot.step)
        with builder.compile().bind({}) as prepared:
            aot.z_mode = 1
            with pytest.raises(AttributeError, match='a_child'):
                step()
            aot.a_child = True
            step()
            np.testing.assert_array_equal(aot.out.to_numpy(), [3] * 3)
            prepared.run()
            np.testing.assert_array_equal(aot.out.to_numpy(), [1] * 3)
        aot.z_mode = 2
        del aot.a_child
        step()
        np.testing.assert_array_equal(aot.out.to_numpy(), [4] * 3)
        aot = code.host.Model(3, 1, False)
        del aot.a_child
        with pytest.raises(AttributeError, match='a_child'):
            aot.step()
        aot.a_child = 123
        with pytest.raises(ValueError, match='outside its declared package domain'):
            aot.step()


@test_utils.test(arch=ti.cpu, offline_cache=True)
def test_package_cache_rejects_static_variants_before_decode(tmp_path, monkeypatch, capsys):
    from taichi_forge.aot._package_export.compilation import capture_cache as _package_capture_cache

    ti.lang.impl.current_cfg().offline_cache_file_path = str(tmp_path / "native")
    source = """import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, count: int):
        self.count = count
        ti.experimental.ResourceScope(self).static('count', choices=(1, 2, 3, 4))
    @ti.kernel
    def run(self, x: ti.i32) -> ti.i32:
        value = x
        for i in ti.static(range(self.count)):
            value += i + 1
        return value
"""
    module = _source_package(tmp_path, monkeypatch, source).model
    cache = tmp_path / "cache"
    ti.aot.export_package(module, tmp_path / "seed", artifact_format="bc", build_cache=cache)
    index = cache / "latest.json"
    seed = index.read_bytes()
    decoded = []
    thaw = _package_capture_cache.thaw

    def track(facts, *args, **kwargs):
        decoded.append(facts["maps"]["static"])
        return thaw(facts, *args, **kwargs)

    monkeypatch.setattr(_package_capture_cache, "thaw", track)
    for mode in ("family", "indexed", "permissive", "legacy", "missing_object"):
        history = json.loads(seed)
        # A family receipt chooses the right symbol directly, even for
        # permissive headers. Exercise the independent index without it.
        if mode in ("indexed", "permissive", "legacy"):
            history.pop("entry_families")
        else:
            assert history["entry_families"]
        bucket, = history["captures"].values()
        assert len(bucket) == 4
        # Visit the wrong branch first. A permissive or missing header must
        # still leave the decoded object's authoritative match in force.
        for symbol, record in reversed(list(bucket.items())):
            if mode == "permissive":
                record["variant"][3] = []
            elif mode == "legacy":
                del record["variant"]
            bucket[symbol] = bucket.pop(symbol)
        index.write_text(json.dumps(history), encoding="utf8")
        Path(module.__file__).write_text(source + "\n# " + mode, encoding="utf8")
        decoded.clear()
        output = tmp_path / mode
        with monkeypatch.context() as patch:
            if mode == "missing_object":
                from taichi_forge.aot._package_export.compilation.build_cache import PackageBuildCache

                patch.setenv("TI_AOT_BUILD_LOG", "1")

                attempted = []

                def miss(self, builder, symbol, native, tree_ids=None):
                    attempted.append(symbol)
                    return False

                patch.setattr(PackageBuildCache, "_restore_native", miss)
            ti.aot.export_package(module, output, artifact_format="bc", build_cache=cache)
        if mode == "missing_object":
            assert len(attempted) == len(set(attempted)) == 4
            assert "restored native capture objects: 0/4" in capsys.readouterr().err
        if mode in ("family", "indexed", "missing_object"):
            assert len(decoded) == 4
            assert sorted(values[0][1][1] for values in decoded) == [1, 2, 3, 4]
        else:
            assert len(decoded) > 4
        with Runtime("cpu") as runtime, load_package(runtime, output) as package:
            for count in range(1, 5):
                assert package.host.Model(count).run(5) == 5 + count * (count + 1) // 2


@test_utils.test(arch=ti.cuda, offline_cache=False)
@pytest.mark.parametrize('value_kind', ['scalar', 'vector', 'struct', 'model_tensor', 'nested_tuple'])
def test_package_library_keeps_local_template_references_inline(tmp_path, monkeypatch, value_kind):
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation

    initialization, member = {
        'scalar': ('cursor = i', 'cursor'),
        'vector': ('cursor = ti.Vector([i, 0])', 'cursor[0]'),
        'struct': ('cursor = ti.Struct(value=i)', 'cursor.value'),
        'model_tensor': ('cursor = ti.Vector.zero(ti.i32, self.width)\n            cursor[0] = i', 'cursor[0]'),
        'nested_tuple': ('cursor = ((ti.Vector([i, 0]),),)', 'cursor[0][0][0]'),
    }[value_kind]
    source = '''import taichi_forge as ti
@ti.func
def advance(cursor: ti.template(), amount: ti.i32):
    MEMBER += amount
@ti.data_oriented
class Model:
    def __init__(self, n: int, width: int):
        self.n, self.width = n, width
        s = ti.experimental.ResourceScope(self)
        s.dim('width')
        s.out = s.field(ti.i32, shape=s.dim('n'))
    @ti.kernel
    def step(self, amount: ti.i32):
        for i in range(self.n):
            INITIALIZATION
            advance(cursor, amount)
            advance(cursor, amount)
            self.out[i] = MEMBER
'''.replace('INITIALIZATION', initialization).replace('MEMBER', member)
    seen = []
    original = PackageCompilation.library_function

    def observe(compilation, function, args, **kwargs):
        promoted = original(compilation, function, args, **kwargs)
        if function.func.__name__ == 'advance':
            seen.append(True)
            assert promoted is None, 'Caller-local template reference escaped its function ABI'
        return promoted

    monkeypatch.setattr(PackageCompilation, 'library_function', observe)
    package = _source_package(tmp_path, monkeypatch, source)
    output = tmp_path / 'sdk'
    ti.aot.export_package(package, output, artifact_format='bc-library')
    assert seen
    with Runtime('cuda') as runtime, load_package(runtime, output) as code:
        for n, width in ((3, 2), (7, 5)):
            jit, aot = package.model.Model(n, width), code.host.Model(n, width)
            for amount in (3, 9):
                jit.step(amount)
                aot.step(amount)
                expected = np.arange(n) + amount * 2
                np.testing.assert_array_equal(jit.out.to_numpy(), expected)
                np.testing.assert_array_equal(aot.out.to_numpy(), expected)


@test_utils.test(arch=ti.cuda, offline_cache=False)
@pytest.mark.parametrize('model_shape', [False, True])
def test_package_library_keeps_shared_array_templates_inline(tmp_path, monkeypatch, model_shape):
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation
    from taichi_forge.lang.simt.block import SharedArray

    source = '''import taichi_forge as ti
@ti.func
def write(tile: ti.template(), index: ti.i32, value: ti.i32):
    tile[index] = value
@ti.data_oriented
class Model:
    def __init__(self, n: int, width: int):
        self.n, self.width = n, width
        s = ti.experimental.ResourceScope(self)
        s.dim('width')
        s.out = s.field(ti.i32, shape=s.dim('n'))
    @ti.kernel
    def step(self, amount: ti.i32):
        ti.loop_config(block_dim=128)
        for i in range(self.n):
            tile = ti.simt.block.SharedArray((WIDTH,), ti.i32)
            write(tile, i % 128, i + amount)
            ti.simt.block.sync()
            self.out[i] = tile[(i + 1) % 128]
'''.replace('WIDTH', 'self.width' if model_shape else '128')
    seen = []
    original = PackageCompilation.library_function

    def observe(compilation, function, args, **kwargs):
        promoted = original(compilation, function, args, **kwargs)
        if function.func.__name__ == 'write' and isinstance(args[0], SharedArray):
            seen.append(True)
            assert promoted is None
        return promoted

    monkeypatch.setattr(PackageCompilation, 'library_function', observe)
    package = _source_package(tmp_path, monkeypatch, source)
    output = tmp_path / 'sdk'
    ti.aot.export_package(package, output, artifact_format='bc-library')
    assert seen
    with Runtime('cuda') as runtime, load_package(runtime, output) as code:
        for n, width in ((128, 128), (256, 256)):
            jit, aot = package.model.Model(n, width), code.host.Model(n, width)
            for amount in (3, 9):
                jit.step(amount)
                aot.step(amount)
                np.testing.assert_array_equal(aot.out.to_numpy(), jit.out.to_numpy())


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_library_keeps_transitive_task_context_inline(tmp_path, monkeypatch):
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation

    source = '''import taichi_forge as ti
@ti.data_oriented
class Scalar:
    def __init__(self, n: int):
        self.n = n
        s = ti.experimental.ResourceScope(self)
        s.out = s.field(ti.i32, shape=s.dim('n'))
    @ti.func
    def leaf(self, x: ti.i32, amount: ti.i32) -> ti.i32:
        return x - amount
    @ti.func
    def wrapper(self, x: ti.i32, amount: ti.i32) -> ti.i32:
        return self.leaf(x, amount)
    @ti.kernel
    def step(self, amount: ti.i32):
        for i in range(self.n):
            self.out[i] = self.wrapper(i, amount)

@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        s = ti.experimental.ResourceScope(self)
        s.scratch = s.field(ti.i32, shape=s.dim('n'))
        s.out = s.field(ti.i32, shape=s.dim('n'))
    @ti.func
    def leaf(self, x: ti.i32, amount: ti.i32) -> ti.i32:
        self.scratch[x] = x + amount
        ti.simt.block.sync()
        return self.scratch[(x // 128) * 128 + (x + 1) % 128]
    @ti.func
    def inner(self, x: ti.i32, amount: ti.i32) -> ti.i32:
        return self.leaf(x, amount)
    @ti.func
    def wrapper(self, x: ti.i32, amount: ti.i32) -> ti.i32:
        return self.inner(x, amount)
    @ti.func
    def independent(self, x: ti.i32) -> ti.i32:
        return x * 2
    @ti.kernel
    def step(self, amount: ti.i32):
        ti.loop_config(block_dim=128)
        for i in range(self.n):
            self.out[i] = self.independent(i) + self.wrapper(i, amount)
'''
    seen = set()
    original = PackageCompilation.library_function

    def observe(compilation, function, args, **kwargs):
        promoted = original(compilation, function, args, **kwargs)
        name = function.func.__name__
        if function.func.__qualname__ == 'Scalar.wrapper':
            seen.add('Scalar.wrapper')
            assert promoted is not None
        elif function.func.__qualname__.startswith('Scalar.'):
            return promoted
        elif name in ('wrapper', 'inner', 'leaf'):
            seen.add(name)
            assert promoted is None
        elif name == 'independent':
            seen.add(name)
            assert promoted is not None
        return promoted

    monkeypatch.setattr(PackageCompilation, 'library_function', observe)
    package = _source_package(tmp_path, monkeypatch, source)
    output = tmp_path / 'sdk'
    ti.aot.export_package(package, output, artifact_format='bc-library')
    assert seen == {'wrapper', 'inner', 'leaf', 'independent', 'Scalar.wrapper'}
    with Runtime('cuda') as runtime, load_package(runtime, output) as code:
        scalar = code.host.model.Scalar(128)
        scalar.step(9)
        np.testing.assert_array_equal(scalar.out.to_numpy(), np.arange(128) - 9)
        for n in (128, 256):
            jit, aot = package.model.Model(n), code.host.Model(n)
            for amount in (3, 9):
                jit.step(amount)
                aot.step(amount)
                for name in ('scratch', 'out'):
                    np.testing.assert_array_equal(getattr(aot, name).to_numpy(), getattr(jit, name).to_numpy())


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_package_library_extracts_proven_serial_task_branch(tmp_path, monkeypatch):
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation

    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        s = ti.experimental.ResourceScope(self)
        s.out = s.field(ti.i32, shape=s.dim('n'))
    @ti.func
    def leaf(self, x: ti.i32, cooperative: ti.template() = False) -> ti.i32:
        if ti.static(cooperative):
            ti.simt.block.sync()
        return x * 2
    @ti.func
    def inner(self, x: ti.i32, cooperative: ti.template() = False) -> ti.i32:
        return self.leaf(x, cooperative)
    @ti.func
    def wrapper(self, x: ti.i32) -> ti.i32:
        return self.inner(x) + self.inner(x + 1, False)
    @ti.kernel
    def step(self, amount: ti.i32):
        for i in range(self.n):
            self.out[i] = self.wrapper(i + amount)
'''
    seen = set()
    original = PackageCompilation.library_function

    def observe(compilation, function, args, **kwargs):
        promoted = original(compilation, function, args, **kwargs)
        if function.func.__name__ in ('wrapper', 'inner'):
            seen.add(function.func.__name__)
            assert promoted is not None
        return promoted

    monkeypatch.setattr(PackageCompilation, 'library_function', observe)
    package = _source_package(tmp_path, monkeypatch, source)
    output = tmp_path / 'sdk'
    vulkan = ti.lang.impl.current_cfg().arch == ti.vulkan
    ti.aot.export_package(package, output, artifact_format=None if vulkan else 'bc-library')
    assert seen == {'wrapper', 'inner'}
    device = int(os.environ.get('TI_TEST_VULKAN_DEVICE_INDEX', 0)) if vulkan else 0
    with Runtime('vulkan' if vulkan else 'cuda', device_index=device) as runtime, load_package(runtime, output) as code:
        for n in (128, 257):
            jit, aot = package.model.Model(n), code.host.Model(n)
            for amount in (3, 9):
                jit.step(amount)
                aot.step(amount)
                np.testing.assert_array_equal(aot.out.to_numpy(), jit.out.to_numpy())


@pytest.mark.parametrize('invocation, expected', [
    ('leaf(x)', False),
    ('leaf(x, False)', False),
    ('leaf(x, cooperative=False)', False),
    ('leaf(x, True)', True),
    ('leaf(x, flag)', True),
    ('leaf(x, not False)', True),
    ('leaf(x, **options)', True),
])
def test_package_task_context_prunes_only_proven_template_calls(invocation, expected):
    from taichi_forge.aot._package_export.compilation.static import StaticPreparation
    from taichi_forge.tools._compiled_host import decorator_resolver

    source = '''import taichi_forge as ti
@ti.func
def device(x):
    ti.simt.block.sync()
    return x
@ti.func
def leaf(x, cooperative: ti.template() = False):
    if ti.static(cooperative):
        x = device(x)
    return x
@ti.func
def wrapper(x):
    return INVOCATION
'''.replace('INVOCATION', invocation)
    tree = ast.parse(source)
    proof = StaticPreparation([('model', None, None, source, tree, decorator_resolver(tree), None, None)])
    assert 'wrapper' in proof.task_context_functions
    assert proof._function_task_context('model.wrapper', {}, set()) is expected


@pytest.mark.parametrize('replacement', [
    'cooperative: ti.i32 = False',
    'cooperative: ti.template() = ENABLED',
])
def test_package_task_context_keeps_value_parameters_and_scoped_defaults(replacement):
    from taichi_forge.aot._package_export.compilation.static import StaticPreparation
    from taichi_forge.tools._compiled_host import decorator_resolver

    source = '''import taichi_forge as ti
ENABLED = True
@ti.func
def leaf(x, cooperative: ti.template() = False):
    if ti.static(cooperative):
        ti.simt.block.sync()
    return x
@ti.func
def wrapper(x, ENABLED: ti.template()):
    return leaf(x)
'''.replace('cooperative: ti.template() = False', replacement)
    tree = ast.parse(source)
    proof = StaticPreparation([('model', None, None, source, tree, decorator_resolver(tree), None, None)])
    assert proof._function_task_context('model.wrapper', {'ENABLED': False}, set())


def test_package_static_analysis_releases_finished_syntax_without_gc():
    import gc
    import weakref
    from taichi_forge.aot._package_export.compilation.static import StaticPreparation
    from taichi_forge.tools._compiled_host import decorator_resolver

    source = '''import taichi_forge as ti
@ti.func
def ordinary(x):
    return x + 1
@ti.func
def cooperative(enabled: ti.template()):
    if ti.static(enabled):
        ti.simt.block.sync()
'''
    automatic = gc.isenabled()
    gc.disable()
    try:
        tree = ast.parse(source)
        module, ordinary = weakref.ref(tree), weakref.ref(tree.body[1])
        proof = StaticPreparation([('model', None, None, source, tree, decorator_resolver(tree), None, None)])
        del tree
        assert module() is None and ordinary() is None
        # Task-dependent helper syntax still refines the original boolean call.
        assert not proof._function_task_context('model.cooperative', {'enabled': False}, set())
        assert proof._function_task_context('model.cooperative', {'enabled': True}, set())
    finally:
        if automatic:
            gc.enable()


def test_package_static_analysis_refreshes_after_in_place_syntax_change():
    from taichi_forge.aot._package_export.compilation.static import StaticPreparation
    from taichi_forge.tools._compiled_host import decorator_resolver

    source = '''import taichi_forge as ti
@ti.func
def helper(value):
    return value + 1
'''
    tree = ast.parse(source)
    sources = [('model', None, None, source, tree, decorator_resolver(tree), None, None)]
    first = StaticPreparation(sources)
    assert 'helper' not in first.task_context_functions
    # Normalization may change an existing source tree between analyses. A
    # short-lived syntax inventory must not hide a newly required task scope.
    function = tree.body[1]
    function.body.insert(0, ast.parse('ti.simt.block.sync()').body[0])
    second = StaticPreparation(sources)
    assert 'helper' in second.task_context_functions
    assert second._function_task_context('model.helper', {}, set())
    function.body.pop(0)
    third = StaticPreparation(sources)
    assert 'helper' not in third.task_context_functions


def test_package_task_context_does_not_call_same_named_kernel():
    from taichi_forge.aot._package_export.compilation.static import StaticPreparation
    from taichi_forge.tools._compiled_host import decorator_resolver

    source = """import taichi_forge as ti
class Particles:
    @ti.kernel
    def resolve(self):
        ti.loop_config(block_dim=32)
        for i in range(32):
            self.out[i] = self.grid[i]

class Material:
    @ti.func
    def resolve(self, index):
        return self.table[index]

    @ti.func
    def shade(self, index):
        return self.resolve(index)
"""
    tree = ast.parse(source)
    sources = [('model', None, None, source, tree, decorator_resolver(tree), None, None)]
    proof = StaticPreparation(sources)
    assert 'shade' not in proof.task_context_functions
    assert 'shade' not in proof.execution_functions
    assert 'grid' in proof.entry_uses('model.Particles.resolve')
    assert 'grid' not in proof.entry_uses('model.Material.shade')
    assert 'table' in proof.entry_uses('model.Material.shade')
    # A device helper can actually be called and must retain its task context.
    tree.body[1].body[0].decorator_list[0].attr = 'func'
    assert 'shade' in StaticPreparation(sources).task_context_functions


def test_package_task_context_resolves_methods_and_module_aliases():
    from types import ModuleType
    from taichi_forge.aot._package_export.compilation.static import StaticPreparation
    from taichi_forge.tools._compiled_host import decorator_resolver

    sources, imported = [], {}
    for module, code in {
        "ordinary": "return x + 1",
        "cooperative": "ti.simt.block.sync()\n    return x",
    }.items():
        source = f"""import taichi_forge as ti
@ti.func
def resolve(x):
    {code}
"""
        tree = ast.parse(source)
        sources.append((module, None, None, source, tree, decorator_resolver(tree), None, None))
        namespace = imported[module] = ModuleType(module)
        exec(source.replace("@ti.func", ""), vars(namespace))
        namespace.resolve._is_taichi_function = True

    source = """import taichi_forge as ti
class Local:
    @ti.func
    def resolve(self, i):
        return self.data[i]

    @ti.func
    def lookup(self, i):
        return self.resolve(i)

class Collective:
    @ti.func
    def resolve(self, i):
        ti.simt.block.sync()
        return self.scratch[i]

    @ti.func
    def lookup(self, i):
        return self.resolve(i)

@ti.func
def local(x):
    return alias(x) + plain.resolve(x)

@ti.func
def needs_block(x):
    return simt_module.resolve(x)

@ti.func
def unknown(plain: ti.template(), x):
    return plain.resolve(x)
"""
    module = imported["scene"] = ModuleType("scene")
    module.alias = imported["ordinary"].resolve
    module.plain = imported["ordinary"]
    module.simt_module = imported["cooperative"]
    tree = ast.parse(source)
    sources.append(("scene", None, None, source, tree, decorator_resolver(tree), None, None))
    owners = {cls: {op: f"{cls}.{op}" for op in ("resolve", "lookup")}
              for cls in ("scene.Local", "scene.Collective")}
    proof = StaticPreparation(sources, method_implementations=owners, imported_modules=imported)
    for name in ("Local.lookup", "local"):
        assert not proof._function_task_context("scene." + name, {}, set())
    for name in ("Collective.lookup", "needs_block", "unknown"):
        assert proof._function_task_context("scene." + name, {}, set())
    assert "data" in proof.entry_uses("scene.Local.lookup")
    assert "scratch" not in proof.entry_uses("scene.Local.lookup")
    assert "data" not in proof.entry_uses("scene.Collective.lookup")

    # A derived override can run from the inherited body. Its task requirements
    # remain possible until the actual owner is bound.
    owners["scene.Child"] = dict(owners["scene.Local"], resolve="scene.Collective.resolve")
    proof = StaticPreparation(sources, method_implementations=owners, imported_modules=imported)
    assert proof._function_task_context("scene.Local.lookup", {}, set())
    assert "scratch" in proof.entry_uses("scene.Local.lookup", {(): "scene.Child"})
    assert "scratch" not in proof.entry_uses("scene.Local.lookup", {(): "scene.Local"})


def test_package_static_analysis_keeps_same_named_function_syntax_distinct():
    from taichi_forge.aot._package_export.compilation.static import StaticPreparation
    from taichi_forge.tools._compiled_host import decorator_resolver

    source = '''import taichi_forge as ti
def first_factory():
    @ti.func
    def helper(self):
        if ti.static(self.first):
            self.output[0] = 1
    return helper
def second_factory():
    @ti.func
    def helper(self):
        if ti.static(self.second):
            self.output[0] = 2
    return helper
'''
    tree = ast.parse(source)
    proof = StaticPreparation([('model', None, None, source, tree, decorator_resolver(tree), None, None)])
    assert proof.uses['first'] == {'prepare_condition'}
    assert proof.uses['second'] == {'prepare_condition'}


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_library_keeps_caller_array_templates_inline(tmp_path, monkeypatch):
    from taichi_forge.lang._function_library import FunctionLibrary
    from taichi_forge.lang.any_array import AnyArray

    # A captured Field becomes a caller-owned array descriptor. Passing that
    # descriptor as a template must not embed its argument index in a callee
    # whose RuntimeContext has a different parameter layout.
    source = '''import taichi_forge as ti
@ti.func
def accumulate(field: ti.template(), index: ti.i32, amount: ti.i32):
    field[index] += amount
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        s = ti.experimental.ResourceScope(self)
        s.first = s.field(ti.i32, shape=s.dim('n'), initialization='zero')
        s.second = s.field(ti.i32, shape=s.dim('n'), initialization='zero')
    @ti.func
    def update(self, i: ti.i32, amount: ti.i32):
        accumulate(self.first, i, amount)
        accumulate(self.second, i, amount + 1)
        accumulate(self.first, i, 2)
    @ti.kernel
    def step(self, amount: ti.i32):
        for i in range(self.n):
            self.update(i, amount + i)
'''
    seen = []
    original = FunctionLibrary.library_function

    def observe(library, function, args, **kwargs):
        promoted = original(library, function, args, **kwargs)
        if function.func.__name__ == 'accumulate' and isinstance(args[0], AnyArray):
            seen.append(True)
            assert promoted is None, 'Caller-owned template array escaped its function ABI'
        return promoted

    monkeypatch.setattr(FunctionLibrary, 'library_function', observe)
    package = _source_package(tmp_path, monkeypatch, source)
    output = tmp_path / 'sdk'
    manifest = ti.aot.export_package(package, output, artifact_format='bc-library')
    assert seen
    with Runtime(manifest['target']) as runtime, load_package(runtime, output) as code:
        owners = []
        for n in (3, 7):
            jit, aot = package.model.Model(n), code.host.Model(n)
            owners.append((jit, aot))
            for amount in (4, 9):
                jit.step(amount)
                aot.step(amount)
                for name in ('first', 'second'):
                    np.testing.assert_array_equal(getattr(aot, name).to_numpy(), getattr(jit, name).to_numpy())
        for jit, aot in owners:
            for name in ('first', 'second'):
                np.testing.assert_array_equal(getattr(aot, name).to_numpy(), getattr(jit, name).to_numpy())


@test_utils.test(arch=ti.cuda, offline_cache=False)
@pytest.mark.parametrize("helper", ["func", "real_func"])
def test_package_library_reuses_llvm_functions_before_emission(tmp_path, monkeypatch, helper):
    from collections import Counter
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation
    from taichi_forge.lang.kernel_impl import Func

    snapshots = []
    frontend = Counter()
    retained = []
    original = PackageCompilation.compile
    original_function = Func.do_compile

    def observe_function(function, *args, **kwargs):
        frontend[function.func.__name__] += 1
        return original_function(function, *args, **kwargs)

    def observe(transaction, code):
        original(transaction, code)
        snapshots.append(transaction.module._aot_builder._streaming_export_statistics())
        private = [f for f in transaction.functions.values() if f is not None]
        assert all(not f.compiled for f in private)  # No retained Python lowering callbacks.
        retained.append(sum(len(f.taichi_functions) for f in private))

    monkeypatch.setattr(PackageCompilation, 'compile', observe)
    monkeypatch.setattr(Func, 'do_compile', observe_function)
    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        s = ti.experimental.ResourceScope(self)
        s.dim('n')
        s.out = s.field(ti.i32, shape=s.dim('n'))
    @ti.HELPER
    def leaf(self, value: ti.i32, offset: ti.template()) -> ti.i32:
        # libdevice brings an internal helper and a constant global into the
        # unit; importing it must not change the next archive's canonical name.
        return ti.cast(ti.abs(ti.cast(value + offset, ti.f32)), ti.i32)
    @ti.kernel
    def a_parallel(self, value: ti.i32):
        for i in range(self.n):
            self.out[i] = self.leaf(value + i, 3)
        for i in range(self.n):
            self.out[i] += self.leaf(value + i * 2, 3)
    @ti.kernel
    def first(self, value: ti.i32):
        for i in range(self.n):
            self.out[i] = self.leaf(value + i, 3)
    @ti.kernel
    def second(self, value: ti.i32):
        for i in range(self.n):
            self.out[i] = self.leaf(value + i, 3) + 1
    @ti.kernel
    def third(self, value: ti.i32):
        for i in range(self.n):
            self.out[i] = self.leaf(value + i, 7)
'''.replace('ti.HELPER', 'ti.' + helper)
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library')
    assert len([e for e in manifest['entries'].values()
                if '.Model.' in e['definition']]) == 4
    # These counters are taken before archive(); they prove skipped codegen,
    # independently of the final ZIP's content-addressed deduplication.
    assert snapshots[-1]['llvm_function_body_emissions'] == 2
    assert snapshots[-1]['llvm_function_body_reuses'] == 3
    assert snapshots[-1]['cached_llvm_functions'] == 2
    # Both explicit and automatically outlined helpers share their two typed bodies.
    assert snapshots[-1]['shared_code_units'] == 2
    # Auto-promoted definitions belong to the build. Explicit caller-owned
    # real_func definitions retain their existing separate capture lifetime.
    assert frontend['leaf'] == (2 if helper == 'func' else 4)
    assert max(retained) == (1 if helper == 'func' else 0)
    with Runtime('cuda') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for n in (3, 13):
            aot, jit = code.host.Model(n), package.model.Model(n)
            for entry in ('a_parallel', 'first', 'second', 'third'):
                for value in (2, 11):
                    getattr(aot, entry)(value)
                    getattr(jit, entry)(value)
                    np.testing.assert_array_equal(aot.out.to_numpy(), jit.out.to_numpy())


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False, compile_tier='full')
def test_package_library_reuses_guarded_function_closures(tmp_path, monkeypatch):
    from collections import Counter
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation
    from taichi_forge.lang.kernel_impl import Func

    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self):
        self.bias = 3
        scope = ti.experimental.ResourceScope(self)
        scope.static('bias', choices=(3, 9))
        scope.data = scope.field(ti.i32, shape=3)
        scope.out = scope.field(ti.i32, shape=3)
    @ti.func
    def leaf(self, i: ti.i32) -> ti.i32:
        return self.data[i] + ti.static(self.bias)
    @ti.func
    def parent(self, i: ti.i32) -> ti.i32:
        return self.leaf(i) * 2
    @ti.kernel
    def first(self):
        for i in range(3):
            # Capture leaf first, then reuse it while capturing the parent.
            self.out[i] = self.leaf(i) + self.parent(i)
    @ti.kernel
    def second(self):
        for i in range(3):
            self.out[i] = self.parent(i)
    @ti.kernel
    def clear(self):
        for i in range(3):
            self.out[i] = 0
    @ti.kernel
    def after_clear(self):
        for i in range(3):
            self.out[i] = self.parent(i)
    @ti.kernel(opt_level='fast')
    def fast(self):
        for i in range(3):
            self.out[i] = self.parent(i)
'''
    package = _source_package(tmp_path, monkeypatch, source)
    owner = package.model.Model()
    component = ti.aot.Component.from_owner(owner)
    frontend = Counter()
    original = Func.do_compile

    def observe(function, *args):
        frontend[function.func.__name__] += 1
        return original(function, *args)

    monkeypatch.setattr(Func, 'do_compile', observe)
    cases, native_definitions = [], []
    cuda = ti.lang.impl.current_cfg().arch == ti.cuda
    with PackageCompilation() as compilation:
        module = ti.aot.Module(artifact_format='bc-library' if cuda else 'bc')
        compilation.attach(module, function_library=True)
        for entry, bias, multiplier, count in (
            ('first', 3, 3, 1), ('second', 3, 2, 1),
            ('first', 9, 3, 2), ('second', 9, 2, 2),
            ('clear', 9, 0, 2), ('after_clear', 9, 2, 2),
            ('fast', 9, 2, 3),
        ):
            owner.bias = bias
            code = component.compile(compilation.entry(getattr(owner, entry)), owner=owner)
            assert frontend == {'leaf': count, 'parent': count}
            compilation.compile(code)
            if entry == 'clear':
                assert len(compilation._retained_functions) == 2
                assert any(not native._definition_retired() for native in native_definitions)
            for function in compilation.functions.values():
                assert not function.compiled
                native_definitions.extend(function.taichi_functions.values())
            cases.append((compilation.symbol(code), code.dynamic, bias, multiplier))
        module.archive(str(tmp_path / 'closures.tcm'))
    assert native_definitions and all(native._definition_retired() for native in native_definitions)
    # Changing static facts and compile tier must select a new implementation;
    # changing input data must remain live through the reused helper's ABI.
    with Runtime('cuda' if cuda else 'cpu') as runtime:
        loaded = runtime.load_module(str(tmp_path / 'closures.tcm'))
        arrays = {name: runtime.ndarray('i32', (3,)) for name in ('data', 'out')}
        for symbol, captures, bias, multiplier in cases:
            with loaded.kernel(symbol).bind(*(arrays[name] for name in captures)).prepare(specialize=True) as ready:
                for offset in (0, 17):
                    values = np.arange(3, dtype=np.int32) + offset
                    arrays['data'].write(values.tobytes())
                    ready.submit().wait()
                    np.testing.assert_array_equal(np.frombuffer(arrays['out'].read(), np.int32),
                                                  (values + bias) * multiplier)


@test_utils.test(arch=ti.cpu, offline_cache=False, compile_tier='full')
def test_package_library_function_family_retirement(tmp_path, monkeypatch):
    from collections import Counter
    import gc
    import weakref
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation
    from taichi_forge.lang.kernel_impl import Func

    source = '''import taichi_forge as ti
@ti.func
def shift(i: ti.i32, amount: ti.template()) -> ti.i32:
    return i + amount
@ti.func
def shifted(i: ti.i32) -> ti.i32:
    return shift(i, 2)
@ti.data_oriented
class Model:
    def __init__(self, bias):
        self.bias = bias
        scope = ti.experimental.ResourceScope(self)
        scope.static('bias', choices=tuple(range(32)))
        scope.out = scope.field(ti.i32, shape=1)
    @ti.func
    def leaf(self, i: ti.i32) -> ti.i32:
        return i + ti.static(self.bias)
    @ti.func
    def parent(self, i: ti.i32) -> ti.i32:
        return self.leaf(i) * 2
    @ti.func
    def alternate(self, i: ti.i32) -> ti.i32:
        return self.leaf(i) * 3
    @ti.kernel
    def first(self):
        for i in range(1):
            self.out[i] = self.parent(i)
    @ti.kernel
    def side(self):
        for i in range(1):
            self.out[i] = self.alternate(i)
    @ti.kernel
    def leaf_only(self):
        for i in range(1):
            self.out[i] = self.leaf(i)
    @ti.kernel
    def after(self):
        for i in range(1):
            self.out[i] = self.parent(i)
    @ti.kernel
    def retry(self):
        for i in range(1):
            self.out[i] = self.parent(i)
    @ti.kernel(opt_level='fast')
    def fast(self):
        for i in range(1):
            self.out[i] = self.parent(i)
    @ti.kernel
    def fail(self):
        for i in range(1):
            self.out[i] = self.leaf(i) + self.undeclared
    @ti.kernel
    def clear(self):
        for i in range(1):
            self.out[i] = 0
    @ti.kernel
    def multiple(self):
        for i in range(1):
            self.out[i] = shift(i, 1) + shift(i, 2) + shifted(i) + self.parent(i)
    @ti.kernel
    def after_multiple(self):
        for i in range(1):
            self.out[i] = shift(i, 1) + shift(i, 2) + shifted(i) + self.parent(i)
    @ti.kernel
    def single(self):
        for i in range(1):
            self.out[i] = shift(i, 1)
'''
    package = _source_package(tmp_path, monkeypatch, source)
    frontend, native_definitions, owner_refs = Counter(), [], []
    original = Func.do_compile

    def observe(function, *args):
        frontend[function.func.__name__] += 1
        result = original(function, *args)
        native_definitions.extend(function.taichi_functions.values())
        return result

    monkeypatch.setattr(Func, 'do_compile', observe)
    with PackageCompilation() as compilation:
        # CPU bc exercises the same private frontend lease and native
        # retirement. Shared-library serialization is covered on CUDA above.
        compilation.attach(ti.aot.Module(artifact_format='bc'), function_library=True)

        def compile_entry(owner, entry):
            component = ti.aot.Component.from_owner(owner)
            code = component.compile(compilation.entry(getattr(owner, entry)), owner=owner)
            compilation.compile(code)
            assert all(not function.compiled for function in compilation.functions.values())

        def live_definitions():
            return {native for function in compilation.functions.values()
                    for native in function.taichi_functions.values()}

        owner = package.model.Model(0)
        compile_entry(owner, 'first')
        compile_entry(owner, 'side')
        compile_entry(owner, 'clear')
        assert frontend == {'leaf': 1, 'parent': 1, 'alternate': 1}
        assert len(live_definitions()) == 3
        old = live_definitions()

        # Replacing only the shared leaf invalidates both absent parents.
        owner.bias = 1
        compile_entry(owner, 'leaf_only')
        assert len(live_definitions()) == 1
        assert all(native._definition_retired() for native in old)
        compile_entry(owner, 'after')
        assert frontend == {'leaf': 2, 'parent': 2, 'alternate': 1}

        previous_states = dict(compilation._retained_functions)
        previous_native = live_definitions()
        owner.bias = 2
        entry = compilation.entry(owner.fail)
        with pytest.raises(ti.TaichiCompilationError, match='undeclared'):
            ti.aot.Component.from_owner(owner).compile(entry, owner=owner)
        del entry
        compilation.discard_capture(compilation.kernels[owner.fail._primal])
        assert compilation._retained_functions == previous_states
        assert live_definitions() == previous_native
        assert frontend['leaf'] == 3
        owner.bias = 1
        compile_entry(owner, 'retry')
        assert frontend == {'leaf': 3, 'parent': 2, 'alternate': 1}

        # Distinct owners, static choices and alternating tiers replace the
        # same typed Func families. Native IR stays at two live definitions,
        # independent of the number of previously explored configurations.
        for bias in range(3, 15):
            owner = package.model.Model(bias)
            owner_refs.append(weakref.ref(owner))
            compile_entry(owner, 'fast' if bias % 2 else 'first')
            assert len(live_definitions()) == 2
            assert len(compilation._retained_functions) == 2
            assert all(native in live_definitions() or native._definition_retired()
                       for native in native_definitions)

        compile_entry(owner, 'multiple')
        counts = frontend.copy()
        assert frontend['shift'] == 2
        assert len(live_definitions()) == 5
        compile_entry(owner, 'clear')
        compile_entry(owner, 'after_multiple')
        assert frontend == counts
        assert len(live_definitions()) == 5
        # Selecting one template instance retires the other instance and its
        # absent caller, while preserving unrelated leaf/parent families.
        old = live_definitions()
        compile_entry(owner, 'single')
        assert frontend == counts
        assert len(live_definitions()) == 3
        assert all(native._definition_retired() for native in old - live_definitions())
        del owner
        gc.collect()
        assert all(reference() is None for reference in owner_refs)
    assert not compilation._retained_functions
    assert not compilation.functions
    assert all(native._definition_retired() for native in native_definitions)
