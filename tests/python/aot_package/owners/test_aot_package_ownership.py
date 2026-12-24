"""Child registration, borrow choices and retained layouts."""

import json
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.inventory import CYCLIC_WRITE_INVENTORY_SOURCE
from tests.python.aot_package.support.owners import BORROW_CHOICES_SOURCE, CHILD_CHOICES_SOURCE


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_borrow_dimensions_follow_selected_owner(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Store:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.field(ti.i32, shape=scope.dim('n'), initialization='zero')

@ti.data_oriented
class Model:
    def __init__(self, n: int, actual: int, first: bool):
        self.n, self.first = n, first
        scope = ti.experimental.ResourceScope(self)
        rows = scope.dim('n')
        scope.static('first', choices=(False, True))
        scope.left = Store(actual)
        scope.right = Store(n)
        scope.borrow('selected', self.left.values if self.first else self.right.values,
                     dimensions={'n': rows}, source_scope=True)

    @ti.kernel
    def fill(self):
        for i in self.selected:
            self.selected[i] = i + 1
"""
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for first in (False, True):
            model = code.host.Model(7, 7 if first else 3, first)
            model.fill()
            np.testing.assert_array_equal(model.selected.to_numpy(), np.arange(7) + 1)
        # The inactive right store has the requested size. It must not
        # validate a mismatched allocation on the selected left side.
        with pytest.raises(ValueError):
            code.host.Model(7, 3, True)


@pytest.mark.parametrize("declaration", ["direct", "global_tuple", "preparation"])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_borrow_choices_preserve_original_storage(tmp_path, monkeypatch, declaration):
    source = BORROW_CHOICES_SOURCE
    if declaration == "global_tuple":
        source = source.replace("constructors = 0", "constructors = 0\nALIASES = ('selected',)")
        source = source.replace(
            "        scope.borrow('selected', self.b if self.second else self.a, source_scope=True)",
            "        for name in ALIASES:\n"
            "            scope.borrow(f'{name}', getattr(self, f'b') if self.second else getattr(self, f'a'), source_scope=True)",
        )
    elif declaration == "preparation":
        source = source.replace(
            "        scope.borrow('selected', self.b if self.second else self.a, source_scope=True)",
            "        bind_view(self)",
        )
        source += """
def bind_view(model):
    scope = ti.experimental.ResourceScope(model)
    scope.borrow('selected', model.b if model.second else model.a, source_scope=True)
"""
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert manifest["version"] == 84
    steps = [e for e in manifest["entries"].values() if "definition_fixture.model.Model.step" in e["definitions"]]
    independent = [
        e for e in manifest["entries"].values() if "definition_fixture.model.Model.independent" in e["definitions"]
    ]
    step, = steps
    binding, = (row for row in manifest["entry_bindings"].values() if row["code"] == step["symbol"])
    assert binding["admission"]["source_bindings"] != step["admission"]["source_bindings"]
    assert len(independent) == 1
    for second in (False, True):
        original = package.Model(7, second)
        original.step(3)
        np.testing.assert_array_equal(original.selected.to_numpy(), np.arange(14 if second else 7) + 3)
    probe = tmp_path / "consume_borrow_choices.py"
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
            a, b = code.host.Model(7, False), code.host.Model(19, True)
            assert a.selected is a.a and b.selected is b.b
            assert not hasattr(a, 'b')
            a.step(3)
            b.step(5)
            np.testing.assert_array_equal(a.a.to_numpy(), np.arange(7) + 3)
            np.testing.assert_array_equal(b.b.to_numpy(), np.arange(38) + 5)
            np.testing.assert_array_equal(b.a.to_numpy(), 0)
            a.independent()
            np.testing.assert_array_equal(a.out.to_numpy(), 1)
            np.testing.assert_array_equal(b.out.to_numpy(), 0)
            nested = code.host.model.Parent(11, True)
            nested.step(7)
            np.testing.assert_array_equal(nested.child.b.to_numpy(), np.full(22, 7))
            np.testing.assert_array_equal(nested.child.a.to_numpy(), 0)
            b.selected = b.a
            try:
                b.step(1)
            except ValueError:
                pass
            else:
                raise AssertionError('Changed source binding accepted')
        print('BORROW_CHOICES_SOURCE_FREE_OK')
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
    assert "BORROW_CHOICES_SOURCE_FREE_OK" in result.stdout
    with Runtime(manifest["target"]) as runtime:
        manifest["version"] = 83
        (tmp_path / "sdk/package.json").write_text(json.dumps(manifest), encoding="utf8")
        with pytest.raises(ValueError, match="version 84"):
            load_package(runtime, tmp_path / "sdk")
        # Isolate the original source-selection gate from capture overrides.
        for row in manifest["entry_bindings"].values():
            row.pop("captures", None)
        manifest["version"] = 72
        (tmp_path / "sdk/package.json").write_text(json.dumps(manifest), encoding="utf8")
        with pytest.raises(ValueError, match="format 73"):
            load_package(runtime, tmp_path / "sdk")


@pytest.mark.parametrize("change", ["kernel_only", "model_guard", "missing_source", "wrong_presence"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_borrow_choices_reject_unproven_sources(tmp_path, monkeypatch, change):
    source = BORROW_CHOICES_SOURCE
    if change == "kernel_only":
        source = source.replace("choices=(False, True))", "choices=(False, True), kernel_only=True)")
        source = source.replace("        if self.second:\n            scope.b", "        scope.b")
    elif change == "model_guard":
        source = source.replace("self.b if self.second", "self.b if self.n > 5")
    elif change == "missing_source":
        source = source.replace("self.b if self.second", "self.missing if self.second")
    else:
        source = source.replace("self.b if self.second else self.a", "self.a if self.second else self.b")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises((ti.aot.PackageExportError, ValueError), match="Borrow source"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0


NESTED_BORROW_CHOICES_SOURCE = """
import taichi_forge as ti
@ti.data_oriented
class Geometry:
    def __init__(self, n: int):
        self.n = n
        s = ti.experimental.ResourceScope(self)
        s.shared = s.struct_field(dict(value=ti.i32), shape=s.dim('n'), initialization='zero')
@ti.data_oriented
class Rows:
    def __init__(self, n: int):
        self.n = n
        s = ti.experimental.ResourceScope(self)
        s.shared = s.struct_field(dict(padding=ti.types.vector(3, ti.f32), value=ti.i32),
                                  shape=s.dim('n') * 2, initialization='zero')
@ti.data_oriented
class Storage:
    def __init__(self, n: int, row: bool):
        self.row = row
        s = ti.experimental.ResourceScope(self)
        s.static('row', choices=(False, True))
        s.control = Geometry(n)
        if self.row:
            s.rows = Rows(n)
        else:
            s.geometry = Geometry(n)
@ti.data_oriented
class Model:
    def __init__(self, storage: Storage, row: bool):
        self.row = row
        s = ti.experimental.ResourceScope(self)
        s.owner_reference('storage', storage)
        s.static('row', choices=(False, True))
        s.borrow('selected', self.storage.rows.shared.value if self.row else self.storage.geometry.shared.value,
                 source_scope=True)
        s.borrow('common', self.storage.control.shared.value, source_scope=True)
    @ti.kernel
    def step(self, bias: ti.i32):
        for i in self.selected:
            self.selected[i] += i + bias
@ti.data_oriented
class Forward:
    def __init__(self, model: Model):
        s = ti.experimental.ResourceScope(self)
        s.owner_reference('model', model)
        s.borrow('selected', self.model.common, source_scope=True)
    @ti.kernel
    def step(self, bias: ti.i32):
        for i in self.selected:
            self.selected[i] += i + bias
"""


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_borrow_choices_through_input_children(tmp_path, monkeypatch):
    package = _source_package(
        tmp_path, monkeypatch, NESTED_BORROW_CHOICES_SOURCE, initializer="from .model import Model, Storage\n"
    )
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    steps = [e for e in manifest["entries"].values() if "definition_fixture.model.Model.step" in e["definitions"]]
    assert len(steps) == 2  # Two actual source layouts, not independent flag products.
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        retained = []
        for row, n in ((False, 7), (True, 11)):
            original = package.Model(package.Storage(n, row), row)
            storage = code.host.Storage(n, row)
            model = code.host.Model(storage, row)
            assert not hasattr(storage, "geometry" if row else "rows")
            original.step(3)
            model.step(3)
            np.testing.assert_array_equal(model.selected.to_numpy(), original.selected.to_numpy())
            original_forward = package.model.Forward(original)
            forward = code.host.model.Forward(model)
            original_forward.step(2)
            forward.step(2)
            np.testing.assert_array_equal(model.common.to_numpy(), original.common.to_numpy())
            retained.append((model, model.selected.to_numpy()))
        for model, values in retained:
            np.testing.assert_array_equal(model.selected.to_numpy(), values)
        # A mismatched allocation predicate must not become a valid input just
        # because the selected Field is still reachable through the Host object.
        wrong_storage = code.host.Storage(5, True)
        wrong_storage.row = False
        with pytest.raises(ValueError, match="allocation presence changed"):
            code.host.Model(wrong_storage, True)
    probe = tmp_path / "consume_nested_borrow.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class NoSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            for row, n in ((False, 3), (True, 5)):
                storage = code.host.Storage(n, row)
                model = code.host.Model(storage, row)
                model.step(2)
                np.testing.assert_array_equal(model.selected.to_numpy(), np.arange(n * (2 if row else 1)) + 2)
                code.host.model.Forward(model).step(4)
                np.testing.assert_array_equal(model.common.to_numpy(), np.arange(n) + 4)
        print('NESTED_BORROW_SOURCE_FREE_OK')
    """),
        encoding="utf8",
    )
    result = subprocess.run(
        [sys.executable, "-B", str(probe), str(tmp_path / "sdk"), manifest["target"]],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
        env=_package_runtime_env(resolve=True, no_bytecode=True),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "NESTED_BORROW_SOURCE_FREE_OK" in result.stdout
    manifest["version"] = 81
    (tmp_path / "sdk/package.json").write_text(json.dumps(manifest), encoding="utf8")
    with Runtime(manifest["target"]) as runtime, pytest.raises(ValueError, match="format 82"):
        load_package(runtime, tmp_path / "sdk")


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_unresolved_conditional_reborrow(tmp_path, monkeypatch):
    source = NESTED_BORROW_CHOICES_SOURCE.replace("self.model.common,", "self.model.selected,")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match="Forwarded conditional borrows"):
        ti.aot.export_package(package, tmp_path / "sdk")


@pytest.mark.parametrize("row_first", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_required_resource_can_select_nondefault_borrow_layout(tmp_path, monkeypatch, row_first):
    source = NESTED_BORROW_CHOICES_SOURCE.replace(
        "        s.borrow('common', self.storage.control.shared.value, source_scope=True)",
        "        s.borrow('common', self.storage.control.shared.value, source_scope=True)\n"
        "        if self.row:\n"
        "            s.borrow('row_only', self.storage.rows.shared.value, source_scope=True)",
    ).replace("for i in self.selected:", "for i in self.row_only:", 1)
    if row_first:
        source = source.replace("choices=(False, True)", "choices=(True, False)")
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import Model, Storage\n")
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    steps = [e for e in manifest["entries"].values() if "definition_fixture.model.Model.step" in e["definitions"]]
    assert len(steps) == 1
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for n in (3, 7):
            original = package.Model(package.Storage(n, True), True)
            model = code.host.Model(code.host.Storage(n, True), True)
            original.step(4)
            model.step(4)
            np.testing.assert_array_equal(model.selected.to_numpy(), original.selected.to_numpy())
        unsupported = code.host.Model(code.host.Storage(2, False), False)
        with pytest.raises(ValueError):
            unsupported.step(4)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_rejected_layout_retires_capture_before_next_selection(tmp_path, monkeypatch):
    import weakref
    from taichi_forge.aot._component import _Capture
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation

    captures, discarded = [], []
    original_init, original_discard = _Capture.__init__, PackageCompilation.discard_capture

    def capture_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        captures.append(weakref.ref(self))

    def discard(self, kernel):
        rejected = captures[-1]
        original_discard(self, kernel)
        assert rejected() is None
        discarded.append(self.retired_function_definitions)

    monkeypatch.setattr(_Capture, "__init__", capture_init)
    monkeypatch.setattr(PackageCompilation, "discard_capture", discard)
    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, row: bool):
        self.n, self.row = n, row
        s = ti.experimental.ResourceScope(self)
        s.static('row', choices=(False, True))
        s.common = s.field(ti.i32, shape=s.dim('n'), initialization='zero')
        if self.row:
            s.selected = s.field(ti.i32, shape=s.dim('n'), initialization='zero')
    @ti.func
    def adjusted(self, i: ti.i32, bias: ti.i32) -> ti.i32:
        return i + bias
    @ti.kernel
    def step(self, bias: ti.i32):
        for i in range(self.n):
            self.common[i] = self.adjusted(i, bias)
            self.selected[i] += self.common[i]
"""
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import Model\n")
    manifest = ti.aot.export_package(package, tmp_path / "sdk", artifact_format="bc-library")
    assert discarded and max(discarded) > 0
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        original = package.Model(7, True)
        model = code.host.Model(7, True)
        original.step(4)
        model.step(4)
        np.testing.assert_array_equal(model.selected.to_numpy(), original.selected.to_numpy())
        np.testing.assert_array_equal(model.common.to_numpy(), original.common.to_numpy())


@pytest.mark.parametrize("related", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_borrowed_model_tensor_copy_uses_declared_extent_relation(tmp_path, monkeypatch, related):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Storage:
    def __init__(self, width: int):
        self.width = width
        s = ti.experimental.ResourceScope(self)
        s.dim('width')
        s.values = s.field(ti.types.vector(self.width, ti.f32), shape=1, initialization='zero')
@ti.data_oriented
class Model:
    def __init__(self, a: Storage, b: Storage, width: int):
        self.width = width
        s = ti.experimental.ResourceScope(self)
        s.dim('width')
        s.owner_reference('a', a)
        s.owner_reference('b', b)
        s.borrow('left', self.a.values, source_scope=True, dimensions={'width': s.dim('width')})
        s.borrow('right', self.b.values, source_scope=True, dimensions={'width': s.dim('width')})
    @ti.kernel
    def step(self, value: ti.f32):
        temporary = ti.Vector.zero(ti.f32, self.width)
        temporary[0] = value
        self.left[0] = temporary
        self.right[0] = self.left[0]
"""
    if not related:
        source = source.replace(", dimensions={'width': s.dim('width')}", "")
    package = _source_package(tmp_path, monkeypatch, source)
    if not related:
        with pytest.raises(ti.aot.PackageExportError, match="matching element type and extent relations"):
            ti.aot.export_package(package, tmp_path / "sdk")
        return
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sum(e["definition"].endswith("Model.step") for e in manifest["entries"].values()) == 1
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for width in (3, 7):
            original = package.model.Model(package.model.Storage(width), package.model.Storage(width), width)
            model = code.host.model.Model(code.host.model.Storage(width), code.host.model.Storage(width), width)
            original.step(4.0)
            model.step(4.0)
            np.testing.assert_array_equal(model.right.to_numpy(), original.right.to_numpy())
        with pytest.raises(ValueError):
            wrong = code.host.model.Model(code.host.model.Storage(3), code.host.model.Storage(7), 3)
            wrong.step(4.0)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
@pytest.mark.parametrize('inherited', [False, True])
def test_package_write_inventory_tracks_child_kernel_choices(tmp_path, monkeypatch, inherited):
    source = _child_choice_inventory_source()
    if inherited:
        source = source.replace('@ti.data_oriented\nclass First:', '''class Preparation:
    @ti.kernel
    def prepare(self):
        for i in range(self.parent.n):
            self.evaluate(i)
@ti.data_oriented
class First(Preparation):''')
        source = source.replace('''    @ti.kernel
    def prepare(self):
        for i in self.a:
            self.a[i] = i + 3''', '')
        source = source.replace('class Second:', 'class Second(Preparation):').replace('''    @ti.kernel
    def prepare(self):
        for i, j in self.b:
            self.b[i, j] = 2 * i - j''', '')
    package = _source_package(tmp_path, monkeypatch, source)
    before = ti.lang.impl.get_runtime().get_num_compiled_functions()
    assert ti.aot.check_package(package)['declaration_check'] == 'passed'
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == before
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert package.model.constructors == 0
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for second, n in ((False, 5), (True, 13)):
            normal = package.Model(n, second)
            normal.child.prepare()
            model = code.host.Model(n, second)
            model.child.prepare()
            field = model.child.b if second else model.child.a
            reference = normal.child.b if second else normal.child.a
            np.testing.assert_array_equal(field.to_numpy(), reference.to_numpy())
            copy, = model.checkpoint.copies
            assert copy.source is field
            copy.save()
            field.from_numpy(np.full_like(reference.to_numpy(), 91))
            copy.restore()
            np.testing.assert_array_equal(field.to_numpy(), reference.to_numpy())


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_write_inventory_tracks_child_func_choices(tmp_path, monkeypatch):
    source = _child_choice_inventory_source().replace('''        owner = self.child
        dispatch(builder, owner.prepare, {'self': owner})''', '''        builder.dispatch(self.step)''')
    package = _source_package(tmp_path, monkeypatch, source)
    before = ti.lang.impl.get_runtime().get_num_compiled_functions()
    assert ti.aot.check_package(package)['declaration_check'] == 'passed'
    assert package.model.constructors == 0
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == before
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for second, n in ((False, 5), (True, 13)):
            normal, model = package.Model(n, second), code.host.Model(n, second)
            normal.step()
            model.step()
            field = model.child.b if second else model.child.a
            reference = normal.child.b if second else normal.child.a
            assert len(model.checkpoint.copies) == 2
            assert {id(copy.source) for copy in model.checkpoint.copies} == {id(field), id(model.out)}
            for copy in model.checkpoint.copies:
                copy.save()
            field.from_numpy(np.full_like(reference.to_numpy(), 91))
            model.out.from_numpy(np.full(n, 91, dtype=np.int32))
            for copy in model.checkpoint.copies:
                copy.restore()
            np.testing.assert_array_equal(field.to_numpy(), reference.to_numpy())
            np.testing.assert_array_equal(model.out.to_numpy(), normal.out.to_numpy())


def _child_choice_inventory_source():
    source = CHILD_CHOICES_SOURCE.replace('class First:', '''class First:
    @ti.kernel
    def prepare(self):
        for i in self.a:
            self.a[i] = i + 3''').replace('class Second:', '''class Second:
    @ti.kernel
    def prepare(self):
        for i, j in self.b:
            self.b[i, j] = 2 * i - j''')
    source = source.replace('scope.child = First(self)', '''scope.child = First(self)
        scope.checkpoint = Checkpoint(self)''')
    source = source.replace('class Model:', '''class Model:
    def record(self, builder):
        owner = self.child
        dispatch(builder, owner.prepare, {'self': owner})''')
    checkpoint = CYCLIC_WRITE_INVENTORY_SOURCE.split('@ti.data_oriented\nclass Copy:', 1)[1]
    checkpoint = checkpoint.split('def append_step', 1)[0]
    return source + '\n@ti.data_oriented\nclass Copy:' + checkpoint + '''
def dispatch(builder, kernel, inputs):
    builder.dispatch(kernel, template_args=inputs)
'''


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('mismatch', [False, True])
def test_package_write_inventory_keeps_branch_kernel_receiver_pairs(tmp_path, monkeypatch, mismatch):
    source = _child_choice_inventory_source().replace('''        owner = self.child
        dispatch(builder, owner.prepare, {'self': owner})''', '''        for kernel, owner in selected(self):
            dispatch(builder, kernel, {'self': owner})''')
    source += '''
def selected(solver):
    if solver.n > 8:
        owner = solver.child
        kernel = owner.prepare
    else:
        owner = solver
        kernel = owner.parent_flag
    return ((kernel, owner),)
'''
    if mismatch:
        source = source.replace('kernel = owner.parent_flag', 'kernel = solver.child.prepare')
    package = _source_package(tmp_path, monkeypatch, source)
    if mismatch:
        with pytest.raises(ValueError, match='write inventory'):
            ti.aot.check_package(package)
    else:
        assert ti.aot.check_package(package)['declaration_check'] == 'passed'
        manifest = ti.aot.export_package(package, tmp_path / 'sdk')
        with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
            for n, second in ((5, False), (13, True)):
                model = code.host.Model(n, second)
                backup, = model.checkpoint.copies
                assert backup.source is (model.out if n <= 8 else model.child.b)
    assert package.model.constructors == 0


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('change', ['receiver', 'missing_alternative'])
def test_package_write_inventory_rejects_unproven_child_kernel(tmp_path, monkeypatch, change):
    source = _child_choice_inventory_source()
    if change == 'receiver':
        source = source.replace("{'self': owner}", "{'self': self}")
    else:
        source = source.replace('class Second:\n    @ti.kernel\n    def prepare(self):',
                                'class Second:\n    @ti.kernel\n    def other(self):')
    package = _source_package(tmp_path, monkeypatch, source)
    before = ti.lang.impl.get_runtime().get_num_compiled_functions()
    with pytest.raises(ValueError, match='write inventory'):
        ti.aot.check_package(package)
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == before


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_child_choices_share_unrelated_parent_code(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, CHILD_CHOICES_SOURCE)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    original = sys.modules["definition_fixture.model"]
    assert original.constructors == 0
    assert manifest["version"] == 69
    parent = manifest["owners"]["definition_fixture.model.Model"]
    assert len(parent["child"]["owner_alternatives"]) == 2
    assert len([name for name in manifest["owners"] if name.startswith("definition_fixture.model.Model")]) == 1
    independent = [
        entry
        for entry in manifest["entries"].values()
        if "definition_fixture.model.Model.independent" in entry["definitions"]
    ]
    assert len(independent) == 1
    steps = [
        entry for entry in manifest["entries"].values() if "definition_fixture.model.Model.step" in entry["definitions"]
    ]
    assert len(steps) == 2
    for second in (False, True):
        model = original.Model(7, second)
        model.step()
        np.testing.assert_array_equal(model.out.to_numpy(), 2 * np.arange(7) - 5 if second else np.arange(7) + 3)
    probe = tmp_path / "consume_child_choices.py"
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
            a, b = code.host.Model(7, False), code.host.Model(19, True)
            a.step()
            b.step()
            np.testing.assert_array_equal(a.out.to_numpy(), np.arange(7) + 3)
            np.testing.assert_array_equal(b.out.to_numpy(), 2 * np.arange(19) - 5)
            a.independent(9)
            np.testing.assert_array_equal(a.out.to_numpy(), np.arange(7) + 9)
            np.testing.assert_array_equal(b.out.to_numpy(), 2 * np.arange(19) - 5)
            a.parent_flag()
            b.parent_flag()
            np.testing.assert_array_equal(a.out.to_numpy(), np.full(7, -12))
            np.testing.assert_array_equal(b.out.to_numpy(), np.full(19, 12))
            registered = set(runtime._resources)
            try:
                code.host.model.First(b)
            except ValueError as error:
                assert 'declared owner contract' in str(error)
            else:
                raise AssertionError('Wrong child type accepted')
            assert runtime._resources == registered
            b.second = False
            try:
                b.step()
            except ValueError as error:
                assert 'child owner' in str(error) or 'layout configuration' in str(error)
            else:
                raise AssertionError('Changed construction guards accepted')
        print('CHILD_CHOICES_SOURCE_FREE_OK')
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
    assert "CHILD_CHOICES_SOURCE_FREE_OK" in result.stdout


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
@pytest.mark.parametrize("compatible", [False, True])
def test_package_child_data_shares_code_without_erasing_type_or_method_admission(tmp_path, monkeypatch, compatible):
    source = CHILD_CHOICES_SOURCE
    start = source.index("@ti.data_oriented\nclass Second:")
    end = source.index("@ti.data_oriented\nclass Model:", start)
    if compatible:
        child = """@ti.data_oriented
class Second(First):
    @ti.func
    def evaluate(self, i):
        self.a[i] = 2 * i - 5
        return self.a[i]
"""
    else:
        child = source[start:end].replace("scope.b", "scope.a").replace("self.b[i, 1]", "self.a[i]")
        child = child.replace("ti.i32, shape=(n, 2)", "ti.f32, shape=n")
    source = source[:start] + child + source[end:]
    source += """
    @ti.kernel
    def copy_child(self):
        for i in self.out:
            self.out[i] = self.child.a[i]
"""
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    copies = [entry for entry in manifest["entries"].values()
              if "definition_fixture.model.Model.copy_child" in entry["definitions"]]
    steps = [entry for entry in manifest["entries"].values()
             if "definition_fixture.model.Model.step" in entry["definitions"]]
    assert len(copies) == (1 if compatible else 2)
    assert len(steps) == 2  # Same data layout is not the same method implementation.
    if compatible:
        symbol = copies[0]["symbol"]
        assert any(binding["code"] == symbol for binding in manifest["entry_bindings"].values())
    probe = tmp_path / "consume_child_data.py"
    probe.write_text(textwrap.dedent("""
        import importlib.abc, sys
        import numpy as np
        from taichi_forge_runtime.aot import Runtime, load_package
        class RejectSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, RejectSource())
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            a, b = code.host.Model(7, False), code.host.Model(19, True)
            a.step()
            b.step()
            a.out.from_numpy(np.full(7, -100, np.int32))
            b.out.from_numpy(np.full(19, -100, np.int32))
            a.copy_child()
            b.copy_child()
            np.testing.assert_array_equal(a.out.to_numpy(), np.arange(7) + 3)
            np.testing.assert_array_equal(b.out.to_numpy(), 2 * np.arange(19) - 5)
            a.copy_child()
            np.testing.assert_array_equal(b.out.to_numpy(), 2 * np.arange(19) - 5)
            b.second = False
            try:
                b.copy_child()
            except ValueError as error:
                assert 'child owner' in str(error) or 'layout configuration' in str(error)
            else:
                raise AssertionError('Changed child construction admitted')
        print('CHILD_DATA_SOURCE_FREE_OK')
    """), encoding="utf8")
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        cwd=tmp_path,
        env=_package_runtime_env(resolve=True, no_bytecode=True),
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "CHILD_DATA_SOURCE_FREE_OK" in result.stdout


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize(
    "replacement,reason",
    [
        ("        if self.second:\n            scope.child = First(self)", "mutually exclusive"),
        ("        scope.child = First(self)", "mutually exclusive"),
        ("        else:\n            scope.child = First(self)\n        self.child = None", "one construction"),
    ],
)
def test_package_child_choices_reject_overlapping_or_unscoped_writes(tmp_path, monkeypatch, replacement, reason):
    source = CHILD_CHOICES_SOURCE.replace("        else:\n            scope.child = First(self)", replacement)
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match=reason):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_child_choices_do_not_expand_unused_sibling(tmp_path, monkeypatch):
    source = CHILD_CHOICES_SOURCE.replace("ResourceScope(parent).child('child', self)", "ResourceScope(self)")
    source = source.replace("n: int, second: bool", "n: int, second: bool, other: bool")
    source = source.replace(
        "        scope.static('second', choices=(False, True))",
        """
        scope.static('second', choices=(False, True))
        self.other = other
        scope.static('other', choices=(False, True))
        if self.other:
            scope.unused = First(self)
        else:
            scope.unused = Second(self)
""",
    )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    steps = [
        entry for entry in manifest["entries"].values() if "definition_fixture.model.Model.step" in entry["definitions"]
    ]
    assert len(steps) == 2
    assert all("other" not in family.get("domain", {}) for family in manifest["entry_families"].values())
    from taichi_forge_runtime.aot import Runtime, load_package

    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for second in (False, True):
            for other in (False, True):
                model = code.host.Model(11, second, other)
                model.step()
                np.testing.assert_array_equal(
                    model.out.to_numpy(), 2 * np.arange(11) - 5 if second else np.arange(11) + 3
                )


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize("explicit_absence,complete", [(False, True), (True, True), (True, False)])
def test_package_child_choices_preserve_optional_parent_branch(tmp_path, monkeypatch, explicit_absence, complete):
    source = CHILD_CHOICES_SOURCE.replace("n: int, second: bool", "n: int, second: bool, enabled: bool")
    source = source.replace(
        "        scope.static('second', choices=(False, True))",
        """
        scope.static('second', choices=(False, True))
        self.enabled = enabled
        scope.static('enabled', choices=(False, True))
        self.child = None
""",
    )
    start = source.index("        if self.second:\n            scope.child")
    end = source.index("    @ti.kernel", start)
    source = source[:start] + "        if self.enabled:\n" + textwrap.indent(source[start:end], "    ") + source[end:]
    if explicit_absence:
        source = source.replace("        self.child = None\n", "")
        source = source.replace("    @ti.kernel", "        else:\n            scope.record('child', None, optional=True)\n    @ti.kernel", 1)
    if not complete:
        source = source.replace("scope.child = First(self)", "pass")
    source = source.replace(
        "            self.out[i] = self.child.evaluate(i)",
        """
            self.out[i] = -9
            if ti.static(self.enabled):
                self.out[i] = self.child.evaluate(i)
""",
    )
    package = _source_package(tmp_path, monkeypatch, source)
    if not complete:
        with pytest.raises(ti.aot.PackageExportError):
            ti.aot.export_package(package, tmp_path / "sdk")
        assert not (tmp_path / "sdk").exists()
        return
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    from taichi_forge_runtime.aot import Runtime, load_package

    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for second in (False, True):
            for enabled in (False, True):
                model = code.host.Model(5, second, enabled)
                model.step()
                expected = (2 * np.arange(5) - 5 if second else np.arange(5) + 3) if enabled else np.full(5, -9)
                np.testing.assert_array_equal(model.out.to_numpy(), expected)
                if not enabled:
                    assert model.child is None


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
@pytest.mark.parametrize("borrowed", [False, True])
def test_package_required_conditional_owner_keeps_allocation_guard(tmp_path, monkeypatch, borrowed):
    source = '''
import taichi_forge as ti
@ti.data_oriented
class State:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.values = scope.field(ti.i32, shape=scope.dim('n'), initialization='zero')
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool):
        self.enabled = enabled
        self.child = None
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        if self.enabled:
            scope.child = State(n)
    @ti.kernel
    def required(self):
        for i in self.child.values:
            self.child.values[i] += i + 1
'''
    if borrowed:
        source = source.replace(
            '            scope.child = State(n)',
            '            scope.state = State(n)\n'
            "            scope.owner_reference('child', self.state)",
        )
    package = _source_package(tmp_path, monkeypatch, source)
    normal = package.Model(7, True)
    normal.required()
    options = dict(artifact_format='bc-library') if ti.lang.impl.current_cfg().arch == ti.cuda else {}
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', **options)
    assert sum(entry['definition'].endswith('.Model.required') for entry in manifest['entries'].values()) == 1
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        a, b = code.host.Model(7, True), code.host.Model(11, False)
        a.required()
        np.testing.assert_array_equal(a.child.values.to_numpy(), normal.child.values.to_numpy())
        assert b.child is None
        with pytest.raises(ValueError):
            b.required()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_nested_child_choices_keep_qualified_guards(tmp_path, monkeypatch):
    source = CHILD_CHOICES_SOURCE + """
@ti.data_oriented
class Outer:
    def __init__(self, n: int, second: bool):
        scope = ti.experimental.ResourceScope(self)
        scope.inner = Model(n, second)
    @ti.kernel
    def run(self):
        for i in self.inner.out:
            self.inner.out[i] = self.inner.child.evaluate(i)
"""
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    from taichi_forge_runtime.aot import Runtime, load_package

    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for second in (False, True):
            model = code.host.model.Outer(13, second)
            model.run()
            np.testing.assert_array_equal(
                model.inner.out.to_numpy(), 2 * np.arange(13) - 5 if second else np.arange(13) + 3
            )
