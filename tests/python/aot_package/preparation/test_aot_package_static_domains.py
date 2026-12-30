"""Static choices, declaration conditions and specialization domains."""

import importlib
from pathlib import Path
import subprocess
import sys
import textwrap
import zipfile

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _device_code, _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.resources import _resource_context_fixture

CONSTANT_DOMAIN_SOURCE = """
import taichi_forge as ti
preparations = 0
@ti.data_oriented
class Model:
    MODE_A = 4
    MODE_B = 9
    def __init__(self, n: int, alternate: bool):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.constant('MODE_A')
        scope.constant('MODE_B')
        prepare(self, alternate)
        self.values = ti.field(ti.i32, shape=n)
    @ti.kernel
    def compute(self):
        for i in range(self.n):
            if ti.static(self.mode == self.MODE_A):
                self.values[i] = i + 2
            else:
                self.values[i] = i * 3
def prepare(owner, alternate):
    global preparations
    preparations += 1
    owner.mode = owner.MODE_B if alternate else owner.MODE_A
    scope = ti.experimental.ResourceScope(owner)
    declare_modes(scope, owner)
def declare_modes(scope, owner):
    scope.static('mode', choices=(owner.MODE_A, owner.MODE_B))
"""


@pytest.mark.parametrize("origin", ["class", "constructor", "local"])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_static_domains_use_declared_definition_constants(tmp_path, monkeypatch, origin):
    source = CONSTANT_DOMAIN_SOURCE
    if origin == "constructor":
        source = source.replace("    MODE_A = 4\n    MODE_B = 9\n", "")
        source = source.replace(
            "        self.n = n", "        self.MODE_A = 4\n        self.MODE_B = 9\n        self.n = n"
        )
    elif origin == "local":
        source = source.replace(
            "        prepare(self, alternate)",
            "        self.mode = self.MODE_B if alternate else self.MODE_A\n        scope.static('mode', choices=(self.MODE_A, self.MODE_B))",
        )
        source = source[: source.index("def prepare(")]
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].preparations == 0
    compute, = (entry for entry in manifest["entries"].values() if entry["definition"].endswith(".Model.compute"))
    mode, = (item for item in compute["captures"] if item["name"] == "mode")
    assert tuple(map(tuple, mode["prepare_static"])) == (("int", 4), ("int", 9))
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7, False), code.host.Model(19, True)
        for model, alternate in ((a, False), (b, True)):
            reference = package.Model(model.n, alternate)
            reference.compute()
            model.compute()
            np.testing.assert_array_equal(model.values.to_numpy(), reference.values.to_numpy())
        b.mode = b.MODE_A
        b.compute()
        np.testing.assert_array_equal(b.values.to_numpy(), np.arange(19) + 2)
        np.testing.assert_array_equal(a.values.to_numpy(), np.arange(7) + 2)
        b.mode = 8
        with pytest.raises(ValueError, match="outside.*domain"):
            b.compute()
    if origin == "class":
        probe = tmp_path / "consume_constant_domains.py"
        probe.write_text(
            textwrap.dedent("""
            import importlib.abc, sys
            import numpy as np
            class Block(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] in {'definition_fixture', 'taichi', 'taichi_forge'}:
                        raise AssertionError(fullname)
            sys.meta_path.insert(0, Block())
            from taichi_forge_runtime.aot import Runtime, load_package
            with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
                a, b = code.host.Model(11, False), code.host.Model(23, True)
                a.compute()
                b.compute()
                np.testing.assert_array_equal(a.values.to_numpy(), np.arange(11) + 2)
                np.testing.assert_array_equal(b.values.to_numpy(), np.arange(23) * 3)
            print('CONSTANT_DOMAINS_OK')
        """),
            encoding="utf8",
        )
        env = _package_runtime_env(resolve=True, no_bytecode=True)
        result = subprocess.run(
            [sys.executable, "-B", str(probe), str(tmp_path / "sdk"), manifest["target"]],
            cwd=tmp_path,
            env=env,
            text=True,
            capture_output=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "CONSTANT_DOMAINS_OK" in result.stdout


@pytest.mark.parametrize("invalid", ["undeclared", "model", "descriptor"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_unproven_definition_constant_domains(tmp_path, monkeypatch, invalid):
    source = CONSTANT_DOMAIN_SOURCE
    if invalid == "undeclared":
        source = source.replace("        scope.constant('MODE_B')", "")
    elif invalid == "model":
        source = source.replace("        self.n = n", "        self.MODE_B = n\n        self.n = n")
    else:
        source = source.replace(
            "    MODE_B = 9",
            "    @property\n    def MODE_B(self):\n        raise AssertionError('descriptor executed')",
        )
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match="constant|Static domain"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].preparations == 0


CONDITIONAL_DECLARATION_SOURCE = """
import taichi_forge as ti
preparations = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, active: bool):
        self.n = n
        prepare(self, active)
        self.values = ti.field(ti.i32, shape=n)
    @ti.kernel
    def compute(self):
        for i in range(self.n):
            if ti.static(self.active):
                self.values[i] = self.gain * i
            else:
                self.values[i] = self.bias + i
def prepare(owner, active):
    global preparations
    preparations += 1
    owner.active = active
    if active:
        owner.gain = 3
    else:
        owner.bias = 7
    scope = ti.experimental.ResourceScope(owner)
    declare_roles(scope, owner)
def declare_roles(scope, owner):
    scope.static('active', choices=(False, True))
    if not owner.active:
        scope.value('bias', ti.i32)
    else:
        scope.value('gain', ti.i32)
"""


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_preserves_declaration_helper_conditions(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, CONDITIONAL_DECLARATION_SOURCE)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].preparations == 0
    family = next(iter(manifest["entry_families"].values()))
    assert family["domain"] == {"active": [("bool", False), ("bool", True)]}
    assert len(family["variants"]) == 2
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for n, active in ((7, True), (19, False)):
            original, consumed = package.Model(n, active), code.host.Model(n, active)
            original.compute()
            consumed.compute()
            np.testing.assert_array_equal(consumed.values.to_numpy(), original.values.to_numpy())
            assert hasattr(consumed, "gain") == active
            assert hasattr(consumed, "bias") != active


@pytest.mark.parametrize("invalid", ["undeclared", "kernel_only", "return", "escape", "overwrite"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_unproven_declaration_helper_conditions(tmp_path, monkeypatch, invalid):
    source = CONDITIONAL_DECLARATION_SOURCE
    if invalid == "undeclared":
        source = source.replace("    scope.static('active', choices=(False, True))", "")
    elif invalid == "kernel_only":
        source = source.replace("choices=(False, True)", "choices=(False, True), kernel_only=True")
    elif invalid == "return":
        source = source.replace("scope.value('bias', ti.i32)", "return None")
    elif invalid == "overwrite":
        source = source.replace("    if not owner.active:", "    dtype = ti.i32\n    if not owner.active:")
        source = source.replace("scope.value('bias', ti.i32)", "dtype = ti.f32\n        scope.value('bias', dtype)")
    else:
        source = source.replace(
            "scope.value('bias', ti.i32)", "selected = 'bias'\n        scope.value(selected, ti.i32)"
        )
        source += "    scope.value(selected, ti.i32)\n"
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match="condition|declaration|forwarding|conditional"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].preparations == 0


STATIC_DTYPE_SOURCE = """
import taichi_forge as ti
preparations = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, integral: bool):
        self.n = n
        prepare(self, integral)
        self.values = ti.field(ti.f32, shape=n)
    @ti.kernel
    def compute(self, delta: ti.f32):
        for i in range(self.n):
            self.values[i] = ti.cast(i + delta, self.compute_type)
    @ti.kernel
    def plain(self):
        for i in range(self.n):
            self.values[i] = i
def prepare(owner, integral):
    global preparations
    preparations += 1
    owner.compute_type = ti.i32 if integral else ti.f32
    scope = ti.experimental.ResourceScope(owner)
    declare_types(scope, ti.f32, ti.i32)
def declare_types(scope, floating, integer):
    scope.static_dtype('compute_type', choices=(floating, integer))
"""


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
@pytest.mark.parametrize("condition", ["declared", "context", "model_value", "alternative"])
def test_package_scoped_conjunction_keeps_layout_guards_local(tmp_path, monkeypatch, condition):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, left: bool, right: bool):
        self.n, self.left, self.right = n, left, right
        fields = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=fields)
        scope.static('left', choices=(False, True))
        scope.static('right', choices=(False, True))
        scope.result = scope.field(ti.i32, shape=scope.dim('n'))
        if scope.left and not scope.right:
            scope.extra = scope.field(ti.i32, shape=scope.dim('n'))
        self.tree = fields.finalize()
    @ti.kernel
    def step(self):
        for i in self.result:
            self.result[i] = i
            if ti.static(self.left and not self.right):
                self.extra[i] = i * 3
                self.result[i] = self.extra[i]
    @ti.kernel
    def common(self):
        for i in self.result:
            self.result[i] = -i
"""
    if condition == "model_value":
        source = source.replace("scope.left and not scope.right", "scope.n > 3 and not scope.right")
    elif condition == "alternative":
        source = source.replace("scope.left and not scope.right", "scope.left or not scope.right")
    if condition == "context":
        begin = source.index("        fields = ti.FieldsBuilder()")
        end = source.index("        self.tree = fields.finalize()", begin)
        body = source[source.index("        scope.static('left'", begin) : end]
        source = (
            "from resource_contexts import resource_group\n"
            + source[:begin]
            + "        with resource_group(self, 'state') as scope:\n"
            + textwrap.indent(body, "    ")
            + source[end + len("        self.tree = fields.finalize()") :]
        )
        package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    else:
        package = _source_package(tmp_path, monkeypatch, source)
    if condition not in ("declared", "context"):
        with pytest.raises(ti.aot.PackageExportError, match="declared boolean"):
            ti.aot.export_package(package, tmp_path / "sdk")
        assert not (tmp_path / "sdk").exists()
        return
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sum(entry["definition"].endswith(".Model.common") for entry in manifest["entries"].values()) == 1
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for left, right, n in [(False, False, 3), (False, True, 7), (True, False, 13), (True, True, 19)]:
            model = code.host.Model(n, left, right)
            assert hasattr(model, "extra") == (left and not right)
            model.step()
            np.testing.assert_array_equal(model.result.to_numpy(), np.arange(n) * (3 if left and not right else 1))
            model.common()
            np.testing.assert_array_equal(model.result.to_numpy(), -np.arange(n))
            model.tree.destroy()


@pytest.mark.parametrize(
    "storage_type", [False, True, "scope", "context"], ids=["numerical", "storage", "scope-storage", "context-storage"]
)
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_static_dtype_preparation(tmp_path, monkeypatch, storage_type):
    source = STATIC_DTYPE_SOURCE
    if storage_type:
        source = source.replace("ti.field(ti.f32,", "ti.field(self.storage_type,")
        source = source.replace("    owner.compute_type =", "    owner.storage_type = ti.f32\n    owner.compute_type =")
        source += "    scope.static_dtype('storage_type', choices=(floating,))\n"
        if storage_type in ("scope", "context"):
            source = source.replace(
                "        self.values = ti.field(self.storage_type, shape=n)",
                "        scope = ti.experimental.ResourceScope(self)\n"
                "        scope.values = scope.field(scope.storage_type, shape=scope.dim('n'))",
            )
    if storage_type == "context":
        source = "from resource_contexts import resource_group\n" + source.replace(
            "        scope = ti.experimental.ResourceScope(self)\n        scope.values =",
            "        with resource_group(self, 'state') as scope:\n            scope.values =",
        )
        package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    else:
        package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].preparations == 0
    assert len(manifest["entry_families"]) == 1
    family = next(iter(manifest["entry_families"].values()))
    assert family["domain"] == {"compute_type": [("dtype", "f32"), ("dtype", "i32")]}
    assert len(family["variants"]) == 2
    assert sum(item["definition"].endswith(".Model.plain") for item in manifest["entries"].values()) == 1
    references = []
    for n, integral in ((7, False), (19, True)):
        original = package.Model(n, integral)
        original.compute(0.75)
        references.append(original.values.to_numpy())
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7, False), code.host.Model(19, True)
        for model, expected in zip((a, b), references):
            model.compute(0.75)
            np.testing.assert_array_equal(model.values.to_numpy(), expected)
        a.plain()
        np.testing.assert_array_equal(a.values.to_numpy(), np.arange(7))
        np.testing.assert_array_equal(b.values.to_numpy(), references[1])
        a.compute_type = "f64"
        with pytest.raises(ValueError, match="outside.*domain"):
            a.compute(0.75)
    probe = tmp_path / "consume_dtype.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc, sys
        import numpy as np
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'definition_fixture', 'taichi', 'taichi_forge'}:
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, Block())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            a, b = code.host.Model(11, False), code.host.Model(23, True)
            a.compute(0.75)
            b.compute(0.75)
            np.testing.assert_array_equal(a.values.to_numpy(), np.arange(11) + 0.75)
            np.testing.assert_array_equal(b.values.to_numpy(), np.arange(23))
        print('STATIC_DTYPE_OK')
        """),
        encoding="utf8",
    )
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = subprocess.run(
        [sys.executable, "-B", str(probe), str(tmp_path / "sdk"), manifest["target"]],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "STATIC_DTYPE_OK" in result.stdout


@pytest.mark.parametrize("invalid", ["tensor", "factory", "layout"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_invalid_static_dtype_declarations(tmp_path, monkeypatch, invalid):
    source = STATIC_DTYPE_SOURCE
    if invalid == "tensor":
        source = source.replace("choices=(floating, integer)", "choices=(ti.types.vector(3, ti.f32),)")
    elif invalid == "factory":
        source = source.replace("choices=(floating, integer)", "choices=(make_type(),)")
        source += "\ndef make_type():\n    raise AssertionError('Application type factory executed')\n"
    else:
        source = source.replace("ti.field(ti.f32,", "ti.field(self.compute_type,")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match="dtype|declaration|forwarding"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].preparations == 0


STATIC_DOMAIN_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, first: bool, second: bool, third: bool, unused: int):
        global constructors
        constructors += 1
        self.n = n
        self.first, self.second, self.third, self.unused = first, second, third, unused
        scope = ti.experimental.ResourceScope(self)
        scope.static('first', choices=(False, True))
        scope.static('second', choices=(False, True), kernel_only=True)
        scope.static('third', choices=(False, True), kernel_only=True)
        scope.static('unused', choices=(0, 1, 2, 3, 4, 5, 6, 7))
        self.values = ti.field(ti.i32, shape=n)

    @ti.func
    def mode(self):
        result = 0
        if ti.static(self.first):
            if ti.static(self.second):
                result = 10
            else:
                result = 20
        else:
            if ti.static(self.third):
                result = 30
            else:
                result = 40
        return result

    @ti.kernel
    def compute(self):
        for i in range(self.n):
            self.values[i] = self.mode() + i

    @ti.kernel
    def other(self):
        for i in range(self.n):
            if ti.static(self.second):
                self.values[i] = 5
            else:
                self.values[i] = -5

    @ti.kernel
    def plain(self):
        for i in range(self.n):
            self.values[i] = i

class Equivalent(Model):
    pass
"""


@pytest.mark.parametrize("helper_kind", ["func", "real_func"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_specializes_only_observed_static_dependencies(tmp_path, monkeypatch, helper_kind):
    import itertools

    source = STATIC_DOMAIN_SOURCE
    if helper_kind == "real_func":
        source = source.replace("@ti.func\n    def mode(self):", "@ti.real_func\n    def mode(self) -> ti.i32:")
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import Model, Equivalent\n")
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not manifest["entry_families"]
    prepared = {
        entry["definition"].rsplit(".", 1)[-1]: {c["name"] for c in entry["captures"] if "prepare_static" in c}
        for entry in manifest["entries"].values()
    }
    assert len(manifest["entries"]) == 4
    assert prepared == {"compute": {"first", "second", "third"}, "other": {"second"},
                        "plain": set(), "available_without_a_test": set()}
    if ti.cfg.arch != ti.vulkan:
        with zipfile.ZipFile(tmp_path / "sdk/code.tcm") as archive:
            bodies = [name for name in _device_code(archive, (".ll", ".bc")) if name.startswith("definition_")]
            assert len(bodies) == 4
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as loaded:
        a, b = loaded.host.Model(7, False, False, False, 1), loaded.host.Equivalent(19, True, True, True, 7)
        bound = a.compute
        for first, second, third in itertools.product((False, True), repeat=3):
            original = package.Model(7, first, second, third, 0)
            a.first, a.second, a.third = first, second, third
            original.compute()
            bound()
            np.testing.assert_array_equal(a.values.to_numpy(), original.values.to_numpy())
        b.compute()
        np.testing.assert_array_equal(b.values.to_numpy(), np.arange(19) + 10)
        a.first, a.second = True, False
        builder = loaded.module("definition_fixture.model").ti.graph.GraphBuilder()
        builder.dispatch(a.compute)
        graph = builder.compile()
        with graph.bind({}) as prepared:
            a.first = False
            prepared.run()
            np.testing.assert_array_equal(a.values.to_numpy(), np.arange(7) + 20)
        a.first = 1  # bool and int are distinct static identities
        with pytest.raises(ValueError, match="outside.*domain"):
            bound()
        resources = set(runtime._resources)
        with pytest.raises(ValueError, match="outside.*domain"):
            loaded.host.Model(3, False, False, False, 99)
        assert set(runtime._resources) == resources
    probe = tmp_path / "consume_static.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'definition_fixture','taichi','taichi_forge'}:
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, Block())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            a,b=code.host.Model(3,False,True,False,0),code.host.Model(19,True,True,False,6)
            a.compute()
            b.compute()
            np.testing.assert_array_equal(a.values.to_numpy(),np.arange(3)+40)
            np.testing.assert_array_equal(b.values.to_numpy(),np.arange(19)+10)
            a.second=False
            a.other()
            np.testing.assert_array_equal(a.values.to_numpy(),-5)
            # Guards from a helper are local to the consuming entry.
            del a.second
            del b.third
            a.compute()
            b.compute()
            np.testing.assert_array_equal(a.values.to_numpy(), np.arange(3) + 40)
            np.testing.assert_array_equal(b.values.to_numpy(), np.arange(19) + 10)
            with np.testing.assert_raises(AttributeError):
                a.other()
            a.first = True
            with np.testing.assert_raises(AttributeError):
                a.compute()
        print('STATIC_DOMAINS_OK')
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
    assert "STATIC_DOMAINS_OK" in result.stdout


@pytest.mark.parametrize("choices", ["()", "(False, False)", "(self.first,)", "(object(),)"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_unproven_static_domains(tmp_path, monkeypatch, choices):
    source = STATIC_DOMAIN_SOURCE.replace("'first', choices=(False, True)", f"'first', choices={choices}")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="Static domain"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize("history_without_seed", [True, False])
@pytest.mark.parametrize("forwarded", [False, True])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_conditional_boolean_choices(tmp_path, monkeypatch, history_without_seed, forwarded):
    false_choices = "(False, True)" if history_without_seed else "(False,)"
    declaration = f"scope.static('second', choices=(True,) if self.first else {false_choices})"
    source = STATIC_DOMAIN_SOURCE.replace("scope.static('second', choices=(False, True), kernel_only=True)", declaration)
    if forwarded:
        source = source.replace(declaration, "declare_history(scope, self)")
        source += "\ndef declare_history(scope, owner):\n    " + declaration.replace("self.first", "owner.first") + "\n"
    source = source.replace("        self.values = ti.field", """        scope.anchor = scope.field(ti.i32, shape=())
        if self.first:
            scope.seed = scope.field(ti.i32, shape=(), initialization="zero")
        if self.second:
            scope.history = scope.field(ti.i32, shape=(), initialization="zero")
        self.values = ti.field""")
    source = source.replace("result = 10", "result = 10 + self.seed[None] + self.history[None]")
    source = source.replace("result = 20", "result = self.unreachable_input")
    package = _source_package(tmp_path, monkeypatch, source)
    ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    with Runtime("cpu") as runtime, load_package(runtime, tmp_path / "sdk") as loaded:
        cases = [(True, True, False, 10), (False, False, False, 40)]
        if history_without_seed:
            cases.append((False, True, True, 30))
        for first, second, third, expected in cases:
            instance = loaded.host.Model(3, first, second, third, 0)
            instance.compute()
            np.testing.assert_array_equal(instance.values.to_numpy(), np.arange(3) + expected)
        with pytest.raises(ValueError, match="outside.*domain"):
            loaded.host.Model(3, True, False, False, 0)


@pytest.mark.parametrize("mixed", [False, True])
def test_package_keeps_choices_reachable_on_another_target(mixed):
    from taichi_forge.aot._package_export.sources.targets import common_resource_schema, device_resource

    flag = {"kind": "static", "choices": [("bool", False), ("bool", True)]}
    restricted = {**flag, "excluded_static_pairs": [("adaptive", True, False)],
                  "excluded_static_groups": [(("adaptive", "seed"), False, True)]}
    signed = {**flag, "excluded_static_groups": [[["adaptive", "seed"], [False, True], True]]}
    views = {"cuda": {"history": restricted}, "x64": {"history": signed if mixed else flag}}
    for schemas in (views, dict(reversed(views.items()))):
        merged = common_resource_schema(schemas, pytest.fail)["history"]
        assert "excluded_static_pairs" not in merged
        assert "excluded_static_groups" not in merged
        assert device_resource(merged, "cuda")["excluded_static_pairs"] == restricted["excluded_static_pairs"]
        assert device_resource(merged, "cuda")["excluded_static_groups"] == restricted["excluded_static_groups"]
        if mixed:
            assert device_resource(merged, "x64")["excluded_static_groups"] == signed["excluded_static_groups"]


@pytest.mark.parametrize("narrow", [True, False])
@pytest.mark.parametrize("operator", ["and", "or"])
@pytest.mark.parametrize("negative", [False, True])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_compound_boolean_choices(tmp_path, monkeypatch, narrow, operator, negative):
    second = "not self.second" if negative else "self.second"
    predicate = f"self.first {operator} {second}"
    domain = "(False, True)" if narrow else "(True,)"
    if operator == "and":
        choices = f"{domain} if ({predicate}) else (False,)"
        forbidden = f"not ({predicate})"
    else:
        choices = f"(False,) if ({predicate}) else {domain}"
        forbidden = predicate
    if negative and narrow:
        # Invert the whole condition and exchange arms. Preserve the same
        # legal assignments, including optional choices on the active arm.
        choices = (f"(False,) if not ({predicate}) else {domain}" if operator == "and"
                   else f"{domain} if not ({predicate}) else (False,)")
    source = STATIC_DOMAIN_SOURCE.replace(
        "'third', choices=(False, True), kernel_only=True",
        "'third', choices=" + choices,
    )
    source = source.replace("'second', choices=(False, True), kernel_only=True", "'second', choices=(False, True)")
    source = source.replace("        self.values = ti.field", """        scope.anchor = scope.field(ti.i32, shape=())
        if self.first:
            scope.left = scope.field(ti.i32, shape=(), initialization="zero")
        if self.second:
            scope.right = scope.field(ti.i32, shape=(), initialization="zero")
        if self.third:
            scope.extra = scope.field(ti.i32, shape=(), initialization="zero")
        self.values = ti.field""")
    start = source.index("        result = 0")
    end = source.index("        return result", start)
    source = source[:start] + f"""        result = 0
        if ti.static(self.first):
            result += 1 + self.left[None]
        if ti.static(self.second):
            result += 2 + self.right[None]
        if ti.static(self.third):
            result += 4 + self.extra[None]
            if ti.static({forbidden}):
                result = self.unreachable_input
""" + source[end:]
    package = _source_package(tmp_path, monkeypatch, source)
    ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime("cpu") as runtime, load_package(runtime, tmp_path / "sdk") as loaded:
        active = operator == "and"
        for first, second in ((False, False), (True, False), (False, True), (True, True)):
            required = first == (second != negative) == active
            for third in (False, True):
                if third != required and (not narrow or third):
                    with pytest.raises(ValueError, match="outside.*domain"):
                        loaded.host.Model(3, first, second, third, 0)
                    continue
                instance = loaded.host.Model(3, first, second, third, 0)
                instance.compute()
                np.testing.assert_array_equal(instance.values.to_numpy(), np.arange(3) + first + 2 * second + 4 * third)


OWNER_STATIC_SOURCE = """
import taichi_forge as ti

@ti.data_oriented
class Storage:
    def __init__(self, heavy: bool):
        self.heavy = heavy
        scope = ti.experimental.ResourceScope(self)
        scope.static("heavy", choices=(False, True))
        scope.base = scope.field(ti.i32, shape=(), initialization="zero")
        if self.heavy:
            scope.extra = scope.field(ti.i32, shape=(), initialization="zero")

@ti.data_oriented
class Source:
    def __init__(self, storage: Storage, mode: bool):
        scope = ti.experimental.ResourceScope(self)
        scope.storage = storage
        self.mode = mode
        scope.static("mode", choices=(False, True))

    @ti.kernel
    def read(self) -> ti.i32:
        result = self.storage.base[None]
        if ti.static(self.mode):
            result += 1
        if ti.static(self.storage.heavy):
            result += 2 + self.storage.extra[None]
        return result

@ti.data_oriented
class Model:
    def __init__(self, source: Source):
        scope = ti.experimental.ResourceScope(self)
        scope.source = source
        scope.owner_static("source", "mode", choices=(True,))
        scope.owner_static("source", "storage.heavy", choices=(False,))

    @ti.kernel
    def run(self) -> ti.i32:
        result = 7
        if ti.static(not self.source.mode or self.source.storage.heavy):
            result = self.unreachable_input[None]
        return result
"""


FIXED_AXIS_SOURCE = """
import taichi_forge as ti

@ti.func
def stride(data: ti.template()):
    if ti.static(data.shape[1] >= 8):
        return ti.static(data.shape[1] // 2)
    else:
        return 1

@ti.func
def model_stride(data: ti.template()):
    result = 1
    if ti.static(data.shape[0] >= 8):
        result = data.shape[1] // 2
    return result

@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.a = scope.vector_field(3, ti.f32, shape=(scope.dim("n"), 4))
        scope.b = scope.vector_field(3, ti.f32, shape=(scope.dim("n"), 8))

    @ti.kernel
    def run(self) -> ti.i32:
        value = 100 * stride(self.a) + 10 * stride(self.b)
        if ti.static(self.a.shape[1] < self.b.shape[1]):
            value += self.b.shape[0]
        return value

    @ti.kernel
    def window(self) -> ti.i32:
        return 100 * model_stride(self.a) + 10 * model_stride(self.b) + self.b.shape[0]
"""


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_static_shape_keeps_only_declared_integer_axes(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, FIXED_AXIS_SOURCE)

    def check(api):
        # Swapping the model changes the window predicate, never the literal
        # axis that determines stride. Revisit the first size after rebinding.
        for size, expected in ((2, 112), (11, 251), (2, 112)):
            model = api.Model(size)
            assert model.run() == 140 + size
            assert model.window() == expected

    check(package)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        check(code.host)


OWNER_CHOICE_SOURCE = OWNER_STATIC_SOURCE.split("class Model:")[0] + """
class Model:
    def __init__(self, source: Source, use_extra: bool):
        scope = ti.experimental.ResourceScope(self)
        scope.source = source
        self.use_extra = use_extra
        scope.static("use_extra", choices=(False, True)
                     if self.source.storage.heavy and not self.source.mode else (False,))

    @ti.kernel
    def run(self) -> ti.i32:
        result = 7
        if ti.static(self.use_extra):
            result += 1 + self.source.storage.extra[None]
        return result

@ti.data_oriented
class Viewer:
    def __init__(self, model: Model):
        scope = ti.experimental.ResourceScope(self)
        scope.model = model

    @ti.kernel
    def read(self) -> ti.i32:
        return 2 if ti.static(self.model.use_extra) else 3
"""


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_static_choices_follow_input_paths(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, OWNER_CHOICE_SOURCE,
                              initializer="from .model import Model, Source, Storage, Viewer\n")

    def check(api, error):
        for heavy in (False, True):
            for mode in (False, True):
                source = api.Source(api.Storage(heavy), mode)
                assert source.read() == int(mode) + 2 * int(heavy)
                for use in (False, True):
                    if use and (not heavy or mode):
                        with pytest.raises(error, match="outside.*domain"):
                            api.Model(source, use)
                        continue
                    model = api.Model(source, use)
                    assert model.run() == 7 + int(use)
                    assert api.Viewer(model).read() == (2 if use else 3)

    check(package, ti.TaichiCompilationError)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        check(code.host, ValueError)


GUARDED_DOMAIN_SOURCE = '''
import taichi_forge as ti

@ti.data_oriented
class Policy:
    def __init__(self, single: bool):
        self.single = single
        scope = ti.experimental.ResourceScope(self)
        scope.static("single", choices=(False, True))

@ti.data_oriented
class Storage:
    def __init__(self, present: bool, single: bool):
        self.present = present
        scope = ti.experimental.ResourceScope(self)
        scope.static("present", choices=(False, True))
        if self.present:
            scope.policy = Policy(single)

@ti.data_oriented
class Model:
    def __init__(self, storage: Storage, active: bool, soft: bool, extra: bool):
        scope = ti.experimental.ResourceScope(self)
        scope.storage = storage
        self.active, self.soft, self.extra = active, soft, extra
        scope.static("active", choices=(False, True))
        if self.active:
            scope.static("soft", choices=(False, True))
        scope.static("extra", choices=(False, True) if (
            self.active and not self.soft and self.storage.present and not self.storage.policy.single
        ) else (False,))
        scope.out = scope.field(ti.i32, shape=())
        if self.extra:
            scope.payload = scope.field(ti.i32, shape=(), initialization="zero")

    @ti.kernel
    def run(self):
        self.out[None] = 0
        if ti.static(self.extra):
            if ti.static(self.soft or self.storage.policy.single):
                self.out[None] = self.unreachable[None]
            self.out[None] += 1 + self.payload[None]
'''


@pytest.mark.parametrize("invert", [False, True])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_static_choices_short_circuit_presence(tmp_path, monkeypatch, invert):
    import itertools

    source = GUARDED_DOMAIN_SOURCE
    if invert:
        source = source.replace('choices=(False, True) if (', 'choices=(False,) if (').replace(
            'self.active and not self.soft and self.storage.present and not self.storage.policy.single',
            'not self.active or self.soft or not self.storage.present or self.storage.policy.single',
        ).replace(') else (False,)', ') else (False, True)')
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import Model, Storage\n")

    def check(api, error):
        for present, single, active, soft, extra in itertools.product((False, True), repeat=5):
            storage = api.Storage(present, single)
            if extra and (not active or soft or not present or single):
                with pytest.raises(error, match="outside.*domain"):
                    api.Model(storage, active, soft, extra)
            else:
                model = api.Model(storage, active, soft, extra)
                model.run()
                assert model.out[None] == int(extra)

    check(package, ti.TaichiCompilationError)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        check(code.host, ValueError)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_static_choices_share_host_predicate(tmp_path, monkeypatch):
    policy = '''def allowed(disabled, present):
    return present and not disabled

def supported(single):
    return not single

'''
    source = 'from .policy import allowed, supported\n' + GUARDED_DOMAIN_SOURCE.replace(
        '        if self.active:\n            scope.static("soft"', '        scope.static("soft"'
    ).replace(
        "self.active and not self.soft and self.storage.present and not self.storage.policy.single",
        "allowed(self.soft, self.active) and self.storage.present and supported(self.storage.policy.single)",
    )
    package = _source_package(
        tmp_path, monkeypatch, source, initializer="from .model import Model, Storage, allowed\n",
        extra_modules={"policy": policy},
    )

    def check(api, error, invert):
        for active, soft in ((False, False), (False, True), (True, False), (True, True)):
            storage = api.Storage(True, False)
            assert api.allowed(soft, active) is ((active != invert) and not soft)
            if api.allowed(soft, active):
                obj = api.Model(storage, active, soft, True)
                obj.run()
                assert obj.out[None] == 1
            else:
                with pytest.raises(error, match="outside.*domain"):
                    api.Model(storage, active, soft, True)
        with pytest.raises(error, match="outside.*domain"):
            api.Model(api.Storage(True, True), not invert, False, True)
        api.Model(api.Storage(False, False), True, False, False)

    for invert in (False, True):
        if invert:
            # Change only the imported rule. Reuse the same source root and build cache.
            (Path(package.__file__).parent / "policy.py").write_text(
                policy.replace("return present", "return not present"), encoding="utf8"
            )
            for name in ("definition_fixture.policy", "definition_fixture.model", "definition_fixture"):
                monkeypatch.delitem(sys.modules, name)
            package = importlib.import_module("definition_fixture")
        check(package, ti.TaichiCompilationError, invert)
        target = tmp_path / f"sdk-{int(invert)}"
        ti.aot.export_package(package, target, build_cache=tmp_path / "cache")
        with Runtime("cpu") as runtime, load_package(runtime, target) as code:
            check(code.host, ValueError, invert)


@pytest.mark.parametrize("predicate, body", [
    ("allowed(self.active, self.soft)", "return a and not b"),
    ("allowed(self.storage.present, self.storage.policy.single)", "return a and not b"),
    ("allowed(self.active, self.active)", "print(a); return a and not b"),
    ("allowed(self.active, self.active)", "return a and external"),
    ("allowed(self.active, self.active)", "return a"),
    ("allowed(self.active, self.active)", "return a and b()"),
    ("allowed(self.active, self.active) or self.active", "return a and not b"),
])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_static_choices_reject_unproven_helpers(tmp_path, monkeypatch, predicate, body):
    # Python evaluates both arguments before entering the helper. Its first
    # argument cannot establish presence for a read in the second argument.
    source = f"def allowed(a, b):\n    {body}\n\n" + GUARDED_DOMAIN_SOURCE.replace(
        "self.active and not self.soft and self.storage.present and not self.storage.policy.single", predicate
    )
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import Model, Storage\n")
    with pytest.raises(ValueError, match="Conditional choices"):
        ti.aot.export_package(package, tmp_path / "sdk")


@pytest.mark.parametrize("predicate", [
    "not self.soft and self.active",
    "not self.active and not self.soft",
    "self.active or not self.soft",
    "not self.storage.policy.single and self.storage.present",
    "not self.storage.present and not self.storage.policy.single",
    "self.storage.present or not self.storage.policy.single",
])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_static_choices_require_presence_before_read(tmp_path, monkeypatch, predicate):
    source = GUARDED_DOMAIN_SOURCE.replace(
        "self.active and not self.soft and self.storage.present and not self.storage.policy.single", predicate
    )
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import Model, Storage\n")
    with pytest.raises(ValueError, match="Conditional choices"):
        ti.aot.export_package(package, tmp_path / "sdk")


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_static_choices_follow_referenced_layout(tmp_path, monkeypatch):
    source = '''
import taichi_forge as ti

@ti.data_oriented
class Policy:
    def __init__(self, storage, single: bool):
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference("parent", storage)
        self.single = single
        scope.static("single", choices=(False, True))
        scope.values = scope.field(ti.f32 if self.single else ti.f64, shape=1, initialization="zero")

@ti.data_oriented
class Storage:
    def __init__(self, present: bool, single: bool):
        scope = ti.experimental.ResourceScope(self)
        self.present = present
        scope.static("present", choices=(False, True))
        if self.present:
            scope.policy = Policy(self, single)

@ti.data_oriented
class Model:
    def __init__(self, storage: Storage, extra: bool):
        scope = ti.experimental.ResourceScope(self)
        scope.storage = storage
        self.active = storage.present
        scope.static("active", choices=(False, True))
        self.extra = extra
        scope.static("extra", choices=(False, True) if (
            self.active and self.storage.present and not self.storage.policy.single
        ) else (False,))
        if self.active:
            scope.owner_reference("policy", self.storage.policy)
        scope.offset = scope.field(ti.i32, shape=(), initialization="zero")
        if self.extra:
            scope.bias = scope.field(ti.i32, shape=(), initialization="zero")

    @ti.kernel
    def run(self):
        self.policy.values[0] += 2 + self.offset[None]
        if ti.static(self.extra):
            if ti.static(self.policy.single):
                self.policy.values[0] += self.unreachable[None]
            self.policy.values[0] += 1 + self.bias[None]
'''
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import Model, Storage\n")

    def check(api, error):
        for present, single in ((False, False), (True, True), (True, False)):
            storage = api.Storage(present, single)
            plain = api.Model(storage, False)
            if present:
                plain.run()
                values = storage.policy.values.to_numpy()
                assert values.dtype == (np.float32 if single else np.float64)
                assert values[0] == 2
            if not present or single:
                with pytest.raises(error, match="outside.*domain"):
                    api.Model(storage, True)
            else:
                api.Model(storage, True).run()
                assert storage.policy.values.to_numpy()[0] == 5

    check(package, ti.TaichiCompilationError)
    manifest = ti.aot.export_package(package, tmp_path / "sdk", artifact_format="unified-bc-library")
    entries = manifest["base"]["entries"].values()
    assert sum(entry["definition"].endswith(".Model.run") for entry in entries) == 3
    ti.reset()
    with Runtime("x64") as runtime, load_package(runtime, tmp_path / "sdk") as code:
        check(code.host, ValueError)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_static_choices_reject_unknown_input_without_owners(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti

@ti.data_oriented
class Model:
    def __init__(self, active: bool):
        self.active = active
        scope = ti.experimental.ResourceScope(self)
        scope.static("active", choices=(False,) if self.unknown.locked else (False, True))

    @ti.kernel
    def run(self) -> ti.i32:
        return 1
"""
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match="Conditional choices require a declared owner input"):
        ti.aot.export_package(package, tmp_path / "sdk")


@pytest.mark.parametrize("member", ["missing", "storage", "storage.base", "storage.extra"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_static_choices_require_boolean_input_leaf(tmp_path, monkeypatch, member):
    source = OWNER_CHOICE_SOURCE.replace("self.source.storage.heavy", "self.source." + member)
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match="Conditional choices"):
        ti.aot.export_package(package, tmp_path / "sdk")


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_owner_static_is_local_to_the_consumer(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, OWNER_STATIC_SOURCE,
                              initializer="from .model import Model, Source, Storage\n")
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    instance = package.Model(package.Source(package.Storage(False), True))
    assert instance.run() == 7
    with pytest.raises(ValueError, match="consumer domain"):
        package.Model(package.Source(package.Storage(True), True))
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for heavy in (False, True):
            for mode in (False, True):
                source = code.host.Source(code.host.Storage(heavy), mode)
                assert source.read() == int(mode) + 2 * int(heavy)
                if mode and not heavy:
                    assert code.host.Model(source).run() == 7
                else:
                    with pytest.raises(ValueError, match="consumer domain"):
                        code.host.Model(source)


@pytest.mark.parametrize("path", ["missing", "storage", "storage.extra"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_owner_static_requires_a_declared_leaf(tmp_path, monkeypatch, path):
    source = OWNER_STATIC_SOURCE.replace('"storage.heavy"', repr(path))
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match="owner_static"):
        ti.aot.export_package(package, tmp_path / "sdk")


def test_package_skips_pair_unreachable_on_every_target():
    from taichi_forge.aot._package_export.sources.targets import common_resource_schema, device_resource

    flag = {"kind": "static", "choices": [("bool", False), ("bool", True)]}
    disabled = {**flag, "choices": [("bool", False)]}
    gpu = {**flag, "excluded_static_pairs": [("constrained", True, True)]}
    views = {target: {"projection": role, "constrained": flag}
             for target, role in (("x64", disabled), ("cuda", gpu), ("vulkan", gpu))}
    for schemas in (views, dict(reversed(views.items()))):
        projection = common_resource_schema(schemas, pytest.fail)["projection"]
        assert projection["excluded_static_pairs"] == gpu["excluded_static_pairs"]
        cpu = device_resource(projection, "x64")
        assert cpu["choices"] == disabled["choices"]
        assert "excluded_static_pairs" not in cpu


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_an_uncompiled_declared_static_branch(tmp_path, monkeypatch):
    source = STATIC_DOMAIN_SOURCE.replace("result = 10", "result = self.unqualified_parameter")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="undeclared capture self.unqualified_parameter"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()
