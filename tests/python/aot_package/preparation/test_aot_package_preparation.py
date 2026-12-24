"""Preparation domains, groups, free calls and context aliases."""

import subprocess
import sys
import textwrap

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _source_package
from tests.python.aot_package.support.resources import (
    CONTEXT_FIELDS_SOURCE,
    RESOURCE_CONTEXT_SOURCE,
    _resource_context_fixture,
)

PREPARATION_FIELDS_SOURCE = """
import taichi_forge as ti
from resource_contexts import resource_group, read_events
constructors = 0
preparations = 0
@ti.data_oriented
class Model:
    def __init__(self):
        global constructors
        constructors += 1
        self.n = 0
    def prepare(self, n: int, fail=False):
        global preparations
        preparations += 1
        self.n = n
        with resource_group(self, 'state', initialization='zero') as scope:
            scope.values = scope.field(ti.i32, shape=scope.dim('n'))
            if fail:
                raise ValueError('preparation failure')
    @ti.kernel
    def step(self, delta: ti.i32):
        for i in self.values:
            self.values[i] += delta
    def graph(self):
        builder = ti.graph.GraphBuilder()
        delta = ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'delta', ti.i32)
        builder.dispatch(self.step, delta)
        return builder.compile()
"""


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
@pytest.mark.parametrize("publication", ("direct", "configured", "rebound", "deleted"))
def test_package_free_preparation_connects_child_constructor_input(tmp_path, monkeypatch, publication):
    source = """
import taichi_forge as ti
preparations = 0
@ti.data_oriented
class Child:
    def __init__(self, source, fail=False):
        fields = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=fields)
        scope.owner_reference('source', source)
        scope.work = scope.field(ti.i32, shape=scope.owner_dim('source', 'n'), initialization='zero')
        self.tree = fields.finalize()
        if fail:
            raise ValueError('child preparation failure')
    @ti.kernel
    def step(self, delta: ti.i32):
        for i in self.source.values:
            self.source.values[i] += delta
            self.work[i] += delta * 2
    def graph(self):
        builder = ti.graph.GraphBuilder()
        delta = ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'delta', ti.i32)
        builder.dispatch(self.step, delta)
        return builder.compile()
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.field(ti.i32, shape=scope.dim('n'), initialization='zero')
    def prepare(self, fail=False):
        if getattr(self, 'child', None) is None:
            allocate_child(self, fail)
        return self.child
def allocate_child(owner, fail=False):
    global preparations
    preparations += 1
    scope = ti.experimental.ResourceScope(owner)
    scope.child = Child(owner, fail)
"""
    if publication != "direct":
        source = source.replace(
            "    scope.child = Child(owner, fail)",
            "    from .model import Child as PreparedChild\n"
            "    child = PreparedChild(owner)\n    child.configure(fail)\n    scope.child = child",
        ).replace(
            "    @ti.kernel\n    def step(self, delta: ti.i32):",
            "    def configure(self, fail):\n"
            "        if fail:\n            raise ValueError('child preparation failure')\n"
            "    @ti.kernel\n    def step(self, delta: ti.i32):",
        )
    if publication in ("rebound", "deleted"):
        change = "child = None" if publication == "rebound" else "del child"
        source = source.replace("    scope.child = child", f"    {change}\n    scope.child = child")
    package = _source_package(tmp_path, monkeypatch, source)
    if publication in ("rebound", "deleted"):
        with pytest.raises(ti.aot.PackageExportError, match="ResourceScope use requires"):
            ti.aot.check_package(package)
        assert sys.modules["definition_fixture.model"].preparations == 0
        return
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].preparations == 0
    original = package.Model(3)
    original.values.fill(0)
    original.prepare().step(7)
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(3), code.host.Model(19)
        registered = set(runtime._resources)
        with pytest.raises(ValueError, match="child preparation failure"):
            a.prepare(fail=True)
        assert not hasattr(a, "child") and set(runtime._resources) == registered
        child = a.prepare()
        assert a.prepare() is child and child.source is a
        child.step(7)
        b.prepare().step(11)
        np.testing.assert_array_equal(a.values.to_numpy(), original.values.to_numpy())
        np.testing.assert_array_equal(b.values.to_numpy(), 11)
        call = child.graph().bind({"delta": 3})
        call.run()
        np.testing.assert_array_equal(child.work.to_numpy(), 20)
        call.close()
        child.tree.destroy()
        b.child.step(1)
        np.testing.assert_array_equal(b.child.work.to_numpy(), 24)
    probe = tmp_path / "consume_prepared_child.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc, sys
        import numpy as np
        class NoSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            a, b = code.host.Model(13), code.host.Model(67)
            registered = set(runtime._resources)
            try:
                a.prepare(fail=True)
            except ValueError as error:
                assert str(error) == 'child preparation failure'
            else:
                raise AssertionError('failed preparation accepted')
            assert not hasattr(a, 'child') and set(runtime._resources) == registered
            child = a.prepare()
            assert a.prepare() is child and child.source is a
            call = child.graph().bind({'delta': 5})
            call.run()
            b.prepare().step(9)
            np.testing.assert_array_equal(a.values.to_numpy(), 5)
            np.testing.assert_array_equal(child.work.to_numpy(), 10)
            np.testing.assert_array_equal(b.child.work.to_numpy(), 18)
            call.close()
            child.tree.destroy()
            b.child.step(1)
            np.testing.assert_array_equal(b.child.work.to_numpy(), 20)
        print('PREPARED_CHILD_SOURCE_FREE_OK')
        """),
        encoding="utf8",
    )
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = subprocess.run(
        [sys.executable, "-B", str(probe), str(tmp_path / "sdk"), manifest["target"]],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PREPARED_CHILD_SOURCE_FREE_OK" in result.stdout


PREPARATION_DOMAIN_SOURCE = """
import taichi_forge as ti
from resource_contexts import resource_group
preparations = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, active: bool):
        self.n = n
        prepare(self, active)
        with resource_group(self, 'result', initialization='zero') as fields:
            fields.base = fields.field(ti.i32, shape=fields.dim('n'))
            if self.active:
                fields.extra = fields.field(ti.i32, shape=fields.dim('n'))
    @ti.kernel
    def step(self, delta: ti.i32):
        for i in self.base:
            self.base[i] += self.work[i] + delta
            if ti.static(self.active):
                self.extra[i] += delta * 2
def prepare(owner, active):
    global preparations
    preparations += 1
    owner.active = active
    declarations = ti.experimental.ResourceScope(owner)
    declarations.static('active', choices=(False, True))
    with resource_group(owner, 'work', initialization='zero') as fields:
        fields.work = fields.field(ti.i32, shape=fields.dim('n'))
"""


@pytest.mark.parametrize("declared_presence", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_conditional_preparation_declares_whole_group_presence(tmp_path, monkeypatch, declared_presence):
    source = """
import taichi_forge as ti
from resource_contexts import resource_group
@ti.data_oriented
class Model:
    def __init__(self, n: int, prepared: bool, law: bool):
        self.n, self.prepared, self.law = n, prepared, law
        self.storage_active = False
        declarations = ti.experimental.ResourceScope(self)
        declarations.static('prepared', choices=(False, True))
        declarations.static('law', choices=(False, True))
        declarations.static('storage_active', choices=(False, True))
        with resource_group(self, 'output', initialization='zero') as fields:
            fields.out = fields.field(ti.i32, shape=fields.dim('n'))
        if self.prepared:
            prepare(self)
    @ti.kernel
    def step(self):
        for i in self.out:
            if ti.static(self.law):
                self.out[i] = i + self.phase[i] + self.scratch[i]
            else:
                self.out[i] = 7
    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step)
        return builder.compile()

def prepare(owner):
    owner.storage_active = True
    declarations = ti.experimental.ResourceScope(owner)
    declarations.static('storage_active', choices=(False, True))
"""
    allocation = """    with resource_group(owner, 'phase', initialization='zero') as fields:
        fields.phase = fields.field(ti.i32, shape=fields.dim('n'))
    if owner.law:
        with resource_group(owner, 'law', initialization='zero') as fields:
            fields.scratch = fields.field(ti.i32, shape=fields.dim('n'))
"""
    source += ("    if owner.storage_active:\n" + textwrap.indent(allocation, "    ")
               if declared_presence else allocation)
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert not manifest["entry_families"]
    step = next(entry for entry in manifest["entries"].values() if entry["definition"].endswith(".Model.step"))
    phase = next(item for item in step["captures"] if item["name"] == "phase")
    if declared_presence:
        assert phase["nullable_boolean"] == ["storage_active"]
        assert phase["optional_array"]["ndim"] == 1
        schema = manifest["owners"]["definition_fixture.model.Model"]
        assert schema["phase"]["conditions"] == {"storage_active": True}
        assert schema["scratch"]["conditions"] == {"storage_active": True, "law": True}
    else:
        assert "nullable_boolean" not in phase and "optional_array" not in phase
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for prepared, law in ((False, False), (True, False), (True, True)):
            normal = package.Model(5, prepared, law)
            normal.step()
            loaded = code.host.Model(5, prepared, law)
            assert hasattr(loaded, "phase") == prepared
            assert hasattr(loaded, "scratch") == (prepared and law)
            assert loaded.storage_active == prepared
            if not declared_presence and not prepared:
                # A conditional caller alone does not declare allocation
                # presence. Missing ordinary fields must still be rejected.
                with pytest.raises(AttributeError, match="phase"):
                    loaded.step()
                continue
            loaded.step()
            np.testing.assert_array_equal(loaded.out.to_numpy(), normal.out.to_numpy())
            with loaded.graph().bind({}) as bound:
                loaded.law = not law
                bound.run()
            np.testing.assert_array_equal(loaded.out.to_numpy(), normal.out.to_numpy())
        if declared_presence:
            invalid = code.host.Model(5, False, True)
            invalid.out.from_numpy(np.full(5, 99, dtype=np.int32))
            with pytest.raises(ValueError, match="presence"):
                invalid.step()
            with pytest.raises(ValueError, match="presence"):
                invalid.graph().bind({})
            np.testing.assert_array_equal(invalid.out.to_numpy(), 99)
            assert not hasattr(invalid, "phase") and not hasattr(invalid, "scratch")


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
@pytest.mark.parametrize("second", ["same", "different", "kernel_only"])
def test_package_preparation_reuses_identical_static_domains(tmp_path, monkeypatch, second):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        first(self)
        second(self)
    @ti.kernel
    def read(self) -> ti.i32:
        result = 1
        if ti.static(self.enabled):
            result = 7
        return result
    def toggle(self):
        self.enabled = not self.enabled
        second(self)
def first(owner):
    scope = ti.experimental.ResourceScope(owner)
    scope.static('enabled', choices=(False, True))
def second(owner):
    scope = ti.experimental.ResourceScope(owner)
    scope.static('enabled', choices=(False, True))
"""
    if second == "different":
        source = source.rsplit("choices=(False, True)", 1)
        source = "choices=(False,)".join(source)
    elif second == "kernel_only":
        source = source.rsplit("choices=(False, True)", 1)
        source = "choices=(False, True), kernel_only=True".join(source)
    package = _source_package(tmp_path, monkeypatch, source)
    if second != "same":
        with pytest.raises(ti.aot.PackageExportError, match="domains conflict|Repeated construction"):
            ti.aot.export_package(package, tmp_path / "sdk")
        return
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    read, = (entry for entry in manifest["entries"].values() if entry["definition"].endswith(".Model.read"))
    enabled, = (item for item in read["captures"] if item["name"] == "enabled")
    assert tuple(map(tuple, enabled["prepare_static"])) == (("bool", False), ("bool", True))
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(False), code.host.Model(True)
        assert a.read() == 1 and b.read() == 7
        a.toggle()
        assert a.read() == 7 and b.read() == 7


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_preparation_domains_apply_across_helpers(tmp_path, monkeypatch):
    source = PREPARATION_DOMAIN_SOURCE
    start = source.index("def prepare(owner, active):")
    source = (
        source[:start]
        .replace(
            "from resource_contexts import resource_group",
            "from resource_contexts import resource_group\nfrom .options import prepare_options\n"
            "from .allocation import prepare_work",
        )
        .replace("prepare(self, active)", "prepare_options(self, active)\n        prepare_work(self)")
    )
    source = source.replace("self.work[i] + delta", "delta").replace(
        "self.extra[i] += delta * 2", "self.extra[i] += self.work[i] + delta * 2"
    )
    package, _ = _resource_context_fixture(
        tmp_path,
        monkeypatch,
        model=source,
        extra_modules={
            "options": """
import taichi_forge as ti
def prepare_options(owner, active):
    owner.active = active
    scope = ti.experimental.ResourceScope(owner)
    scope.static('active', choices=(False, True))
    owner.host_note = host_policy(scope.n, getattr(scope, 'active', False))
def host_policy(n, active):
    return (n * 2, active)
""",
            "allocation": """
from resource_contexts import resource_group
import taichi_forge as ti
def prepare_work(owner):
    if owner.active:
        with resource_group(owner, 'work', initialization='zero') as scope:
            scope.work = scope.field(ti.i32, shape=scope.dim('n'))
""",
        },
    )
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(5, False), code.host.Model(17, True)
        assert not hasattr(a, "work") and b.work.shape == (17,)
        assert a.host_note == (10, False) and b.host_note == (34, True)
        a.step(3)
        b.step(7)
        np.testing.assert_array_equal(a.base.to_numpy(), 3)
        np.testing.assert_array_equal(b.base.to_numpy(), 7)
        np.testing.assert_array_equal(b.extra.to_numpy(), 14)


@pytest.mark.parametrize(
    "values_only, early_return",
    [(False, False), (True, False), (False, True)],
    ids=["fields", "values", "return_guard"],
)
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_free_preparation_domains_precede_constructor_guards(tmp_path, monkeypatch, values_only, early_return):
    model = PREPARATION_DOMAIN_SOURCE
    if values_only:
        model = model.replace("self.work[i] + delta", "self.offset + delta")
        model = (
            model[: model.index("    declarations = ti.experimental.ResourceScope(owner)")]
            + """    owner.offset = owner.n * 2
    declarations = ti.experimental.ResourceScope(owner)
    declare_roles(declarations, ti.i32)
def declare_roles(scope, integer_type):
    scope.static('active', choices=(False, True))
    scope.value('offset', integer_type)
"""
        )
    if early_return:
        model = model.replace("prepare(self, active)", "self.prepare_status = prepare(self, active)")
        model = model.replace("self.work[i] + delta", "delta")
        model = model.replace(
            "self.extra[i] += delta * 2",
            "self.extra[i] += delta * 2\n                self.base[i] += self.work_alias[i]",
        )
        model = model.replace(
            "    with resource_group(owner, 'work'",
            "    if not owner.active:\n        return\n    with resource_group(owner, 'work'",
        )
        model += "\n        fields.borrow('work_alias', owner.work, source_scope=True)\n    owner.work.from_numpy(np.full(owner.n, 2, dtype=np.int32))\n    return 'prepared'\n"
    start = model.index("def prepare(owner,")
    extra = {
        "preparation": "import numpy as np\nimport taichi_forge as ti\nfrom resource_contexts import resource_group\npreparations = 0\n"
        + model[start:]
    }
    model = "from .preparation import prepare\n" + model[:start]
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=model, extra_modules=extra)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.preparation"].preparations == 0
    assert len(manifest["entries"]) == 3  # Two dependent implementations and the fixture's free Kernel.
    reference = package.Model(3, True)
    reference.step(4)
    np.testing.assert_array_equal(reference.base.to_numpy(), 4 + 6 * values_only + 2 * early_return)
    np.testing.assert_array_equal(reference.extra.to_numpy(), 8)
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7, True), code.host.Model(19, False)
        a.step(4)
        b.step(9)
        np.testing.assert_array_equal(a.base.to_numpy(), 4 + 14 * values_only + 2 * early_return)
        np.testing.assert_array_equal(a.extra.to_numpy(), 8)
        np.testing.assert_array_equal(b.base.to_numpy(), 9 + 38 * values_only)
        assert not hasattr(b, "extra")
        if early_return:
            assert not hasattr(b, "work")
            assert a.work_alias is a.work and not hasattr(b, "work_alias")
            assert a.prepare_status == "prepared" and b.prepare_status is None
    probe = tmp_path / "consume_domains.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc, sys
        import numpy as np
        class NoSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture', 'resource_contexts'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        values_only = sys.argv[3] == 'True'
        early_return = sys.argv[4] == 'True'
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            a, b = code.host.Model(11, False), code.host.Model(23, True)
            a.step(3)
            b.step(5)
            np.testing.assert_array_equal(a.base.to_numpy(), 3 + 22 * values_only)
            np.testing.assert_array_equal(b.base.to_numpy(), 5 + 46 * values_only + 2 * early_return)
            np.testing.assert_array_equal(b.extra.to_numpy(), 10)
            assert not hasattr(a, 'extra')
            if early_return:
                assert not hasattr(a, 'work')
                assert b.work_alias is b.work and not hasattr(a, 'work_alias')
                assert a.prepare_status is None and b.prepare_status == 'prepared'
        print('PREPARATION_DOMAINS_SOURCE_FREE_OK')
    """),
        encoding="utf8",
    )
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            str(probe),
            str(tmp_path / "sdk"),
            manifest["target"],
            str(values_only),
            str(early_return),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PREPARATION_DOMAINS_SOURCE_FREE_OK" in result.stdout


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize("case", ["kernel_only", "escape"])
@pytest.mark.parametrize("values_only", [False, True])
def test_package_preparation_domains_do_not_bypass_full_admission(tmp_path, monkeypatch, case, values_only):
    source = PREPARATION_DOMAIN_SOURCE
    if values_only:
        source = source[: source.index("    with resource_group(owner, 'work'")]
    if case == "kernel_only":
        source = source.replace("choices=(False, True)", "choices=(False, True), kernel_only=True")
        message = "declared boolean owner static"
    else:
        source += "\n    owner.escaped = " + ("declarations" if values_only else "fields") + "\n"
        message = "ResourceScope use requires"
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    with pytest.raises(ti.aot.PackageExportError, match=message):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize(
    "guard, diagnostic",
    [
        ("if not owner.active:\n        return 1", "bare return guards"),
        ("if not active:\n        return", "declared boolean owner static"),
        ("for unused in range(1):\n        return", "bare return guards"),
    ],
)
def test_package_free_preparation_rejects_unproved_return_paths(tmp_path, monkeypatch, guard, diagnostic):
    source = PREPARATION_DOMAIN_SOURCE.replace(
        "    with resource_group(owner, 'work'", "    " + guard + "\n    with resource_group(owner, 'work'"
    )
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    with pytest.raises(ti.aot.PackageExportError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cpu)
    assert sys.modules["definition_fixture.model"].preparations == 0
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize("opposite", [False, True])
def test_package_preparation_alias_requires_allocation_guard(tmp_path, monkeypatch, opposite):
    source, allocation = PREPARATION_DOMAIN_SOURCE.split("    with resource_group(owner, 'work'", 1)
    source += "    if owner.active:\n" + textwrap.indent("    with resource_group(owner, 'work'" + allocation, "    ")
    if opposite:
        source += "    if not owner.active:\n    "
    source += "    declarations.borrow('work_alias', owner.work, source_scope=True)\n"
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    with pytest.raises(ti.aot.PackageExportError, match="allocation and its presence guards"):
        ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cpu)
    assert not (tmp_path / "sdk").exists()


def _free_preparation_source():
    model = PREPARATION_FIELDS_SOURCE
    start, end = model.index("    def prepare("), model.index("    @ti.kernel")
    prepare = textwrap.dedent(model[start:end]).replace("self", "owner")
    body = "    def prepare(self, n: int, fail=False):\n        prepare(self, n, fail=fail)\n"
    body += "    def prepare_again(self, n):\n        prepare(self, n)\n"
    return model[:start] + body + model[end:] + "\n" + prepare + "\nclass Alternate(Model):\n    pass\n"


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize('unproven', [False, True])
def test_package_repeated_preparation_retains_each_call_site(tmp_path, monkeypatch, unproven):
    model = _free_preparation_source().replace(
        '    def prepare_again(self, n):\n        prepare(self, n)\n',
        ''.join(f'    def prepare_again_{i}(self, n):\n        prepare(self, n)\n' for i in range(8)),
    )
    if unproven:
        model += '\ndef unknown_owner():\n    prepare(object(), 3)\n'
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=model)
    if unproven:
        with pytest.raises(ti.aot.PackageExportError, match='preparation call has no proven owner receiver'):
            ti.aot.check_package(package)
    else:
        assert ti.aot.check_package(package)['declaration_check'] == 'passed'
    assert package.model.preparations == 0
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == 0


@pytest.mark.parametrize("single_choice", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_preparation_reuses_declared_type_branch(tmp_path, monkeypatch, single_choice):
    source = """
import taichi_forge as ti
from resource_contexts import resource_group
@ti.data_oriented
class Model:
    def __init__(self):
        self.n = 0
        self.wide = False
        scope = ti.experimental.ResourceScope(self)
        scope.static('wide', choices=(False, True))
    def prepare(self, n: int, wide: bool):
        prepare(self, n, wide)
    @ti.kernel
    def step(self, delta: ti.i32):
        if ti.static(self.wide):
            for i in self.wide_values:
                self.wide_values[i] += ti.u64(delta) + ti.u64(1 << 33)
        else:
            for i in self.narrow_values:
                self.narrow_values[i] += ti.u32(delta)
    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'delta', ti.i32))
        return builder.compile()
def prepare(owner, n: int, wide: bool):
    owner.n, owner.wide = n, wide
    with resource_group(owner, 'keys', initialization='zero') as fields:
        fields.order = fields.field(ti.i32, shape=fields.dim('n'))
        if owner.wide:
            fields.wide_values = fields.field(ti.u64, shape=fields.dim('n'))
        else:
            fields.narrow_values = fields.field(ti.u32, shape=fields.dim('n'))
"""
    if single_choice:
        source = source.replace("choices=(False, True)", "choices=(False,)")
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert len(manifest["entries"]) == (2 if single_choice else 3)  # Plus the unrelated public free Kernel.
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(), code.host.Model()
        a.prepare(7, False)
        old = a.narrow_values
        call = a.graph().bind({"delta": 3})
        a.prepare(19, not single_choice)
        b.prepare(5, False)
        a.step(5)
        b.step(9)
        call.run()
        np.testing.assert_array_equal(old.to_numpy(), 3)
        current = a.narrow_values if single_choice else a.wide_values
        np.testing.assert_array_equal(current.to_numpy(), 5 if single_choice else (1 << 33) + 5)
        np.testing.assert_array_equal(b.narrow_values.to_numpy(), 9)
        call.close()


@pytest.mark.parametrize(
    "inherited", [False, True, "free", "free_external", "free_forwarding", "free_local", "free_options"]
)
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_late_resource_context_preserves_generations(tmp_path, monkeypatch, inherited):
    model = PREPARATION_FIELDS_SOURCE
    extra_modules = {}
    if inherited in ("free", "free_external", "free_forwarding", "free_local", "free_options"):
        model = _free_preparation_source()
        if inherited == "free_options":
            model = model.replace("        prepare(self, n, fail=fail)", "        forward_options(self, n, fail)")
            model += "\ndef forward_options(owner, n, fail):\n    options = dict(fail=fail)\n    prepare(owner, n, **options)\n"
        if inherited == "free_forwarding":
            model += "\ndef forward(owner, n, fail=False):\n    prepare(owner, n, fail=fail)\n"
            model = model.replace(
                "    def prepare_again(self, n):",
                "    def prepare_external(self, other):\n        forward(other, 3)\n    def prepare_again(self, n):",
            )
        if inherited in ("free_external", "free_local"):
            start, end = model.index("def prepare(owner,"), model.index("class Alternate")
            extra_modules["preparation"] = (
                "import taichi_forge as ti\nfrom resource_contexts import resource_group\npreparations = 0\n"
                + model[start:end]
            )
            if inherited == "free_local":
                model = model[:start] + model[end:]
                model = model.replace(
                    "        prepare(self, n, fail=fail)",
                    "        from .preparation import prepare as allocate\n        allocate(self, n, fail=fail)",
                ).replace(
                    "        prepare(self, n)",
                    "        from . import preparation as allocations\n        allocations.prepare(self, n)",
                )
            else:
                model = model[:start] + "from .preparation import prepare\n" + model[end:]
    elif inherited:
        start, end = model.index("    def prepare("), model.index("    @ti.kernel")
        prepare = model[start:end]
        model = model[:start] + model[end:]
        model = model.replace(
            "@ti.data_oriented\nclass Model:",
            "class Workspace:\n" + prepare + "\n@ti.data_oriented\nclass Model(Workspace):",
        )
    package, source = _resource_context_fixture(tmp_path, monkeypatch, model=model, extra_modules=extra_modules)
    module = sys.modules["definition_fixture.model"]
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] >= (62 if inherited else 53)
    assert module.constructors == module.preparations == 0
    original = package.Model()
    original.prepare(3)
    original.step(5)
    np.testing.assert_array_equal(original.values.to_numpy(), 5)
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        registered = set(runtime._resources)
        a, b = code.host.Model(), code.host.Model()
        if inherited in ("free", "free_external", "free_forwarding", "free_local", "free_options"):
            b = sys.modules[code.host.Model.__module__].Alternate()
        assert set(runtime._resources) == registered
        if inherited == "free_forwarding":
            host = sys.modules[code.host.Model.__module__]
            before = host.preparations
            with pytest.raises(ValueError, match="declared receiver contract"):
                host.forward(object(), 7)
            assert host.preparations == before
            assert set(runtime._resources) == registered
            a.prepare_external(b)
            host.forward(a, 3)
            a.step(5)
            np.testing.assert_array_equal(a.values.to_numpy(), original.values.to_numpy())
        a.prepare(7)
        b.prepare(29)
        a.step(2)
        b.step(9)
        old_values = a.values
        old_tree = a.tree
        old_call = a.graph().bind({"delta": 3})
        a.prepare(65)
        assert a.values is not old_values
        a.step(4)
        old_call.run()
        np.testing.assert_array_equal(old_values.to_numpy(), 5)
        np.testing.assert_array_equal(a.values.to_numpy(), 4)
        np.testing.assert_array_equal(b.values.to_numpy(), 9)
        latest = a.values
        registered = set(runtime._resources)
        with pytest.raises(ValueError, match="preparation failure"):
            a.prepare(65, fail=True)
        assert a.values is latest
        assert set(runtime._resources) == registered
        a.step(1)
        np.testing.assert_array_equal(a.values.to_numpy(), 5)
        old_call.close()
        old_tree.destroy()
        b.step(1)
        np.testing.assert_array_equal(b.values.to_numpy(), 10)
    probe = tmp_path / "consume_preparation.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc, sys
        import numpy as np
        class NoSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture', 'resource_contexts'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            baseline = set(runtime._resources)
            a, b = code.host.Model(), code.host.Model()
            assert set(runtime._resources) == baseline
            host = sys.modules[code.host.Model.__module__]
            if hasattr(host, 'forward'):
                host.forward(a, 5)
                a.prepare_external(b)
                before = host.preparations
                try:
                    host.forward(object(), 7)
                except ValueError as error:
                    assert 'declared receiver contract' in str(error)
                else:
                    raise AssertionError('invalid forwarding owner accepted')
                assert host.preparations == before
            a.prepare(13)
            b.prepare(67)
            old = a.values
            call = a.graph().bind({'delta': 11})
            a.prepare(129)
            call.run()
            a.step(3)
            b.step(5)
            np.testing.assert_array_equal(old.to_numpy(), 11)
            np.testing.assert_array_equal(a.values.to_numpy(), 3)
            np.testing.assert_array_equal(b.values.to_numpy(), 5)
            call.close()
        print('PREPARATION_SOURCE_FREE_OK')
    """),
        encoding="utf8",
    )
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = subprocess.run(
        [sys.executable, "-B", str(probe), str(tmp_path / "sdk"), manifest["target"]],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PREPARATION_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize(
    "change,diagnostic",
    [
        ("unknown", "no proven owner receiver"),
        ("forward_rebind", "no proven owner receiver"),
        ("import_receiver", "no proven owner receiver"),
        ("rebind", "unchanged synchronous owner"),
        ("yield", "unchanged synchronous owner"),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_free_preparation_rejects_unproven_receiver(tmp_path, monkeypatch, change, diagnostic):
    model = _free_preparation_source()
    if change == "unknown":
        model += "\ndef unknown(value):\n    prepare(value(), 3)\n"
    elif change == "forward_rebind":
        model += "\ndef unknown(value):\n    value = None\n    prepare(value, 3)\n"
    elif change == "import_receiver":
        model = model.replace(
            "        prepare(self, n, fail=fail)",
            "        from .model import Alternate as self\n        prepare(self, n, fail=fail)",
        )
    elif change == "rebind":
        model = model.replace(
            "def prepare(owner, n: int, fail=False):", "def prepare(owner, n: int, fail=False):\n    owner = None"
        )
    else:
        model = model.replace(
            "def prepare(owner, n: int, fail=False):", "def prepare(owner, n: int, fail=False):\n    yield owner"
        )
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=model)
    with pytest.raises(ti.aot.PackageExportError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()
    assert sys.modules["definition_fixture.model"].constructors == 0


@pytest.mark.parametrize(
    "change,diagnostic",
    [
        ("loop", "constructor statements"),
        ("replace", "cannot be replaced"),
        ("lookup", "ordinary owner"),
        ("yield", "synchronous owner"),
        ("raw", "explicit group contexts"),
        # The subclass's effective prepare leaves the inherited kernel without its field.
        ("override", r"(?s)Other\.step:.*undeclared capture self\.values\b"),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_late_resource_context_rejects_unproven_lifetimes(tmp_path, monkeypatch, change, diagnostic):
    model = PREPARATION_FIELDS_SOURCE
    if change == "loop":
        model = model.replace(
            "        with resource_group", "        for _ in range(2):\n            with resource_group"
        )
        model = (
            model.replace("            scope.values", "                scope.values")
            .replace("            if fail:", "                if fail:")
            .replace("                raise ValueError", "                    raise ValueError")
        )
    elif change == "replace":
        model = model.replace("        self.n = 0", "        self.n = 0\n        self.prepare = lambda: None")
    elif change == "lookup":
        model += "\n    def __setattr__(self, key, value):\n        object.__setattr__(self, key, value)\n"
    elif change == "yield":
        model = model.replace("    @ti.kernel", "        yield self.values\n    @ti.kernel")
    elif change == "raw":
        model = model.replace("        self.n = n", "        self.n = n\n        self.raw = ti.field(ti.i32, shape=n)")
    else:
        model += "\nclass Other(Model):\n    def prepare(self, n, fail=False):\n        pass\n"
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=model)
    with pytest.raises(ValueError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    module = sys.modules["definition_fixture.model"]
    assert module.constructors == module.preparations == 0
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize("inline,construction_method", [(False, False), (True, False), (False, True)])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_discovers_context_group_without_discarding_host_lifecycle(
    tmp_path, monkeypatch, inline, construction_method
):
    from taichi_forge.aot._package import _analyze

    model = (
        RESOURCE_CONTEXT_SOURCE
        + CONTEXT_FIELDS_SOURCE.replace("from resource_contexts import resource_group, read_events\n", "")
        if inline
        else CONTEXT_FIELDS_SOURCE
    )
    if construction_method:
        model = model.replace(
            "        with resource_group(self,",
            "        self.fail = fail\n        self._initialize()\n"
            "    def _initialize(self):\n        self._allocate()\n"
            "    def _allocate(self):\n        fail = self.fail\n        with resource_group(self,",
        )
    package, source = _resource_context_fixture(tmp_path, monkeypatch, model=model)
    module = sys.modules["definition_fixture.model"]
    helper = module if inline else sys.modules["resource_contexts"]
    tree, _, owners, _ = _analyze(module.__name__, source.read_text(), vars(module), "x64")
    schema = owners["Model"]
    assert schema["n"]["kind"] == "dimension"
    assert schema["values"]["group"] == schema["weights"]["group"]
    assert schema["values"]["placement"] == schema["weights"]["placement"]
    assert len(tree._package_resource_contexts) == 1
    moved = source.read_text().replace("        with resource_group(", "        # Host documentation\n\n        with resource_group(")
    assert moved != source.read_text()
    _, _, shifted, _ = _analyze(module.__name__, moved, vars(module), "x64")
    assert shifted["Model"]["values"]["group"] == schema["values"]["group"]
    method = "_allocate" if construction_method else "__init__"
    assert schema["values"]["group"].startswith(f"context.{module.__name__}.Model.{method}.")
    recipe = tree._package_resource_contexts[0]
    assert recipe["lifecycle"] == "original_host_generator_required"
    assert len(recipe["finalization_lines"]) == 2  # Success and failure stay distinct.
    assert module.constructors == 0 and helper.events == []
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == (53 if construction_method else 16)
    original = package.Model(5)
    original.step()
    np.testing.assert_array_equal(original.values.to_numpy(), 1)
    assert helper.events == [("enter", "state"), ("exit", "state")]
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(3), code.host.Model(19)
        a.step()
        b.step()
        np.testing.assert_array_equal(a.values.to_numpy(), 1)
        np.testing.assert_array_equal(b.values.to_numpy(), 1)
        assert a.values._group_owner is a.weights._group_owner
        registered = set(runtime._resources)
        for fail in (1, 2):
            with pytest.raises(ValueError, match="allocation"):
                code.host.Model(7, fail=fail)
            assert set(runtime._resources) == registered
        assert code.module("definition_fixture.model").read_events() == [
            ("enter", "state"),
            ("exit", "state"),
            ("enter", "state"),
            ("exit", "state"),
            ("enter", "state"),
            ("failure", "state"),
            ("enter", "state"),
            ("failure", "state"),
        ]
        a.tree.destroy()
        if construction_method:
            a.n = 11
            a._allocate()
            a.step()
            np.testing.assert_array_equal(a.values.to_numpy(), 1)
        b.step()
        np.testing.assert_array_equal(b.values.to_numpy(), 2)


@pytest.mark.parametrize("change", ["conditional", "escape", "hidden", "multiple", "shadow", "dynamic"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_context_rejects_unproven_group_boundaries(tmp_path, monkeypatch, change):
    helper, model = RESOURCE_CONTEXT_SOURCE, CONTEXT_FIELDS_SOURCE
    if change == "conditional":
        helper = helper.replace("        yield scope", "        if owner.n:\n            yield scope")
    elif change == "escape":
        helper = helper.replace("    try:", "    owner.builder = builder\n    try:")
    elif change == "hidden":
        helper = helper.replace("    try:", "    scope.hidden = scope.field(ti.i32, shape=())\n    try:")
    elif change == "multiple":
        helper = helper.replace("    owner.tree =", "    yield scope\n    owner.tree =")
    elif change == "dynamic":
        helper = helper.replace("    try:", "    locals()\n    try:")
    else:
        model = model.replace("n: int, fail=0):", "n: int, fail=0, resource_group=None):")
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, helper=helper, model=model)
    with pytest.raises(ti.aot.PackageExportError, match="Resource context"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert sys.modules["resource_contexts"].events == []
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_context_alias_reuse_preserves_distinct_native_groups(tmp_path, monkeypatch):
    helper = RESOURCE_CONTEXT_SOURCE.replace(
        "    owner.tree = builder.finalize()",
        "    if not hasattr(owner, 'trees'):\n        owner.trees = {}\n" "    owner.trees[name] = builder.finalize()",
    )
    model = CONTEXT_FIELDS_SOURCE.replace(
        "    @ti.kernel",
        "        with resource_group(self, 'scratch', initialization='zero') as scope:\n"
        "            scope.aux = scope.field(ti.i32, shape=scope.dim('n'))\n"
        "    @ti.kernel",
    ).replace("            self.values[i] += 1", "            self.values[i] += 1\n            self.aux[i] += 2")
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, helper=helper, model=model)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 16
    assert len(manifest["field_groups"]) == 2
    original = package.Model(5)
    original.step()
    np.testing.assert_array_equal(original.aux.to_numpy(), 2)
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(3), code.host.Model(19)
        assert a.values._group_owner is a.weights._group_owner
        assert a.values._group_owner is not a.aux._group_owner
        assert a.aux._group_owner is not b.aux._group_owner
        a.step()
        b.step()
        np.testing.assert_array_equal(a.values.to_numpy(), 1)
        np.testing.assert_array_equal(a.aux.to_numpy(), 2)
        a.trees["state"].destroy()
        np.testing.assert_array_equal(a.aux.to_numpy(), 2)
        b.step()
        np.testing.assert_array_equal(b.aux.to_numpy(), 4)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_context_alias_can_be_rebound_to_a_later_owner_scope(tmp_path, monkeypatch):
    model = CONTEXT_FIELDS_SOURCE.replace(
        "    @ti.kernel",
        "        self.gain = 3\n        scope = ti.experimental.ResourceScope(self)\n"
        "        scope.value('gain', ti.i32)\n    @ti.kernel",
    ).replace("self.values[i] += 1", "self.values[i] += self.gain")
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=model)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert len(manifest["field_groups"]) == 1
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(3), code.host.Model(11)
        a.step()
        b.gain = -2
        b.step()
        np.testing.assert_array_equal(a.values.to_numpy(), 3)
        np.testing.assert_array_equal(b.values.to_numpy(), -2)
        assert a.values._group_owner is not b.values._group_owner


@pytest.mark.parametrize("change", ["reassign", "escape", "after"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_context_alias_rejects_ambiguous_rebinding(tmp_path, monkeypatch, change):
    model = CONTEXT_FIELDS_SOURCE
    if change == "reassign":
        model = model.replace("            cells =", "            scope = None\n            cells =")
    elif change == "escape":
        model = model.replace("    @ti.kernel", "        self.scope = scope\n    @ti.kernel")
    else:
        model = model.replace("    @ti.kernel", "        scope.late = scope.field(ti.i32, shape=())\n    @ti.kernel")
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=model)
    with pytest.raises(ti.aot.PackageExportError, match="ResourceScope"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()
