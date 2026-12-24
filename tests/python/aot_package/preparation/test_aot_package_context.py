"""Explicit resource groups, context inference and binding dimensions."""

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
from tests.python.aot_package.support.resources import EXPLICIT_GROUP_SOURCE, _resource_context_fixture


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_capture_survives_dense_placement_source_move(tmp_path, monkeypatch):
    path = tmp_path / "dense_placement.py"
    monkeypatch.syspath_prepend(str(tmp_path))
    moved = EXPLICIT_GROUP_SOURCE.replace("        other = scope.dense", "\n        other = scope.dense")
    for label, source in (("seed", EXPLICIT_GROUP_SOURCE), ("moved", moved), ("fresh", moved)):
        path.write_text(source, encoding="utf8")
        module = importlib.import_module(path.stem)
        cache = tmp_path / ("fresh-cache" if label == "fresh" else "cache")
        try:
            if label == "seed":
                model = module.Model(7, 3)
                model.step(2.0)
                expected = {name: getattr(model, name).to_numpy() for name in ("a", "v", "extra", "total", "ordinary")}
            ti.aot.export_package(
                module, tmp_path / label, arch=ti.cpu, artifact_format="unified-bc-library", build_cache=cache
            )
        finally:
            sys.modules.pop(path.stem)
        if label == "moved":
            stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
            assert stats["unified_root_emissions"] == 0
            assert stats["unified_capture_restores"] == 2
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / label) as package:
            model = package.host.Model(7, 3)
            model.step(2.0)
            for name, value in expected.items():
                np.testing.assert_array_equal(getattr(model, name).to_numpy(), value)
    for name in ("code.tcm", "package.json"):
        assert (tmp_path / "moved" / name).read_bytes() == (tmp_path / "fresh" / name).read_bytes()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_explicit_groups_preserve_placement_and_lifetime(tmp_path, monkeypatch):
    from tests.python.aot.storage.test_aot_dense_snode_group import _compiled_nodes

    # The current Vulkan AOT target does not enable f64; retain f64 coverage
    # on LLVM and exercise the same placement/ownership rules with f32 there.
    source = EXPLICIT_GROUP_SOURCE.replace("ti.f64", "ti.f32") if ti.cfg.arch == ti.vulkan else EXPLICIT_GROUP_SOURCE
    package = _source_package(tmp_path, monkeypatch, source)
    original = package.Model(7, 3)
    original.step(2.0)
    expected = {name: getattr(original, name).to_numpy() for name in ("a", "v", "extra", "total", "ordinary")}
    program = ti.lang.impl.get_runtime().prog
    layouts = {
        name: _compiled_nodes(program.get_snode_root(getattr(original, name).snode.ptr.get_snode_tree_id()))
        for name in ("a", "total", "ordinary")
    }
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 10
    assert len(manifest["field_groups"]) == 3
    assert sys.modules["definition_fixture.model"].constructors == 1
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7, 3), code.host.Model(19, 5)
        for name, layout in layouts.items():
            assert getattr(a, name)._group_owner.layout["nodes"] == layout
        assert a.a._group_owner is a.v._group_owner is a.extra._group_owner
        assert a.a._group_owner is not a.total._group_owner
        a.step(2.0)
        b.step(-1.0)
        for name, data in expected.items():
            np.testing.assert_array_equal(getattr(a, name).to_numpy(), data)
        a.destroy_fields()
        a.summary(3.0)
        assert a.total.to_numpy().item() == 5.0
        with pytest.raises(RuntimeError):
            a.a.to_numpy()
        b.step(-2.0)
        np.testing.assert_array_equal(b.a.to_numpy(), -2 * np.arange(19))
        registered = set(runtime._resources)
        with pytest.raises((ValueError, RuntimeError)):
            code.host.Model(0, 3)
        assert set(runtime._resources) == registered
    probe = tmp_path / "consume_explicit_groups.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, Block())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            a, b = code.host.Model(3, 2), code.host.Model(19, 4)
            a.step(2.)
            b.step(-1.)
            np.testing.assert_array_equal(a.a.to_numpy(), np.arange(3)*2)
            a.destroy_fields()
            a.summary(7.)
            assert a.total.to_numpy().item() == 9.
            np.testing.assert_array_equal(b.a.to_numpy(), -np.arange(19))
        print('EXPLICIT_GROUPS_OK')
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
    assert "EXPLICIT_GROUPS_OK" in result.stdout


@pytest.mark.parametrize(
    "before,after,diagnostic",
    [
        ("placement=cells)", "placement=other)", "group and extent relations"),
        (
            "self.tree = fields.finalize()",
            "leak = fields\n        self.tree = fields.finalize()",
            "escaping/reassigned",
        ),
        ("self.tree = fields.finalize()", "self.tree = fields.finalize()\n        fields.finalize()", "finalize once"),
        (
            "cells = scope.dense(ti.i, scope.dim('n'))",
            "cells = scope.dense(ti.j, scope.dim('n'))",
            "canonical ordered axes",
        ),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_explicit_groups_reject_ambiguous_ownership(tmp_path, monkeypatch, before, after, diagnostic):
    package = _source_package(tmp_path, monkeypatch, EXPLICIT_GROUP_SOURCE.replace(before, after))
    with pytest.raises(ti.aot.PackageExportError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()
    assert sys.modules["definition_fixture.model"].constructors == 0


@pytest.mark.parametrize(
    "before,after,diagnostic",
    [
        ("scope.a =", "self.n += 1\n        scope.a =", "placement changed"),
        ("scalar = ti.experimental", "self.n += 1\n        scalar = ti.experimental", "Shared dimension changed"),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_explicit_placement_keeps_its_construction_snapshot(tmp_path, monkeypatch, before, after, diagnostic):
    source = EXPLICIT_GROUP_SOURCE.replace(before, after)
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        registered = set(runtime._resources)
        with pytest.raises(ValueError, match=diagnostic):
            code.host.Model(7, 3)
        assert set(runtime._resources) == registered


def test_package_selected_host_preserves_shared_context_imports():
    import hashlib
    from taichi_forge.aot._package_export.owners.contexts import HostContexts
    from taichi_forge_build._numerical_slice import SliceUnavailable

    # The declaring with-statement lives outside this slice. Use a real
    # module-level function, just as a consumer's renamed import would.
    alias = _resource_context_fixture
    module = alias.__module__
    text = "current context source"
    published = {module: dict(module=module, application_module=True,
                              definitions=[alias.__name__, "other"],
                              source_sha256=hashlib.sha256(text.encode()).hexdigest())}
    sources = [(module, None, None, text)]
    contexts = HostContexts([module])
    assert not contexts.contains(alias)
    contexts.retain_imports(published, sources)
    assert contexts.contains(alias) and not contexts.contains(hashlib.sha256)
    assert contexts.select(alias) == (module, alias.__name__)
    payloads, manifest = contexts.render()
    assert not payloads and manifest == {module: dict(published[module], definitions=[alias.__name__])}
    import ast
    definition = ast.parse("def other(): pass").body[0]
    assert contexts.project_definition(module, definition) is definition
    external = HostContexts()
    external.retain_imports(published, sources)
    assert not external.contains(alias)
    with pytest.raises(SliceUnavailable, match="Changed shared Host context"):
        HostContexts([module]).retain_imports(published, [(module, None, None, text + "!")])


@pytest.mark.parametrize("change", ["separate", "reassigned", "missing", "leaked"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_context_dimensions_bind_at_each_allocation(tmp_path, monkeypatch, change):
    source = '''
import taichi_forge as ti
from resource_contexts import resource_group

@ti.data_oriented
class Model:
    def __init__(self, n: int, m: int, active: bool):
        self.n, self.m, self.active = n, m, active
        scope = ti.experimental.ResourceScope(self)
        scope.static("active", choices=(False, True))
        with resource_group(self, "base", initialization="zero") as fields:
            count = fields.dim("n")
            fields.a = fields.field(ti.i32, shape=count)
        if self.active:
            with resource_group(self, "extra", initialization="zero") as other:
                count = other.dim("m")
                other.b = other.field(ti.i32, shape=count * 2)

    @ti.kernel
    def step(self):
        for i in self.a:
            self.a[i] = i + 1
        if ti.static(self.active):
            for i in self.b:
                self.b[i] = i + 3
'''
    if change == "reassigned":
        source = source.replace('count = other.dim("m")', 'count = other.dim("m")\n                count = 2')
    elif change == "missing":
        source = source.replace('                count = other.dim("m")\n', '').replace(
            'shape=count * 2)', 'shape=count * 2)\n                count = other.dim("m")')
    elif change == "leaked":
        source = source.replace("    @ti.kernel", "        scope.c = scope.field(ti.i32, shape=count)\n    @ti.kernel")
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    if change != "separate":
        with pytest.raises(ti.aot.PackageExportError, match="shape requires declared dimensions"):
            ti.aot.export_package(package, tmp_path / "sdk")
        return

    def check(api):
        for n, m, active in ((3, 7, True), (6, 2, False), (7, 3, True)):
            model = api.Model(n, m, active)
            model.step()
            np.testing.assert_array_equal(model.a.to_numpy(), np.arange(n) + 1)
            if active:
                np.testing.assert_array_equal(model.b.to_numpy(), np.arange(2 * m) + 3)

    check(package)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        check(code.host)


@pytest.mark.parametrize("extra_group", [False, True])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_caller_guarded_workspace(tmp_path, monkeypatch, extra_group):
    helper = """
import taichi_forge as ti
from resource_contexts import resource_group
def allocate(owner):
    with resource_group(owner, 'scratch', initialization='zero') as scope:
        scope.scratch = scope.field(ti.i32, shape=())
"""
    model = """
import taichi_forge as ti
from .storage import allocate
from resource_contexts import resource_group
@ti.data_oriented
class Model:
    def __init__(self, enabled):
        self.enabled = enabled
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        scope.out = scope.field(ti.i32, shape=())
        if self.enabled:
            allocate(self)
    @ti.kernel
    def step(self):
        self.out[None] = 1
        if ti.static(self.enabled):
            self.scratch[None] += 2
            self.out[None] += self.scratch[None]
    @ti.kernel
    def arithmetic(self):
        if ti.static(self.enabled):
            self.out[None] += 1
    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step)
        return builder.compile()
"""
    if extra_group:
        # The same flag also governs a separately declared complete group.
        # That group's nullable ABI cannot make scratch nullable.
        model = model.replace("            allocate(self)", """            allocate(self)
            with resource_group(self, 'extra', initialization='zero') as fields:
                fields.extra = fields.field(ti.i32, shape=())""")
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=model, extra_modules={"storage": helper})
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert all("allocation_members" not in item for owner in manifest["owners"].values() for item in owner.values())
    steps = [e for e in manifest["entries"].values() if e["definition"].endswith(".Model.step")]
    assert sorted(any(c["name"] == "scratch" for c in e["captures"]) for e in steps) == [False, True]
    arithmetic = [e for e in manifest["entries"].values() if e["definition"].endswith(".Model.arithmetic")]
    if not extra_group:
        assert len(arithmetic) == 1
        assert any(c.get("prepare_static") for c in arithmetic[0]["captures"])
    with Runtime("x64") as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for enabled in (False, True):
            model = code.host.Model(enabled)
            model.graph().run({})
            model.arithmetic()
            assert int(model.out[None]) == (4 if enabled else 1)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_preparation_groups_distinguish_module_definitions(tmp_path, monkeypatch):
    helper = """
import taichi_forge as ti
from resource_contexts import resource_group
def prepare(owner):
    with resource_group(owner, 'workspace', initialization='zero') as scope:
        scope.MEMBER = scope.field(ti.i32, shape=scope.dim('n'))
"""
    model = """
import taichi_forge as ti
from .first import prepare as first
from .second import prepare as second
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        first(self)
        second(self)
    def replace_first(self):
        first(self)
    @ti.kernel
    def step(self, delta: ti.i32):
        for i in self.a:
            self.a[i] += delta
            self.b[i] += 2 * delta
    def graph(self):
        builder = ti.graph.GraphBuilder()
        delta = ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'delta', ti.i32)
        builder.dispatch(self.step, delta)
        return builder.compile()
"""
    package, _ = _resource_context_fixture(
        tmp_path,
        monkeypatch,
        model=model,
        extra_modules={"first": helper.replace("MEMBER", "a"), "second": helper.replace("MEMBER", "b")},
    )
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    schema = manifest["owners"]["definition_fixture.model.Model"]
    assert schema["a"]["field_group"] != schema["b"]["field_group"]
    original = package.Model(7)
    original.step(3)
    np.testing.assert_array_equal(original.a.to_numpy(), 3)
    np.testing.assert_array_equal(original.b.to_numpy(), 6)
    probe = tmp_path / "consume_preparation_groups.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc, sys
        import numpy as np
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture', 'resource_contexts'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, Block())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            a, b = code.host.Model(7), code.host.Model(19)
            a.step(3)
            b.step(2)
            old_a, same_b = a.a, a.b
            graph = a.graph().bind({'delta': 4})
            a.replace_first()
            assert a.a is not old_a and a.b is same_b
            a.step(1)
            graph.run()
            np.testing.assert_array_equal(old_a.to_numpy(), 7)
            np.testing.assert_array_equal(a.a.to_numpy(), 1)
            np.testing.assert_array_equal(a.b.to_numpy(), 16)
            np.testing.assert_array_equal(b.a.to_numpy(), 2)
            np.testing.assert_array_equal(b.b.to_numpy(), 4)
            graph.close()
        print('PREPARATION_GROUPS_OK')
    """),
        encoding="utf8",
    )
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        cwd=tmp_path,
        env=_package_runtime_env(resolve=True, no_bytecode=True),
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PREPARATION_GROUPS_OK" in result.stdout
