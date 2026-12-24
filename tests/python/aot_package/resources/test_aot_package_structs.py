"""Local structs, struct fields and grid layouts."""

import sys
import textwrap
import zipfile

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.resources import MODEL_TENSOR_SOURCE, STRUCT_FIELDS_SOURCE


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_struct_constructor_type_is_a_compiler_dependency(tmp_path, monkeypatch):
    from taichi_forge.aot._component import Component
    from taichi_forge_runtime.aot import Scalar

    _source_package(
        tmp_path,
        monkeypatch,
        """
import taichi_forge as ti
Packet = ti.types.struct(x=ti.i32)
class Model:
    pass
@ti.kernel
def convert(value: ti.f32) -> ti.f32:
    return Packet(value).x
""",
    )
    source = sys.modules["definition_fixture.model"]
    environment = Component()
    first = environment.compile(source.convert, 1.75)
    source.Packet = ti.types.struct(x=ti.f32)
    second = environment.compile(source.convert, 1.75)
    assert first.semantic_key != second.semantic_key
    assert environment.compile(source.convert, 9.25) is second
    module = ti.aot.Module()
    first.export(module, "integer")
    second.export(module, "floating")
    path = tmp_path / "types.tcm"
    module.archive(str(path))
    with Runtime("cpu") as runtime, runtime.load_module(path) as loaded:
        assert loaded.kernel("integer").run(Scalar("f32", 1.75)) == 1.0
        assert loaded.kernel("floating").run(Scalar("f32", 1.75)) == 1.75


@pytest.mark.parametrize(
    "change,diagnostic",
    [
        ("nested", "flat scalar/vector/matrix"),
        ("dynamic_layout", "original AOS/SOA"),
        ("explicit_soa", "original AOS"),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_struct_fields_reject_unproven_layouts(tmp_path, monkeypatch, change, diagnostic):
    source = STRUCT_FIELDS_SOURCE.replace("LAYOUT", "AOS")
    if change == "nested":
        source = source.replace("tag=ti.i32", "tag=ti.types.struct(code=ti.i32)")
    elif change == "dynamic_layout":
        source = source.replace("layout=ti.Layout.AOS", "layout=self.layout")
    else:
        source = source.replace(
            "scope = ti.experimental.ResourceScope(self)",
            "fields = ti.FieldsBuilder()\n        scope = ti.experimental.ResourceScope(self, builder=fields)",
        )
        source = source.replace("layout=ti.Layout.AOS", "layout=ti.Layout.SOA")
        source = source.replace(
            "scope.total = scope.field(ti.f32, shape=())",
            "scope.total = scope.field(ti.f32, shape=())\n        self.tree = fields.finalize()",
        )
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises((ValueError, ti.aot.PackageExportError), match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()
    assert sys.modules["definition_fixture.model"].constructors == 0


@pytest.mark.parametrize("layout", ["AOS", "SOA"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_selects_struct_grid_rank_at_construction(tmp_path, monkeypatch, layout):
    source = """
import taichi_forge as ti
Cell = ti.types.struct(mass=ti.i32, velocity=ti.types.vector(2, ti.f32))
@ti.data_oriented
class Model:
    def __init__(self, n: int, dual: bool):
        self.n, self.dual = n, dual
        scope = ti.experimental.ResourceScope(self)
        scope.static('dual', choices=(False, True))
        size = scope.dim('n')
        shape = (size, size, 2) if self.dual else (size, size)
        scope.grid = scope.struct_field(Cell.members, shape=shape, layout=ti.Layout.LAYOUT)
    @ti.kernel
    def step(self):
        for I in ti.grouped(self.grid):
            self.grid.mass[I] = 10 * I[0] + I[1]
            self.grid.velocity[I] = ti.Vector([I[0], I[1]])
""".replace("LAYOUT", layout)
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as loaded:
        for dual in (False, True):
            a, b = package.Model(3, dual), loaded.host.Model(3, dual)
            a.step()
            b.step()
            for member in ("mass", "velocity"):
                np.testing.assert_array_equal(getattr(b.grid, member).to_numpy(), getattr(a.grid, member).to_numpy())


@pytest.mark.parametrize("layout", ["AOS", "SOA"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_struct_fields_keep_original_layout_and_member_paths(tmp_path, monkeypatch, layout):
    from tests.python.aot.storage.test_aot_dense_snode_group import _compiled_nodes

    source = STRUCT_FIELDS_SOURCE.replace("LAYOUT", layout)
    if layout == "SOA":
        source = source.replace(
            "Particle = ti.types.struct(mass=ti.f32, position=ti.types.vector(3, ti.f32), tag=ti.i32)",
            "@ti.dataclass\nclass Particle:\n    mass: ti.f32\n    position: ti.types.vector(3, ti.f32)\n    tag: ti.i32",
        )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 14
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert len(manifest["field_groups"]) == 1
    with zipfile.ZipFile(tmp_path / "sdk/code.tcm") as archive:
        # Vulkan emits the loop and trailing serial task of step separately.
        assert len([item for item in archive.infolist() if item.filename.removesuffix(".b4").endswith((".ll", ".bc", ".spv"))]) == (
            4 if ti.cfg.arch == ti.vulkan else 3
        )
    original = package.Model(7)
    original.initialize(2.0)
    original.step(3.0)
    expected = original.particles.to_numpy()
    root = ti.lang.impl.get_runtime().prog.get_snode_root(original.total.snode.ptr.get_snode_tree_id())
    nodes = _compiled_nodes(root)
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as loaded:
        a, b = loaded.host.Model(7), loaded.host.Model(19)
        assert a.total._group_owner.layout["nodes"] == nodes
        assert a.particles.mass._group_owner is a.particles.position._group_owner is a.total._group_owner
        assert a.total._group_owner is not b.total._group_owner
        a.initialize(2.0)
        b.initialize(-1.0)
        prepared = a.graph().bind({"delta": 3.0})
        prepared.run()
        for name, array in a.particles.to_numpy().items():
            np.testing.assert_array_equal(array, expected[name])
        before = b.particles.to_numpy()
        a.particles.from_numpy({name: np.zeros_like(array) for name, array in expected.items()})
        np.testing.assert_array_equal(a.particles.mass.to_numpy(), 0)
        for name, array in b.particles.to_numpy().items():
            np.testing.assert_array_equal(array, before[name])
        a.total._group_owner.close()
        with pytest.raises((RuntimeError, ValueError)):
            a.step(1.0)
        b.step(2.0)
        np.testing.assert_array_equal(b.particles.mass.to_numpy(), 1 - np.arange(19))
    probe = tmp_path / "consume_struct_fields.py"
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
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as loaded:
            a, b = loaded.host.Model(3), loaded.host.Model(19)
            a.initialize(2.0)
            b.initialize(-1.0)
            a.graph().bind({'delta': 4.0}).run()
            np.testing.assert_array_equal(a.particles.mass.to_numpy(), [6, 8, 10])
            np.testing.assert_array_equal(b.particles.mass.to_numpy(), -np.arange(1,20))
        print('STRUCT_FIELDS_OK')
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
    assert "STRUCT_FIELDS_OK" in result.stdout


def _local_struct_source():
    return MODEL_TENSOR_SOURCE.replace(
        "        scope.rows = scope.struct_field({\n            'J': ti.types.vector(self.layout.dof, ti.f32),\n"
        "            'fixed': ti.types.vector(3, ti.f32),\n            'result': ti.f32,\n"
        "        }, shape=scope.dim('n'))",
        "        Row = ti.types.struct(result=ti.f32, J=ti.types.vector(self.layout.dof, ti.f32),\n"
        "                              fixed=ti.types.vector(3, ti.f32))\n"
        "        scope.rows = scope.struct_field(Row.members, shape=scope.dim('n'),\n"
        "            member_initialization={name: 'zero' for name in Row.members if name not in ('fixed',)})",
    )


@pytest.mark.parametrize("change", ["unknown", "policy", "model", "rebound"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_local_struct_rejects_unproven_member_policies(tmp_path, monkeypatch, change):
    source = _local_struct_source()
    policy = "{name: 'zero' for name in Row.members if name not in ('fixed',)}"
    replacement = {
        "unknown": "{'missing': 'zero'}",
        "policy": "{'J': 'snapshot'}",
        "model": "{name: 'zero' for name in range(n)}",
    }.get(change)
    if change == "rebound":
        source = source.replace("        scope.rows =", "        Row = ti.types.struct(J=ti.i32)\n        scope.rows =")
    else:
        source = source.replace(policy, replacement)
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises((ValueError, KeyError), match="[Mm]ember|Row|type|model tensor axis"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize("change", ["extent", "member", "order"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_local_struct_checks_actual_type_before_allocation(tmp_path, monkeypatch, change):
    statement = {"extent": "self.layout.dof += 1", "member": "Row.members['result'] = ti.i32",
                 "order": "Row.members['result'] = Row.members.pop('result')"}[change]
    source = _local_struct_source().replace("        scope.rows =", f"        {statement}\n        scope.rows =")
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import Model, Rows, Reader\n")
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        before = set(runtime._resources)
        with pytest.raises(ValueError, match="Local element type"):
            code.host.Rows(2, 3)
        assert set(runtime._resources) == before


@pytest.mark.parametrize("real_helper,local_struct", [(False, False), (True, False), (False, True)])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_infers_model_tensor_axes_without_constructor_samples(tmp_path, monkeypatch, real_helper, local_struct):
    if real_helper and ti.cfg.arch == ti.vulkan:
        pytest.skip("Vulkan does not support real functions")
    source = _local_struct_source() if local_struct else MODEL_TENSOR_SOURCE
    if real_helper:
        source = source.replace(
            "@ti.func\n    def touch(self, i, j, gain):",
            "@ti.real_func\n    def touch(self, i: ti.i32, j: ti.i32, gain: ti.f32):",
        )
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import Model, Rows, Reader\n")
    manifest = ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cfg.arch)
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert manifest["version"] >= (35 if local_struct else 26)
    if ti.cfg.arch in (ti.cpu, ti.cuda):
        producer = ti.lang.impl.get_runtime()
        assert producer._pending_aot_snode_trees
        assert producer.prog._debug_snode_runtime_directory_stats()["active_tree_count"] == 0
    if local_struct:
        assert manifest["owners"]["definition_fixture.model.Rows"]["rows"]["member_initialization"] == {
            "J": "zero",
            "result": "zero",
        }
    model_entries = [
        entry for entry in manifest["entries"].values() if entry["definition"].endswith(("Model.step", "Rows.step"))
    ]
    assert len(model_entries) == 2 and not manifest["entry_families"]
    assert any(
        item["kind"] == "model_tensor_field" for entry in manifest["entries"].values() for item in entry["captures"]
    )
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as library:
        for name in ("Model", "Rows"):
            a = getattr(library.host, name)(2, 3)
            b = getattr(library.host, name)(3, 65)
            original = getattr(package, name)(2, 3)
            original.step(2.0)
            a.step(2.0)
            b.step(-1.0)
            arrays = ("v", "matrix", "fixed") if name == "Model" else ("J", "fixed", "result")
            left = a if name == "Model" else a.rows
            right = b if name == "Model" else b.rows
            reference = original if name == "Model" else original.rows
            for attribute in arrays:
                expected = getattr(reference, attribute).to_numpy()
                np.testing.assert_array_equal(
                    np.frombuffer(getattr(left, attribute).read(), np.float32).reshape(expected.shape), expected
                )
            field = right.v if name == "Model" else right.J
            assert field.shape == (3,) and field.element_shape == (65,) and field.n == 65
            np.testing.assert_array_equal(
                np.frombuffer(field.read(), np.float32).reshape(3, 65), -(np.arange(3)[:, None] + np.arange(65))
            )
            assert field._group_owner is not (left.v if name == "Model" else left.J)._group_owner
            if name == "Rows":
                graph = b.graph()
                with graph.bind({"gain": 0.5}) as prepared:
                    b.layout.dof = 66
                    for operation in (lambda: b.step(1.0), lambda: graph.bind({"gain": 1.0})):
                        with pytest.raises(ValueError, match="Derived dimension"):
                            operation()
                    prepared.run()
                np.testing.assert_array_equal(
                    np.frombuffer(field.read(), np.float32).reshape(3, 65),
                    -0.5 * (np.arange(3)[:, None] + np.arange(65)),
                )
        registered = set(runtime._resources)
        with pytest.raises((ValueError, RuntimeError)):
            library.host.Model(2, 0)
        assert runtime._resources == registered
        reader = library.host.Reader(2, 17)
        reader.step(3.0)
        assert reader.alias is reader.source.v
        assert reader._forge_package_field_groups == {}
        np.testing.assert_array_equal(reader.source.v.to_numpy(), 3 * (np.arange(2)[:, None] + np.arange(17)))
    probe = tmp_path / "consume_model_tensor.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class NoFrontend(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoFrontend())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as library:
            for name in ('Model', 'Rows'):
                model = getattr(library.host, name)(2, 129)
                model.step(3.0)
                field = model.v if name == 'Model' else model.rows.J
                np.testing.assert_array_equal(np.frombuffer(field.read(), np.float32).reshape(2, 129), 3 * (np.arange(2)[:, None] + np.arange(129)))
            reader = library.host.Reader(2, 129)
            reader.step(-2.0)
            assert reader.alias is reader.source.v and reader._forge_package_field_groups == {}
            np.testing.assert_array_equal(reader.alias.to_numpy(), -2 * (np.arange(2)[:, None] + np.arange(129)))
        print('MODEL_TENSOR_PACKAGE_SOURCE_FREE_OK')
    """),
        encoding="utf8",
    )
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    consumer = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert consumer.returncode == 0, consumer.stdout + consumer.stderr
    assert "MODEL_TENSOR_PACKAGE_SOURCE_FREE_OK" in consumer.stdout


@pytest.mark.parametrize("replacement", ["choices=(self.layout.dof + 1,)", "choices=(self.n,)"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_unproven_model_tensor_static_domains(tmp_path, monkeypatch, replacement):
    source = MODEL_TENSOR_SOURCE.replace("choices=(self.layout.dof,)", replacement)
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="Static domain"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_keeps_computed_statics_without_tensor_axis_use_rejected(tmp_path, monkeypatch):
    source = MODEL_TENSOR_SOURCE.replace("ti.types.vector(self.layout.dof, ti.f32)", "ti.types.vector(3, ti.f32)")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="proven model tensor axis"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize("rebind", [None, "local", "owner", "delete"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_record_tensor_axis_requires_single_binding_provenance(tmp_path, monkeypatch, rebind):
    source = MODEL_TENSOR_SOURCE.replace(
        "self.layout = SimpleNamespace(dof=dof)",
        "model_layout = SimpleNamespace(dof=dof)\n        self.layout = model_layout",
    ).replace("'J': ti.types.vector(self.layout.dof, ti.f32)",
              "'J': ti.types.vector(model_layout.dof, ti.f32)")
    extra = {"local": "model_layout = SimpleNamespace(dof=dof + 1)",
             "owner": "self.layout = SimpleNamespace(dof=dof + 1)",
             "delete": "del model_layout"}.get(rebind)
    if extra:
        source = source.replace("        scope.rows = scope.struct_field({", f"        {extra}\n        scope.rows = scope.struct_field({{")
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import Model, Rows\n")
    if rebind:
        with pytest.raises(ti.aot.PackageExportError, match="proven model tensor axis"):
            ti.aot.export_package(package, tmp_path / "sdk")
        assert not (tmp_path / "sdk").exists()
        return
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert not manifest["entry_families"]
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for dof in (17, 65):
            model = code.host.Rows(2, dof)
            model.step(2.0)
            np.testing.assert_array_equal(model.rows.J.to_numpy(), 2 * (np.arange(2)[:, None] + np.arange(dof)))
