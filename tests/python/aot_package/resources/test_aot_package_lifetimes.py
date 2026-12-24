"""Field witnesses, host projection and discovery object lifetimes."""

import ast
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.owners import FIELD_HELPER_SOURCE

FIELD_LIKE_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Storage:
    def __init__(self, n: int):
        global constructors
        constructors += 1
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.vector_field(self.n, ti.f32, shape=scope.dim('n'), initialization='zero')

@ti.data_oriented
class Model:
    def __init__(self, n: int):
        scope = ti.experimental.ResourceScope(self)
        scope.storage = Storage(n)
        scope.backup = scope.field_like(self.storage.values, layout=ti.Layout.AOS, initialization='zero')

    @ti.kernel
    def fill(self, gain: ti.f32):
        for i in self.storage.values:
            for j in range(self.storage.n):
                self.storage.values[i][j] = gain * i + j

    @ti.kernel
    def save(self):
        for i in ti.grouped(self.storage.values):
            self.backup[i] = self.storage.values[i]

    @ti.kernel
    def restore(self):
        for i in ti.grouped(self.storage.values):
            self.storage.values[i] = self.backup[i]
"""


@pytest.mark.parametrize("metadata_dtype", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_field_like_keeps_type_module_and_new_allocation_owner(tmp_path, monkeypatch, metadata_dtype):
    split = FIELD_LIKE_SOURCE.index("@ti.data_oriented\nclass Model:")
    storage = FIELD_LIKE_SOURCE[:split].replace("constructors = 0", "constructors = 0\nDTYPE = ti.f32")
    storage = storage.replace("scope.vector_field(self.n, ti.f32,", "scope.vector_field(self.n, DTYPE,")
    model = "import taichi_forge as ti\nfrom .storage import Storage\nDTYPE = ti.i32\n" + FIELD_LIKE_SOURCE[split:]
    extra_modules = {"storage": storage}
    if metadata_dtype:
        extra_modules["storage"] = storage.replace(
            "scope.values = scope.vector_field(self.n, DTYPE,",
            "scope.original = scope.field(DTYPE, shape=scope.dim('n'), initialization='zero')\n"
            "        scope.values = scope.vector_field(self.n, self.original.dtype,",
        )
    package = _source_package(tmp_path, monkeypatch, model, extra_modules=extra_modules)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.storage"].constructors == 0
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for n in (3, 11):
            instance = code.host.Model(n)
            instance.fill(0.25)
            expected = instance.storage.values.to_numpy()
            instance.save()
            instance.fill(-7.0)
            instance.restore()
            assert instance.backup.to_numpy().dtype == np.float32
            np.testing.assert_array_equal(instance.storage.values.to_numpy(), expected)


@pytest.mark.parametrize(
    "kind", ["scalar", "vector", "matrix", "struct", "soa_vector", "soa_matrix"]
)
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_field_like_keeps_dynamic_axes_and_independent_storage(
    tmp_path, monkeypatch, kind
):
    source = FIELD_LIKE_SOURCE
    if kind.startswith("soa_"):
        source = source.replace("layout=ti.Layout.AOS", "layout=ti.Layout.SOA")
        kind = kind.removeprefix("soa_")
    if kind == "scalar":
        source = source.replace(
            "scope.vector_field(self.n, ti.f32,", "scope.field(ti.f32,"
        )
        source = source.replace(
            "            for j in range(self.storage.n):\n                self.storage.values[i][j] = gain * i + j",
            "            self.storage.values[i] = gain * i",
        )
    elif kind == "matrix":
        source = source.replace(
            "scope.vector_field(self.n, ti.f32,",
            "scope.matrix_field(self.n, 2, ti.f32,",
        )
        source = source.replace(
            "self.storage.values[i][j] = gain * i + j",
            "for k in range(2):\n                    self.storage.values[i][j, k] = gain * i + j + k",
        )
    elif kind == "struct":
        source = source.replace("layout=ti.Layout.AOS", "layout=ti.Layout.SOA")
        source = source.replace(
            "scope.vector_field(self.n, ti.f32,",
            "scope.struct_field(dict(value=ti.f32, tag=ti.i32),",
        )
        source = source.replace(
            "            for j in range(self.storage.n):\n                self.storage.values[i][j] = gain * i + j",
            "            self.storage.values[i].value = gain * i\n            self.storage.values[i].tag = i + 1",
        )
    package = _source_package(tmp_path, monkeypatch, source)
    original = package.Model(3)
    original.fill(2.0)
    original.save()
    original.fill(9.0)
    original.restore()
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 39
    assert sys.modules["definition_fixture.model"].constructors == 1
    with (
        Runtime(manifest["target"]) as runtime,
        load_package(runtime, tmp_path / "sdk") as code,
    ):
        a, b = code.host.Model(3), code.host.Model(7)
        for model, gain, n in ((a, 2.0, 3), (b, -3.0, 7)):
            model.fill(gain)
            model.save()
            model.fill(9.0)
            model.restore()
            actual = model.storage.values.to_numpy()
            expected = gain * np.arange(n)
            if kind in ("vector", "matrix"):
                expected = expected[:, None] + np.arange(n)
            if kind == "matrix":
                expected = expected[:, :, None] + np.arange(2)
            if kind == "struct":
                np.testing.assert_array_equal(actual["tag"], np.arange(n) + 1)
                actual = actual["value"]
                assert (
                    model.backup.value._group_owner
                    is not model.storage.values.value._group_owner
                )
            else:
                assert (
                    model.backup._group_owner is not model.storage.values._group_owner
                )
            np.testing.assert_array_equal(actual, expected)
        a.fill(13.0)
        b.restore()
        actual = b.storage.values.to_numpy()
        np.testing.assert_array_equal(
            actual["value"] if kind == "struct" else actual, expected
        )
    if kind == "vector":
        probe = tmp_path / "field_like_consumer.py"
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
                a, b = code.host.Model(11), code.host.Model(5)
                for model, n in ((a, 11), (b, 5)):
                    model.fill(3.0)
                    model.save()
                    model.fill(-2.0)
                    model.restore()
                    np.testing.assert_array_equal(model.storage.values.to_numpy(), 3 * np.arange(n)[:, None] + np.arange(n))
            print('FIELD_LIKE_SOURCE_FREE_OK')
        """),
            encoding="utf8",
        )
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                str(probe),
                str(tmp_path / "sdk"),
                manifest["target"],
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=90,
            env=_package_runtime_env(resolve=True, no_bytecode=True),
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "FIELD_LIKE_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize("failure", ["missing", "forward"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_field_like_rejects_unproved_layouts(tmp_path, monkeypatch, failure):
    source = FIELD_LIKE_SOURCE
    if failure == "missing":
        source = source.replace(
            "scope.field_like(self.storage.values", "scope.field_like(self.unknown"
        )
        message = "declared complete Field"
    elif failure == "forward":
        source = source.replace(
            "scope.field_like(self.storage.values", "scope.field_like(self.backup"
        )
        message = "Cyclic field_like"
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match=message):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


def test_package_allocation_slice_preserves_layout_dependencies():
    from taichi_forge.aot._package_export.resources.resource_slice import AllocationSchema

    schema = {
        "unrelated": {"kind": "borrowed_field", "source_path": ["missing"]},
        "origin": {"kind": "owner_input"},
        "origin_n": {"kind": "owner_dim", "path": ["origin", "n"]},
        "origin_mode": {"kind": "static", "path": ["origin", "mode"]},
        "buffer": {"kind": "record"},
        "capacity": {"kind": "dimension"},
        "extent": {"kind": "dimension", "expression": ["add", "capacity", 1]},
        "left": {
            "kind": "dense_field", "path": ["buffer", "left"], "group": "joint",
            "shape": ["extent"], "type_node": ast.parse("self.origin.n", mode="eval").body,
        },
        "right": {
            "kind": "dense_field", "path": ["buffer", "right"], "group": "joint",
            "shape_policy": {"condition_path": ["origin", "mode"], "if_true": ["capacity"], "if_false": [1]},
        },
        "particles": {"kind": "dense_field", "group": "particles", "struct_field": True},
        "flag": {"kind": "static"},
        "borrow": {
            "kind": "borrowed_field",
            "source_policy": {"condition": "flag", "if_true": ["buffer", "left"], "if_false": ["buffer", "right"]},
        },
    }
    index = AllocationSchema(schema)
    expected = [key for key in schema if key not in {"unrelated", "particles", "flag", "borrow"}]
    for member in ("left", "right"):
        selected, children = index.select([("buffer", member)])
        assert list(selected) == expected  # Native placement retains declaration order.
        assert children == {"origin": {("n",), ("mode",)}}
    selected, children = index.select([("borrow",)])
    assert list(selected) == [*expected, "flag", "borrow"]
    assert children == {"origin": {("n",), ("mode",)}}
    selected, children = index.select([("particles", "position")])
    assert list(selected) == ["particles"]
    assert children == {}
    for path, message in (
        (("missing",), "no declared resource path"),
        (("origin",), "concrete member"),
        (("buffer", "left", "bad"), "not a declared Field member"),
        (("unrelated",), "no declared resource path"),
    ):
        with pytest.raises(ValueError, match=message):
            index.select([path])
    assert list(index.select([("buffer", "left")])[0]) == expected


def test_package_allocation_slice_follows_owner_alias_members():
    from taichi_forge.aot._package_export.resources.resource_slice import allocation_schema

    schema = {
        'storage': {'kind': 'owner_input'},
        'alias': {'kind': 'owner_input', 'reference_path': ['storage', 'nested']},
        'unused': {'kind': 'owner'},
        'values': {'kind': 'borrowed_field', 'source_path': ['alias', 'data']},
    }
    selected, children = allocation_schema(schema, [('values',)])
    assert list(selected) == ['storage', 'alias', 'values']
    assert children == {'alias': {('data',)}, 'storage': {('nested', 'data')}}
    with pytest.raises(ValueError, match='concrete member'):
        allocation_schema(schema, [('unused',)])


def test_package_allocation_slice_releases_temporary_schema_without_gc():
    import gc
    import weakref
    from taichi_forge.aot._package_export.resources.resource_slice import allocation_schema

    class Schema(dict):
        pass

    automatic = gc.isenabled()
    gc.disable()
    try:
        schema = Schema(n={"kind": "dimension"}, value={"kind": "dense_field", "shape": ["n"]})
        reference = weakref.ref(schema)
        selected, _ = allocation_schema(schema, [("value",)])
        assert list(selected) == ["n", "value"]
        del schema, selected
        assert reference() is None
    finally:
        if automatic:
            gc.enable()


@pytest.mark.parametrize("failure", [False, True])
def test_package_field_witness_releases_construction_references_without_gc(failure):
    import gc
    import weakref
    from taichi_forge.aot._package_export.resources.fields import construct_fields

    class Owner:
        pass

    class Mapping(dict):
        pass

    def construct():
        owner, namespace = Owner(), Mapping(ti=ti)
        schema = Mapping(n={"kind": "dimension"}, m={
            "kind": "dimension", "expression": ("add", ("dim", "m" if failure else "n"), ("const", 2)),
        })
        references = [weakref.ref(value) for value in (owner, schema, namespace)]
        try:
            declarations = construct_fields(owner, schema, namespace, "fixture", field_trees=[])
        except ValueError as error:
            assert failure and "Cyclic derived dimension" in str(error)
        else:
            assert not failure and owner.m == 3
            assert set(declarations) == {"n", "m"}
        assert owner.n == 1 and set(schema) == {"n", "m"} and namespace == {"ti": ti}
        return references

    automatic = gc.isenabled()
    gc.disable()
    try:
        assert all(reference() is None for reference in construct())
    finally:
        if automatic:
            gc.enable()


@pytest.mark.parametrize("failure", [False, True])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_witness_tracebacks_use_declarations_and_restore_caller(monkeypatch, failure):
    from types import SimpleNamespace
    from taichi_forge.aot._package_export.resources.fields import construct_fields
    from taichi_forge.lang import util

    owner, trees = SimpleNamespace(), []
    schema = {"values": dict(
        kind="dense_field", type_node=ast.parse("ti.types.vector(4, ti.f32)", mode="eval").body,
        shape=[0 if failure else 3], allocation=[42, 8], dimension_sources={},
        declaration_module="sample", declaration_owner="Model",
    )}

    def unexpected_stack(*args, **kwargs):
        raise AssertionError("Synthetic allocation walked the producer stack")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(util.traceback, "extract_stack", unexpected_stack)
            try:
                construct_fields(owner, schema, {"ti": ti, "__file__": "sample.py"}, "sample", field_trees=trees)
            except ValueError as error:
                assert failure and "Field extents" in str(error)
            else:
                assert not failure and len(trees) == 1
                members = owner.values._get_field_members()
                origin = members[0].declaration_tb
                assert 'File "sample.py", line 42' in origin
                assert "AOT layout witness sample.Model.values" in origin
                assert all(member.declaration_tb is origin for member in members)
        # Both success and rejection must restore normal user diagnostics.
        normal = ti.field(ti.i32, shape=1)
        assert "test_package_witness_tracebacks" in normal._get_field_members()[0].declaration_tb
        normal[0] = 7
        assert normal[0] == 7
    finally:
        for tree in trees:
            tree.destroy()


@pytest.mark.parametrize("failure", [False, True])
def test_package_type_resolution_releases_build_references_without_gc(failure):
    import gc
    import weakref
    from taichi_forge.aot._package_export.sources.types import resolve_type

    class Mapping(dict):
        pass

    def resolve():
        node = ast.parse(
            "ti.types.vector(n, self.source.dtype" + (", invalid=1)" if failure else ")"), mode="eval"
        ).body
        node.args[0]._package_model_extent = "n"
        namespace, dimensions = Mapping(ti=ti), Mapping()
        witness = lambda name: 3
        resource_dtype = lambda expression: ti.f32
        owner_dtype = lambda expression: None
        references = [weakref.ref(value) for value in (namespace, dimensions, witness, resource_dtype, owner_dtype)]
        try:
            result = resolve_type(
                node, namespace, model_tensors=dimensions, witness=witness,
                resource_dtype=resource_dtype, owner_dtype=owner_dtype,
            )
        except TypeError:
            assert failure
        else:
            assert not failure
            assert tuple(result.get_shape()) == (3,)
            assert dimensions[id(result)] == ("n",)
        assert namespace == {"ti": ti}
        return references

    automatic = gc.isenabled()
    gc.disable()
    try:
        assert all(reference() is None for reference in resolve())
    finally:
        if automatic:
            gc.enable()


def test_package_function_signatures_are_shared_only_within_one_discovery(monkeypatch):
    import inspect
    from types import ModuleType
    from taichi_forge.aot._package_export.owners.function_inputs import discover

    class Model:
        def __init__(self, count=1):
            pass

    module = ModuleType("sample")
    module.Model = Model
    tree = ast.parse("class Model:\n    def __init__(self, count=1): pass")
    sources = [("sample", None, None, "", tree, None, {"Model": {}}, [])]
    original = inspect.signature
    defaults = []

    def signature(function, *args, **kwargs):
        result = original(function, *args, **kwargs)
        if function is Model.__init__:
            defaults.append(result.parameters["count"].default)
        return result

    monkeypatch.setattr(inspect, "signature", signature)
    for count in (1, 2):
        Model.__init__.__defaults__ = (count,)
        assert discover(sources, {"sample": module}, preparation_receivers={}) == ({}, [])
    assert defaults == [1, 2]


def test_package_function_input_discovery_releases_source_inventory_without_gc():
    import gc
    import types
    import weakref
    from taichi_forge.aot._package_export.owners.function_inputs import discover

    def ordinary():
        pass

    def analyze():
        tree = ast.parse("def ordinary(): pass")
        module = types.ModuleType("sample")
        module.ordinary = ordinary
        reference = weakref.ref(tree.body[0])
        sources = [("sample", None, None, "", tree, None, {}, [])]
        assert discover(sources, {"sample": module}, preparation_receivers=set()) == ({}, [])
        assert len(tree.body) == 1 and tree.body[0].name == "ordinary"
        return reference

    automatic = gc.isenabled()
    gc.disable()
    try:
        assert analyze()() is None
    finally:
        if automatic:
            gc.enable()


@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("partial", [False, True])
def test_package_constructor_input_resolution_releases_sources_without_gc(failure, partial):
    import gc
    import types
    import weakref
    from taichi_forge.aot._package_export.owners.inputs import resolve_inputs

    class Inventory(dict):
        pass

    def resolve():
        class Storage:
            pass

        class Model:
            def __init__(self, source):
                pass

        if not failure:
            Model.__init__.__annotations__["source"] = Storage
        module = types.ModuleType("sample")
        module.Storage, module.Model = Storage, Model
        tree = ast.parse("class Storage: pass\nclass Model: pass")
        schema = Inventory(source=dict(kind="owner_input", input_parameter="source"))
        sources = [("sample", None, None, "", tree, None, {"Storage": {}, "Model": schema}, [])]
        references = [weakref.ref(value) for value in (tree, module, schema)]
        try:
            resolve_inputs(sources, {"sample": module}, partial=partial)
        except ValueError as error:
            assert failure and not partial and "requires a proven source" in str(error)
        else:
            assert not failure or partial
        if not failure:
            assert schema["source"]["owner_type"] == "sample.Storage"
        return references

    automatic = gc.isenabled()
    gc.disable()
    try:
        assert all(reference() is None for reference in resolve())
    finally:
        if automatic:
            gc.enable()


@pytest.mark.parametrize("failure", [None, "source", "type"])
def test_package_field_like_resolution_releases_inventory_without_gc(failure):
    import gc
    import types
    import weakref
    from taichi_forge.aot._package_export.resources.field_like import resolve_field_likes
    from taichi_forge.tools._compiled_host import decorator_resolver

    class Inventory(dict):
        pass

    def resolve():
        module = types.ModuleType("sample")
        module.ti = ti
        tree = ast.parse("import taichi_forge as ti")
        dtype = "self.missing.dtype" if failure == "type" else "ti.f32"
        original = Inventory(kind="dense_field", type_node=ast.parse(dtype, mode="eval").body,
                             shape=[3], dimension_sources={}, allocation=[1, 0])
        schema = Inventory(values=original, copy=dict(
            kind="field_like", source_path=["missing" if failure == "source" else "values"],
            allocation=[2, 0], scope_allocation=[2, 0], layout="AOS"))
        references = [weakref.ref(value) for value in (module, original, schema)]
        sources = [("sample", None, None, "", tree, decorator_resolver(tree), {"Model": schema}, [])]
        try:
            resolve_field_likes(sources, {"sample": module})
        except ValueError as error:
            assert failure and "declared complete Field" in str(error)
        else:
            assert not failure
            assert schema["copy"]["kind"] == "dense_field"
            assert schema["copy"]["shape"] == [3]
            assert schema["copy"] is not original
        return references

    automatic = gc.isenabled()
    gc.disable()
    try:
        assert all(reference() is None for reference in resolve())
    finally:
        if automatic:
            gc.enable()


@pytest.mark.parametrize("failure", [False, True])
def test_package_dimension_relations_release_environment_without_gc(failure):
    import gc
    import weakref
    from taichi_forge.aot._component import Dimension
    from taichi_forge.aot._package_export.owners.records import dimension_relations

    class Environment(ti.aot.Component):
        pass

    def resolve():
        component = Environment(n=Dimension())
        reference = weakref.ref(component)
        try:
            result = dimension_relations(component, ["missing" if failure else "n"])
        except KeyError:
            assert failure
        else:
            assert not failure
            assert result["n"]["path"] == ["n"]
        return reference

    automatic = gc.isenabled()
    gc.disable()
    try:
        assert resolve()() is None
    finally:
        if automatic:
            gc.enable()


@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("deferred", [False, True])
def test_package_host_projection_releases_build_references_without_gc(failure, deferred):
    import gc
    import weakref
    from taichi_forge.aot._package import PackageExportError, _host_projection
    from taichi_forge.tools._compiled_host import decorator_resolver

    class Token:
        pass

    class Namespace(dict):
        pass

    def project():
        tree = ast.parse("import taichi_forge as ti\nanswer = " + ("ti.unknown()" if failure else "42"))
        tree._package_factory_declarations = []
        namespace, builder, owner = Namespace(ti=ti), Token(), Token()
        references = [weakref.ref(value) for value in (tree, namespace, builder, owner)]
        text = None
        try:
            text, _, _, _ = _host_projection(
                "sample", tree, decorator_resolver(tree), {}, [], None if deferred else {}, "sample", set(), False,
                namespace, builder, construction_schema=lambda identity, retained=owner: {},
            )
        except PackageExportError:
            assert failure
        else:
            assert not failure
            if not deferred:
                assert "answer = 42" in text
        # The producer must only release its own references, including on error.
        assert namespace["ti"] is ti and len(tree.body) == 2
        return references, text

    automatic = gc.isenabled()
    gc.disable()
    try:
        references, projected = project()
        assert all(reference() is None for reference in references)
        if deferred and not failure:
            assert projected.tree is None
            assert "answer = 42" in projected.bind({})
    finally:
        if automatic:
            gc.enable()


def test_package_host_source_cache_relocates_identifiers_only(tmp_path, monkeypatch):
    from taichi_forge.aot._package_export.sources import host_source as host

    def project(prefix, symbols):
        tree = ast.parse(prefix + "\nresult = call(None, None, None)\n")
        call = tree.body[-1].value
        names = {}
        call.args = [host.entry_slot(names, name) for name in ("first", "second", "first")]
        with host.host_source_index(tmp_path) as index:
            emitted = host.ProjectedHost("engine", tree, names, False, index)
        entries = {name: {"symbol": symbol} for name, symbol in zip(names, symbols)}
        for i, name in enumerate(("first", "second", "first")):
            call.args[i] = ast.Constant(entries[name]["symbol"])
        assert emitted.bind(entries) == ast.unparse(tree) + "\n"

    # User text may contain a slot spelling or a Unicode line separator.
    source = "label = 'é\u2028_forge_package_entry_slot_0'"
    project(source, ("old", "other"))
    with monkeypatch.context() as patch:
        def unexpected(*args):
            pytest.fail("An unchanged Host template was parsed again")
        patch.setattr(host.tokenize, "generate_tokens", unexpected)
        project(source, ("quote's", "new"))
    project(source + "\nflag = True", ("new", "other"))


@pytest.mark.parametrize("kind", ["kernel", "pyfunc", "func", "real_func", "closure"])
def test_package_host_projection_does_not_copy_discarded_numerical_bodies(kind):
    from taichi_forge.aot._package import _host_projection
    from taichi_forge.tools._compiled_host import decorator_resolver

    class NumericalBody(list):
        def __deepcopy__(self, memo):
            raise AssertionError("Host projection copied a discarded numerical body")

    tree = ast.parse("""
def factory(bias):
    def numerical(x):
        return x * x + bias
    return numerical
""")
    tree._package_factory_declarations = []
    node = tree.body[0].body[0]
    node.body = NumericalBody(node.body)
    original = ast.dump(tree, include_attributes=True)
    definition = dict(name="factory.numerical", node=node, kind=kind, owner=None)
    if kind == "closure":
        definition.update(closure_definition=True, closure_names=["bias"])
    text, _, _, _ = _host_projection(
        "sample", tree, decorator_resolver(tree), {}, [definition],
        {definition["name"]: {"symbol": "entry_symbol"}}, "sample", set(), False, {}, None,
    )
    assert "return x * x" not in text
    assert "def factory(bias):" in text and "return numerical" in text
    if kind == "closure":
        assert "closure_entry('sample.factory.numerical', {'bias': bias})" in text
    elif kind in ("kernel", "pyfunc"):
        assert "entry('entry_symbol')" in text
    else:
        assert "def numerical" not in text
    # Projection must not consume or edit the producer's numerical syntax.
    assert ast.dump(tree, include_attributes=True) == original
    assert len(node.body) == 1


@pytest.mark.parametrize(
    "kind", ["vector", "derived_vector", "owner_dimension_vector", "owner_dtype", "struct", "struct_helper", "struct_guarded_helper", "struct_rejected_helper", "invalid_type", "invalid_value"]
)
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_field_like_borrowed_input_preserves_source_dimensions(tmp_path, monkeypatch, kind):
    source = FIELD_LIKE_SOURCE.replace(
        "scope.backup = scope.field_like(self.storage.values, layout=ti.Layout.AOS, initialization='zero')",
        "scope.checkpoint = Checkpoint(self.storage.values)",
    )
    source = source[: source.index("    @ti.kernel\n    def save(self):")]
    source += """
    def save(self):
        self.checkpoint.save()
    def restore(self):
        self.checkpoint.restore()

@ti.data_oriented
class Checkpoint:
    def __init__(self, values):
        scope = ti.experimental.ResourceScope(self)
        scope.borrow('source', values, source_scope=True)
        scope.backup = scope.field_like(self.source, initialization='zero')
    @ti.kernel
    def save(self):
        for i in range(self.source.shape[0]):
            self.backup[i] = self.source[i]
    @ti.kernel
    def restore(self):
        for i in range(self.source.shape[0]):
            self.source[i] = self.backup[i]
    @ti.func
    def finite(self, field: ti.template(), index):
        valid = True
        if ti.static(isinstance(field, ti.MatrixField)):
            if ti.static(field.ndim == 1):
                for j in ti.static(range(field.n)):
                    valid = valid and (-3.4028234663852886e38 <= field[index][j] <= 3.4028234663852886e38)
            else:
                for j, k in ti.static(ti.ndrange(field.n, field.m)):
                    valid = valid and (-3.4028234663852886e38 <= field[index][j, k] <= 3.4028234663852886e38)
        else:
            valid = -3.4028234663852886e38 <= field[index] <= 3.4028234663852886e38
        return valid
    @ti.kernel
    def invalid_count(self) -> ti.i32:
        invalid = 0
        for index in ti.grouped(self.source):
            valid = True
            if ti.static(isinstance(self.source, ti.StructField)):
                for name in ti.static(self.source.keys):
                    field = ti.static(getattr(self.source, name))
                    if ti.static(field.dtype == ti.f32):
                        valid = valid and self.finite(field, index)
            elif ti.static(self.source.dtype == ti.f32):
                valid = self.finite(self.source, index)
            invalid += int(not valid)
        return invalid
"""
    if kind == "derived_vector":
        source = source.replace("shape=scope.dim('n')", "shape=2 * scope.dim('n')")
    if kind == "owner_dtype":
        source = source.replace("        scope.values =",
                                "        self.storage_dtype = ti.f32\n"
                                "        scope.static_dtype('storage_dtype', choices=(ti.f32,))\n        scope.values =", 1)
        source = source.replace("scope.vector_field(self.n, ti.f32,", "scope.vector_field(self.n, self.storage_dtype,")
    if kind == "owner_dimension_vector":
        source = source.replace("class Storage:\n    def __init__(self, n: int):",
                                "class Storage:\n    def __init__(self, parent):")
        source = source.replace("        self.n = n\n", "        self.n = parent.n\n", 1)
        source = source.replace("        scope.values =", "        scope.owner_reference('parent', parent)\n        scope.dim('n')\n        scope.values =", 1)
        source = source.replace("shape=scope.dim('n')", "shape=2 * scope.owner_dim('parent', 'n')")
        source = source.replace("scope.storage = Storage(n)",
                                "scope.sizes = Sizes(n)\n        scope.storage = Storage(self.sizes)")
        source += """
@ti.data_oriented
class Sizes:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
"""
    if kind.startswith("struct"):
        source = source.replace(
            "scope.vector_field(self.n, ti.f32,",
            "scope.struct_field({'x': ti.f32, 'v': ti.types.vector(self.n, ti.f32), 'id': ti.i32},",
        )
        source = source.replace("shape=scope.dim('n')", "shape=(scope.dim('n'), 2)")
        source = source.replace("for i in self.storage.values:", "for i in ti.grouped(self.storage.values):")
        source = source.replace(
            "self.storage.values[i][j] = gain * i + j",
            "self.storage.values.v[i][j] = gain * i[0] + i[1] + j\n            self.storage.values.x[i] = gain * i[0] + i[1]",
        )
        source = source.replace(
            "scope.field_like(self.source, initialization='zero')",
            "scope.field_like(self.source, layout=ti.Layout.SOA, initialization='zero')",
        )
        source = source.replace("range(self.source.shape[0])", "ti.grouped(self.source)")
        if kind.endswith("helper"):
            helper = FIELD_HELPER_SOURCE
            if kind in ("struct_helper", "struct_guarded_helper"):
                condition = "getattr(type(scope), 'whole_struct_borrows', False)"
                if kind == "struct_guarded_helper":
                    condition += (
                        " and (getattr(field, '_logical_resource_declaration', None) is not None"
                        " or isinstance(field, ti.StructField)"
                        " and inspect.getattr_static(field, '_forge_resource_declarations', None) is not None)"
                    )
                helper = helper.replace(
                    "    if isinstance(field, ti.StructField):",
                    "    if " + condition + ":\n        borrow(scope, name, field, dimensions=dimensions, source_scope=True)\n        return\n    if isinstance(field, ti.StructField):",
                )
            source += helper
            source = source.replace(
                "scope.borrow('source', values, source_scope=True)", "declare_source(scope, 'source', values)"
            )
    if kind.startswith("invalid_"):
        query = "isinstance(self.source, int)" if kind == "invalid_type" else "isinstance(3, ti.StructField)"
        source = source.replace("isinstance(self.source, ti.StructField)", query)
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import Model, Checkpoint\n")
    if kind.startswith("invalid_"):
        with pytest.raises(ValueError, match="Component isinstance"):
            ti.aot.export_package(package, tmp_path / "sdk")
        assert sys.modules["definition_fixture.model"].constructors == 0
        assert not (tmp_path / "sdk").exists()
        return
    if kind == "struct_rejected_helper":
        with pytest.raises(ValueError, match="helper excludes whole StructField"):
            ti.aot.export_package(package, tmp_path / "sdk")
        assert sys.modules["definition_fixture.model"].constructors == 0
        assert not (tmp_path / "sdk").exists()
        return
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    if kind.startswith("struct"):
        check = next(entry for entry in manifest["entries"].values() if entry["definition"].endswith(".invalid_count"))
        assert not any(capture["path"][-1] == "id" for capture in check["captures"])
    assert sys.modules["definition_fixture.model"].constructors == 0
    original = package.Model(6)
    original.fill(4.0)
    original.save()
    original.fill(-2.0)
    original.restore()
    assert original.checkpoint.invalid_count() == 0
    with (
        Runtime(manifest["target"]) as runtime,
        load_package(runtime, tmp_path / "sdk") as code,
    ):
        model = code.host.Model(6)
        model.fill(4.0)
        model.save()
        model.fill(-2.0)
        model.restore()
        actual = model.storage.values.to_numpy()
        reference = original.storage.values.to_numpy()
        assert model.checkpoint.invalid_count() == 0
        if kind.startswith("struct"):
            assert manifest["version"] == 41
            for name in actual:
                np.testing.assert_array_equal(actual[name], reference[name])
            other = code.host.Model(9)
            other.fill(-3.0)
            other.save()
            other.fill(7.0)
            other.restore()
            expected = -3 * np.arange(9)[:, None] + np.arange(2)
            np.testing.assert_array_equal(other.storage.values.x.to_numpy(), expected)
            np.testing.assert_array_equal(other.storage.values.v.to_numpy(), expected[:, :, None] + np.arange(9))
            np.testing.assert_array_equal(model.storage.values.x.to_numpy(), actual["x"])
            invalid = other.storage.values.v.to_numpy()
            invalid[-1, -1, -1] = np.nan
            other.storage.values.v.from_numpy(invalid)
            assert other.checkpoint.invalid_count() == 1
            other.restore()
            assert other.checkpoint.invalid_count() == 0
            with pytest.raises(ValueError, match="declared allocation member"):
                code.host.Checkpoint(model.storage.values.v)
        else:
            np.testing.assert_array_equal(actual, reference)
            invalid = model.storage.values.to_numpy()
            invalid[-1, -1] = np.inf
            model.storage.values.from_numpy(invalid)
            assert model.checkpoint.invalid_count() == 1
            model.restore()
            assert model.checkpoint.invalid_count() == 0
    if kind == "struct":
        probe = tmp_path / "consume_struct_checkpoint.py"
        probe.write_text(
            """
import importlib.abc, sys
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
class RejectSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise ImportError('Numerical source is not available: ' + fullname)
sys.meta_path.insert(0, RejectSource())
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    a, b = code.host.Model(5), code.host.Model(11)
    for model, n, gain in ((a, 5, 2), (b, 11, -3)):
        model.fill(gain)
        model.save()
        model.fill(9)
        model.restore()
        expected = gain * np.arange(n)[:, None] + np.arange(2)
        np.testing.assert_array_equal(model.storage.values.x.to_numpy(), expected)
        np.testing.assert_array_equal(model.storage.values.v.to_numpy(), expected[:, :, None] + np.arange(n))
        assert model.checkpoint.invalid_count() == 0
        invalid = model.storage.values.v.to_numpy()
        invalid[-1, -1, -1] = np.nan
        model.storage.values.v.from_numpy(invalid)
        assert model.checkpoint.invalid_count() == 1
        model.restore()
    np.testing.assert_array_equal(a.storage.values.x.to_numpy(), 2 * np.arange(5)[:, None] + np.arange(2))
print('STRUCT_CHECKPOINT_SOURCE_FREE_OK')
""",
            encoding="utf8",
        )
        env = _package_runtime_env(resolve=False, no_bytecode=False)
        result = _run_package_probe(
            probe,
            str(tmp_path / 'sdk'),
            manifest['target'],
            cwd=tmp_path,
            env=env,
            timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "STRUCT_CHECKPOINT_SOURCE_FREE_OK" in result.stdout
