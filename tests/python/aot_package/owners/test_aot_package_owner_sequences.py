"""Independent owner inputs, sequence dispatch and inheritance."""

import sys

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _source_package
from tests.python.aot_package.support.owners import TYPED_FIELD_INPUT_SOURCE, TYPED_OWNER_INPUT_SOURCE


@pytest.mark.parametrize("record_projection, shadow", [(False, ""), (True, ""), (True, "assignment"),
                                                       (True, "nested"), (True, "after")])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_host_sequence_element_binds_template_owner(tmp_path, monkeypatch, record_projection, shadow):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Item:
    def __init__(self, v):
        scope = ti.experimental.ResourceScope(self)
        scope.weight = scope.field(ti.i32, shape=())
        self.weight[None] = v
@ti.data_oriented
class Scaled:
    def __init__(self, v):
        scope = ti.experimental.ResourceScope(self)
        scope.weight = scope.field(ti.i32, shape=())
        self.weight[None] = 2 * v
@ti.data_oriented
class Model:
    def __init__(self, values):
        scope = ti.experimental.ResourceScope(self)
        scope.total = scope.field(ti.i32, shape=(), initialization='zero')
        self.items = tuple(Item(v) for v in values)
        scope.owner_sequence('items', self.items)
        self.scaled = tuple(Scaled(v) for v in values)
        scope.owner_sequence('scaled', self.scaled)
    @ti.kernel
    def add(self, item: ti.template()):
        self.total[None] += item.weight[None]
    def step(self):
        for item in self.items[1:]:
            self.add_one(item)
        for item in self.scaled[:1]:
            self.add(item)
    def add_one(self, item: Item):
        self.add(item)
"""
    if record_projection:
        source = "from dataclasses import dataclass\n" + source
        source = source.replace(
            "@ti.data_oriented\nclass Model:",
            "@dataclass(frozen=True)\nclass Binding:\n    item: Item\n"
            '@ti.data_oriented\nclass Model:\n    items: "tuple[Item, ...]"\n'
            "    def bind(self, value):\n        return Binding(Item(value))",
        ).replace("self.items = tuple(Item(v) for v in values)",
                  "records = tuple(self.bind(v) for v in values)\n        self.items = tuple(r.item for r in records)")
    if shadow:
        body = {
            "assignment": "            item = object()\n            self.add(item)",
            "nested": "            for item in self.items[1:]:\n                pass\n            self.add(item)",
            "after": "            pass\n        self.add(item)",
        }[shadow]
        source = source.replace("            self.add(item)", body)
    package = _source_package(tmp_path, monkeypatch, source)
    if shadow:
        with pytest.raises(ValueError, match="unproven template input|template input requires"):
            ti.aot.check_package(package)
        return
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for values in ((), (3,), (1, 4, 6)):
            model = code.host.Model(values)
            model.step()
            increment = sum(values[1:]) + 2 * sum(values[:1])
            assert model.total[None] == increment
            if len(values) > 1:
                def cached_calls():
                    return [
                        call for view in model._forge_package_function_contexts.values()
                        for call in view._forge_package_calls.values()
                    ]

                first = cached_calls()
                assert len(first) == len(values)
                model.step()
                assert model.total[None] == 2 * increment
                assert cached_calls() == first
                assert all(call.prepared is not None for call in first)


@pytest.mark.parametrize("case", ["forward", "reverse", "outside"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_inherited_input_family_preserves_complete_tuple(tmp_path, monkeypatch, case):
    choices = "VectorStorage | ScalarStorage" if case == "reverse" else "ScalarStorage | VectorStorage"
    source = TYPED_OWNER_INPUT_SOURCE.split("@ti.data_oriented\nclass Reader:")[0] + f"""
@ti.data_oriented
class Reader:
    def __init__(self, source: {choices}, peer: {choices}):
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference('source', source)
        scope.owner_reference('peer', peer)
        scope.saved = scope.field(ti.f32, shape=(), initialization='zero')

    @ti.kernel
    def read(self) -> ti.f32:
        self.saved[None] = self.source.read(0) - self.peer.read(0)
        return self.saved[None]

class Direct(Reader):
    pass

class Model(Reader):
    def __init__(self, source: ScalarStorage, peer: VectorStorage):
        super().__init__(source, peer=peer)
"""
    if case == "outside":
        source = source.replace("peer: VectorStorage", "peer: Direct")
    package = _source_package(
        tmp_path, monkeypatch, source,
        initializer="from .model import ScalarStorage, VectorStorage, Reader, Model, Direct\n",
    )
    if case == "outside":
        with pytest.raises(ValueError, match="contradicts its declared source type"):
            ti.aot.check_package(package)
        return
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert len(manifest['input_families']['definition_fixture.model.Reader']) == 4
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        scalar, vector = code.host.ScalarStorage(2), code.host.VectorStorage(3)
        assert code.host.Model(scalar, vector).read() == 8.0
        assert code.host.Reader(vector, scalar).read() == -8.0
        assert code.host.Direct(vector, scalar).read() == -8.0
        with pytest.raises(ValueError, match="no unique declared resource contract"):
            code.host.Reader(vector, None)
        with pytest.raises(ValueError, match="declared source type"):
            code.host.Model(scalar, scalar)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_super_constructor_uses_concrete_allocation_hook(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Base:
    def __init__(self, n):
        scope = ti.experimental.ResourceScope(self)
        self.n = n
        scope.dim("n")
        self.allocate()
    def allocate(self):
        scope = ti.experimental.ResourceScope(self)
        scope.field_value = scope.field(ti.i32, shape=self.n)
    @ti.kernel
    def write(self, value: ti.f32):
        self.field_value[0] = value
"""
    child = """
import taichi_forge as ti
from .storage import Base
class Model(Base):
    def __init__(self, n):
        super().__init__(n)
    def allocate(self):
        scope = ti.experimental.ResourceScope(self)
        scope.field_value = scope.field(ti.f32, shape=self.n)
"""
    package = _source_package(tmp_path, monkeypatch, child, extra_modules={"storage": source},
                              initializer="from .model import Model, Base\n")
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for cls, value in ((code.host.Base, 2), (code.host.Model, 2.75)):
            obj = cls(7)
            obj.write(2.75)
            actual = obj.field_value.to_numpy()
            assert actual.shape == (7,)
            assert actual[0] == value


@pytest.mark.parametrize("reverse", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_host_owner_sequences_reuse_independent_typed_entries(tmp_path, monkeypatch, reverse):
    source = TYPED_FIELD_INPUT_SOURCE.replace(
        "scope.first = Checkpoint(self.storage.scalar)\n        scope.second = Checkpoint(self.storage.record)",
        "sources = (self.storage.scalar, self.storage.record)\n"
        "        self.groups = tuple(Checkpoint(value) for value in sources)\n"
        "        scope.owner_sequence('groups', self.groups)\n"
        "        self.first, self.second = self.groups",
    )
    if reverse:
        source = source.replace(
            "(self.storage.scalar, self.storage.record)", "(self.storage.record, self.storage.scalar)"
        )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 44
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert len(manifest["input_families"]["definition_fixture.model.Checkpoint"]) == 2
    assert len([item for item in manifest["entries"].values() if item["definition"].endswith(".common")]) == 1
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(5, 3), code.host.Model(13, 7)
        for model, n in ((a, 5), (b, 13)):
            expected = np.arange(n, dtype=np.float32)
            model.storage.scalar.from_numpy(expected)
            model.graph().run({})
            model.storage.scalar.from_numpy(expected * 0)
            for group in reversed(model.groups):
                group.restore()
            np.testing.assert_array_equal(model.storage.scalar.to_numpy(), expected)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_host_owner_sequence_preserves_delegate_identity(tmp_path, monkeypatch):
    source = TYPED_OWNER_INPUT_SOURCE.split("@ti.data_oriented\nclass Reader:")[0]
    source += """
class Delegate:
    def __init__(self, storage: ScalarStorage | VectorStorage):
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference("storage", storage)

class Model:
    members: tuple[Delegate, ...]

    def __init__(self, members):
        self.members = tuple(members)
        scope = ti.experimental.ResourceScope(self)
        scope.owner_sequence("members", self.members)
"""
    package = _source_package(tmp_path, monkeypatch, source,
                              initializer="from .model import Model, Delegate, ScalarStorage, VectorStorage\n")
    target = tmp_path / "sdk"
    manifest = ti.aot.export_package(package, target)
    with Runtime(manifest["target"]) as runtime, load_package(runtime, target) as code:
        scalar, vector = code.host.ScalarStorage(3), code.host.VectorStorage(4)
        first, second = code.host.Delegate(scalar), code.host.Delegate(vector)
        group = code.host.Model([first, second])
        assert group.members == (first, second)
        assert first.storage is scalar and second.storage is vector
        with pytest.raises(ValueError, match="declared input types"):
            code.host.Model([scalar])


@pytest.mark.parametrize("layout_dependent", [False, True])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_preparation_rebinds_independent_owner_sequence(tmp_path, monkeypatch, layout_dependent):
    source = """
        import taichi_forge as ti

        @ti.data_oriented
        class Leaf:
            def __init__(self):
                self.width = 1
                scope = ti.experimental.ResourceScope(self, initialization="zero")
                scope.dim("width")
                scope.total = scope.field(ti.i32, shape=())

            @ti.kernel
            def add(self, n: ti.i32):
                self.total[None] += n

        @ti.data_oriented
        class Model:
            leaves: tuple[Leaf, ...]

            def __init__(self):
                self.leaves = ()
                scope = ti.experimental.ResourceScope(self)
                scope.owner_sequence("leaves", self.leaves)
                # Optional dependent layout

            def bind(self, leaves):
                self.leaves = tuple(leaves)
                scope = ti.experimental.ResourceScope(self)
                scope.owner_sequence("leaves", self.leaves)

            def add(self, n):
                for leaf in self.leaves:
                    leaf.add(n)
    """
    if layout_dependent:
        source = source.replace(
            "# Optional dependent layout",
            'self.width = 0\n                scope.sequence_dim("width", "leaves", "width", reduction="sum")',
        )
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import Model, Leaf\n")
    if layout_dependent:
        with pytest.raises(ValueError, match="Cannot rebind Model.leaves because it determines dimension width"):
            ti.aot.check_package(package)
        return
    target = tmp_path / "sdk"
    manifest = ti.aot.export_package(package, target)
    with Runtime(manifest["target"]) as runtime, load_package(runtime, target) as code:
        a, b, model = code.host.Leaf(), code.host.Leaf(), code.host.Model()
        model.bind((a, b))
        model.add(4)
        model.bind((b,))
        with pytest.raises(ValueError, match="declared input types"):
            model.bind((a, object()))
        assert model.leaves == (b,)
        model.add(-7)
        assert a.total.to_numpy().item() == 4
        assert b.total.to_numpy().item() == -3


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_host_owner_sequence_presence_does_not_specialize_code(tmp_path, monkeypatch):
    source = TYPED_FIELD_INPUT_SOURCE[: TYPED_FIELD_INPUT_SOURCE.index("@ti.data_oriented\nclass Model:")]
    source += """
@ti.data_oriented
class Model:
    def __init__(self, n: int, width: int):
        scope = ti.experimental.ResourceScope(self)
        scope.storage = Storage(n, width)
        self.groups = (Checkpoint(self.storage.scalar), Checkpoint(self.storage.record)) if n > width else ()
        scope.owner_sequence('groups', self.groups)
"""
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert len(manifest["input_families"]["definition_fixture.model.Checkpoint"]) == 2
    assert not any("domain" in item for item in manifest["entry_families"].values())
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        empty, full = code.host.Model(3, 7), code.host.Model(9, 5)
        assert empty.groups == ()
        assert len(full.groups) == 2
        assert len(empty._forge_package_field_groups) == 0
        for group in full.groups:
            assert group.common() == 7


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_bitcode_library_keeps_host_sequences_out_of_query_projection(tmp_path, monkeypatch):
    source = TYPED_FIELD_INPUT_SOURCE.replace(
        "scope.first = Checkpoint(self.storage.scalar)\n        scope.second = Checkpoint(self.storage.record)",
        "self.groups = (Checkpoint(self.storage.scalar), Checkpoint(self.storage.record))\n"
        "        scope.owner_sequence('groups', self.groups)\n"
        "        self.first, self.second = self.groups",
    ) + '''
    @ti.kernel
    def answer(self) -> ti.i32:
        return 42
'''
    package = _source_package(tmp_path, monkeypatch, source)
    normal = package.Model(7, 3)
    assert normal.answer() == 42
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        owner = code.host.Model(7, 3)
        assert owner.answer() == normal.answer() == 42
        expected = np.arange(7, dtype=np.float32)
        owner.storage.scalar.from_numpy(expected)
        owner.graph().run({})
        owner.storage.scalar.from_numpy(expected * 0)
        owner.first.restore()
        np.testing.assert_array_equal(owner.storage.scalar.to_numpy(), expected)


@pytest.mark.parametrize(
    "change, diagnostic",
    [
        (("sources = (self.storage.scalar, self.storage.record)", "sources = unknown(self.storage)"), "fixed tuple"),
        (
            ("scope.owner_sequence('groups', self.groups)", "scope.owner_sequence('elsewhere', self.groups)"),
            "one named",
        ),
        (
            (
                "scope.owner_sequence('groups', self.groups)",
                "self.groups = ()\n        scope.owner_sequence('groups', self.groups)",
            ),
            "one named",
        ),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_host_owner_sequences_reject_unproven_sources(tmp_path, monkeypatch, change, diagnostic):
    source = TYPED_FIELD_INPUT_SOURCE.replace(
        "scope.first = Checkpoint(self.storage.scalar)\n        scope.second = Checkpoint(self.storage.record)",
        "sources = (self.storage.scalar, self.storage.record)\n"
        "        self.groups = tuple(Checkpoint(value) for value in sources)\n"
        "        scope.owner_sequence('groups', self.groups)\n"
        "        self.first, self.second = self.groups",
    )
    package = _source_package(tmp_path, monkeypatch, source.replace(*change))
    with pytest.raises(ValueError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()
