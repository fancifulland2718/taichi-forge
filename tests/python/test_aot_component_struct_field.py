"""Fixed normal records keep their shared layout in component instances."""

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.aot._component import Component
from taichi_forge_runtime.aot import Runtime
from tests import test_utils


@ti.data_oriented
class _State:
    def __init__(self):
        builder = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=builder)
        scope.state = scope.struct_field(
            dict(before=ti.i32, vector=ti.types.vector(3, ti.f32), matrix=ti.types.matrix(2, 2, ti.f32), after=ti.i32),
            shape=(),
        )
        scope.alias = self.state.vector
        self.tree = builder.finalize()

    @ti.kernel
    def step(self):
        self.alias[None] += ti.Vector([1, 2, 3])
        self.state.matrix[None][1, 1] += self.state.vector[None][2]

    def record(self, builder):
        builder.dispatch(self.step)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_normal_fixed_record_deploys_shared_layout_and_independent_instances(tmp_path):
    first, second = _State(), _State()
    environment = Component.from_owner(first)
    code = environment.compile(first.step)
    assert Component.from_owner(second).compile(second.step) is code
    assert len(code.contract["groups"]) == 1
    assert len(code.dynamic) == 2  # alias and original vector are one capture
    second.state.before.fill(31)
    second.state.after.fill(37)
    second.state.vector.fill(10)
    second.state.matrix.fill(20)
    code.run(Component.from_owner(second), second)
    np.testing.assert_array_equal(second.state.vector.to_numpy(), [11, 12, 13])
    np.testing.assert_array_equal(second.state.matrix.to_numpy(), [[20, 20], [20, 33]])
    assert second.state.before[None] == 31 and second.state.after[None] == 37
    second.step()  # identical normal JIT definition and record placement
    np.testing.assert_array_equal(second.state.vector.to_numpy(), [12, 14, 16])
    np.testing.assert_array_equal(second.state.matrix.to_numpy(), [[20, 20], [20, 49]])
    root = environment.compile_graph(first.record)
    assert len(root.contract["resources"]) == 2
    module = ti.aot.Module()
    root.export(module, "record")
    archive = tmp_path / "record.tcm"
    module.archive(str(archive))
    backend = "cuda" if ti.cfg.arch == ti.cuda else "cpu"
    ti.reset()
    with Runtime(backend) as runtime:
        component = runtime.load_module(archive).component("record")
        names = component.contract["resources"]
        vector = next(name for name, resource in names.items() if resource["element_shape"] == [3])
        matrix = next(name for name, resource in names.items() if resource["element_shape"] == [2, 2])
        with component.instantiate({}) as a, component.instantiate({}) as b:
            a.initialize(zero=names)
            b.initialize({vector: np.array([100, 200, 300], dtype=np.float32).tobytes()}, zero=(matrix,))
            with a.prepare() as run_a, b.prepare() as run_b:
                run_a.run()
                run_b.run()
                run_a.run()
                runtime.wait()
                np.testing.assert_array_equal(np.frombuffer(a.resource(vector).read(), dtype=np.float32), [2, 4, 6])
                np.testing.assert_array_equal(np.frombuffer(b.resource(vector).read(), dtype=np.float32), [101, 202, 303])
                np.testing.assert_array_equal(np.frombuffer(a.resource(matrix).read(), dtype=np.float32), [0, 0, 0, 9])
                np.testing.assert_array_equal(np.frombuffer(b.resource(matrix).read(), dtype=np.float32), [0, 0, 0, 303])


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_record_declaration_rejects_unqualified_layout_before_allocation():
    scope = ti.experimental.ResourceScope(type("Owner", (), {})())
    for kwargs in (dict(), dict(shape=(), layout="unrecognized"), dict(shape=(), needs_grad=True)):
        with pytest.raises(ValueError, match="flat plain record"):
            scope.struct_field(dict(value=ti.f32), **kwargs)
    builder = ti.FieldsBuilder()
    explicit = ti.experimental.ResourceScope(type("Owner", (), {})(), builder=builder)
    placement = builder.dense(ti.i, 1)
    with pytest.raises(ValueError, match="explicit groups currently require plain AOS"):
        explicit.struct_field(dict(value=ti.f32), shape=(1,), layout=ti.Layout.SOA, placement=placement)
    # A supplied single placement cannot represent separate SOA member blocks.
    assert not placement._get_children()
    for policy, error in (({"missing": "zero"}, ValueError), ({"value": "sample"}, ValueError), ([], TypeError)):
        with pytest.raises(error, match="member initialization"):
            explicit.struct_field(dict(value=ti.f32), shape=(), member_initialization=policy)
    assert not placement._get_children()


@ti.data_oriented
class _RecordArray:
    def __init__(self, capacity, active, layout=ti.Layout.AOS, member_initialization=None):
        self.capacity, self.active = capacity, active
        builder = None if layout == ti.Layout.SOA else ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=builder)
        capacity_dim = scope.dim("capacity")
        scope.dim("active")
        scope.state = scope.struct_field(
            dict(before=ti.i32, vector=ti.types.vector(3, ti.f32), matrix=ti.types.matrix(2, 2, ti.f32), after=ti.i32),
            shape=capacity_dim, layout=layout, member_initialization=member_initialization,
        )
        scope.alias = self.state.vector
        self.tree = None if builder is None else builder.finalize()

    @ti.func
    def advance(self, i):
        self.alias[i] += ti.Vector([1, 2, 3])
        self.state.matrix[i][1, 1] += self.state.vector[i][2]

    @ti.kernel
    def step(self):
        for i in range(self.active):
            self.advance(i)

    def record(self, builder):
        builder.dispatch(self.step)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_struct_members_keep_distinct_initialization_policies(tmp_path):
    producer = _RecordArray(3, 3, ti.Layout.SOA, {"matrix": "zero"})
    root = Component.from_owner(producer).compile_graph(producer.record)
    module = ti.aot.Module()
    root.export(module, "mixed")
    artifact = tmp_path / "mixed.tcm"
    module.archive(str(artifact))
    backend = "cuda" if ti.cfg.arch == ti.cuda else "cpu"
    ti.reset()
    with Runtime(backend) as runtime:
        component = runtime.load_module(artifact).component("mixed")
        vector = component.resource_name(["state", "vector"])
        matrix = component.resource_name(["state", "matrix"])
        assert component.resource_name(["alias"]) == vector
        assert component.contract["resources"][vector]["initialization"] == "consumer_explicit"
        assert component.contract["resources"][matrix]["initialization"] == "zero"
        with component.instantiate({"capacity": 7, "active": 5}) as instance:
            with pytest.raises((ValueError, RuntimeError), match="initializ"):
                instance.prepare()
            instance.initialize({vector: np.full((7, 3), 10, np.float32).tobytes()})
            with instance.prepare() as call:
                call.run()
                runtime.wait()
            expected = np.zeros((7, 2, 2), np.float32)
            expected[:5, 1, 1] = 13
            np.testing.assert_array_equal(np.frombuffer(instance.resource(matrix).read(), np.float32).reshape(7, 2, 2), expected)


class _RepeatedMembers:
    def __init__(self, count):
        self.count = count
        scope = ti.experimental.ResourceScope(self)
        for name in ("first", "second"):
            setattr(scope, name, scope.struct_field(dict(active=ti.i32),
                shape=scope.dim("count"), layout=ti.Layout.SOA, initialization="zero"))


@ti.data_oriented
class _WholeRecordArray(_RecordArray):
    @ti.func
    def advance_record(self, value, i):
        value.vector += ti.Vector([1, 2, 3])
        value.matrix[1, 0] = value.vector[2] + i
        value.after = value.before + 5
        return value

    @ti.kernel
    def step(self):
        for i in self.state:
            value = self.state[i]
            self.state[i] = self.advance_record(value, i)
        for index in ti.grouped(self.state):
            self.state[index].before += 1


@pytest.mark.parametrize("layout", [ti.Layout.SOA, ti.Layout.AOS])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_whole_dense_record_keeps_dynamic_traversal_and_value_semantics(tmp_path, layout):
    producer = _WholeRecordArray(3, 3, layout)
    code = Component.from_owner(producer).compile_graph(producer.record)
    reference = _WholeRecordArray(11, 11, layout)
    for member in reference.state.field_dict.values():
        member.fill(0)
    reference.step()
    reference.step()
    expected = reference.state.to_numpy()
    module = ti.aot.Module()
    code.export(module, "step")
    artifact = tmp_path / "whole_record.tcm"
    module.archive(str(artifact))
    arch = "cuda" if ti.cfg.arch == ti.cuda else "cpu"
    ti.reset()
    with Runtime(arch) as runtime:
        component = runtime.load_module(artifact).component("step")
        with component.instantiate({"capacity": 11}) as instance:
            instance.initialize(zero=component.contract["resources"])
            with instance.prepare() as call:
                call.run()
                call.run()
                runtime.wait()
            for name, values in expected.items():
                resource = instance.resource(component.resource_name(["state", name]))
                actual = np.frombuffer(resource.read(), values.dtype).reshape(values.shape)
                np.testing.assert_array_equal(actual, values)
            # The last new record is visited, and the first loop copies values
            # while the second loop writes directly through the record view.
            np.testing.assert_array_equal(expected["vector"][-1], [2, 4, 6])
            assert expected["matrix"][-1, 1, 0] == 16
            assert expected["before"][-1] == 2 and expected["after"][-1] == 6


class _SharedRootOwner:
    def __init__(self, n):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.field(ti.i32, shape=scope.dim("n"), initialization="zero")


@ti.data_oriented
class _SharedRootComposition:
    def __init__(self):
        self.first_count, self.second_count = 3, 3
        scope = ti.experimental.ResourceScope(self)
        scope.first = _SharedRootOwner(self.first_count)
        scope.second = _SharedRootOwner(self.second_count)
        scope.borrow("first_values", self.first.values, source_scope=True,
                     dimensions={"n": scope.dim("first_count")})
        scope.borrow("second_values", self.second.values, source_scope=True,
                     dimensions={"n": scope.dim("second_count")})

    @ti.kernel
    def step(self):
        for i in range(self.first_count):
            self.first_values[i] = i + 10
        for i in range(self.second_count):
            self.second_values[i] = i + 20

    def record(self, builder):
        builder.dispatch(self.step)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_one_physical_root_keeps_multiple_dimension_namespaces(tmp_path):
    owner = _SharedRootComposition()
    code = Component.from_owner(owner).compile_graph(owner.record)
    assert len(code.contract["groups"]) == 1
    module = ti.aot.Module()
    code.export(module, "step")
    artifact = tmp_path / "namespaces.tcm"
    module.archive(str(artifact))
    arch = "cuda" if ti.cfg.arch == ti.cuda else "cpu"
    ti.reset()
    with Runtime(arch) as runtime:
        component = runtime.load_module(artifact).component("step")
        sources = component.input_sources()
        counts = {("first", "n"): 7, ("second", "n"): 11,
                  ("first_count",): 7, ("second_count",): 11}
        dimensions = {name: counts[tuple(source["path"])] for name, source in sources["dimensions"].items()}
        wrong = dict(dimensions, first_count=11)
        with pytest.raises(ValueError, match="Dimension constraint"):
            component.instantiate(wrong)
        with component.instantiate(dimensions) as instance:
            with instance.prepare() as call:
                call.run()
                runtime.wait()
            for child, count, offset in (("first", 7, 10), ("second", 11, 20)):
                resource = instance.resource(component.resource_name([child, "values"]))
                np.testing.assert_array_equal(np.frombuffer(resource.read(), np.int32), np.arange(count) + offset)


@ti.data_oriented
class _BorrowedMembers:
    def __init__(self, count):
        scope = ti.experimental.ResourceScope(self)
        scope.storage = _RepeatedMembers(count)
        scope.borrow("first_active", self.storage.first.active, source_scope=True)
        scope.borrow("second_active", self.storage.second.active, source_scope=True)

    @ti.kernel
    def first(self):
        for i in self.first_active:
            self.first_active[i] += 1

    @ti.kernel
    def second(self):
        for i in self.second_active:
            self.second_active[i] += 10

    def record(self, builder):
        builder.dispatch(self.first)
        builder.dispatch(self.second)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_borrowed_record_members_use_the_allocation_namespace(tmp_path):
    producer = _BorrowedMembers(3)
    root = Component.from_owner(producer).compile_graph(producer.record)
    module = ti.aot.Module()
    root.export(module, "members")
    artifact = tmp_path / "members.tcm"
    module.archive(str(artifact))
    backend = "cuda" if ti.cfg.arch == ti.cuda else "cpu"
    ti.reset()
    with Runtime(backend) as runtime:
        component = runtime.load_module(artifact).component("members")
        first = component.resource_name(["storage", "first", "active"])
        second = component.resource_name(["storage", "second", "active"])
        assert first != second
        inputs = component.input_sources()["dimensions"]
        dimensions = {name: 7 for name in inputs}
        with component.instantiate(dimensions) as instance:
            with instance.prepare() as call:
                call.run()
                runtime.wait()
            np.testing.assert_array_equal(np.frombuffer(instance.resource(first).read(), np.int32), np.ones(7))
            np.testing.assert_array_equal(np.frombuffer(instance.resource(second).read(), np.int32), np.full(7, 10))


@pytest.mark.parametrize("layout", [ti.Layout.AOS, ti.Layout.SOA], ids=["aos", "soa"])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_record_component_preserves_layout_and_instance_state(tmp_path, layout):
    producer = _RecordArray(7, 7, layout)
    environment = Component.from_owner(producer)
    code = environment.compile(producer.step)
    larger = _RecordArray(37, 31, layout)
    assert Component.from_owner(larger).compile(larger.step) is code
    larger.state.before.fill(71)
    larger.state.after.fill(73)
    larger.state.vector.fill(10)
    larger.state.matrix.fill(20)
    # Existing JIT affine ABI and the Runtime borrower must agree on stride.
    code.run(Component.from_owner(larger), larger)
    expected = np.full((37, 3), 10, dtype=np.float32)
    expected[:31] += [1, 2, 3]
    np.testing.assert_array_equal(larger.state.vector.to_numpy(), expected)
    with ti.aot.borrow_runtime() as borrowed:
        view = borrowed.import_dense_view(ti.experimental.ndarray_view(larger.state.vector))
        np.testing.assert_array_equal(np.frombuffer(view.read(), np.float32).reshape(37, 3), expected)
        view.write(np.full((37, 3), 5, dtype=np.float32))
        view.close()
    larger.step()
    expected.fill(5)
    expected[:31] += [1, 2, 3]
    np.testing.assert_array_equal(larger.state.vector.to_numpy(), expected)
    assert (larger.state.before.to_numpy() == 71).all()
    assert (larger.state.after.to_numpy() == 73).all()
    root = environment.compile_graph(producer.record)
    assert len(root.contract["groups"]) == 1
    assert len(root.contract["resources"]) == 2
    module = ti.aot.Module()
    root.export(module, "records")
    archive = tmp_path / "records.tcm"
    module.archive(str(archive))
    backend = "cuda" if ti.cfg.arch == ti.cuda else "cpu"
    ti.reset()
    with Runtime(backend) as runtime:
        loaded = runtime.load_module(archive)
        component = loaded.component("records")
        # Both instances share one queue. Allow all three replays before the first wait.
        domain = runtime.execution_domain(capacity=3) if backend == "cuda" else None
        names = component.contract["resources"]
        vector = next(name for name, resource in names.items() if resource["element_shape"] == [3])
        matrix = next(name for name, resource in names.items() if resource["element_shape"] == [2, 2])
        with component.instantiate(dict(capacity=37, active=31)) as a, component.instantiate(dict(capacity=65, active=63)) as b:
            for instance, size in ((a, 37), (b, 65)):
                instance.initialize({
                    vector: np.full((size, 3), 10, dtype=np.float32).tobytes(),
                    matrix: np.full((size, 2, 2), 20, dtype=np.float32).tobytes(),
                })
            with a.prepare(execution_domain=domain) as run_a, b.prepare(execution_domain=domain) as run_b:
                if domain is None:
                    run_a.run()
                    run_b.run()
                    run_a.run()
                    runtime.wait()
                else:
                    run_a.initialize()
                    run_b.initialize()
                    assert run_a.info["execution_kind"] == run_b.info["execution_kind"] == "cuda_graph"
                    run_a.submit()
                    run_b.submit()
                    run_a.submit().wait()
                for instance, size, active, repeats in ((a, 37, 31, 2), (b, 65, 63, 1)):
                    expect_v = np.full((size, 3), 10, dtype=np.float32)
                    expect_v[:active] += repeats * np.array([1, 2, 3])
                    expect_m = np.full((size, 2, 2), 20, dtype=np.float32)
                    expect_m[:active, 1, 1] += 13 if repeats == 1 else 29
                    np.testing.assert_array_equal(np.frombuffer(instance.resource(vector).read(), np.float32).reshape(size, 3), expect_v)
                    np.testing.assert_array_equal(np.frombuffer(instance.resource(matrix).read(), np.float32).reshape(size, 2, 2), expect_m)
            a.close()
            with b.prepare(dimensions=dict(active=0), execution_domain=domain) as empty:
                if domain is None:
                    empty.run()
                else:
                    assert not domain.info["closed"]
                    empty.initialize()
                    empty.submit().wait()
            np.testing.assert_array_equal(np.frombuffer(b.resource(vector).read(), np.float32).reshape(65, 3), expect_v)
