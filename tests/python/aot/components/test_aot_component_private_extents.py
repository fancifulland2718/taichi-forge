"""Private scratch follows declared resource extents in JIT and frozen AOT."""
import json
import struct
from zipfile import ZipFile

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.aot._component import Component
from taichi_forge_runtime.aot import Runtime
from tests import test_utils


@ti.data_oriented
class _Workspace:
    def __init__(self, count):
        self.count = count
        builder = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=builder)
        scope.source = scope.field(ti.types.vector(3, ti.f32), shape=scope.dim("count"))
        scope.result = scope.field(ti.i32, shape=())
        scope.array = scope.ndarray(ti.f32, shape=scope.dim("count"))
        self.tree = builder.finalize()

    @ti.kernel
    def fill(self, scratch: ti.types.ndarray(ti.i32, 2)):
        for i, j in scratch:
            scratch[i, j] = i * 100 + j

    @ti.kernel
    def read_last(self, scratch: ti.types.ndarray(ti.i32, 2)):
        self.result[None] += scratch[scratch.shape[0] - 1, 5]

    def record_field(self, builder):
        self._record(builder, self.source)

    def record_array(self, builder):
        self._record(builder, self.array)

    def _record(self, builder, source):
        for _ in range(2):
            region = builder.create_sequential(private_scope=True)
            scratch = region.private_ndarray("scratch", ti.i32, (ti.graph.ArrayExtent(source), 6))
            region.dispatch(self.fill, scratch, template_args={"self": self})
            region.dispatch(self.read_last, scratch, template_args={"self": self})
            builder.append(region)


@pytest.mark.parametrize("record_name", ["record_field", "record_array"])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_private_scratch_extents_follow_frozen_consumer_resources(tmp_path, record_name):
    producer = _Workspace(7)
    normal = ti.graph.GraphBuilder()
    getattr(producer, record_name)(normal)
    normal.compile().run({})
    assert producer.result[None] == 2 * 605
    root = Component.from_owner(producer).compile_graph(getattr(producer, record_name))
    different = _Workspace(13)
    other = Component.from_owner(different).compile_graph(getattr(different, record_name))
    assert other.contract["semantic_key"] == root.contract["semantic_key"]
    assert len(root.contract["private_shapes"]) == 2
    assert root.contract["resources"]["source" if record_name == "record_field" else "array"]["access"] == "none"
    shape_sources = {extent["array"] for shape in root.contract["private_shapes"].values()
                     for extent in shape if isinstance(extent, dict)}
    assert shape_sources.isdisjoint(symbol for entry in root.contract["entries"] for symbol in entry["arguments"])
    module = ti.aot.Module()
    root.export(module, "workspace")
    artifact = tmp_path / "workspace.tcm"
    module.archive(str(artifact))
    backend = "cuda" if ti.cfg.arch == ti.cuda else "cpu"
    ti.reset()
    with Runtime(backend) as runtime, runtime.load_module(artifact) as loaded:
        component = loaded.component("workspace")
        with component.instantiate(dict(count=11)) as first, component.instantiate(dict(count=37)) as second:
            for instance in (first, second):
                instance.initialize(zero=component.contract["resources"])
            with first.prepare() as one, second.prepare() as two:
                one.run()
                two.run()
                one.run()
                runtime.wait()
            assert struct.unpack("<i", first.resource("result").read())[0] == 4 * 1005
            assert struct.unpack("<i", second.resource("result").read())[0] == 2 * 3605
            source = "source" if record_name == "record_field" else "array"
            assert not np.frombuffer(second.resource(source).read(), dtype=np.float32).any()
    if backend == "cpu" and record_name == "record_field":
        # A valid semantic hash alone cannot replace the authoritative Plan shape.
        from taichi_forge_runtime.aot._component import _control_identity

        with ZipFile(artifact) as archive:
            payloads = {name: archive.read(name) for name in archive.namelist()}
        contract = json.loads(payloads["components/workspace.json"])
        next(iter(contract["private_shapes"].values()))[1] = 5
        contract["semantic_key"] = _control_identity(contract)
        changed = tmp_path / "bad.tcm"
        with ZipFile(changed, "w") as archive:
            for name, payload in payloads.items():
                archive.writestr(name, json.dumps(contract) if name == "components/workspace.json" else payload)
        with Runtime(backend) as runtime, runtime.load_module(changed) as loaded:
            with pytest.raises(ValueError, match="private array shape differs"):
                loaded.component("workspace")


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_private_extent_rejects_undeclared_and_invalid_sources():
    model = _Workspace(3)
    with pytest.raises(ValueError, match="logical index shape"):
        ti.graph.ArrayExtent(model.source, 1)  # Vector lanes are not index axes.
    with pytest.raises(TypeError, match="Field or whole Ndarray"):
        ti.graph.ArrayExtent(np.zeros(3))
    model.source = ti.field(ti.f32, shape=3)
    with pytest.raises(ti.TaichiCompilationError, match="declared|declaration|layout"):
        Component.from_owner(model).compile_graph(model.record_field)


@ti.data_oriented
class _LocalWorkspace:
    def __init__(self, count, width):
        self.count, self.width, self.bias, self.tail = count, width, 1, 1
        scope = ti.experimental.ResourceScope(self)
        scope.dim("width")
        scope.value("bias", ti.i32)
        scope.value("tail", ti.i32)
        scope.result = scope.field(ti.i32, shape=scope.dim("count"))

    @ti.kernel
    def clear(self):
        for i in range(self.count):
            scratch = ti.Vector.zero(ti.i32, self.width + self.tail)
            self.result[i] = scratch[0]

    @ti.kernel
    def step(self):
        for i in range(1, self.count):
            scratch = ti.Vector.zero(ti.i32, self.width + self.tail)
            for j in range(self.width + self.tail):
                scratch[j] = i + j + self.bias
            copied = scratch
            copied[0] += 100
            self.result[i] += scratch[0] + copied[self.width + self.tail - 1]

    def initialize(self, builder):
        builder.dispatch(self.clear, template_args={"self": self})

    def record(self, builder):
        builder.dispatch(self.step, template_args={"self": self})
        builder.dispatch(self.step, template_args={"self": self})


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_component_local_tensors_are_private_to_prepared_invocations(tmp_path, monkeypatch):
    producer = _LocalWorkspace(7, 3)
    root = Component.from_owner(producer).compile_graph(
        producer.record, initializer=producer.initialize, operations={"twice": producer.record})
    assert "component_local_tensor_workspaces_v1" in root.contract["required_capabilities"]
    assert not root.contract["explicit"]
    different = _LocalWorkspace(11, 5)
    other = Component.from_owner(different).compile_graph(
        different.record, initializer=different.initialize, operations={"twice": different.record})
    assert other.contract["semantic_key"] == root.contract["semantic_key"]
    module = ti.aot.Module()
    root.export(module, "locals")
    artifact = tmp_path / "locals.tcm"
    module.archive(str(artifact))
    backend = "cuda" if ti.cfg.arch == ti.cuda else "cpu"
    ti.reset()
    with Runtime(backend) as runtime, runtime.load_module(artifact) as loaded:
        component = loaded.component("locals")
        with component.instantiate(dict(count=11, width=5)) as first, component.instantiate(dict(count=3, width=17)) as second:
            for instance in (first, second):
                instance.initialize(zero=component.contract["resources"])
                instance.initialize_state(values=dict(tail=1))
            from taichi_forge_runtime.aot import ExecutionPlan

            snapshots = []
            original = ExecutionPlan.with_argument_resources

            def observe(plan, resources):
                snapshots.append(resources)
                return original(plan, resources)

            monkeypatch.setattr(ExecutionPlan, "with_argument_resources", observe)
            with first.prepare(values=dict(bias=9, tail=1)) as previous:
                with first.prepare(values=dict(bias=2, tail=1)):
                    assert len(snapshots) == 1
                with first.prepare(values=dict(bias=2, tail=3)):
                    assert len(snapshots) == 2
                with first.prepare(values=dict(bias=2, tail=1)):
                    assert len(snapshots) == 3
                # The oldest binding remains usable after both replacements.
                previous.run()
                runtime.wait()
                assert np.frombuffer(first.resource("result").read(), np.int32)[1] != 0
            first.initialize_state(values=dict(tail=1), reset=True)
            # Separate prepares, even on one instance, own their scratch and
            # scalar snapshots. Closing one binding must not retire the others.
            with first.prepare(values=dict(bias=2, tail=1)) as one, first.prepare(values=dict(bias=7, tail=3)) as newer, \
                    second.prepare(values=dict(bias=4, tail=2), operation="twice") as two:
                one.run()
                two.run()
                newer.run()
                one.close()
                with pytest.raises(ValueError, match="extent|[Dd]imension"):
                    first.prepare(values=dict(bias=0, tail=-100))
                newer.run()
                runtime.wait()
                expected = 2 * (2 * np.arange(11) + 4 + 5) + 4 * (2 * np.arange(11) + 14 + 7)
                expected[0] = 0
                np.testing.assert_array_equal(np.frombuffer(first.resource("result").read(), np.int32), expected)
                expected = 2 * (2 * np.arange(3) + 8 + 18)
                expected[0] = 0
                np.testing.assert_array_equal(np.frombuffer(second.resource("result").read(), np.int32), expected)
            first.initialize_state(values=dict(tail=1), reset=True)
            assert not np.frombuffer(first.resource("result").read(), np.int32).any()
    if backend == "cpu":
        from taichi_forge_runtime.aot._component import _control_identity
        with ZipFile(artifact) as archive:
            payloads = {name: archive.read(name) for name in archive.namelist()}
        for fault, error in (("source", "bound integer inputs"), ("rank", "argument contract"),
                             ("capability", "Unsupported component contract")):
            contract = json.loads(payloads["components/locals.json"])
            spec = next(iter(contract["local_tensor_workspaces"].values()))
            if fault == "source":
                spec["inputs"][next(iter(spec["inputs"]))] = "missing_input"
            elif fault == "rank":
                spec["shape"].append(["const", 1])
            else:
                contract["required_capabilities"].remove("component_local_tensor_workspaces_v1")
            contract["semantic_key"] = _control_identity(contract)
            bad = tmp_path / (fault + ".tcm")
            with ZipFile(bad, "w") as archive:
                for name, payload in payloads.items():
                    archive.writestr(name, json.dumps(contract) if name == "components/locals.json" else payload)
            with Runtime(backend) as runtime, runtime.load_module(bad) as loaded:
                with pytest.raises(ValueError, match=error):
                    loaded.component("locals")


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_model_width_ones_share_the_local_workspace_path(tmp_path):
    @ti.data_oriented
    class Ones:
        def __init__(self, width):
            self.width = width
            scope = ti.experimental.ResourceScope(self)
            scope.dim("width")
            scope.out = scope.field(ti.f32, shape=2)

        @ti.kernel
        def step(self):
            for i in range(2):
                v = ti.Vector.one(ti.f32, self.width)
                m = ti.Matrix.one(ti.f32, 2, self.width)
                total = 0.
                for j in ti.static(range(self.width)):
                    total += v[j] + m[0, j] + 2 * m[1, j]
                self.out[i] = total + i

    first = Ones(3)
    code = Component.from_owner(first).compile(first.step)
    for model in (first, Ones(7)):
        env = Component.from_owner(model)
        assert env.compile(model.step) is code
        code.run(env, model)
        np.testing.assert_array_equal(model.out.to_numpy(), np.arange(2) + 4 * model.width)
