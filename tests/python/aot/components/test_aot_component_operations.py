"""Named normal recordings share safe instance bindings with default replay."""
import json
from unittest.mock import PropertyMock, patch
from zipfile import ZipFile

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime, ExecutionPlan
from tests import test_utils
from tests.python.aot.components.test_aot_component_setup import _Model


@ti.data_oriented
class _LiveStageModel:
    def __init__(self, n):
        self.n, self.bias = n, 1.25
        scope = ti.experimental.ResourceScope(self)
        scope.value("bias", ti.f32)
        scope.out = scope.field(ti.f32, shape=scope.dim("n"), initialization="zero")

    @ti.kernel
    def stage(self, alpha: ti.f32):
        for i in range(self.n):
            self.out[i] += alpha + self.bias

    def record(self, builder):
        builder.dispatch(self.stage, ti.graph.Arg(ti.graph.ArgKind.SCALAR, "alpha", ti.f32))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_component_operation_live_scalar_preserves_fixed_bindings(tmp_path):
    from contextlib import ExitStack

    owner = _LiveStageModel(3)
    root = ti.aot.Component.from_owner(owner).compile_graph(owner.record, operations=dict(stage=owner.record))
    artifact = ti.aot.Module()
    root.export(artifact, "model")
    path = tmp_path / "live-stage.tcm"
    artifact.archive(str(path))
    ti.reset()
    with ExitStack() as scope:
        runtime = scope.enter_context(Runtime("cuda"))
        module = scope.enter_context(runtime.load_module(path))
        code = module.component("model")
        domain = scope.enter_context(runtime.execution_domain(capacity=2))
        states = [scope.enter_context(code.instantiate(dict(n=n))) for n in (7,11)]
        calls=[]
        for state in states:
            state.initialize(zero=("out",))
            with pytest.raises(ValueError,match='explicit operation arguments'):
                state.prepare(values=dict(bias=1.25),arguments=dict(alpha=0.),
                    execution_domain=domain,operation='stage',mutable_parameters=('bias',))
            calls.append(scope.enter_context(state.prepare(values=dict(bias=1.25),arguments=dict(alpha=0.),
                execution_domain=domain,operation='stage',mutable_parameters=('alpha',))))
        fixed=scope.enter_context(states[0].prepare(values=dict(bias=1.25),arguments=dict(alpha=.25),
            execution_domain=domain,operation='stage'))
        for call in (*calls,fixed):
            call.initialize()
        for alpha in (.5,-.25,.125):
            for lane,call in enumerate(calls):
                values=dict(alpha=alpha+lane)
                ticket=call.submit(values=values)
                assert ticket is not None
                values['alpha']=999.
                ticket.wait()
                ticket.close()
        ticket=fixed.submit()
        assert ticket is not None
        ticket.wait()
        ticket.close()
        np.testing.assert_array_equal(np.frombuffer(states[0].resource('out').read(),np.float32),np.full(7,5.625,np.float32))
        np.testing.assert_array_equal(np.frombuffer(states[1].resource('out').read(),np.float32),np.full(11,7.125,np.float32))


def test_operation_projection_preserves_constraints_and_private_ownership():
    from taichi_forge_runtime.aot._component_lifecycle import split_component_operations

    ops = [dict(kind="kernel", entry="refresh", arguments=["state", "scratch"]),
           dict(kind="kernel", entry="step", arguments=["state", "delta"])]
    scratch = dict(kind="ndarray", name="scratch", dtype="i32", shape=[4], zero_initialize=True)
    layout = dict(kind="array_layout", array="state", minimum_shape=[4], record_bytes=4, alignment=4)
    named, main = split_component_operations(ExecutionPlan(ops, resources=[scratch], constraints=[layout]),
                                              [("refresh", 1)])
    assert json.loads(named["refresh"].to_json())["resources"] == [scratch]
    assert not json.loads(main.to_json()).get("resources")
    assert json.loads(main.to_json())["constraints"] == [layout]
    ops[1]["arguments"].append("scratch")
    with pytest.raises(ValueError, match="cannot share Plan-private"):
        split_component_operations(ExecutionPlan(ops, resources=[scratch]), [("refresh", 1)])
    ops[1]["arguments"].pop()
    with pytest.raises(ValueError, match="cross-phase constraint"):
        split_component_operations(ExecutionPlan(ops, constraints=[dict(kind="disjoint", left="scratch", right="delta")]),
                                   [("refresh", 1)])


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_named_operation_preserves_history_and_instance_bindings(tmp_path):
    owner = _Model(3)
    component = ti.aot.Component.from_owner(owner)
    root = component.compile_graph(owner.record, initializer=owner.finalize,
        setup=dict(unpack=owner.unpack), operations=dict(adjust=owner.adjust, refresh=owner.finalize))
    module = ti.aot.Module()
    root.export(module, "model")
    artifact = tmp_path / "operations.tcm"
    module.archive(str(artifact))
    backend = "cuda" if ti.cfg.arch == ti.cuda else "cpu"
    ti.reset()

    def read(instance, name):
        return np.frombuffer(instance.resource(name).read(), np.int32).copy()

    with Runtime(backend) as runtime, runtime.load_module(artifact) as loaded:
        code = loaded.component("model")
        assert code.operation_entries == ("adjust", "refresh")
        assert set(code.inputs(operation="adjust")["values"]) == {"bias"}
        assert code.inputs(operation="refresh")["values"] == {}
        with pytest.raises(ValueError, match="Unknown component operation"):
            code.inputs(operation="missing")
        with code.instantiate(dict(n=11)) as first, code.instantiate(dict(n=17)) as second:
            for state, n in ((first, 11), (second, 17)):
                state.initialize(dict(seed=np.arange(n, dtype=np.int32), later=np.full(n, 20, np.int32)))
                state.run_setup("unpack", values=dict(gain=5))
                state.initialize_state()
            # Phase preparation must not deserialize the entire public document.
            # Mutating its small input projection must not affect later bindings.
            expected_inputs = code.inputs(operation="adjust")
            with patch.object(type(code), "contract", new_callable=PropertyMock,
                              side_effect=AssertionError("full contract queried during prepare")):
                inputs = code.inputs(operation="adjust")
                inputs["values"]["bias"][1] = "f64"
                assert code.inputs(operation="adjust") == expected_inputs
                with first.prepare(operation="adjust", values=dict(bias=0)) as prepared:
                    prepared.run()
                with pytest.raises(ValueError, match="inputs differ"):
                    first.prepare(operation="adjust", values={})
            with first.prepare() as step, first.prepare(operation="adjust", values=dict(bias=7)) as adjust, \
                    first.prepare(operation="refresh") as refresh, second.prepare() as other:
                step.run()
                # The default replay must not execute either named entry.
                np.testing.assert_array_equal(read(first, "state"), (np.arange(11)+5)*2+21)
                other.run()
                adjust.run()
                np.testing.assert_array_equal(read(first, "state"), (np.arange(11)+5)*2+21)
                refresh.run()
                step.run()
                np.testing.assert_array_equal(read(first, "state"), (np.arange(11)+5)*2+28)
                np.testing.assert_array_equal(read(second, "state"), (np.arange(17)+5)*2+21)
                with pytest.raises(RuntimeError, match="cold boundary"):
                    first.initialize_state(reset=True)
            first.close()
            with second.prepare(operation="refresh") as refresh:
                refresh.run()
            np.testing.assert_array_equal(read(second, "state"), (np.arange(17)+5)*2+20)

    if backend == "cpu":
        with ZipFile(artifact) as archive:
            payloads = {name: archive.read(name) for name in archive.namelist()}
        contract = json.loads(payloads["components/model.json"])
        contract["operation_bindings"][0][1] += 1
        changed = tmp_path / "wrong_operation.tcm"
        with ZipFile(changed, "w") as archive:
            for name, payload in payloads.items():
                archive.writestr(name, json.dumps(contract) if name == "components/model.json" else payload)
        with Runtime("cpu") as runtime, runtime.load_module(changed) as loaded:
            with pytest.raises(ValueError, match="actual execution plan"):
                loaded.component("model")


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
@pytest.mark.parametrize("host_initialized", [False, True])
def test_loaded_graph_uses_only_default_operation_inputs(tmp_path, host_initialized):
    owner = _Model(3)
    root = ti.aot.Component.from_owner(owner).compile_graph(owner.record,
        initializer=None if host_initialized else owner.finalize, operations=dict(adjust=owner.adjust))
    module = ti.aot.Module()
    root.export(module, "model")
    artifact = tmp_path / "loaded_operations.tcm"
    module.archive(str(artifact))
    arch = ti.cfg.arch
    ti.reset()
    ti.init(arch=arch, offline_cache=False, enable_fallback=False)
    with ti.aot.borrow_runtime() as runtime, runtime.load_module(artifact) as loaded:
        component = loaded.component("model")
        with component.instantiate(dict(n=11)) as state:
            if host_initialized:
                state.initialize(dict(state=np.full(11, 20, np.int32)))
            else:
                state.initialize(dict(later=np.full(11, 20, np.int32)))
                state.initialize_state()
            graph = ti.graph.GraphBuilder().dispatch_loaded_component(state).compile()
            try:
                # The other operation's bias is neither required nor executed.
                binding = graph.bind({})
                binding.initialize()
                graph.submit(binding).wait()
                graph.submit(binding).wait()
                np.testing.assert_array_equal(np.frombuffer(state.resource("state").read(), np.int32), 22)
            finally:
                graph.close()


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_host_initialized_operations_keep_required_inputs_and_instance_state(tmp_path):
    owner = _Model(3)
    root = ti.aot.Component.from_owner(owner).compile_graph(owner.record,
        operations=dict(refresh=owner.finalize))
    assert root.contract['version'] == 11
    module = ti.aot.Module()
    root.export(module, 'model')
    artifact = tmp_path / 'host_operations.tcm'
    module.archive(str(artifact))
    backend = 'cuda' if ti.cfg.arch == ti.cuda else 'cpu'
    ti.reset()
    with Runtime(backend) as runtime, runtime.load_module(artifact) as loaded:
        code = loaded.component('model')
        assert code.runtime is runtime
        with pytest.raises(AttributeError):
            code.runtime = object()
        assert code.setup_entries == () and code.operation_entries == ('refresh',)
        assert code.contract['lifecycle']['initialization'] == 'host_data'
        with pytest.raises(ValueError, match='no registered instance initializer'):
            code.inputs(initialization=True)
        with code.instantiate(dict(n=11)) as first, code.instantiate(dict(n=17)) as second:
            with pytest.raises(ValueError, match='explicit consumer initialization'):
                first.prepare()
            for instance, n in ((first, 11), (second, 17)):
                instance.initialize(dict(later=np.full(n, 10, np.int32), state=np.arange(n, dtype=np.int32)))
            with first.prepare() as step, second.prepare() as other, first.prepare(operation='refresh') as refresh:
                step.run()
                other.run()
                refresh.run()
                step.run()
                np.testing.assert_array_equal(np.frombuffer(first.resource('state').read(), np.int32), 11)
                np.testing.assert_array_equal(np.frombuffer(second.resource('state').read(), np.int32), np.arange(17)+1)

    if backend == 'cpu':
        with ZipFile(artifact) as archive:
            payloads = {name: archive.read(name) for name in archive.namelist()}
        contract = json.loads(payloads['components/model.json'])
        contract['lifecycle']['initialization_nodes'] = -1
        changed = tmp_path / 'invalid_host_lifecycle.tcm'
        with ZipFile(changed, 'w') as archive:
            for name, payload in payloads.items():
                archive.writestr(name, json.dumps(contract) if name == 'components/model.json' else payload)
        with Runtime('cpu') as runtime, runtime.load_module(changed) as loaded:
            with pytest.raises(ValueError, match='Invalid component instance lifecycle'):
                loaded.component('model')


@ti.data_oriented
class _SplitReader:
    def __init__(self, first, second):
        self.count = first.n
        scope = ti.experimental.ResourceScope(self)
        mapping = {"n": scope.dim("count")}
        scope.borrow("left", first.payload, dimensions=mapping, external=True)
        scope.borrow("right", second.payload, dimensions=mapping, external=True)
        scope.out = scope.ndarray(ti.f32, shape=scope.dim("count"), initialization="zero")

    @ti.kernel
    def read_left(self):
        for i in range(self.count):
            self.out[i] += self.left[i]

    @ti.kernel
    def read_both(self):
        for i in range(self.count):
            self.out[i] += self.left[i] + self.right[i]

    @ti.kernel
    def local(self):
        for i in range(self.count):
            self.out[i] += 1

    def partial(self, builder):
        builder.dispatch(self.read_left)

    def record(self, builder):
        builder.dispatch(self.read_both)

    def private(self, builder):
        builder.dispatch(self.local)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_named_operation_retains_only_consumed_field_inputs(tmp_path):
    from contextlib import ExitStack, closing
    from tests.python.aot.components.test_aot_component_borrowed import _InputSource
    from tests.python.aot.components.test_aot_component_lifetime import _external_source

    primary, secondary = _InputSource(1, 2), _InputSource(1, 2)
    reader = _SplitReader(primary, secondary)
    artifact = ti.aot.Module()
    ti.aot.Component.from_owner(primary).compile_graph(
        primary.record, host_resources=(primary.neighbor, primary.padding_state)
    ).export(artifact, "source")
    ti.aot.Component.from_owner(reader).compile_graph(
        reader.record, initializer=reader.partial, operations=dict(partial=reader.partial, local=reader.private)
    ).export(artifact, "consumer")
    path = tmp_path / "split.tcm"
    artifact.archive(str(path))
    cuda = ti.cfg.arch == ti.cuda
    with ExitStack() as scope:
        enter = scope.enter_context
        rt = enter(Runtime("cuda" if cuda else "cpu"))
        module = enter(rt.load_module(path))
        domain = enter(rt.execution_domain(capacity=8, instance_capacity=8)) if cuda else None
        left, right = [enter(_external_source(module, 7)) for _ in range(2)]
        inputs = dict(left=left.borrow("payload"), right=right.borrow("payload"))
        code = module.component("consumer")
        item, target = [enter(code.instantiate(dict(count=7), inputs=inputs)) for _ in range(2)]
        if cuda:
            # A cold left-only initializer follows the left writer even
            # when the unrelated right input has a different writer lane.
            with rt.execution_domain() as foreign, left.prepare(execution_domain=domain) as writer, \
                    right.prepare(execution_domain=foreign) as other:
                writer.initialize()
                other.initialize()
                item.initialize_state()
                with pytest.raises(ValueError, match="same ordered"):
                    item.prepare(execution_domain=domain)
        else:
            item.initialize_state()
        target.initialize_state()

        def prepare(operation=None):
            call = enter(item.prepare(operation=operation, execution_domain=domain))
            call.initialize()
            return call

        partial, local, both = prepare("partial"), prepare("local"), prepare()
        with closing(both.submit()) as old:
            right.retire_bindings(invalidate_borrows=True)
            old.wait()
        assert both._handle is None
        assert partial._handle is not None and local._handle is not None
        right.initialize(zero=("payload",))
        with pytest.raises(RuntimeError, match="stale"):
            prepare()
        with pytest.raises(RuntimeError, match="stale"):
            item.resource("right")
        with closing(partial.submit()) as next_read:
            next_read.wait()
        right.close()
        with closing(prepare("partial").submit()) as again:
            again.wait()
        left.close()
        assert partial._handle is None
        with closing(local.submit()) as final:
            final.wait()
        expected = 5 * np.arange(7) + 1
        np.testing.assert_array_equal(np.frombuffer(item.resource("out").read(), np.float32), expected)
        # Private migration captures neither revoked input.
        with target.prepare_copy_from(item, ["out"], execution_domain=domain) as copy:
            copy.initialize()
            with closing(copy.submit()) as moved:
                moved.wait()
        np.testing.assert_array_equal(np.frombuffer(target.resource("out").read(), np.float32), expected)
