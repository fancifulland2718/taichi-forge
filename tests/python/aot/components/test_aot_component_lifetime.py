"""Independent component bindings reuse native domain ownership/retirement."""

import gc
import struct
import threading
import weakref

import pytest
import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime
from tests import test_utils
from tests.python.aot.components.test_aot_component_dense import _environment
from tests.python.aot.components.test_aot_component_graph import _RootModel


def _export_external_inputs(tmp_path):
    from taichi_forge.aot._component import Component
    from tests.python.aot.components.test_aot_component_borrowed import _InputSource, _InputReader

    source = _InputSource(1, 2)
    reader = _InputReader(source)
    module = ti.aot.Module(ti.lang.impl.current_cfg().arch)
    Component.from_owner(source).compile_graph(
        source.record, host_resources=(source.neighbor, source.padding_state)
    ).export(module, "source")
    Component.from_owner(reader).compile_graph(
        reader.record, initializer=reader.record
    ).export(module, "reader")
    path = tmp_path / "external-lifetime.tcm"
    module.archive(str(path))
    return path


def _external_source(loaded, n):
    source = loaded.component("source").instantiate(dict(n=n, padding=3))
    source.initialize(dict(
        payload=struct.pack(f"<{n}f", *range(n)),
        neighbor=struct.pack(f"<{n}f", *([-7] * n)),
        padding_state=struct.pack("<3i", 17, 17, 17),
    ))
    return source


def _external_reader(loaded, source, n):
    return loaded.component("reader").instantiate(
        dict(count=n), inputs={"state": source.borrow("payload")}
    )


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_repeated_group_request_still_allocates_each_root(tmp_path, monkeypatch):
    from taichi_forge.aot._component import Component, DenseField, Dimension

    @ti.data_oriented
    class Pair:
        def __init__(self):
            self.n = 3
            self.x, self.y = ti.field(ti.i32), ti.field(ti.i32)
            for field in (self.x, self.y):
                builder = ti.FieldsBuilder()
                builder.dense(ti.i, self.n).place(field)
                builder.finalize()

        @ti.kernel
        def step(self):
            for i in range(self.n):
                self.x[i] += 1
                self.y[i] += 2

        def record(self, builder):
            builder.dispatch(self.step)

    model = Pair()
    env = Component(n=Dimension(), x=DenseField(ti.i32, ("n",), "left"),
                    y=DenseField(ti.i32, ("n",), "right"))
    module = ti.aot.Module()
    env.compile_graph(model.record).export(module, "pair")
    path = tmp_path / "pair.tcm"
    module.archive(str(path))
    with Runtime(ti.cfg.arch.name) as runtime, runtime.load_module(path) as loaded:
        component = loaded.component("pair")
        schemas = component.contract["groups"]
        assert len(schemas) == 2 and schemas["left"] == schemas["right"]
        api = runtime._api
        api.load_dense_snode_groups()
        call = api.call
        requests = []

        def track(function, *args):
            if function is api.ti_create_dense_snode_group_ext:
                requests.append(args[1:])
                if len(requests) == 4:
                    raise MemoryError("second root")
            return call(function, *args)

        monkeypatch.setattr(api, "call", track)
        with component.instantiate({"n": 5}) as old:
            old.initialize({"x": struct.pack("<i", 7) * 5}, zero=("y",))
            with old.prepare() as reader:
                before = set(runtime._resources)
                with pytest.raises(MemoryError, match="second root"):
                    component.instantiate({"n": 8})
                assert set(runtime._resources) == before
                with component.instantiate({"n": 8}) as fresh:
                    fresh.initialize(zero=("x", "y"))
                    with fresh.prepare() as other:
                        other.run()
                        reader.run()
                    assert fresh.resource("x").read() == struct.pack("<i", 1) * 8
                    assert fresh.resource("y").read() == struct.pack("<i", 2) * 8
                assert old.resource("x").read() == struct.pack("<i", 8) * 5
                assert old.resource("y").read() == struct.pack("<i", 2) * 5
        assert not runtime._dense_layouts
        assert len(requests) == 6 and requests[0] != requests[2] == requests[4]
        for first, second in zip(requests[::2], requests[1::2]):
            assert first[0] is second[0] and first[1] is second[1]

@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_kernel_plan_after_last_close_rechecks_new_storage(tmp_path):
    from contextlib import closing
    from taichi_forge_runtime.aot import AotError, ExecutionPlan

    @ti.kernel
    def add(src: ti.types.ndarray(ti.i32, 1), dst: ti.types.ndarray(ti.i32, 1)):
        for i in src:
            dst[i] = src[i] + 1

    artifact = ti.aot.Module()
    artifact.add_kernel(add)
    path = tmp_path / "replace.tcm"
    artifact.archive(str(path))
    arch = ti.cfg.arch.name
    ti.reset()

    def plan(src, dst):
        return ExecutionPlan(
            [dict(kind="kernel", entry="add", arguments=[src, dst])],
            constraints=[dict(kind="disjoint", left="x", right="y")],
        )

    forward, reverse = plan("x", "y"), plan("y", "x")
    assert len(forward.to_json()) == len(reverse.to_json())
    with Runtime(arch) as runtime:
        for _ in range(2):
            with runtime.load_module(path) as module:
                baseline = set(runtime._resources)
                for n, recipe in ((3, forward), (11, forward), (5, reverse), (7, forward)):
                    with closing(runtime.ndarray("i32", n)) as x, closing(runtime.ndarray("i32", n)) as y:
                        x.write(struct.pack("<i", 10) * n)
                        y.write(struct.pack("<i", 20) * n)
                        with pytest.raises(AotError, match="disjoint|overlap"):
                            module.prepare_execution(recipe, dict(x=x, y=x))
                        with closing(runtime.ndarray("f32", n)) as wrong:
                            with pytest.raises(AotError, match="dtype"):
                                module.prepare_execution(recipe, dict(x=x, y=wrong))
                        with module.prepare_execution(recipe, dict(y=y, x=x)) as call:
                            call.initialize()
                            call.run()
                        a, b = (10, 11) if recipe is forward else (21, 20)
                        assert x.read() == struct.pack("<i", a) * n
                        assert y.read() == struct.pack("<i", b) * n
                    assert set(runtime._resources) == baseline
            assert not runtime._resources


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_plan_rebinds_gradient_slots_without_sharing_addresses(tmp_path):
    from contextlib import ExitStack, closing
    from taichi_forge_runtime.aot import AotError, ExecutionPlan, Scalar

    @ti.kernel
    def scale(x: ti.types.ndarray(ti.f32, 1, needs_grad=True), factor: ti.f32,
              y: ti.types.ndarray(ti.f32, 1, needs_grad=True), bias: ti.f32):
        for i in x:
            y[i] = factor * x[i] + bias

    @ti.kernel
    def copy(x: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f32, 1)):
        for i in x:
            out[i] = x[i]

    module = ti.aot.Module()
    module.add_kernel(scale)
    module.add_kernel(scale.grad, name="reverse")
    module.add_kernel(copy)
    path = tmp_path / "pointers.tcm"
    module.archive(str(path))
    plan = ExecutionPlan([
        dict(kind="kernel", entry="copy", arguments=["x", "out"]),
        dict(kind="kernel", entry="scale", arguments=["x", "factor", "y", "bias"]),
        dict(kind="kernel", entry="reverse", arguments=["x", "factor", "y", "bias"]),
    ])
    with Runtime(ti.cfg.arch.name) as runtime, runtime.load_module(path) as loaded, ExitStack() as stack:
        def array(value, n=5):
            a = stack.enter_context(closing(runtime.ndarray("f32", n)))
            a.write(struct.pack("<f", value) * n)
            return a

        # Scalar neighbors expose pointer writes into the wrong ABI slot.
        args = dict(y=array(0), bias=Scalar("f32", -5), out=array(-1), x=array(3), factor=Scalar("f32", 6))
        dx, dy = array(0), array(2)
        other_dx, other_dy = array(0), array(7)
        old = stack.enter_context(plan.prepare(loaded, args, gradients=dict(y=dy, x=dx)))
        old.initialize()
        for invalid in ({}, dict(x=dx), dict(x=dx, y=array(1, 4))):
            with pytest.raises(AotError, match="gradient|Gradient"):
                plan.prepare(loaded, args, gradients=invalid)
        assert args["out"].read() == struct.pack("<f", -1) * 5
        with plan.prepare(loaded, args, gradients=dict(x=other_dx, y=other_dy)) as new:
            new.initialize()
            new.run()
            assert other_dx.read() == struct.pack("<f", 42) * 5
            assert dx.read() == bytes(20)
            old.run()
            assert dx.read() == struct.pack("<f", 12) * 5
            assert args["out"].read() == struct.pack("<f", 3) * 5
            assert args["y"].read() == struct.pack("<f", 13) * 5
            dy.close()
            with pytest.raises((RuntimeError, AotError), match="closed|retired|invalid|live"):
                old.run()
            other_dy.write(struct.pack("<f", 1) * 5)
            new.run()
            assert other_dx.read() == struct.pack("<f", 48) * 5


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_kernel_plan_array_headers_remain_local_to_binding(tmp_path):
    from contextlib import ExitStack, closing
    from taichi_forge_runtime.aot import AotError, ExecutionPlan, Scalar

    @ti.kernel
    def sample(tag: ti.i32, bias: ti.types.ndarray(ti.i32, 0),
               grid: ti.types.ndarray(ti.i32, 2), out: ti.types.ndarray(ti.i32, 1)):
        for i in out:
            out[i] = tag + bias[None] + grid[i, grid.shape[1] - 1] + grid.shape[0] * 100

    artifact = ti.aot.Module()
    artifact.add_kernel(sample)
    path = tmp_path / "headers.tcm"
    artifact.archive(str(path))
    arch = ti.cfg.arch.name
    ti.reset()
    plan = ExecutionPlan([dict(kind="kernel", entry="sample", arguments=["tag", "bias", "grid", "out"])])
    with Runtime(arch) as runtime, runtime.load_module(path) as module:
        baseline = set(runtime._resources)

        def bind(stack, height, width, tag):
            def array(shape):
                return stack.enter_context(closing(runtime.ndarray("i32", shape)))

            grid, bias, out = array((height, width)), array(()), array(height)
            grid.write(struct.pack(f"<{height * width}i", *range(height * width)))
            bias.write(struct.pack("<i", width))
            args = dict(tag=Scalar("i32", tag), grid=grid, bias=bias, out=out)
            with pytest.raises(AotError, match="rank|shape"):
                module.prepare_execution(plan, dict(args, grid=out))
            call = stack.enter_context(module.prepare_execution(plan, args))
            call.initialize()

            def check():
                call.run()
                assert struct.unpack(f"<{height}i", out.read()) == tuple(
                    tag + width + (i + 1) * width - 1 + height * 100 for i in range(height)
                )

            return check

        with ExitStack() as first:
            original = bind(first, 2, 7, 1)
            original()
            for width in (2, 11, 1):
                with ExitStack() as second:
                    replacement = bind(second, 7, width, -2)
                    replacement()
                    original()
                    replacement()
                original()
        assert set(runtime._resources) == baseline


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_plan_array_slots_keep_names_and_independent_shapes(tmp_path, monkeypatch):
    from contextlib import ExitStack, closing
    from taichi_forge_runtime.aot import ExecutionPlan

    path = _export(tmp_path)
    with ExitStack() as stack:
        runtime = stack.enter_context(Runtime(ti.cfg.arch.name))
        module = stack.enter_context(runtime.load_module(path))
        names = [f"array_{i}" for i in range(40)]
        plan = ExecutionPlan([dict(kind="fill32", destination=name, value=i + 1)
                              for i, name in enumerate(names)])
        arrays = {}
        for i, name in enumerate(names):
            shape = (i + 1, 2) if i % 2 else ()
            element = (2, 3) if i % 3 else ()
            arrays[name] = stack.enter_context(closing(runtime.ndarray("i32", shape, element_shape=element)))

        original = runtime._api.ti_prepare_execution_plan_ext
        checked = []

        def inspect(rt, mod, size, document, count, slots, *args):
            gc.collect()
            assert count == len(names)
            for slot in slots:
                name = slot.name.decode()
                expected = arrays[name]
                descriptor = slot.argument.value.ndarray
                for field, dims in ((descriptor.shape, expected.shape),
                                    (descriptor.elem_shape, expected.element_shape)):
                    assert field.dim_count == len(dims)
                    assert tuple(field.dims) == dims + (0,) * (16 - len(dims))
                checked.append(name)
            return original(rt, mod, size, document, count, slots, *args)

        monkeypatch.setattr(runtime._api, "ti_prepare_execution_plan_ext", inspect)
        with module.prepare_execution(plan, dict(reversed(list(arrays.items())))) as call:
            call.initialize()
            call.run()
        assert checked == names[::-1]
        for i, array in enumerate(arrays.values()):
            assert array.read() == struct.pack("=i", i + 1) * (array.nbytes // 4)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_raw_buffer_commands_reject_interleaved_members_before_replay(tmp_path):
    from contextlib import closing
    from taichi_forge_runtime.aot import AotError, ExecutionPlan

    path = _export_external_inputs(tmp_path)
    arch = "cpu" if ti.cfg.arch == ti.cpu else "cuda"
    with Runtime(arch) as runtime, runtime.load_module(path) as loaded:
        with _external_source(loaded, 7) as source, closing(runtime.ndarray("f32", 7)) as packed:
            field = source.resource("payload")
            sibling = source.resource("neighbor")
            packed.write(struct.pack("<7f", *([42] * 7)))
            original = [array.read() for array in (field, sibling, packed)]
            # No preceding constraints or native operators have resolved
            # strides. A byte copy here would also overwrite the sibling.
            copy = ExecutionPlan([dict(kind="copy", source="src", destination="dst")])
            for src, dst in ((field, packed), (packed, field)):
                with pytest.raises(AotError, match="packed storage"):
                    loaded.prepare_execution(copy, dict(src=src, dst=dst))
            fill = ExecutionPlan([dict(kind="fill32", destination="dst", value=0)])
            with pytest.raises(AotError, match="packed storage"):
                loaded.prepare_execution(fill, dict(dst=field))
            assert [array.read() for array in (field, sibling, packed)] == original
            # The same allocation still admits its stride-aware kernel.
            with source.prepare() as call:
                call.run()
            assert struct.unpack("<7f", field.read()) == tuple(range(1, 8))
            assert sibling.read() == original[1]


@ti.data_oriented
class _FieldStage:
    def __init__(self, source):
        self.n = source.n
        scope = ti.experimental.ResourceScope(self)
        scope.borrow("upstream", source.payload, dimensions={"n": scope.dim("n")}, external=True)
        scope.payload = scope.field(ti.f32, shape=scope.dim("n"), initialization="zero")

    @ti.kernel
    def update(self):
        for i in self.payload:
            self.payload[i] = self.upstream[i] + 3

    @ti.kernel
    def advance(self):
        for i in self.payload:
            self.payload[i] += 1

    def record(self, builder):
        builder.dispatch(self.update)

    def local(self, builder):
        builder.dispatch(self.advance)


def _export_stages(tmp_path):
    from tests.python.aot.components.test_aot_component_borrowed import _InputSource

    source = _InputSource(7, 3)
    stage = _FieldStage(source)
    artifact = ti.aot.Module()
    ti.aot.Component.from_owner(source).compile_graph(
        source.record, host_resources=(source.neighbor, source.padding_state)
    ).export(artifact, "source")
    ti.aot.Component.from_owner(stage).compile_graph(
        stage.record, initializer=stage.record, operations=dict(local=stage.local)
    ).export(artifact, "stage")
    path = tmp_path / "stages.tcm"
    artifact.archive(str(path))
    return path


@pytest.mark.parametrize("retire", ["reset", "close"])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_owned_field_reader_survives_retirement_of_producers_input(tmp_path, retire):
    from contextlib import ExitStack, closing

    path = _export_stages(tmp_path)
    cuda = ti.cfg.arch == ti.cuda
    with ExitStack() as scope:
        enter = scope.enter_context
        rt = enter(Runtime("cuda" if cuda else "cpu"))
        module = enter(rt.load_module(path))
        lane = enter(rt.execution_domain(capacity=8, instance_capacity=8)) if cuda else None
        code = module.component("stage")

        def link(parent):
            inputs = {"upstream": parent.borrow("payload")}
            stage = enter(code.instantiate(dict(n=7), inputs=inputs))
            stage.initialize_state()
            return stage

        def prepare(item, operation=None):
            call = enter(item.prepare(execution_domain=lane, operation=operation))
            call.initialize()
            return call

        def expect(item, bias):
            data = item.resource("payload").read()
            assert struct.unpack("<7f", data) == tuple(i + bias for i in range(7))

        src = enter(_external_source(module, 7))
        middle = link(src)
        last = link(middle)
        with pytest.raises(ValueError, match="owned"):
            middle.borrow("upstream")
        update, local, draw = prepare(middle), prepare(middle, "local"), prepare(last)
        with closing(draw.submit()) as pending:
            if retire == "close":
                src.close()
            else:
                src.retire_bindings(invalidate_borrows=True)
                src.initialize(zero=("payload",))
            assert update._handle is None
            pending.wait()
        expect(last, 6)
        with pytest.raises(RuntimeError, match="closed|stale"):
            middle.prepare(execution_domain=lane)
        with pytest.raises(RuntimeError, match="closed|stale"):
            middle.resource("upstream")

        # This update and both readers only need the middle stage's own
        # storage. No copy, input refresh or fresh recording for draw.
        with closing(local.submit()) as changed, closing(draw.submit()) as read:
            read.wait()
            changed.wait()
        expect(last, 7)
        with closing(prepare(last).submit()) as again:
            again.wait()
        expect(link(middle), 7)
        middle.retire_bindings(invalidate_borrows=True)
        assert draw._handle is local._handle is None
        with pytest.raises(RuntimeError, match="stale"):
            last.prepare(execution_domain=lane)
        expect(last, 7)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_revoked_ports_drop_only_the_invalid_generation(tmp_path):
    path = _export_external_inputs(tmp_path)
    with Runtime("cuda" if ti.cfg.arch == ti.cuda else "cpu") as rt, rt.load_module(path) as module:
        baseline = set(rt._resources)
        src = _external_source(module, 7)
        owner = weakref.ref(src)
        first = src.borrow("payload")
        with _external_reader(module, src, 7) as reader:
            reader.initialize_state()
            src.initialize(zero=("payload",))
            fresh = src.borrow("payload")
            del src
            gc.collect()
            assert owner() is not None and not any(fresh.resource.read())
            with pytest.raises(RuntimeError, match="stale"):
                _ = first.resource
            with pytest.raises(RuntimeError, match="stale"):
                reader.prepare()
            owner().retire_bindings(invalidate_borrows=True)
            gc.collect()
            assert owner() is None
            with pytest.raises(RuntimeError, match="stale"):
                _ = fresh.resource
            assert struct.unpack("<7f", reader.resource("output").read()) == tuple(2 * i for i in range(7))
        assert set(rt._resources) == baseline


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_revoked_port_does_not_drop_released_submission_owner(tmp_path):
    from contextlib import closing

    path = _export_external_inputs(tmp_path)
    with Runtime("cuda") as rt, rt.load_module(path) as module:
        src = _external_source(module, 7)
        owner = weakref.ref(src)
        with _external_reader(module, src, 7) as reader:
            reader.initialize_state()
            with rt.execution_domain(capacity=2, instance_capacity=2) as lane:
                call = reader.prepare(execution_domain=lane)
                call.initialize()
                with closing(call.submit()) as result:
                    call.release()
                    src.retire_bindings(invalidate_borrows=True)
                    del src
                    result.wait()
                    gc.collect()
                    assert owner() is not None
                    with pytest.raises(RuntimeError, match="cold boundary"):
                        owner().initialize(zero=("payload",))
            gc.collect()
            assert owner() is None
            with pytest.raises(RuntimeError, match="stale"):
                reader.prepare()


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_shared_reader_replacement_keeps_peer_and_old_input_live(tmp_path):
    from contextlib import ExitStack, closing

    path = _export_external_inputs(tmp_path)
    arch = "cpu" if ti.cfg.arch == ti.cpu else "cuda"
    with ExitStack() as scope:
        runtime = scope.enter_context(Runtime(arch))
        loaded = scope.enter_context(runtime.load_module(path))
        code = loaded.component("reader")
        old, fresh = [scope.enter_context(_external_source(loaded, 7)) for _ in range(2)]
        fresh.initialize(dict(payload=struct.pack("<7f", *([17] * 7))))

        def bind(source):
            item = scope.enter_context(code.instantiate(dict(count=7), inputs={"state": source.borrow("payload")}))
            item.initialize_state()
            draw = scope.enter_context(item.prepare())
            draw.initialize()
            return item, draw

        first, left = bind(old)
        peer, right = bind(old)
        assert first.resource("output") is not peer.resource("output")
        pending = scope.enter_context(closing(left.submit()))
        with pytest.raises(RuntimeError, match="cold boundary"):
            old.initialize(zero=("payload",))
        with pytest.raises(ValueError, match="owned"):
            peer.prepare_copy_from(first, ["state"])
        replacement, draw = bind(fresh)
        with closing(right.submit()) as ticket:
            ticket.wait()
        pending.wait()
        expected = struct.pack("<7f", *(2 * i for i in range(7)))
        assert first.resource("output").read() == expected
        with closing(left.submit()) as last:
            first.close()
            last.wait()
        with pytest.raises(RuntimeError, match="cold boundary"):
            old.initialize(zero=("payload",))
        with closing(right.submit()) as reader, closing(draw.submit()) as updated:
            updated.wait()
            reader.wait()
        assert peer.resource("output").read() == expected
        assert replacement.resource("output").read() == struct.pack("<7f", *([34] * 7))
        peer.close()
        old.initialize(zero=("payload",))
        with closing(draw.submit()) as updated:
            updated.wait()
        assert replacement.resource("output").read() == struct.pack("<7f", *([34] * 7))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_external_field_cold_initializer_rechecks_source_generation(tmp_path, monkeypatch):
    path = _export_external_inputs(tmp_path)
    with Runtime("cpu") as runtime, runtime.load_module(path) as loaded:
        with _external_source(loaded, 7) as source, _external_reader(loaded, source, 7) as reader:
            prepare = loaded.prepare_execution
            injected = []

            def reset_before_retention(*args, **kwargs):
                # The reader has validated and frozen its bindings, but has not
                # yet registered a source use. Reproduce that unlocked window
                # deterministically without a device submission or a race timer.
                source.initialize(zero=("payload",))
                injected.append(True)
                return prepare(*args, **kwargs)

            monkeypatch.setattr(loaded, "prepare_execution", reset_before_retention)
            with pytest.raises(RuntimeError, match="stale"):
                reader.initialize_state()
            assert injected == [True]
            assert not reader._model_initialized and not reader._transfer_active
            assert not source._has_live_bindings()
            # Rejection must precede initializer execution, even though native
            # cold preparation itself was allowed to finish.
            assert not any(reader._resources["output"].read())
            monkeypatch.setattr(loaded, "prepare_execution", prepare)
            with _external_reader(loaded, source, 7) as fresh:
                fresh.initialize_state()
                draw = fresh.prepare()
                source.retire_bindings()
                assert draw._handle is None
                source.initialize(dict(payload=struct.pack("<7f", *range(7))))
                assert struct.unpack("<7f", source.resource("payload").read()) == tuple(range(7))
                with pytest.raises(RuntimeError, match="stale"):
                    fresh.prepare()
                draw.close()


@pytest.mark.parametrize("independent_domain", [False, True], ids=["ordinary", "domain"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_external_field_initializer_preserves_source_ordering(tmp_path, independent_domain):
    from contextlib import ExitStack, closing

    path = _export_external_inputs(tmp_path)
    with ExitStack() as scope:
        runtime = scope.enter_context(Runtime("cuda"))
        loaded = scope.enter_context(runtime.load_module(path))
        domain = (scope.enter_context(runtime.execution_domain(capacity=8, instance_capacity=6))
                  if independent_domain else None)
        sources = [scope.enter_context(_external_source(loaded, n)) for n in (7, 13)]
        steps = [scope.enter_context(source.prepare(execution_domain=domain)) for source in sources]
        for call in steps:
            call.initialize()
        readers = [scope.enter_context(_external_reader(loaded, source, n))
                   for source, n in zip(sources, (7, 13))]
        # Source calls already exist. Cold initialization must reuse their
        # ordering lane and must not close the caller's execution domain.
        for reader, n in zip(readers, (7, 13)):
            reader.initialize_state()
            assert struct.unpack(f"<{n}f", reader.resource("output").read()) == tuple(2 * i for i in range(n))
        if domain is not None:
            assert domain.info["accepting"]
        with runtime.execution_domain() as wrong:
            with pytest.raises(ValueError, match="same ordered|one ordered"):
                readers[0].prepare(execution_domain=wrong)
            with pytest.raises(ValueError, match="same ordered|one ordered"):
                sources[0].prepare(execution_domain=wrong)
        if domain is not None:
            with pytest.raises(ValueError, match="same ordered|one ordered"):
                readers[0].prepare()
        draws = [scope.enter_context(reader.prepare(execution_domain=domain)) for reader in readers]
        for call in draws:
            call.initialize()

        def replay(call):
            if domain is None:
                call.run()
                runtime.wait()
            else:
                ticket = call.submit()
                assert ticket is not None
                with closing(ticket):
                    ticket.wait()

        for _ in range(2):
            for step, draw in zip(steps, draws):
                replay(step)
                replay(draw)
        for reader, n in zip(readers, (7, 13)):
            assert struct.unpack(f"<{n}f", reader.resource("output").read()) == tuple(2 * (i + 2) for i in range(n))
        steps[0].close()
        # Only the reader's prepared call now keeps the source state live.
        with pytest.raises(RuntimeError, match="cold boundary"):
            sources[0].initialize(zero=("payload",))
        sources[0].retire_bindings()
        assert draws[0]._handle is None
        sources[0].initialize(zero=("payload",))
        readers[0].close()
        with sources[0].prepare(execution_domain=domain) as step:
            step.initialize()
            replay(step)
        assert struct.unpack("<7f", sources[0].resource("payload").read()) == (1,) * 7
        assert struct.unpack("<7f", sources[0].resource("neighbor").read()) == (-7,) * 7


@pytest.mark.parametrize("release", [False, True], ids=["close", "host-release"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_independent_readers_gate_source_writes_until_last_conflict(tmp_path, release):
    from contextlib import ExitStack, closing

    path = _export_external_inputs(tmp_path)
    with ExitStack() as scope:
        enter = scope.enter_context
        rt = enter(Runtime("cuda"))
        module = enter(rt.load_module(path))
        left, right = [enter(rt.execution_domain(capacity=4, instance_capacity=5)) for _ in range(2)]
        src = enter(_external_source(module, 7))
        first, second = [enter(_external_reader(module, src, 7)) for _ in range(2)]
        first.initialize_state()
        second.initialize_state()
        a = enter(first.prepare(execution_domain=left))
        b = enter(second.prepare(execution_domain=right))
        a.initialize()
        b.initialize()
        old = enter(closing(a.submit()))
        other = enter(closing(b.submit()))
        other.wait()
        with pytest.raises(ValueError, match="one ordered"):
            src.prepare(execution_domain=left)
        with pytest.raises(ValueError, match="one ordered"):
            src.prepare(execution_domain=right)
        with pytest.raises(ValueError, match="one ordered"):
            first.prepare(execution_domain=right)
        with pytest.raises(RuntimeError, match="cold boundary"):
            src.initialize(zero=("payload",))

        # A cold reader of the same input must not manufacture a writer.
        with _external_reader(module, src, 7) as third:
            third.initialize_state()
            assert struct.unpack("<7f", third.resource("output").read()) == tuple(2 * i for i in range(7))
        # Retaining an old diagnostic snapshot cannot extend active use.
        snapshot = a._binding_owners
        if release:
            a.release()
            del a
            gc.collect()
            with pytest.raises(ValueError, match="one ordered"):
                src.prepare(execution_domain=right)
            left.close()
        else:
            a.close()
        old.wait()
        assert not any(use.live() for use in snapshot)
        assert struct.unpack("<7f", first.resource("output").read()) == tuple(2 * i for i in range(7))

        # The surviving lane may now order a writer before the original
        # reader without re-preparing it. A foreign lane must still fail.
        writer = enter(src.prepare(execution_domain=right))
        writer.initialize()
        with rt.execution_domain() as foreign, pytest.raises(ValueError, match="same ordered"):
            first.prepare(execution_domain=foreign)
        with closing(writer.submit()) as changed, closing(b.submit()) as latest:
            latest.wait()
            changed.wait()
        assert struct.unpack("<7f", second.resource("output").read()) == tuple(2 * (i + 1) for i in range(7))
        src.retire_bindings(invalidate_borrows=True)
        assert writer._handle is b._handle is None
        src.initialize(zero=("payload",))
        with pytest.raises(RuntimeError, match="stale"):
            second.prepare(execution_domain=right)


@pytest.mark.parametrize("mode", ["private", "exposed", "released", "retry"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_private_reader_retirement_does_not_drain_peer_domains(tmp_path, mode, monkeypatch):
    from contextlib import ExitStack, closing

    path = _export_external_inputs(tmp_path)
    with ExitStack() as scope:
        enter = scope.enter_context
        runtime = enter(Runtime("cuda"))
        loaded = enter(runtime.load_module(path))
        first, second = [enter(runtime.execution_domain(capacity=4, instance_capacity=4)) for _ in range(2)]
        source = enter(_external_source(loaded, 7))
        reader, peer = [enter(_external_reader(loaded, source, 7)) for _ in range(2)]
        reader.initialize_state()
        peer.initialize_state()
        call = enter(reader.prepare(execution_domain=first))
        other = enter(peer.prepare(execution_domain=second))
        call.initialize()
        other.initialize()
        if mode == "exposed":
            raw = reader.resource("output")
        old = enter(closing(call.submit()))
        pending = enter(closing(other.submit()))
        if mode == "released":
            call.release()
        waits = []
        wait = runtime.wait
        destroy = runtime._destroy_resource

        def fail_free(kind, handle):
            if kind == "memory":
                raise RuntimeError("injected free failure")
            destroy(kind, handle)

        with monkeypatch.context() as patch:
            patch.setattr(runtime, "wait", lambda: (waits.append(True), wait())[-1])
            if mode == "retry":
                patch.setattr(runtime, "_destroy_resource", fail_free)
                with pytest.raises(RuntimeError, match="injected free failure"):
                    reader.close()
                patch.setattr(runtime, "_destroy_resource", destroy)
            reader.close()
            reader.close()
            assert len(waits) == int(mode in ("exposed", "released"))
        assert old.done()
        if mode == "exposed":
            with pytest.raises(RuntimeError, match="closed"):
                raw.read()
        pending.wait()
        with closing(other.submit()) as latest:
            latest.wait()
        assert struct.unpack("<7f", peer.resource("output").read()) == tuple(2 * i for i in range(7))
        assert second.info["accepting"]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_new_private_reader_zero_fill_does_not_consume_peer_capacity(tmp_path, monkeypatch):
    from contextlib import closing
    from taichi_forge_runtime.aot import AotError
    from taichi_forge_runtime.aot._runtime import NdArray

    path = _export_external_inputs(tmp_path)
    with Runtime("cuda") as runtime, runtime.load_module(path) as loaded:
        with _external_source(loaded, 7) as source, _external_reader(loaded, source, 7) as peer:
            peer.initialize_state()
            with runtime.execution_domain(capacity=1, instance_capacity=1) as lane:
                with peer.prepare(execution_domain=lane) as call:
                    call.initialize()
                    baseline = set(runtime._resources)
                    write = NdArray.write
                    uploads = []

                    def record(array, data):
                        uploads.append(array.nbytes)
                        return write(array, data)

                    def unsupported(**kwargs):
                        raise AotError("create", -1, "optional fill unavailable")

                    monkeypatch.setattr(NdArray, "write", record)
                    with closing(call.submit()) as pending:
                        with _external_reader(loaded, source, 7) as new:
                            assert uploads == []
                            assert new.resource("output").read() == bytes(28)
                            new.initialize(zero=["output"])
                            assert uploads == [28]
                        pending.wait()
                    with monkeypatch.context() as patch:
                        patch.setattr(runtime, "execution_domain", unsupported)
                        with _external_reader(loaded, source, 7) as other:
                            assert uploads == [28, 28]
                            assert other.resource("output").read() == bytes(28)
                    assert set(runtime._resources) == baseline
                    assert set(runtime._domain_owners) == {lane._handle}
                    with closing(call.submit()) as latest:
                        latest.wait()


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_closed_consumer_shell_releases_only_its_borrowed_references(tmp_path, monkeypatch):
    from contextlib import closing

    path = _export_external_inputs(tmp_path)
    cuda = ti.cfg.arch == ti.cuda
    with Runtime("cuda" if cuda else "cpu") as rt, rt.load_module(path) as module:
        baseline = set(rt._resources)
        source = _external_source(module, 7)
        ref = weakref.ref(source)
        first, last = [_external_reader(module, source, 7) for _ in range(2)]
        first.initialize_state()
        last.initialize_state()
        del source
        first.close()
        assert ref() is not None
        with last.prepare() as call, closing(call.submit()) as ticket:
            ticket.wait()
        with monkeypatch.context() as patch:
            def fail(kind, handle):
                raise RuntimeError("injected teardown failure")

            patch.setattr(rt, "_destroy_resource", fail)
            with pytest.raises(RuntimeError, match="injected teardown"):
                last.close()
        gc.collect()
        assert ref() is not None
        last.close()
        last.close()
        gc.collect()
        assert ref() is None and set(rt._resources) == baseline

        if cuda:
            with rt.execution_domain(capacity=2, instance_capacity=2) as lane:
                source = _external_source(module, 7)
                ref = weakref.ref(source)
                consumer = _external_reader(module, source, 7)
                consumer.initialize_state()
                call = consumer.prepare(execution_domain=lane)
                call.initialize()
                with closing(call.submit()) as ticket:
                    call.release()
                    del source
                    consumer.close()
                    ticket.wait()
                    gc.collect()
                    assert ref() is not None
            gc.collect()
            assert ref() is None and set(rt._resources) == baseline


@pytest.mark.parametrize("cold_mutation", [False, True], ids=["close", "cold-mutation"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_external_field_source_retirement_and_released_call_owners(tmp_path, cold_mutation):
    path = _export_external_inputs(tmp_path)
    with Runtime("cuda") as runtime, runtime.load_module(path) as loaded:
        with runtime.execution_domain(capacity=8, instance_capacity=4) as domain:
            source, peer = _external_source(loaded, 7), _external_source(loaded, 13)
            reader = _external_reader(loaded, source, 7)
            reader.initialize_state()
            draw = reader.prepare(execution_domain=domain)
            peer_call = peer.prepare(execution_domain=domain)
            draw.initialize()
            peer_call.initialize()
            tickets = [draw.submit()]
            assert tickets[0] is not None
            entering, proceed = threading.Event(), threading.Event()
            errors = []
            original = runtime._api.call

            def observe(function, *args):
                if function is domain._functions["retire_instance"] and not entering.is_set():
                    entering.set()
                    if not proceed.wait(10):
                        raise RuntimeError("test did not release borrowed retirement boundary")
                return original(function, *args)

            def close_source():
                try:
                    if cold_mutation:
                        source.retire_bindings(invalidate_borrows=True)
                    else:
                        source.close()
                except BaseException as error:
                    errors.append(error)

            runtime._api.call = observe
            worker = threading.Thread(target=close_source)
            worker.start()
            try:
                assert entering.wait(10)
                acquired = runtime._lock.acquire(timeout=2)
                assert acquired, "Source retirement held the Runtime submission lock"
                runtime._lock.release()
                with pytest.raises(RuntimeError, match="closed|retiring|stale"):
                    draw.submit()
                tickets.append(peer_call.submit())
                assert tickets[-1] is not None
            finally:
                proceed.set()
                worker.join(10)
                runtime._api.call = original
            assert not worker.is_alive() and not errors
            assert tickets[0].done()
            if cold_mutation:
                assert struct.unpack("<7f", source.resource("payload").read()) == tuple(range(7))
                with pytest.raises(RuntimeError, match="stale"):
                    reader.prepare(execution_domain=domain)
            tickets[-1].wait()
            assert struct.unpack("<13f", peer.resource("payload").read()) == tuple(i + 1 for i in range(13))
            reader.close()
            source.close()
            draw.close()
            peer_call.close()
            peer.close()
            for ticket in tickets:
                ticket.close()

            # Host-handle release must retain both component owners until the
            # existing domain retirement boundary, not merely the ndarray.
            retained_source = _external_source(loaded, 7)
            retained_reader = _external_reader(loaded, retained_source, 7)
            retained_reader.initialize_state()
            released = retained_reader.prepare(execution_domain=domain)
            released.initialize()
            ticket = released.submit()
            assert ticket is not None
            released.release()
            with pytest.raises(RuntimeError, match="cold boundary"):
                retained_source.initialize(zero=("payload",))
            source_ref, reader_ref = weakref.ref(retained_source), weakref.ref(retained_reader)
            del retained_source, retained_reader, released
            gc.collect()
            assert source_ref() is not None and reader_ref() is not None
            ticket.wait()
        gc.collect()
        assert source_ref() is None and reader_ref() is None
        ticket.close()


def _export(tmp_path):
    model = _RootModel(7, 7)
    root = _environment().compile_graph(model.record)
    artifact = ti.aot.Module(ti.lang.impl.current_cfg().arch)
    root.export(artifact, "step")
    path = tmp_path / "component.tcm"
    artifact.archive(str(path))
    return path


def _instance(component, capacity, active):
    instance = component.instantiate(dict(capacity=capacity, active=active))
    instance.initialize(zero=component.contract["resources"])
    return instance


def _x(instance):
    return struct.unpack(f"<{instance.dimensions['capacity']}f", instance.resource("x").read())


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_retirement_skips_closed_transfers_retained_by_tickets(tmp_path, monkeypatch):
    from contextlib import ExitStack, closing

    path = _export(tmp_path)
    with ExitStack() as scope:
        enter = scope.enter_context
        rt = enter(Runtime("cuda" if ti.cfg.arch == ti.cuda else "cpu"))
        code = enter(rt.load_module(path)).component("step")
        source, target = [enter(_instance(code, n, 3)) for n in (7, 13)]
        tickets = []
        for _ in range(8):
            with target.prepare_copy_from(source, ["x"]) as transfer:
                transfer.initialize()
                tickets.append(enter(closing(transfer.submit())))
        live = enter(target.prepare_copy_from(source, ["x"]))
        live.initialize()
        tickets.append(enter(closing(live.submit())))
        closed = []
        close = type(live).close

        def observe(call):
            closed.append(call)
            close(call)

        with monkeypatch.context() as patch:
            patch.setattr(type(live), "close", observe)
            source.retire_bindings()
            target.retire_bindings()
            source.close()
        assert closed == [live]
        for ticket in reversed(tickets):
            ticket.wait()
        assert _x(target) == (0,) * 13


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_retained_closed_instances_release_retired_storage_wrappers(tmp_path):
    path = _export(tmp_path)
    with Runtime("cuda" if ti.cfg.arch == ti.cuda else "cpu") as rt, rt.load_module(path) as module:
        code = module.component("step")
        with _instance(code, 7, 3) as peer:
            baseline = set(rt._resources)
            shells = []
            references = []
            for n in (7, 13, 7, 19):
                with _instance(code, n, 3) as state:
                    shells.append(state)
                    references.extend(weakref.ref(array) for array in state._resources.values())
                    references.extend(weakref.ref(group) for group in state._groups.values())
                    stale = state.borrow("x")
                assert set(rt._resources) == baseline
                assert state.dimensions["capacity"] == n
                with pytest.raises(RuntimeError, match="closed"):
                    _ = stale.resource
                with pytest.raises(RuntimeError, match="closed"):
                    _ = state.nbytes
                with pytest.raises(RuntimeError, match="closed"):
                    _ = state.layout
                state.close()
            gc.collect()
            assert references and all(ref() is None for ref in references)
            assert _x(peer) == (0,) * 7


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_component_member_requests_rebind_current_roots_after_failure(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot._dense_group import DenseSNodeGroup

    path = _export(tmp_path)
    with Runtime("cuda" if ti.cfg.arch == ti.cuda else "cpu") as rt, rt.load_module(path) as module:
        code = module.component("step")
        before = set(rt._resources)
        bind = DenseSNodeGroup._bind_member
        attempts = []

        def fail_second(group, request):
            attempts.append(request)
            if len(attempts) == 2:
                raise MemoryError("second member")
            return bind(group, request)

        with monkeypatch.context() as patch:
            patch.setattr(DenseSNodeGroup, "_bind_member", fail_second)
            with pytest.raises(MemoryError, match="second member"):
                code.instantiate(dict(capacity=7, active=3))
        assert set(rt._resources) == before and not rt._dense_layouts
        assert code._member_requests is None

        with _instance(code, 7, 3) as small:
            requests = code._member_requests
            assert len(requests) == 4
            small.resource("x").write(struct.pack("<7f", *range(7)))
            ref = weakref.ref(small.resource("x"))

            def no_encoding(*args, **kwargs):
                raise AssertionError("Repeated stable member encoding")

            monkeypatch.setattr(DenseSNodeGroup, "_member_request", staticmethod(no_encoding))
            with _instance(code, 19, 3) as large:
                assert _x(large) == (0,) * 19
                assert large.resource("v").element_shape == (3,)
                assert large.resource("m").element_shape == (2, 2)
                assert _x(small) == tuple(range(7))
                assert code._member_requests is requests
                with monkeypatch.context() as patch:
                    attempts.clear()
                    patch.setattr(DenseSNodeGroup, "_bind_member", fail_second)
                    live = set(rt._resources)
                    with pytest.raises(MemoryError, match="second member"):
                        code.instantiate(dict(capacity=23, active=3))
                    assert set(rt._resources) == live
                    assert _x(small) == tuple(range(7))
        del small, large
        gc.collect()
        assert ref() is None and set(rt._resources) == before and not rt._dense_layouts
        with _instance(code, 5, 3) as fresh:
            assert _x(fresh) == (0,) * 5


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_component_host_batches_validate_before_transfer_and_keep_owners(tmp_path, monkeypatch):
    import ctypes as C

    from taichi_forge_runtime.aot import _c_api as abi

    path = _export(tmp_path)
    with Runtime("cuda") as rt, rt.load_module(path) as module:
        code = module.component("step")
        with code.instantiate(dict(capacity=7, active=3)) as a, _instance(code, 13, 3) as peer:
            source = bytearray(b"y" * 28)
            data = dict(y=source, alias_x=b"x" * 28, m=b"m" * 112, v=b"v" * 84)
            with pytest.raises(ValueError, match="initialized"):
                a.read_resources(data)
            with pytest.raises(ValueError, match="aliased"):
                a.read_resources(["x", "alias_x"])
            api = rt._api
            upload = api.ndarray_batch_transfer(True)
            download = api.ndarray_batch_transfer(False)
            assert upload and download
            calls = []
            invoke = api.call

            def record(function, *args):
                value = invoke(function, *args)
                if function is upload or function is download:
                    calls.append((function, args[1], value))
                return value

            monkeypatch.setattr(api, "call", record)
            a.initialize(data)
            snapshot = a.read_resources(iter(data))
            assert list(snapshot) == list(data) and snapshot == data
            assert calls == [(upload, 4, 1), (download, 4, 1)]
            source[:] = bytes(28)
            assert snapshot["y"] == a.resource("y").read() == b"y" * 28
            assert peer.read_resources(["x", "y"]) == dict(x=bytes(52), y=bytes(52))

            # The last invalid descriptor must not commit the valid prefix.
            arrays = (abi.NdArray * 2)(*(a.resource(k)._descriptor(rt) for k in ("x", "y")))
            sizes = (C.c_uint64 * 2)(28, 27)
            blob = C.create_string_buffer(28)
            pointers = (C.c_void_p * 2)(C.addressof(blob), C.addressof(blob))
            with pytest.raises(abi.AotError, match="logical shape"):
                api.call(upload, rt._handle, 2, arrays, pointers, sizes)
            assert a.read_resources(data) == snapshot
            # Duplicate native destinations must retain caller order even
            # if their neighbors form an otherwise mergeable run.
            arrays = (abi.NdArray * 3)(*(a.resource(k)._descriptor(rt) for k in ("y", "x", "y")))
            blocks = [C.create_string_buffer(c * 28) for c in (b"l", b"m", b"r")]
            pointers = (C.c_void_p * 3)(*(C.addressof(block) for block in blocks))
            sizes = (C.c_uint64 * 3)(28, 28, 28)
            assert api.call(upload, rt._handle, 3, arrays, pointers, sizes)
            assert a.read_resources(["y", "x"]) == dict(y=b"r" * 28, x=b"m" * 28)
            # Failure after dispatch cannot be treated as an optional miss.
            with monkeypatch.context() as patch:
                def fail(function, *args):
                    result = invoke(function, *args)
                    if function is upload:
                        raise RuntimeError("after upload")
                    return result

                patch.setattr(api, "call", fail)
                with pytest.raises(RuntimeError, match="after upload"):
                    a.initialize(data)
            with a.prepare(values=dict(gravity=[1, 2, 3])) as call:
                with pytest.raises(RuntimeError, match="closing prepared"):
                    a.initialize(data)
            # An older runtime lacks both optional symbols.
            monkeypatch.setattr(api, "ndarray_batch_transfer", lambda direction: None)
            a.initialize(dict(x=b"a" * 28, y=b"b" * 28))
            assert a.read_resources(["x", "y"]) == dict(x=b"a" * 28, y=b"b" * 28)
            with pytest.raises(ValueError, match="contiguous"):
                a.initialize(dict(x=b"c" * 28, y=b""))
            assert a.resource("x").read() == b"c" * 28
        with pytest.raises(RuntimeError, match="closed"):
            a.read_resources(["x"])
        # Large contiguous members do not need an extra staging copy.
        with code.instantiate(dict(capacity=140000, active=3)) as large:
            payload = dict(y=b"y" * 560000, x=b"x" * 560000)
            with monkeypatch.context() as patch:
                patch.setattr(api, "ndarray_batch_transfer", lambda direction: upload if direction else download)
                calls.clear()
                large.initialize(payload)
                assert large.read_resources(payload) == payload
                assert calls == [(upload, 2, 1), (download, 2, 1)]


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_component_copy_coalesces_only_contiguous_selected_spans(tmp_path, monkeypatch):
    import json
    from contextlib import ExitStack, closing

    backend = "cpu" if ti.cfg.arch == ti.cpu else "domain"
    path = _export(tmp_path)
    with ExitStack() as scope:
        enter = scope.enter_context
        rt = enter(Runtime("cpu" if backend == "cpu" else "cuda"))
        module = enter(rt.load_module(path))
        domain = enter(rt.execution_domain(capacity=4, instance_capacity=4)) if backend == "domain" else None
        code = module.component("step")
        source, same, grown = [enter(_instance(code, n, 3)) for n in (7, 7, 13)]
        names = ["y", "alias_x", "m", "v"]
        data = {name: bytes([i + 1]) * source.resource(name).nbytes for i, name in enumerate(names)}
        source.initialize(data)
        prepare = module.prepare_execution
        batches = []

        def record(plan, arguments, **options):
            batches.append((len(arguments), len(json.loads(plan.to_json())["operations"])))
            return prepare(plan, arguments, **options)

        monkeypatch.setattr(module, "prepare_execution", record)
        for target in (same, grown):
            target.initialize({name: b"z" * target.resource(name).nbytes for name in names})
            with target.prepare_copy_from(source, names, execution_domain=domain) as copy:
                copy.initialize()
                with closing(copy.submit()) as done:
                    done.wait()
                for name, prefix in data.items():
                    dst = target.resource(name)
                    assert dst.read() == prefix + b"z" * (dst.nbytes - len(prefix))
        assert batches == [(4, 2), (4, 4)]
        with same.prepare_copy_from(source, ["x", "y"], execution_domain=domain) as copy:
            copy.initialize()
            with closing(copy.submit()) as accepted:
                source.resource("x").close()
                accepted.wait()
            with pytest.raises(RuntimeError, match="closed"):
                copy.submit()
        with pytest.raises(RuntimeError, match="closed"):
            grown.prepare_copy_from(source, ["x", "y"], execution_domain=domain)


@ti.data_oriented
class _MixedCheckpoint:
    def __init__(self, n):
        self.n = n
        builder = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=builder, initialization="zero")
        extent = scope.dim("n")
        scope.left = scope.field(ti.i32, shape=extent)
        scope.right = scope.field(ti.i32, shape=extent)
        scope.grid = scope.field(ti.i32, shape=(extent, 2))
        record = scope.dense(ti.i, extent)
        scope.payload = scope.field(ti.i32, shape=extent, placement=record)
        scope.guard = scope.field(ti.i32, shape=extent, placement=record)
        self.tree = builder.finalize()

    @ti.kernel
    def step(self):
        for i in self.left:
            self.left[i] += self.right[i] + self.grid[i, 1] + self.payload[i] + self.guard[i]

    def record(self, builder):
        builder.dispatch(self.step)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_component_copy_keeps_independent_packed_children_in_mixed_roots(tmp_path, monkeypatch):
    import json
    from contextlib import ExitStack, closing

    from taichi_forge_runtime.aot._component import _CopyMembers, _copy_spans

    model = _MixedCheckpoint(3)
    compiled = ti.aot.Component.from_owner(model).compile_graph(model.record)
    artifact = ti.aot.Module()
    compiled.export(artifact, "state")
    path = tmp_path / "mixed.tcm"
    artifact.archive(str(path))
    cuda = ti.cfg.arch == ti.cuda
    with ExitStack() as scope:
        enter = scope.enter_context
        rt = enter(Runtime("cuda" if cuda else "cpu"))
        module = enter(rt.load_module(path))
        domain = enter(rt.execution_domain(capacity=4, instance_capacity=4)) if cuda else None
        code = module.component("state")
        a, b, c = [enter(code.instantiate(dict(n=n))) for n in (7, 7, 13)]
        assert len(a._groups) == 1
        data = dict(right=b"r" * 28, grid=b"g" * 56, left=b"l" * 28)
        a.initialize(data)
        plans = []
        prepare = module.prepare_execution

        def record(plan, arguments, **options):
            plans.append((len(arguments), len(json.loads(plan.to_json())["operations"])))
            return prepare(plan, arguments, **options)

        monkeypatch.setattr(module, "prepare_execution", record)
        for target in (b, c):
            initial = {k: b"z" * target.resource(k).nbytes for k in (*data, "payload", "guard")}
            target.initialize(initial)
            with target.prepare_copy_from(a, data, execution_domain=domain) as move:
                move.initialize()
                with closing(move.submit()) as ticket:
                    ticket.wait()
                expected = {k: data.get(k, b"") + v[len(data.get(k, b"")):] for k, v in initial.items()}
                assert target.read_resources(initial) == expected
        assert plans == [(4, 2), (4, 3)]
        # Equal layouts can use one projection proof. Both the fresh
        # destination and its individual member handles are still checked.
        same = enter(code.instantiate(dict(n=7)))
        root = next(iter(same._groups.values()))
        with monkeypatch.context() as patch:
            patch.setattr(root, "_flat_span", lambda *_: pytest.fail("reprojected equal layout"))
            with same.prepare_copy_from(a, ["left", "right"], execution_domain=domain) as move:
                move.initialize()
                with closing(move.submit()) as ticket:
                    ticket.wait()
            assert same.read_resources(["left", "right"]) == {k: data[k] for k in ("left", "right")}
            same.resource("right").close()
            with pytest.raises(RuntimeError, match="closed"):
                same.prepare_copy_from(a, ["left", "right"], execution_domain=domain)
        with pytest.raises(RuntimeError, match="packed storage"):
            c.prepare_copy_from(a, [*data, "payload"], execution_domain=domain)
        # An opaque selector or a partial projection of the same child must
        # not be reordered with two otherwise eligible full children.
        pairs = [(code.contract["resources"][key]["paths"], a.resource(key), b.resource(key))
                 for key in ("left", "right")]
        assert _copy_spans(pairs) is not None
        for paths in (None, [pairs[0][0][0], pairs[1][0][0]]):
            assert _copy_spans([*pairs, (paths, a.resource("grid"), b.resource("grid"))]) is None
        with c.prepare_copy_from(a, data, execution_domain=domain) as move:
            move.initialize()
            # An unrelated retirement changes the runtime epoch. Check
            # the shared runtime once, without losing member revocation.
            b.close()
            (members,) = (owner for owner in move._binding_owners if isinstance(owner, _CopyMembers))
            assert len(members._memories) > 1
            checks = 0
            check = rt._check

            def counted_check():
                nonlocal checks
                checks += 1
                check()

            with monkeypatch.context() as patch, rt._lock:
                patch.setattr(rt, "_check", counted_check)
                members._check()
            assert checks == 1
            with closing(move.submit()) as done:
                done.wait()
            a.resource("left").close()
            with pytest.raises(RuntimeError, match="closed"):
                move.submit()


@ti.data_oriented
class _SelectedState:
    def __init__(self, n):
        self.n = n
        builder = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=builder, initialization="zero")
        scope.left = scope.field(ti.i32, shape=scope.dim("n"))
        scope.gap = scope.field(ti.i32, shape=scope.dim("n"))
        scope.right = scope.field(ti.i32, shape=scope.dim("n"))
        self.tree = builder.finalize()

    @ti.kernel
    def step(self):
        for i in self.left:
            self.gap[i] += self.left[i] + self.right[i]

    def record(self, builder):
        builder.dispatch(self.step)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_component_copy_preserves_unselected_gap_and_rejects_interleaving(tmp_path):
    from contextlib import closing

    model = _SelectedState(3)
    compiled = ti.aot.Component.from_owner(model).compile_graph(model.record)
    artifact = ti.aot.Module()
    compiled.export(artifact, "state")
    path = tmp_path / "gap.tcm"
    artifact.archive(str(path))
    arch = "cpu" if ti.cfg.arch == ti.cpu else "cuda"
    with Runtime(arch) as rt, rt.load_module(path) as module:
        code = module.component("state")
        with code.instantiate(dict(n=7)) as a, code.instantiate(dict(n=7)) as b:
            assert len(a._groups) == 1
            a.initialize(dict(left=b"l" * 28, gap=b"x" * 28, right=b"r" * 28))
            a.initialize(dict(right=b"R" * 28, left=b"L" * 28))
            assert a.read_resources(["right", "left"]) == dict(right=b"R" * 28, left=b"L" * 28)
            assert a.resource("gap").read() == b"x" * 28
            a.initialize(dict(left=b"l" * 28, right=b"r" * 28))
            b.initialize(dict(gap=b"g" * 28))
            with b.prepare_copy_from(a, ["right", "left"]) as move:
                move.initialize()
                a.resource("gap").close()
                with closing(move.submit()) as done:
                    done.wait()
            assert [b.resource(k).read() for k in ("left", "gap", "right")] == [
                b"l" * 28, b"g" * 28, b"r" * 28]

    path = _export_external_inputs(tmp_path)
    with Runtime(arch) as rt, rt.load_module(path) as module:
        source = module.component("source")
        with source.instantiate(dict(n=7, padding=3)) as a, source.instantiate(dict(n=7, padding=3)) as b:
            for item in (a, b):
                item.initialize(zero=("neighbor", "payload", "padding_state"))
            values = dict(neighbor=b"n" * 28, payload=b"p" * 28)
            a.initialize(values)
            assert a.read_resources(values) == values
            assert a.resource("neighbor").read() == b"n" * 28
            assert a.resource("payload").read() == b"p" * 28
            with pytest.raises(RuntimeError, match="packed storage"):
                b.prepare_copy_from(a, ["payload", "neighbor"])
            # A later strided member must reject the batch before any prefix is written.
            a.initialize(dict(padding_state=b"q" * 12))
            with pytest.raises(RuntimeError, match="Strided"):
                b._try_migrate_from(a, ["padding_state", "payload"])
            assert b.resource("padding_state").read() == bytes(12)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_copy_recipe_rebinds_fresh_owners_and_revalidates_selection(tmp_path, monkeypatch):
    from contextlib import ExitStack, closing
    from taichi_forge_runtime.aot import _component

    with ExitStack() as scope:
        enter = scope.enter_context
        runtime = enter(Runtime(ti.cfg.arch.name))
        module = enter(runtime.load_module(_export(tmp_path)))
        code = module.component("step")
        domain = enter(runtime.execution_domain(capacity=4, instance_capacity=6)) if runtime.arch == "cuda" else None
        projections = []
        project = _component._project_copy

        def track(groups):
            plan, slots = project(groups)
            projections.append(weakref.ref(plan))
            return plan, slots

        monkeypatch.setattr(_component, "_project_copy", track)

        def move(n, capacity, names, domain=None, active=3):
            with _instance(code, n, active) as old, _instance(code, capacity, active) as new:
                owner = weakref.ref(old)
                memory = weakref.ref(old.resource("x")._memory)
                data = dict(x=b"x" * (4 * n), y=b"y" * (4 * n))
                old.initialize(data)
                new.initialize({k: b"z" * (4 * capacity) for k in data})
                with new.prepare_copy_from(old, names, execution_domain=domain) as call:
                    call.initialize()
                    with closing(call.submit()) as ticket:
                        ticket.wait()
                assert new.read_resources(data) == {
                    k: v + b"z" * (4 * (capacity - n)) for k, v in data.items()
                }
                return owner, memory

        owner, memory = move(7, 13, ["x", "y"])
        gc.collect()
        assert owner() is None and memory() is None
        move(7, 13, ["alias_x", "y"], domain, active=2)
        assert len(projections) == 1
        with _instance(code, 7, 3) as old, _instance(code, 13, 3) as new:
            old.resource("x").close()
            with pytest.raises(RuntimeError, match="closed"):
                new.prepare_copy_from(old, ["x", "y"])
        assert len(projections) == 1
        move(7, 13, ["y", "x"])
        move(8, 13, ["y", "x"])
        move(8, 14, ["y", "x"])
        assert len(projections) == 4
        gc.collect()
        assert all(ref() is None for ref in projections[:-1])


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_copy_recipe_eviction_preserves_accepted_readers(tmp_path, monkeypatch):
    from contextlib import ExitStack, closing

    with ExitStack() as scope:
        enter = scope.enter_context
        rt = enter(Runtime(ti.cfg.arch.name))
        code = enter(rt.load_module(_export(tmp_path))).component("step")
        domain = enter(rt.execution_domain(capacity=6, instance_capacity=6)) if rt.arch == "cuda" else None
        old, peer = [enter(_instance(code, 7, 3)) for _ in range(2)]
        a, b, c = [enter(_instance(code, n, 3)) for n in (13, 13, 17)]
        old.initialize(dict(x=b"a" * 28, y=b"A" * 28))
        peer.initialize(dict(x=b"b" * 28, y=b"B" * 28))

        def submit(source, target):
            call = enter(target.prepare_copy_from(source, ["x", "y"], execution_domain=domain))
            call.initialize()
            return call, enter(closing(call.submit()))

        first, accepted = submit(old, a)
        plan = code._copy_recipe[1]
        with monkeypatch.context() as patch:
            patch.setattr(rt, "wait", lambda: pytest.fail("waited on unrelated bindings"))
            second, pending = submit(peer, b)
            assert code._copy_recipe[1] is plan
            _, later = submit(peer, c)
            assert code._copy_recipe[1] is not plan
        old.close()
        accepted.wait()
        with pytest.raises(RuntimeError, match="closed"):
            first.submit()
        later.wait()
        pending.wait()
        with closing(second.submit()) as replay:
            replay.wait()
        for target, value, tail in ((a, b"a", 24), (b, b"b", 24), (c, b"b", 40)):
            assert target.read_resources(["x", "y"]) == {
                "x": value * 28 + bytes(tail), "y": value.upper() * 28 + bytes(tail)
            }


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_one_shot_migration_preserves_source_and_declines_busy_runtime(tmp_path, monkeypatch):
    from contextlib import ExitStack, closing

    with ExitStack() as scope:
        enter = scope.enter_context
        rt = enter(Runtime(ti.cfg.arch.name))
        code = enter(rt.load_module(_export(tmp_path))).component("step")
        old, new, peer = [enter(_instance(code, n, 3)) for n in (7, 13, 7)]
        tail = struct.pack("<13f", *([-1] * 13))
        new.initialize(dict(x=tail, y=tail))
        before = set(rt._resources)
        with pytest.raises(ValueError, match="aliased"):
            new._try_migrate_from(old, ["x", "alias_x"])
        with pytest.raises(ValueError, match="leading extent"):
            old._try_migrate_from(new, ["x"])
        with monkeypatch.context() as patch:
            patch.setattr(rt._api, "device_copy", lambda: None)
            assert not new._try_migrate_from(old, ["x"])
        assert set(rt._resources) == before

        def bind(owner, domain=None):
            call = enter(owner.prepare(values=dict(gravity=[2, 3, 4]), execution_domain=domain))
            call.initialize()
            return call

        writer = bind(old)
        ticket = enter(closing(writer.submit()))
        assert new._try_migrate_from(old, iter(["alias_x"]))
        ticket.wait()
        assert _x(new) == (2,) * 3 + (0,) * 4 + (-1,) * 6
        assert new.resource("y").read() == tail
        assert _x(old) == (2,) * 3 + (0,) * 4

        def decline_with_peer(call):
            ticket = enter(closing(call.submit()))
            with monkeypatch.context() as patch:
                patch.setattr(rt, "wait", lambda: pytest.fail("drained peer"))
                patch.setattr(rt._api, "device_copy", lambda: pytest.fail("qualified peer"))
                assert not new._try_migrate_from(old, ["y"])
            ticket.wait()
            assert new.resource("y").read() == tail

        ordinary = bind(peer)
        decline_with_peer(ordinary)
        ordinary.close()
        if rt.arch == "cuda":
            decline_with_peer(bind(peer, enter(rt.execution_domain())))
        old.close()
        assert _x(new) == (2,) * 3 + (0,) * 4 + (-1,) * 6


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_one_shot_migration_discards_partial_candidate(tmp_path, monkeypatch):
    from contextlib import ExitStack

    with ExitStack() as scope:
        enter = scope.enter_context
        rt = enter(Runtime(ti.cfg.arch.name))
        code = enter(rt.load_module(_export(tmp_path))).component("step")
        old = enter(_instance(code, 7, 3))
        state = dict(x=b"x" * 28, y=b"y" * 28)
        old.initialize(state)
        original = rt._api.device_copy()
        accepted = []

        def fail_second(runtime, dst, src):
            if src._obj.size:
                if accepted:
                    raise RuntimeError("injected migration failure")
                accepted.append(src._obj.size)
            return original(runtime, dst, src)

        with _instance(code, 13, 3) as candidate, monkeypatch.context() as patch:
            patch.setattr(rt._api, "device_copy", lambda: fail_second)
            with pytest.raises(RuntimeError, match="injected migration failure"):
                candidate._try_migrate_from(old, state)
            assert accepted == [28]
        assert old.read_resources(state) == state
        with _instance(code, 13, 3) as retry:
            assert retry._try_migrate_from(old, state)
            assert retry.read_resources(state) == {key: data + bytes(24) for key, data in state.items()}


@pytest.mark.parametrize("domain_mode", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_prepared_state_copy_preserves_bindings_and_initialized_tail(tmp_path, domain_mode):
    from contextlib import ExitStack, closing

    if domain_mode and ti.cfg.arch != ti.cuda:
        pytest.skip("independent CUDA execution domain")
    path = _export(tmp_path)
    arch = "cpu" if ti.cfg.arch == ti.cpu else "cuda"
    with ExitStack() as scope:
        runtime = scope.enter_context(Runtime(arch))
        module = scope.enter_context(runtime.load_module(path))
        domain = (scope.enter_context(runtime.execution_domain(capacity=12, instance_capacity=6))
                  if domain_mode else None)
        code = module.component("step")
        old, new, peer = [scope.enter_context(_instance(code, n, 3)) for n in (7, 13, 7)]
        new.initialize(dict(x=struct.pack("<13f", *([-1] * 13)), y=struct.pack("<13f", *([17] * 13))))
        steps = [scope.enter_context(item.prepare(values=dict(gravity=[g, 3, 4]), execution_domain=domain))
                 for item, g in zip((old, new, peer), (2, 5, 9))]
        for step in steps:
            step.initialize()
        before = set(runtime._resources)
        with pytest.raises(ValueError, match="aliased"):
            new.prepare_copy_from(old, ["x", "alias_x"], execution_domain=domain)
        with pytest.raises(ValueError, match="leading extent"):
            old.prepare_copy_from(new, ["x"], execution_domain=domain)
        with pytest.raises(ValueError, match="distinct"):
            old.prepare_copy_from(old, ["x"], execution_domain=domain)
        if domain_mode:
            with pytest.raises(ValueError, match="ordered"):
                new.prepare_copy_from(old, ["x"])
        assert set(runtime._resources) == before

        transfer = scope.enter_context(new.prepare_copy_from(old, ["alias_x"], execution_domain=domain))
        transfer.initialize()
        tickets = []
        for step in (steps[0], transfer, steps[0], steps[2]):
            ticket = step.submit()
            assert ticket is not None
            tickets.append(scope.enter_context(closing(ticket)))
        for ticket in reversed(tickets):
            ticket.wait()
        assert _x(old) == (4,) * 3 + (0,) * 4
        assert _x(new) == (2,) * 3 + (0,) * 4 + (-1,) * 6
        assert new.resource("y").read() == struct.pack("<13f", *([17] * 13))
        assert _x(peer) == (9,) * 3 + (0,) * 4
        # Reuse the copy binding with new contents. Source retirement must
        # invalidate this operation while leaving both other bindings usable.
        with closing(transfer.submit()) as pending:
            old.close()
            pending.wait()
        with pytest.raises(RuntimeError, match="closed"):
            transfer.submit()
        for step in steps[1:]:
            with closing(step.submit()) as done:
                done.wait()
        assert _x(new) == (9,) * 3 + (0,) * 4 + (-1,) * 6
        assert _x(peer) == (18,) * 3 + (0,) * 4


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_snapshot_copies_follow_only_replaced_endpoints(tmp_path, monkeypatch):
    from contextlib import ExitStack, closing

    path = _export(tmp_path)
    with ExitStack() as scope:
        enter = scope.enter_context
        rt = enter(Runtime("cuda" if ti.cfg.arch == ti.cuda else "cpu"))
        step = enter(rt.load_module(path)).component("step")

        def writer(instance, increment):
            call = enter(instance.prepare(values=dict(gravity=[increment, 3, 4])))
            call.initialize()
            return call

        def bind(src, dst):
            copy = enter(dst.prepare_copy_from(src, ["alias_x"]))
            copy.initialize()
            return copy

        source = enter(_instance(step, 7, 3))
        advance = writer(source, 2)
        left, right = [enter(_instance(step, n, 3)) for n in (13, 17)]
        right.initialize(dict(x=struct.pack("<17f", *([-1] * 17))))
        draw = writer(right, 5)
        a, b = bind(source, left), bind(source, right)
        stable = draw._handle, b._handle
        resources = set(rt._resources)
        wait = rt.wait
        waits = []
        saved = []
        with monkeypatch.context() as patch:
            patch.setattr(rt, "wait", lambda: (waits.append(True), wait())[-1])
            for _ in range(4):
                advance.run()
                saved.append(enter(closing(a.submit())))
                b.submit().close()
                with closing(draw.submit()) as done:
                    done.wait()
                assert set(rt._resources) == resources
            assert not waits
        assert _x(left) == (8,) * 3 + (0,) * 10
        assert _x(right) == (13,) * 3 + (0,) * 4 + (-1,) * 10

        # Reject a small destination before replacing either live reader.
        with _instance(step, 5, 3) as small:
            with pytest.raises(ValueError, match="leading extent"):
                small.prepare_copy_from(source, ["x"])
        advance.run()
        with closing(a.submit()) as pending:
            successor = enter(_instance(step, 15, 3))
            replacement = bind(source, successor)
            left.close()
            pending.wait()
        with pytest.raises(RuntimeError, match="closed"):
            a.submit()
        assert (draw._handle, b._handle) == stable
        with closing(replacement.submit()) as first, closing(b.submit()) as second:
            source.close()
            second.wait()
            first.wait()
        for ticket in reversed(saved):
            ticket.wait()
        for call in (advance, replacement, b):
            with pytest.raises(RuntimeError, match="closed"):
                call.submit()
        assert _x(successor) == (10,) * 3 + (0,) * 12
        assert _x(right) == (10,) * 3 + (0,) * 4 + (-1,) * 10

        # A new source needs new copies. Neither destination needs a new
        # allocation or a new consumer. The larger prefix replaces old data.
        grown = enter(_instance(step, 11, 3))
        writer(grown, 7).run()
        with closing(bind(grown, right).submit()) as updated:
            updated.wait()
        draw.run()
        assert draw._handle == stable[0]
        assert _x(right) == (12,) * 3 + (0,) * 8 + (-1,) * 6
        assert _x(successor) == (10,) * 3 + (0,) * 12


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_component_retires_owned_memory_in_one_batch_and_retries(tmp_path, monkeypatch):
    path = _export(tmp_path)
    arch = "cpu" if ti.cfg.arch == ti.cpu else "cuda"
    with Runtime(arch) as runtime, runtime.load_module(path) as loaded:
        component = loaded.component("step")
        with _instance(component, 7, 3) as peer, peer.prepare(values=dict(gravity=[2, 3, 4])) as call:
            baseline = set(runtime._resources)
            instance = _instance(component, 13, 7)
            old = instance.resource("x")
            wait, destroy = runtime.wait, runtime._destroy_resource
            waits, released = [], set()

            def observe_wait():
                waits.append(True)
                wait()

            def fail_second(kind, handle):
                if kind == "memory" and handle is not None:
                    assert handle not in released
                    if len(released) == 1:
                        raise RuntimeError("injected member retirement failure")
                    released.add(handle)
                destroy(kind, handle)

            with monkeypatch.context() as patch:
                patch.setattr(runtime, "wait", observe_wait)
                patch.setattr(runtime, "_destroy_resource", fail_second)
                with pytest.raises(RuntimeError, match="injected member"):
                    instance.close()
                assert len(waits) == 1 and len(released) == 1
                with pytest.raises(RuntimeError, match="closed"):
                    instance.prepare(values=dict(gravity=[2, 3, 4]))
                patch.setattr(runtime, "_destroy_resource", destroy)
                instance.close()
                instance.close()
                assert len(waits) == 2
            assert set(runtime._resources) == baseline
            with pytest.raises(RuntimeError, match="closed"):
                old.read()
            call.run()
            assert _x(peer) == (2, 2, 2, 0, 0, 0, 0)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_retry_old_owner_after_publishing_component_copy(tmp_path, monkeypatch):
    from contextlib import ExitStack

    with ExitStack() as stack:
        enter = stack.enter_context
        runtime = enter(Runtime("cuda" if ti.cfg.arch == ti.cuda else "cpu"))
        code = enter(runtime.load_module(_export(tmp_path))).component("step")
        current = enter(_instance(code, 9, 3))
        reader = enter(_instance(code, 7, 3))
        advance = enter(current.prepare(values=dict(gravity=[2, 3, 4])))
        advance.initialize()
        baseline = set(runtime._resources)

        for failure in ("prepared", "member", "root"):
            with ExitStack() as scope:
                old = scope.enter_context(_instance(code, 7, 3))
                alias = old.resource("alias_x")
                writer = scope.enter_context(old.prepare(values=dict(gravity=[2, 3, 4])))
                writer.run()
                snapshot = scope.enter_context(reader.prepare_copy_from(old, ["alias_x"]))
                saved = scope.enter_context(snapshot.submit())
                with current.prepare_copy_from(old, ["x"]) as transfer:
                    with transfer.submit() as completion:
                        completion.wait()

                # The candidate is published. A second consumer still holds
                # its ticket and the old owner has several live bindings.
                roots = {group._memory._handle for group in old._groups.values()}
                members = {array._memory._handle for array in old._resources.values()}
                destroyed = set()
                injected = False
                destroy = runtime._destroy_resource

                def interrupt(kind, handle):
                    nonlocal injected
                    if handle is not None:
                        assert (kind, handle) not in destroyed
                        stage = "root" if handle in roots else "member"
                        if kind == "prepared":
                            stage = "prepared"
                        partial = any(k == "memory" for k, _ in destroyed)
                        if not injected and stage == failure and (stage != "member" or partial):
                            injected = True
                            raise RuntimeError("interrupted retirement")
                        destroyed.add((kind, handle))
                    destroy(kind, handle)

                with monkeypatch.context() as patch:
                    patch.setattr(runtime, "_destroy_resource", interrupt)
                    with pytest.raises(RuntimeError, match="interrupted retirement"):
                        old.close()
                    for call in (writer, snapshot):
                        with pytest.raises(RuntimeError, match="closed"):
                            call.submit()
                    with pytest.raises(RuntimeError, match="closed"):
                        old.resource("x")
                    # Retry must not revoke the published bindings, replay
                    # the copy or consume the saved ticket.
                    advance.run()
                    old.close()
                    old.close()
                assert {h for k, h in destroyed if k == "memory"} == roots | members
                saved.wait()
                assert set(runtime._resources) == baseline
                with pytest.raises(RuntimeError, match="closed"):
                    alias.read()
                assert _x(reader) == (2,) * 3 + (0,) * 4
                assert _x(current) == (4,) * 3 + (0,) * 6


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_component_domain_bindings_retire_without_holding_runtime_lock(tmp_path):
    path = _export(tmp_path)
    with Runtime("cuda") as runtime:
        module = runtime.load_module(path)
        component = module.component("step")
        with runtime.execution_domain(capacity=8, instance_capacity=3) as domain:
            first, peer = _instance(component, 41, 37), _instance(component, 257, 251)
            gravity = [2, 3, 4]
            first_call = first.prepare(values=dict(gravity=gravity), execution_domain=domain)
            peer_call = peer.prepare(values=dict(gravity=[5, 7, 9]), execution_domain=domain)
            gravity[0] = 99  # Already prepared argument snapshots cannot change.
            assert first_call._owners[0] is peer_call._owners[0] is module
            assert first.resource("x")._memory._handle != peer.resource("x")._memory._handle
            for call in (first_call, peer_call):
                call.initialize()
                assert call.info["execution_kind"] == "cuda_graph"
            tickets = [first_call.submit(), peer_call.submit(), first_call.submit()]
            assert all(ticket is not None for ticket in tickets)
            with runtime.execution_domain() as another_lane:
                with pytest.raises(ValueError, match="one ordered execution domain"):
                    peer.prepare(values=dict(gravity=[1, 2, 3]), execution_domain=another_lane)
            with pytest.raises(ValueError, match="one ordered execution domain"):
                peer.prepare(values=dict(gravity=[1, 2, 3]))
            # Native preparation failure must not consume the remaining slot.
            unbound = _instance(component, 7, 3)
            with Runtime("cuda") as other:
                with other.execution_domain() as wrong_domain:
                    with pytest.raises(RuntimeError, match="runtime|owner"):
                        unbound.prepare(values=dict(gravity=[1, 2, 3]), execution_domain=wrong_domain)
            unbound.close()
            changed = first.prepare(
                values=dict(gravity=[11, 13, 17]), dimensions=dict(active=3), execution_domain=domain
            )
            changed.initialize()
            tickets.append(changed.submit(wait_for=(tickets[-1],)))
            resources_before_failure = set(runtime._resources)
            with pytest.raises(RuntimeError, match="instance capacity"):
                peer.prepare(values=dict(gravity=[1, 2, 3]), execution_domain=domain)
            assert runtime._resources == resources_before_failure
            tickets[-1].wait()
            assert _x(first) == tuple([15] * 3 + [4] * 34 + [0] * 4)
            assert _x(peer) == tuple([5] * 251 + [0] * 6)
            tickets.append(first_call.submit())

            # Pause at the real native retirement boundary. While close waits,
            # another thread must be able to submit the peer; every first-instance
            # prepared handle must already reject new submissions.
            entering, proceed = threading.Event(), threading.Event()
            errors = []
            original = runtime._api.call

            def observe(function, *args):
                if function is domain._functions["retire_instance"] and not entering.is_set():
                    entering.set()
                    if not proceed.wait(10):
                        raise RuntimeError("test did not release retirement boundary")
                return original(function, *args)

            def close_first():
                try:
                    first.close()
                except BaseException as error:
                    errors.append(error)

            runtime._api.call = observe
            worker = threading.Thread(target=close_first)
            worker.start()
            try:
                assert entering.wait(10)
                acquired = runtime._lock.acquire(timeout=2)
                assert acquired, "Component close kept Runtime lock during domain retirement"
                runtime._lock.release()
                with pytest.raises(RuntimeError, match="closed|retiring"):
                    changed.submit()
                tickets.append(peer_call.submit())
                assert tickets[-1] is not None
            finally:
                proceed.set()
                worker.join(10)
                runtime._api.call = original
            assert not worker.is_alive() and not errors
            assert tickets[-2].done()
            tickets[-1].wait()
            assert _x(peer) == tuple([10] * 251 + [0] * 6)
            # Cold reset requires retired preparations; replacement bindings
            # retain new scalar/count values without changing the peer's code.
            peer_call.close()
            peer.initialize(zero=component.contract["resources"])
            replacement = peer.prepare(
                values=dict(gravity=[19, 0, 0]), dimensions=dict(active=1), execution_domain=domain
            )
            replacement.initialize()
            tickets.append(replacement.submit())
            tickets[-1].wait()
            assert _x(peer) == tuple([19] + [0] * 256)
            peer.close()
            assert domain.info["accepting"]
            for ticket in tickets:
                ticket.close()


@pytest.mark.parametrize("mode", ["private", "exposed", "borrowed", "released", "retry"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_dense_domain_replacement_retires_members_before_private_roots(tmp_path, mode, monkeypatch):
    from contextlib import ExitStack, closing

    path = _export(tmp_path)
    with ExitStack() as scope:
        enter = scope.enter_context
        runtime = enter(Runtime("cuda"))
        component = enter(runtime.load_module(path)).component("step")
        lane = enter(runtime.execution_domain(capacity=8, instance_capacity=4))
        peer_lane = enter(runtime.execution_domain(capacity=4, instance_capacity=2))
        old, new, peer = [enter(_instance(component, size, 3)) for size in (7, 13, 7)]
        a, b, other = [enter(item.prepare(values=dict(gravity=[2, 3, 4]), execution_domain=domain))
                       for item, domain in ((old, lane), (new, lane), (peer, peer_lane))]
        copy = enter(new.prepare_copy_from(old, ["x"], execution_domain=lane))
        for call in (a, b, other, copy):
            call.initialize()
        if mode == "exposed":
            alias = old.resource("x")
        if mode == "borrowed":
            alias = old.borrow("x").resource
        tickets = [enter(closing(call.submit())) for call in (a, copy, b, a, other)]
        if mode == "released":
            a.release()
        roots = {g._memory._handle for g in old._groups.values()}
        members = {v._memory._handle for v in old._resources.values()}
        assert roots and members
        waits, destroyed = [], set()
        wait, destroy = runtime.wait, runtime._destroy_resource

        def observe(kind, handle):
            if kind == "memory" and handle is not None:
                assert handle not in destroyed
                if handle in roots:
                    assert members <= destroyed
                    if mode == "retry" and not roots & destroyed and not failures:
                        failures.append(handle)
                        raise RuntimeError("injected root close failure")
                destroyed.add(handle)
            destroy(kind, handle)

        failures = []
        with monkeypatch.context() as patch:
            patch.setattr(runtime, "wait", lambda: (waits.append(True), wait())[-1])
            patch.setattr(runtime, "_destroy_resource", observe)
            if mode == "retry":
                with pytest.raises(RuntimeError, match="injected root"):
                    old.close()
                assert members <= destroyed and not roots & destroyed
                assert old._groups and old._resources
            old.close()
            old.close()
        assert roots | members <= destroyed
        assert len(waits) == int(mode in ("exposed", "borrowed", "released"))
        assert a._handle is copy._handle is None
        with pytest.raises(RuntimeError, match="closed"):
            copy.submit()
        if mode in ("exposed", "borrowed"):
            with pytest.raises(RuntimeError, match="closed"):
                alias.read()
        for ticket in reversed(tickets):
            ticket.wait()
        assert _x(new) == (4,) * 3 + (0,) * 10
        for call in (other, b):
            with closing(call.submit()) as done:
                done.wait()
        assert _x(peer) == (4,) * 3 + (0,) * 4
        assert _x(new) == (6,) * 3 + (0,) * 10


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_rejected_dense_candidates_retire_without_draining_peers(tmp_path, monkeypatch):
    from contextlib import ExitStack, closing

    path = _export(tmp_path)
    with ExitStack() as scope:
        enter = scope.enter_context
        rt = enter(Runtime("cuda"))
        step = enter(rt.load_module(path)).component("step")
        lane, peer = [enter(rt.execution_domain(capacity=8, instance_capacity=1)) for _ in range(2)]
        old, other = [enter(_instance(step, 7, 3)) for _ in range(2)]
        values = dict(gravity=[2, 3, 4])
        calls = [enter(obj.prepare(values=values, execution_domain=d)) for obj, d in ((old, lane), (other, peer))]
        for call in calls:
            call.initialize()
        baseline = set(rt._resources), set(rt._dense_layouts)
        wait, destroy = rt.wait, rt._destroy_resource
        private = ("capacity", "alias", "unused")
        for mode in private + ("raw", "loan", "reset", "failed_upload", "ordinary"):
            candidate = enter(_instance(step, 13, 3))
            if mode == "raw":
                alias = candidate.resource("alias_x")
            elif mode == "loan":
                alias = candidate.borrow("x").resource
            elif mode == "reset":
                candidate.initialize(zero=["x"])
            elif mode == "failed_upload":
                with pytest.raises(ValueError, match="exactly nbytes"):
                    candidate.initialize({"x": b"short"})
            elif mode == "ordinary":
                with candidate.prepare(values=values) as call:
                    call.run()
            tickets = [enter(closing(call.submit())) for call in calls]
            if mode == "capacity":
                with pytest.raises(RuntimeError, match="instance capacity"):
                    candidate.prepare(values=values, execution_domain=lane)
            elif mode == "alias":
                with pytest.raises(ValueError, match="aliased"):
                    candidate.prepare_copy_from(old, ["x", "alias_x"], execution_domain=lane)
            waits = []
            with monkeypatch.context() as patch:
                patch.setattr(rt, "wait", lambda: (waits.append(True), wait())[-1])
                if mode == "capacity":
                    root = next(iter(candidate._groups.values()))._memory._handle

                    def fail_root(kind, handle):
                        if kind == "memory" and handle == root:
                            raise RuntimeError("injected root retirement failure")
                        destroy(kind, handle)

                    patch.setattr(rt, "_destroy_resource", fail_root)
                    with pytest.raises(RuntimeError, match="injected root"):
                        candidate.close()
                    patch.setattr(rt, "_destroy_resource", destroy)
                candidate.close()
                candidate.close()
            assert len(waits) == int(mode not in private), mode
            if mode in ("raw", "loan"):
                with pytest.raises(RuntimeError, match="closed"):
                    alias.read()
            for ticket in reversed(tickets):
                ticket.wait()
            assert (set(rt._resources), set(rt._dense_layouts)) == baseline
        assert _x(old) == _x(other) == (16,) * 3 + (0,) * 4


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_first_dense_zero_does_not_upload_over_a_live_domain(tmp_path, monkeypatch):
    from contextlib import ExitStack, closing

    from taichi_forge_runtime.aot._runtime import NdArray

    path = _export(tmp_path)
    with ExitStack() as scope:
        enter = scope.enter_context
        rt = enter(Runtime("cuda"))
        step = enter(rt.load_module(path)).component("step")
        first, second = [enter(rt.execution_domain(capacity=4, instance_capacity=3)) for _ in range(2)]
        old = enter(_instance(step, 7, 3))
        writer = enter(old.prepare(values=dict(gravity=[2, 3, 4]), execution_domain=first))
        writer.initialize()
        before = enter(closing(writer.submit()))
        fresh = enter(step.instantiate(dict(capacity=13, active=3)))
        resources = tuple(step.contract["resources"])
        with pytest.raises(ValueError, match="explicit consumer initialization"):
            fresh.prepare(values=dict(gravity=[2, 3, 4]), execution_domain=second)
        with pytest.raises(ValueError, match="aliased"):
            fresh.initialize(zero=["x", "alias_x"])
        assert not fresh._initialized
        writes = []
        upload = NdArray.write

        def observe(array, data):
            writes.append(array)
            upload(array, data)

        transfer = NdArray._try_transfer_batch

        def observe_batch(runtime, arrays, buffers, *, to_device):
            done = transfer(runtime, arrays, buffers, to_device=to_device)
            if done and to_device:
                writes.extend(arrays)
            return done

        monkeypatch.setattr(NdArray, "_try_transfer_batch", staticmethod(observe_batch))
        monkeypatch.setattr(NdArray, "write", observe)
        fresh.initialize(zero=resources)
        assert not writes and fresh._state_generation == 1
        with fresh.prepare(values=dict(gravity=[5, 3, 4]), execution_domain=second) as call:
            call.initialize()
            with closing(call.submit()) as done:
                done.wait()
        assert _x(fresh) == (5,) * 3 + (0,) * 10
        before.wait()
        assert _x(old) == (2,) * 3 + (0,) * 4

        fresh.initialize(zero=["alias_x"])
        assert writes == [fresh.resource("x")] and _x(fresh) == (0,) * 13
        exposed = enter(step.instantiate(dict(capacity=13, active=3)))
        raw = exposed.resource("x")
        raw.write(struct.pack("<13f", *([9] * 13)))
        writes.clear()
        exposed.initialize(zero=resources)
        assert raw in writes and _x(exposed) == (0,) * 13

        partial = enter(step.instantiate(dict(capacity=7, active=3)))
        writes.clear()
        partial.initialize(zero=["x"])
        assert not writes
        with pytest.raises(ValueError, match="explicit consumer initialization"):
            partial.prepare(values=dict(gravity=[2, 3, 4]), execution_domain=second)
        partial.initialize(dict(x=struct.pack("<7f", *([3] * 7))), zero=["y"])
        assert len(writes) == 2 and _x(partial) == (3,) * 7


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_component_released_call_keeps_instance_until_domain_retirement(tmp_path):
    path = _export(tmp_path)
    with Runtime("cuda") as runtime:
        module = runtime.load_module(path)
        component = module.component("step")
        resources_before = set(runtime._resources)
        with runtime.execution_domain(capacity=2, instance_capacity=1) as domain:
            instance = _instance(component, 41, 37)
            call = instance.prepare(values=dict(gravity=[2, 3, 4]), execution_domain=domain)
            call.initialize()
            ticket = call.submit()
            call.release()
            with pytest.raises(RuntimeError, match="cold boundary"):
                instance.initialize(zero=("x",))
            owner = weakref.ref(instance)
            del instance, call
            gc.collect()
            assert owner() is not None
            ticket.wait()
            assert _x(owner()) == tuple([2] * 37 + [0] * 4)
        gc.collect()
        assert owner() is None
        assert runtime._resources == resources_before
        ticket.close()
