"""Graph control flow, live arguments, replay and pacer integration."""

import json
import os
import sys
import textwrap

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _run_package_probe, _source_package


@pytest.mark.parametrize("maximum", [0, 3])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_write_inspection_private_control_and_zero_loop(tmp_path, monkeypatch, maximum):
    source = (
        PACKAGE_WHILE_SOURCE.replace("        for i in range(self.n):\n            self.values[i] = 0\n", "")
        .replace("def record(self, builder, maximum):", "def record(self, builder):")
        .replace("max_iterations=maximum", f"max_iterations={maximum}")
        .replace("self.record(builder, maximum)", "self.record(builder)")
    )
    source += """
    def writes(self):
        return ti.aot.written_resources(self, self.record)
"""
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    original = package.Model(7, 2, 3)
    assert {id(x) for x in original.writes()} == ({id(original.values)} if maximum else set())
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        model = code.host.Model(9, 2, 3)
        assert {id(x) for x in model.writes()} == ({id(model.values)} if maximum else set())


OWNER_GRAPH_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, gain: float):
        global constructors
        constructors += 1
        self.n = n
        self.gain = gain
        self.bias = ti.Vector([1.0, 2.0], ti.f32)
        scope = ti.experimental.ResourceScope(self)
        scope.value('bias', ti.types.vector(2, ti.f32))
        scope.values = scope.field(ti.f32, shape=scope.dim('n'))

    @ti.kernel
    def reset(self):
        for i in self.values:
            self.values[i] = 0

    @ti.kernel
    def step(self, increment: ti.i32, extra: ti.types.vector(2, ti.f32)):
        for i in range(self.n):
            self.values[i] += self.gain * (i + increment) + self.bias[0] + extra[1]

    def record(self, builder):
        def vector(name, dtype):
            return ti.graph.Arg(ti.graph.ArgKind.MATRIX, name, ti.types.vector(2, dtype))
        extra = vector('extra', ti.f32)
        one = builder.private_scalar('one', ti.i32, 1)
        builder.dispatch(self.step, one, extra, template_args={'self': self})
        child = builder.create_sequential()
        child.dispatch(self.step, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'increment', ti.i32), extra,
                       template_args={'self': self})
        builder.append(child)

    def graph(self, lanes=1):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.reset, template_args={'self': self})
        self.record(builder)
        return builder.compile(workspace_lanes=lanes)

    def compile_component(self):
        return ti.aot.Component.from_owner(self).compile_graph(self.record)

    def wait(self):
        import taichi_forge as ti
        assert ti.lang.impl.get_runtime().prog is not None
        ti.sync()
"""


PACKAGE_WHILE_SOURCE = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, limit: int, gain: int):
        self.n, self.limit, self.gain = n, limit, gain
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.field(ti.i32, shape=scope.dim('n'))
        scope.value('limit', ti.i32)
        scope.value('gain', ti.i32)
    @ti.kernel
    def reset(self, counter: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        counter[0] = 0
        for i in range(self.n):
            self.values[i] = 0
    @ti.kernel
    def condition(self, predicate: ti.types.ndarray(dtype=ti.i32, ndim=1),
                  counter: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        predicate[0] = counter[0] < self.limit
    @ti.kernel
    def advance(self, counter: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for i in range(self.n):
            self.values[i] += self.gain * (i + 1)
        counter[0] += 1
    def record(self, builder, maximum):
        predicate = builder.private_ndarray('predicate', ti.i32, (1,))
        counter = builder.private_ndarray('counter', ti.i32, (1,))
        builder.dispatch(self.reset, counter)
        condition, body = builder.create_sequential(), builder.create_sequential()
        condition.dispatch(self.condition, predicate, counter)
        body.dispatch(self.advance, counter)
        builder.while_loop(condition, body, predicate=predicate, counter=counter,
                           max_iterations=maximum, masked_execution=True, lowering_mode='auto')
    def graph(self, maximum):
        builder = ti.graph.GraphBuilder()
        self.record(builder, maximum)
        return builder.compile()
    def control_info(self):
        return (ti.graph.structured_control_capabilities(),
                callable(getattr(ti.graph.GraphBuilder, 'private_ndarray', None)))
"""


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_graph_keeps_absent_late_plan_parameter_guard(tmp_path, monkeypatch):
    source = PACKAGE_WHILE_SOURCE.replace(
        "    @ti.kernel\n    def reset",
        "    def prepare_other(self, passes):\n" "        self.passes = passes\n" "    @ti.kernel\n    def reset",
    ).replace(
        "scope.value('gain', ti.i32)",
        "scope.value('gain', ti.i32)\n        self.passes = 0\n"
        "        scope.value('passes', ti.i32, affects_plan=True)\n        del self.passes",
    )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        owner = code.host.Model(3, 5, 2)
        graph = owner.graph(5)
        assert graph.written_resources()
        with graph.bind({}) as prepared:
            # Runtime replay uses its already-prepared immutable bindings,
            # even after an unrelated late preparation makes this plan stale.
            owner.prepare_other(7)
            with pytest.raises(ValueError, match="Plan parameter"):
                graph.bind({})
            with pytest.raises(ValueError, match="Plan parameter"):
                graph.written_resources()

            def unexpected_bind(arguments):
                raise AssertionError("prepared replay attempted to prepare again")

            graph.bind = unexpected_bind
            with graph.submit(prepared) as ticket:
                ticket.wait()
            np.testing.assert_array_equal(owner.values.to_numpy(), np.arange(1, 4) * 10)
        del owner.passes
        recording = code.graph_builder()
        owner.record(recording, 5)
        owner.prepare_other(9)
        with pytest.raises(ValueError, match="Plan parameter"):
            recording.compile()
        other = code.graph_builder()
        owner.record(other, 5)
        with pytest.raises(ValueError, match="different plan parameters"):
            recording.append(other)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_graph_branch_selects_body_from_recorded_predicate(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, PACKAGE_WHILE_SOURCE)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for limit, expected in ((0, 4), (1, 2)):
            owner = code.host.Model(3, limit, 2)
            device_control = owner.control_info()[0]["device_control"]
            native_branch = "cuda_conditional_while" in runtime.execution_control_capabilities()
            assert device_control["if"] == device_control["exact_conditional_graph"] == native_branch
            builder = code.graph_builder()
            predicate = builder.private_ndarray("predicate", "i32", (1,))
            counter = builder.private_ndarray("counter", "i32", (1,))
            builder.dispatch(owner.reset, counter)
            condition = builder.create_sequential()
            condition.dispatch(owner.condition, predicate, counter)
            yes, no = builder.create_sequential(), builder.create_sequential()
            yes.dispatch(owner.advance, counter)
            no.append(yes)
            no.append(yes)
            with pytest.raises(ValueError, match="recorded condition"):
                builder.if_then_else(condition, yes, predicate="missing")
            builder.if_then_else(condition, yes, predicate=predicate, control_inputs=(counter,),
                                 else_region=no, lowering_mode="native_required")
            graph = builder.compile()
            graph.run({})
            assert graph.written_resources()
            graph.close()
            np.testing.assert_array_equal(owner.values.to_numpy(), expected * np.arange(1, 4))


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_masked_while(tmp_path, monkeypatch):
    # Count condition evaluations independently of the body. A fresh initial
    # condition at each chunk boundary would otherwise be invisible.
    source = (
        PACKAGE_WHILE_SOURCE.replace(
            "scope.values =", "scope.checks = scope.field(ti.i32, shape=())\n        scope.values ="
        )
        .replace("counter[0] = 0", "counter[0] = 0\n        self.checks[None] = 0")
        .replace("predicate[0] =", "self.checks[None] += 1\n        predicate[0] =")
    )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        owner = code.host.Model(5, 3, 2)
        builder = code.graph_builder()
        pred = builder.private_ndarray("predicate", "i32", (1,))
        counter = builder.private_ndarray("counter", "i32", (1,))
        condition, body = builder.create_sequential(), builder.create_sequential()
        condition.dispatch(owner.condition, pred, counter)
        body.dispatch(owner.advance, counter)
        for kwargs in (dict(counter=counter), dict(masked_execution=True)):
            with pytest.raises(ValueError, match="explicit masking and a counter"):
                builder.while_loop(condition, body, predicate=pred, max_iterations=8, **kwargs)
        assert not builder.operations
        with monkeypatch.context() as old_runtime:
            old_runtime.setattr(runtime, "execution_control_capabilities", lambda: frozenset())
            assert not owner.control_info()[0]["device_control"]["while"]
            with pytest.raises(ValueError, match="native masked control support"):
                owner.graph(8)
        caps = owner.control_info()[0]["device_control"]
        assert caps["while"] and caps["device_controlled_masking"] and caps["structured_submit"]
        assert caps["compound_max_iterations_per_region"] == 512 and caps["logical_termination_exact"]
        assert not caps["exact_dynamic_termination"] and not caps["stops_command_issue_after_exit"]
        with pytest.raises(ValueError, match="at most 512"):
            owner.graph(513)
        short = ((0, 1), (8, 0), (8, 1), (8, 3), (8, 8), (8, 12), (64, 64), (65, 65))
        long = ((128, 0), (128, 62), (128, 63), (128, 64), (128, 129), (512, 65), (512, 512))
        for budget, limit in short + long:
            owner = code.host.Model(5, limit, 2)
            graph = owner.graph(budget)
            try:
                chunks = json.loads(graph.plan.to_json())["operations"][1]["lowering"]["chunks"]
                assert len(chunks) <= caps["compound_max_chunks_per_region"]
                assert sum(chunk["iterations"] for chunk in chunks) == budget
                assert all(0 < chunk["iterations"] <= caps["chunk_iteration_limit"] for chunk in chunks)
                with graph.bind({}) as prepared:
                    for _ in range(2):
                        with graph.submit(prepared) as ticket:
                            ticket.wait()
                        np.testing.assert_array_equal(owner.values.to_numpy(), np.arange(1, 6) * 2 * min(limit, budget))
                        assert owner.checks.to_numpy().item() == min(limit, budget) + 1
            finally:
                graph.close()

        # 62 condition packets + two body packets + one controller would
        # exceed the 4096-action recording bound in a single 64-step chunk.
        owner = code.host.Model(5, 64, 2)
        builder = code.graph_builder()
        pred = builder.private_ndarray("predicate", "i32", (1,))
        counter = builder.private_ndarray("counter", "i32", (1,))
        builder.dispatch(owner.reset, counter)
        condition, body = builder.create_sequential(), builder.create_sequential()
        body.dispatch(owner.advance, counter)
        for _ in range(62):
            condition.dispatch(owner.condition, pred, counter)
        builder.while_loop(condition, body, predicate=pred, counter=counter, max_iterations=64, masked_execution=True)
        graph = builder.compile()
        try:
            graph.run({})
            assert owner.checks.to_numpy().item() == 62 * 65
        finally:
            graph.close()


@pytest.mark.parametrize("plan_value", [False, True, "scalar"])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_while_private_arrays_are_prepared_per_invocation(tmp_path, monkeypatch, plan_value):
    scalar_controls, plan_value = plan_value == "scalar", plan_value is True
    source = PACKAGE_WHILE_SOURCE
    if scalar_controls:
        source = source.replace("ndim=1", "ndim=0").replace("[0]", "[None]").replace("(1,)", "()")
    if plan_value:
        source = source.replace("scope.value('limit', ti.i32)", "scope.value('limit', ti.i32, affects_plan=True)")
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert len(manifest["entries"]) == 4 and not manifest["entry_families"]  # three kernels plus fixture entry
    reference = package.Model(3, 5, 2)
    counter = ti.ndarray(ti.i32, shape=() if scalar_controls else (1,))
    reference.reset(counter)
    for _ in range(5):
        reference.advance(counter)
    np.testing.assert_array_equal(reference.values.to_numpy(), np.arange(1, 4) * 10)
    if plan_value:
        assert manifest["version"] == 33
        compiled = ti.aot.Component.from_owner(reference).compile_graph(reference.record, 5)
        assert compiled.contract["configuration"]["limit"]["selected"] == ["int", 5]
        assert all("limit" not in dict(entry["static"]) for entry in compiled.contract["entries"])
    probe = tmp_path / "consume_package_while.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import json
        import sys
        import numpy as np
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, Block())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            a, b = code.host.Model(3, 5, 2), code.host.Model(17, 2, -3)
            control, private_arrays = a.control_info()
            assert private_arrays
            assert control['scope'] == 'definition_package_flat_kernel_while'
            assert not control['nested_structured_control'] and control['max_structured_depth'] == 1
            device = control['device_control']
            assert device['logical_termination_exact'] == (sys.argv[2] == 'cuda')
            assert device['compound_structured_submit'] == (sys.argv[2] == 'cuda')
            assert device['compound_terminal_observation'] == (
                'submission_ticket' if sys.argv[2] == 'cuda' else 'unavailable')
            expected = 'cuda_conditional_while' if sys.argv[2] == 'cuda' else 'cpu_exact_while'
            assert runtime.execution_control_capabilities() == {
                expected, 'ordinary_parameters_f32', 'ordinary_parameters_f64',
            }
            assert control['device_control']['while'] == (sys.argv[2] == 'cuda')
            assert control['device_control']['per_iteration_host_observation'] == (sys.argv[2] != 'cuda')
            if sys.argv[2] != 'cuda':
                assert control['portable']['while'] == 'cpu_exact_host_loop'
            # Queries are cold Host decisions, never implicit replay work.
            def unexpected_query():
                raise AssertionError('control capability queried during recording/preparation/replay')
            runtime.execution_control_capabilities = unexpected_query
            ga, gb = a.graph(5), b.graph(9)
            document = json.loads(ga.plan.to_json())
            assert len(document['operations']) == 2
            assert document['operations'][1]['kind'] == 'while'
            assert 'lowering' not in document['operations'][1]  # exact native route
            assert len(document['resources']) == 2
            assert not ga.arguments and not gb.arguments
            pa, pb = ga.bind({}), gb.bind({})
            prepared_graph = ga
            try:
                ga.submit(pb)
            except ValueError as error:
                assert 'another recording' in str(error)
            else:
                raise AssertionError('foreign prepared Graph arguments accepted')
            a.limit, a.gain = 1, 7
            if sys.argv[3] == 'True':
                try:
                    ga.bind({})
                except ValueError as error:
                    assert 'Plan parameter' in str(error)
                else:
                    raise AssertionError('old plan accepted a changed iteration parameter')
                ga = a.graph(5)
                changing = code.graph_builder()
                a.record(changing, 5)
                a.limit = 3
                try:
                    changing.compile()
                except ValueError as error:
                    assert 'Plan parameter' in str(error)
                else:
                    raise AssertionError('changed recording published a plan')
                a.limit = 1
            with ga.bind({}) as fresh:
                fresh.run()
                np.testing.assert_array_equal(a.values.to_numpy(), np.arange(1, 4) * 7)
                pb.run()
                pa.run()
                np.testing.assert_array_equal(a.values.to_numpy(), np.arange(1, 4) * 10)
                np.testing.assert_array_equal(b.values.to_numpy(), np.arange(1, 18) * -6)
            with prepared_graph.submit(pa) as ticket:
                ticket.wait()
            pb.run()
            pa.close()
            pb.close()
            with a.graph(0).bind({}) as zero:
                zero.run()
                np.testing.assert_array_equal(a.values.to_numpy(), 0)
            # Reject unrelated recording scopes before adding a partial loop.
            root = code.graph_builder()
            other = code.graph_builder()
            pred = root.private_ndarray('predicate', 'i32', (1,))
            cnt = root.private_ndarray('counter', 'i32', (1,))
            condition, body = root.create_sequential(), root.create_sequential()
            condition.dispatch(a.condition, pred, cnt)
            body.dispatch(a.advance, cnt)
            invalid = [dict(condition=other, body=body, predicate=pred, max_iterations=1),
                       dict(condition=condition, body=body, predicate=pred, max_iterations=-1),
                       dict(condition=condition, body=body, predicate=cnt, counter=cnt, max_iterations=1)]
            for kwargs in invalid:
                try:
                    root.while_loop(**kwargs)
                except ValueError:
                    pass
                else:
                    raise AssertionError('invalid loop accepted')
                assert not root.operations
            try:
                body.private_ndarray('counter', 'i32', (1,))
            except ValueError:
                pass
            else:
                raise AssertionError('private scope collision accepted')
            with a.graph(5).submit({}) as ticket:
                ticket.wait()
            np.testing.assert_array_equal(a.values.to_numpy(), np.arange(1, 4) * 7)
            # Implicit replay reuses its private arrays, but the recorded reset
            # must still initialize the counter/predicate for each invocation.
            reusable = a.graph(5)
            reusable.run({})
            prepared = reusable._cached_call
            reusable.run({})
            assert reusable._cached_call is prepared
            np.testing.assert_array_equal(a.values.to_numpy(), np.arange(1, 4) * 7)
            if sys.argv[3] == 'True':
                a.limit = 2
                try:
                    reusable.run({})
                except ValueError as error:
                    assert 'Plan parameter' in str(error)
                else:
                    raise AssertionError('cached Graph accepted a changed plan')
                a.limit = 1
        try:
            Runtime.execution_control_capabilities(runtime)
        except RuntimeError:
            pass
        else:
            raise AssertionError('closed runtime accepted a capability query')
        print('PACKAGE_WHILE_OK')
    """).replace("(1,)", "()" if scalar_controls else "(1,)"),
        encoding="utf8",
    )
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        str(plan_value),
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PACKAGE_WHILE_OK" in result.stdout


@pytest.mark.parametrize("numpy_capture", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_reuses_tensor_captures_and_implicit_graph_bindings(tmp_path, monkeypatch, numpy_capture):
    import struct
    from unittest.mock import patch
    from taichi_forge_runtime.aot import _runtime, _plan

    package = _source_package(tmp_path, monkeypatch, """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        self.bias = ti.Vector([1.0, 2.0], ti.f32)
        self.offset = 0.0
        s = ti.experimental.ResourceScope(self)
        s.value('bias', ti.types.vector(2, ti.f32))
        s.value('offset', ti.f32)
        s.output = s.field(ti.f32, shape=s.dim('n'))
    @ti.kernel
    def step(self, gain: ti.f32):
        for i in range(self.n):
            self.output[i] = self.output[i] + gain + self.bias[0] + self.bias[1] + self.offset
    @ti.kernel
    def shift(self, delta: ti.types.vector(2, ti.f32)):
        for i in range(self.n):
            self.output[i] += self.bias[0] + delta[1]
    def graph(self):
        b = ti.graph.GraphBuilder()
        b.dispatch(self.step, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32), template_args={'self': self})
        return b.compile()
""")
    ti.aot.export_package(package, tmp_path / "sdk", arch=ti.cfg.arch,
                          artifact_format="bc-library" if ti.cfg.arch == ti.cuda else None)
    counts = dict(kernel=0, graph=0)
    kernel_prepare, graph_prepare = _runtime.BoundCall.prepare, _plan.ExecutionPlan.prepare
    def kernel(*args, **kwargs):
        counts['kernel'] += 1
        return kernel_prepare(*args, **kwargs)
    def graph(*args, **kwargs):
        counts['graph'] += 1
        return graph_prepare(*args, **kwargs)
    monkeypatch.setattr(_runtime.BoundCall, 'prepare', kernel)
    monkeypatch.setattr(_plan.ExecutionPlan, 'prepare', graph)
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7), code.host.Model(13)
        if numpy_capture:
            a.bias = np.array([1.0, 0.0, 2.0], np.float32)[::2]
        a.offset = np.float32(0.)
        b.offset = np.float32(0.)
        for _ in range(2):
            a.step(np.float32(1.0))
            b.step(2.0)
        initial = counts.copy()
        for _ in range(3):
            a.step(np.float32(1.0))
            b.step(2.0)
        assert counts == initial
        np.testing.assert_array_equal(a.output.to_numpy(), np.full(7, 20))
        np.testing.assert_array_equal(b.output.to_numpy(), np.full(13, 25))
        # Updating only an explicit value must observe the owner once. Reading
        # it again during the refresh could also evaluate a descriptor twice.
        (cached,) = a._forge_package_calls.values()
        with patch.object(cached.guard, "matches", wraps=cached.guard.matches) as observe, \
                patch.object(cached.call._entry, "bind", side_effect=AssertionError("rebound fixed resources")):
            a.step(-3.0)  # Cancel the two components of bias; preserve output.
            observe.assert_called_once_with(a)
        np.testing.assert_array_equal(a.output.to_numpy(), np.full(7, 20))
        a.bias[0] = 5.0  # Same object, different CPU value bytes.
        a.step(1.0)
        a.step(1.0)
        np.testing.assert_array_equal(a.output.to_numpy(), np.full(7, 36))
        ga, gb = a.graph(), b.graph()
        ga.run(dict(gain=1.0))
        gb.run(dict(gain=2.0))
        initial = counts.copy()
        original_wait = runtime.wait
        def no_wait():
            raise AssertionError('unchanged replay entered retirement')
        monkeypatch.setattr(runtime, 'wait', no_wait)
        for _ in range(3):
            ga.run(dict(gain=1.0))
            with gb.submit(dict(gain=2.0)) as ticket:
                ticket.wait()
        monkeypatch.setattr(runtime, 'wait', original_wait)
        assert counts == initial
        np.testing.assert_array_equal(a.output.to_numpy(), np.full(7, 68))
        np.testing.assert_array_equal(b.output.to_numpy(), np.full(13, 45))
        # Device contents are live, not part of the binding signature.
        a.output.from_numpy(np.full(7, 100, np.float32))
        ga.run(dict(gain=1.0))
        assert counts == initial
        np.testing.assert_array_equal(a.output.to_numpy(), np.full(7, 108))
        old = ga.bind(dict(gain=1.0))  # Explicit snapshots remain independent.
        a.bias[1] = 7.0
        ga.run(dict(gain=1.0))
        old.run()
        old.close()
        np.testing.assert_array_equal(a.output.to_numpy(), np.full(7, 129))
        current = ga._cached_call
        with pytest.raises(struct.error, match='float'):
            ga.run(dict(gain='invalid scalar'))
        assert ga._cached_call is current
        ga.run(dict(gain=1.0))
        assert ga._cached_call is current
        # Values may change repeatedly without retaining historical bindings.
        for gain in range(5):
            ga.run(dict(gain=float(gain)))
            runtime.wait()
            assert sum(kind == 'prepared' for kind, _ in runtime._resources) == 4
        np.testing.assert_array_equal(b.output.to_numpy(), np.full(13, 45))
        original = a.output
        original_values = original.to_numpy()
        replacement = code.host.Model(7)
        a.output = replacement.output
        ga.run(dict(gain=4.0))
        rebound = ga._cached_call
        ga.run(dict(gain=4.0))
        assert ga._cached_call is rebound
        np.testing.assert_array_equal(a.output.to_numpy(), np.full(7, 32))
        np.testing.assert_array_equal(original.to_numpy(), original_values)
        a.output.close()
        with pytest.raises(RuntimeError, match='closed|retired dependency'):
            ga.run(dict(gain=4.0))

        delta = [0., 0.]
        b.shift(delta)
        cached = b._forge_package_calls[type(b).shift]
        with patch.object(cached.call._entry, "bind", side_effect=AssertionError("rebound fixed resources")):
            for value in (1., 2.):
                delta[1] = value
                b.shift(delta)
        np.testing.assert_array_equal(b.output.to_numpy(), np.full(13, 51))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_graph_prepares_live_parameters_in_execution_domain(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, OWNER_GRAPH_SOURCE)
    reference = package.Model(7, 2.0)
    reference.graph().run(dict(increment=3, extra=ti.Vector([0.0, 0.0])))
    expected = reference.values.to_numpy()
    manifest = ti.aot.export_package(package, tmp_path / "sdk", artifact_format="bc-library")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        first, peer = code.host.Model(7, 2.0), code.host.Model(19, -1.0)
        graph, other = first.graph(), peer.graph()
        args = dict(increment=3, extra=(0.0, 0.0))
        with runtime.execution_domain(capacity=2) as domain:
            with graph.prepare(args, execution_domain=domain, mutable_parameters=("increment",)) as call, \
                    other.prepare(args, execution_domain=domain, mutable_parameters=("increment",)) as second:
                call.initialize()
                second.initialize()
                first.gain = 11.0  # Preparation retains the original capture snapshot.
                for increment in (3, -4, 9):
                    with second.submit(values=dict(increment=increment)) as ticket:
                        ticket.wait()
                    with call.submit(values=dict(increment=increment)) as ticket:
                        ticket.wait()
                    np.testing.assert_array_equal(first.values.to_numpy(), expected + 2 * (increment - 3))
                    np.testing.assert_array_equal(peer.values.to_numpy(), 1 - increment - 2 * np.arange(19))
                with pytest.raises(ValueError, match="exactly"):
                    call.submit(values={})
            with pytest.raises(ValueError, match="explicit Graph arguments"):
                graph.prepare(args, execution_domain=domain, mutable_parameters=(next(iter(graph.captures)),))
            with pytest.raises(ValueError, match="scalar"):
                graph.prepare(args, execution_domain=domain, mutable_parameters=("extra",))
        with graph.prepare(args, mutable_parameters=("increment",)) as ordinary:
            with ordinary.submit(values=dict(increment=5)) as ticket:
                ticket.wait()
            np.testing.assert_array_equal(first.values.to_numpy(), 22 * np.arange(7) + 68)
        # Ordinary immutable binding remains valid after the domain retires.
        with graph.bind(args) as frozen:
            frozen.run()
            np.testing.assert_array_equal(first.values.to_numpy(), 22 * np.arange(7) + 46)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_package_vulkan_graph_updates_queued_integer_arguments(tmp_path, monkeypatch):
    _check_graph_live_integer_arguments(tmp_path, monkeypatch)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_cpu_graph_reuses_live_integer_arguments(tmp_path, monkeypatch):
    _check_graph_live_integer_arguments(tmp_path, monkeypatch)


def _check_graph_live_integer_arguments(tmp_path, monkeypatch):
    from contextlib import closing

    source = """
import taichi_forge as ti
@ti.kernel
def write(slot: ti.i32, epoch: ti.i64, out: ti.types.ndarray(dtype=ti.i64, ndim=1)):
    out[slot] = epoch

@ti.kernel
def mark_end(out: ti.types.ndarray(dtype=ti.i64, ndim=1), count: ti.i32, epoch: ti.i64):
    for i in range(count):
        if i == count - 1:
            out[5 + i] = epoch

def graph():
    builder = ti.graph.GraphBuilder()
    out = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "out", ti.i64, ndim=1)
    epoch = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "epoch", ti.i64)
    builder.dispatch(write, ti.graph.Arg(ti.graph.ArgKind.SCALAR, "slot", ti.i32), epoch, out)
    builder.dispatch(mark_end, out, ti.graph.Arg(ti.graph.ArgKind.SCALAR, "count", ti.i32), epoch)
    return builder.compile()
"""
    source_package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import graph, write, mark_end\n")
    vulkan = ti.cfg.arch == ti.vulkan
    ti.aot.export_package(source_package, tmp_path / "sdk", caps=["spirv_has_int64"] if vulkan else [])
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", 0)) if vulkan else 0
    with Runtime(ti.cfg.arch.name, device_index=device) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        graph = code.host.graph()
        first, second = (runtime.ndarray("i64", (1030,)) for _ in range(2))
        counts = []
        prepare = graph.prepare

        def count_prepare(*args, **kwargs):
            counts.append(tuple(kwargs.get("mutable_parameters", ())))
            return prepare(*args, **kwargs)

        monkeypatch.setattr(graph, "prepare", count_prepare)
        epochs = [7, 2**40 + 1, -2**39, 0, -1]
        extents = [1, 7, 1025, 0, 3]
        for i, (epoch, count) in enumerate(zip(epochs, extents)):
            graph.run(dict(out=first, slot=i, epoch=epoch, count=count))
        # Tickets and fire-and-forget launches share the same ordered queue.
        with graph.submit(dict(out=first, slot=3, epoch=19, count=0)) as ticket:
            ticket.wait()
        epochs[3] = 19
        assert len(counts) == 2 and counts[0] == () and set(counts[1]) == {"slot", "epoch", "count"}
        with pytest.raises(ValueError, match="outside"):
            graph.run(dict(out=first, slot=0, epoch=2**63, count=0))
        second.from_numpy(np.zeros(1030, dtype=np.int64))
        graph.run(dict(out=second, slot=1, epoch=-(2**50), count=0))
        assert len(counts) == 3
        output = first.to_numpy()
        np.testing.assert_array_equal(output[:5], epochs)
        for i in (0, 1, 2, 4):
            assert output[4 + extents[i]] == epochs[i]
        np.testing.assert_array_equal(second.to_numpy()[:5], [0, -(2**50), 0, 0, 0])

        with graph.bind(dict(out=second, slot=0, epoch=-9, count=1)) as frozen:
            graph.run(dict(out=second, slot=0, epoch=12, count=1))
            frozen.run()
            assert second.to_numpy()[0] == -9

        if not vulkan:
            graph = code.host.graph()
            args = dict(out=second, slot=0, epoch=1, count=1)
            graph.run(args)
            graph.run(dict(args, epoch=2))
            assert graph._live_parameters == ("epoch",)
            graph.run(dict(args, epoch=3, count=2))
            frame, = graph._parameter_frames
            graph.run(dict(args, epoch=4, count=3))
            assert graph._parameter_frames == [frame]
            np.testing.assert_array_equal(second.to_numpy()[5:8], [2, 3, 4])

    if not vulkan:
        return
    # Inspect the shared Vulkan queue before any readback can flush it.
    program = ti.lang.impl.get_runtime().prog
    queue_stats = program._debug_vulkan_queue_submission_stats
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / "sdk") as code:
        graph = code.host.graph()
        with closing(runtime.ndarray("i64", (8,))) as out:
            args = dict(out=out, slot=0, epoch=0, count=0)
            graph.run(args)
            graph.run(dict(args, epoch=1))
            runtime.wait()
            before = queue_stats()["queue_submit_calls"]
            graph.run(dict(args, epoch=2))
            assert queue_stats()["queue_submit_calls"] == before + 1
            transaction = program._begin_runtime_submission_transaction(False)
            try:
                batched = queue_stats()["queue_submit_calls"]
                graph.run(dict(args, slot=1, epoch=3))
                graph.run(dict(args, slot=2, epoch=4))
                inside = queue_stats()["queue_submit_calls"]
            finally:
                completion = transaction._finish()
            assert inside == batched
            assert queue_stats()["queue_submit_calls"] == batched + 1
            completion.wait()
            np.testing.assert_array_equal(out.to_numpy()[:3], [2, 3, 4])


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_graph_reuses_live_parameter_lanes(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, OWNER_GRAPH_SOURCE)
    manifest = ti.aot.export_package(package, tmp_path / "sdk", artifact_format="bc-library")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        first, peer = code.host.Model(7, 2.0), code.host.Model(19, -1.0)
        graph, other = first.graph(2), peer.graph(2)
        args = dict(increment=3, extra=(0.0, 0.0))
        with graph.bind(args) as frozen:
            frames = None
            for increment in (3, -4, 9, 13, -7):
                # Discarding a ticket must not permit unsafe native frame reuse.
                graph.submit(dict(args, increment=increment)).close()
                other.submit(dict(args, increment=increment)).close()
                if frames is None:
                    frames = tuple(graph._parameter_frames)
                assert tuple(graph._parameter_frames) == frames
            runtime.wait()
            np.testing.assert_array_equal(first.values.to_numpy(), 4 * np.arange(7) - 10)
            np.testing.assert_array_equal(peer.values.to_numpy(), 8 - 2 * np.arange(19))
            # Compound inputs still have their immutable ABI snapshot; changing
            # one rebinds the pair, without changing the explicit old binding.
            graph.run(dict(increment=4, extra=(0.0, 6.0)))
            assert tuple(graph._parameter_frames) != frames
            np.testing.assert_array_equal(first.values.to_numpy(), 4 * np.arange(7) + 24)
            first.gain = 5.0
            graph.run(dict(increment=4, extra=(0.0, 0.0)))
            np.testing.assert_array_equal(first.values.to_numpy(), 10 * np.arange(7) + 27)
            frozen.run()
            np.testing.assert_array_equal(first.values.to_numpy(), 4 * np.arange(7) + 10)
        with pytest.raises(ValueError, match="exactly"):
            graph.submit(dict(increment=4))


@pytest.mark.parametrize("static_first", [False, True])
def test_graph_captures_keep_entry_specific_prepare_domains(static_first):
    import itertools
    from types import SimpleNamespace

    from taichi_forge_runtime.aot._package_graph import _Bindings
    from taichi_forge_runtime.aot._package_values import capture_value

    bindings = _Bindings(SimpleNamespace(_graph_ids=itertools.count()))
    owner = SimpleNamespace(enabled=True)
    live = dict(name="enabled", kind="value", dtype="i32")
    fixed = dict(live, prepare_static=[["bool", False], ["bool", True]])
    order = (fixed, live) if static_first else (live, fixed)
    first, second = (bindings.capture(owner, spec)[0] for spec in order)
    assert first != second
    assert [bindings.capture(owner, spec)[0] for spec in order] == [first, second]
    owner.enabled = 2
    assert capture_value(*bindings.capture(owner, live)[1]) == 2
    with pytest.raises(ValueError, match="outside its declared package domain"):
        capture_value(*bindings.capture(owner, fixed)[1])
    with pytest.raises(ValueError, match="incompatible Graph uses"):
        bindings.capture(owner, dict(live, dtype="f32"))


def test_graph_keeps_conditional_statics_local_to_the_entry():
    import itertools
    from types import SimpleNamespace

    from taichi_forge_runtime.aot._package_graph import _Bindings
    from taichi_forge_runtime.aot._package_values import capture_value, check_prepare_guards

    bindings = _Bindings(SimpleNamespace(_graph_ids=itertools.count()))
    owner = SimpleNamespace(mode=0)
    selector = dict(name="mode", kind="value", dtype="i32", prepare_static=[["int", 0], ["int", 1]])
    leaf = dict(selector, name="leaf")
    enabled = dict(leaf, prepare_when=[["mode", True, 1]])
    disabled = dict(leaf, prepare_when=[["mode", False, 1]])
    check_prepare_guards([selector, enabled], 107)
    for version, specs in [(106, [selector, enabled]), (107, [enabled]),
                           (107, [selector, dict(enabled, prepare_when=[["mode", 1, 1]])])]:
        with pytest.raises(ValueError, match="prepared static guard"):
            check_prepare_guards(specs, version)
    names = [bindings.capture(owner, spec)[0] for spec in (enabled, disabled, leaf)]
    assert len(set(names)) == 3
    assert capture_value(owner, enabled) == 0
    with pytest.raises(AttributeError, match="leaf"):
        capture_value(owner, disabled)
    owner.mode, owner.leaf = 1, 1
    assert capture_value(owner, enabled) == 1
    assert capture_value(owner, disabled) == 0


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_graph_captures_are_instance_snapshots_without_new_code(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, OWNER_GRAPH_SOURCE)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 9
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert [item["operation"] for item in manifest["producer_only"]] == ["aot.Component"]
    reference = package.Model(7, 2.0)
    reference.reset()
    for increment in (1, 3):
        reference.step(increment, ti.Vector([0.0, 0.0]))
    np.testing.assert_array_equal(reference.values.to_numpy(), np.arange(7) * 4 + 10)
    probe = tmp_path / "consume_owner_graph.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import hashlib
        import sys
        from pathlib import Path
        import numpy as np
        class NoFrontend(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoFrontend())
        from taichi_forge_runtime.aot import Runtime, load_package
        root = Path(sys.argv[1])
        before = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, root) as code:
            a, b = code.host.Model(7, 2.0), code.host.Model(19, -1.0)
            ga, gb = a.graph(), b.graph()
            assert len(ga.plan.argument_names) > len(ga.arguments)  # private captures, not public arguments
            assert ga.arguments.keys() == {'increment', 'extra'}
            pa = ga.bind(dict(increment=3, extra=(0.0, 0.0)))
            pb = gb.bind(dict(increment=5, extra=(0.0, 0.0)))
            a.gain = 9.0
            a.bias.x = 7.0
            pb.run()
            pa.run()
            pb.run()
            a.wait()
            np.testing.assert_array_equal(np.frombuffer(a.values.read(), np.float32), np.arange(7) * 4 + 10)
            np.testing.assert_array_equal(np.frombuffer(b.values.read(), np.float32), np.arange(19) * -2 - 4)
            with ga.bind(dict(increment=3, extra=(0.0, 0.0))) as fresh:
                fresh.run()
            np.testing.assert_array_equal(np.frombuffer(a.values.read(), np.float32), np.arange(7) * 18 + 50)
            pa.run()  # the earlier snapshot remains independent
            np.testing.assert_array_equal(np.frombuffer(a.values.read(), np.float32), np.arange(7) * 4 + 10)
            pa.close()
            pb.close()
            # Transfers use the native member view, including strided Host input.
            source = np.arange(14, dtype=np.float64)[::2]
            a.values.from_numpy(source)
            copy = a.values.to_numpy()
            np.testing.assert_array_equal(copy, source)
            copy[:] = -1
            np.testing.assert_array_equal(a.values.to_numpy(), source)
            try:
                a.values.from_numpy(np.zeros((7, 1), np.float32))
            except ValueError as error:
                assert 'shape' in str(error)
            else:
                raise AssertionError('Wrong transfer shape accepted')
            try:
                a.compile_component()
            except RuntimeError as error:
                assert 'producer-only' in str(error)
            else:
                raise AssertionError('Installed package attempted producer compilation')
            builder = code.host.model.ti.graph.GraphBuilder()
            builder.private_scalar('one', 'i32', 1)
            try:
                builder.private_scalar('one', 'i32', 2)
            except ValueError:
                pass
            else:
                raise AssertionError('Repeated private scalar accepted')
            with load_package(runtime, root) as other:
                foreign = other.host.Model(3, 1.0)
                try:
                    builder.dispatch(foreign.reset)
                except ValueError as error:
                    assert 'same loaded package' in str(error)
                else:
                    raise AssertionError('Foreign code owner accepted')
        after = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
        assert before == after
        print('OWNER_GRAPH_SOURCE_FREE_OK')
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
    assert "OWNER_GRAPH_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize("spelling", ["regular", "legacy", "import_alias"])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_graph_retains_fixed_dense_arrays_and_live_inputs(tmp_path, monkeypatch, spelling):
    source = '''
import taichi_forge as ti
@ti.kernel
def copy(count: ti.i32, gain: ti.f32,
         source: ti.types.ndarray(dtype=ti.types.vector(3, ti.f32), ndim=2),
         target: ti.types.ndarray(dtype=ti.types.vector(3, ti.f32), ndim=2),
         epoch: ti.types.ndarray(dtype=ti.i64, ndim=0)):
    for i in range(count):
        target[1, i] = source[0, i] * gain
    epoch[None] += 1
class Model:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.source = scope.vector_field(3, ti.f32, shape=(2, scope.dim('n')))
        scope.target = scope.vector_field(3, ti.f32, shape=(2, scope.dim('n')))
        scope.epoch = scope.field(ti.i64, shape=())
    def graph(self):
        graph = ti.graph.GraphBuilder()
        graph.dispatch(copy, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'count', ti.i32),
                       ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32),
                       ti.experimental.ndarray_view(self.source),
                       ti.experimental.ndarray_view(self.target),
                       ti.experimental.ndarray_view(self.epoch))
        return graph.compile()
'''
    if spelling == "regular":
        source = source.replace("ti.experimental.", "ti.")
    elif spelling == "import_alias":
        source = "from taichi_forge import ResourceScope as Scope, ndarray_view as view\n" + source
        source = source.replace("ti.experimental.ResourceScope", "Scope").replace("ti.experimental.ndarray_view", "view")
    package = _source_package(tmp_path, monkeypatch, source)
    initial = np.arange(42, dtype=np.float32).reshape(2, 7, 3)
    reference = package.Model(7)
    reference.source.from_numpy(initial)
    graph = reference.graph()
    graph.run({'count': 7, 'gain': 2.0})
    expected = reference.target.to_numpy()
    np.testing.assert_array_equal(expected[1], initial[0] * 2)
    assert reference.epoch[None] == 1
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        first, second = code.host.Model(7), code.host.Model(11)
        first.source.from_numpy(initial)
        first_graph = first.graph()
        # Construction-time resource bindings are independent of live values.
        first_graph.run({'count': 7, 'gain': 2.0})
        np.testing.assert_array_equal(first.target.to_numpy(), expected)
        first.source.from_numpy(initial + 5)
        first_graph.run({'count': 4, 'gain': -3.0})
        updated = first.target.to_numpy()
        np.testing.assert_array_equal(updated[1, :4], (initial[0, :4] + 5) * -3)
        np.testing.assert_array_equal(updated[1, 4:], expected[1, 4:])
        assert first.epoch[None] == 2
        second.source.fill(4)
        second.graph().run({'count': 11, 'gain': 5.0})
        np.testing.assert_array_equal(second.target.to_numpy()[1], 20)
        np.testing.assert_array_equal(first.target.to_numpy(), updated)
        old_target = first.target
        first.target = second.target
        first_graph.run({'count': 7, 'gain': 1.0})
        # A recorded Graph keeps the old target even after the owner rebinds.
        np.testing.assert_array_equal(old_target.to_numpy()[1], initial[0] + 5)
        np.testing.assert_array_equal(second.target.to_numpy()[1], 20)
        assert first.epoch[None] == 3
        first.source = runtime.ndarray('i32', (2, 7), element_shape=(3,))
        with pytest.raises(ValueError, match='fixed array differs'):
            first.graph()


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_graph_shares_jit_pacer_and_completion_sets(tmp_path, monkeypatch):
    from taichi_forge.graph._execution._submission import _new_submission_lane
    from taichi_forge.lang import impl
    from taichi_forge.lang.exception import TaichiRuntimeError
    from taichi_forge_runtime.aot import CompletionSet

    package = _source_package(tmp_path, monkeypatch, '''
import taichi_forge as ti
@ti.kernel
def add(value: ti.i32, out: ti.types.ndarray(dtype=ti.i32, ndim=1)):
    out[0] += value
class Model:
    def __init__(self):
        self.out = ti.ndarray(ti.i32, shape=1)
    def graph(self):
        graph = ti.graph.GraphBuilder()
        graph.dispatch(add, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'value', ti.i32), self.out)
        return graph.compile()
''')
    model = package.Model()
    model.out.fill(0)
    jit_graph = model.graph()
    ti.aot.export_package(package, tmp_path / 'sdk')
    pacer = ti.graph.SubmissionPacer(1)
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        # Retained Host scheduling must use the same pacer as source callers.
        assert code.host.model.ti.graph.SubmissionPacer is ti.graph.SubmissionPacer
        assert code.host.model.ti.graph.SubmissionTicket is ti.graph.SubmissionTicket
        assert code.host.model.ti.graph.CompletionSet is CompletionSet
        aot = code.host.Model()
        aot.out.fill(0)
        graph = aot.graph()
        first = jit_graph.submit({'value': 3}, pacer=pacer, lane='jit')
        first.wait()
        ticket = graph.submit({'value': 5}, pacer=pacer, lane='aot')
        with CompletionSet([ticket]) as completions:
            result = completions.wait(timeout=5)
            assert result.status == 'ready' and result.index == 0
        # Borrowing a native prefix must not close the original ticket.
        assert ticket.done()
        ticket.wait()
        assert aot.out.to_numpy()[0] == 5
        assert model.out.to_numpy()[0] == 3
        stats = pacer.statistics()
        assert stats['completed'] == 2 and stats['in_flight'] == 0
        assert stats['lanes']['aot']['completed'] == 1
        # Reserve the only launch turn: rejection must precede even argument
        # preparation, and must not enqueue any extra numerical work.
        held = pacer._reserve(impl.get_runtime(), _new_submission_lane('test'),
                              lane='held', on_saturation='raise')
        try:
            with pytest.raises(TaichiRuntimeError, match='saturated'):
                graph.submit({'value': 100}, pacer=pacer, lane='aot', on_saturation='raise')
        finally:
            held._cancel()
        assert aot.out.to_numpy()[0] == 5
        with pytest.raises(ValueError, match='exactly'):
            graph.submit({}, pacer=pacer)
        assert pacer.statistics()['in_flight'] == 0
        # The pacer retains the exact native ticket if the caller drops it.
        graph.submit({'value': 7}, pacer=pacer, lane='aot')
        graph.submit({'value': 11}, pacer=pacer, lane='aot').wait()
        assert aot.out.to_numpy()[0] == 23
    with Runtime(str(ti.lang.impl.current_cfg().arch).split('.')[-1]) as runtime:
        with load_package(runtime, tmp_path / 'sdk') as code:
            assert not hasattr(code.host.model.ti.graph, 'SubmissionPacer')
            with pytest.raises(TaichiRuntimeError, match='borrow the current'):
                code.host.Model().graph().submit({'value': 1}, pacer=pacer)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_ordered_replay_freezes_captures_without_owner_scans(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot._package_calls import OwnerGuard

    package = _source_package(tmp_path, monkeypatch, OWNER_GRAPH_SOURCE)
    args = dict(increment=3, extra=(0.0, 0.0))
    original = package.Model(7, 2.0)
    ordinary = original.graph()
    original.gain = 11.0
    ordinary.run(dict(increment=3, extra=ti.Vector([0.0, 0.0])))
    expected = original.values.to_numpy()
    ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library')
    with Runtime('cuda') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        model = code.host.Model(7, 2.0)
        graph = model.graph()
        assert graph._prepare_ordered_replay(args)
        model.gain = 11.0
        original_storage = model.values
        replacement = code.host.Model(7, -1.0)
        replacement.values.fill(-9)
        model.values = replacement.values
        with monkeypatch.context() as stable:
            def unexpected_guard(*args, **kwargs):
                raise AssertionError('qualified capture snapshots must not scan owners')
            stable.setattr(OwnerGuard, 'matches', unexpected_guard)
            stable.setattr(OwnerGuard, 'for_graph', unexpected_guard)
            graph.submit(args).wait()
            np.testing.assert_array_equal(original_storage.to_numpy(), expected)
            np.testing.assert_array_equal(model.values.to_numpy(), np.full(7, -9))
            # Changed explicit arguments enter ordinary admission/preparation
            # and capture the current owner, without reinstating hot guards.
            graph.submit(dict(args, increment=4)).wait()
            np.testing.assert_array_equal(model.values.to_numpy(), 22 * np.arange(7) + 57)
            graph.submit(dict(args, increment=4)).wait()
            np.testing.assert_array_equal(model.values.to_numpy(), 22 * np.arange(7) + 57)
            model.values.close()
            with pytest.raises(RuntimeError, match='closed|retired dependency'):
                graph.submit(dict(args, increment=4))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_ordered_replay_keeps_immutable_frames_and_queue_snapshots(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, '''
import taichi_forge as ti
@ti.kernel
def add(out: ti.types.ndarray(dtype=ti.i32, ndim=1), delta: ti.i32):
    out[0] += delta
@ti.kernel
def save(out: ti.types.ndarray(dtype=ti.i32, ndim=1), history: ti.types.ndarray(dtype=ti.i32, ndim=1), index: ti.i32):
    history[index] = out[0]
class Model:
    def __init__(self):
        self.out = ti.ndarray(ti.i32, shape=1)
        self.history = ti.ndarray(ti.i32, shape=8)
    def step(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(add, self.out, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'delta', ti.i32))
        return builder.compile()
    def snapshot(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(save, self.out, self.history, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'index', ti.i32))
        return builder.compile()
''')
    original = package.Model()
    original.out.fill(0)
    step = original.step()
    for index in range(8):
        step.run({'delta': 3})
        original.snapshot().run({'index': index})
    expected = original.history.to_numpy()
    ti.aot.export_package(package, tmp_path / 'sdk')
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        model = code.host.Model()
        model.out.fill(0)
        graph = model.step()
        assert graph._prepare_ordered_replay({'delta': 3})
        snapshots = [model.snapshot().bind({'index': index}) for index in range(8)]
        cached = graph._cached_call
        with monkeypatch.context() as stable:
            def unexpected_bind(*args, **kwargs):
                raise AssertionError('stable ordered replay must not prepare again')
            stable.setattr(graph, 'bind', unexpected_bind)
            tickets = []
            for snapshot in snapshots:
                tickets.append(graph.submit({'delta': 3}))
                tickets.append(snapshot.submit())
            # One terminal queue prefix proves every preceding step and copy.
            tickets[-1].wait()
        assert graph._cached_call is cached
        assert all(ticket.done() for ticket in tickets)
        np.testing.assert_array_equal(model.history.to_numpy(), expected)
        # A changed live value may rebind without turning it into a code fact.
        graph.submit({'delta': 5}).wait()
        assert model.out.to_numpy()[0] == 29
        foreign = graph.bind({'delta': 17})
        with pytest.raises(ValueError, match='qualified binding'):
            graph.submit(foreign)
        foreign.close()
        for ticket in tickets:
            ticket.close()
        for snapshot in snapshots:
            snapshot.close()


@pytest.mark.parametrize("constructor", ["view", "ti.ndarray_view", "ti.ResourceScope", "ti.experimental.ResourceScope"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_resource_constructor_cannot_escape_to_host(tmp_path, monkeypatch, constructor):
    source = """
from taichi_forge import ndarray_view as view
import taichi_forge as ti

@ti.kernel
def add(x: ti.i32) -> ti.i32:
    return x + 1

def factory():
    return view
"""
    source = source.replace("return view", "return " + constructor)
    package = _source_package(tmp_path, monkeypatch, source, initializer="from .model import factory\n")
    with pytest.raises(ti.aot.PackageExportError, match="Resource constructors must be called directly"):
        ti.aot.export_package(package, tmp_path / "sdk")
