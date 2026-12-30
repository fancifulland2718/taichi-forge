"""CUDA JIT registration is a compile cost, independent of argument binding."""

import pytest

import taichi_forge as ti
from taichi_forge.lang import impl
from tests import test_utils


def registered():
    return impl.get_runtime().prog._debug_kernel_lifecycle_stats()["registered_executables"]


def handles(node):
    snapshot = impl.get_runtime().prog._graph_gpu_semantics_snapshot(node.compiled_graph)
    return [(s["regular_handle_registered"], s["graph_masked_handle_registered"]) for s in snapshot["segments"]]


S = ti.types.ndarray(ti.i32, ndim=0)


@ti.kernel
def add(x: S, delta: ti.template()):
    x[None] += delta


@ti.kernel
def select(value: ti.i32, flag: S):
    flag[None] = value


def port(name):
    return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_compile_shares_registration_without_running_or_binding():
    a, b = ti.ndarray(ti.i32, ()), ti.ndarray(ti.i32, ())
    a.fill(4)
    b.fill(17)
    before = registered()
    builder = ti.graph.GraphBuilder()
    builder.dispatch(add, port("x"), template_args=dict(delta=3))
    frozen = builder.freeze()
    assert registered() == before
    first = frozen.compile()
    assert registered() == before + 1
    second = frozen.compile()
    first.close()
    bound = second.bind(dict(x=a))
    assert (a[None], b[None]) == (4, 17)
    second.submit(bound).wait()
    second.run(dict(x=b))
    assert (a[None], b[None]) == (7, 20)
    assert registered() == before + 1
    second.close()


@pytest.mark.parametrize("masked", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_compile_prepares_all_runtime_cases_and_only_the_selected_abi(monkeypatch, masked):
    from taichi_forge.graph._graph import _cuda_structured_control_routes

    route = "cuda_masked_bounded_graph" if masked else "cuda_conditional_graph"
    if route not in _cuda_structured_control_routes():
        pytest.skip("requires the selected CUDA control route")
    monkeypatch.setenv("TI_GRAPH_CUDA_FORCE_MASKED_CONTROL", str(int(masked)))
    builder = ti.graph.GraphBuilder()
    value = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "value", ti.i32)
    flag, output = port("flag"), port("output")
    condition = builder.create_sequential()
    condition.dispatch(select, value, flag)
    arms = [builder.create_sequential() for _ in range(3)]
    for arm, delta in zip(arms, (1, 2, 4)):
        arm.dispatch(add, output, template_args=dict(delta=delta))
    builder.switch(
        condition, arms[:2], selector=flag, default_region=arms[2],
        control_inputs=(value,), lowering_mode="native_required",
    )
    graph = builder.compile()
    switch = graph._spec.nodes[0]
    assert handles(switch._condition) == [(True, False)]
    assert handles(switch._native_branches) == [(not masked, masked)] * 3
    args = dict(flag=ti.ndarray(ti.i32, ()), output=ti.ndarray(ti.i32, ()))
    args["output"].fill(0)
    before = registered()
    for value, total in ((0, 1), (5, 5), (1, 7)):
        graph.run(dict(args, value=value))
        assert args["output"][None] == total
        assert registered() == before
        assert handles(switch._native_branches) == [(not masked, masked)] * 3
    graph.close()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_zero_budget_prepares_only_initial_condition():
    builder = ti.graph.GraphBuilder()
    value = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "value", ti.i32)
    flag = port("flag")
    condition, body = builder.create_sequential(), builder.create_sequential()
    condition.dispatch(select, value, flag)
    body.dispatch(add, flag, template_args=dict(delta=1))
    builder.while_loop(
        condition, body, predicate=flag, control_inputs=(value,),
        max_iterations=0,
    )
    before = registered()
    graph = builder.compile()
    assert registered() == before + 1
    args = dict(flag=ti.ndarray(ti.i32, ()), value=1)
    graph.run(args)
    assert args["flag"][None] == 1
    graph.close()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_retained_operator_waits_for_outer_compile():
    values, indices, output = (ti.ndarray(ti.i32, 4) for _ in range(3))
    source, index, result = (ti.DeviceExtent(4) for _ in range(3))
    status = ti.ndarray(ti.i32, 1)
    values.fill(11)
    indices.fill(0)
    output.fill(5)
    for extent in (source, index):
        extent.state.fill(0)
        extent.state[0] = 4
    before = registered()
    builder = ti.graph.GraphBuilder()
    builder.device_gather(values, indices, output, result, status, source_extent=source, index_extent=index)
    frozen = builder.freeze()
    assert registered() == before
    graph = frozen.compile()
    ready = registered()
    assert ready > before and output[0] == 5
    graph.submit(graph.bind({})).wait()
    assert status[0] == 0 and output[0] == 11
    assert registered() == ready
    graph.close()
