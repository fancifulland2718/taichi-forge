"""Early exit for an already guarded iteration, with an exact logical budget."""

import numpy as np
import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=False, offline_cache=False)
def test_guarded_convergence(tmp_path):
    budget, batch = 11, 4
    vector = ti.types.ndarray(ti.i32, 1)

    @ti.kernel
    def condition(state: vector, predicate: ti.types.ndarray(ti.i32, 0)):
        predicate[None] = ti.cast(state[1] > 0, ti.i32)

    @ti.kernel
    def advance(values: vector, state: vector):
        # Every inner update still honors convergence and the original cap.
        active = state[1] > 0 and state[0] < budget
        remaining = 0
        for i in values:
            if active:
                values[i] = ti.max(values[i] - 1, 0)
                remaining += ti.cast(values[i] > 0, ti.i32)
        if active:
            state[0] += 1
            state[1] = remaining

    builder = ti.graph.GraphBuilder()
    values = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "values", ti.i32, ndim=1)
    state = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "state", ti.i32, ndim=1)
    predicate = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "predicate", ti.i32, ndim=0)
    check, body = builder.create_sequential(), builder.create_sequential()
    check.dispatch(condition, state, predicate)
    for _ in range(batch):
        body.dispatch(advance, values, state)
    builder.while_loop(check, body, predicate=predicate, control_inputs=(state,),
                       carried_state=(values, state), max_iterations=(budget + batch - 1) // batch)
    graph = builder.compile()
    n = 257

    def exercise(args, write, run):
        for peak in (0, 1, 4, 9, budget, budget + 3, 0):
            start = np.arange(n, dtype=np.int32) % (peak + 1)
            write(args["values"], start)
            write(args["state"], np.array([0, np.count_nonzero(start)], np.int32))
            run()
            expected = np.maximum(start - budget, 0)
            np.testing.assert_array_equal(args["values"].to_numpy(), expected)
            np.testing.assert_array_equal(args["state"].to_numpy(), [min(peak, budget), np.count_nonzero(expected)])
            assert args["predicate"].to_numpy().item() == int(peak > budget)

    shapes = dict(values=n, state=2, predicate=())
    args = {key: ti.ndarray(ti.i32, size) for key, size in shapes.items()}
    try:
        bound = graph.bind(args)
        native = ti.graph.structured_control_capabilities()["device_control"]["while"]

        def execute():
            if not native:
                graph.run(bound)
            else:
                graph.submit(bound, observations=False).wait()

        exercise(args, lambda a, x: a.from_numpy(x), execute)
        module = ti.aot.Module()
        module.add_execution_plan("solve", graph)
        module.save(str(tmp_path))
    finally:
        graph.close()

    with Runtime(str(ti.cfg.arch).split(".")[-1]) as runtime:
        loaded = runtime.load_module(tmp_path)
        args = {key: runtime.ndarray("i32", size) for key, size in shapes.items()}
        with loaded.execution_plan("solve").prepare(loaded, args) as plan:

            def replay():
                plan.run()
                runtime.wait()

            exercise(args, lambda a, x: a.write(x.tobytes()), replay)
