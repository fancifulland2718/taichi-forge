"""Early exit for an already guarded iteration, with an exact logical budget."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime
from tests import test_utils


@pytest.mark.parametrize("budget,batch", [(11, 4), (96, 8)])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=False, offline_cache=False)
def test_guarded_convergence(tmp_path, budget, batch):
    chunked = ti.cfg.arch == ti.vulkan and budget == 96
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
                       carried_state=(values, state), max_iterations=(budget + batch - 1) // batch,
                       chunk_size=2 if chunked else None)
    graph = builder.compile()
    n = 257

    def exercise(args, write, run):
        for peak in (0, 1, batch, 2 * batch, 2 * batch + 1, budget, budget + 3, 0):
            start = np.arange(n, dtype=np.int32) % (peak + 1)
            write(args["values"], start)
            write(args["state"], np.array([0, np.count_nonzero(start)], np.int32))
            region = run()
            if region is not None:
                assert region.logical_iterations == (min(peak, budget) + batch - 1) // batch
                assert region.encoded_iterations == budget // batch
                assert region.terminal_predicate == int(peak > budget)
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
            elif chunked:
                ticket = graph.submit(bound, observations=False, telemetry="summary")
                ticket.wait()
                region, = ticket.telemetry().regions
                return region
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


@test_utils.test(arch=ti.vulkan, debug=False, offline_cache=False)
def test_compound_replay_saturation_submits_pending_prefix():
    caps = ti.graph.structured_control_capabilities()["device_control"]
    if not caps["compound_structured_submit"]:
        pytest.skip(caps["structured_submit_reason"])

    # Six chunks per submission compete for eight slots. With several
    # outstanding submissions, the next slot may belong to the open batch.
    # Bound the child process so a pending-fence wait cannot hang pytest.
    bench = Path(__file__).resolve().parents[3] / "benchmarks" / "graph_projected_terminal_bench.py"
    result = subprocess.run(
        [sys.executable, str(bench), "--arch", "vulkan", "--schedule", "mixed",
         "--budget", "97", "--group-size", "8", "--chunk-size", "2", "--samples", "32", "--rounds", "4"],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(next(line for line in result.stdout.splitlines() if line.startswith('{"config":')))
    assert report["exact"] == 129 and report["display"] == 32
    assert report["reads"] == 0
    assert report["telemetry"] and all(encoded == 12 for _, encoded in report["telemetry"])
