"""Rejected trials restore all rows before another trial or exact observation."""

import numpy as np

import taichi_forge as ti
from benchmarks.graph_checked_update import build_graph, measure, range_step, workload
from taichi_forge_runtime.aot import Runtime
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=False, offline_cache=False)
def test_consecutive_rejections_and_retry(tmp_path):
    # Cross a workgroup boundary. Only the final row fails, after all other
    # rows have also been modified. Each successful retry advances one step.
    n = 1025
    for mode in ("host", "range", "branch", "bound", "guarded"):
        result = measure(n, workload(4, 2), mode)
        assert result["attempts"] == 8 and result["accepted"] == 4

    graph, _ = build_graph()
    try:
        module = ti.aot.Module()
        module.add_execution_plan("step", graph)
        guarded, _ = build_graph(guarded_range=True)
        try:
            module.add_execution_plan("guarded", guarded)
        finally:
            guarded.close()
        module.add_kernel(range_step, name="range_step")
        module.save(str(tmp_path))
    finally:
        graph.close()

    values = np.array([1, -3, np.nan, 1, np.inf, -np.inf, 1, -3, np.nan], np.float32)
    start = np.arange(n - 1, -1, -1, dtype=np.float32)
    expected = start + 4
    expected[-1] = 0  # The penultimate change lands exactly at the lower bound.
    arch = str(ti.cfg.arch).split(".")[-1]
    with Runtime(arch) as runtime:
        loaded = runtime.load_module(tmp_path)
        args = dict(x=runtime.ndarray("f32", n), saved=runtime.ndarray("f32", n),
                    commands=runtime.ndarray("f32", len(values)), counts=runtime.ndarray("i32", 4),
                    rejected=runtime.ndarray("i32", ()))
        args["commands"].write(values.tobytes())

        def check(run):
            args["x"].write(start.tobytes())
            args["counts"].fill(0)
            for _ in values:
                run()
            runtime.wait()
            np.testing.assert_array_equal(args["counts"].to_numpy(), [9, 4, 5, 2])
            np.testing.assert_array_equal(args["x"].to_numpy(), expected)
            assert args["rejected"].to_numpy().item() == 2

        step = loaded.kernel("range_step")
        check(lambda: step(args["x"], args["saved"], args["commands"], args["counts"], args["rejected"]))
        for name in ("step", "guarded"):
            with loaded.execution_plan(name).prepare(loaded, args) as run:
                check(run.run)
