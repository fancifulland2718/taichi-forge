"""Count out-of-range indices without reading through invalid indices."""

import json

import numpy as np
import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_index_bounds_real_endpoints():
    data = np.arange(-4, 5, dtype=np.int32)
    src = ti.ndarray(ti.i32, shape=len(data))
    src.from_numpy(data)
    workspace = ti.algorithms.CheckWorkspace()
    for lo, hi in [(-3, 3), (-2.5, 2.5), (-0.25, 2.5), (0.25, 2.0), (1.5, 1.5), (-1.5, -0.25)]:
        result = ti.algorithms.index_bounds_check(src, lower=lo, upper=hi, workspace=workspace)
        assert result.to_int() == sum(not lo <= int(i) < hi for i in data)
    graph = ti.graph.GraphBuilder()
    sequence = ti.algorithms.primitive_sequence()
    sequence.index_bounds_check(src, lower=0.25, upper=2.5, workspace=workspace)
    graph.append_native(sequence)
    compiled = graph.compile()
    output = workspace._get_result_i32_ndarray()
    compiled.run({})
    assert output.to_numpy()[0] == 7
    module = ti.aot.Module()
    plan = module.add_execution_plan("bounds", compiled, source_bindings=dict(values=src, output=output))
    params = json.loads(plan.to_json())["operations"][0]["parameters"]
    assert (params["lower"], params["upper"]) == (1, 3)
