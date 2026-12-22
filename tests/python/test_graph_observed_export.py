import json

import pytest

import taichi_forge as ti
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge_runtime.aot import ExecutionPlan
from taichi_forge_runtime.aot._observations import _outputs
from tests import test_utils


@test_utils.test(arch=[ti.cuda, ti.vulkan], debug=False)
def test_observed_plan_boundaries_and_freshness(tmp_path):
    @ti.kernel
    def advance(x: ti.types.ndarray(ti.i32, ndim=0)):
        x[None] += 1

    @ti.kernel
    def derive(x: ti.types.ndarray(ti.i32, ndim=0), y: ti.types.ndarray(ti.i32, ndim=0)):
        y[None] = x[None] * 2

    def build(mode):
        builder = ti.graph.GraphBuilder()
        name = "before.y" if mode == "collision" else "x"
        x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0)
        y = builder.private_ndarray("y", ti.i32, ())
        builder.dispatch(advance, x)
        if mode == "old":
            builder.observe(y, name="old")
        if mode == "accumulate":
            builder.dispatch(advance, y)
        else:
            builder.dispatch(derive, x, y)
        builder.observe(y, name="before")
        builder.dispatch(advance, x)
        builder.observe(x, name="after")
        if mode == "reader":
            builder.dispatch(derive, y, x)
        return builder.compile()

    module = ti.aot.Module()
    for mode, message in (("accumulate", "fresh"), ("old", "precedes"), ("collision", "Ambiguous")):
        with pytest.raises(TaichiRuntimeError, match=message):
            module.add_observed_graph("step", build(mode))
    graph = build("plain")
    with pytest.raises(TaichiRuntimeError, match="cannot reconstruct"):
        module.add_execution_plan("step", graph)
    base, full = module.add_observed_graph("step", graph)
    assert _outputs(base, full) == {name: dict(dtype="i32", shape=(1,)) for name in ("before.y", "after.x")}
    with pytest.raises(ValueError, match="Duplicate"):
        module.add_observed_graph("step", graph)
    operations = json.loads(full.to_json())["operations"]
    assert len(operations) == 5
    assert json.loads(base.to_json())["operations"] == [operations[0], operations[3]]
    reader, capture = module.add_observed_graph("reader", build("reader"))
    assert len(json.loads(reader.to_json())["operations"]) == 4
    assert len(json.loads(capture.to_json())["operations"]) == 6
    with pytest.raises(ValueError, match="ordered payload"):
        _outputs(reader, full)
    invalid = json.loads(full.to_json())
    invalid["constraints"][0].pop("dtype")
    with pytest.raises(ValueError, match="typed scalar"):
        _outputs(base, ExecutionPlan.from_json(json.dumps(invalid)))
    module.save(str(tmp_path))
