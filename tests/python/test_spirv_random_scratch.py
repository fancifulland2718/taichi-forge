import json

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize("use_graph", [False, True])
@test_utils.test(arch=ti.vulkan)
def test_random_state_survives_large_cross_task_temporaries(use_graph):
    @ti.kernel
    def draw(output: ti.types.ndarray(dtype=ti.u32, ndim=1), index: ti.i32):
        output[index] = ti.random(ti.u32)

    @ti.kernel
    def scratch(output: ti.types.ndarray(dtype=ti.u32, ndim=1)):
        # Cross-offload storage crosses the historical RNG slot at byte 4096.
        values = ti.Vector.zero(ti.i32, 1032)
        for i in range(1032):
            values[i] = 7
        output[2] = values[1024]

    results = []
    for with_scratch in (False, True):
        ti.init(arch=ti.vulkan, random_seed=11)
        try:
            output = ti.ndarray(ti.u32, shape=3)
            if use_graph:
                arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "output", ti.u32, ndim=1)
                first = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "first", ti.i32)
                second = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "second", ti.i32)
                builder = ti.graph.GraphBuilder()
                builder.dispatch(draw, arg, first)
                if with_scratch:
                    builder.dispatch(scratch, arg)
                builder.dispatch(draw, arg, second)
                graph = builder.compile()
                bindings = graph.bind({"output": output, "first": 0, "second": 1})
                assert bindings.fast_path_qualified
                graph.run(bindings)
            else:
                draw(output, 0)
                if with_scratch:
                    scratch(output)
                draw(output, 1)
            snapshot = output.to_numpy()
            if with_scratch:
                assert snapshot[2] == 7
            results.append(snapshot[:2])
        finally:
            ti.reset()
    np.testing.assert_array_equal(results[0], results[1])


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_random_counter_coherence(tmp_path):
    values = ti.field(ti.u32, shape=257)

    @ti.kernel
    def draw():
        for i in values:
            values[i] = ti.random(ti.u32)

    @ti.kernel
    def mixed():
        # A prior dispatch produces a temporary in the same u32 buffer.
        tag = ti.random(ti.u32)
        for i in values:
            values[i] = ti.random(ti.u32) ^ tag

    draw()
    before = values.to_numpy()
    mixed()
    assert not np.array_equal(before, values.to_numpy())
    module = ti.aot.Module(ti.vulkan)
    module.add_kernel(draw)
    module.add_kernel(mixed)
    module.save(str(tmp_path))

    metadata = json.loads((tmp_path / "metadata.json").read_text())
    tasks = {k["name"]: k["tasks_attribs"] for k in metadata["kernels"]}
    for name in ("draw", "mixed"):
        assert len(tasks[name]) == (1 if name == "draw" else 2)
        for task in tasks[name]:
            words = np.fromfile(tmp_path / (task["name"] + ".spv"), "<u4")
            ops = []
            i = 5
            while i < len(words):
                size, op = divmod(int(words[i]), 65536)
                assert size and i + size <= len(words)
                ops.append((op, words[i + 1 : i + size]))
                i += size
            # Follow OpAtomicIIncrement to the variable and the runtime bind.
            base = {a[1]: a[2] for op, a in ops if op in (65, 66)}
            (counter,) = {base[a[2]] for op, a in ops if op == 232}
            bindings = {a[0]: a[2] for op, a in ops if op == 71 and a[1] == 33}
            coherent = {a[0] for op, a in ops if op == 71 and a[1] == 23}
            assert (counter in coherent) == (name == "mixed")
            (desc,) = [b for b in task["buffer_binds"] if b["binding"] == bindings[counter]]
            assert desc["access"] == 3
