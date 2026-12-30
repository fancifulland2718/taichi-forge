"""The display may miss any sample. The decision runs on every step."""

import numpy as np

import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=False, offline_cache=False)
def test_conditional_step_without_display_consumer(tmp_path):
    @ti.kernel
    def classify(data: ti.types.ndarray(ti.f32, 2), state: ti.types.ndarray(ti.i32, 1),
                 valid: ti.types.ndarray(ti.i32, 0)):
        step = state[0]
        first = -1
        peak = ti.cast(0, ti.f32)
        ti.loop_config(serialize=True)
        for i in range(data.shape[1]):
            v = data[step, i]
            if (ti.bit_cast(v, ti.i32) & 0x7f800000) == 0x7f800000:
                if first < 0:
                    first = i
            else:
                peak = ti.max(peak, ti.abs(v))
        valid[None] = ti.cast(first < 0 and peak <= 5.0, ti.i32)
        state[4] = first

    @ti.kernel
    def accept(state: ti.types.ndarray(ti.i32, 1)):
        state[0] += 1
        state[1] += 1
        state[6] *= 2

    @ti.kernel
    def reject(state: ti.types.ndarray(ti.i32, 1)):
        state[0] += 1
        state[2] += 1
        state[6] = 2 * state[6] + 1
        if state[2] == 1:
            state[3] = state[0]
            state[5] = state[4]

    builder = ti.graph.GraphBuilder()
    data = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "data", ti.f32, ndim=2)
    state = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "state", ti.i32, ndim=1)
    valid = builder.private_ndarray("valid", ti.i32, ())
    cond, yes, no = (builder.create_sequential() for _ in range(3))
    cond.dispatch(classify, data, state, valid)
    yes.dispatch(accept, state)
    no.dispatch(reject, state)
    native = ti.graph.structured_control_capabilities()["device_control"]["if"]
    builder.if_then_else(cond, yes, predicate=valid, else_region=no,
                         lowering_mode="native_required" if native else "auto")
    graph = builder.compile()
    inputs = np.array([[5, 0, 0], [1, np.nan, np.inf], [0, -5, 0],
                       [-6, 2, 1], [-np.inf, 0, 1], [0, 0, 0], [1, 1, 1]], np.float32)
    # Steps, accepts, rejects, first rejection step, current and saved bad column, rejection bits.
    expected = [7, 4, 3, 2, -1, 1, 0b0101100]
    args = dict(data=ti.ndarray(ti.f32, inputs.shape), state=ti.ndarray(ti.i32, 7))
    args["data"].from_numpy(inputs)
    args["state"].fill(0)
    ticket = None
    with ti.interop.prepare_readback([args["state"]]) as display:
        for _ in inputs:
            if native:
                ticket = graph.submit(args, observations=False)
            else:
                graph.run(args)
            display.submit()
        if ticket is not None:
            ticket.wait()
        ti.sync()
        assert display.poll() is not None
        assert display.stats()["delivered"] == 1
    np.testing.assert_array_equal(args["state"].to_numpy(), expected)

    module = ti.aot.Module()
    module.add_execution_plan("guard", graph)
    module.save(str(tmp_path))
    arch = str(ti.lang.impl.current_cfg().arch).split(".")[-1]
    with Runtime(arch) as runtime:
        loaded = runtime.load_module(tmp_path)
        arrays = dict(data=runtime.ndarray("f32", inputs.shape), state=runtime.ndarray("i32", 7))
        arrays["data"].write(inputs.tobytes())
        arrays["state"].fill(0)
        with loaded.execution_plan("guard").prepare(loaded, arrays) as run:
            for _ in inputs:
                run.run()
            runtime.wait()
            np.testing.assert_array_equal(arrays["state"].to_numpy(), expected)
