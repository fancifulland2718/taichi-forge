"""A delayed consumer can acknowledge only the exact device state it saw."""

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=False, offline_cache=False)
def test_first_failure_replay(tmp_path):
    # A zero observation means no acknowledgement. Reports arrive before
    # the new step. Two failures in step zero straddle a workgroup boundary.
    observations = np.array([0, 0, 0, 2, 3, 3, 4, 4], np.int32)
    inputs = np.zeros((len(observations), 1025), np.float32)
    inputs[0, [1024, 0]] = [-7, -2]
    inputs[2, 3] = -5
    inputs[4, 9] = -11
    inputs[7, 9] = -11
    expected = np.array([
        [2, 0, 0, 1, 2, 0, -2],
        [2, 0, 0, 1, 2, 0, -2],
        [3, 0, 0, 1, 3, 0, -2],
        [3, 0, 0, 1, 3, 0, -2],
        [1, 4, 9, 2, 4, 1, -11],
        [1, 4, 9, 2, 4, 0, -11],
        [0, 0, 0, 0, 4, 1, 0],
        [1, 7, 9, 2, 5, 0, -11],
    ], np.int32)
    vector = ti.types.ndarray(ti.i32, 1)

    @ti.kernel
    def update(data: ti.types.ndarray(ti.f32, 2), seen: vector, state: vector,
               sample: ti.types.ndarray(ti.f32, 0), step: ti.types.ndarray(ti.i32, 0),
               history: ti.types.ndarray(ti.i32, 2)):
        t = step[None]
        cleared = ti.algorithms.device_acknowledge_failure(state, sample, seen[t])
        first = data.shape[1]
        count = 0
        for i in range(data.shape[1]):
            if data[t, i] < 0:
                ti.atomic_min(first, i)
                count += 1
        if count > 0:
            value = data[t, first]
            reason = 2 if value < -10 else 1
            ti.algorithms.device_record_failure(state, sample, t, first, reason, value, count)
        for j in ti.static(range(5)):
            history[t, j] = state[j]
        history[t, 5] = cleared
        history[t, 6] = ti.cast(sample[None], ti.i32)
        step[None] += 1

    specs = dict(data=("f32", inputs.shape), seen=("i32", observations.shape), state=("i32", (5,)),
                 sample=("f32", ()), step=("i32", ()), history=("i32", expected.shape))
    args = {name: ti.ndarray(getattr(ti, dtype), shape) for name, (dtype, shape) in specs.items()}

    def exercise(args, write, run, wait):
        write(args["data"], inputs)
        write(args["seen"], observations)
        for name in ("state", "sample", "step", "history"):
            args[name].fill(0)
        for _ in observations:
            run()
        wait()
        np.testing.assert_array_equal(args["history"].to_numpy(), expected)

    exercise(args, lambda a, x: a.from_numpy(x), lambda: update(*args.values()), ti.sync)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(update, *(ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, getattr(ti, dtype), ndim=len(shape))
                               for name, (dtype, shape) in specs.items()))
    graph = builder.compile()
    try:
        exercise(args, lambda a, x: a.from_numpy(x), lambda: graph.run(args), ti.sync)
        module = ti.aot.Module()
        module.add_execution_plan("report", graph)
        module.save(str(tmp_path))
    finally:
        graph.close()

    with Runtime(str(ti.cfg.arch).split(".")[-1]) as runtime:
        loaded = runtime.load_module(tmp_path)
        args = {name: runtime.ndarray(dtype, shape) for name, (dtype, shape) in specs.items()}
        with loaded.execution_plan("report").prepare(loaded, args) as plan:
            exercise(args, lambda a, x: a.write(x.tobytes()), plan.run, runtime.wait)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=False, offline_cache=False)
def test_failure_lifetime_count_survives_ack():
    if ti.cfg.arch == ti.vulkan and not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_int64"):
        pytest.skip("Wide lifetime counters require int64")
    state = ti.field(ti.i64, shape=5)
    sample = ti.field(ti.f32, shape=())

    @ti.kernel
    def report(step: ti.i64):
        ti.algorithms.device_record_failure(state, sample, step, 9, 1, -2.5)

    @ti.kernel
    def acknowledge(observed: ti.i64) -> ti.i32:
        return ti.algorithms.device_acknowledge_failure(state, sample, observed)

    # A retried step can fail at exactly the same site after acknowledgement.
    initial = 2**31 - 1
    state[4] = initial
    report(initial + 1)
    assert acknowledge(initial + 1)
    report(initial + 1)
    assert not acknowledge(initial + 1)
    np.testing.assert_array_equal(state.to_numpy(), [1, initial + 1, 9, 1, initial + 2])
    assert sample[None] == -2.5
    assert acknowledge(initial + 2)
    assert not acknowledge(initial + 2)
    np.testing.assert_array_equal(state.to_numpy(), [0, 0, 0, 0, initial + 2])
    assert sample[None] == 0
