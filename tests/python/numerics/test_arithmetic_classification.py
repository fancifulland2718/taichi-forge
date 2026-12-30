"""Check computed exceptions before they affect a reduction or a control flag."""

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime
from tests import test_utils


@pytest.mark.parametrize("precision", ["f32", "f64"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=False, offline_cache=False)
def test_arithmetic_classification(tmp_path, precision):
    _exercise_arithmetic(tmp_path, precision)


@pytest.mark.parametrize("precision", ["f32", "f64"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=False, offline_cache=False, fast_math=False)
def test_arithmetic_classification_strict(tmp_path, precision):
    _exercise_arithmetic(tmp_path, precision)


def _exercise_arithmetic(tmp_path, precision):
    caps = []
    if precision == "f64" and ti.cfg.arch == ti.vulkan:
        caps = ["spirv_has_float64", "spirv_has_int64"]
        with ti.aot.borrow_runtime() as runtime:
            available = runtime.device_capabilities()
        if not all(available.get(cap) for cap in caps):
            pytest.skip("FP64 bit inspection requires float64 and int64")
    dtype, host = (ti.f64, np.float64) if precision == "f64" else (ti.f32, np.float32)
    arr = ti.types.ndarray(dtype, 1)
    ivec = ti.types.ndarray(ti.i32, 1)

    @ti.kernel
    def evaluate(x: arr, y: arr, clean: arr, stats: ivec, state: ivec, sample: ti.types.ndarray(dtype, 0)):
        stats[0] = 0
        first = x.shape[0]
        count = 0
        total = 0
        for i in x:
            value = x[i] + y[i]
            nan = ti.math.isnan(value)
            inf = ti.math.isinf(value)
            reject = value < 0 or nan or inf
            clean[i] = ti.select(reject, ti.cast(0, dtype), value)
            if reject:
                count += 1
                ti.atomic_min(first, i)
                ti.atomic_or(stats[0], ti.select(nan, 1, ti.select(inf, 2, 4)))
            else:
                total += ti.cast(value, ti.i32)
        stats[1] = total
        if count:
            v = x[first] + y[first]
            cause = ti.select(ti.math.isnan(v), 1, ti.select(ti.math.isinf(v), 2, 4))
            ti.algorithms.device_record_failure(state, sample, 7, first, cause, v, count)

    n = 1025
    sizes = dict(x=(precision, n), y=(precision, n), clean=(precision, n),
                 stats=("i32", 2), state=("i32", 5), sample=(precision, ()))

    def exercise(args, write, run):
        for offset, reason in ((0, 1), (32, 2), (128, 4), (1023, 2), (n - 1, 1)):
            x = np.ones(n, host)
            y = np.ones(n, host)
            # Cancellation of opposite infinities, finite overflow, negative,
            # and a directly supplied NaN. The other lanes must still contribute.
            x[[0, 32, 128, -1]] = [np.inf, np.finfo(host).max, -3, np.nan]
            y[[0, 32]] = [-np.inf, np.finfo(host).max]
            x[1023] = y[1023] = -np.finfo(host).max
            x, y = np.roll(x, -offset), np.roll(y, -offset)
            with np.errstate(invalid="ignore", over="ignore"):
                result = x + y
            write(args["x"], x)
            write(args["y"], y)
            args["state"].fill(0)
            run()
            expected = np.where(np.isfinite(result) & (result >= 0), result, 0)
            np.testing.assert_array_equal(args["clean"].to_numpy(), expected)
            np.testing.assert_array_equal(args["stats"].to_numpy(), [7, expected.sum()])
            np.testing.assert_array_equal(args["state"].to_numpy(), [5, 7, 0, reason, 5])
            np.testing.assert_equal(args["sample"].to_numpy().item(), result[0])

    args = {k: ti.ndarray(getattr(ti, d), shape) for k, (d, shape) in sizes.items()}
    exercise(args, lambda a, x: a.from_numpy(x), lambda: evaluate(*args.values()))
    graph = ti.graph.GraphBuilder()
    graph.dispatch(evaluate, *(ti.graph.Arg(ti.graph.ArgKind.NDARRAY, k, getattr(ti, d), ndim=int(shape != ()))
                               for k, (d, shape) in sizes.items()))
    plan = graph.compile()
    try:
        exercise(args, lambda a, x: a.from_numpy(x), lambda: plan.run(args))
        module = ti.aot.Module(caps=caps)
        module.add_execution_plan("check", plan)
        module.save(str(tmp_path))
    finally:
        plan.close()

    with Runtime(str(ti.cfg.arch).split(".")[-1]) as runtime:
        loaded = runtime.load_module(tmp_path)
        args = {k: runtime.ndarray(d, shape) for k, (d, shape) in sizes.items()}
        with loaded.execution_plan("check").prepare(loaded, args) as prepared:

            def replay():
                prepared.run()
                runtime.wait()

            exercise(args, lambda a, x: a.write(x.tobytes()), replay)
