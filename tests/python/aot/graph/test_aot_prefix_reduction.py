"""One clamped prefix shared by direct reductions, transforms and gathers."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph import prefix_reduction
from taichi_forge_runtime.aot import Runtime
from tests import test_utils
from tests.python.graph.test_graph_reduction_recipe import _require_extrema_capabilities


def _arch():
    return {ti.cpu: "cpu", ti.cuda: "cuda", ti.vulkan: "vulkan"}[ti.cfg.arch]


def _port(key, dtype=ti.i32):
    return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, key, dtype, ndim=1)


def _count(name="n", dtype=ti.i32):
    return ti.graph.Arg(ti.graph.ArgKind.SCALAR, name, dtype)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_prefix_standalone(tmp_path):
    arch, archive = _arch(), tmp_path / "batch.tcm"
    prefix_reduction.run(archive)
    ti.reset()
    probe = Path(__file__).with_name("aot_prefix_reduction_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(archive)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _cases(dtype):
    if dtype == ti.f64:
        value = 1 + 2**-33
        data = np.full(66, 1.0, np.float64)
        data[0], data[64], data[65] = 1.0, value, 2.0
        yield data, 65, (1.0, 0, value, 64, 65 + 2**-33)
        yield data, 0, (np.nan, -1, np.nan, -1, 0.0)
    elif dtype == ti.f32:
        # Lane zero visits index 64 before the merge encounters index 1.
        data = np.full(66, np.nan, np.float32)
        data[1], data[2], data[64], data[65] = -0.0, 0.0, -0.0, -np.inf
        yield data, 66, (-0.0, 1, 0.0, 2)
        yield data, 1, (np.nan, -1, np.nan, -1)
        data[0], data[1] = np.inf, -np.inf
        yield data, 2, (-np.inf, 1, np.inf, 0)
        yield data, -0x80000000, (np.nan, -1, np.nan, -1)
    else:
        lo, hi = -(2**31), 2**31 - 1
        data = np.full(66, lo, np.int32)
        yield data, 1, (lo, 0, lo, 0, lo)
        data[:2] = hi
        yield data, 2, (hi, 0, hi, 0, -2)
        yield data, 0, (hi, -1, lo, -1, 0)
        data[64] = hi
        yield data, 0x7FFFFFFF, (lo, 2, hi, 0, hi - 2)


def _check(actual, expected):
    np.testing.assert_array_equal(actual, expected)
    for index in (0, 2):
        if expected[index] == 0:
            assert np.signbit(actual[index]) == np.signbit(expected[index])


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.i32, ti.f64])
def test_direct_prefix(tmp_path, dtype):
    _require_extrema_capabilities(dtype)
    arch, archive = _arch(), tmp_path / "direct.tcm"
    builder = ti.graph.GraphBuilder()
    values, n = _port("values", dtype), _count()
    outputs = dict(low=dtype, argmin=ti.i32, high=dtype, argmax=ti.i32)
    for op, key in (("min", "low"), ("max", "high")):
        builder.reduce(values, _port(key, dtype), indices=_port("arg" + op), count=n, capacity=65, op=op)
    if dtype in (ti.i32, ti.f64):
        outputs["total"] = dtype
        tolerances = dict(absolute_tolerance=1e-13, relative_tolerance=0) if dtype == ti.f64 else {}
        builder.reduce(values, _port("total", dtype), count=n, capacity=65, **tolerances)
    with closing(builder.compile()) as graph:
        args = {key: ti.ndarray(t, 1) for key, t in outputs.items()}
        args["values"] = ti.ndarray(dtype, 66)
        for data, raw, expected in _cases(dtype):
            args["values"].from_numpy(data)
            graph.run(dict(args, n=raw))
            _check([args[key][0] for key in outputs], expected)
        caps = ["spirv_has_int64", "spirv_has_float64"] if arch == "vulkan" and dtype == ti.f64 else []
        module = ti.aot.Module(caps=caps)
        module.add_execution_plan("direct", graph)
        module.archive(str(archive))
    ti.reset()
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime, runtime.load_module(archive) as module:
        args = {key: runtime.ndarray(str(t), 1) for key, t in outputs.items()}
        args.update(values=runtime.ndarray(str(dtype), 66), n=0)
        with module.prepare_execution("direct", args, mutable_parameters=("n",)) as call:
            call.initialize()
            for data, raw, expected in _cases(dtype):
                args["values"].write(data.tobytes())
                with call.submit(values={"n": raw}) as ticket:
                    ticket.wait()
                codes = {ti.f32: "f", ti.f64: "d", ti.i32: "i"}
                actual = [memoryview(args[k].read()).cast(codes[t])[0] for k, t in outputs.items()]
                _check(actual, expected)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
@pytest.mark.parametrize("dtype", [ti.u32, ti.u64, ti.i64, ti.f64])
def test_bound_prefix_without_indices(dtype):
    _require_extrema_capabilities(dtype)
    values, peak, total = ti.ndarray(dtype, 67), ti.ndarray(dtype, 1), ti.ndarray(dtype, 1)
    values.fill(1)
    values[65] = 77
    builder = ti.graph.GraphBuilder()
    tolerances = dict(absolute_tolerance=1e-9, relative_tolerance=0) if dtype == ti.f64 else {}
    builder.reduce(values, total, count=_count(), capacity=65, **tolerances)
    builder.reduce(values, peak, count=_count(), capacity=65, op="max")
    with closing(builder.compile()) as graph:
        graph.run(dict(n=67))
        assert (total[0], peak[0]) == (65, 1)
        graph.run(dict(n=-1))
        assert total[0] == 0
        if dtype == ti.f64:
            assert np.isnan(peak[0])
        else:
            assert peak[0] == (-(2**63) if dtype == ti.i64 else 0)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_prefix_admission_and_recovery():
    @ti.kernel
    def add(n: ti.i32, data: ti.types.ndarray(ti.i32, 1)):
        for i in range(n):
            data[i] += 1

    x, out, index, n = _port("x"), _port("out"), _port("index"), _count()
    builder = ti.graph.GraphBuilder()
    for bad in (True, 0, -1, 0.5, 1 << 31):
        with pytest.raises(ValueError, match="capacity"):
            builder.reduce(x, out, count=n, capacity=bad)
    for bad in (1, _count(dtype=ti.u32), x):
        with pytest.raises(TypeError, match="symbolic i32"):
            builder.reduce(x, out, count=bad, capacity=3)
    with pytest.raises(ValueError, match="capacity"):
        builder.reduce(x, out, count=n)
    with pytest.raises(ValueError, match="distinct"):
        builder.reduce(x, out, count=_count("out"), capacity=3)
    with pytest.raises(ValueError, match="tolerance"):
        builder.reduce(_port("x", ti.f32), _port("out", ti.f32), count=n, capacity=3)
    builder.reduce(x, out, count=n, capacity=3, op="min", indices=index)
    with pytest.raises(RuntimeError, match="changes capacity"):
        builder.dispatch_bounded(add, n, x, count=_count(), capacity=4)
    other = ti.graph.GraphBuilder()
    other.dispatch_bounded(add, n, x, count=n, capacity=4)
    with pytest.raises(RuntimeError, match="changes capacity"):
        other.reduce(x, out, count=_count(), capacity=3)
    with closing(builder.compile()) as graph:
        args = dict(x=ti.ndarray(ti.i32, 3), out=ti.ndarray(ti.i32, 1), index=ti.ndarray(ti.i32, 1), n=3)
        args["x"].fill(-7)
        args["out"].fill(42)
        for bad in (dict(n=False), dict(n=1 << 31), dict(x=ti.ndarray(ti.i32, 2)), dict(index=args["out"])):
            with pytest.raises(RuntimeError, match="integer|i32|layout|disjoint"):
                graph.run(dict(args, **bad))
            assert args["out"][0] == 42
        with pytest.raises(RuntimeError, match="add_graph"):
            ti.aot.Module().add_graph("raw", graph)
        graph.run(args)
        assert (args["out"][0], args["index"][0]) == (-7, 0)
