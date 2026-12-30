"""The same device partition feeds Graph JIT and a frontend-free Runtime."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge_runtime.aot import Runtime
from taichi_forge.examples.graph.device_segmented_reduce import run
from tests import test_utils
from tests.python.aot.algorithms.aot_device_segmented_reduce_probe import check_frame


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_partition_and_point_ids(tmp_path):
    arch = ti.cfg.arch.name
    archive, direct = tmp_path / "buckets.tcm", tmp_path / "min.tcm"
    frames = run(archive)
    assert [raw for raw, _, _ in frames] == [7, 4, 0, 9, 4]
    for raw, data, _ in frames:
        check_frame(raw, data)

    extent = ti.DeviceExtent(5)
    fixed = {key: ti.ndarray(ti.i32, n) for key, n in (
        ("values", 5), ("offsets", 4), ("output", 3), ("status", 1), ("indices", 3)
    )}
    builder = ti.graph.GraphBuilder().device_segmented_reduce(**fixed, extent=extent, op="min")
    with closing(builder.compile()) as graph:
        module = ti.aot.Module()
        module.add_execution_plan("min", graph, source_bindings=dict(fixed, state=extent.state))
        module.archive(str(direct))
    paths = [archive, direct]
    caps = ["spirv_has_int64", "spirv_has_float64"] if ti.cfg.arch == ti.vulkan else []
    if not caps or all(ti.lang.impl.get_runtime().prog.get_device_caps().get(cap) for cap in caps):
        extent = ti.DeviceExtent(3)
        fixed = dict(values=ti.ndarray(ti.f64, 3), offsets=ti.ndarray(ti.i32, 2),
                     output=ti.ndarray(ti.f64, 1), status=ti.ndarray(ti.i32, 1))
        builder = ti.graph.GraphBuilder().device_segmented_reduce(**fixed, extent=extent)
        with closing(builder.compile()) as graph:
            module = ti.aot.Module(caps=caps)
            module.add_execution_plan("double", graph, source_bindings=dict(fixed, state=extent.state))
            paths.append(tmp_path / "double.tcm")
            module.archive(str(paths[-1]))
    ti.reset()
    probe = Path(__file__).with_name("aot_device_segmented_reduce_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, *map(str, paths)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, debug=False, offline_cache=False)
def test_parallel_partition_order_and_recovery(tmp_path):
    groups, width = 4096, 128
    n = groups * width
    extent = ti.DeviceExtent(n)
    inputs = dict(values=ti.ndarray(ti.f32, n), offsets=ti.ndarray(ti.i32, groups + 1))
    arrays = dict(inputs, state=extent.state, indices=ti.ndarray(ti.i32, groups))
    operations = {}
    builder = ti.graph.GraphBuilder()
    for op in ("sum", "min", "max"):
        arrays[op] = ti.ndarray(ti.f32, groups)
        arrays[op + "_status"] = ti.ndarray(ti.i32, 1)
        options = dict(inputs, extent=extent, output=arrays[op], status=arrays[op + "_status"], op=op)
        if op == "min":
            options["indices"] = arrays["indices"]
        builder.device_segmented_reduce(**options)
        operations[op] = options

    # Rounding the second add at f32 distinguishes an ordered fold from a tree.
    data = np.zeros((groups, width), np.float32)
    data[:, :5] = [2**24, 1, -(2**24), -(2**24), 3]
    data[:, 5] = np.arange(groups)
    expected = np.add.accumulate(data, axis=1)[:, -1]
    full = np.arange(groups + 1, dtype=np.int32) * width
    broken = full.copy()
    broken[[1, groups // 2, -2]] = [2**31 - 1, -1, 0]

    def exercise(buffers, write, run):
        write(buffers["values"], data.ravel())
        for offsets, count, overflow, error in (
            (full, n, 0, 0),
            (np.minimum(full, n // 2), n // 2, 0, 0),
            (broken, n, 0, 2),
            (broken, n, 1, 1),
            (full, n - 1, 0, 2),
            (np.zeros_like(full), 0, 0, 0),
            (full, n, 0, 0),
        ):
            write(buffers["offsets"], offsets)
            write(buffers["state"], np.array([count, overflow], np.int32))
            run()
            valid = (full[:-1] < count) & (error == 0)
            for op, result in (("sum", expected), ("min", -(2**24)), ("max", 2**24)):
                np.testing.assert_array_equal(buffers[op + "_status"].to_numpy(), [error])
                empty = 0 if op == "sum" else np.nan
                np.testing.assert_array_equal(buffers[op].to_numpy(), np.where(valid, result, empty))
            ids = np.where(valid, full[:-1] + 2, -1)
            np.testing.assert_array_equal(buffers["indices"].to_numpy(), ids)

    def ordinary():
        for options in operations.values():
            ti.algorithms.device_segmented_reduce(**options)

    exercise(arrays, lambda buf, x: buf.from_numpy(x), ordinary)
    with closing(builder.compile()) as graph:
        bound = graph.bind({})
        exercise(arrays, lambda buf, x: buf.from_numpy(x), lambda: graph.submit(bound).wait())
        module = ti.aot.Module()
        module.add_execution_plan("segments", graph, source_bindings=arrays)
        module.save(str(tmp_path))

    with Runtime(ti.cfg.arch.name) as runtime:
        with runtime.load_module(tmp_path) as loaded:
            buffers = {
                key: runtime.ndarray("f32" if value.dtype == ti.f32 else "i32", value.shape[0])
                for key, value in arrays.items()
            }
            with loaded.prepare_execution("segments", buffers) as call:
                exercise(buffers, lambda buf, x: buf.write(x.tobytes()), call)
