"""Dynamic block rows and a double precision square block on each capable backend."""

from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph import device_bsr_matvec as ex
from tests import test_utils
from tests.python.aot.solvers.aot_device_bsr_matvec_probe import DELTA, FRAMES, INPUTS, SQUARE, check_frame, inputs


def exercise(a, run):
    for frame in (*FRAMES[:-1], "bad_rows", "nan", "product", "bad_w", "base"):
        if frame in FRAMES:
            ex.load_frame(a, frame)
        else:
            for key, data in inputs(frame).items():
                src = a[key].to_numpy()
                a[key].from_numpy(np.asarray(data, src.dtype).reshape(src.shape))
        before = [a[k].to_numpy().tobytes() for k in INPUTS]
        run()
        assert before == [a[k].to_numpy().tobytes() for k in INPUTS]
        check_frame(frame, {k: v.to_numpy().reshape(-1).tolist() for k, v in a.items()})


def square(path, caps):
    extent = ti.DeviceExtent(1)
    extent.set(1)
    a = dict(rows=ti.ndarray(ti.i32, 2), cols=ti.ndarray(ti.i32, 1), state=extent.state,
             blocks=ti.Matrix.ndarray(3, 3, ti.f64, 1), forward=ti.ndarray(ti.i32, 1), normal=ti.ndarray(ti.i32, 1))
    for key in ("x", "y", "z"):
        a[key] = ti.Vector.ndarray(3, ti.f64, 1)
    a["rows"].from_numpy(np.array([0, 1], np.int32))
    a["cols"].fill(0)
    a["blocks"].from_numpy(np.array(SQUARE, np.float64).reshape(1, 3, 3))
    a["x"].fill(1)
    matrix = (a["rows"], a["cols"], a["blocks"])

    def apply(ops):
        ops.device_bsr_matvec(*matrix, a["x"], a["y"], a["forward"], extent=extent)
        ops.device_bsr_transpose_matvec(
            *matrix, a["y"], a["z"], a["normal"], extent=extent, upstream_status=a["forward"]
        )

    builder = ti.graph.GraphBuilder()
    apply(builder)
    with closing(builder.compile()) as graph:
        for eager in (True, False):
            a["z"].fill(42)
            if eager:
                apply(ti.linalg)
            else:
                graph.run({})
            assert a["forward"][0] == a["normal"][0] == 0
            np.testing.assert_array_equal(a["y"].to_numpy(), [[DELTA, 2, 3]])
            np.testing.assert_array_equal(a["z"].to_numpy(), [[DELTA, 4, 9-DELTA]])
        module = ti.aot.Module(caps=caps)
        module.add_execution_plan("square", graph, source_bindings=a)
        module.archive(str(path))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_mutable_bsr(tmp_path):
    assert FRAMES == ex.FRAMES
    a, extent = ex.buffers()
    exercise(a, lambda: ex.products(a, extent))
    builder = ti.graph.GraphBuilder()
    ex.products(a, extent, builder)
    definition = builder.freeze()
    arch = ti.cfg.arch.name
    paths = [tmp_path / "products.tcm"]
    with closing(definition.compile()) as graph:
        bound = graph.bind({})
        exercise(a, lambda: graph.submit(bound).wait())
        print("JIT", arch, [s.last_path for s in graph.execution_stats().segments])
        module = ti.aot.Module()
        plan = module.add_execution_plan("products", graph, source_bindings=a)
        rules = json.loads(plan.to_json())["constraints"]
        layouts = {r["array"]: r for r in rules if r["kind"] == "array_layout"}
        for name, axes, size in (("blocks", [2, 3], 6), ("x", [3], 3), ("y", [2], 3)):
            assert layouts[name]["element_shape"] == axes
            assert layouts[name]["exact_shape"] == [size]
        module.archive(str(paths[0]))
    recipe = definition.select_execution_recipe(binding_reuse="prefer")
    with definition.materialize(recipe) as instance:
        exercise(a, lambda: instance.executor.run({}))
        print("SELECTED", arch, recipe.manifest.is_baseline, [s.last_path for s in instance.executor.execution_stats().segments])
    caps = ["spirv_has_int64", "spirv_has_float64"] if ti.cfg.arch == ti.vulkan else []
    available = ti.lang.impl.get_runtime().prog.get_device_caps()
    if all(available.get(cap) for cap in caps):
        paths.append(tmp_path / "square.tcm")
        square(paths[-1], caps)
    print("WIDE", arch, {cap: available.get(cap) for cap in caps})
    ti.reset()
    probe = Path(__file__).with_name("aot_device_bsr_matvec_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, *map(str, paths)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    print(result.stdout)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_block_fused_graph(tmp_path):
    # A large fixed capacity exercises the parallel prefix checks. Publish
    # only two blocks per nonempty row and change the active count on device.
    n = 2048
    extent = ti.DeviceExtent(2 * n)
    a = dict(
        rows=ti.ndarray(ti.i32, n + 1), cols=ti.ndarray(ti.i32, 2 * n), state=extent.state,
        blocks=ti.Matrix.ndarray(2, 3, ti.f32, 2 * n), x=ti.Vector.ndarray(3, ti.f32, n),
        rhs=ti.Vector.ndarray(2, ti.f32, n), y=ti.Vector.ndarray(2, ti.f32, n), r=ti.Vector.ndarray(2, ti.f32, n),
        product=ti.ndarray(ti.i32, 1), residual=ti.ndarray(ti.i32, 1),
    )
    a["blocks"].fill(1)
    a["x"].fill(2)
    a["rhs"].fill(16)
    matrix = (a["rows"], a["cols"], a["blocks"], a["x"])

    def record(ops):
        ops.device_bsr_matvec(*matrix, a["y"], a["product"], extent=extent, alpha=2.0, beta=-0.5)
        ops.device_bsr_residual(*matrix, a["rhs"], a["r"], a["residual"], extent=extent, upstream_status=a["product"])

    builder = ti.graph.GraphBuilder()
    record(builder)
    path = tmp_path / "fused.tcm"
    with closing(builder.freeze().compile()) as graph:
        bound = graph.bind({})
        for eager in (True, False):
            for frame, code in (("valid", 0), ("column", 3), ("both", 2), ("empty", 0), ("valid", 0)):
                offsets = np.arange(n + 1, dtype=np.int32) * 2
                cols = np.repeat(np.arange(n, dtype=np.int32), 2)
                if frame in ("column", "both"):
                    cols[-1] = n
                if frame == "both":
                    offsets[5] = -1
                if frame == "empty":
                    offsets.fill(0)
                    cols.fill(-1)
                extent.set(int(offsets[-1]))
                a["rows"].from_numpy(offsets)
                a["cols"].from_numpy(cols)
                a["y"].fill(8)
                if eager:
                    record(ti.linalg)
                else:
                    graph.submit(bound).wait()
                assert a["product"][0] == code and a["residual"][0] == (5 if code else 0)
                ax = 0 if frame == "empty" else 12
                np.testing.assert_array_equal(a["y"].to_numpy(), 0 if code else 2 * ax - 4)
                np.testing.assert_array_equal(a["r"].to_numpy(), 0 if code else 16 - ax)
        module = ti.aot.Module()
        module.add_execution_plan("fused", graph, source_bindings=a)
        module.archive(str(path))
    arch = ti.cfg.arch.name
    ti.reset()
    probe = Path(__file__).with_name("aot_device_bsr_matvec_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, "--fused", str(path)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
