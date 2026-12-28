"""Exercise the same device-produced lengths in eager, recorded and standalone execution."""

from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph import device_indexed_tensors as ex
from tests import test_utils
from tests.python.aot.algorithms.aot_device_indexed_tensors_probe import FRAMES, check_frame


def exercise(arrays, run):
    for counts in FRAMES:
        arrays["request"].from_numpy(np.array(counts, np.int32))
        run()
        check_frame(counts, {name: value.to_numpy().reshape(-1).tolist() for name, value in arrays.items()})


def selection(path):
    src, dst = (ti.Matrix.ndarray(2, 3, ti.i32, 3) for _ in range(2))
    indices, status = ti.ndarray(ti.i32, 3), ti.ndarray(ti.i32, 1)
    n, m, out = (ti.DeviceExtent(3) for _ in range(3))
    src.from_numpy(np.arange(18, dtype=np.int32).reshape(3, 2, 3))
    indices.from_numpy(np.array([2, 0, -1], np.int32))
    n.set(3)
    m.set(2)
    args = dict(values=src, indices=indices, output=dst, output_extent=out, status=status, source_extent=n, index_extent=m)
    builder = ti.graph.GraphBuilder().device_gather(**args)
    with closing(builder.compile()) as graph:
        for eager in (True, False):
            dst.fill(42)
            if eager:
                ti.algorithms.device_gather(**args)
            else:
                graph.run({})
            np.testing.assert_array_equal(dst.to_numpy()[:2], src.to_numpy()[[2, 0]])
            assert not dst.to_numpy()[2].any() and status[0] == 0
        module = ti.aot.Module()
        bindings = dict(src=src, dst=dst, indices=indices, status=status, n=n.state, m=m.state, out=out.state)
        module.add_execution_plan("select", graph, source_bindings=bindings)
        module.archive(str(path))


def wide_transfer(path, caps):
    records, targets, summed, sampled = (ti.DeviceExtent(3) for _ in range(4))
    fixed = dict(records=records.state, targets=targets.state, summed=summed.state, sampled=sampled.state,
                 indices=ti.ndarray(ti.i32, 3), scatter=ti.ndarray(ti.i32, 1), gather=ti.ndarray(ti.i32, 1))
    for prefix in ("src", "total", "dst"):
        fixed[prefix+"_v"] = ti.Vector.ndarray(2, ti.f64, 3)
        fixed[prefix+"_m"] = ti.Matrix.ndarray(2, 2, ti.u64, 3)

    def pair(prefix):
        return fixed[prefix+"_v"], fixed[prefix+"_m"]

    builder = ti.graph.GraphBuilder()
    builder.device_scatter_sum(
        pair("src"), fixed["indices"], pair("total"), summed, fixed["scatter"],
        contribution_extent=records, target_extent=targets,
    )
    builder.device_gather(
        pair("total"), fixed["indices"], pair("dst"), sampled, fixed["gather"],
        source_extent=summed, index_extent=records,
    )
    with closing(builder.compile()) as graph:
        module = ti.aot.Module(caps=caps)
        module.add_execution_plan("wide", graph, source_bindings=fixed)
        module.archive(str(path))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_indexed_tensors(tmp_path):
    assert FRAMES == ex.FRAMES
    arrays, extents = ex.buffers()
    exercise(arrays, lambda: ex.transfer(arrays, extents))
    builder = ti.graph.GraphBuilder()
    ex.transfer(arrays, extents, builder)
    definition = builder.freeze()
    path, selected = tmp_path / "transfer.tcm", tmp_path / "select.tcm"
    arch = ti.cfg.arch.name
    with closing(definition.compile()) as graph:
        bound = graph.bind({})
        exercise(arrays, lambda: graph.submit(bound).wait())
        print("JIT", arch, [s.last_path for s in graph.execution_stats().segments])
        module = ti.aot.Module()
        plan = module.add_execution_plan("transfer", graph, source_bindings=arrays)
        rules = json.loads(plan.to_json())["constraints"]
        layouts = {r["array"]: r for r in rules if r["kind"] == "array_layout"}
        for name, shape, size in (("momentum", [3], 4), ("total_matrix", [2, 2], 5), ("matrices", [2, 2], 4)):
            assert layouts[name]["element_shape"] == shape
            assert layouts[name]["exact_shape"] == [size]
        module.archive(str(path))
    recipe = definition.select_execution_recipe(binding_reuse="prefer")
    with definition.materialize(recipe) as instance:
        exercise(arrays, lambda: instance.executor.run({}))
        print("SELECTED", arch, recipe.manifest.is_baseline, [s.last_path for s in instance.executor.execution_stats().segments])
    selection(selected)
    paths = [path, selected]
    caps = ["spirv_has_int64", "spirv_has_float64"] if ti.cfg.arch == ti.vulkan else []
    available = ti.lang.impl.get_runtime().prog.get_device_caps()
    if all(available.get(cap) for cap in caps):
        paths.append(tmp_path / "wide.tcm")
        wide_transfer(paths[-1], caps)
    print("WIDE", arch, {cap: available.get(cap) for cap in caps})
    ti.reset()
    probe = Path(__file__).with_name("aot_device_indexed_tensors_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, *map(str, paths)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    print(result.stdout)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
