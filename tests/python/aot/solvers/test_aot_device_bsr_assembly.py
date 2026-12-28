"""Run identical assembly and solver frames eagerly, in a graph and without the frontend."""

from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import sys

import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph import device_bsr_assembly as ex
from tests import test_utils
from tests.python.aot.solvers.aot_device_bsr_assembly_probe import FRAMES, INPUTS, SOLVE, check_frame


def record(module, name, *, short=False, double=False):
    solve = name == "solve"
    a, extents = ex.buffers(solve=solve, dtype=ti.f64 if double else ti.f32, scalar_capacity=18 if short else None)
    frames = SOLVE if solve else ("base", "changed", "base") if short else FRAMES

    def exercise(run):
        for frame in frames:
            ex.load_frame(a, frame)
            before = [a[k].to_numpy().tobytes() for k in INPUTS]
            run()
            assert before == [a[k].to_numpy().tobytes() for k in INPUTS]
            check_frame(frame, {k: v.to_numpy().reshape(-1).tolist() for k, v in a.items()}, double=double)

    exercise(lambda: ex.assemble(a, extents))
    builder = ti.graph.GraphBuilder()
    ex.assemble(a, extents, builder)
    definition = builder.freeze()
    with closing(definition.compile()) as graph:
        bound = graph.bind({})
        exercise(lambda: graph.submit(bound).wait())
        print("JIT", ti.cfg.arch.name, name, [s.last_path for s in graph.execution_stats().segments])
        plan = module.add_execution_plan(name, graph, source_bindings=a)
        rules = json.loads(plan.to_json())["constraints"]
        layouts = {r["array"]: r for r in rules if r["kind"] == "array_layout"}
        shape = [2, 2 if solve else 3]
        for key in ("values", "blocks"):
            assert layouts[key]["element_shape"] == shape
            assert layouts[key]["record_bytes"] == shape[0] * shape[1] * (8 if double else 4)
        for key in ("values", "blocks", "entries", "ptr"):
            assert layouts[key]["exact_shape"] == list(a[key].shape)
    if not short and not double:
        recipe = definition.select_execution_recipe(binding_reuse="prefer")
        with definition.materialize(recipe) as instance:
            exercise(lambda: instance.executor.run({}))
            print("SELECTED", ti.cfg.arch.name, name, recipe.manifest.is_baseline)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_device_bsr_assembly(tmp_path):
    assert ex.FRAMES == FRAMES
    arch = ti.cfg.arch.name
    paths = [tmp_path / "assembly.tcm", tmp_path / "short.tcm"]
    module = ti.aot.Module()
    record(module, "products")
    record(module, "solve")
    module.archive(str(paths[0]))
    short = ti.aot.Module()
    record(short, "products", short=True)
    short.archive(str(paths[1]))
    caps = ["spirv_has_int64", "spirv_has_float64"] if ti.cfg.arch == ti.vulkan else []
    available = ti.lang.impl.get_runtime().prog.get_device_caps()
    if all(available.get(cap) for cap in caps):
        paths.append(tmp_path / "wide.tcm")
        wide = ti.aot.Module(caps=caps)
        record(wide, "solve", double=True)
        wide.archive(str(paths[-1]))
    print("WIDE", arch, {cap: available.get(cap) for cap in caps})
    ti.reset()
    probe = Path(__file__).with_name("aot_device_bsr_assembly_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, *map(str, paths)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    print(result.stdout)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
