"""Run identical BSR solve frames eagerly, in graphs and with only the Runtime."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph import device_bsr_elements as ex
from tests import test_utils
from tests.python.aot.solvers.aot_device_bsr_elements_probe import exercise


def record(module, d, m, rows, cap, double):
    a, extents = ex.buffers(d, m, rows, cap, ti.f64 if double else ti.f32)

    def run(plans=None):
        def submit(stage, data):
            for key, values in data.items():
                host = a[key].to_numpy()
                a[key].from_numpy(np.array(values, dtype=host.dtype).reshape(host.shape))
            before = {k: a[k].to_numpy().tobytes() for k in data}
            if plans is None:
                ex.record(a, extents, stage)
            else:
                graph, bound = plans[stage]
                graph.submit(bound).wait()
            assert before == {k: a[k].to_numpy().tobytes() for k in data}

        exercise(d, m, rows, cap, double, submit, lambda k: a[k].to_numpy().reshape(-1).tolist())

    run()
    with ExitStack() as stack:
        plans = {stage: ex.compile_plan(a, extents, stage, stack, module) for stage in ("build", "solve")}
        run(plans)
        for stage, (graph, _) in plans.items():
            print("JIT", ti.cfg.arch.name, d, m, stage, [s.last_path for s in graph.execution_stats().segments])


def export(path, caps=(), double=False):
    module = ti.aot.Module(caps=list(caps))
    for d, m, rows, cap in ex.CASES:
        record(module, d, m, rows, cap, double)
    module.archive(str(path))
    with zipfile.ZipFile(path) as archive:
        for d, m, rows, cap in ex.CASES:
            plan = json.loads(archive.read(f"executions/elements{d}_solve.json"))
            layouts = {r["array"]: r for r in plan["constraints"] if r["kind"] == "array_layout"}
            assert len(plan["operations"]) == 3
            assert not {"rows", "cols", "request", "ptr", "indices", "entries"}.intersection(layouts)
            slots = 2
            assert layouts["nodes"]["element_shape"] == [m] and layouts["nodes"]["exact_shape"] == [3]
            assert layouts["local_blocks"]["exact_shape"] == [3*m*(m+1)]
            assert layouts["local_loads"]["exact_shape"] == [6*m]
            assert layouts["blocks"]["element_shape"] == [d, d] and layouts["blocks"]["exact_shape"] == [slots*cap]
            assert layouts["blocks"]["record_bytes"] == d*d*(8 if double else 4)
            assert layouts["work"]["exact_shape"] == [slots*rows*(2*d+d*(d+1)//2)]
            for key in ("rhs", "x", "residual", "ax", "loads", "fixed", "prescribed", "reaction"):
                assert layouts[key]["element_shape"] == [d] and layouts[key]["exact_shape"] == [rows*slots]
            for key, length in (("targets", rows+3*m*m), ("columns", cap), ("offsets", rows+1), ("built", 1), ("active", slots)):
                assert layouts[key]["exact_shape"] == [length]
            print("PORTS", d, m, len(plan["operations"]), sorted(layouts))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_device_bsr_elements(tmp_path):
    arch = ti.cfg.arch.name
    paths = [tmp_path / "solve.tcm"]
    export(paths[0])
    caps = ["spirv_has_int64", "spirv_has_float64"] if ti.cfg.arch == ti.vulkan else []
    available = ti.lang.impl.get_runtime().prog.get_device_caps()
    if all(available.get(cap) for cap in caps):
        paths.append(tmp_path / "wide.tcm")
        export(paths[-1], caps, True)
    print("WIDE", arch, {cap: available.get(cap) for cap in caps})
    ti.reset()
    probe = Path(__file__).with_name("aot_device_bsr_elements_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, *map(str, paths)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    print(result.stdout)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
