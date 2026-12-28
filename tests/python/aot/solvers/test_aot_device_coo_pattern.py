"""Run identical split-pattern frames eagerly, in graphs and with only the Runtime."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph import device_coo_pattern as ex
from tests import test_utils
from tests.python.aot.solvers.aot_device_coo_pattern_probe import exercise


def record(module, case, double=False):
    dtype = ti.f64 if double else ti.f32
    a, extents = ex.buffers(case, dtype)
    sets = [a]
    if case == "block":
        other, _ = ex.buffers(case, dtype)
        sets.append(dict(a, **{k: other[k] for k in ("compressed", "y", "updated", "checked")}))

    def run(plans=None):
        def submit(stage, index, data):
            for key, values in data.items():
                host = a[key].to_numpy()
                payload = np.array(values, dtype=host.dtype)
                # Host float conversion can flush the minimum f32 subnormal.
                tiny = [i for i, v in enumerate(values) if v == 2**-149]
                if tiny:
                    payload.view(np.uint32)[tiny] = 1
                a[key].from_numpy(payload.reshape(host.shape))
                if tiny:
                    assert (a[key].to_numpy().view(np.uint32).reshape(-1)[tiny] == 1).all()
            before = {k: a[k].to_numpy().tobytes() for k in data}
            if plans is None:
                ex.record(sets[index], extents, stage)
            else:
                graph, bound = plans[0 if stage == "build" else 1+index]
                graph.submit(bound).wait()
            assert before == {k: a[k].to_numpy().tobytes() for k in data}

        exercise(case, double, submit, lambda i, k: sets[i][k].to_numpy().reshape(-1).tolist())

    run()
    with ExitStack() as stack:
        plans = [ex.compile_plan(a, extents, case, "build", stack, module)]
        for i, arrays in enumerate(sets):
            plans.append(ex.compile_plan(arrays, extents, case, "update", stack, None if i else module))
        run(plans)
        for i, (graph, _) in enumerate(plans):
            print("JIT", ti.cfg.arch.name, case, i, [s.last_path for s in graph.execution_stats().segments])


def check_archive(path, cases):
    import zipfile

    with zipfile.ZipFile(path) as archive:
        for case in cases:
            for stage in ("build", "update"):
                plan = json.loads(archive.read(f"executions/{case}_{stage}.json"))
                layouts = {r["array"]: r for r in plan["constraints"] if r["kind"] == "array_layout"}
                assert set(ex.SHARED) <= layouts.keys() and layouts["targets"]["exact_shape"] == [6]
                if stage == "build":
                    assert set(layouts) == set(ex.SHARED + ex.COORDINATES)
                    assert all(x["dtype"] == "i32" for x in layouts.values())
                else:
                    assert not set(ex.COORDINATES).intersection(layouts)
                    assert layouts["values"]["exact_shape"] == [6] and layouts["compressed"]["exact_shape"] == [4]
                    axes = {"block": [2, 3], "scalar": [], "solve": [2, 2]}[case]
                    assert layouts["values"]["element_shape"] == layouts["compressed"]["element_shape"] == axes
                print("PORTS", case, stage, sorted(layouts))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_device_coo_pattern(tmp_path):
    arch = ti.cfg.arch.name
    paths = [tmp_path / "pattern.tcm"]
    module = ti.aot.Module()
    for case in ex.CASES:
        record(module, case)
    module.archive(str(paths[0]))
    check_archive(paths[0], ex.CASES)
    caps = ["spirv_has_int64", "spirv_has_float64"] if ti.cfg.arch == ti.vulkan else []
    available = ti.lang.impl.get_runtime().prog.get_device_caps()
    if all(available.get(cap) for cap in caps):
        paths.append(tmp_path / "wide.tcm")
        wide = ti.aot.Module(caps=caps)
        for case in ("scalar", "solve"):
            record(wide, case, double=True)
        wide.archive(str(paths[-1]))
        check_archive(paths[-1], ("scalar", "solve"))
    print("WIDE", arch, {cap: available.get(cap) for cap in caps})
    ti.reset()
    probe = Path(__file__).with_name("aot_device_coo_pattern_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, *map(str, paths)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    print(result.stdout)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
