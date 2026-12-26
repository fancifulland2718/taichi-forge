"""Export ordered f64 sums before and after replay, without running on export."""

from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pytest
import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph.ordered_sum import build_graph
from tests import test_utils
from tests.python.aot.algorithms.aot_ordered_sum_probe import KEYS, VALUES, expected


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_ordered_sum_round_trip(tmp_path):
    arch = ti.cfg.arch.name
    caps = ["spirv_has_int64", "spirv_has_float64"] if ti.cfg.arch == ti.vulkan else []
    if caps and not all(ti.lang.impl.get_runtime().prog.get_device_caps().get(cap) for cap in caps):
        pytest.skip("Vulkan ordered f64 needs shaderInt64 and shaderFloat64")
    graph, fixed = build_graph()
    path = tmp_path / "ordered.tcm"
    with closing(graph):
        fixed["keys"].from_numpy(np.array(KEYS, np.int32))
        fixed["values"].from_numpy(np.array(VALUES, np.float64))
        fixed["accumulated"].from_numpy(np.array([10, 11, 12, 13], np.float64))
        fixed["groups"].fill(42)
        bound = graph.bind({})
        for step in range(3):
            if step < 2:
                before = {k: v.to_numpy().tobytes() for k, v in fixed.items()}
                module = ti.aot.Module(caps=caps)
                plan = module.add_execution_plan("ordered", graph, source_bindings=fixed)
                ops = json.loads(plan.to_json())["operations"]
                assert [o["kind"] for o in ops] == ["kernel"] * 4
                assert ops[0]["arguments"] == ["keys", "values", "accumulated"]
                assert ops[1]["arguments"] == ["groups"]
                assert ops[2]["arguments"] == ["keys", "values", "groups"]
                assert before == {k: v.to_numpy().tobytes() for k, v in fixed.items()}
                if step == 1:
                    module.archive(str(path))
            else:
                fixed["keys"].fill(-1)
            graph.submit(bound).wait()
            for name, result in expected(step).items():
                assert fixed[name].to_numpy().tolist() == result
    if caps:
        with zipfile.ZipFile(path) as archive:
            required = {item["key"] for item in json.loads(archive.read("metadata.json"))["required_caps"]}
            assert set(caps) <= required
            assert not any("atomic" in capability for capability in required)
    ti.reset()
    probe = Path(__file__).with_name("aot_ordered_sum_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(path)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_ordered_vulkan_export_requires_wide_types():
    caps = ti.lang.impl.get_runtime().prog.get_device_caps()
    if not (caps.get("spirv_has_int64") and caps.get("spirv_has_float64")):
        pytest.skip("Export requires a device supporting wide types")
    graph, fixed = build_graph()
    with closing(graph):
        fixed["groups"].fill(42)
        for only in ("spirv_has_float64", "spirv_has_int64"):
            with pytest.raises(RuntimeError, match="not supported|requires|capabilit"):
                ti.aot.Module(caps=[only]).add_execution_plan("bad", graph, source_bindings=fixed)
            assert fixed["groups"].to_numpy().tolist() == [42] * 4
