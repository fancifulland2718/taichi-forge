"""The same bounded graph runs live and in a frontend-free consumer."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.graph import host_bounded
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_host_count_archive(tmp_path):
    artifact = tmp_path / "batch.tcm"
    host_bounded.run(artifact)
    arch = {ti.cpu: "cpu", ti.cuda: "cuda", ti.vulkan: "vulkan"}[ti.lang.impl.current_cfg().arch]
    ti.reset()
    result = subprocess.run(
        [sys.executable, "-S", str(Path(__file__).with_name("aot_host_bounded_probe.py")), arch, str(artifact)],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_shared_count_admission_and_raw_snapshot():
    @ti.kernel
    def add(n: ti.i32, x: ti.types.ndarray(ti.i32, 1)):
        for i in range(n):
            x[i] += n

    n = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "n", ti.i32)
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=1)
    builder = ti.graph.GraphBuilder()
    for _ in range(2):
        handle = builder.dispatch_bounded(add, n, x, count=n, capacity=int("513"))
    with pytest.raises(RuntimeError, match="changes capacity"):
        builder.dispatch_bounded(add, n, x, count=n, capacity=514)
    graph = builder.compile()
    output = ti.ndarray(ti.i32, shape=514)
    output.fill(0)
    try:
        for bad in (False, np.bool_(True), 0.5, 1 << 31, np.int64(-(1 << 31) - 1)):
            with pytest.raises(RuntimeError, match="integer|i32"):
                graph.run(dict(n=bad, x=output))
        assert not output.to_numpy().any()
        for raw in (np.int32(512), 514):
            graph.run(dict(n=raw, x=output))
            assert handle.snapshot(raw).overflow == (raw > 513)
        assert output.to_numpy().tolist() == [2050] * 512 + [1026, 0]
        with pytest.raises(RuntimeError, match="add_graph"):
            ti.aot.Module().add_graph("unguarded", graph)
    finally:
        graph.close()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_host_count_checks_every_compiled_parameter(tmp_path):
    from taichi_forge_runtime.aot import AotError, ExecutionPlan, Runtime

    @ti.kernel
    def wrong(n: ti.f32, x: ti.types.ndarray(ti.i32, 1)):
        x[0] = ti.cast(n, ti.i32)

    module = ti.aot.Module()
    module.add_kernel(wrong)
    artifact = tmp_path / "wrong.tcm"
    module.archive(str(artifact))
    plan = ExecutionPlan(
        [dict(kind="kernel", entry="wrong", arguments=["n", "x"])],
        constraints=[dict(kind="bounded_count", count="n", capacity=1)],
    )
    with Runtime("cpu") as runtime:
        loaded = runtime.load_module(artifact)
        args = dict(n=3, x=runtime.ndarray("i32", 1))
        for mutable in ((), ("n",)):
            with pytest.raises(AotError, match="kernel ABI requires i32"):
                plan.prepare(loaded, args, mutable_parameters=mutable)


def test_host_count_constraint_version_and_scope():
    operations = [dict(kind="kernel", entry="consume", arguments=["n", "x"])]
    bound = dict(kind="bounded_count", count="n", capacity=65)
    assert json.loads(ti.aot.ExecutionPlan(operations).to_json())["version"] == 1
    plan = ti.aot.ExecutionPlan(operations, constraints=[bound])
    document = json.loads(plan.to_json())
    assert document["version"] == 30
    with pytest.raises(ValueError, match="version 30"):
        ti.aot.ExecutionPlan.from_json(json.dumps(dict(document, version=29)))
    for bad in (0, -1, 1 << 31, 1.5, True):
        with pytest.raises(ValueError, match="capacity"):
            ti.aot.ExecutionPlan(operations, constraints=[dict(bound, capacity=bad)])
    for bad in ([bound, bound], [bound, dict(bound, capacity=1)], [dict(bound, count="unused")]):
        with pytest.raises(ValueError):
            ti.aot.ExecutionPlan(operations, constraints=bad)
    with pytest.raises(ValueError, match="flat ordinary"):
        ti.aot.ExecutionPlan(operations, constraints=[bound], initialization=operations)
    with pytest.raises(ValueError, match="flat ordinary"):
        ti.aot.ExecutionPlan(operations + [dict(kind="fill32", destination="x", value=0)], constraints=[bound])
