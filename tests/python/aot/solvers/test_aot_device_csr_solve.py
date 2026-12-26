"""Verify dynamic solves with independent ordinary, Graph and Runtime submissions."""

from array import array
from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest
import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph import device_csr_solve as example
from taichi_forge_runtime.aot import AotError
from tests import test_utils
from tests.python.aot.solvers.aot_device_csr_solve_probe import cases, check


CAPS = ("spirv_has_float64", "spirv_has_int64")


def require_double():
    if ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not all(caps.get(key) for key in CAPS):
            pytest.skip("Vulkan f64 arrays need shaderFloat64 and shaderInt64")


def snapshot(arrays):
    return {k: v.to_numpy().tobytes() for k, v in arrays.items()}


@pytest.mark.parametrize("dtype", ["f32", "f64"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_solve_plans(tmp_path, dtype):
    if dtype == "f64":
        require_double()
    path = tmp_path / "equations.tcm"
    caps = list(CAPS) if ti.cfg.arch == ti.vulkan and dtype == "f64" else []
    module = ti.aot.Module(caps=caps)
    a, source, matrix = example.buffers(getattr(ti, dtype))
    ids = set()
    for method in ("cg", "pcg", "bicgstab"):
        for buf in a.values():
            buf.fill(42)
        before = snapshot(a)
        with closing(example.build_graph(a, source, matrix, method)) as graph:
            ids.add(graph._spec.nodes[1].executable.graph_physical_plan_id)
            bound = graph.bind({})
            module.add_execution_plan(method, graph, source_bindings=a)
            assert snapshot(a) == before
            for direct in (True, False):
                saved = [0.0] * 3
                a["saved"].fill(0)
                for name, data, codes in cases(method, dtype):
                    example.upload(a, data)
                    if direct:
                        example.apply(a, source, matrix, method)
                        ti.sync()
                    else:
                        graph.submit(bound).wait()
                    out = {k: v.to_numpy().tolist() for k, v in a.items()}
                    check(name, data, codes, out, saved, dtype)
                    saved = out["saved"]
    assert len(ids) == 3
    before = snapshot(a)
    module.archive(str(path))
    assert snapshot(a) == before
    if ti.cfg.arch == ti.vulkan:
        with ZipFile(path) as archive:
            required = {item["key"] for item in json.loads(archive.read("metadata.json"))["required_caps"]}
            assert required.intersection(CAPS) == set(caps)
    arch = ti.cfg.arch.name
    ti.reset()
    probe = Path(__file__).with_name("aot_device_csr_solve_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(path), "all", dtype],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr


@test_utils.test(arch=ti.vulkan, default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_device_csr_solve_vulkan_capabilities(tmp_path):
    require_double()
    arrays, source, matrix = example.buffers()
    path = tmp_path / "equations.tcm"
    with closing(example.build_graph(arrays, source, matrix)) as graph:
        for buf in arrays.values():
            buf.fill(42)
        before = snapshot(arrays)
        example.export(graph, arrays, path)
        for key in CAPS:
            with pytest.raises(RuntimeError, match="not supported|requires|capabilit"):
                ti.aot.Module(caps=[key]).add_execution_plan("bad", graph, source_bindings=arrays)
        assert snapshot(arrays) == before

    # Demand a higher capability level in a copy, even on a capable device.
    with ZipFile(path) as archive:
        metadata = json.loads(archive.read("metadata.json"))
        required = {item["key"]: item for item in metadata["required_caps"]}
        for key in CAPS:
            assert required[key]["value"] == 1
            required[key]["value"] = 2
        incompatible = tmp_path / "incompatible.tcm"
        with ZipFile(incompatible, "w") as modified:
            for name in archive.namelist():
                modified.writestr(name, json.dumps(metadata) if name == "metadata.json" else archive.read(name))
    with ti.aot.borrow_runtime() as runtime:
        with pytest.raises(AotError) as err:
            runtime.load_module(incompatible)
        assert err.value.code == -10 and all(key in str(err.value) for key in CAPS)
        with runtime.load_module(path):
            pass


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_cold_bindings_and_tolerances(tmp_path):
    require_double()
    extent = ti.DeviceExtent(4)
    sizes = dict(row_offsets=2, column_indices=4, limit=1, status=1, iterations=1)
    floats = dict(values=4, workspace=4, x=1, residual=1, b=1)
    ports = {k: ti.ndarray(ti.i32, n) for k, n in sizes.items()}
    ports.update({k: ti.ndarray(ti.f64, n) for k, n in floats.items()})
    path = tmp_path / "cold.tcm"
    module = ti.aot.Module(caps=list(CAPS) if ti.cfg.arch == ti.vulkan else [])
    tests = (("above", 1.0, 1), ("equal", 1 + 2**-33, 0))
    for name, atol, _ in tests:
        builder = ti.graph.GraphBuilder().device_csr_solve(**ports, extent=extent, atol=atol)
        with closing(builder.compile()) as graph:
            module.add_execution_plan(name, graph, source_bindings=dict(ports, state=extent.state))
    module.archive(str(path))
    with ti.aot.borrow_runtime() as runtime, runtime.load_module(path) as loaded:
        a = {k: runtime.ndarray("i32", n) for k, n in dict(sizes, state=2).items()}
        a.update({k: runtime.ndarray("f64", n) for k, n in floats.items()})
        for k, values in dict(state=[1, 0], row_offsets=[0, 1], column_indices=[0, -1, -1, -1], limit=[0]).items():
            a[k].write(array("i", values))
        a["values"].write(array("d", [1, 0, 0, 0]))
        a["b"].write(array("d", [1 + 2**-33]))
        for name, _, expected in tests:
            plan = loaded.execution_plan(name)
            a["status"].write(array("i", [42]))
            with pytest.raises((AotError, ValueError, RuntimeError), match="disjoint|alias|overlap"):
                with plan.prepare(loaded, dict(a, workspace=a["values"])):
                    pass
            with plan.prepare(loaded, a) as call:
                assert a["status"].read() == array("i", [42]).tobytes()
                with call.submit() as ticket:
                    ticket.wait()
                assert a["status"].read() == array("i", [expected]).tobytes()
                assert a["residual"].read() == a["b"].read()
