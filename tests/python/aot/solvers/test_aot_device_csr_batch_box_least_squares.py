"""Verify rectangular fits with independent ordinary, Graph and Runtime submissions."""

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
from taichi_forge.examples.graph import device_csr_batch_box_least_squares as example
from taichi_forge_runtime.aot import AotError
from tests import test_utils
from tests.python.aot.solvers.aot_device_csr_batch_box_least_squares_probe import cases, check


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
def test_box_fit_plans(tmp_path, dtype):
    if dtype == "f64":
        require_double()
    path = tmp_path / "box_fit.tcm"
    caps = list(CAPS) if ti.cfg.arch == ti.vulkan and dtype == "f64" else []
    module = ti.aot.Module(caps=caps)
    a = example.buffers(getattr(ti, dtype))
    for buf in a.values():
        buf.fill(42)
    before = snapshot(a)
    with closing(example.build_graph(a)) as graph:
        bound = graph.bind({})
        module.add_execution_plan("box_fit", graph, source_bindings=a)
        module.archive(str(path))
        assert snapshot(a) == before
        for direct in (True, False):
            saved = [0.0] * 6
            a["saved"].fill(0)
            for label, data, codes in cases(dtype):
                example.upload(a, data)
                if direct:
                    example.apply(a)
                    ti.sync()
                else:
                    graph.submit(bound).wait()
                out = {k: v.to_numpy().tolist() for k, v in a.items()}
                check(label, data, codes, out, saved, dtype)
                saved = out["saved"]
    if ti.cfg.arch == ti.vulkan:
        with ZipFile(path) as archive:
            required = {item["key"] for item in json.loads(archive.read("metadata.json"))["required_caps"]}
            assert required.intersection(CAPS) == set(caps)
    arch = ti.cfg.arch.name
    ti.reset()
    probe = Path(__file__).with_name("aot_device_csr_batch_box_least_squares_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(path), dtype],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr


@test_utils.test(arch=ti.vulkan, default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_device_csr_batch_box_least_squares_vulkan_capabilities(tmp_path):
    require_double()
    arrays = example.buffers(ti.f64)
    path = tmp_path / "equations.tcm"
    with closing(example.build_graph(arrays)) as graph:
        for buf in arrays.values():
            buf.fill(42)
        before = snapshot(arrays)
        module = ti.aot.Module(caps=list(CAPS))
        module.add_execution_plan("box_fit", graph, source_bindings=arrays)
        module.archive(str(path))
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
def test_box_fit_rebind_and_constants(tmp_path):
    require_double()
    sizes = dict(shapes=4, states=4, row_offsets=4, column_indices=2, limit=2, status=2, iterations=2)
    floats = dict(values=2, lower=2, upper=2, scale=2, error=2, x=2, gradient=2, b=2, weights=2)
    ports = {k: ti.ndarray(ti.i32, n) for k, n in sizes.items()}
    ports.update({k: ti.ndarray(ti.f64, n) for k, n in floats.items()})
    path = tmp_path / "constants.tcm"
    module = ti.aot.Module(caps=list(CAPS) if ti.cfg.arch == ti.vulkan else [])
    edge = 1 + 2**-33
    variants = (("base", 1, 1), ("damped", 3, 1), ("equal", 1, edge))
    for name, mu, atol in variants:
        builder = ti.graph.GraphBuilder().device_csr_batch_box_least_squares(**ports, mu=mu, atol=atol)
        with closing(builder.compile()) as graph:
            module.add_execution_plan(name, graph, source_bindings=ports)
    module.archive(str(path))
    with ti.aot.borrow_runtime() as runtime, runtime.load_module(path) as loaded:
        a = {k: runtime.ndarray("i32", n) for k, n in sizes.items()}
        a.update({k: runtime.ndarray("f64", n) for k, n in floats.items()})
        for key, values in dict(
            states=[1, 0] * 2, shapes=[1, 1] * 2, row_offsets=[0, 1] * 2,
            column_indices=[0, 0], limit=[1, 0],
        ).items():
            a[key].write(array("i", values))
        for key in ("weights", "values"):
            a[key].write(array("d", [1, 1]))
        a["lower"].write(array("d", [0, 0]))
        a["upper"].write(array("d", [2, 2]))
        for name, mu, atol in variants:
            plan = loaded.execution_plan(name)
            for rhs in (edge, 2.0):
                b = runtime.ndarray("f64", 2)
                b.write(array("d", [rhs, edge]))
                a["status"].write(array("i", [42, 42]))
                with plan.prepare(loaded, dict(a, b=b)) as call:
                    assert a["status"].read() == array("i", [42, 42]).tobytes()
                    with call.submit() as ticket:
                        ticket.wait()
                    assert a["status"].read() == array("i", [0, int(edge > atol)]).tobytes()
                    assert a["iterations"].read() == array("i", [int(rhs > atol), 0]).tobytes()
                    result = array("d")
                    result.frombytes(a["x"].read())
                    expected = rhs / (1 + mu) if rhs > atol else 0.0
                    assert result[0] == pytest.approx(expected, rel=1e-14, abs=1e-14) and result[1] == 0


        # Two simultaneously prepared bindings may impose different locks.
        other = {k: runtime.ndarray("i32", n) for k, n in sizes.items()}
        other.update({k: runtime.ndarray("f64", n) for k, n in floats.items()})
        for key in sizes.keys() | floats.keys():
            if key != "b":
                other[key].write(a[key].read())
        for binding, lock in ((a, 0.25), (other, 1.5)):
            for key in ("lower", "upper"):
                binding[key].write(array("d", [lock, lock]))
            binding["b"].write(array("d", [2, 2]))
            binding["x"].write(array("d", [-1, -1]))
        plan = loaded.execution_plan("base")
        with plan.prepare(loaded, a) as left, plan.prepare(loaded, other) as right:
            for call, expected in ((left, -1), (right, 1.5), (left, 1.5)):
                with call.submit() as ticket:
                    ticket.wait()
                assert a["x"].read() == array("d", [0.25, 0.25]).tobytes()
                assert other["x"].read() == array("d", [expected, expected]).tobytes()
