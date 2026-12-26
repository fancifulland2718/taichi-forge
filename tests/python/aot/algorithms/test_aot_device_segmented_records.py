"""Verify record selection and history across successful and rejected frames."""

from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest
import taichi_forge as ti
import taichi_forge_runtime
from taichi_forge.examples.graph import device_segmented_records as example
from taichi_forge_runtime.aot import AotError
from tests import test_utils
from tests.python.aot.algorithms.aot_device_segmented_records_probe import (
    ID_LAYOUT, INTEGER_LAYOUT, cases, check, integer_case,
)


CAPS = ("spirv_has_float64", "spirv_has_int64")


def require_double():
    if ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not all(caps.get(key) for key in CAPS):
            pytest.skip("Vulkan f64 arrays need shaderFloat64 and shaderInt64")


def snapshot(arrays):
    return {k: v.to_numpy().tobytes() for k, v in arrays.items()}


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_device_segmented_records_export(tmp_path):
    require_double()
    path = tmp_path / "records.tcm"
    a, extents = example.buffers()
    for buf in a.values():
        buf.fill(42)
    before = snapshot(a)
    with closing(example.build_graph(a, extents)) as graph:
        bound = graph.bind({})
        example.export(graph, a, path)
        assert snapshot(a) == before
        for direct in (True, False):
            saved = {}, [0, 0, 0]
            for key in ("previous", "previous_offsets", "previous_ids", "history"):
                a[key].fill(0)
            for name, data, error in cases():
                example.upload(a, data)
                if direct:
                    example.apply(a, extents)
                    ti.sync()
                else:
                    graph.submit(bound).wait()
                out = {k: v.to_numpy().tolist() for k, v in a.items()}
                saved = check(name, data, error, out, saved)
    run_probe(path, "records")


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_integer_plans(tmp_path):
    caps = []
    if ti.cfg.arch == ti.vulkan:
        if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_int64"):
            pytest.skip("Vulkan 64-bit IDs need shaderInt64")
        caps = ["spirv_has_int64"]
    path = tmp_path / "integers.tcm"
    module = ti.aot.Module(caps=caps)
    plans = [set(), set(), set()]
    for dtype, host in ((ti.i64, np.int64), (ti.u64, np.uint64)):
        a = {k: ti.ndarray(ti.i32, n) for k, n in INTEGER_LAYOUT.items()}
        a.update({k: ti.ndarray(dtype, n) for k, n in ID_LAYOUT.items()})
        src, merged, previous, selected = (ti.DeviceExtent(n) for n in (6, 5, 3, 4))
        a.update(source=src.state, merged=merged.state, previous=previous.state, selected=selected.state)

        def record(ops, largest):
            ops.device_segmented_coalesce(
                a["ids"], a["offsets"], a["values"], a["unique"], a["ends"], a["counts"], a["sums"],
                a["inverse"], a["merge_status"], extent=src, output_extent=merged,
            )
            ops.device_segmented_match(
                a["previous_ids"], a["previous_ends"], a["unique"], a["ends"], a["lookup"], a["reverse"],
                a["match_status"], previous_extent=previous, current_extent=merged,
            )
            ops.device_segmented_topk(
                a["unique"], a["ends"], a["indices"], a["selected_ends"], selected, a["select_status"],
                extent=merged, k=4, largest=largest,
            )

        for largest in (False, True):
            data, expected = integer_case(dtype == ti.i64, largest)
            for key, items in data.items():
                a[key].from_numpy(np.asarray(items, host if key in ID_LAYOUT else np.int32))
            before = snapshot(a)
            builder = ti.graph.GraphBuilder()
            record(builder, largest)
            with closing(builder.compile()) as graph:
                for ids, node in zip(plans, graph._spec.nodes):
                    ids.add(node.executable.graph_physical_plan_id)
                module.add_execution_plan(f"{dtype}_{int(largest)}", graph, source_bindings=a)
                bound = graph.bind({})
                assert snapshot(a) == before
                for direct in (True, False):
                    for key in a.keys() - data.keys():
                        a[key].fill(42)
                    if direct:
                        record(ti.algorithms, largest)
                        ti.sync()
                    else:
                        graph.submit(bound).wait()
                    assert {k: v.to_numpy().tolist() for k, v in a.items()} == expected
    assert [len(ids) for ids in plans] == [2, 2, 4]
    module.archive(str(path))
    if ti.cfg.arch == ti.vulkan:
        with ZipFile(path) as archive:
            required = {item["key"] for item in json.loads(archive.read("metadata.json"))["required_caps"]}
            assert "spirv_has_int64" in required and "spirv_has_float64" not in required
    run_probe(path, "integers")


def run_probe(path, kind):
    arch = ti.cfg.arch.name
    ti.reset()
    probe = Path(__file__).with_name("aot_device_segmented_records_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(path), kind],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr


@test_utils.test(arch=ti.vulkan, default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_device_segmented_records_vulkan_capabilities(tmp_path):
    require_double()
    arrays, extents = example.buffers()
    path = tmp_path / "records.tcm"
    with closing(example.build_graph(arrays, extents)) as graph:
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
