"""Explicit pairs survive recipe selection, live replay, export and independent rebinding."""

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
from taichi_forge.examples.graph import array_disjoint as ex
from tests import test_utils


def snapshot(buffers):
    return {k: buf.to_numpy().tobytes() for k, buf in buffers.items()}


def paths(graph, name):
    print("JIT", ti.cfg.arch.name, name, [s.last_path for s in graph.execution_stats().segments])


def rotation_ports():
    shared = ti.ndarray(ti.i32, 4)
    return dict(a=shared, b=ti.ndarray(ti.i32, 4), c=shared, marker=ti.ndarray(ti.i32, 4))


def check_rotation(graph):
    first, second = rotation_ports(), rotation_ports()
    binding = graph.bind(first)
    for shift, ports, idle in ((0, first, second), (2, second, first), (1, first, second)):
        saved = snapshot(idle)
        data = np.array([2, 5, 7, 11], np.int32) + shift
        ports["a"].from_numpy(data)
        ports["marker"].fill(-1)
        before = snapshot(ports)
        for target, source in (("c", "marker"), ("c", "b"), ("b", "a")):
            bad = dict(ports, **{target: ports[source]})
            for invoke in (graph.bind, graph.run, graph.submit, binding.update):
                with pytest.raises(ti.TaichiRuntimeError, match="disjoint") as failure:
                    invoke(bad)
                assert target in str(failure.value) and source in str(failure.value)
                assert snapshot(ports) == before
        if shift:
            binding.update(ports)
        graph.submit(binding).wait()
        paths(graph, "rotate")
        expected = np.roll(data, -1)
        np.testing.assert_array_equal(ports["b"].to_numpy(), expected)
        np.testing.assert_array_equal(ports["c"].to_numpy(), expected*2 + 1)
        np.testing.assert_array_equal(ports["marker"].to_numpy(), [40, 41, 42, 43])
        assert snapshot(idle) == saved


def check_solver(graph, a):
    outputs = [a["injections"], ti.ndarray(ti.f32, 18)]
    binding = graph.bind(dict(injections=outputs[0]))
    for shift, index in ((0, 0), (2, 1), (1, 0)):
        saved = outputs[1-index].to_numpy().tobytes()
        ex.batch.upload(a, ex.frame(shift))
        a["counts"].fill(-1)
        a["reaction"].fill(27)
        before = snapshot(a)
        for key in ("reaction", "x"):
            for invoke in (graph.bind, graph.run, graph.submit, binding.update):
                with pytest.raises(ti.TaichiRuntimeError, match="disjoint.*injections"):
                    invoke(dict(injections=a[key]))
                assert snapshot(a) == before
        if shift:
            binding.update(injections=outputs[index])
        graph.submit(binding).wait()
        paths(graph, "reactions")
        np.testing.assert_array_equal(a["status"].to_numpy(), [0]*3)
        np.testing.assert_allclose(a["reaction"].to_numpy(), [-5-shift] + [0]*11 + [3, -4] + [0]*4, atol=1e-4)
        np.testing.assert_allclose(outputs[index].to_numpy(), [-5-shift] + [0]*11 + [-1] + [0]*5, atol=1e-4)
        assert outputs[1-index].to_numpy().tobytes() == saved


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_explicit_pairs(tmp_path):
    ordinary = rotation_ports()
    ordinary["a"].from_numpy(np.array([2, 5, 7, 11], np.int32))
    ex.stamp(ordinary["marker"])
    ex.rotate(ordinary["a"], ordinary["b"])
    ex.scale(ordinary["b"], ordinary["c"])
    np.testing.assert_array_equal(ordinary["b"].to_numpy(), [5, 7, 11, 2])
    np.testing.assert_array_equal(ordinary["c"].to_numpy(), [11, 15, 23, 5])

    path = tmp_path / "pairs.tcm"
    module = ti.aot.Module()
    definition = ex.rotation().freeze()
    selected = definition.select_execution_recipe(binding_reuse="prefer")
    print("SELECTION", ti.cfg.arch.name, selected.manifest.is_baseline)
    with definition.materialize(selected) as chosen:
        check_rotation(chosen.executor)
    with closing(definition.compile()) as graph:
        check_rotation(graph)
        module.add_execution_plan("rotate", graph)
    a = ex.buffers()
    for fixed in (False, True):
        with closing(ex.reaction_graph(a, fixed_output=fixed).compile()) as graph:
            if not fixed:
                check_solver(graph, a)
            module.add_execution_plan("fixed" if fixed else "reactions", graph,
                                      source_bindings=ex.source_bindings(a, fixed_output=fixed))
    module.archive(str(path))

    def pairs(name):
        doc = json.loads(archive.read(f"executions/{name}.json"))
        return {tuple(sorted((r["left"], r["right"]))) for r in doc["constraints"] if r["kind"] == "disjoint"}

    with ZipFile(path) as archive:
        assert pairs("rotate") == {("a", "b"), ("b", "c"), ("c", "marker")}
        for name, output in (("fixed", "totals"), ("reactions", "injections")):
            rules = pairs(name)
            assert {other for rule in rules if output in rule for other in rule if other != output} == {
                "support", "potential"
            }
            assert ("exchange", "support") in rules

    arch = ti.cfg.arch.name
    ti.reset()
    probe = Path(__file__).with_name("aot_array_disjoint_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(path), "all"],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    print(result.stdout)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
