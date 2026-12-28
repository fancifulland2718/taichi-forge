"""One recording and one archive per backend, with capacity changes and rejection before writes."""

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
from taichi_forge.examples.graph import tensor_arrays as ex
from tests import test_utils


def snapshot(*groups):
    return [v.to_numpy().tobytes() for group in groups for v in group.values() if hasattr(v, "to_numpy")]


def reject(graph, binding, args, pattern, *owners):
    before = snapshot(args, *owners)
    for invoke in (graph.bind, binding.update, graph.run, graph.submit):
        with pytest.raises(ti.TaichiRuntimeError, match=pattern):
            invoke(args)
        assert snapshot(args, *owners) == before


def paths(graph, name):
    print("JIT", ti.cfg.arch.name, name, [s.last_path for s in graph.execution_stats().segments])


def check_particles(graph, d):
    a, b = ex.buffers(2), ex.buffers(5, 5)
    bound = graph.bind(a)
    for args, idle, frame, mid, dst in (
        (a, b, 1, [[1, 1], [2, 8]], [[3, -2], [18, 2]]),
        (b, a, 1, [[6, 1], [2, 8]], [[8, -17], [18, 2]]),
        (a, b, 2, [[3, 0], [22, 7]], [[3, -9], [36, -59]]),
    ):
        saved = snapshot(idle)
        bound.update(args)
        if args is b:
            for key, value, reason in (
                ("C", ti.Vector.ndarray(4, ti.f32, 5), "C.*element shape"),
                ("C", ti.Matrix.ndarray(2, 2, ti.i32, 5), "C.*dtype"),
                ("C", ti.Matrix.ndarray(2, 2, ti.f32, 1), "C.*minimum.*2"),
                ("v", ti.Vector.ndarray(3, ti.f32, 5), "v.*element shape"),
                ("mid", d, "disjoint.*mid"),
                ("mid", args["v"], "disjoint.*mid"),
            ):
                bad = dict(args, frame=a["frame"], **{key: value})
                reject(graph, bound, bad, reason, a, b, dict(offsets=d))
        graph.submit(bound).wait()
        paths(graph, "particles")
        tail = [[42, 42]]*(args["mid"].shape[0]-2)
        np.testing.assert_array_equal(args["mid"].to_numpy(), mid + tail)
        np.testing.assert_array_equal(args["dst"].to_numpy(), dst + tail)
        assert args["frame"][0] == frame
        assert snapshot(idle) == saved


def check_tile(graph):
    a, b = ex.cells(3), ex.cells(4)
    bound = graph.bind(a)
    for args in (a, b, a):
        bound.update(args)
        if args is b:
            reject(graph, bound, dict(b, grid=ti.Vector.ndarray(3, ti.i32, (3, 2))), "grid.*minimum.*2, 3", a, b)
            reject(graph, bound, dict(b, samples=ti.Vector.ndarray(3, ti.i32, 7)), "samples.*exact.*6", a, b)
        graph.submit(bound).wait()
        paths(graph, "tile")
        np.testing.assert_array_equal(args["samples"].to_numpy(), args["grid"].to_numpy()[:, :3].reshape(6, 3))
    assert (a["frame"][0], b["frame"][0]) == (2, 1)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_tensor_contracts(tmp_path):
    d, plain, grid = ex.offsets(), ex.buffers(2), ex.cells(4)
    ex.affine(plain["v"], plain["C"], d, plain["mid"])
    ex.consume(plain["mid"], plain["dst"])
    ex.gather(grid["grid"], grid["samples"])
    np.testing.assert_array_equal(plain["mid"].to_numpy(), [[1, 1], [2, 8]])
    np.testing.assert_array_equal(plain["dst"].to_numpy(), [[3, -2], [18, 2]])
    np.testing.assert_array_equal(grid["samples"].to_numpy(), grid["grid"].to_numpy()[:, :3].reshape(6, 3))

    module = ti.aot.Module()
    definition = ex.particles(d).freeze()
    with closing(definition.compile()) as graph:
        check_particles(graph, d)
        module.add_execution_plan("particles", graph, source_bindings={"offsets": d})
    selected = definition.select_execution_recipe(binding_reuse="prefer")
    print("SELECTION", ti.cfg.arch.name, selected.manifest.is_baseline)
    with definition.materialize(selected) as instance:
        check_particles(instance.executor, d)
    with closing(ex.tile().compile()) as graph:
        check_tile(graph)
        module.add_execution_plan("tile", graph)
    path = tmp_path / "tensors.tcm"
    module.archive(str(path))
    with ZipFile(path) as archive:
        rules = json.loads(archive.read("executions/particles.json"))["constraints"]
        pairs = {(r["left"], r["right"]) for r in rules if r["kind"] == "disjoint"}
        assert pairs == {("mid", "offsets"), ("mid", "v"), ("dst", "mid")}
        layouts = {r["array"]: r for r in rules if r["kind"] == "array_layout"}
        assert layouts["offsets"]["exact_shape"] == [2]
        assert layouts["C"]["minimum_shape"] == [2]
        assert layouts["C"]["element_shape"] == [2, 2]
        assert (layouts["C"]["record_bytes"], layouts["C"]["alignment"]) == (16, 4)
        tile = json.loads(archive.read("executions/tile.json"))["constraints"]
        samples = next(r for r in tile if r.get("array") == "samples")
        assert (samples["record_bytes"], samples["alignment"]) == (12, 4)
    arch = ti.cfg.arch.name
    ti.reset()
    probe = Path(__file__).with_name("aot_tensor_arrays_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(path)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    print(result.stdout)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
