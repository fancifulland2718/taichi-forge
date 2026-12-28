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
from taichi_forge.examples.graph import array_shape as ex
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


def check_reactions(graph, arrays):
    ex.pairs.batch.upload(arrays, ex.pairs.frame())
    a, b = arrays["injections"], ti.ndarray(ti.f32, 23)
    short = ti.ndarray(ti.f32, 17)
    short.fill(-3)
    binding = graph.bind(dict(injections=a))
    for target, idle in ((a, b), (b, a), (a, b)):
        target.fill(42)
        arrays["counts"].fill(-1)
        arrays["reaction"].fill(27)
        saved = idle.to_numpy().tobytes()
        binding.update(injections=target)
        owners = dict(arrays, other=b)
        reject(graph, binding, dict(injections=short), "injections.*minimum.*18", owners)
        for key in ("reaction", "x"):
            reject(graph, binding, dict(injections=arrays[key]), "disjoint.*injections", owners)
        # Failed publications must leave the last valid version usable.
        graph.submit(binding).wait()
        paths(graph, "reactions")
        np.testing.assert_array_equal(arrays["status"].to_numpy(), [0]*3)
        np.testing.assert_allclose(arrays["reaction"].to_numpy(), [-5] + [0]*11 + [3, -4] + [0]*4, atol=1e-4)
        values = target.to_numpy()
        np.testing.assert_allclose(values[:18], [-5] + [0]*11 + [-1] + [0]*5, atol=1e-4)
        assert values[18:].tolist() == [42]*(len(values)-18)
        assert idle.to_numpy().tobytes() == saved


def check_bounded(graph):
    def group(nx, ny, tag):
        x, y, state = (ti.ndarray(ti.i32, n) for n in (nx, ny, 4))
        x.from_numpy(np.arange(1, 2*nx, 2, dtype=np.int32))
        y.fill(23)
        state.fill(0)
        return dict(x=x, y=y, state=state, tag=tag, n=0)

    a, b = group(65, 65, 11), group(72, 80, 12)
    bound = graph.bind(a)
    for args, idle, raw, frame in ((a, b, 33, 1), (b, a, 0, 1), (b, a, 70, 2), (a, b, 70, 2)):
        saved = snapshot(idle)
        bound.update(dict(args, n=raw))
        for key, size, mode in (("state", 5, "exact.*4"), ("state", 3, "exact.*4"),
                                ("x", 64, "minimum.*65"), ("y", 64, "minimum.*65")):
            bad = dict(args, **{key: ti.ndarray(ti.i32, size)})
            reject(graph, bound, bad, key + ".*" + mode, a, b)
        graph.submit(bound).wait()
        paths(graph, "batch")
        n = min(raw, 65)
        assert args["state"].to_numpy().tolist() == [2*n*n, n, args["tag"], frame]
        assert args["y"].to_numpy().tolist() == [2*i+1+n if i < n else -7 for i in range(args["y"].shape[0])]
        assert saved == snapshot(idle)


def check_tile(graph):
    def source(shape):
        data = ti.ndarray(ti.i32, shape)
        data.from_numpy(np.arange(np.prod(shape), dtype=np.int32).reshape(shape))
        return data

    args = dict(marker=ti.ndarray(ti.i32, 4), source=source((2, 3)), out=ti.ndarray(ti.i32, 6))
    graph.run(args)
    np.testing.assert_array_equal(args["out"].to_numpy(), list(range(6)))
    bound = graph.bind(args)
    for shape in ((1, 6), (3, 2)):
        args["marker"].fill(-3)
        reject(graph, bound, dict(args, source=source(shape)), "source.*minimum.*2, 3", args)
    for bad in (ti.ndarray(ti.f32, (2, 3)), ti.ndarray(ti.i32, 6)):
        reject(graph, bound, dict(args, source=bad), "source.*minimum.*2, 3", args)
    bound.update(source=source((2, 4)))
    graph.submit(bound).wait()
    paths(graph, "tile")
    np.testing.assert_array_equal(args["out"].to_numpy(), [0, 1, 2, 4, 5, 6])
    bound.update(args)
    graph.submit(bound).wait()
    np.testing.assert_array_equal(args["out"].to_numpy(), list(range(6)))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_shape_contracts(tmp_path):
    module = ti.aot.Module()
    arrays = ex.pairs.buffers()
    with closing(ex.reactions(arrays).compile()) as graph:
        check_reactions(graph, arrays)
        module.add_execution_plan("reactions", graph, source_bindings=ex.pairs.source_bindings(arrays))
    with closing(ex.bounded().compile()) as graph:
        check_bounded(graph)
        module.add_execution_plan("batch", graph)
    definition = ex.tile().freeze()
    with closing(definition.compile()) as graph:
        check_tile(graph)
        module.add_execution_plan("tile", graph)
    selected = definition.select_execution_recipe(binding_reuse="prefer")
    print("SELECTION", ti.cfg.arch.name, selected.manifest.is_baseline)
    with definition.materialize(selected) as instance:
        check_tile(instance.executor)
    path = tmp_path / "shapes.tcm"
    module.archive(str(path))
    with ZipFile(path) as archive:
        rules = json.loads(archive.read("executions/batch.json"))["constraints"]
        assert dict(kind="bounded_count", count="n", capacity=65) in rules
        layouts = {r["array"]: r for r in rules if r["kind"] == "array_layout"}
        assert layouts["state"]["exact_shape"] == [4]
        assert layouts["x"]["minimum_shape"] == layouts["y"]["minimum_shape"] == [65]
    arch = ti.cfg.arch.name
    ti.reset()
    probe = Path(__file__).with_name("aot_array_shape_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(path)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    print(result.stdout)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cleanup failed" not in result.stdout + result.stderr
