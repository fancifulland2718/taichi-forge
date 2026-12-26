"""Accumulate and regroup the same f64 records, then consume both on device."""

import argparse
from contextlib import closing

import numpy as np
import taichi_forge as ti


@ti.kernel
def difference(
    accumulated: ti.types.ndarray(ti.f64, 1),
    groups: ti.types.ndarray(ti.f64, 1),
    previous: ti.types.ndarray(ti.f64, 1),
):
    for i in previous:
        previous[i] = accumulated[i] - groups[i]


def build_graph():
    fixed = dict(values=ti.ndarray(ti.f64, 6), keys=ti.ndarray(ti.i32, 6))
    fixed.update({name: ti.ndarray(ti.f64, 4) for name in ("accumulated", "groups", "previous")})
    sequence = ti.algorithms.primitive_sequence()
    sequence.scatter_add(fixed["values"], fixed["keys"], fixed["accumulated"], method="ordered")
    sequence.grouped_reduce(fixed["keys"], fixed["values"], fixed["groups"], method="ordered")
    builder = ti.graph.GraphBuilder()
    builder.append_native(sequence)
    builder.dispatch(difference, fixed["accumulated"], fixed["groups"], fixed["previous"])
    return builder.compile(), fixed


def run(archive=None):
    graph, fixed = build_graph()
    frames = []
    with closing(graph):
        fixed["values"].from_numpy(np.array([1, 99, 2**-33, -3, 88, -1], np.float64))
        fixed["keys"].from_numpy(np.array([2, -1, 2, 0, 4, 2], np.int32))
        fixed["accumulated"].from_numpy(np.array([10, 11, 12, 13], np.float64))
        fixed["groups"].fill(42)
        if archive:
            caps = ["spirv_has_int64", "spirv_has_float64"] if ti.cfg.arch == ti.vulkan else []
            module = ti.aot.Module(caps=caps)
            module.add_execution_plan("ordered", graph, source_bindings=fixed)
            module.archive(str(archive))
        bound = graph.bind({})
        for step in range(3):
            if step == 2:
                fixed["keys"].fill(-1)
            graph.submit(bound).wait()
            data = {key: fixed[key].to_numpy().tolist() for key in ("accumulated", "groups", "previous")}
            frames.append((step, data, tuple(s.last_path for s in graph.execution_stats().segments)))
    return frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, offline_cache=False)
    for step, result, paths in run(args.archive):
        print(step, result, paths)
