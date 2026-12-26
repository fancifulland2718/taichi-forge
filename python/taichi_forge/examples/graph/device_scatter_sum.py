"""Scatter mass and momentum to targets, then gather velocities per record."""

import argparse
from contextlib import closing

import numpy as np
import taichi_forge as ti


@ti.kernel
def produce(
    request: ti.types.ndarray(ti.i32, 1),
    records: ti.types.ndarray(ti.i32, 1),
    targets: ti.types.ndarray(ti.i32, 1),
    indices: ti.types.ndarray(ti.i32, 1),
    mass: ti.types.ndarray(ti.f32, 1),
    momentum: ti.types.ndarray(ti.f32, 1),
):
    for _ in range(1):
        ti.device_extent_publish(records, 4, request[0])
        ti.device_extent_publish(targets, 7, request[1])
        # Slot 4 can be an ignored tail entry, an invalid target or a live one.
        indices[0], indices[1], indices[2], indices[3] = 3, 0, 3, 4
        mass[0], mass[1], mass[2], mass[3] = 2.0, 1.0, 3.0, 4.0
        momentum[0], momentum[1], momentum[2], momentum[3] = 6.0, -2.0, 3.0, -12.0


@ti.kernel
def velocities(
    mass: ti.types.ndarray(ti.f32, 1),
    momentum: ti.types.ndarray(ti.f32, 1),
    state: ti.types.ndarray(ti.i32, 1),
    output: ti.types.ndarray(ti.f32, 1),
):
    for i in output:
        speed = 0.0
        if i < ti.device_extent_count(state) and mass[i] > 0.0:
            speed = momentum[i] / mass[i]
        output[i] = speed


def build_graph():
    records, targets = ti.DeviceExtent(4), ti.DeviceExtent(7)
    summed, sampled = ti.DeviceExtent(7), ti.DeviceExtent(4)
    fixed = dict(
        request=ti.ndarray(ti.i32, 2), records=records.state, targets=targets.state, summed=summed.state, sampled=sampled.state,
        indices=ti.ndarray(ti.i32, 4), status=ti.ndarray(ti.i32, 1), gather_status=ti.ndarray(ti.i32, 1),
        mass=ti.ndarray(ti.f32, 4), momentum=ti.ndarray(ti.f32, 4), total_mass=ti.ndarray(ti.f32, 7),
        total_momentum=ti.ndarray(ti.f32, 7), velocity=ti.ndarray(ti.f32, 7), samples=ti.ndarray(ti.f32, 4),
    )
    builder = ti.graph.GraphBuilder()
    builder.dispatch(
        produce, fixed["request"], records.state, targets.state, fixed["indices"], fixed["mass"], fixed["momentum"]
    )
    builder.device_scatter_sum(
        (fixed["mass"], fixed["momentum"]), fixed["indices"], (fixed["total_mass"], fixed["total_momentum"]),
        summed, fixed["status"], contribution_extent=records, target_extent=targets,
    )
    builder.dispatch(velocities, fixed["total_mass"], fixed["total_momentum"], summed.state, fixed["velocity"])
    builder.device_gather(
        fixed["velocity"], fixed["indices"], fixed["samples"], sampled, fixed["gather_status"],
        source_extent=summed, index_extent=records,
    )
    return builder.compile(), fixed


def run(archive=None):
    graph, fixed = build_graph()
    frames = []
    with closing(graph):
        if archive:
            module = ti.aot.Module()
            module.add_execution_plan("transfer", graph, source_bindings=fixed)
            module.archive(str(archive))
        bound = graph.bind({})
        for counts in ((3, 4), (4, 4), (4, 5), (1, 4), (0, 4), (0, 0), (1, 0), (5, 4), (3, 4)):
            fixed["request"].from_numpy(np.array(counts, np.int32))
            graph.submit(bound).wait()
            data = {key: value.to_numpy().tolist() for key, value in fixed.items()}
            frames.append((counts, data, tuple(s.last_path for s in graph.execution_stats().segments)))
    return frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, offline_cache=False)
    for request, result, paths in run(args.archive):
        print(request, result, paths)
