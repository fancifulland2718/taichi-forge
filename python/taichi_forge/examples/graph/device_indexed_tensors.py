"""Scatter whole particle records, compute velocities and sample them in particle order."""

import argparse
from contextlib import closing

import numpy as np
import taichi_forge as ti


Vec = ti.types.vector(3, ti.f32)
Mat = ti.types.matrix(2, 2, ti.i32)
FRAMES = ((3, 4), (4, 4), (4, 5), (0, 4), (5, 4), (3, 4))


@ti.kernel
def publish(request: ti.types.ndarray(ti.i32, 1), records: ti.types.ndarray(ti.i32, 1),
            targets: ti.types.ndarray(ti.i32, 1)):
    ti.device_extent_publish(records, 4, request[0])
    ti.device_extent_publish(targets, 5, request[1])


@ti.kernel
def normalize(mass: ti.types.ndarray(ti.f32, 1), momentum: ti.types.ndarray(Vec, 1),
              summed: ti.types.ndarray(ti.i32, 1), velocity: ti.types.ndarray(Vec, 1)):
    for i in velocity:
        velocity[i] = ti.Vector.zero(ti.f32, 3)
        if i < ti.device_extent_count(summed) and mass[i] > 0:
            velocity[i] = momentum[i] / mass[i]


@ti.kernel
def apply(sample: ti.types.ndarray(Mat, 1), sampled: ti.types.ndarray(ti.i32, 1),
          result: ti.types.ndarray(ti.types.vector(2, ti.i32), 1), report: ti.types.ndarray(ti.i32, 1)):
    # Distinguish failure from a successful frame with no particles.
    report[0] = -1 if ti.device_extent_overflowed(sampled) else ti.device_extent_count(sampled)
    for i in result:
        result[i] = ti.Vector.zero(ti.i32, 2)
        if i < report[0]:
            result[i] = sample[i] @ ti.Vector([2, -1])


def buffers():
    records, targets = ti.DeviceExtent(4), ti.DeviceExtent(5)
    summed, sampled = ti.DeviceExtent(5), ti.DeviceExtent(4)
    arrays = dict(
        request=ti.ndarray(ti.i32, 2), records=records.state, targets=targets.state,
        summed=summed.state, sampled=sampled.state, indices=ti.ndarray(ti.i32, 4),
        mass=ti.ndarray(ti.f32, 4), momentum=ti.Vector.ndarray(3, ti.f32, 4), matrix=ti.Matrix.ndarray(2, 2, ti.i32, 4),
        total_mass=ti.ndarray(ti.f32, 5), total_momentum=ti.Vector.ndarray(3, ti.f32, 5),
        total_matrix=ti.Matrix.ndarray(2, 2, ti.i32, 5), velocity=ti.Vector.ndarray(3, ti.f32, 5),
        masses=ti.ndarray(ti.f32, 4), velocities=ti.Vector.ndarray(3, ti.f32, 4), matrices=ti.Matrix.ndarray(2, 2, ti.i32, 4),
        status=ti.ndarray(ti.i32, 1), gather_status=ti.ndarray(ti.i32, 1),
        result=ti.Vector.ndarray(2, ti.i32, 4), report=ti.ndarray(ti.i32, 1),
    )
    arrays["indices"].from_numpy(np.array([3, 0, 3, 4], np.int32))
    arrays["mass"].from_numpy(np.array([2, 1, 3, 4], np.float32))
    arrays["momentum"].from_numpy(np.array([[6, 2, -4], [-2, 1, 0], [3, -7, 9], [-12, 4, 8]], np.float32))
    arrays["matrix"].from_numpy(np.array([
        [[1, 2], [3, 4]], [[-1, 4], [2, 7]], [[0, -3], [5, 1]], [[2, 0], [7, 3]],
    ], np.int32))
    return arrays, (records, targets, summed, sampled)


def transfer(a, extents, builder=None):
    """Use exactly the same arrays for ordinary execution and recording."""
    records, targets, summed, sampled = extents
    ops = ti.algorithms if builder is None else builder
    dispatch = (lambda kernel, *args: kernel(*args)) if builder is None else builder.dispatch
    dispatch(publish, a["request"], records.state, targets.state)
    ops.device_scatter_sum(
        (a["mass"], a["momentum"], a["matrix"]), a["indices"],
        (a["total_mass"], a["total_momentum"], a["total_matrix"]), summed, a["status"],
        contribution_extent=records, target_extent=targets,
    )
    dispatch(normalize, a["total_mass"], a["total_momentum"], summed.state, a["velocity"])
    ops.device_gather(
        (a["total_mass"], a["velocity"], a["total_matrix"]), a["indices"],
        (a["masses"], a["velocities"], a["matrices"]), sampled, a["gather_status"],
        source_extent=summed, index_extent=records,
    )
    dispatch(apply, a["matrices"], sampled.state, a["result"], a["report"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, offline_cache=False)
    a, extents = buffers()
    builder = ti.graph.GraphBuilder()
    transfer(a, extents, builder)
    with closing(builder.compile()) as graph:
        if args.archive:
            module = ti.aot.Module()
            module.add_execution_plan("transfer", graph, source_bindings=a)
            module.archive(args.archive)
        bound = graph.bind({})
        for counts in FRAMES:
            a["request"].from_numpy(np.array(counts, np.int32))
            graph.submit(bound).wait()
            print(counts, "status", a["status"][0], a["gather_status"][0], "count", a["report"][0],
                  "velocity", a["velocities"].to_numpy()[0].tolist(), "result", a["result"].to_numpy()[0].tolist())


if __name__ == "__main__":
    main()
