"""Pool moving point features over occupied voxels and broadcast each mean."""

import argparse
from contextlib import closing, nullcontext

import numpy as np
import taichi_forge as ti


@ti.kernel
def publish(counts: ti.types.ndarray(ti.i32, 2), state: ti.types.ndarray(ti.i32, 1)):
    ti.device_extent_publish(state, 6, counts[0, 0])


@ti.kernel
def units(member_state: ti.types.ndarray(ti.i32, 1), weights: ti.types.ndarray(ti.f32, 1)):
    for i in range(weights.shape[0]):
        weights[i] = ti.cast(i < member_state[0] and member_state[1] == 0, ti.f32)


@ti.kernel
def normalize(group_state: ti.types.ndarray(ti.i32, 1), offsets: ti.types.ndarray(ti.i32, 1),
              forward: ti.types.ndarray(ti.i32, 1), sums: ti.types.ndarray(ti.f32, 2),
              means: ti.types.ndarray(ti.f32, 2)):
    for i, k in ti.ndrange(means.shape[0], means.shape[1]):
        means[i, k] = 0.0
        if forward[0] == 0 and group_state[1] == 0 and i < group_state[0]:
            means[i, k] = sums[i, k] / ti.cast(offsets[i + 1] - offsets[i], ti.f32)


def buffers(dim=2):
    rows, groups, members = ti.DeviceExtent(6), ti.DeviceExtent(4), ti.DeviceExtent(6)
    a = dict(
        counts=ti.ndarray(ti.i32, (1, 1)), prior=ti.ndarray(ti.i32, 1),
        state=rows.state, group_state=groups.state, member_state=members.state,
        positions=ti.ndarray(ti.f32, (6, dim)), groups=ti.ndarray(ti.i32, 6), sources=ti.ndarray(ti.i32, 6),
        keys=ti.ndarray(ti.i32, (6, dim + 1)), workspace=ti.ndarray(ti.i32, 18),
        unique=ti.ndarray(ti.i32, (4, dim + 1)), offsets=ti.ndarray(ti.i32, 5),
        members=ti.ndarray(ti.i32, 6), inverse=ti.ndarray(ti.i32, 6), weights=ti.ndarray(ti.f32, 6),
        x=ti.ndarray(ti.f32, (6, 2)), sums=ti.ndarray(ti.f32, (4, 2)),
        means=ti.ndarray(ti.f32, (4, 2)), out=ti.ndarray(ti.f32, (6, 2)),
        encoded=ti.ndarray(ti.i32, 1), grouped=ti.ndarray(ti.i32, 1),
        forward=ti.ndarray(ti.i32, 1), backward=ti.ndarray(ti.i32, 1),
    )
    return a, (rows, groups, members)


def apply(a, extents, builder=None, *, radius=0.75):
    rows, groups, members = extents
    geometry = ti.geometry if builder is None else builder
    algorithms = ti.algorithms if builder is None else builder
    multiply = ti.linalg if builder is None else builder

    def dispatch(kernel, *args):
        if builder is None:
            kernel(*args)
        else:
            builder.dispatch(kernel, *args)

    dispatch(publish, a["counts"], a["state"])
    geometry.device_voxel_keys(
        a["positions"], a["groups"], a["sources"], a["keys"], a["encoded"], a["workspace"],
        extent=rows, radius=radius, upstream_status=a["prior"],
    )
    algorithms.device_group_rows(
        a["keys"], a["unique"], a["offsets"], a["members"], a["inverse"], a["grouped"],
        extent=rows, group_extent=groups, member_extent=members, upstream_status=a["encoded"],
    )
    dispatch(units, a["member_state"], a["weights"])
    csr = a["offsets"], a["members"], a["weights"]
    multiply.device_csr_matmul(*csr, a["x"], a["sums"], a["forward"], extent=members, upstream_status=a["grouped"])
    dispatch(normalize, a["group_state"], a["offsets"], a["forward"], a["sums"], a["means"])
    multiply.device_csr_matmul(
        *csr, a["means"], a["out"], a["backward"], extent=members, transpose=True, upstream_status=a["forward"],
    )


def build_graph(a, extents):
    builder = ti.graph.GraphBuilder()
    apply(a, extents, builder)
    return builder.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--eager", action="store_true")
    mode.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, default_fp=ti.f32, fast_math=False)
    a, extents = buffers()
    with nullcontext() if args.eager else closing(build_graph(a, extents)) as graph:
        if graph is not None:
            if args.archive:
                caps = ["spirv_has_float64"] if ti.cfg.arch == ti.vulkan else []
                module = ti.aot.Module(caps=caps)
                module.add_execution_plan("pool", graph, source_bindings=a)
                module.archive(args.archive)
            bound = graph.bind({})
        a["groups"].from_numpy(np.array([7, 7, 7, -1, 7, 7], np.int32))
        a["sources"].from_numpy(np.array([9, 4, -3, 9, 12, 16], np.int32))
        a["x"].from_numpy(np.array([[2, 8], [6, 1], [10, -2], [8, 6], [4, 3], [9, 0]], np.float32))
        a["prior"].fill(0)
        for n, x in ((6, -1), (6, 0.5), (6, -1.25), (0, -1), (6, -1)):
            a["counts"].from_numpy(np.array([[n]], np.int32))
            points = [[-0.25, 0], [0.75, 0], [x, 0], [-0.25, 0], [0.25, 0], [1, 0]]
            a["positions"].from_numpy(np.array(points, np.float32))
            if graph is None:
                apply(a, extents)
                ti.sync()
            else:
                graph.submit(bound).wait()
            if a["backward"][0]:
                print("rejected", a["encoded"][0], a["grouped"][0], a["forward"][0], a["backward"][0])
                continue
            print("groups", a["group_state"][0], "members", a["members"].to_numpy().tolist())
            print("sums", *a["sums"].to_numpy()[:, 0], "broadcast", *a["out"].to_numpy()[:, 0])


if __name__ == "__main__":
    main()
