"""Pool source cells, find query neighbors by integer shifts and apply J and J transpose."""

import argparse
from contextlib import closing, nullcontext

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.graph.voxel_pool import normalize, units


@ti.kernel
def publish(counts: ti.types.ndarray(ti.i32, 2), rows: ti.types.ndarray(ti.i32, 1),
            query: ti.types.ndarray(ti.i32, 1)):
    ti.device_extent_publish(rows, 6, counts[0, 0])
    ti.device_extent_publish(query, 5, counts[0, 1])


@ti.kernel
def assign(slots: ti.types.ndarray(ti.i32, 1), factors: ti.types.ndarray(ti.f32, 1),
           state: ti.types.ndarray(ti.i32, 1), weights: ti.types.ndarray(ti.f32, 1)):
    for e in range(weights.shape[0]):
        weights[e] = 0.0
        if state[1] == 0 and e < state[0]:
            weights[e] = factors[slots[e]]


def buffers():
    rows, sources, members = ti.DeviceExtent(6), ti.DeviceExtent(4), ti.DeviceExtent(6)
    queries, edges = ti.DeviceExtent(5), ti.DeviceExtent(9)
    a = dict(
        counts=ti.ndarray(ti.i32, (1, 2)), prior=ti.ndarray(ti.i32, 1),
        rows=rows.state, ss=sources.state, ms=members.state, qs=queries.state, state=edges.state,
        keys=ti.ndarray(ti.i32, (6, 3)), sources=ti.ndarray(ti.i32, (4, 3)),
        starts=ti.ndarray(ti.i32, 5), members=ti.ndarray(ti.i32, 6), inverse=ti.ndarray(ti.i32, 6),
        ones=ti.ndarray(ti.f32, 6), features=ti.ndarray(ti.f32, (6, 2)), sums=ti.ndarray(ti.f32, (4, 2)),
        grouped=ti.ndarray(ti.i32, 1), summed=ti.ndarray(ti.i32, 1),
        queries=ti.ndarray(ti.i32, (5, 3)), shifts=ti.ndarray(ti.i32, (3, 2)),
        factors=ti.ndarray(ti.f32, 3), weights=ti.ndarray(ti.f32, 9), workspace=ti.ndarray(ti.i32, 12),
        offsets=ti.ndarray(ti.i32, 6), columns=ti.ndarray(ti.i32, 9), slots=ti.ndarray(ti.i32, 9),
        x=ti.ndarray(ti.f32, (4, 2)), y=ti.ndarray(ti.f32, (5, 2)),
        jx=ti.ndarray(ti.f32, (5, 2)), jty=ti.ndarray(ti.f32, (4, 2)),
        lookup=ti.ndarray(ti.i32, 1), forward=ti.ndarray(ti.i32, 1), backward=ti.ndarray(ti.i32, 1),
    )
    return a, (rows, members, sources, queries, edges)


def dispatch(builder, kernel, *args):
    if builder is None:
        kernel(*args)
    else:
        builder.dispatch(kernel, *args)


def transfer(a, sources, queries, edges, prior, builder=None):
    geometry = ti.geometry if builder is None else builder
    multiply = ti.linalg if builder is None else builder
    geometry.device_grid_lookup(
        a["sources"], a["queries"], a["shifts"], a["offsets"], a["columns"], a["slots"],
        a["lookup"], a["workspace"], source_extent=sources, query_extent=queries, extent=edges,
        upstream_status=prior,
    )
    dispatch(builder, assign, a["slots"], a["factors"], a["state"], a["weights"])
    csr = a["offsets"], a["columns"], a["weights"]
    multiply.device_csr_matmul(*csr, a["x"], a["jx"], a["forward"], extent=edges, upstream_status=a["lookup"])
    multiply.device_csr_matmul(
        *csr, a["y"], a["jty"], a["backward"], extent=edges, transpose=True, upstream_status=a["forward"],
    )


def apply(a, extents, builder=None):
    rows, members, sources, queries, edges = extents
    algorithms = ti.algorithms if builder is None else builder
    multiply = ti.linalg if builder is None else builder
    dispatch(builder, publish, a["counts"], a["rows"], a["qs"])
    algorithms.device_group_rows(
        a["keys"], a["sources"], a["starts"], a["members"], a["inverse"], a["grouped"],
        extent=rows, group_extent=sources, member_extent=members, upstream_status=a["prior"],
    )
    dispatch(builder, units, a["ms"], a["ones"])
    multiply.device_csr_matmul(
        a["starts"], a["members"], a["ones"], a["features"], a["sums"], a["summed"],
        extent=members, upstream_status=a["grouped"],
    )
    dispatch(builder, normalize, a["ss"], a["starts"], a["summed"], a["sums"], a["x"])
    transfer(a, sources, queries, edges, a["summed"], builder)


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
                module = ti.aot.Module(caps=[])
                module.add_execution_plan("transfer", graph, source_bindings=a)
                module.archive(args.archive)
            bound = graph.bind({})
        a["keys"].from_numpy(np.array([[7, -1, 0], [7, 0, 0], [7, -1, 0], [-1, -1, 0], [7, 0, 0], [7, 1, 0]], np.int32))
        a["features"].from_numpy(np.array([[2, 8], [6, 1], [10, -2], [8, 6], [4, 3], [9, 0]], np.float32))
        a["shifts"].from_numpy(np.array([[-1, 0], [0, 0], [1, 0]], np.int32))
        a["factors"].from_numpy(np.array([1, 2, 3], np.float32))
        a["y"].from_numpy(np.array([[1, 2], [2, 5], [3, -1], [4, 7], [5, 0]], np.float32))
        a["prior"].fill(0)
        for n, x in ((5, 4), (5, 0), (4, 0), (0, 4), (5, 4)):
            query = [[7, 0, 0], [7, 1, 0], [-1, -1, 0], [7, x, 0], [7, 0, 0]]
            a["queries"].from_numpy(np.array(query, np.int32))
            a["counts"].from_numpy(np.array([[6, n]], np.int32))
            if graph is None:
                apply(a, extents)
                ti.sync()
            else:
                graph.submit(bound).wait()
            if a["backward"][0]:
                print("rejected", a["lookup"][0], a["forward"][0], a["backward"][0])
                continue
            print("offsets", a["offsets"].to_numpy().tolist(), "columns", a["columns"].to_numpy().tolist())
            print("JX", *a["jx"].to_numpy()[:, 0], "JTy", *a["jty"].to_numpy()[:, 0])


if __name__ == "__main__":
    main()
