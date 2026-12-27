"""Scatter point mass and momentum to shared sparse nodes, then sample velocity and an independent field."""

import argparse
from contextlib import closing, nullcontext

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.graph.grid_lookup import dispatch


@ti.kernel
def publish(counts: ti.types.ndarray(ti.i32, 1), points: ti.types.ndarray(ti.i32, 1)):
    ti.device_extent_publish(points, 3, counts[0])


@ti.kernel
def fields(nodes: ti.types.ndarray(ti.i32, 2), ns: ti.types.ndarray(ti.i32, 1),
           scatter: ti.types.ndarray(ti.i32, 1), totals: ti.types.ndarray(ti.f32, 2),
           grid: ti.types.ndarray(ti.f32, 2)):
    for j in range(grid.shape[0]):
        grid[j, 0], grid[j, 1] = 0.0, 0.0
        if scatter[0] == 0 and ns[1] == 0 and j < ns[0]:
            if totals[j, 0] > 0:
                grid[j, 0] = totals[j, 1] / totals[j, 0]
            # The example field is affine near the origin and bounded
            # elsewhere. Only its values, never point positions, become f32.
            field = 1
            for d in range(1, nodes.shape[1]):
                field += (d + 1) * ti.max(-64, ti.min(64, nodes[j, d]))
            grid[j, 1] = ti.cast(field, ti.f32)


def buffers(dim=2, v=8, c=10):
    points, nodes, edges = ti.DeviceExtent(3), ti.DeviceExtent(v), ti.DeviceExtent(c)
    a = dict(
        counts=ti.ndarray(ti.i32, 1), prior=ti.ndarray(ti.i32, 1),
        ps=points.state, ns=nodes.state, state=edges.state,
        cells=ti.ndarray(ti.i32, (3, dim + 1)), fractions=ti.ndarray(ti.f32, (3, dim)),
        nodes=ti.ndarray(ti.i32, (v, dim + 1)), workspace=ti.ndarray(ti.i32, 3 * v),
        offsets=ti.ndarray(ti.i32, 4), columns=ti.ndarray(ti.i32, c), weights=ti.ndarray(ti.f32, c),
        payload=ti.ndarray(ti.f32, (3, 2)), totals=ti.ndarray(ti.f32, (v, 2)),
        grid=ti.ndarray(ti.f32, (v, 2)), samples=ti.ndarray(ti.f32, (3, 2)),
        table=ti.ndarray(ti.i32, 1), scatter=ti.ndarray(ti.i32, 1), gather=ti.ndarray(ti.i32, 1),
    )
    return a, (points, nodes, edges)


def apply(a, extents, builder=None, *, basis="linear"):
    points, nodes, edges = extents
    geometry = ti.geometry if builder is None else builder
    multiply = ti.linalg if builder is None else builder
    dispatch(builder, publish, a["counts"], a["ps"])
    csr = a["offsets"], a["columns"], a["weights"]
    geometry.device_grid_interpolation(
        a["cells"], a["fractions"], a["nodes"], *csr, a["table"], a["workspace"],
        point_extent=points, node_extent=nodes, extent=edges, basis=basis, upstream_status=a["prior"],
    )
    multiply.device_csr_matmul(
        *csr, a["payload"], a["totals"], a["scatter"], extent=edges, transpose=True, upstream_status=a["table"],
    )
    dispatch(builder, fields, a["nodes"], a["ns"], a["scatter"], a["totals"], a["grid"])
    multiply.device_csr_matmul(
        *csr, a["grid"], a["samples"], a["gather"], extent=edges, upstream_status=a["scatter"],
    )


def build_graph(a, extents, *, basis="linear"):
    builder = ti.graph.GraphBuilder()
    apply(a, extents, builder, basis=basis)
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
                module.add_execution_plan("linear", graph, source_bindings=a)
                module.archive(args.archive)
            bound = graph.bind({})
        a["prior"].fill(0)
        a["cells"].from_numpy(np.array([[7, -1, 0], [7, -1, 0], [7, 1, 2]], np.int32))
        a["payload"].from_numpy(np.array([[2, 6], [6, -6], [1, 0]], np.float32))
        for n, x in ((2, 0.25), (2, 0.5), (3, 0.5), (0, 0), (2, 0.25)):
            a["counts"].from_numpy(np.array([n], np.int32))
            a["fractions"].from_numpy(np.array([[x, 0.5], [0.75, 0.5], [0.25, 0.5]], np.float32))
            if graph is None:
                apply(a, extents)
                ti.sync()
            else:
                graph.submit(bound).wait()
            if a["gather"][0]:
                print("rejected", a["table"][0], a["scatter"][0], a["gather"][0])
                continue
            m = a["ns"][0]
            print("mass", *a["totals"].to_numpy()[:m, 0], "momentum", *a["totals"].to_numpy()[:m, 1])
            print("velocity", *a["samples"].to_numpy()[:n, 0], "field", *a["samples"].to_numpy()[:n, 1])


if __name__ == "__main__":
    main()
