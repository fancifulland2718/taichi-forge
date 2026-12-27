"""Sample three sparse grid fields and assemble weak divergence loads with the same CSR."""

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
           grid: ti.types.ndarray(ti.f32, 2)):
    # Supply actual field values even on nodes touched only by a derivative.
    for j in range(grid.shape[0]):
        for c in ti.static(range(3)):
            grid[j, c] = 0.0
        if ns[1] == 0 and j < ns[0]:
            u = 1
            for k in range(1, nodes.shape[1]):
                u += (5 - k) * ti.max(-64, ti.min(64, nodes[j, k]))
            grid[j, 0] = ti.cast(u, ti.f32)
            grid[j, 1] = 2.0
            grid[j, 2] = ti.cast(nodes[j, nodes.shape[1] - 1] == 0, ti.f32)


@ti.kernel
def weak_loads(flux: ti.types.ndarray(ti.f32, 2), volumes: ti.types.ndarray(ti.f32, 1),
               ps: ti.types.ndarray(ti.i32, 1), table: ti.types.ndarray(ti.i32, 1),
               loads: ti.types.ndarray(ti.f32, 2)):
    # Interior term for div(q), without a boundary integral. The caller
    # supplies the sign and quadrature factor here, outside the operator.
    for r in range(loads.shape[0]):
        dim = flux.shape[0] // volumes.shape[0]
        point, component = r // (dim + 1), r % (dim + 1)
        for c in ti.static(range(3)):
            loads[r, c] = 0.0
            if table[0] == 0 and point < ps[0] and component != 0:
                loads[r, c] = -volumes[point] * flux[point * dim + component - 1, c]


def buffers(dim=2, v=8, c=30):
    points, nodes, edges = ti.DeviceExtent(3), ti.DeviceExtent(v), ti.DeviceExtent(c)
    rows = 3 * (dim + 1)
    a = dict(
        counts=ti.ndarray(ti.i32, 1), prior=ti.ndarray(ti.i32, 1),
        ps=points.state, ns=nodes.state, state=edges.state,
        cells=ti.ndarray(ti.i32, (3, dim + 1)), fractions=ti.ndarray(ti.f32, (3, dim)),
        spacing=ti.ndarray(ti.f32, dim), nodes=ti.ndarray(ti.i32, (v, dim + 1)),
        workspace=ti.ndarray(ti.i32, 3 * v), offsets=ti.ndarray(ti.i32, rows + 1),
        columns=ti.ndarray(ti.i32, c), weights=ti.ndarray(ti.f32, c),
        grid=ti.ndarray(ti.f32, (v, 3)), samples=ti.ndarray(ti.f32, (rows, 3)),
        flux=ti.ndarray(ti.f32, (3 * dim, 3)), volumes=ti.ndarray(ti.f32, 3),
        loads=ti.ndarray(ti.f32, (rows, 3)), residual=ti.ndarray(ti.f32, (v, 3)),
        table=ti.ndarray(ti.i32, 1), gather=ti.ndarray(ti.i32, 1), scatter=ti.ndarray(ti.i32, 1),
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
        gradient_spacing=a["spacing"],
    )
    dispatch(builder, fields, a["nodes"], a["ns"], a["grid"])
    multiply.device_csr_matmul(
        *csr, a["grid"], a["samples"], a["gather"], extent=edges, upstream_status=a["table"],
    )
    dispatch(builder, weak_loads, a["flux"], a["volumes"], a["ps"], a["table"], a["loads"])
    multiply.device_csr_matmul(
        *csr, a["loads"], a["residual"], a["scatter"], extent=edges, transpose=True, upstream_status=a["gather"],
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
        a["cells"].fill(0)
        a["spacing"].from_numpy(np.array([2.0, 0.5], np.float32))
        a["volumes"].from_numpy(np.array([0.5, 1, 2], np.float32))
        a["flux"].from_numpy(np.array([[-6, 1, 2], [4, 3, -1]] * 3, np.float32))
        for n, x in ((1, 0), (2, 0.25), (3, 0.25), (0, 0), (1, 0)):
            a["counts"].from_numpy(np.array([n], np.int32))
            a["fractions"].fill(x)
            if graph is None:
                apply(a, extents)
                ti.sync()
            else:
                graph.submit(bound).wait()
            if a["scatter"][0]:
                print("rejected", a["table"][0], a["gather"][0], a["scatter"][0])
                continue
            print("value and gradient", *a["samples"].to_numpy()[:3 * n, 0])
            print("weak divergence", *a["residual"].to_numpy()[:a["ns"][0], 0])


if __name__ == "__main__":
    main()
