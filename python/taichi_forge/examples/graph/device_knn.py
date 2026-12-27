"""Select grouped neighbors and apply the same distance weights in both directions."""

import argparse
from contextlib import closing, nullcontext

import numpy as np
import taichi_forge as ti


@ti.kernel
def publish(counts: ti.types.ndarray(ti.i32, 2), ss: ti.types.ndarray(ti.i32, 1), qs: ti.types.ndarray(ti.i32, 1)):
    ti.device_extent_publish(ss, 4, counts[0, 0])
    ti.device_extent_publish(qs, 3, counts[0, 1])


@ti.kernel
def weight(d2: ti.types.ndarray(ti.f64, 1), state: ti.types.ndarray(ti.i32, 1),
           values: ti.types.ndarray(ti.f64, 1)):
    for e in range(values.shape[0]):
        values[e] = ti.f64(0.0)
        if state[1] == 0 and e < state[0]:
            values[e] = ti.f64(1.0) / (ti.f64(1.0) + d2[e])


def buffers():
    source, query, edges = ti.DeviceExtent(4), ti.DeviceExtent(3), ti.DeviceExtent(3)
    size = ti.geometry.device_knn_workspace_size(4, 2, query_capacity=3)
    a = dict(
        counts=ti.ndarray(ti.i32, (1, 2)), prior=ti.ndarray(ti.i32, 1),
        ss=source.state, qs=query.state, state=edges.state,
        positions=ti.ndarray(ti.f32, (4, 2)), groups=ti.ndarray(ti.i32, 4), sources=ti.ndarray(ti.i32, 4),
        points=ti.ndarray(ti.f32, (3, 2)), labels=ti.ndarray(ti.i32, 3), ids=ti.ndarray(ti.i32, 3),
        workspace=ti.ndarray(ti.i32, size), offsets=ti.ndarray(ti.i32, 4), neighbors=ti.ndarray(ti.i32, 3),
        d2=ti.ndarray(ti.f64, 3), weights=ti.ndarray(ti.f64, 3),
        x=ti.ndarray(ti.f64, (4, 1)), y=ti.ndarray(ti.f64, (3, 1)), z=ti.ndarray(ti.f64, (4, 1)),
        search=ti.ndarray(ti.i32, 1), forward=ti.ndarray(ti.i32, 1), adjoint=ti.ndarray(ti.i32, 1),
    )
    return a, (source, query, edges)


def apply(a, extents, builder=None):
    source, query, edges = extents
    if builder is None:
        publish(a["counts"], a["ss"], a["qs"])
    else:
        builder.dispatch(publish, a["counts"], a["ss"], a["qs"])
    search = ti.geometry if builder is None else builder
    multiply = ti.linalg if builder is None else builder
    search.device_knn(
        a["positions"], a["groups"], a["sources"], a["offsets"], a["neighbors"], a["d2"],
        a["search"], a["workspace"], extent=edges, k=2, source_extent=source,
        query=(a["points"], a["labels"], a["ids"]), query_extent=query, upstream_status=a["prior"],
    )
    if builder is None:
        weight(a["d2"], a["state"], a["weights"])
    else:
        builder.dispatch(weight, a["d2"], a["state"], a["weights"])
    csr = a["offsets"], a["neighbors"], a["weights"]
    multiply.device_csr_matmul(*csr, a["x"], a["y"], a["forward"], extent=edges, upstream_status=a["search"])
    multiply.device_csr_matmul(
        *csr, a["y"], a["z"], a["adjoint"], extent=edges, transpose=True, upstream_status=a["forward"],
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
                caps = ["spirv_has_float64", "spirv_has_int64"] if ti.cfg.arch == ti.vulkan else []
                module = ti.aot.Module(caps=caps)
                module.add_execution_plan("nearest", graph, source_bindings=a)
                module.archive(args.archive)
            bound = graph.bind({})
        a["positions"].from_numpy(np.array([[0, 0], [-1, 0], [1, 0], [16, 0]], np.float32))
        a["groups"].from_numpy(np.array([7, 7, 7, -1], np.int32))
        a["sources"].from_numpy(np.array([9, 4, -3, 9], np.int32))
        a["labels"].from_numpy(np.array([7, -1, 11], np.int32))
        a["ids"].fill(9)
        a["x"].from_numpy(np.array([[2], [6], [10], [257]], np.float64))
        a["prior"].fill(0)
        for ns, x in ((4, 0), (4, -0.25), (0, 0), (4, 0)):
            a["counts"].from_numpy(np.array([[ns, 3]], np.int32))
            a["points"].from_numpy(np.array([[x, 0], [0, 0], [0, 0]], np.float32))
            if graph is None:
                apply(a, extents)
                ti.sync()
            else:
                graph.submit(bound).wait()
            if a["adjoint"][0]:
                raise RuntimeError("Neighbor transfer failed", a["search"][0], a["forward"][0], a["adjoint"][0])
            print("columns", a["neighbors"].to_numpy().tolist(), "d2", a["d2"].to_numpy().tolist())
            print("JX", *a["y"].to_numpy()[:, 0], "JTJX", *a["z"].to_numpy()[:, 0])


if __name__ == "__main__":
    main()
