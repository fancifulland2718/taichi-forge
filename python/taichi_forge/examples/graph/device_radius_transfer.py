"""Publish two point counts and apply the same rectangular neighbor table in both directions."""

import argparse
from contextlib import closing, nullcontext

import numpy as np
import taichi_forge as ti


@ti.kernel
def publish(counts: ti.types.ndarray(ti.i32, 2), ss: ti.types.ndarray(ti.i32, 1), qs: ti.types.ndarray(ti.i32, 1)):
    ti.device_extent_publish(ss, 4, counts[0, 0])
    ti.device_extent_publish(qs, 3, counts[0, 1])


def buffers(*, spheres=False):
    source, query, edges = ti.DeviceExtent(4), ti.DeviceExtent(3), ti.DeviceExtent(4)
    dim = 3 if spheres else 2
    size = ti.geometry.device_radius_workspace_size(4, dim, query_capacity=3)
    # A separate rank prevents the raw request from being rebound as either published extent.
    a = dict(
        counts=ti.ndarray(ti.i32, (1, 2)), prior=ti.ndarray(ti.i32, 1),
        ss=source.state, qs=query.state, state=edges.state,
        positions=ti.ndarray(ti.f32, (4, dim)), groups=ti.ndarray(ti.i32, 4), sources=ti.ndarray(ti.i32, 4),
        points=ti.ndarray(ti.f32, (3, dim)), labels=ti.ndarray(ti.i32, 3), ids=ti.ndarray(ti.i32, 3),
        workspace=ti.ndarray(ti.i32, size), offsets=ti.ndarray(ti.i32, 4), neighbors=ti.ndarray(ti.i32, 4),
        weights=ti.ndarray(ti.f32, 4), x=ti.ndarray(ti.f32, (4, 2)), y=ti.ndarray(ti.f32, (3, 2)),
        z=ti.ndarray(ti.f32, (4, 2)), search=ti.ndarray(ti.i32, 1), forward=ti.ndarray(ti.i32, 1),
        adjoint=ti.ndarray(ti.i32, 1),
    )
    if spheres:
        a.update(radii=ti.ndarray(ti.f32, 4), query_radii=ti.ndarray(ti.f32, 3))
    return a, (source, query, edges)


def apply(a, extents, builder=None, *, closed=True):
    source, query, edges = extents
    if builder is None:
        publish(a["counts"], a["ss"], a["qs"])
    else:
        builder.dispatch(publish, a["counts"], a["ss"], a["qs"])
    search = ti.geometry if builder is None else builder
    multiply = ti.linalg if builder is None else builder
    search.device_radius(
        a["positions"], a["groups"], a["sources"], a["offsets"], a["neighbors"], a["search"], a["workspace"],
        extent=edges, radius=0.5, source_extent=source, query=(a["points"], a["labels"], a["ids"]),
        query_extent=query, radii=a.get("radii"), query_radii=a.get("query_radii"),
        closed=closed, upstream_status=a["prior"],
    )
    csr = a["offsets"], a["neighbors"], a["weights"]
    multiply.device_csr_matmul(*csr, a["x"], a["y"], a["forward"], extent=edges, upstream_status=a["search"])
    multiply.device_csr_matmul(
        *csr, a["y"], a["z"], a["adjoint"], extent=edges, transpose=True, upstream_status=a["forward"],
    )


def build_graph(a, extents, *, closed=True):
    builder = ti.graph.GraphBuilder()
    apply(a, extents, builder, closed=closed)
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
                module.add_execution_plan("transfer", graph, source_bindings=a)
                module.archive(args.archive)
            bound = graph.bind({})
        a["positions"].from_numpy(np.array([[0, 0], [0.75, 0], [0, 0], [1, 0]], np.float32))
        a["groups"].from_numpy(np.array([7, 7, -1, 7], np.int32))
        a["sources"].from_numpy(np.array([9, -3, 9, 4], np.int32))
        a["points"].from_numpy(np.array([[0.25, 0], [0, 0], [0.75, 0]], np.float32))
        a["labels"].from_numpy(np.array([7, -1, 7], np.int32))
        a["ids"].from_numpy(np.array([9, 9, 8], np.int32))
        a["x"].from_numpy(np.array([[1, 2], [3, 5], [7, 11], [13, 17]], np.float32))
        a["weights"].fill(1)
        a["prior"].fill(0)
        for ns, nq in ((3, 2), (3, 3), (4, 3), (0, 3), (3, 3)):
            a["counts"].from_numpy(np.array([[ns, nq]], np.int32))
            if graph is None:
                apply(a, extents)
                ti.sync()
            else:
                graph.submit(bound).wait()
            if a["adjoint"][0]:
                print("rejected", ns, nq, a["search"][0], a["forward"][0], a["adjoint"][0])
            else:
                print("counts", ns, nq, "edges", a["state"][0], "second source", *a["z"].to_numpy()[1])


if __name__ == "__main__":
    main()
