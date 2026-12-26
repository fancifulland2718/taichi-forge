"""Assemble a dynamic CSR system and retain only a checked solution for the next frame."""

import argparse
from contextlib import closing, nullcontext

import numpy as np
import taichi_forge as ti


@ti.kernel
def save(x: ti.types.ndarray(ndim=1), verified: ti.types.ndarray(ti.i32, 1), saved: ti.types.ndarray(ndim=1)):
    for i in range(3):
        if verified[0] == 0:
            saved[i] = x[i]


def buffers(dtype=ti.f64):
    source, matrix = ti.DeviceExtent(9), ti.DeviceExtent(7)
    indices = dict(
        ids=9, offsets=4, columns=7, rows=4, counts=7, inverse=9, assembly=1, limit=1,
        status=1, steps=1, verified=1,
    )
    vectors = dict(contributions=9, values=7, b=3, x=3, residual=3, workspace=12, product=3, saved=3)
    a = {k: ti.ndarray(ti.i32, size) for k, size in indices.items()}
    a.update({k: ti.ndarray(dtype, size) for k, size in vectors.items()})
    a.update(source=source.state, matrix=matrix.state)
    a["saved"].fill(0)
    return a, source, matrix


def apply(a, source, matrix, method="pcg", builder=None):
    algorithms = ti.algorithms if builder is None else builder
    linalg = ti.linalg if builder is None else builder
    algorithms.device_segmented_coalesce(
        a["ids"], a["offsets"], a["contributions"], a["columns"], a["rows"], a["counts"],
        a["values"], a["inverse"], a["assembly"], extent=source, output_extent=matrix,
    )
    csr = a["rows"], a["columns"], a["values"]
    linalg.device_csr_solve(
        *csr, a["b"], a["x"], a["residual"], a["workspace"], a["limit"], a["status"], a["steps"],
        extent=matrix, method="cg" if method == "pcg" else method,
        preconditioner="jacobi" if method == "pcg" else None,
        initial=a["saved"], upstream_status=a["assembly"],
        atol=1e-13 if a["values"].dtype == ti.f64 else 2e-5, rtol=0.0,
    )
    linalg.device_csr_matvec(
        *csr, a["x"], a["product"], a["verified"], extent=matrix, upstream_status=a["status"],
    )
    args = a["x"], a["verified"], a["saved"]
    if builder is None:
        save(*args)
    else:
        builder.dispatch(save, *args)


def build_graph(a, source, matrix, method="pcg"):
    builder = ti.graph.GraphBuilder()
    apply(a, source, matrix, method, builder)
    return builder.compile()


def export(graph, a, path):
    caps = []
    if ti.cfg.arch == ti.vulkan and a["values"].dtype == ti.f64:
        caps = ["spirv_has_float64", "spirv_has_int64"]
    module = ti.aot.Module(caps=caps)
    module.add_execution_plan("solve", graph, source_bindings=a)
    module.archive(str(path))


def frames(method):
    if method == "bicgstab":
        first = dict(
            source=[6, 0], offsets=[0, 2, 4, 6], ids=[2, 0, 0, 1, 1, 2, -1, -1, -1],
            contributions=[-3, 2, -1, 3, -2, 4, 0, 0, 0], b=[1, 4, 0],
        )
        second = dict(first, b=[2, 8, 0])
    else:
        first = dict(
            source=[9, 0], offsets=[0, 3, 7, 9], ids=[1, 0, 0, 1, 2, 0, 1, 1, 2],
            contributions=[-1, 1, 1, 1, -1, -1, 2, -1, 2], b=[1, 0, 0],
        )
        second = dict(
            source=[6, 0], offsets=[0, 3, 4, 6], ids=[2, 0, 0, 1, 0, 2, -1, -1, -1],
            contributions=[-2, 1, 2, 1, -2, 3, 0, 0, 0], b=[1, 0, 0],
        )
    yield dict(first, limit=[12])
    yield dict(second, limit=[1])
    yield dict(second, limit=[12])


def upload(a, data):
    types = {ti.i32: np.int32, ti.f32: np.float32, ti.f64: np.float64}
    for key, values in data.items():
        a[key].from_numpy(np.asarray(values, types[a[key].dtype]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--method", choices=("cg", "pcg", "bicgstab"), default="pcg")
    parser.add_argument("--dtype", choices=("f32", "f64"), default="f64")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--archive")
    args = parser.parse_args()
    if args.eager and args.archive:
        parser.error("Select graph execution to export the example")
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, default_fp=ti.f32, fast_math=False)
    a, source, matrix = buffers(getattr(ti, args.dtype))
    with nullcontext() if args.eager else closing(build_graph(a, source, matrix, args.method)) as graph:
        if graph is not None:
            if args.archive:
                export(graph, a, args.archive)
            bound = graph.bind({})
        for frame in frames(args.method):
            upload(a, frame)
            if graph is None:
                apply(a, source, matrix, args.method)
                ti.sync()
            else:
                graph.submit(bound).wait()
            print("status", a["status"][0], "steps", a["steps"][0], "saved", a["saved"].to_numpy().tolist())


if __name__ == "__main__":
    main()
