"""Submit three independent CSR systems together and save only accepted slots."""

import argparse
from contextlib import closing, nullcontext

import numpy as np
import taichi_forge as ti


@ti.kernel
def save(x: ti.types.ndarray(ndim=1), verified: ti.types.ndarray(ti.i32, 1), saved: ti.types.ndarray(ndim=1)):
    for i in range(9):
        if verified[i // 3] == 0:
            saved[i] = x[i]


def buffers(dtype=ti.f64):
    # S=3, N=3, M=9. Each row offset and column index is local to its slot.
    indices = dict(orders=3, states=6, rows=12, columns=27, upstream=3, limit=3, status=3, steps=3, verified=3)
    vectors = dict(values=27, b=9, x=9, residual=9, workspace=36, product=9, saved=9)
    a = {k: ti.ndarray(ti.i32, size) for k, size in indices.items()}
    a.update({k: ti.ndarray(dtype, size) for k, size in vectors.items()})
    a["saved"].fill(0)
    return a


def apply(a, method="pcg", builder=None):
    linalg = ti.linalg if builder is None else builder
    csr = a["rows"], a["columns"], a["values"]
    linalg.device_csr_batch_solve(
        *csr, a["b"], a["x"], a["residual"], a["workspace"], a["limit"], a["status"], a["steps"],
        orders=a["orders"], states=a["states"], method="cg" if method == "pcg" else method,
        preconditioner="jacobi" if method == "pcg" else None,
        initial=a["saved"], upstream_status=a["upstream"],
        atol=1e-13 if a["values"].dtype == ti.f64 else 2e-5, rtol=0.0,
    )
    linalg.device_csr_batch_matvec(
        *csr, a["x"], a["product"], a["verified"], orders=a["orders"], states=a["states"],
        upstream_status=a["status"],
    )
    args = a["x"], a["verified"], a["saved"]
    if builder is None:
        save(*args)
    else:
        builder.dispatch(save, *args)


def build_graph(a, method="pcg"):
    builder = ti.graph.GraphBuilder()
    apply(a, method, builder)
    return builder.compile()


def export(graph, a, path):
    caps = []
    if ti.cfg.arch == ti.vulkan and a["values"].dtype == ti.f64:
        caps = ["spirv_has_float64", "spirv_has_int64"]
    module = ti.aot.Module(caps=caps)
    module.add_execution_plan("solve", graph, source_bindings=a)
    module.archive(str(path))


def frames(method):
    first = dict(
        orders=[3, 1, 2], states=[9, 0, 1, 0, 2, 0], upstream=[0, 0, 0], limit=[12, 0, 1],
        rows=[0, 3, 7, 9, 0, 1, -1, -1, 0, 1, 2, -1],
        columns=[1, 0, 0, 1, 2, 0, 1, 1, 2] + [0] + [-1] * 8 + [0, 1] + [-1] * 7,
        values=[-1, 1, 1, 1, -1, -1, 2, -1, 2] + [1] + [0] * 8 + [1, 1] + [0] * 7,
        b=[1, 0, 0, 5, 0, 0, 2, 3, 0],
    )
    if method == "bicgstab":
        first["states"][0] = 6
        first["rows"][:4] = [0, 2, 4, 6]
        first["columns"][:6] = [2, 0, 0, 1, 1, 2]
        first["values"][:6] = [-3, 2, -1, 3, -2, 4]
        first["b"][:3] = [1, 4, 0]
    yield first
    yield dict(first, orders=[3, 1, 0], upstream=[1, 0, 0], limit=[12, 1, 1])
    # The third slot shrinks. Saving all three elements clears its old tail.
    yield dict(first, orders=[3, 1, 1], states=first["states"][:4] + [1, 0], limit=[12, 1, 1])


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
    a = buffers(getattr(ti, args.dtype))
    with nullcontext() if args.eager else closing(build_graph(a, args.method)) as graph:
        if graph is not None:
            if args.archive:
                export(graph, a, args.archive)
            bound = graph.bind({})
        for frame in frames(args.method):
            upload(a, frame)
            if graph is None:
                apply(a, args.method)
                ti.sync()
            else:
                graph.submit(bound).wait()
            print("status", a["status"].to_numpy().tolist(), "steps", a["steps"].to_numpy().tolist())
            print("saved", a["saved"].to_numpy().tolist())


if __name__ == "__main__":
    main()
