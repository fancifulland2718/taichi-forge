"""Share a changing CSR across independent columns and consume successful solves."""

import argparse
from contextlib import closing, nullcontext

import numpy as np
import taichi_forge as ti


def buffers(dtype=ti.f32, single=False, kind="cg"):
    slots = 1 if single else 2
    shape = (2, 3) if single else (slots, 2, 3)
    indices = dict(raw_rows=5, raw_cols=5, rows=3, columns=5, prior=1, assembled=1, limit=3, status=3, steps=3, verified=3)
    # CG needs 4*N scalars. Use GMRES(2) for single and GMRES(1) for batch.
    stride = 8 if kind == "cg" else 21 if single else 12
    a = {k: ti.ndarray(ti.i32, slots * n) for k, n in indices.items()}
    a.update({k: ti.ndarray(dtype, slots * 5) for k in ("contributions", "values")})
    a.update({k: ti.ndarray(dtype, shape) for k in ("b", "seed", "x", "residual", "product")})
    a["work"] = ti.ndarray(dtype, slots * 3 * stride)
    extents = None
    if single:
        extents = ti.DeviceExtent(5), ti.DeviceExtent(5)
        a["source"], a["states"] = (extent.state for extent in extents)
    else:
        a["orders"] = ti.ndarray(ti.i32, slots)
        for name in ("source", "states"):
            a[name] = ti.ndarray(ti.i32, slots * 2)
    return a, extents


def apply(a, extents=None, builder=None, kind="cg"):
    op = ti.linalg if builder is None else builder
    raw = a["raw_rows"], a["raw_cols"], a["contributions"]
    csr = a["rows"], a["columns"], a["values"]
    if extents is None:
        active = dict(orders=a["orders"], states=a["states"])
        multiply = op.device_csr_batch_matmul
        op.device_coo_batch_to_csr(
            *raw, *csr, a["assembled"], orders=a["orders"], states=a["source"],
            output_states=a["states"], upstream_status=a["prior"],
        )
    else:
        active = dict(extent=extents[1])
        multiply = op.device_csr_matmul
        op.device_coo_to_csr(
            *raw, *csr, a["assembled"], extent=extents[0], output_extent=extents[1],
            ncols=2, upstream_status=a["prior"],
        )
    transpose = kind == "transpose"
    method = {} if kind == "cg" else dict(method="gmres", restart=2 if extents else 1, transpose=transpose)
    op.device_csr_multi_solve(
        *csr, a["b"], a["x"], a["residual"], a["work"], a["limit"], a["status"], a["steps"],
        **active, **method, initial=a["seed"], upstream_status=a["assembled"],
        atol=0, rtol=1e-5 if a["x"].dtype == ti.f32 else 1e-12,
    )
    multiply(
        *csr, a["x"], a["product"], a["verified"], **active,
        transpose=transpose, upstream_status=a["status"], column_status=True,
    )


def build_graph(a, extents=None, kind="cg"):
    builder = ti.graph.GraphBuilder()
    apply(a, extents, builder, kind)
    return builder.compile()


def upload(a, data):
    for k, values in data.items():
        dtype = {ti.i32: np.int32, ti.f32: np.float32, ti.f64: np.float64}[a[k].dtype]
        a[k].from_numpy(np.asarray(values, dtype=dtype).reshape(a[k].shape))


def frames():
    # Only the middle column of the first system needs a second step.
    yield dict(
        orders=[2, 1], source=[4, 0, 1, 0], prior=[0, 0], limit=[1] * 6, seed=[0] * 12,
        raw_rows=[0, 0, 1, 1, -1, 0, -1, -1, -1, -1],
        raw_cols=[0, 1, 0, 1, -1, 0, -1, -1, -1, -1],
        contributions=[2, 1, 1, 2, 0, 2, 0, 0, 0, 0],
        b=[1, 1, 2, 1, 0, -2, 4, 0, 4, 0, 0, 0],
    )
    yield dict(limit=[1, 2, 1, 1, 1, 1])
    yield dict(contributions=[4, 2, 2, 4, 0, 2, 0, 0, 0, 0], b=[2, 0, 4, 2, 0, -4, 0, 4, 0, 0, 0, 0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--dtype", choices=("f32", "f64"), default="f32")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--eager", action="store_true")
    mode.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, default_fp=ti.f32, fast_math=False)
    a, _ = buffers(getattr(ti, args.dtype))
    with nullcontext() if args.eager else closing(build_graph(a)) as graph:
        if graph is not None:
            if args.archive:
                caps = ["spirv_has_float64", "spirv_has_int64"] if ti.cfg.arch == ti.vulkan and args.dtype == "f64" else []
                module = ti.aot.Module(caps=caps)
                module.add_execution_plan("batch", graph, source_bindings=a)
                module.archive(args.archive)
            bound = graph.bind({})
        for data in frames():
            upload(a, data)
            if graph is None:
                apply(a)
                ti.sync()
            else:
                graph.submit(bound).wait()
            print("status", a["status"].to_numpy(), "steps", a["steps"].to_numpy(),
                  "x", a["x"].to_numpy(), "residual", a["residual"].to_numpy(), "product", a["product"].to_numpy())


if __name__ == "__main__":
    main()
