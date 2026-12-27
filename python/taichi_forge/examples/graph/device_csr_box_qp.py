"""Assemble a changing SPD quadratic, solve within bounds and gate its product."""

import argparse
from contextlib import closing, nullcontext
import math

import numpy as np
import taichi_forge as ti


def buffers(dtype=ti.f32, single=False):
    slots = 1 if single else 2
    indices = dict(raw_rows=9, raw_cols=9, rows=4, columns=9, prior=1, assembled=1, limit=1, status=1, steps=1, verified=1)
    vectors = dict(contributions=9, values=9, b=3, lower=3, upper=3, seed=3, x=3, gradient=3, error=1, product=3)
    a = {k: ti.ndarray(ti.i32, slots * n) for k, n in indices.items()}
    a.update({k: ti.ndarray(dtype, slots * n) for k, n in vectors.items()})
    extents = None
    if single:
        extents = ti.DeviceExtent(9), ti.DeviceExtent(9)
        a["source"], a["states"] = (extent.state for extent in extents)
    else:
        a["orders"] = ti.ndarray(ti.i32, slots)
        for name in ("source", "states"):
            a[name] = ti.ndarray(ti.i32, slots * 2)
    return a, extents


def apply(a, extents=None, builder=None):
    op = ti.linalg if builder is None else builder
    raw = a["raw_rows"], a["raw_cols"], a["contributions"]
    csr = a["rows"], a["columns"], a["values"]
    if extents is None:
        active = dict(orders=a["orders"], states=a["states"])
        multiply = op.device_csr_batch_matvec
        op.device_coo_batch_to_csr(
            *raw, *csr, a["assembled"], orders=a["orders"], states=a["source"],
            output_states=a["states"], upstream_status=a["prior"],
        )
    else:
        active = dict(extent=extents[1])
        multiply = op.device_csr_matvec
        op.device_coo_to_csr(
            *raw, *csr, a["assembled"], extent=extents[0], output_extent=extents[1],
            ncols=3, upstream_status=a["prior"],
        )
    op.device_csr_box_qp(
        *csr, a["b"], a["lower"], a["upper"], a["x"], a["gradient"], a["limit"], a["status"], a["steps"],
        a["error"], **active, initial=a["seed"], upstream_status=a["assembled"],
        atol=1e-5 if a["x"].dtype == ti.f32 else 1e-12,
    )
    multiply(*csr, a["x"], a["product"], a["verified"], **active, upstream_status=a["status"])


def build_graph(a, extents=None):
    builder = ti.graph.GraphBuilder()
    apply(a, extents, builder)
    return builder.compile()


def upload(a, data):
    for k, values in data.items():
        if k == "seed" and values is None:
            # The preceding frame succeeded. Retain x and initial as disjoint arrays.
            a["seed"].copy_from(a["x"])
        else:
            dtype = {ti.i32: np.int32, ti.f32: np.float32, ti.f64: np.float64}[a[k].dtype]
            a[k].from_numpy(np.asarray(values, dtype=dtype))


def frames():
    inf = math.inf
    rows = [0, 0, 1, 1] + [-1] * 5
    cols = [0, 1, 0, 1] + [-1] * 5
    h = [2, 1, 1, 2] + [0] * 5
    yield dict(
        orders=[3, 2], source=[7, 0, 4, 0], prior=[0, 0], limit=[64, 64], seed=[0] * 6,
        raw_rows=[0, 0, 1, 1, 1, 2, 2, -1, -1] + rows,
        raw_cols=[0, 1, 0, 1, 2, 1, 2, -1, -1] + cols,
        contributions=[4, 1, 1, 3, 1, 1, 2, 0, 0] + h, b=[8, 6, 1, -1, 2, 0],
        lower=[-inf, -inf, -1, 0, 0, 0], upper=[1, inf, -1, inf, inf, 0],
    )
    # Release the first component from its upper bound, starting at the previous solution.
    yield dict(seed=None, b=[-3, 1, 1, -1, 2, 0])
    yield dict(
        orders=[2, 2], source=[4, 0, 4, 0], raw_rows=rows * 2, raw_cols=cols * 2,
        contributions=[2*v for v in h] + h, b=[-2, 4, 0, -1, 2, 0],
        lower=[0] * 6, upper=[inf, 0.5, 0, inf, inf, 0], seed=[0] * 6,
    )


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
            for key in ("assembled", "status", "verified"):
                codes = a[key].to_numpy()
                if codes.any():
                    raise RuntimeError(key, codes)
            print("x", *a["x"].to_numpy(), "gradient", *a["gradient"].to_numpy(), "error", *a["error"].to_numpy(),
                  "product", *a["product"].to_numpy(), "steps", *a["steps"].to_numpy())


if __name__ == "__main__":
    main()
