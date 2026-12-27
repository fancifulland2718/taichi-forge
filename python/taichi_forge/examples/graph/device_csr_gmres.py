"""Run both GMRES directions on the same dynamic COO input."""

import argparse
from contextlib import closing, nullcontext

import taichi_forge as ti
from taichi_forge.examples.graph.device_csr_batch import upload


def buffers(dtype=ti.f32, single=False):
    # Order bound 3, restart 2. Each slot uses 4*3 + 2*2 + 4*2 + 1 workspace elements.
    slots = 1 if single else 2
    indices = dict(raw_rows=7, raw_cols=7, rows=4, columns=6, assembled=1, prior=1, limit=1, status=1, steps=1, verified=1)
    vectors = dict(contributions=7, values=6, b=3, seed=3, x=3, workspace=25, residual=3, product=3)
    a = {k: ti.ndarray(ti.i32, slots * size) for k, size in indices.items()}
    a.update({k: ti.ndarray(dtype, slots * size) for k, size in vectors.items()})
    extents = None
    if single:
        extents = ti.DeviceExtent(7), ti.DeviceExtent(6)
        a["source"], a["states"] = (e.state for e in extents)
    else:
        a.update(orders=ti.ndarray(ti.i32, slots), source=ti.ndarray(ti.i32, 2 * slots),
                 states=ti.ndarray(ti.i32, 2 * slots))
    return a, extents


def apply(a, extents=None, transpose=False, builder=None):
    op = ti.linalg if builder is None else builder
    csr = a["rows"], a["columns"], a["values"]
    inputs = a["raw_rows"], a["raw_cols"], a["contributions"]
    if extents is None:
        active = dict(orders=a["orders"], states=a["states"])
        op.device_coo_batch_to_csr(
            *inputs, *csr, a["assembled"], orders=a["orders"], states=a["source"],
            output_states=a["states"], upstream_status=a["prior"],
        )
        solve = op.device_csr_batch_solve
        multiply = op.device_csr_batch_matvec
        direction = dict(transpose=transpose)
    else:
        source, target = extents
        active = dict(extent=target)
        op.device_coo_to_csr(
            *inputs, *csr, a["assembled"], extent=source, output_extent=target, ncols=3, upstream_status=a["prior"],
        )
        solve = op.device_csr_solve
        multiply = op.device_csr_transpose_matvec if transpose else op.device_csr_matvec
        direction = {}
    solve(
        *csr, a["b"], a["x"], a["residual"], a["workspace"], a["limit"], a["status"], a["steps"],
        **active, method="gmres", restart=2, transpose=transpose, initial=a["seed"], upstream_status=a["assembled"],
        atol=1e-5 if a["x"].dtype == ti.f32 else 1e-12,
    )
    multiply(*csr, a["x"], a["product"], a["verified"], **active, **direction, upstream_status=a["status"])


def build_graph(a, extents=None, transpose=False):
    builder = ti.graph.GraphBuilder()
    apply(a, extents, transpose, builder)
    return builder.compile()


def frames():
    # A quarter turn and I plus half a cyclic permutation.
    yield dict(
        orders=[2, 3], source=[2, 0, 6, 0], prior=[0, 0], limit=[2, 64], seed=[0] * 6,
        raw_rows=[0, 1] + [-1] * 5 + [0, 1, 2, 0, 1, 2, -1],
        raw_cols=[1, 0] + [-1] * 5 + [0, 1, 2, 2, 0, 1, -1],
        contributions=[-1, 1] + [0] * 5 + [1, 1, 1, 0.5, 0.5, 0.5, 0], b=[1, 0, 0, 1, 0, 0],
    )
    yield dict(b=[0, 1, 0, 2, 0, 0])
    yield dict(
        orders=[1, 3], source=[1, 0, 6, 0], raw_cols=[0] + [-1] * 6 + [0, 1, 2, 2, 0, 1, -1],
        contributions=[2] + [0] * 6 + [1, 1, 1, 0.5, 0.5, 0.5, 0], b=[6, 0, 0, 1, 0, 0],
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
    a, extents = buffers(getattr(ti, args.dtype))
    if args.archive:
        caps = ["spirv_has_float64", "spirv_has_int64"] if ti.cfg.arch == ti.vulkan and args.dtype == "f64" else []
        module = ti.aot.Module(caps=caps)
    for transpose, name in ((False, "forward"), (True, "transpose")):
        with nullcontext() if args.eager else closing(build_graph(a, extents, transpose)) as graph:
            if graph is not None:
                if args.archive:
                    module.add_execution_plan(name, graph, source_bindings=a)
                bound = graph.bind({})
            for frame in frames():
                upload(a, frame)
                if graph is None:
                    apply(a, extents, transpose)
                    ti.sync()
                else:
                    graph.submit(bound).wait()
                for key in ("assembled", "status", "verified"):
                    codes = a[key].to_numpy()
                    if codes.any():
                        raise RuntimeError(key, codes)
                print(name, "x", *a["x"].to_numpy(), "product", *a["product"].to_numpy(), "steps", *a["steps"].to_numpy())
    if args.archive:
        module.archive(args.archive)


if __name__ == "__main__":
    main()
