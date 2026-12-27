"""Assemble unordered device contributions for diffusion and rectangular products."""

import argparse
from contextlib import closing, nullcontext

import taichi_forge as ti
from taichi_forge.examples.graph import device_csr_batch as batch


@ti.kernel
def emit_diffusion(
    generate: ti.types.ndarray(ti.i32, 1), weights: ti.types.ndarray(ndim=1),
    rows: ti.types.ndarray(ti.i32, 1), cols: ti.types.ndarray(ti.i32, 1),
    values: ti.types.ndarray(ndim=1), source: ti.types.ndarray(ti.i32, 1),
):
    # Expand two edges and a unit diagonal directly into slot zero.
    # A later frame can instead supply a different prefix in the same buffers.
    for e in range(2):
        if generate[0] != 0:
            rows[e], cols[e], values[e] = e, e + 1, -weights[e]
            rows[2 + e], cols[2 + e], values[2 + e] = e + 1, e, -weights[e]
            rows[4 + e], cols[4 + e], values[4 + e] = e, e, weights[e]
            rows[6 + e], cols[6 + e], values[6 + e] = e + 1, e + 1, weights[e] + 1
            if e == 0:
                rows[8], cols[8], values[8] = 0, 0, 1
                source[0], source[1] = 9, 0


def buffers(dtype, rectangular):
    slots = 1 if rectangular else 3
    indices = dict(
        raw_rows=9 * slots, raw_cols=9 * slots, prior=slots, upstream=slots,
        rows=4 * slots, columns=7 * slots,
    )
    vectors = dict(contributions=9 * slots, values=7 * slots)
    if rectangular:
        indices.update(forward=1, transpose=1)
        vectors.update(v=4, jv=3, normal=4)
    else:
        indices.update(source=6, states=6, generate=1, orders=3, limit=3, status=3, steps=3, verified=3)
        vectors.update(weights=2, b=9, x=9, residual=9, workspace=36, product=9, saved=9)
    a = {k: ti.ndarray(ti.i32, n) for k, n in indices.items()}
    a.update({k: ti.ndarray(dtype, n) for k, n in vectors.items()})
    if rectangular:
        source, target = ti.DeviceExtent(9), ti.DeviceExtent(7)
        a.update(source=source.state, states=target.state)
        return a, (source, target)
    a["saved"].fill(0)
    return a, None


def apply(a, extents, builder=None):
    op = ti.linalg if builder is None else builder
    raw = a["raw_rows"], a["raw_cols"], a["contributions"]
    csr = a["rows"], a["columns"], a["values"]
    if extents is None:
        args = a["generate"], a["weights"], *raw, a["source"]
        if builder is None:
            emit_diffusion(*args)
        else:
            builder.dispatch(emit_diffusion, *args)
        op.device_coo_batch_to_csr(
            *raw, *csr, a["upstream"], orders=a["orders"], states=a["source"],
            output_states=a["states"], upstream_status=a["prior"],
        )
        batch.apply(a, method="pcg", builder=builder)
    else:
        source, target = extents
        op.device_coo_to_csr(
            *raw, *csr, a["upstream"], extent=source, output_extent=target, ncols=4, upstream_status=a["prior"],
        )
        op.device_csr_matvec(*csr, a["v"], a["jv"], a["forward"], extent=target, upstream_status=a["upstream"])
        op.device_csr_transpose_matvec(
            *csr, a["jv"], a["normal"], a["transpose"], extent=target, upstream_status=a["forward"],
        )


def build_graph(a, extents):
    builder = ti.graph.GraphBuilder()
    apply(a, extents, builder)
    return builder.compile()


def frames(rectangular):
    if rectangular:
        yield dict(
            raw_rows=[2, 0, 2, 0, 2, 0, -1, -1, -1], raw_cols=[3, 2, 1, 0, 2, 2, -1, -1, -1],
            contributions=[1, 0.25, 1, -1, -2, 0.75, 0, 0, 0], source=[6, 0], prior=[0], v=[1, 2, 4, 8],
        )
    else:
        data = dict(
            generate=[1], weights=[1, 1], orders=[3, 1, 2], source=[0, 0, 1, 0, 2, 0],
            raw_rows=[-1] * 9 + [0] + [-1] * 8 + [1, 0] + [-1] * 7,
            raw_cols=[-1] * 9 + [0] + [-1] * 8 + [1, 0] + [-1] * 7,
            contributions=[0] * 9 + [1] + [0] * 8 + [1, 1] + [0] * 7,
            prior=[0, 0, 0], b=[1, 0, 0, 5, 0, 0, 2, 3, 0], limit=[12, 1, 1],
        )
        yield data
        yield dict(data, weights=[2, 1], prior=[0, 1, 0], orders=[3, 1, 0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--dtype", choices=("f32", "f64"), default="f64")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--archive")
    args = parser.parse_args()
    if args.eager and args.archive:
        parser.error("Select graph execution to export the example")
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, default_fp=ti.f32, fast_math=False)
    caps = []
    if ti.cfg.arch == ti.vulkan and args.dtype == "f64":
        caps = ["spirv_has_float64", "spirv_has_int64"]
    module = ti.aot.Module(caps=caps) if args.archive else None
    for name in ("batch", "rectangular"):
        rectangular = name == "rectangular"
        a, extents = buffers(getattr(ti, args.dtype), rectangular)
        with nullcontext() if args.eager else closing(build_graph(a, extents)) as graph:
            if graph is not None:
                if module is not None:
                    module.add_execution_plan(name, graph, source_bindings=a)
                bound = graph.bind({})
            for data in frames(rectangular):
                batch.upload(a, data)
                if graph is None:
                    apply(a, extents)
                    ti.sync()
                else:
                    graph.submit(bound).wait()
                keys = ("jv", "normal") if rectangular else ("status", "saved")
                print(name, {k: a[k].to_numpy().tolist() for k in ("upstream", "states", "rows", *keys)})
    if module is not None:
        module.archive(args.archive)


if __name__ == "__main__":
    main()
