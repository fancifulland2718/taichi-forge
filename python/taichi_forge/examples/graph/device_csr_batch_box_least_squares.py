"""Fit two bounded sparse systems, reusing the last verified result per slot."""

import argparse
from contextlib import closing, nullcontext

import taichi_forge as ti
from taichi_forge.examples.graph.device_csr_batch import upload


@ti.kernel
def save(x: ti.types.ndarray(ndim=1), verified: ti.types.ndarray(ti.i32, 1), saved: ti.types.ndarray(ndim=1)):
    for i in range(6):
        if verified[i // 3] == 0:
            saved[i] = x[i]


def buffers(dtype=ti.f64):
    # Two slots with up to 3 rows, 3 columns, 5 contributions and 4 unique entries each.
    indices = dict(
        shapes=4, source=4, prior=2, raw_rows=10, raw_cols=10, rows=8, columns=8, states=4,
        assembled=2, limit=2, status=2, steps=2, verified=2,
    )
    vectors = dict(
        contributions=10, values=8, b=6, weights=6, lower=6, upper=6,
        x=6, gradient=6, scale=6, error=2, fit=6, saved=6,
    )
    a = {k: ti.ndarray(ti.i32, size) for k, size in indices.items()}
    a.update({k: ti.ndarray(dtype, size) for k, size in vectors.items()})
    a["saved"].fill(0)
    return a


def apply(a, builder=None):
    op = ti.linalg if builder is None else builder
    csr = a["rows"], a["columns"], a["values"]
    op.device_coo_batch_to_csr(
        a["raw_rows"], a["raw_cols"], a["contributions"], *csr, a["assembled"],
        shapes=a["shapes"], ncols=3, states=a["source"], output_states=a["states"], upstream_status=a["prior"],
    )
    op.device_csr_batch_box_least_squares(
        *csr, a["b"], a["weights"], a["lower"], a["upper"], a["x"], a["gradient"], a["scale"],
        a["limit"], a["status"], a["steps"], a["error"], shapes=a["shapes"], states=a["states"],
        initial=a["saved"], upstream_status=a["assembled"], mu=1.0, atol=1e-12 if a["values"].dtype == ti.f64 else 2e-5,
    )
    op.device_csr_batch_matvec(
        *csr, a["x"], a["fit"], a["verified"],
        shapes=a["shapes"], states=a["states"], upstream_status=a["status"],
    )
    args = a["x"], a["verified"], a["saved"]
    if builder is None:
        save(*args)
    else:
        builder.dispatch(save, *args)


def build_graph(a):
    builder = ti.graph.GraphBuilder()
    apply(a, builder)
    return builder.compile()


def frames():
    first = dict(
        shapes=[3, 2, 2, 3], source=[5, 0, 2, 0], prior=[0, 0], limit=[96, 96],
        raw_rows=[2, 0, 1, 2, 0, 1, 0, -1, -1, -1],
        raw_cols=[1, 0, 1, 0, 0, 1, 0, -1, -1, -1],
        contributions=[1, 0.25, 1, 1, 0.75, 1, 1, 0, 0, 0],
        b=[1, 2, 3, -3, 4, 0], weights=[1, 1, 1, 2, 1, 0],
        lower=[0, 0, 0, -1, -3, 1], upper=[0.5, 2, 0, 2, 3, 1],
    )
    yield first
    # Lock the first column to one, then release it. Reuse slot one without a step.
    yield dict(first, lower=[1, 0, 0, -1, -3, 1], upper=[1, 2, 0, 2, 3, 1], limit=[96, 0])
    yield dict(first, upper=[2, 2, 0, 2, 3, 1], limit=[96, 0])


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
    a = buffers(getattr(ti, args.dtype))
    with nullcontext() if args.eager else closing(build_graph(a)) as graph:
        if graph is not None:
            if args.archive:
                caps = []
                if ti.cfg.arch == ti.vulkan and args.dtype == "f64":
                    caps = ["spirv_has_float64", "spirv_has_int64"]
                module = ti.aot.Module(caps=caps)
                module.add_execution_plan("box_fit", graph, source_bindings=a)
                module.archive(args.archive)
            bound = graph.bind({})
        for frame in frames():
            upload(a, frame)
            if graph is None:
                apply(a)
                ti.sync()
            else:
                graph.submit(bound).wait()
            print("box_fit", {k: a[k].to_numpy().tolist() for k in ("status", "steps", "error", "gradient", "saved")})


if __name__ == "__main__":
    main()
