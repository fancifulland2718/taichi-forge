"""Fit rectangular COO data without damping and consume Jx in the same plan."""

import argparse
from contextlib import closing, nullcontext

import taichi_forge as ti
from taichi_forge.examples.graph.device_csr_batch import upload


def buffers(dtype=ti.f32, slots=2):
    # Per slot: up to 3 rows, 3 columns, 7 contributions and 6 unique entries.
    indices = dict(
        shapes=2, source=2, prior=1, raw_rows=7, raw_cols=7, rows=4, columns=6, states=2,
        assembled=1, limit=1, status=1, steps=1, verified=1,
    )
    vectors = dict(contributions=7, values=6, b=3, weights=3, x=3, scratch=9, metrics=2, fit=3)
    a = {k: ti.ndarray(ti.i32, slots * size) for k, size in indices.items()}
    a.update({k: ti.ndarray(dtype, slots * size) for k, size in vectors.items()})
    return a


def apply(a, builder=None):
    op = ti.linalg if builder is None else builder
    csr = a["rows"], a["columns"], a["values"]
    op.device_coo_batch_to_csr(
        a["raw_rows"], a["raw_cols"], a["contributions"], *csr, a["assembled"],
        shapes=a["shapes"], ncols=3, states=a["source"], output_states=a["states"], upstream_status=a["prior"],
    )
    op.device_csr_min_norm(
        *csr, a["b"], a["weights"], a["x"], a["scratch"], a["metrics"], a["limit"], a["status"], a["steps"],
        shapes=a["shapes"], states=a["states"], upstream_status=a["assembled"],
    )
    op.device_csr_batch_matvec(
        *csr, a["x"], a["fit"], a["verified"],
        shapes=a["shapes"], states=a["states"], upstream_status=a["status"],
    )


def build_graph(a):
    builder = ti.graph.GraphBuilder()
    apply(a, builder)
    return builder.compile()


def frames():
    yield dict(
        shapes=[3, 2, 2, 3], source=[7, 0, 4, 0], prior=[0, 0], limit=[8, 8],
        raw_rows=[2, 0, 1, 2, 0, 1, 0, 0, 1, 0, 1, -1, -1, -1],
        raw_cols=[1, 1, 0, 0, 0, 1, 0, 2, 1, 0, 2, -1, -1, -1],
        contributions=[-1, 1, 1, 1, 0.25, 1, 0.75, 1, 1, 1, 1, 0, 0, 0],
        b=[1, 5, 2, 4, 5, 0], weights=[1, 3, 0, 1, 1, 0],
    )
    yield dict(weights=[1, 3, 1, 1, 1, 0])
    yield dict(b=[1, 5, -2, 4, 5, 0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--dtype", choices=("f32", "f64"), default="f32")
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
                module.add_execution_plan("fit", graph, source_bindings=a)
                module.archive(args.archive)
            bound = graph.bind({})
        for frame in frames():
            upload(a, frame)
            if graph is None:
                apply(a)
                ti.sync()
            else:
                graph.submit(bound).wait()
            for key in ("assembled", "status", "verified"):
                codes = a[key].to_numpy()
                if codes.any():
                    raise RuntimeError(key, codes)
            print("x", *a["x"].to_numpy(), "Jx", *a["fit"].to_numpy(), "metrics", *a["metrics"].to_numpy())


if __name__ == "__main__":
    main()
