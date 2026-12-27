"""Assemble, solve and apply two symmetric systems with changing block sizes."""

import argparse
from contextlib import closing, nullcontext

import taichi_forge as ti
from taichi_forge.examples.graph.device_csr_batch import upload


def buffers(dtype=ti.f32):
    # Two slots. N=M=2, at most four entries per input and eight in K.
    indices = dict(shapes=2, orders=1, rows=5, columns=8, states=2, assembled=1, limit=1, status=1, steps=1, verified=1)
    vectors = dict(values=8, b=4, seed=4, x=4, residual=4, workspace=16, product=4)
    for p in "ajh":
        indices.update({p + "r": 3, p + "c": 4, p + "s": 2, p + "prior": 1})
        vectors[p + "v"] = 4
    a = {k: ti.ndarray(ti.i32, 2 * size) for k, size in indices.items()}
    a.update({k: ti.ndarray(dtype, 2 * size) for k, size in vectors.items()})
    return a


def apply(a, builder=None):
    op = ti.linalg if builder is None else builder

    def csr(p):
        return a[p + "r"], a[p + "c"], a[p + "v"]

    system = a["rows"], a["columns"], a["values"]
    op.device_csr_batch_symmetric_block(
        csr("a"), csr("j"), csr("h"), system, a["assembled"], shapes=a["shapes"],
        a_states=a["as"], j_states=a["js"], h_states=a["hs"], states=a["states"], orders=a["orders"],
        a_status=a["aprior"], j_status=a["jprior"], h_status=a["hprior"],
    )
    active = dict(orders=a["orders"], states=a["states"])
    op.device_csr_batch_solve(
        *system, a["b"], a["x"], a["residual"], a["workspace"], a["limit"], a["status"], a["steps"],
        **active, method="minres", initial=a["seed"], upstream_status=a["assembled"],
        atol=2e-5 if a["x"].dtype == ti.f32 else 2e-12,
    )
    op.device_csr_batch_matvec(
        *system, a["x"], a["product"], a["verified"], **active, upstream_status=a["status"],
    )


def build_graph(a):
    builder = ti.graph.GraphBuilder()
    apply(a, builder)
    return builder.compile()


def frames():
    # The second matrix swaps the two components. Its first update is zero.
    yield {
        "shapes": [2, 1, 1, 1], "limit": [10, 2], "seed": [0] * 8, "b": [5, 9, 3, 0, 1, 0, 0, 0],
        "ar": [0, 1, 2, 0, 0, -1], "ac": [0, 1, -1, -1] + [-1] * 4, "av": [2, 3] + [0] * 6, "as": [2, 0, 0, 0],
        "jr": [0, 3, -1, 0, 1, -1], "jc": [1, 0, 1, -1, 0, -1, -1, -1],
        "jv": [0.25, 1, 0.75, 0, 1, 0, 0, 0], "js": [3, 0, 1, 0],
        "hr": [0, 0, -1] * 2, "hc": [-1] * 8, "hv": [0] * 8, "hs": [0] * 4,
        "aprior": [0, 0], "jprior": [0, 0], "hprior": [0, 0],
    }
    yield dict(hr=[0, 1, -1, 0, 0, -1], hc=[0] + [-1] * 7, hv=[-1] + [0] * 7, hs=[1, 0, 0, 0])
    # Remove J and H by changing only the shape. The seed stays zero.
    yield dict(shapes=[2, 0, 1, 1])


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
                module.add_execution_plan("block", graph, source_bindings=a)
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
            print("x", *a["x"].to_numpy(), "Kx", *a["product"].to_numpy(), "steps", *a["steps"].to_numpy())


if __name__ == "__main__":
    main()
