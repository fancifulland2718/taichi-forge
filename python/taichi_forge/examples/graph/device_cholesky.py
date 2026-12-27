"""Fit two small systems with a shared weight and reuse the device factors."""

import argparse
from contextlib import ExitStack, closing

import numpy as np
import taichi_forge as ti


def buffers(dtype=ti.f64):
    return dict(
        design=ti.ndarray(dtype, (2, 3, 5)),
        weight=ti.ndarray(dtype, (5, 5)),
        tmp=ti.ndarray(dtype, (2, 3, 5)),
        a=ti.ndarray(dtype, (2, 3, 3)),
        factor=ti.ndarray(dtype, (2, 3, 3)),
        factor_status=ti.ndarray(ti.i32, (2,)),
        rhs=ti.ndarray(dtype, (2, 3, 2)),
        out=ti.ndarray(dtype, (2, 3, 2)),
        status=ti.ndarray(ti.i32, (2,)),
    )


def bindings(a, refresh):
    if refresh:
        return a
    return {k: a[k] for k in ("factor", "factor_status", "rhs", "out", "status")}


def apply(a, refresh, builder=None):
    ops = ti.linalg if builder is None else builder
    if refresh:
        ops.device_matmul(a["design"], a["weight"], a["tmp"])
        ops.device_matmul(a["tmp"], a["design"], a["a"], transpose_b=True)
        ops.device_cholesky_factor(a["a"], a["factor"], a["factor_status"])
    ops.device_cholesky_solve(a["factor"], a["factor_status"], a["rhs"], a["out"], a["status"])


def build_graph(a, refresh):
    builder = ti.graph.GraphBuilder()
    apply(a, refresh, builder)
    return builder.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--dtype", choices=("f32", "f64"), default="f64")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--eager", action="store_true")
    mode.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, default_fp=ti.f32, fast_math=False)
    a = buffers(getattr(ti, args.dtype))
    dtype = np.float64 if args.dtype == "f64" else np.float32
    with ExitStack() as stack:
        plans = {}
        if not args.eager:
            caps = ["spirv_has_float64", "spirv_has_int64"] if ti.cfg.arch == ti.vulkan and dtype == np.float64 else []
            module = ti.aot.Module(caps=caps) if args.archive else None
            for refresh, name in ((True, "refresh"), (False, "solve")):
                graph = stack.enter_context(closing(build_graph(a, refresh)))
                plans[refresh] = graph, graph.bind({})
                if module is not None:
                    module.add_execution_plan(name, graph, source_bindings=bindings(a, refresh))
            if module is not None:
                module.archive(args.archive)

        # [J I] diag(W, lambda I) [J I]^T = J W J^T + lambda I.
        j = np.array([[[1, 2], [0, 1], [-1, 1]], [[2, 0], [1, -1], [0, 1]]], dtype=dtype)
        design = np.concatenate((j, np.broadcast_to(np.eye(3, dtype=dtype), (2, 3, 3))), axis=2)
        weight = np.eye(5, dtype=dtype) * 0.5
        weight[:2, :2] = [[2, 0.5], [0.5, 1]]
        rhs = np.arange(12, dtype=dtype).reshape(2, 3, 2) - 5
        a["design"].from_numpy(design)
        a["weight"].from_numpy(weight)
        a["rhs"].from_numpy(rhs)
        for frame, refresh in enumerate((True, False, True)):
            if frame == 1:
                a["rhs"].from_numpy(rhs + 2)
            if frame == 2:
                design[0, 0, 0] += 1
                a["design"].from_numpy(design)
            if args.eager:
                apply(a, refresh)
                ti.sync()
            else:
                graph, bound = plans[refresh]
                graph.submit(bound).wait()
            if a["status"].to_numpy().any():
                raise RuntimeError("Cholesky failed", a["factor_status"].to_numpy(), a["status"].to_numpy())
            print("frame", frame, "refresh" if refresh else "solve", *a["out"].to_numpy()[:, 0, 0])


if __name__ == "__main__":
    main()
