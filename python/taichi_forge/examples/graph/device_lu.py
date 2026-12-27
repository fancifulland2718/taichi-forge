"""Reuse one pivoted factorization for multiple loads and transposed systems."""

import argparse
from contextlib import ExitStack, closing

import numpy as np
import taichi_forge as ti


def buffers(dtype=ti.f32, *, single=False):
    batch, columns = ((), 1) if single else ((2,), 2)
    a = {key: ti.ndarray(dtype, (*batch, 3, 3)) for key in ("a", "factor")}
    a["perm"] = ti.ndarray(ti.i32, (*batch, 3))
    for name in ("factor_status", "status", "t_status"):
        a[name] = ti.ndarray(ti.i32, batch or (1,))
    for name in ("rhs", "t_rhs", "out", "t_out"):
        a[name] = ti.ndarray(dtype, (*batch, 3, columns))
    a["product"] = ti.ndarray(dtype, (*batch, columns, columns))
    return a


def bindings(a, refresh):
    return {k: v for k, v in a.items() if refresh or k not in ("a", "product")}


def apply(a, refresh, builder=None):
    ops = ti.linalg if builder is None else builder
    lu = a["factor"], a["perm"], a["factor_status"]
    if refresh:
        ops.device_lu_factor(a["a"], *lu)
    ops.device_lu_solve(*lu, a["rhs"], a["out"], a["status"])
    ops.device_lu_solve(*lu, a["t_rhs"], a["t_out"], a["t_status"], transpose=True)
    if refresh:
        # Use this cross product only where both solves succeeded.
        ops.device_matmul(a["out"], a["t_out"], a["product"], transpose_a=True)


def build_graph(a, refresh):
    builder = ti.graph.GraphBuilder()
    apply(a, refresh, builder)
    return builder.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--dtype", choices=("f32", "f64"), default="f32")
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

        matrices = np.array([[[0, 2, 1], [1, 1, 0], [3, 0, 1]],
                             [[-2, 1, 0], [2, 2, 1], [0, 0, -3]]], dtype=dtype)
        loads = np.array([[1, -1], [-2, 0], [3, 2]], dtype=dtype)
        a["a"].from_numpy(matrices)
        for refresh in (True, False):
            a["rhs"].from_numpy(matrices @ (loads if refresh else loads + 1))
            a["t_rhs"].from_numpy(matrices.transpose(0, 2, 1) @ (loads if refresh else loads - 1))
            if args.eager:
                apply(a, refresh)
                ti.sync()
            else:
                graph, bound = plans[refresh]
                graph.submit(bound).wait()
            for key in ("factor_status", "status", "t_status"):
                codes = a[key].to_numpy()
                if codes.any():
                    raise RuntimeError(key, codes)
            print("refresh" if refresh else "solve", "first rows", *a["out"].to_numpy()[0, 0],
                  *a["t_out"].to_numpy()[0, 0])


if __name__ == "__main__":
    main()
