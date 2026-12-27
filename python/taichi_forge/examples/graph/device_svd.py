"""Fit redundant columns and change observations without repeating the SVD."""

import argparse
from contextlib import ExitStack, closing

import numpy as np
import taichi_forge as ti


def buffers(dtype=ti.f32, *, shape=(2, 4, 3), columns=2):
    *batch, m, n = shape
    k = min(m, n)
    a = dict(a=ti.ndarray(dtype, shape), u=ti.ndarray(dtype, (*batch, m, k)),
             s=ti.ndarray(dtype, (*batch, k)), v=ti.ndarray(dtype, (*batch, n, k)),
             out=ti.ndarray(dtype, (*batch, n, columns)))
    for name in ("rhs", "fit"):
        a[name] = ti.ndarray(dtype, (*batch, m, columns))
    for name in ("factor_status", "rank", "status"):
        a[name] = ti.ndarray(ti.i32, tuple(batch) or (1,))
    return a


def bindings(a, name):
    return {key: buf for key, buf in a.items() if name == "refresh" or key not in ("a", "fit")}


def apply(a, name, builder=None, *, max_sweeps=32, rcond=None):
    ops = ti.linalg if builder is None else builder
    factors = a["u"], a["s"], a["v"], a["factor_status"]
    if name == "refresh":
        ops.device_svd_factor(a["a"], *factors, max_sweeps=max_sweeps)
    elif name != "solve":
        raise ValueError(name)
    ops.device_svd_solve(*factors, a["rhs"], a["out"], a["rank"], a["status"], rcond=rcond)
    if name == "refresh":
        # Consume the fit only for systems with successful factor and solve statuses.
        ops.device_matmul(a["a"], a["out"], a["fit"])


def build_graph(a, name, **options):
    builder = ti.graph.GraphBuilder()
    apply(a, name, builder, **options)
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
            for name in ("refresh", "solve"):
                graph = stack.enter_context(closing(build_graph(a, name)))
                plans[name] = graph, graph.bind({})
                if module is not None:
                    module.add_execution_plan(name, graph, source_bindings=bindings(a, name))
            if module is not None:
                module.archive(args.archive)

        design = np.array([[1, 1, 0], [1, 1, 1], [1, 1, 2], [1, 1, 3]], dtype=dtype)
        rhs = np.array([[3, -1], [-1, 2], [1, 1], [-1, 6]], dtype=dtype)
        a["a"].from_numpy(np.stack((design, design[::-1])))
        for name in ("refresh", "solve"):
            data = rhs if name == "refresh" else rhs + 1
            a["rhs"].from_numpy(np.stack((data, data[::-1])))
            if args.eager:
                apply(a, name)
                ti.sync()
            else:
                graph, bound = plans[name]
                graph.submit(bound).wait()
            for key in ("factor_status", "status"):
                codes = a[key].to_numpy()
                if codes.any():
                    raise RuntimeError(key, codes)
            print(name, "ranks", a["rank"].to_numpy(), "first row", *a["out"].to_numpy()[0, 0])


if __name__ == "__main__":
    main()
