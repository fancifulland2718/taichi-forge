"""Fit two data sets, change observations and reuse compact Householder factors."""

import argparse
from contextlib import ExitStack, closing

import numpy as np
import taichi_forge as ti


def buffers(dtype=ti.f32, *, single=False):
    batch, columns = ((), 1) if single else ((2,), 2)
    a = {key: ti.ndarray(dtype, (*batch, 4, 2)) for key in ("a", "factor")}
    a["tau"] = ti.ndarray(dtype, (*batch, 2))
    a["out"] = ti.ndarray(dtype, (*batch, 2, columns))
    for name in ("factor_status", "status", "qt_status", "q_status"):
        a[name] = ti.ndarray(ti.i32, batch or (1,))
    for name in ("rhs", "work", "fit", "qt", "restored"):
        a[name] = ti.ndarray(dtype, (*batch, 4, columns))
    return a


def bindings(a, name):
    keys = ["factor", "tau", "factor_status", "rhs"]
    if name == "transform":
        keys.extend(("qt", "qt_status", "restored", "q_status"))
    else:
        keys.extend(("out", "work", "status"))
        if name == "refresh":
            keys.extend(("a", "fit"))
    return {key: a[key] for key in keys}


def apply(a, name, builder=None):
    ops = ti.linalg if builder is None else builder
    qr = a["factor"], a["tau"], a["factor_status"]
    if name == "transform":
        ops.device_qr_apply(*qr, a["rhs"], a["qt"], a["qt_status"], transpose=True)
        ops.device_qr_apply(*qr, a["qt"], a["restored"], a["q_status"])
        return
    if name == "refresh":
        ops.device_qr_factor(a["a"], *qr)
    elif name != "solve":
        raise ValueError(name)
    ops.device_qr_solve(*qr, a["rhs"], a["out"], a["work"], a["status"])
    if name == "refresh":
        # The product is meaningful only where the solve succeeded.
        ops.device_matmul(a["a"], a["out"], a["fit"])


def build_graph(a, name):
    builder = ti.graph.GraphBuilder()
    apply(a, name, builder)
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
            for name in ("refresh", "solve", "transform"):
                graph = stack.enter_context(closing(build_graph(a, name)))
                plans[name] = graph, graph.bind({})
                if module is not None:
                    module.add_execution_plan(name, graph, source_bindings=bindings(a, name))
            if module is not None:
                module.archive(args.archive)

        design = np.array([[1, 0], [1, 1], [1, 2], [1, 3]], dtype=dtype)
        rhs = np.array([[3, -1], [-1, 2], [1, 1], [-1, 6]], dtype=dtype)
        a["a"].from_numpy(np.stack((design, design[::-1])))
        for name in ("refresh", "solve", "transform"):
            if name != "transform":
                data = rhs if name == "refresh" else rhs + 1
                a["rhs"].from_numpy(np.stack((data, data[::-1])))
            if args.eager:
                apply(a, name)
                ti.sync()
            else:
                graph, bound = plans[name]
                graph.submit(bound).wait()
            keys = ("qt_status", "q_status") if name == "transform" else ("factor_status", "status")
            for key in keys:
                codes = a[key].to_numpy()
                if codes.any():
                    raise RuntimeError(key, codes)
            result = "restored" if name == "transform" else "out"
            print(name, "first row", *a[result].to_numpy()[0, 0])


if __name__ == "__main__":
    main()
