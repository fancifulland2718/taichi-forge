"""Reuse a Cholesky metric and signed modes for weighted subspace projections."""

import argparse
from contextlib import ExitStack, closing

import numpy as np
import taichi_forge as ti


def buffers(dtype=ti.f32, *, group="batch"):
    batch, n, r = {"batch": ((2,), 2, 2), "single": ((), 4, 1)}[group]
    a = dict(values=ti.ndarray(dtype, (*batch, n)))
    for key in ("a", "vectors", "dual"):
        a[key] = ti.ndarray(dtype, (*batch, n, n))
    for key in ("rhs", "out"):
        a[key] = ti.ndarray(dtype, (*batch, n, r))
    for key in ("eig_status", "status"):
        a[key] = ti.ndarray(ti.i32, batch or (1,))
    if batch:
        a.update(m=ti.ndarray(dtype, a["a"].shape), factor=ti.ndarray(dtype, a["a"].shape),
                 factor_status=ti.ndarray(ti.i32, batch))
    return a


def bindings(a, name):
    keys = ["values", "vectors", "dual", "eig_status", "rhs", "out", "status"]
    if name not in ("project", "null"):
        keys.append("a")
    if name in ("refresh", "stiffness"):
        keys.extend(("factor", "factor_status"))
    if name == "refresh":
        keys.append("m")
    return {key: a[key] for key in keys}


def apply(a, name, builder=None):
    ops = ti.linalg if builder is None else builder
    modes = a["values"], a["vectors"], a["dual"], a["eig_status"]
    if name == "refresh":
        ops.device_cholesky_factor(a["m"], a["factor"], a["factor_status"])
    if name in ("refresh", "stiffness"):
        ops.device_eigh(a["a"], *modes, metric_factor=a["factor"], metric_status=a["factor_status"])
    elif name in ("standard", "limited"):
        ops.device_eigh(a["a"], *modes, max_sweeps=1 if name == "limited" else 32)
    elif name not in ("null", "project"):
        raise ValueError(name)
    lower, upper = (1.5, None) if "m" in a else ((-0.5, 0.5) if name == "null" else (0.5, None))
    ops.device_modal_project(*modes, a["rhs"], a["out"], a["status"], lower=lower, upper=upper)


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
            for name in ("refresh", "stiffness", "project"):
                graph = stack.enter_context(closing(build_graph(a, name)))
                plans[name] = graph, graph.bind({})
                if module is not None:
                    module.add_execution_plan(name, graph, source_bindings=bindings(a, name))
            if module is not None:
                module.archive(args.archive)

        eye = np.eye(2, dtype=dtype)
        m = np.array([[2, 1], [1, 2]], dtype=dtype)
        k = np.array([[3, 0], [0, 0]], dtype=dtype)
        peer = np.diag([-1, 4]).astype(dtype)
        a["m"].from_numpy(np.stack((m, eye)))
        a["a"].from_numpy(np.stack((k, peer)))
        a["rhs"].from_numpy(np.stack((eye, eye)))
        for name in ("refresh", "stiffness", "project"):
            if name == "stiffness":
                a["a"].from_numpy(np.stack((k + m, peer)))
            if name == "project":
                x = np.array([[2, -1], [3, 0]], dtype=dtype)
                a["rhs"].from_numpy(np.stack((x, eye)))
            if args.eager:
                apply(a, name)
                ti.sync()
            else:
                graph, bound = plans[name]
                graph.submit(bound).wait()
            for key in ("factor_status", "eig_status", "status"):
                codes = a[key].to_numpy()
                if codes.any():
                    raise RuntimeError(key, codes)
            print(name, "spectrum", *a["values"].to_numpy()[0], "projection", *a["out"].to_numpy()[0].ravel())


if __name__ == "__main__":
    main()
