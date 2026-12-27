"""Accumulate two weighted Gram matrices without staging intermediate products on the host."""

import argparse
from contextlib import closing, nullcontext

import numpy as np
import taichi_forge as ti


def buffers(dtype=ti.f64):
    return dict(
        j=ti.ndarray(dtype, (2, 3, 5)),
        weight=ti.ndarray(dtype, (5, 5)),
        tmp=ti.ndarray(dtype, (2, 3, 5)),
        out=ti.ndarray(dtype, (2, 3, 3)),
    )


def apply(a, builder=None):
    multiply = ti.linalg.device_matmul if builder is None else builder.device_matmul
    multiply(a["j"], a["weight"], a["tmp"])
    multiply(a["tmp"], a["j"], a["out"], transpose_b=True, beta=0.5)


def build_graph(a):
    builder = ti.graph.GraphBuilder()
    apply(a, builder)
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
    with nullcontext() if args.eager else closing(build_graph(a)) as graph:
        if graph is not None:
            if args.archive:
                caps = []
                if ti.cfg.arch == ti.vulkan and args.dtype == "f64":
                    caps = ["spirv_has_float64", "spirv_has_int64"]
                module = ti.aot.Module(caps=caps)
                module.add_execution_plan("gram", graph, source_bindings=a)
                module.archive(args.archive)
            bound = graph.bind({})
        j = (np.arange(30, dtype=dtype).reshape(2, 3, 5) - 10) / 8
        v = np.array([1, -1, 2, 0, 1], dtype=dtype)
        a["weight"].from_numpy(np.eye(5, dtype=dtype) + np.outer(v, v) / 4)
        a["tmp"].fill(float("nan"))
        a["out"].from_numpy(np.arange(1, 19, dtype=dtype).reshape(2, 3, 3))
        for frame in range(2):
            j[0, 0, 0] += frame
            a["j"].from_numpy(j)
            if graph is None:
                apply(a)
                ti.sync()
            else:
                graph.submit(bound).wait()
            print("frame", frame, "diagonal", *a["out"].to_numpy()[:, 0, 0])


if __name__ == "__main__":
    main()
