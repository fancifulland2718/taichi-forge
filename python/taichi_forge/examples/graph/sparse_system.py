"""Assemble a mass and stiffness system and prescribe a different component per frame."""

import argparse
from contextlib import closing, nullcontext

import numpy as np
import taichi_forge as ti


def buffers(dtype=ti.f32):
    a, extents = {}, {}
    for prefix, cap in (("t", 6), ("k", 7), ("m", 6), ("c", 9), ("e", 9)):
        extents[prefix] = ti.DeviceExtent(cap)
        a[prefix + "r"] = ti.ndarray(ti.i32, 4)
        a[prefix + "j"] = ti.ndarray(ti.i32, cap)
        a[prefix + "v"] = ti.ndarray(dtype, cap)
        a["s" + prefix] = extents[prefix].state
    for name in ("prior", "other", "gram", "combined", "eliminated", "limit", "solved", "iterations"):
        a[name] = ti.ndarray(ti.i32, 1)
    a["fixed"] = ti.ndarray(ti.i32, 3)
    a["coeff"] = ti.ndarray(dtype, 2)
    for name in ("diagonal", "rhs", "given", "corrected", "solution", "residual"):
        a[name] = ti.ndarray(dtype, 3)
    a["work"] = ti.ndarray(dtype, 12)
    return a, extents


def apply(a, extents, builder=None):
    ops = ti.linalg if builder is None else builder

    def csr(prefix):
        return a[prefix + "r"], a[prefix + "j"], a[prefix + "v"]

    ops.device_csr_gram(
        csr("t"), a["diagonal"], csr("k"), a["gram"], source_extent=extents["t"],
        extent=extents["k"], cols=3, upstream_status=a["prior"],
    )
    ops.device_csr_combine(
        csr("m"), csr("k"), a["coeff"], csr("c"), a["combined"], left_extent=extents["m"],
        right_extent=extents["k"], extent=extents["c"], cols=3, left_status=a["other"], right_status=a["gram"],
    )
    ops.device_csr_eliminate(
        csr("c"), a["rhs"], a["fixed"], a["given"], csr("e"), a["corrected"], a["eliminated"],
        source_extent=extents["c"], extent=extents["e"], upstream_status=a["combined"],
    )
    ops.device_csr_solve(
        *csr("e"), a["corrected"], a["solution"], a["residual"], a["work"], a["limit"], a["solved"],
        a["iterations"], extent=extents["e"], upstream_status=a["eliminated"],
        atol=1e-5 if a["cv"].dtype == ti.f32 else 1e-12,
    )


def build_graph(a, extents):
    builder = ti.graph.GraphBuilder()
    apply(a, extents, builder)
    return builder.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--eager", action="store_true")
    mode.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, default_fp=ti.f32, fast_math=False)
    a, extents = buffers()
    with nullcontext() if args.eager else closing(build_graph(a, extents)) as graph:
        if graph is not None:
            if args.archive:
                module = ti.aot.Module(caps=[])
                module.add_execution_plan("system", graph, source_bindings=a)
                module.archive(args.archive)
            bound = graph.bind({})
        inputs = dict(
            tr=[0, 1, 3, 5], tj=[0, 0, 1, 0, 2, -1], tv=[1, -0.5, 0.5, -2, 2, 0], st=[5, 0],
            mr=[0, 1, 3, 5], mj=[0, 1, 2, 1, 2, -1], mv=[2, 3, 1, 1, 4, 0], sm=[5, 0],
            diagonal=[0, 4, 0.5], coeff=[1, 0.5], prior=[0], other=[0], limit=[12], rhs=[0, -1.5, 12],
        )
        for key, data in inputs.items():
            a[key].from_numpy(np.array(data, np.int32 if a[key].dtype == ti.i32 else np.float32))
        # M is positive definite and K is positive semidefinite in both frames.
        for mask, given in (([1, 0, 0], [2, 0, 0]), ([0, 1, 0], [0, -2, 0])):
            a["fixed"].from_numpy(np.array(mask, np.int32))
            a["given"].from_numpy(np.array(given, np.float32))
            if graph is None:
                apply(a, extents)
                ti.sync()
            else:
                graph.submit(bound).wait()
            if a["solved"][0] != 0:
                raise RuntimeError("System assembly or solve failed")
            print("entries", a["sc"][0], a["se"][0], "rhs", *a["corrected"].to_numpy())
            print("solution", *a["solution"].to_numpy())


if __name__ == "__main__":
    main()
