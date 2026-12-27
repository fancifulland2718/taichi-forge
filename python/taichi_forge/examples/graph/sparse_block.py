"""Solve a symmetric indefinite system and consume the solution in the same submission."""

import argparse
from contextlib import closing, nullcontext

import numpy as np
import taichi_forge as ti


def buffers(dtype=ti.f32):
    a, extents = {}, {}
    for prefix, rows, cap in (("m", 3, 6), ("k", 3, 7), ("a", 3, 9), ("j", 1, 4), ("h", 1, 2), ("s", 4, 14)):
        extents[prefix] = ti.DeviceExtent(cap)
        a[prefix + "r"] = ti.ndarray(ti.i32, rows + 1)
        a[prefix + "j"] = ti.ndarray(ti.i32, cap)
        a[prefix + "v"] = ti.ndarray(dtype, cap)
        a["n" + prefix] = extents[prefix].state
    for name in ("mass", "stiffness", "constraint", "lower", "combined", "assembled",
                 "limit", "solved", "iterations", "applied"):
        a[name] = ti.ndarray(ti.i32, 1)
    a["coeff"] = ti.ndarray(dtype, 2)
    for name in ("rhs", "seed", "solution", "residual", "action"):
        a[name] = ti.ndarray(dtype, 4)
    a["work"] = ti.ndarray(dtype, 16)
    return a, extents


def apply(a, extents, builder=None):
    ops = ti.linalg if builder is None else builder

    def csr(p):
        return a[p + "r"], a[p + "j"], a[p + "v"]

    ops.device_csr_combine(
        csr("m"), csr("k"), a["coeff"], csr("a"), a["combined"], left_extent=extents["m"],
        right_extent=extents["k"], extent=extents["a"], cols=3, left_status=a["mass"], right_status=a["stiffness"],
    )
    ops.device_csr_symmetric_block(
        csr("a"), csr("j"), csr("h"), csr("s"), a["assembled"], a_extent=extents["a"],
        j_extent=extents["j"], h_extent=extents["h"], extent=extents["s"],
        a_status=a["combined"], j_status=a["constraint"], h_status=a["lower"],
    )
    ops.device_csr_solve(
        *csr("s"), a["rhs"], a["solution"], a["residual"], a["work"], a["limit"], a["solved"],
        a["iterations"], extent=extents["s"], method="minres", initial=a["seed"], upstream_status=a["assembled"],
        atol=2e-5 if a["sv"].dtype == ti.f32 else 2e-12,
    )
    ops.device_csr_matvec(
        *csr("s"), a["solution"], a["action"], a["applied"], extent=extents["s"], upstream_status=a["solved"],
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
                module.add_execution_plan("block", graph, source_bindings=a)
                module.archive(args.archive)
            bound = graph.bind({})
        inputs = dict(
            mr=[0, 1, 3, 5], mj=[0, 1, 2, 1, 2, -1], mv=[2, 3, 1, 1, 4, 0], nm=[5, 0],
            kr=[0, 3, 5, 7], kj=[0, 1, 2, 0, 1, 0, 2], kv=[3, -1, -2, -1, 1, -2, 2], nk=[7, 0],
            coeff=[1, 0.5], mass=[0], stiffness=[0], constraint=[0], lower=[0], seed=[0] * 4, limit=[12],
        )
        for frame in (
            dict(jr=[0, 2], jj=[0, 1, -1, -1], jv=[1, -1, 0, 0], nj=[2, 0],
                 hr=[0, 0], hj=[-1, -1], hv=[0, 0], nh=[0, 0], rhs=[6.5, -3.5, 12, 3]),
            dict(jr=[0, 2], jj=[2, 1, -1, -1], jv=[1, 1, 0, 0], nj=[2, 0],
                 hr=[0, 1], hj=[0, -1], hv=[-0.5, 0], nh=[1, 0], rhs=[4.5, -2.5, 11, 2.5]),
        ):
            for key, data in dict(inputs, **frame).items():
                a[key].from_numpy(np.array(data, np.int32 if a[key].dtype == ti.i32 else np.float32))
            if graph is None:
                apply(a, extents)
                ti.sync()
            else:
                graph.submit(bound).wait()
            if a["applied"][0] != 0:
                codes = [a[k][0] for k in ("combined", "assembled", "solved", "applied")]
                raise RuntimeError(f"Block system failed with statuses {codes}")
            print("entries", a["ns"][0], "steps", a["iterations"][0])
            print("solution", *a["solution"].to_numpy())
            print("action", *a["action"].to_numpy())


if __name__ == "__main__":
    main()
