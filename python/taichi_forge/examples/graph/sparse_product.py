"""Assemble a weighted gradient operator, apply it and solve the anchored system."""

import argparse
from contextlib import closing, nullcontext

import numpy as np
import taichi_forge as ti


@ti.kernel
def select_solve(request: ti.types.ndarray(ti.i32, 1), applied: ti.types.ndarray(ti.i32, 1),
                 ready: ti.types.ndarray(ti.i32, 1)):
    # The example requests CG only for known positive definite frames.
    ready[0] = ti.cast(request[0] != 1 or applied[0] != 0, ti.i32)


def buffers(dtype=ti.f32):
    source, result = ti.DeviceExtent(6), ti.DeviceExtent(7)
    a = dict(
        ar=ti.ndarray(ti.i32, 4), aj=ti.ndarray(ti.i32, 6), av=ti.ndarray(dtype, 6), sa=source.state,
        prior=ti.ndarray(ti.i32, 1), diagonal=ti.ndarray(dtype, 3),
        cr=ti.ndarray(ti.i32, 4), cj=ti.ndarray(ti.i32, 7), cv=ti.ndarray(dtype, 7), state=result.state,
        product=ti.ndarray(ti.i32, 1), applied=ti.ndarray(ti.i32, 1),
        x=ti.ndarray(dtype, (3, 2)), y=ti.ndarray(dtype, (3, 2)),
        request=ti.ndarray(ti.i32, 1), ready=ti.ndarray(ti.i32, 1),
        rhs=ti.ndarray(dtype, 3), solution=ti.ndarray(dtype, 3), residual=ti.ndarray(dtype, 3),
        work=ti.ndarray(dtype, 12), limit=ti.ndarray(ti.i32, 1), solved=ti.ndarray(ti.i32, 1),
        iterations=ti.ndarray(ti.i32, 1),
    )
    return a, (source, result)


def apply(a, extents, builder=None):
    source, result = extents
    ops = ti.linalg if builder is None else builder
    left = a["ar"], a["aj"], a["av"]
    out = a["cr"], a["cj"], a["cv"]
    ops.device_csr_gram(
        left, a["diagonal"], out, a["product"], source_extent=source, extent=result,
        cols=3, upstream_status=a["prior"],
    )
    ops.device_csr_matmul(*out, a["x"], a["y"], a["applied"], extent=result, upstream_status=a["product"])
    args = a["request"], a["applied"], a["ready"]
    if builder is None:
        select_solve(*args)
    else:
        builder.dispatch(select_solve, *args)
    ops.device_csr_solve(
        *out, a["rhs"], a["solution"], a["residual"], a["work"], a["limit"], a["solved"], a["iterations"],
        extent=result, upstream_status=a["ready"], atol=1e-5 if a["cv"].dtype == ti.f32 else 1e-12,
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
                module.add_execution_plan("gram", graph, source_bindings=a)
                module.archive(args.archive)
            bound = graph.bind({})
        a["prior"].fill(0)
        a["ar"].from_numpy(np.array([0, 1, 3, 5], np.int32))
        a["aj"].from_numpy(np.array([0, 0, 1, 0, 2, -1], np.int32))
        a["av"].from_numpy(np.array([1, -0.5, 0.5, -2, 2, 0], np.float32))
        a["sa"].from_numpy(np.array([5, 0], np.int32))
        a["x"].from_numpy(np.array([[1, 1], [5, 1], [4, 1]], np.float32))
        a["rhs"].from_numpy(np.array([-9, 4, 6], np.float32))
        a["limit"].fill(12)
        for anchor in (0, 1):
            a["diagonal"].from_numpy(np.array([anchor, 4, 0.5], np.float32))
            a["request"].fill(anchor)
            if graph is None:
                apply(a, extents)
                ti.sync()
            else:
                graph.submit(bound).wait()
            print("entries", a["state"][0], "action", *a["y"].to_numpy()[:, 0])
            if a["solved"][0] == 0:
                print("solution", *a["solution"].to_numpy())
            else:
                print("CG skipped", a["solved"][0])


if __name__ == "__main__":
    main()
