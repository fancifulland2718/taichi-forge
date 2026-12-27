"""Assemble variable observations, project two loads and apply J and its transpose."""

import argparse
from contextlib import closing, nullcontext

import numpy as np
import taichi_forge as ti


def buffers(dtype=ti.f64):
    return dict(
        rows=ti.ndarray(ti.i32, 12), cols=ti.ndarray(ti.i32, 12), weights=ti.ndarray(dtype, 12),
        shapes=ti.ndarray(ti.i32, 4), counts=ti.ndarray(ti.i32, 4),
        offsets=ti.ndarray(ti.i32, 10), indices=ti.ndarray(ti.i32, 12), values=ti.ndarray(dtype, 12),
        states=ti.ndarray(ti.i32, 4), assembly=ti.ndarray(ti.i32, 2),
        loads=ti.ndarray(dtype, (2, 3, 2)), mix=ti.ndarray(dtype, (2, 2)),
        x=ti.ndarray(dtype, (2, 3, 2)), y=ti.ndarray(dtype, (2, 4, 2)), z=ti.ndarray(dtype, (2, 3, 2)),
        forward=ti.ndarray(ti.i32, 2), adjoint=ti.ndarray(ti.i32, 2),
    )


def apply(a, builder=None):
    ops = ti.linalg if builder is None else builder
    csr = a["offsets"], a["indices"], a["values"]
    ops.device_coo_batch_to_csr(
        a["rows"], a["cols"], a["weights"], *csr, a["assembly"],
        shapes=a["shapes"], ncols=3, states=a["counts"], output_states=a["states"],
    )
    ops.device_matmul(a["loads"], a["mix"], a["x"])
    active = dict(shapes=a["shapes"], states=a["states"])
    ops.device_csr_batch_matmul(*csr, a["x"], a["y"], a["forward"], upstream_status=a["assembly"], **active)
    ops.device_csr_batch_matmul(
        *csr, a["y"], a["z"], a["adjoint"], transpose=True, upstream_status=a["forward"], **active,
    )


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
                caps = ["spirv_has_float64", "spirv_has_int64"] if ti.cfg.arch == ti.vulkan and dtype == np.float64 else []
                module = ti.aot.Module(caps=caps)
                module.add_execution_plan("observe", graph, source_bindings=a)
                module.archive(args.archive)
            bound = graph.bind({})

        # Each slot owns six COO entries. Entries past the count are ignored.
        a["rows"].from_numpy(np.array([2, 0, 2, 0, 0, -1, 0, 2, 1, -1, -1, -1], np.int32))
        a["cols"].from_numpy(np.array([1, 0, 2, 2, 0, -1, 1, 0, 0, -1, -1, -1], np.int32))
        a["weights"].from_numpy(np.array([3, 1.5, 1, -1, 0.5, 0, 2, -1, 3, 0, 0, 0], dtype))
        a["shapes"].from_numpy(np.array([4, 3, 3, 2], np.int32))
        a["counts"].from_numpy(np.array([5, 0, 3, 0], np.int32))
        a["loads"].from_numpy(np.array([[[1, 1], [-2, 3], [3, -4]], [[2, 1], [3, 2], [0, 0]]], dtype))
        a["mix"].from_numpy(np.array([[1, 1], [0, 1]], dtype))
        for frame in range(2):
            if frame:
                a["counts"][0] = 4
                a["rows"][0] = 1
                a["weights"][1] = 2.5
                a["loads"][0, 0, 0] = 2
            if graph is None:
                apply(a)
                ti.sync()
            else:
                graph.submit(bound).wait()
            if a["adjoint"].to_numpy().any():
                raise RuntimeError("Observation failed", a["assembly"].to_numpy(), a["forward"].to_numpy())
            print("frame", frame, "first", *a["z"].to_numpy()[0, 0])


if __name__ == "__main__":
    main()
