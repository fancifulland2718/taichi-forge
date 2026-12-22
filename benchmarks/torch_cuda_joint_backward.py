"""Two independent feature matrices, a shared parameter and a late cotangent.

Forge publishes the inputs, reuses all three buffers and consumes the Torch
gradient. Timings include these submissions and completion once per group.
The manual baseline assumes the caller knows every reader and never writes
early. The explicit staged baseline additionally knows what the second
matrix-vector product saves.
"""

import argparse
from contextlib import nullcontext
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def publish(matrix: ti.types.ndarray(ti.f32, 2), bias: ti.f32):
    for i, j in matrix:
        matrix[i, j] = bias + (i + j) % 4


@ti.kernel
def fill(vector: ti.types.ndarray(ti.f32, 1), value: ti.f32):
    for i in vector:
        vector[i] = value


@ti.kernel
def consume(grad: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f32, 1)):
    for i in grad:
        out[i] = grad[i] * 0.5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=32)
    args = parser.parse_args()
    if args.rows < 4 or args.rows % 4 or args.steps < 1:
        parser.error("need a positive multiple of four rows and at least one step")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    default, worker = torch.cuda.default_stream(), torch.cuda.Stream()
    left = torch.empty((args.rows, 64), device="cuda")
    right = ti.ndarray(ti.f32, left.shape)
    view = ti.interop.torch_cuda_view(right)
    param = torch.ones(64, device="cuda", requires_grad=True)
    late = torch.empty(args.rows, device="cuda")
    out = torch.empty_like(param)
    modes = ("manual", "nested", "joint", "explicit", "staged")

    def step(mode, bias):
        guard = mode != "manual"
        staged = mode in ("explicit", "staged")
        with ti.interop.torch_cuda_pipeline() if staged else nullcontext() as pipe:
            launch = pipe.launch_batch if staged else ti.interop.launch_torch_batch
            launch([(publish, (left, bias)), (publish, (right, 2.0))])
            inputs = left, view, param
            if not guard:
                worker.wait_stream(default)
                access = nullcontext()
            elif staged:
                access = pipe.access(reads=inputs)
            else:
                access = ti.interop.torch_cuda_access(*inputs)
            with torch.cuda.stream(worker), access:
                with ti.interop.torch_cuda_saved_values() if guard else nullcontext() as first:
                    a = left @ param
                with ti.interop.torch_cuda_saved_values() if guard else nullcontext() as second:
                    b = view @ param
                prediction = a + b

            launch([(fill, (late, 2.0))])
            with torch.cuda.stream(worker):
                if not guard:
                    worker.wait_stream(default)
                    backward = nullcontext()
                elif mode == "nested":
                    backward = first.consume(reads=(late,))
                elif mode == "explicit":
                    backward = first.consume(pipeline=pipe, reads=(view, late))
                else:
                    backward = first.consume(pipeline=pipe, also=(second,), reads=(late,))
                with backward, second.consume() if mode == "nested" else nullcontext():
                    (grad,) = torch.autograd.grad(prediction, param, grad_outputs=late)
            if not guard:
                default.wait_stream(worker)
            launch([(publish, (left, -9.0)), (publish, (right, -9.0)), (fill, (late, -9.0))])
        # The gradient is fresh and becomes visible on the entering stream at exit.
        ti.interop.launch_torch_batch([(consume, (grad, out))])
        return prediction.detach(), first, second

    for mode in modes:
        for bias in (1.0, 3.0):
            prediction, first, second = step(mode, bias)
            # Each row and column has equal numbers of residues 0 through 3.
            torch.testing.assert_close(prediction, torch.full_like(prediction, (bias + 5) * 64))
            torch.testing.assert_close(out, torch.full_like(out, (bias + 5) * args.rows))
            if first is not None:
                assert first.saved_count == second.saved_count == 1
                assert first.snapshot_bytes == second.snapshot_bytes == 0

    samples = {mode: [] for mode in modes}
    default.synchronize()
    for j in range(4 * len(modes)):
        start = j % len(modes)
        order = modes[start:] + modes[:start]
        if (j // len(modes)) % 2:
            order = order[::-1]
        for mode in order:
            t = perf_counter_ns()
            for i in range(args.steps):
                step(mode, 1.0 + i % 3)
            default.synchronize()
            samples[mode].append((perf_counter_ns() - t) / args.steps / 1e6)
    for mode in modes:
        print(f"{mode:8s} {median(samples[mode]):.4f} ms/step")


if __name__ == "__main__":
    main()
