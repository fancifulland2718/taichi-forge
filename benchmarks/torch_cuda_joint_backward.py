"""Independent feature matrices, a shared parameter and a late cotangent.

Forge publishes the inputs, reuses the buffers and consumes the Torch
gradient. Timings include these submissions and completion once per group.
The manual baseline assumes the caller knows every reader and never writes
early. The explicit staged baseline additionally knows which inputs the other
branches save. With --alternate a third projection runs on odd steps.
"""

import argparse
from contextlib import ExitStack, nullcontext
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
    parser.add_argument("--alternate", action="store_true", help="add a third branch on odd steps")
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
    extra = torch.empty_like(left) if args.alternate else None
    modes = ("manual", "nested", "joint", "group", "explicit", "staged", "staged_group")

    def project(matrix, guard, scopes):
        with ti.interop.torch_cuda_saved_values() if guard else nullcontext() as saves:
            if scopes is not None:
                scopes.append(saves)
            return matrix @ param

    def step(mode, bias, third):
        guard = mode != "manual"
        grouped = mode in ("group", "staged_group")
        staged = mode in ("explicit", "staged", "staged_group")
        scopes = [] if guard and not grouped else None
        matrices = (left, view, extra) if third else (left, view)
        with ti.interop.torch_cuda_pipeline() if staged else nullcontext() as pipe:
            launch = pipe.launch_batch if staged else ti.interop.launch_torch_batch
            commands = [(publish, (left, bias)), (publish, (right, 2.0))]
            if third:
                commands.append((publish, (extra, 4.0)))
            launch(commands)
            inputs = (*matrices, param)
            if not guard:
                worker.wait_stream(default)
                access = nullcontext()
            elif staged:
                access = pipe.access(reads=inputs)
            else:
                access = ti.interop.torch_cuda_access(*inputs)
            with torch.cuda.stream(worker), access:
                with ti.interop.torch_cuda_saved_group() if grouped else nullcontext() as group:
                    prediction = project(left, guard, scopes) + project(view, guard, scopes)
                    if third:
                        prediction = prediction + project(extra, guard, scopes)

            launch([(fill, (late, 2.0))])
            with torch.cuda.stream(worker):
                if not guard:
                    worker.wait_stream(default)
                    backward = nullcontext()
                elif grouped:
                    backward = group.consume(pipeline=pipe, reads=(late,))
                elif mode == "explicit":
                    backward = scopes[0].consume(pipeline=pipe, reads=(*matrices[1:], late))
                elif mode == "nested":
                    backward = scopes[0].consume(reads=(late,))
                else:
                    backward = scopes[0].consume(pipeline=pipe, also=scopes[1:], reads=(late,))
                with backward, ExitStack() if mode == "nested" else nullcontext() as stack:
                    if mode == "nested":
                        for scope in scopes[1:]:
                            stack.enter_context(scope.consume())
                    (grad,) = torch.autograd.grad(prediction, param, grad_outputs=late)
            if not guard:
                default.wait_stream(worker)
            reuse = [(publish, (left, -9.0)), (publish, (right, -9.0)), (fill, (late, -9.0))]
            if third:
                reuse.append((publish, (extra, -9.0)))
            launch(reuse)
        # The gradient is fresh and becomes visible on the entering stream at exit.
        ti.interop.launch_torch_batch([(consume, (grad, out))])
        return prediction.detach(), (group,) if grouped else scopes

    for mode in modes:
        for bias, third in ((1.0, False), (3.0, args.alternate)):
            prediction, scopes = step(mode, bias, third)
            # Each row and column has equal numbers of residues 0 through 3.
            expected = bias + 5 + (5.5 if third else 0)
            torch.testing.assert_close(prediction, torch.full_like(prediction, expected * 64))
            torch.testing.assert_close(out, torch.full_like(out, expected * args.rows))
            if scopes:
                assert sum(s.saved_count for s in scopes) == 2 + int(third)
                assert sum(s.snapshot_bytes for s in scopes) == 0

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
                step(mode, 1.0 + i % 3, args.alternate and i % 2 == 1)
            default.synchronize()
            samples[mode].append((perf_counter_ns() - t) / args.steps / 1e6)
    for mode in modes:
        print(f"{mode:12s} {median(samples[mode]):.4f} ms/step")


if __name__ == "__main__":
    main()
