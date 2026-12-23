"""Two independent forwards and reverse-order CUDA gradients for a Forge update.

Both paths protect the same saves and late inputs. Compare complete steps
including input reuse and caller completion. Each branch has its own leaf.
"""

import argparse
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def update(a: ti.types.ndarray(ti.f32, 1), b: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f32, 1)):
    for i in out:
        out[i] = a[i] + 2 * b[i]


def manual(group, stream, operation, dy):
    caller = torch.cuda.current_stream()
    with torch.cuda.stream(stream), group.consume(reads=(dy,)):
        stream.wait_stream(caller)
        try:
            result = operation(dy)
            result.record_stream(caller)
            return result
        finally:
            try:
                caller.wait_stream(stream)
            except BaseException:
                stream.synchronize()
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=65536)
    parser.add_argument("--steps", type=int, default=32)
    args = parser.parse_args()
    if min(args.size, args.steps) <= 0:
        parser.error("size and steps must be positive")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    caller = torch.cuda.Stream()
    left, right = torch.cuda.Stream(), torch.cuda.Stream()

    def step(streams, dispatch):
        groups = []

        def forward(x, w):
            with ti.interop.torch_cuda_saved_group(protect=True) as group:
                groups.append(group)
                return x * w

        for index, buf in enumerate(inputs):
            buf.fill_(index + 2)
        with ti.interop.torch_cuda_workers() as workers:
            outputs = [workers.apply(st, forward, x, w) for st, x, w in zip(streams, inputs, weights)]
        gradients = []
        for i in (1, 0):
            # The coordinator supplies this operand only after both forwards.
            late.fill_(4 + i)

            def backward(dy, index=i):
                return torch.autograd.grad(outputs[index], weights[index], dy)[0]

            if dispatch:
                grad = groups[i].call_backward(backward, late)
            else:
                grad = manual(groups[i], streams[i], backward, late)
            gradients.append(grad)
            ti.interop.torch_cuda_zero(inputs[i], late)
        ti.interop.launch_torch_batch([(update, (*gradients, out))])
        assert all(group.saved_count == 1 and not group.snapshot_bytes for group in groups)

    with torch.cuda.stream(caller):
        inputs = [torch.empty(args.size, device="cuda") for _ in range(2)]
        weights = [torch.ones_like(x, requires_grad=True) for x in inputs]
        late = torch.empty(2 * args.size, device="cuda")[::2]
        out = torch.empty_like(inputs[0])
        samples = {False: [], True: []}
        for dispatch in samples:
            step((left, right), dispatch)
            torch.testing.assert_close(out, torch.full_like(out, 31))
        caller.synchronize()
        for j in range(12):
            for dispatch in (j % 2 == 0, j % 2 != 0):
                start = perf_counter_ns()
                for i in range(args.steps):
                    step((right, left) if i % 2 else (left, right), dispatch)
                caller.synchronize()
                samples[dispatch].append((perf_counter_ns() - start) / args.steps / 1e6)
                torch.testing.assert_close(out, torch.full_like(out, 31))
        for dispatch, values in samples.items():
            print("call_backward" if dispatch else "manual", f"{median(values):.4f} ms/step")


if __name__ == "__main__":
    main()
