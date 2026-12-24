"""Publish an activation used for a later backward and for a Forge update.

The operation saves its own fresh result twice. Compare automatic handoff,
manual registration on the same worker and explicit publication of a copy.
All paths keep backward protection and finish the caller stream per sample.
"""

import argparse
from itertools import permutations
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def update(image: ti.types.ndarray(ti.f32, 1), grad: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f32, 1)):
    for i in out:
        out[i] = image[i] + grad[i]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=65536)
    parser.add_argument("--steps", type=int, default=16)
    args = parser.parse_args()
    if min(args.size, args.steps) < 1:
        parser.error("positive size and steps required")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    caller, worker = torch.cuda.Stream(), torch.cuda.Stream()

    def step(mode):
        groups = []

        def render(value):
            with ti.interop.torch_cuda_saved_group(protect=True) as group:
                groups.append(group)
                image = value.sigmoid()
                score = image.square().sum()
                published = image.detach().clone() if mode == "copy" else image.detach()
                return published, score

        with ti.interop.torch_cuda_workers() as workers:
            if mode == "on":
                with workers.on(worker):
                    x.record_stream(worker)
                    image, score = render(x)
                    image.record_stream(caller)
                    score.record_stream(caller)
            else:
                image, score = workers.apply(worker, render, x)

        (group,) = groups
        assert group.saved_count == 2 and group.snapshot_bytes == 0
        (grad,) = group.call_backward(lambda: torch.autograd.grad(score, x))
        ti.interop.launch_torch_batch([(update, (image, grad, out))])
        ti.interop.torch_cuda_zero(image)

    with torch.cuda.stream(caller):
        x = torch.zeros(args.size, device="cuda", requires_grad=True)
        out = torch.empty_like(x)
        expected = torch.full_like(x, 0.75)
        samples = {"apply": [], "on": [], "copy": []}
        for mode in samples:
            step(mode)
            torch.testing.assert_close(out, expected)
        for order in list(permutations(samples)) * 2:
            for mode in order:
                caller.synchronize()
                start = perf_counter_ns()
                for _ in range(args.steps):
                    step(mode)
                caller.synchronize()
                samples[mode].append((perf_counter_ns() - start) / args.steps / 1e6)
                torch.testing.assert_close(out, expected)
        for mode, values in samples.items():
            copied = x.nbytes if mode == "copy" else 0
            print(mode, f"{median(values):.4f} ms/step, {copied} explicit device copy bytes/step")


if __name__ == "__main__":
    main()
