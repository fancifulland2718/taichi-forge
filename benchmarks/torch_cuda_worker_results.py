"""Time Forge prediction, independent Torch gradients and Forge feedback.

The caller owns the state and the prediction slot. Each objective produces
a fresh gradient, consumed once on the caller. Compare fixed handoffs with
worker groups, including the allocator records needed by the manual paths.
"""

import argparse
from contextlib import nullcontext
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def predict(state: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f32, 1), offset: ti.f32):
    for i in state:
        out[i] = state[i] + offset


@ti.kernel
def update(state: ti.types.ndarray(ti.f32, 1), a: ti.types.ndarray(ti.f32, 1), b: ti.types.ndarray(ti.f32, 1)):
    for i in state:
        state[i] -= (a[i] + b[i]) / 16.0


def gradient(prediction, target):
    x = prediction.detach().requires_grad_()
    (grad,) = torch.autograd.grad((x - target).square().sum(), x)
    return grad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=65536)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.size, args.rounds) < 1:
        parser.error("positive size, steps and rounds required")

    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    owner = torch.cuda.default_stream()
    pool = [torch.cuda.Stream(), torch.cuda.Stream()]
    ready = torch.cuda.Event()
    done = [torch.cuda.Event(), torch.cuda.Event()]
    modes = ["direct", "events", "on", "apply"]
    if args.reverse:
        modes.reverse()

    def submit(mode, group, index, step, target):
        if mode == "direct":
            return gradient(slot, target)
        stream = pool[(index + step) % 2]
        if mode == "apply":
            return group.apply(stream, gradient, slot, target)
        if mode == "events":
            stream.wait_event(ready)
        with group.on(stream) if group else torch.cuda.stream(stream):
            try:
                slot.record_stream(stream)
                target.record_stream(stream)
                result = gradient(slot, target)
                result.record_stream(owner)
                return result
            finally:
                if mode == "events":
                    stream.record_event(done[index])

    def step_once(mode, step, check):
        offset = (step % 4) / 16
        ti.interop.launch_torch_batch([(predict, (state, slot, offset))])
        if mode == "events":
            owner.record_event(ready)
        with ti.interop.torch_cuda_workers() if mode in ("apply", "on") else nullcontext() as group:
            a, b = (submit(mode, group, i, step, t) for i, t in enumerate(targets))
        if mode == "events":
            for event in done:
                owner.wait_event(event)
        if check:
            torch.testing.assert_close(a, 2 * (current + offset - targets[0]))
            torch.testing.assert_close(b, 2 * (current + offset - targets[1]))
        ti.interop.launch_torch_batch([(update, (state, a, b))])

    def run(mode, check=False):
        current.copy_(initial)
        owner.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter_ns()
        for step in range(args.steps):
            step_once(mode, step, check)
        owner.synchronize()
        duration = (perf_counter_ns() - start) / (args.steps * 1e6)
        peak = torch.cuda.max_memory_allocated() - baseline
        torch.testing.assert_close(current, expected, rtol=1e-5, atol=1e-6)
        return duration, peak

    with torch.cuda.stream(owner):
        state = ti.ndarray(ti.f32, args.size)
        current = ti.interop.torch_cuda_view(state)
        initial = torch.linspace(-1, 1, args.size, device="cuda")
        slot = torch.empty_like(initial)
        targets = torch.linspace(0, 1, 2 * args.size, device="cuda").view(-1, 2).unbind(1)
        expected = initial
        for step in range(args.steps):
            expected = 0.75 * expected + (targets[0] + targets[1]) / 8 - (step % 4) / 64
        for mode in modes:
            run(mode, check=True)
        samples = {mode: [] for mode in modes}
        for i in range(args.rounds):
            k = i % len(modes)
            for mode in modes[k:] + modes[:k]:
                samples[mode].append(run(mode))
        for mode, rows in samples.items():
            delta = median(a[0] - b[0] for a, b in zip(rows, samples["events"]))
            print(mode, "ms/step", median(t for t, _ in rows), "vs events", delta, "peak B", median(p for _, p in rows))


if __name__ == "__main__":
    main()
