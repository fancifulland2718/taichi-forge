"""Time Forge prediction, independent Torch gradients and Forge feedback.

The caller owns the state and the prediction slot. Each objective produces
a fresh gradient, consumed once on the caller. Compare fixed handoffs with
worker groups, including the allocator records needed by the manual paths.
With --tail-cycles, also queue a diagnostic behind one gradient. Each step
finishes both the update and the diagnostic before reusing the slot.
Use --native for a Forge prediction slot. Manual paths hold the exported
view for the entire run. The copy control clones once per step.

With --out, compute the same gradients analytically in every mode and
write two reusable Forge slots. Here the copy control copies both fresh
outputs into those slots. The fresh control lends Torch results directly.
Reported peaks exclude the two persistent Forge allocations.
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


def analytic_gradient(prediction, target, *, out=None):
    return torch.sub(prediction, target, out=out).mul_(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=65536)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--out", action="store_true", help="write gradients into preallocated Forge arrays")
    parser.add_argument("--native", action="store_true", help="predict into a Forge-owned CUDA array")
    parser.add_argument("--tail-cycles", type=int, help="add a diagnostic with this many CUDA sleep cycles")
    parser.add_argument("--trace-ready", action="store_true", help="also sample update and group completion separately")
    args = parser.parse_args()
    if args.trace_ready and args.tail_cycles is None:
        parser.error("--trace-ready requires --tail-cycles")
    if args.tail_cycles is not None and args.tail_cycles < 0:
        parser.error("tail cycles must be nonnegative")
    if min(args.steps, args.size, args.rounds) < 1:
        parser.error("positive size, steps and rounds required")

    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    owner = torch.cuda.default_stream()
    pool = [torch.cuda.Stream(), torch.cuda.Stream()]
    ready = torch.cuda.Event()
    done = [torch.cuda.Event(), torch.cuda.Event()]
    modes = ["direct", "events", "on", "apply"]
    if args.tail_cycles is not None:
        modes = ["events", "whole", "split", "join"]
    elif args.out:
        modes.extend(("fresh", "copy"))
    elif args.native:
        modes.append("copy")
    if args.reverse:
        modes.reverse()

    operation = analytic_gradient if args.out else gradient

    def submit(mode, group, index, step, target, source):
        if mode == "direct":
            return operation(slot, target, out=views[index]) if args.out else operation(slot, target)
        stream = pool[(index + step) % 2]
        if mode in ("apply", "whole", "split", "join", "copy", "fresh"):
            if args.out and mode not in ("fresh", "copy"):
                return group.apply(stream, operation, source, target, out=buffers[index])
            return group.apply(stream, operation, source, target)
        if mode == "events":
            stream.wait_event(ready)
        with group.on(stream) if group else torch.cuda.stream(stream):
            try:
                if not args.native:
                    slot.record_stream(stream)
                target.record_stream(stream)
                if args.out:
                    return operation(slot, target, out=views[index])
                result = operation(slot, target)
                result.record_stream(owner)
                return result
            finally:
                if mode == "events":
                    stream.record_event(done[index])

    def step_once(mode, step, check):
        offset = (step % 4) / 16
        ti.interop.launch_torch_batch([(predict, (state, prediction, offset))])
        if mode == "events":
            owner.record_event(ready)
        source = slot.clone() if mode == "copy" and not args.out else prediction
        workers = ti.interop.torch_cuda_workers() if mode in ("apply", "on", "copy", "fresh") else nullcontext()
        with workers as group:
            a, b = (submit(mode, group, i, step, t, source) for i, t in enumerate(targets))
        if mode == "events":
            for event in done:
                owner.wait_event(event)
        if check:
            torch.testing.assert_close(a, 2 * (current + offset - targets[0]))
            torch.testing.assert_close(b, 2 * (current + offset - targets[1]))
        if args.out and mode == "copy":
            views[0].copy_(a)
            views[1].copy_(b)
        values = buffers if args.out and mode != "fresh" else (a, b)
        ti.interop.launch_torch_batch([(update, (state, *values))])

    def diagnostic(x):
        if args.tail_cycles:
            torch.cuda._sleep(args.tail_cycles)
        return x.square().mean()

    tail = torch.cuda.Event()

    def step_with_tail(mode, step, check, stamps=None):
        if stamps is not None:
            stamps[0].record(owner)
        offset = (step % 4) / 16
        ti.interop.launch_torch_batch([(predict, (state, prediction, offset))])
        stream = pool[step % 2]
        if mode == "events":
            owner.record_event(ready)
        # A split schedule needs the two sets of consumers known in advance.
        with ti.interop.torch_cuda_workers() if mode in ("join", "split") else nullcontext() as outer:
            with ti.interop.torch_cuda_workers() if mode in ("whole", "split") else nullcontext(outer) as group:
                a, b = (submit(mode, group, i, step, t, prediction) for i, t in enumerate(targets))
                if mode == "events":
                    # This stream already has the first gradient and its input.
                    with torch.cuda.stream(stream):
                        try:
                            metric = diagnostic(slot)
                            metric.record_stream(owner)
                        finally:
                            stream.record_event(tail)
                else:
                    diagnostics = outer if mode == "split" else group
                    metric = diagnostics.apply(stream, diagnostic, prediction)
                if mode == "join":
                    group.join(b, a)
            if mode == "events":
                for event in done:
                    owner.wait_event(event)
            if check:
                torch.testing.assert_close(a, 2 * (current + offset - targets[0]))
                torch.testing.assert_close(b, 2 * (current + offset - targets[1]))
            values = buffers if args.out else (a, b)
            ti.interop.launch_torch_batch([(update, (state, *values))])
            if stamps is not None:
                stamps[1].record(owner)
            if mode == "events":
                owner.wait_event(tail)
        if stamps is not None:
            stamps[2].record(owner)
        if check:
            torch.testing.assert_close(metric, slot.square().mean())

    advance = step_once if args.tail_cycles is None else step_with_tail

    def run(mode, check=False):
        current.copy_(initial)
        owner.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter_ns()
        for step in range(args.steps):
            advance(mode, step, check)
        owner.synchronize()
        duration = (perf_counter_ns() - start) / (args.steps * 1e6)
        peak = torch.cuda.max_memory_allocated() - baseline
        torch.testing.assert_close(current, expected, rtol=1e-5, atol=1e-6)
        return duration, peak

    with torch.cuda.stream(owner):
        state = ti.ndarray(ti.f32, args.size)
        current = ti.interop.torch_cuda_view(state)
        initial = torch.linspace(-1, 1, args.size, device="cuda")
        prediction = ti.ndarray(ti.f32, args.size) if args.native else torch.empty_like(initial)
        slot = ti.interop.torch_cuda_view(prediction) if args.native else prediction
        if args.out:
            buffers = tuple(ti.ndarray(ti.f32, args.size) for _ in range(2))
            views = tuple(ti.interop.torch_cuda_view(dst) for dst in buffers)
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

        if args.out:
            print("Forge output slots B", sum(view.nbytes for view in views))
        if "copy" in modes:
            print("copy control B/step", 2 * slot.nbytes if args.out else slot.nbytes)

        if args.trace_ready:
            # A separate pass keeps event recording out of the step timing.
            samples = [tuple(torch.cuda.Event(enable_timing=True) for _ in range(3)) for _ in range(args.steps)]
            for stamps in samples:
                for event in stamps:
                    event.record(owner)
            for mode in modes:
                current.copy_(initial)
                owner.synchronize()
                for step, stamps in enumerate(samples):
                    step_with_tail(mode, step, False, stamps)
                owner.synchronize()
                torch.testing.assert_close(current, expected, rtol=1e-5, atol=1e-6)
                ready_ms = median(start.elapsed_time(update_done) for start, update_done, _ in samples)
                total_ms = median(start.elapsed_time(end) for start, _, end in samples)
                print(mode, "CUDA ms to update", ready_ms, "to finish both", total_ms)


if __name__ == "__main__":
    main()
