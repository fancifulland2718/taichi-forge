"""Measure a CUDA residual image, its norm and a later host decision.

The fixed route reuses one native slot per outstanding image. The grouped
route orders the same slots with pipeline stages. Dynamic creates a new
Forge allocation per image and imports the producer's ready work after
allocation. Consume each window in reverse. A separate untimed run checks
Python storage references, not physical memory returned to the driver.
"""

import argparse
from contextlib import nullcontext
from statistics import median
from time import perf_counter_ns
from weakref import ref

import torch

import taichi_forge as ti


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, default=512)
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if min(args.side, args.window, args.frames, args.rounds) < 1 or args.frames % args.window:
        parser.error("use positive dimensions and whole windows")

    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    shape = (3, args.side, args.side)
    owner, reader = torch.cuda.Stream(), torch.cuda.Stream()
    workers = torch.cuda.Stream(), torch.cuda.Stream()
    slots = [ti.ndarray(ti.f32, shape) for _ in range(args.window)]
    views = list(map(ti.interop.torch_cuda_view, slots))
    ready, done = ([torch.cuda.Event() for _ in slots] for _ in range(2))
    target = torch.ones(shape, device="cuda")
    inputs = [torch.full_like(target, i + 2) for i in range(args.window + 1)]
    expected = [torch.linalg.vector_norm(x - target).item() for x in inputs]
    owner.wait_stream(torch.cuda.default_stream())

    # Rotate values between windows so stale slot contents cannot pass.
    def index(i):
        return i % len(inputs)

    def submit(mode, group, i, tracked):
        j = i % args.window
        worker = workers[i % 2]
        if mode == "fixed":
            torch.sub(inputs[index(i)], target, out=views[j])
            worker.wait_event(owner.record_event(ready[j]))
            with torch.cuda.stream(worker):
                score = torch.linalg.vector_norm(views[j])
                reader.wait_event(worker.record_event(done[j]))
            with torch.cuda.stream(reader):
                score.record_stream(reader)
                return ti.interop.torch_cuda_readback([score], as_values=True)

        dynamic = mode == "dynamic"
        slot = ti.ndarray(ti.f32, shape) if dynamic else slots[j]
        with ti.interop.torch_cuda_pipeline(share=group) if dynamic else nullcontext(group) as pipe:
            residual = pipe.apply(torch.sub, inputs[index(i)], target, out=slot)
            if tracked is not None and dynamic:
                tracked.append(ref(residual.untyped_storage()))
            with torch.cuda.stream(worker):
                score = pipe.apply(torch.linalg.vector_norm, slot)
            with torch.cuda.stream(reader):
                ticket = pipe.readback([score], as_values=True)
            if dynamic:
                pipe.return_only()
        return ticket

    def run(mode, *, trace=False):
        pending = []
        tracked = [] if trace else None
        retained = []
        with ti.interop.torch_cuda_pipeline() if mode != "fixed" else nullcontext() as group:
            for i in range(args.frames):
                pending.append(submit(mode, group, i, tracked))
                if len(pending) == args.window:
                    for j in reversed(range(args.window)):
                        value = pending[j].wait()
                        assert value == (expected[index(i + 1 - args.window + j)],)
                    pending.clear()
                    if trace and tracked:
                        retained.append(sum(t() is not None for t in tracked))
                        tracked.clear()
        owner.synchronize()
        return retained

    modes = ["fixed", "grouped", "dynamic"]
    if args.reverse:
        modes.reverse()
    samples = {m: [] for m in modes}
    with torch.cuda.stream(owner):
        for mode in modes:
            retained = run(mode, trace=True)
            if retained:
                print(f"{mode} live storage wrappers from each completed window={retained}")
        for r in range(args.rounds):
            pivot = r % len(modes)
            for mode in modes[pivot:] + modes[:pivot]:
                start = perf_counter_ns()
                run(mode)
                samples[mode].append((perf_counter_ns() - start) / 1e6 / args.frames)

    print(f"frames={args.frames} window={args.window} residual={target.nbytes} B readback=4 B/frame")
    for mode in modes:
        print(f"{mode:8} {median(samples[mode]):.4f} ms/frame")


if __name__ == "__main__":
    main()
