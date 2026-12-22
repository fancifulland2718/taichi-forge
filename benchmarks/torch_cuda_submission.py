"""Measure caller completion for a chain of mixed Forge and Torch operations.

Each link writes a fresh tensor. The repeated path runs Torch on the caller
stream. All grouped paths move Torch work to the Forge stream. The fixed
control knows the device, bindings and stream arrangement in advance.
"""

import argparse
from contextlib import contextmanager
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def increment(x: ti.types.ndarray(ti.i32, 1), y: ti.types.ndarray(ti.i32, 1)):
    for i in x:
        y[i] = x[i] + 1


def chain(x, depth):
    for _ in range(depth):
        y = torch.empty_like(x)
        ti.interop.launch_torch_batch([(increment, (x, y))])
        y.add_(2)
        x = y
    return x


@contextmanager
def fixed(caller, default, x):
    if caller == default:
        yield None
        return
    default.wait_stream(caller)
    x.record_stream(default)
    try:
        with torch.cuda.stream(default):
            yield caller
    finally:
        caller.wait_stream(default)


@contextmanager
def worker(caller, default, x):
    with ti.interop.torch_cuda_workers() as group, group.on(default):
        x.record_stream(default)
        yield caller if caller != default else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--size", type=int, default=65536)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--default", action="store_true")
    args = parser.parse_args()
    if min(args.depth, args.size, args.rounds) < 1:
        parser.error("expected positive depth, size and rounds")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    device = ti.interop.torch_cuda_device()
    default = torch.cuda.default_stream(device)
    caller = default if args.default else torch.cuda.Stream(device=device)
    modes = ["repeated", "fixed", "worker", "apply", "submission", "call"]
    if args.reverse:
        modes.reverse()

    def step(mode, x):
        if mode == "repeated":
            return chain(x, args.depth)
        if mode == "apply":
            with ti.interop.torch_cuda_workers() as group:
                return group.apply(default, lambda src: chain(src, args.depth), x)
        if mode == "call":
            return ti.interop.torch_cuda_call(lambda src: chain(src, args.depth), x, device=device)
        if mode == "submission":
            scope = ti.interop.torch_cuda_submission(device, (x,))
        else:
            scope = (fixed if mode == "fixed" else worker)(caller, default, x)
        with scope as owner:
            y = chain(x, args.depth)
            if owner is not None:
                y.record_stream(owner)
        return y

    steps = 16
    times = {mode: [] for mode in modes}
    peaks = {mode: [] for mode in modes}
    with torch.cuda.stream(caller):
        seed = torch.arange(args.size, dtype=torch.int32, device=device)
        for mode in modes:
            for _ in range(3):
                torch.testing.assert_close(step(mode, seed), seed + 3 * args.depth, rtol=0, atol=0)
        caller.synchronize()
        base = torch.cuda.memory_allocated()
        for r in range(args.rounds):
            i = r % len(modes)
            for mode in modes[i:] + modes[:i]:
                x = seed
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter_ns()
                for _ in range(steps):
                    x = step(mode, x)
                caller.synchronize()
                times[mode].append((perf_counter_ns() - start) / (steps * 1e6))
                peaks[mode].append(torch.cuda.max_memory_allocated() - base)
                torch.testing.assert_close(x, seed + 3 * steps * args.depth, rtol=0, atol=0)
                del x
                caller.synchronize()

    print(f"n={args.size} depth={args.depth} default={args.default} rounds={args.rounds} steps={steps}")
    for mode in modes:
        print(f"{mode:11} {median(times[mode]):.4f} ms/step, Torch peak +{median(peaks[mode])} B")


if __name__ == "__main__":
    main()
