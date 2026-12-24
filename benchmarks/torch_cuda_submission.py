"""Measure caller completion for a chain of mixed Forge and Torch operations.

Each link writes a fresh tensor. The repeated path runs Torch on the caller
stream. All grouped paths move Torch work to the Forge stream. The fixed
control knows the device, bindings and stream arrangement in advance.
Fresh and reused scratch runs add the same second Forge kernel per link.
Compare these modes at equal depth, separately from the one-kernel chain.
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


def chain(x, depth, scratch=None):
    for _ in range(depth):
        y = torch.empty_like(x)
        if scratch is None:
            ti.interop.launch_torch_batch([(increment, (x, y))])
        else:
            tmp = scratch()
            ti.interop.launch_torch_batch([(increment, (x, tmp)), (increment, (tmp, y))])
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
    parser.add_argument(
        "--scratch",
        action="store_true",
        help="Pair fresh and reused Forge intermediates with two kernels per link.",
    )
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

    # All native accesses are ordered on the Forge default stream. No
    # consumer saves the intermediate or reads it after the second kernel.
    shared = ti.ndarray(ti.i32, args.size) if args.scratch else None
    variants = ["fresh", "reuse"] if args.scratch else ["none"]
    delta = (4 if args.scratch else 3) * args.depth

    def fresh():
        return ti.ndarray(ti.i32, args.size)

    def reuse():
        return shared

    workspaces = {"fresh": fresh, "reuse": reuse, "none": None}

    def step(mode, x, variant):
        scratch = workspaces[variant]
        if mode == "repeated":
            return chain(x, args.depth, scratch)
        if mode == "apply":
            with ti.interop.torch_cuda_workers() as group:
                return group.apply(default, lambda src: chain(src, args.depth, scratch), x)
        if mode == "call":
            return ti.interop.torch_cuda_call(lambda src: chain(src, args.depth, scratch), x, device=device)
        if mode == "submission":
            scope = ti.interop.torch_cuda_submission(device, (x,))
        else:
            scope = (fixed if mode == "fixed" else worker)(caller, default, x)
        with scope as owner:
            y = chain(x, args.depth, scratch)
            if owner is not None:
                y.record_stream(owner)
        return y

    steps = 16
    times = {(mode, variant): [] for mode in modes for variant in variants}
    peaks = {key: [] for key in times}
    with torch.cuda.stream(caller):
        seed = torch.arange(args.size, dtype=torch.int32, device=device)
        for mode, variant in times:
            for _ in range(3):
                torch.testing.assert_close(step(mode, seed, variant), seed + delta, rtol=0, atol=0)
        caller.synchronize()
        base = torch.cuda.memory_allocated()
        for r in range(args.rounds):
            i = r % len(modes)
            # Keep each pair adjacent and swap which workload runs first.
            order = variants if r % 2 == 0 else variants[::-1]
            for mode in modes[i:] + modes[:i]:
                for variant in order:
                    x = seed
                    torch.cuda.reset_peak_memory_stats()
                    start = perf_counter_ns()
                    for _ in range(steps):
                        x = step(mode, x, variant)
                    caller.synchronize()
                    times[mode, variant].append((perf_counter_ns() - start) / (steps * 1e6))
                    peaks[mode, variant].append(torch.cuda.max_memory_allocated() - base)
                    torch.testing.assert_close(x, seed + steps * delta, rtol=0, atol=0)
                    del x
                    caller.synchronize()

    print(f"n={args.size} depth={args.depth} default={args.default} rounds={args.rounds} steps={steps}")
    if args.scratch:
        print(f"Forge intermediate bytes={args.size * seed.element_size()} per array")
    for mode in modes:
        for variant in variants:
            label = f"{mode}/{variant}" if args.scratch else mode
            elapsed = median(times[mode, variant])
            peak = median(peaks[mode, variant])
            print(f"{label:11} {elapsed:.4f} ms/step, Torch peak +{peak} B")
        if args.scratch:
            pairs = zip(times[mode, "fresh"], times[mode, "reuse"], strict=True)
            print(f"{mode:11} paired fresh minus reuse {median(a - b for a, b in pairs):+.4f} ms/step")


if __name__ == "__main__":
    main()
