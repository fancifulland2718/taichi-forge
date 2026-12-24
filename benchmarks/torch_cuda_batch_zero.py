"""Accumulate several views into Torch output using reusable Forge scratch.

Compare checked alias access, standalone clears and in-batch clears.
Time through caller completion. With --submission, all paths already use
one outer handoff. The other run includes per-batch stream ordering.
"""

import argparse
from contextlib import nullcontext
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def project(x: ti.types.ndarray(ti.i32, 1), scratch: ti.types.ndarray(ti.i32, 1), weight: ti.i32):
    for i in x:
        scratch[i] += weight * x[i]


@ti.kernel
def accumulate(scratch: ti.types.ndarray(ti.i32, 1), output: ti.types.ndarray(ti.i32, 1)):
    for i in output:
        output[i] += scratch[i]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=int, default=4)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--submission", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or not 1 <= args.views <= 128:
        parser.error("use positive steps and 1 to 128 views")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    device = ti.interop.torch_cuda_device()
    if torch.cuda.current_device() != device.index:
        raise RuntimeError(f"Run on the Forge CUDA device {device}")
    caller = torch.cuda.Stream(device=device)
    size = 16384
    data = torch.arange(size, device=device, dtype=torch.int32)
    expected = data * (args.views * (args.views + 1) // 2)
    modes = ["access", "standalone", "batch"]
    if args.reverse:
        modes.reverse()
    # Each strategy has its own storage. Only access needs a native export.
    buffers = {mode: (ti.ndarray(ti.i32, size), torch.empty_like(data)) for mode in modes}
    caller.wait_stream(torch.cuda.default_stream(device))

    def run(mode):
        scratch, output = buffers[mode]
        caller.synchronize()
        start = perf_counter_ns()
        for _ in range(args.steps):
            with ti.interop.torch_cuda_submission() if args.submission else nullcontext():
                commands = []
                for j in range(1, args.views + 1):
                    targets = (scratch, output) if j == 1 else (scratch,)
                    if mode == "batch":
                        commands.append((ti.interop.torch_cuda_zero, targets))
                    elif mode == "standalone":
                        ti.interop.torch_cuda_zero(*targets)
                    else:
                        with ti.interop.torch_cuda_access(writes=targets) as aliases:
                            for value in aliases:
                                value.zero_()
                    commands.append((project, (data, scratch, j)))
                    commands.append((accumulate, (scratch, output)))
                    if mode != "batch":
                        ti.interop.launch_torch_batch(commands)
                        commands.clear()
                if commands:
                    ti.interop.launch_torch_batch(commands)
        caller.synchronize()
        elapsed = (perf_counter_ns() - start) / 1e6 / args.steps
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
        return elapsed

    with torch.cuda.stream(caller):
        samples = {mode: [] for mode in modes}
        for mode in modes:
            run(mode)
        for i in range(9):
            offset = i % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                samples[mode].append(run(mode))
        for mode, rows in samples.items():
            print(mode, f"{median(rows):.4f} ms/step")


if __name__ == "__main__":
    main()
