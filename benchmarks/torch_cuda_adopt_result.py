"""Feed fresh CUDA results to two readers, with or without a shared handoff.

The first stream has an unrelated prefix. The other can start once production
finishes. Use --cycles to model equal work on each side of a manual handoff.
Each iteration includes both readers, input cleanup and completion.
"""

import argparse
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true", help="start from Forge storage")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--cycles", type=int, default=0, help="synthetic CUDA delay per reader")
    parser.add_argument("--size", type=int, default=131072, help="elements per result")
    args = parser.parse_args()
    if not 0 <= args.cycles <= 10000000 or not 1 <= args.size <= 1048576:
        parser.error("use 0 to 10000000 cycles and 1 to 1048576 elements")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    device = ti.interop.torch_cuda_device()
    batch = 8
    worker, first, second = [torch.cuda.Stream(device=device) for _ in range(3)]
    caller = torch.cuda.current_stream(device)
    if args.native:
        owners = [ti.ndarray(ti.f32, args.size) for _ in range(batch)]
        sources = [ti.interop.torch_cuda_view(x) for x in owners]
    else:
        owners = sources = [torch.empty(args.size, device=device) for _ in range(batch)]

    def delay():
        if args.cycles:
            torch.cuda._sleep(args.cycles)

    def measure(mode):
        for i, src in enumerate(sources):
            src.fill_(i + 1)
        caller.synchronize()
        base = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter_ns()
        with ti.interop.torch_cuda_retirements(limit=2 * batch) as queue:
            results = [
                queue.final_call(worker, torch.square, owner, cleanup=src.zero_)
                for owner, src in zip(owners, sources)
            ]
            with torch.cuda.stream(first):
                delay()
            if mode in ("batch", "adopt", "repost"):
                if mode == "batch":
                    tickets = queue.adopt_results(*results)
                elif mode == "adopt":
                    tickets = [queue.adopt_result(r) for r in results]
                else:
                    with torch.cuda.stream(worker):
                        tickets = [
                            queue.final_borrow(worker, lambda x: x, r.join(), cleanup=lambda: None) for r in results
                        ]
                with queue.readers(*tickets) as readers:
                    with readers.on(first) as values:
                        sums = [v.sum() for v in values]
                    with readers.on(second) as values:
                        delay()
                        peaks = [v.amax() for v in values]
                    del values
            else:
                bridge = first if mode == "chain" else worker
                with torch.cuda.stream(bridge):
                    values = [r.join() for r in results]
                    extra = [v.clone() for v in values] if mode == "copy" else values
                    ready = bridge.record_event()
                if first != bridge:
                    first.wait_event(ready)
                second.wait_event(ready)
                # Retain both lists through both completions. This fixed
                # batch needs no extra allocator registration per reader.
                with torch.cuda.stream(first):
                    sums = [v.sum() for v in values]
                with torch.cuda.stream(second):
                    delay()
                    peaks = [v.amax() for v in extra]
        first.synchronize()
        second.synchronize()
        caller.synchronize()
        elapsed = (perf_counter_ns() - start) / 1e6
        peak = torch.cuda.max_memory_allocated(device) - base
        torch.testing.assert_close(torch.stack(sums), torch.stack(peaks) * args.size)
        assert torch.stack(peaks).tolist() == [float(i * i) for i in range(1, batch + 1)]
        assert all(src.count_nonzero().item() == 0 for src in sources)
        return elapsed, peak

    modes = ["hold", "chain", "copy", "repost", "adopt", "batch"]
    if args.reverse:
        modes.reverse()
    samples = {mode: [] for mode in modes}
    for mode in modes:
        measure(mode)
    for i in range(3 * len(modes)):
        j = i % len(modes)
        for mode in modes[j:] + modes[:j]:
            samples[mode].append(measure(mode))
    for mode, rows in samples.items():
        elapsed, peak = map(median, zip(*rows))
        copied = batch * args.size * 4 if mode == "copy" else 0
        print(mode, f"{elapsed:.4f} ms/batch, {peak} peak extra Torch bytes, {copied} explicit copy bytes")


if __name__ == "__main__":
    main()
