"""Read strided samples, reduce on a late stream and return to Forge.

Compare a single reader, explicit result transfer across two readers,
and sharing the reader completion marker with the result. Only every
other iteration needs a side stream in the latter two cases.
"""

import argparse
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def store(
    a: ti.types.ndarray(ti.i32, 1), b: ti.types.ndarray(ti.i32, 1), dst: ti.types.ndarray(ti.i32, 1), row: ti.i32
):
    for i in range(1):
        dst[row] = a[0] + b[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--cycles", type=int, default=500000)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.steps < 2 or args.cycles < 0:
        parser.error("use at least two steps and nonnegative cycles")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    device = ti.interop.torch_cuda_device()
    if torch.cuda.current_device() != device.index:
        raise RuntimeError(f"Run on the Forge CUDA device {device}")
    worker, primary, side = [torch.cuda.Stream(device=device) for _ in range(3)]
    dst = ti.ndarray(ti.i32, args.steps)
    size = 65536

    def total(pair):
        if args.cycles:
            torch.cuda._sleep(args.cycles)
        return pair[0].sum(dtype=torch.int32).view(1)

    def center(pair):
        if args.cycles:
            torch.cuda._sleep(args.cycles)
        return (pair[1] - pair[0].amin()).view(1)

    def dispatch(readers, mode):
        with readers.on(primary) as (pair,):
            if pair[0].is_contiguous():
                return center(pair), total(pair)
            if mode == "call":
                ticket = readers.call(side, total)
                return center(pair), ticket.join()
            with readers.on(side) as (other,):
                result = total(other)
                ready = side.record_event()
            first = center(pair)
            primary.wait_event(ready)
            result.record_stream(primary)
            return first, result

    def run(mode):
        torch.cuda.current_stream().synchronize()
        start = perf_counter_ns()
        with ti.interop.torch_cuda_retirements(limit=4) as queue:
            for i in range(args.steps):
                stride = 1 + i % 2
                src = torch.full((2 * size,), i % 100 + 1, dtype=torch.int32, device=device)
                src[0] = 0
                ticket = queue.final_borrow(
                    worker, lambda x: (x[::stride][:size], x.max()), src, cleanup=src.zero_
                )
                del src
                with torch.cuda.stream(primary):
                    if mode == "single":
                        with queue.consume(ticket) as (pair,):
                            a, b = center(pair), total(pair)
                            del pair
                    else:
                        with queue.readers(ticket) as readers:
                            a, b = dispatch(readers, mode)
                    ti.interop.launch_torch_batch([(store, (a, b, dst, i))])
                    del a, b
        primary.synchronize()
        torch.cuda.current_stream().synchronize()
        elapsed = (perf_counter_ns() - start) / 1e6 / args.steps
        assert ti.interop.torch_cuda_view(dst).tolist() == [size * (i % 100 + 1) for i in range(args.steps)]
        return elapsed, queue.capacity_waits, queue.drain_waits

    modes = ["single", "explicit", "call"]
    if args.reverse:
        modes.reverse()
    samples = {mode: [] for mode in modes}
    for mode in modes:
        run(mode)
    for i in range(9):
        offset = i % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            samples[mode].append(run(mode))
    for mode, rows in samples.items():
        elapsed, capacity, drain = map(median, zip(*rows))
        print(mode, f"{elapsed:.4f} ms/step, {capacity} capacity waits, {drain} drain waits")


if __name__ == "__main__":
    main()
