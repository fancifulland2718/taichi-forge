"""Compare manual joins with independent Torch and Forge readers.

The first stream has work queued before it enters the read stage. The
second performs a delayed reduction. The hub control manually routes both
through a separate stream per slot. Include both consumers and the final
drain. Use --cycles 0 to remove the synthetic backlog and reader delay.
"""

import argparse
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def sample(
    values: ti.types.ndarray(ti.i32, 1), peak: ti.types.ndarray(ti.i32, 1), dst: ti.types.ndarray(ti.i32, 1), i: ti.i32
):
    for j in range(1):
        dst[i] = values[0] + peak[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--cycles", type=int, default=2000000)
    args = parser.parse_args()
    if args.limit < 1 or args.steps < 1 or args.cycles < 0:
        parser.error("use positive limit and steps, and nonnegative cycles")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    device = ti.interop.torch_cuda_device()
    if torch.cuda.current_device() != device.index:
        raise RuntimeError(f"Run on the Forge CUDA device {device}")
    worker, first, second = [torch.cuda.Stream(device=device) for _ in range(3)]
    hubs = [torch.cuda.Stream(device=device) for _ in range(min(args.steps, args.limit))]
    size = 65536
    dst = ti.ndarray(ti.i32, args.steps)

    def publish(x):
        return x[1:], x.max().view(1)

    def reduce_view(x, peak):
        if args.cycles:
            torch.cuda._sleep(args.cycles)
        return x.sum() + peak[0]

    def run(mode):
        sums = []
        torch.cuda.current_stream().synchronize()
        start = perf_counter_ns()
        with ti.interop.torch_cuda_retirements(limit=args.limit) as queue:
            for i in range(args.steps):
                x = torch.full((size + 1,), i % 100 + 1, device=device, dtype=torch.int32)
                ticket = queue.final_borrow(worker, publish, x, cleanup=x.zero_)
                del x
                if mode == "fork":
                    (other,) = queue.fork(ticket)
                with torch.cuda.stream(first):
                    if args.cycles:
                        torch.cuda._sleep(args.cycles)
                if mode == "fork":
                    with torch.cuda.stream(first), queue.consume(ticket) as ((data, peak),):
                        ti.interop.launch_torch_batch([(sample, (data, peak, dst, i))])
                        del data, peak
                    with torch.cuda.stream(second), queue.consume(other) as ((data, peak),):
                        sums.append(reduce_view(data, peak))
                        del data, peak
                else:
                    owner = first if mode == "manual" else hubs[i % len(hubs)]
                    with torch.cuda.stream(owner), queue.consume(ticket) as ((data, peak),):
                        ready = owner.record_event()
                        if owner != first:
                            first.wait_event(ready)
                        second.wait_event(ready)
                        try:
                            with torch.cuda.stream(first):
                                ti.interop.launch_torch_batch([(sample, (data, peak, dst, i))])
                            with torch.cuda.stream(second):
                                sums.append(reduce_view(data, peak))
                        finally:
                            # The owner holds both tensors through these joins.
                            if owner != first:
                                owner.wait_stream(first)
                            owner.wait_stream(second)
                        del data, peak
        first.synchronize()
        second.synchronize()
        torch.cuda.current_stream().synchronize()
        elapsed = (perf_counter_ns() - start) / 1e6 / args.steps
        expected = [i % 100 + 1 for i in range(args.steps)]
        assert torch.stack(sums).tolist() == [(size + 1) * n for n in expected]
        assert ti.interop.torch_cuda_view(dst).tolist() == [2 * n for n in expected]
        return elapsed, queue.capacity_waits, queue.drain_waits

    modes = ["manual", "hub", "fork"]
    samples = {mode: [] for mode in modes}
    for mode in modes:
        run(mode)
    for i in range(9):
        offset = i % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            samples[mode].append(run(mode))
    for name, rows in samples.items():
        ms, capacity, drain = map(median, zip(*rows))
        print(name, f"{ms:.4f} ms/step, capacity waits {capacity:g}, drain waits {drain:g}")


if __name__ == "__main__":
    main()
