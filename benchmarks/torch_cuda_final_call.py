"""Compare manual and shared events for Torch results consumed by Forge.

Both paths retire the same input after a protected final read. A separate
consumer joins in reverse order, including after input cleanup. Timings
include consumer completion and queue drain. Use --cycles 0 to omit delay.
"""

import argparse
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def consume(
    a: ti.types.ndarray(ti.i32, 1), b: ti.types.ndarray(ti.i32, 1), dst: ti.types.ndarray(ti.i32, 1), row: ti.i32
):
    for i in range(a.shape[0]):
        dst[row] += a[i] + b[i]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--cycles", type=int, default=1000000)
    args = parser.parse_args()
    if args.limit < 1 or args.steps < 1 or args.cycles < 0:
        parser.error("use positive limit and steps, and nonnegative cycles")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    workers = [torch.cuda.Stream(), torch.cuda.Stream()]
    consumer = torch.cuda.Stream()
    totals = ti.ndarray(ti.i32, args.steps)
    size = 16384

    def calculate(x):
        if args.cycles:
            torch.cuda._sleep(args.cycles)
        return x + 1, None, x * 2

    def submit(queue, worker, x, shared):
        if shared:
            return queue.final_call(worker, calculate, x, cleanup=x.zero_).join
        with queue.final_read(worker, x.zero_, reads=(x,)) as (v,):
            result = calculate(v)
            ready = worker.record_event()

        def join():
            consumer.wait_event(ready)
            for tensor in result:
                if tensor is not None:
                    tensor.record_stream(consumer)
            return result

        return join

    def run(shared):
        with ti.interop.torch_cuda_access(writes=(totals,)) as (view,):
            view.zero_()
        torch.cuda.current_stream().synchronize()
        start = perf_counter_ns()
        with ti.interop.torch_cuda_retirements(limit=args.limit) as queue:
            pending = []
            for step in range(args.steps):
                x = torch.full((size * 2,), step % 100, device="cuda", dtype=torch.int32)[::2]
                pending.append((step, submit(queue, workers[step % 2], x, shared)))
                del x
                if len(pending) == 5 or step + 1 == args.steps:
                    with torch.cuda.stream(consumer):
                        batch = []
                        for row, join in reversed(pending):
                            a, missing, b = join()
                            assert missing is None
                            batch.append((consume, (a, b, totals, row)))
                        ti.interop.launch_torch_batch(batch)
                        del batch, a, b, join
                    pending.clear()
        consumer.synchronize()
        torch.cuda.current_stream().synchronize()
        elapsed = (perf_counter_ns() - start) / 1e6 / args.steps
        expected = [(3 * (step % 100) + 1) * size for step in range(args.steps)]
        assert view.tolist() == expected
        return elapsed, queue.capacity_waits, queue.drain_waits

    samples = {False: [], True: []}
    for shared in samples:
        run(shared)
    for index in range(8):
        for shared in (False, True) if index % 2 else (True, False):
            samples[shared].append(run(shared))
    for shared, rows in samples.items():
        ms, capacity, drain = map(median, zip(*rows))
        name = "final_call" if shared else "manual"
        print(name, f"{ms:.4f} ms/step, capacity waits {capacity:g}, drain waits {drain:g}")


if __name__ == "__main__":
    main()
