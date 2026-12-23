"""Return a Torch input slice and a fresh statistic to a late Forge batch.

Compare borrowing with explicitly cloning the slice. Select the consumer
after submission and clear each input as soon as its queue entry retires.
Times include drain and stream completion. Capacity counts owners, not bytes.
"""

import argparse
from contextlib import nullcontext
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def combine(
    data: ti.types.ndarray(ti.i32, 1), peak: ti.types.ndarray(ti.i32, 1), dst: ti.types.ndarray(ti.i32, 1), row: ti.i32
):
    for i in range(data.shape[0]):
        dst[row] += data[i] + peak[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--cycles", type=int, default=1000000)
    args = parser.parse_args()
    if args.limit < 1 or args.steps < 1 or args.cycles < 0:
        parser.error("use positive limit and steps, and nonnegative cycles")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    device = ti.interop.torch_cuda_device()
    if torch.cuda.current_device() != device.index:
        raise RuntimeError(f"Run on the Forge CUDA device {device}")
    workers = [torch.cuda.Stream(device=device) for _ in range(2)]
    consumers = [torch.cuda.Stream(device=device) for _ in range(2)]
    size = 65536
    totals = ti.ndarray(ti.i32, args.steps)
    batch_size = min(args.limit, 3)

    def run(borrow):
        def select(value):
            view = value[1:]
            return (view if borrow else view.clone()), value.max().view(1)

        with ti.interop.torch_cuda_access(writes=(totals,)) as (view,):
            view.zero_()
        torch.cuda.current_stream().synchronize()
        start = perf_counter_ns()
        with ti.interop.torch_cuda_retirements(limit=args.limit) as queue:
            submit = queue.final_borrow if borrow else queue.final_call
            pending = []
            for i in range(args.steps):
                x = torch.full((size + 1,), i % 100 + 1, device=device, dtype=torch.int32)
                pending.append(submit(workers[i % 2], select, x, cleanup=x.zero_))
                del x
                if len(pending) < batch_size and i + 1 < args.steps:
                    continue
                with torch.cuda.stream(consumers[(i // batch_size) % 2]):
                    pending.reverse()
                    scope = queue.consume(*pending) if borrow else nullcontext(tuple(t.join() for t in pending))
                    with scope as results:
                        if args.cycles:
                            torch.cuda._sleep(args.cycles)
                        batch = [(combine, (data, peak, totals, i - j)) for j, (data, peak) in enumerate(results)]
                        ti.interop.launch_torch_batch(batch)
                        del batch, results
                    del scope
                pending.clear()
        for stream in consumers:
            stream.synchronize()
        torch.cuda.current_stream().synchronize()
        elapsed = (perf_counter_ns() - start) / 1e6 / args.steps
        assert view.tolist() == [2 * size * (i % 100 + 1) for i in range(args.steps)]
        return elapsed, queue.capacity_waits, queue.drain_waits

    samples = {False: [], True: []}
    for mode in samples:
        run(mode)
    for i in range(8):
        for mode in (False, True) if i % 2 else (True, False):
            samples[mode].append(run(mode))
    for borrow, rows in samples.items():
        ms, capacity, drain = map(median, zip(*rows))
        name = "borrow" if borrow else "clone"
        print(name, f"{ms:.4f} ms/step, slice copy {0 if borrow else size * 4} B/step, waits {capacity:g} + {drain:g}")


if __name__ == "__main__":
    main()
