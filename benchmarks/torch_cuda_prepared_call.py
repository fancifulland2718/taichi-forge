"""Compare handing off a recorded read, a second ticket and an explicit copy.

The first reader uses every other element. The second runs in reverse
publication order on a different stream. Only the prepared case records
the Warp launch during the first read. Requires NVIDIA Warp and Torch CUDA.
"""

import argparse
from statistics import median
from time import perf_counter_ns

import torch
import warp as wp

import taichi_forge as ti


@wp.kernel
def twice(x: wp.array(dtype=wp.float32), y: wp.array(dtype=wp.float32)):
    i = wp.tid()
    y[i] = 2.0 * x[i]


def record(x):
    with ti.interop.torch_cuda_warp_stream():
        y = torch.empty_like(x)
        launch = wp.launch(twice, dim=x.numel(), inputs=[wp.from_torch(x), wp.from_torch(y)], record_cmd=True)

    def execute():
        with ti.interop.torch_cuda_warp_stream():
            launch.launch()
        return y

    return execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--native", action="store_true", help="borrow Forge storage")
    parser.add_argument("--size", type=int, default=65536, help="number of elements per read")
    args = parser.parse_args()
    if not 1 <= args.size <= 1048576:
        parser.error("choose 1 to 1048576 elements")
    wp.init()
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    device = ti.interop.torch_cuda_device()
    if torch.cuda.current_device() != device.index:
        raise RuntimeError(f"Run on the Forge CUDA device {device}")
    worker, prep, late = [torch.cuda.Stream(device=device) for _ in range(3)]
    caller = torch.cuda.current_stream(device)
    n, batch = args.size, 8
    if args.native:
        owners = [ti.ndarray(ti.f32, 2 * n) for _ in range(batch)]
        sources = [ti.interop.torch_cuda_view(x) for x in owners]
    else:
        sources = owners = [torch.empty(2 * n, device=device, dtype=torch.float32) for _ in range(batch)]

    def run(mode):
        for i, x in enumerate(sources):
            x.fill_(i + 1)
        caller.synchronize()
        tickets, first, second = [], [], []
        start = perf_counter_ns()
        with ti.interop.torch_cuda_retirements(limit=batch) as queue:
            for owner, x in zip(owners, sources):
                t = queue.final_borrow(worker, lambda v: v[1::2], owner, cleanup=x.zero_)
                if mode == "fork":
                    tickets.extend(queue.fork(t))
                with queue.readers(t) as readers, readers.on(prep) as (view,):
                    first.append(view.sum())
                    if mode == "copy":
                        tickets.append(readers.call(None, torch.clone))
                    if mode == "prepared":
                        tickets.append(readers.prepare(None, record))
            queue.collect()
            for token in reversed(tickets):
                if mode == "copy":
                    with torch.cuda.stream(late):
                        second.append(record(token.join())().sum())
                else:
                    if mode == "fork":
                        with queue.readers(token) as readers:
                            result = readers.call(late, lambda x: record(x)())
                    else:
                        result = queue.submit(token, stream=late)
                    with torch.cuda.stream(late):
                        second.append(result.join().sum())
        # Sums are independent consumers and can outlive retirement.
        prep.synchronize()
        late.synchronize()
        caller.synchronize()
        elapsed = (perf_counter_ns() - start) / 1e6
        assert torch.stack(first).tolist() == [n * (i + 1) for i in range(batch)]
        assert torch.stack(second).tolist() == [2 * n * i for i in range(batch, 0, -1)]
        assert all(not x.count_nonzero().item() for x in sources)
        return elapsed

    modes = ["fork", "copy", "prepared"]
    if args.reverse:
        modes.reverse()
    samples = {mode: [] for mode in modes}
    for mode in modes:
        run(mode)
    for i in range(15):
        offset = i % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            samples[mode].append(run(mode))
    for mode, times in samples.items():
        copied = batch * n * 4 if mode == "copy" else 0
        print(mode, f"{median(times):.4f} ms/batch, {copied} explicit input copy bytes/batch")


if __name__ == "__main__":
    main()
