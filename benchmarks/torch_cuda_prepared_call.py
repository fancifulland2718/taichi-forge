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


def run_shared(owner, source, streams, n, reverse, limit, cycles):
    """Keep one reader pending while other readers finish in groups of four."""
    worker, prep, late = streams
    caller = torch.cuda.current_stream(source.device)

    def plan(x):
        execute = record(x)

        def delayed():
            if cycles:
                torch.cuda._sleep(cycles)
            return execute().sum()

        return delayed

    def run_now(x):
        return plan(x)()

    def measure(mode):
        source.fill_(2)
        caller.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        outputs = []
        start = perf_counter_ns()
        cap = limit if mode in ("bounded", "bounded-deferred", "direct", "scoped") else None
        with ti.interop.torch_cuda_retirements(limit=1, command_limit=cap) as queue:
            last = queue.final_borrow(worker, lambda x: x[1::2], owner, cleanup=source.zero_)
            if mode == "scoped":
                with queue.readers(last) as readers:
                    for _ in range(64):
                        outputs.append(readers.submit_read(late, run_now, last).join())
                    peak = torch.cuda.max_memory_allocated() - base
                    tail = readers.call(late, torch.sum)
            else:
                for _ in range(16):
                    tokens = []
                    for _ in range(4):
                        (t,) = queue.fork(last)
                        if mode == "direct":
                            tokens.append(t)
                            continue
                        with queue.readers(t) as readers:
                            if mode in ("deferred", "bounded-deferred"):
                                tokens.append(readers.defer_call(run_now))
                            else:
                                tokens.append(readers.prepare(prep, plan))
                    for token in reversed(tokens):
                        if mode == "direct":
                            result = queue.submit_read(late, run_now, token)
                        else:
                            result = queue.submit(token, stream=late)
                        outputs.append(result.join())
                    if mode in ("collect", "deferred"):
                        retired = queue.collect()
                        assert retired == 0 and queue.pending == 1
                peak = torch.cuda.max_memory_allocated() - base
                with queue.readers(last) as readers:
                    tail = readers.call(late, torch.sum)
        caller.synchronize()
        elapsed = (perf_counter_ns() - start) / 1e6
        assert tail.join().item() == 2 * n
        assert torch.stack(outputs).eq(4 * n).all()
        assert source.count_nonzero().item() == 0
        return elapsed, peak, queue.command_waits

    modes = ["retain", "collect", "bounded", "deferred", "bounded-deferred", "direct", "scoped"]
    if reverse:
        modes.reverse()
    samples = {mode: [] for mode in modes}
    for mode in modes:
        measure(mode)
    for i in range(2 * len(modes)):
        offset = i % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            samples[mode].append(measure(mode))
    for mode, rows in samples.items():
        elapsed, peak, waits = map(median, zip(*rows))
        print(
            mode,
            f"{elapsed:.4f} ms/64 reads and tail, {peak:.0f} peak extra Torch bytes before tail, {waits:g} waits",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", action="store_true", help="measure 64 reads sharing a long-lived input")
    parser.add_argument("--command-limit", type=int, default=4, help="bounded cases in --shared, at least four")
    parser.add_argument("--cycles", type=int, default=0, help="synthetic CUDA delay per shared read")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--native", action="store_true", help="borrow Forge storage")
    parser.add_argument("--size", type=int, default=65536, help="number of elements per read")
    args = parser.parse_args()
    if not 1 <= args.size <= 1048576:
        parser.error("choose 1 to 1048576 elements")
    if args.command_limit < 4:
        parser.error("four calls are reserved before a group is submitted")
    if not 0 <= args.cycles <= 10000000:
        parser.error("choose 0 to 10000000 delay cycles")
    wp.init()
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    device = ti.interop.torch_cuda_device()
    if torch.cuda.current_device() != device.index:
        raise RuntimeError(f"Run on the Forge CUDA device {device}")
    worker, prep, late = [torch.cuda.Stream(device=device) for _ in range(3)]
    caller = torch.cuda.current_stream(device)
    n, batch = args.size, 1 if args.shared else 8
    if args.native:
        owners = [ti.ndarray(ti.f32, 2 * n) for _ in range(batch)]
        sources = [ti.interop.torch_cuda_view(x) for x in owners]
    else:
        sources = owners = [torch.empty(2 * n, device=device, dtype=torch.float32) for _ in range(batch)]

    if args.shared:
        run_shared(owners[0], sources[0], (worker, prep, late), n, args.reverse, args.command_limit, args.cycles)
        return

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
