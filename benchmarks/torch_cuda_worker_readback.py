"""Host decisions from independent CUDA workers with and without an owner tail.

Schedule two statistics on a worker and collect them on a separate reader.
The early and late joins differ only in when the owner hands the results
to the reader. The manual route uses fixed events and persistent inputs.
All routes include the final owner wait in the complete time.
"""

import argparse
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


def metrics(x):
    return x.sum(), x.amax()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--tail-cycles", type=int, default=0)
    args = parser.parse_args()
    if args.rounds < 1 or args.tail_cycles < 0:
        parser.error("use positive rounds and nonnegative tail cycles")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    size = 65536
    owner, worker, reader = (torch.cuda.Stream() for _ in range(3))
    start, end = torch.cuda.Event(), torch.cuda.Event()
    if args.native:
        source = ti.ndarray(ti.i64, size)
        view = ti.interop.torch_cuda_view(source)
    else:
        source = view = torch.empty(size, dtype=torch.int64, device="cuda")
    owner.wait_stream(torch.cuda.default_stream())

    def tail():
        if args.tail_cycles:
            torch.cuda._sleep(args.tail_cycles)

    def transfer(values):
        with torch.cuda.stream(reader):
            return ti.interop.torch_cuda_readback(values, pack=False, as_values=True)

    def step(mode, i):
        begin = perf_counter_ns()
        view.fill_(i)
        if mode == "fixed":
            worker.wait_event(owner.record_event(start))
            with torch.cuda.stream(worker):
                values = metrics(view)
                reader.wait_event(worker.record_event(end))
            ticket = transfer(values)
            tail()
            decision = ticket.wait()
        else:
            with ti.interop.torch_cuda_workers() as group:
                if mode == "direct":
                    ticket = group.readback(worker, metrics, source, reader=reader, pack=False, as_values=True)
                else:
                    values = group.apply(worker, metrics, source)
                    if mode == "late":
                        tail()
                    group.join(values[0])
                    reader.wait_event(owner.record_event(end))
                    ticket = transfer(values)
                if mode != "late":
                    tail()
                decision = ticket.wait()
        ready = perf_counter_ns()
        owner.synchronize()
        complete = perf_counter_ns()
        assert decision == (size * i, i)
        assert ticket.copy_count == 2 and ticket.packed_bytes == 0 and ticket.host_bytes == 16
        return (ready - begin) / 1e6, (complete - begin) / 1e6

    modes = ["fixed", "early", "late", "direct"]
    if args.reverse:
        modes.reverse()
    samples = {m: [] for m in modes}
    with torch.cuda.stream(owner):
        for mode in modes:
            for i in range(4):
                step(mode, i)
        for i in range(args.rounds):
            pivot = i % len(modes)
            for mode in modes[pivot:] + modes[:pivot]:
                samples[mode].append(step(mode, i))

    print(f"native={args.native} rounds={args.rounds} tail cycles={args.tail_cycles} host=16 B")
    for mode in modes:
        decision, whole = map(median, zip(*samples[mode]))
        print(f"{mode:8} decision={decision:.4f} ms complete={whole:.4f} ms")


if __name__ == "__main__":
    main()
