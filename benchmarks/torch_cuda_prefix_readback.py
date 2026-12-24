"""Compare host decisions from successive scans that overwrite one native buffer.

Only the last element of each scan is needed. The fixed control relies on
the Forge default stream and exclusive reuse of a pinned host buffer.
"""

import argparse
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def publish(prefix: ti.types.ndarray(ti.i64, 1), count: ti.types.ndarray(ti.i64, 1)):
    count[0] = prefix[prefix.shape[0] - 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=337)
    parser.add_argument("--views", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.size < 2 or args.views < 1 or args.rounds < 1:
        parser.error("use at least two elements and positive view and round counts")

    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    device = ti.interop.torch_cuda_device()
    default = torch.cuda.default_stream(device)
    scan = ti.algorithms.PrefixSumExecutor(args.size)
    prefix = ti.ndarray(ti.i64, args.size)
    view = ti.interop.torch_cuda_view(prefix)
    tail = view[-1:]
    counters = [torch.empty(1, dtype=torch.int64, device=device) for _ in range(args.views)]
    host = torch.empty(args.views, dtype=torch.int64, pin_memory=True)
    ready = torch.cuda.Event()
    modes = ["publish", "clone", "whole", "fixed", "tail"]
    if args.reverse:
        modes.reverse()

    def step(mode, iteration):
        tickets, copies = [], []
        start = perf_counter_ns()
        for i in range(args.views):
            view.fill_(iteration + i + 1)
            scan.run(prefix)
            if mode == "publish":
                ti.interop.launch_torch_batch([(publish, (prefix, counters[i]))])
            elif mode == "clone":
                copies.append(tail.clone())
            elif mode == "fixed":
                host[i : i + 1].copy_(tail, non_blocking=True)
            elif mode == "whole":
                tickets.append(ti.interop.torch_cuda_readback([prefix]))
            else:
                tickets.append(ti.interop.torch_cuda_readback([tail], pack=False, as_values=True))

        if mode in ("publish", "clone"):
            sources = counters if mode == "publish" else copies
            tickets.append(ti.interop.torch_cuda_readback(sources, pack=False, as_values=True))
            counts = tickets[0].wait()
        elif mode == "fixed":
            ready.record(default)
            ready.synchronize()
            counts = tuple(host.tolist())
        elif mode == "whole":
            counts = tuple(ticket.wait()[0][-1].item() for ticket in tickets)
        else:
            counts = tuple(ticket.wait()[0] for ticket in tickets)
        elapsed = (perf_counter_ns() - start) / 1e6

        assert counts == tuple((iteration + i + 1) * args.size for i in range(args.views))
        if tickets:
            assert sum(t.copy_count for t in tickets) == args.views
            assert not any(t.packed_bytes for t in tickets)
            assert sum(t.host_bytes for t in tickets) == host.nbytes * (args.size if mode == "whole" else 1)
        return elapsed

    samples = {m: [] for m in modes}
    with torch.cuda.stream(default):
        for mode in modes:
            step(mode, 0)
        for i in range(args.rounds):
            start = i % len(modes)
            for mode in modes[start:] + modes[:start]:
                samples[mode].append(step(mode, i))

    for mode in modes:
        transferred = args.views * 8 * (args.size if mode == "whole" else 1)
        waits = args.views if mode in ("whole", "tail") else 1
        print(f"{mode:8} {median(samples[mode]):.4f} ms/decision, {transferred} host bytes, wait calls={waits}")


if __name__ == "__main__":
    main()
