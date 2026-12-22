"""Compare CUDA pipeline counter decisions with and without an unrelated tail.

Every route copies the same two counters and completes the unrelated work.
Only coarse waits on the producer stream after that work has been submitted.
Staged declares the same reads as pipeline but prepares its own packed tensor.
"""

import argparse
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--tail-cycles", type=int, default=0)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1 or args.tail_cycles < 0:
        parser.error("expected positive rounds and nonnegative tail cycles")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    modes = ["coarse", "staged", "pipeline", "linked", "direct", "values"]
    if args.reverse:
        modes.reverse()

    owner = torch.cuda.current_stream()
    producer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    counters = ti.ndarray(ti.i64, 1), torch.empty(1, dtype=torch.int64, device="cuda")
    scratch = torch.empty_like(counters[1])

    def step(mode, i):
        start = perf_counter_ns()
        with ti.interop.torch_cuda_pipeline() as pipe:
            with torch.cuda.stream(producer):
                with pipe.access(writes=counters) as (a, b):
                    a.fill_(i + 7)
                    b.fill_(i + 17)
                with pipe.access(writes=(scratch,)):
                    if args.tail_cycles:
                        torch.cuda._sleep(args.tail_cycles)
                    scratch.fill_(i)
            with torch.cuda.stream(reader):
                if mode == "linked":
                    with ti.interop.torch_cuda_pipeline(share=pipe) as peer:
                        ticket = peer.readback(counters)
                        peer.return_only()
                elif mode in ("pipeline", "direct", "values"):
                    ticket = pipe.readback(counters, pack=mode == "pipeline", as_values=mode == "values")
                else:
                    if mode == "coarse":
                        reader.wait_stream(producer)
                    with pipe.access(reads=counters) as views:
                        packed = torch.cat(views)
                    ticket = ti.interop.torch_cuda_readback([packed])
            parts = ticket.wait()
            a, b = parts[0] if len(parts) == 1 else parts
            decision = (a, b) if mode == "values" else (int(a.item()), int(b.item()))
            ready = perf_counter_ns()
        owner.synchronize()
        finish = perf_counter_ns()
        assert decision == (i + 7, i + 17)
        assert ticket.host_bytes == 16
        assert ticket.copy_count == (2 if mode in ("direct", "values") else 1)
        assert ticket.packed_bytes == (16 if mode in ("pipeline", "linked") else 0)
        return (ready - start) / 1e6, (finish - start) / 1e6

    for mode in modes:
        for i in range(4):
            step(mode, i)
    samples = {mode: [] for mode in modes}
    for r in range(args.rounds):
        index = r % len(modes)
        for mode in modes[index:] + modes[:index]:
            samples[mode].append(step(mode, r))

    print(f"rounds={args.rounds} tail cycles={args.tail_cycles} host=16 B")
    for mode in modes:
        decision, whole = map(median, zip(*samples[mode]))
        direct = mode in ("direct", "values")
        print(
            f"{mode:9} decision={decision:.4f} ms complete={whole:.4f} ms "
            f"packed={0 if direct else 16} B copies={2 if direct else 1}"
        )


if __name__ == "__main__":
    main()
