"""Time one host decision and the complete CUDA stream, including later work.

Use --native for persistent Forge counters. The fixed control keeps every
allocation alive, waits before reusing one host slot and knows that the
next Forge launch receives all preceding work from the caller stream.
"""

import argparse
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def produce(a: ti.types.ndarray(ti.i64, 1), b: ti.types.ndarray(ti.i64, 1), i: ti.i32):
    a[0] = i + 7
    b[0] = i + 17


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--tail-cycles", type=int, default=0)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1 or args.tail_cycles < 0:
        parser.error("expected positive rounds and nonnegative tail cycles")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    modes = ["blocking", "fixed", "ticket", "drain", "direct", "values"]
    if args.reverse:
        modes.reverse()

    owner = torch.cuda.Stream()
    with torch.cuda.stream(owner):
        if args.native:
            inputs = ti.ndarray(ti.i64, 1), ti.ndarray(ti.i64, 1)
            views = tuple(map(ti.interop.torch_cuda_view, inputs))
        else:
            inputs = views = tuple(torch.empty(1, dtype=torch.int64, device="cuda") for _ in range(2))
        host = torch.empty(2, dtype=torch.int64, device="cpu", pin_memory=True)
        event = torch.cuda.Event()

        def step(mode, i):
            start = perf_counter_ns()
            ti.interop.launch_torch_batch([(produce, (*inputs, i))])
            if mode == "blocking":
                values = torch.cat(views).cpu()
            elif mode == "fixed":
                host.copy_(torch.cat(views), non_blocking=True)
                event.record(owner)
            else:
                request = ti.interop.torch_cuda_readback(
                    inputs, pack=mode in ("ticket", "drain"), as_values=mode == "values"
                )
            if args.tail_cycles:
                torch.cuda._sleep(args.tail_cycles)
            if mode == "fixed":
                event.synchronize()
                values = host
            elif mode != "blocking":
                if mode == "drain":
                    owner.synchronize()
                values = request.wait()
            a, b = values
            decision = (a, b) if mode == "values" else (int(a.item()), int(b.item()))
            ready = perf_counter_ns()
            owner.synchronize()
            finish = perf_counter_ns()
            assert decision == (i + 7, i + 17)
            if mode in ("ticket", "drain"):
                assert request.packed_bytes == request.host_bytes == 16 and request.copy_count == 1
            elif mode in ("direct", "values"):
                assert request.packed_bytes == 0 and request.host_bytes == 16 and request.copy_count == 2
            return (ready - start) / 1e6, (finish - start) / 1e6

        for mode in modes:
            for i in range(4):
                step(mode, i)
        samples = {mode: [] for mode in modes}
        for r in range(args.rounds):
            index = r % len(modes)
            for mode in modes[index:] + modes[:index]:
                samples[mode].append(step(mode, r))

    print(f"native={args.native} rounds={args.rounds} tail cycles={args.tail_cycles} host=16 B")
    for mode in modes:
        decision, whole = map(median, zip(*samples[mode]))
        direct = mode in ("direct", "values")
        print(
            f"{mode:9} decision={decision:.4f} ms complete={whole:.4f} ms "
            f"packed={0 if direct else 16} B copies={2 if direct else 1}"
        )


if __name__ == "__main__":
    main()
