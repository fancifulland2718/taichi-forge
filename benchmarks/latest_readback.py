"""Compare exact, ordered and latest observation with identical work and a final queue drain."""

import argparse
from contextlib import nullcontext
import json
from time import perf_counter_ns

import numpy as np
import taichi_forge as ti


@ti.kernel
def advance(x: ti.types.ndarray(ti.f32, ndim=1), flags: ti.types.ndarray(ti.i32, ndim=1), step: ti.i32):
    for i in x:
        x[i] = ti.cast(i + step, ti.f32)
        flags[i] = step - i


def measure(args, arrays, rows, mode):
    start = perf_counter_ns()
    x, flags = arrays
    sources = [(a, rows) for a in arrays] if mode.endswith("_rows") else arrays
    ordered = mode.startswith("ordered")
    context = (ti.interop.prepare_readback(sources, slots=args.slots,
                                           delivery="ordered" if ordered else "latest")
               if ordered or mode.startswith("latest") else nullcontext())
    delays, checksum = [], 0
    last = 0

    def consume(step, index, values):
        nonlocal checksum, last
        a, b = values
        if mode == "exact" or mode.endswith("_full"):
            a, b = a[rows], b[rows]
        if index <= last or a[0] != rows[0] + index or b[-1] != index - rows[-1]:
            raise AssertionError((index, last, a, b))
        last = index
        delays.append(step - index)
        checksum += float(a.sum(dtype=np.float64)) + int(b.sum()) - 2 * len(rows) * index

    with context as stream:
        prepared = perf_counter_ns()
        for step in range(1, args.steps + 1):
            advance(x, flags, step)
            if mode == "exact" and step % args.every == 0:
                consume(step, step, (x.to_numpy(), flags.to_numpy()))
            elif stream is not None:
                if step % args.every == 0:
                    if ordered and step // args.every - len(delays) > args.slots:
                        sample = stream.wait_next()
                        consume(step, sample.index * args.every, sample.values)
                    stream.submit()
                if step % args.poll_every == 0:
                    sample = stream.poll()
                    if sample is not None:
                        consume(step, sample.index * args.every, sample.values)
        submitted = perf_counter_ns()
        ti.sync()
        if stream is not None:
            while (sample := stream.poll()) is not None:
                consume(args.steps, sample.index * args.every, sample.values)
            stats = stream.stats()
        else:
            stats = {}
    end = perf_counter_ns()
    if mode != "compute" and not delays:
        raise AssertionError("No sample was ever received")
    if ordered and len(delays) != args.steps // args.every:
        raise AssertionError("Missing ordered sample")
    if checksum != 0:
        raise AssertionError("Inconsistent snapshot checksum")
    return dict(mode=mode, prepare_us=(prepared - start) / 1e3, submit_and_consume_us=(submitted - prepared) / 1e3,
                drain_and_close_us=(end - submitted) / 1e3, us_per_step=(end - start) / args.steps / 1e3,
                samples=len(delays), max_lag=max(delays, default=None),
                p50_lag=float(np.median(delays)) if delays else None, **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    for name, default in (("size", 65536), ("rows", 64), ("slots", 3), ("steps", 128),
                          ("rounds", 4), ("poll-every", 1), ("every", 1)):
        parser.add_argument("--" + name, type=int, default=default)
    args = parser.parse_args()
    if min(args.size, args.rows, args.slots, args.steps, args.rounds, args.poll_every, args.every) < 1:
        parser.error("all counts must be positive")
    if args.slots > 256:
        parser.error("slots must not exceed 256")
    if args.every > args.steps or args.size + args.steps > 2**24:
        parser.error("need at least one sample and exact f32 reference integers")
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, debug=False)
    arrays = ti.ndarray(ti.f32, args.size), ti.ndarray(ti.i32, args.size)
    rows = np.linspace(0, args.size - 1, args.rows, dtype=np.int32)
    modes = ["compute", "exact", "latest_full", "latest_rows", "ordered_full", "ordered_rows"]
    print(json.dumps(vars(args)))
    for iteration in range(args.rounds + 1):
        for mode in (reversed(modes) if iteration % 2 else modes):
            result = measure(args, arrays, rows, mode)
            print(json.dumps(dict(iteration=iteration, **result)), flush=True)


if __name__ == "__main__":
    main()
