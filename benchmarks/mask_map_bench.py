"""Time stable compaction from dense flags through a checked mapped prefix."""

import argparse
import json
from time import perf_counter_ns

import numpy as np
import taichi_forge as ti


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="vulkan")
    parser.add_argument("--sizes", type=int, nargs="+", default=[4096, 32769, 131072])
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if min(*args.sizes, args.steps, args.rounds) < 1 or max(args.sizes) > (2**31 - 1) // 16:
        parser.error("use positive sizes, steps and rounds with 16 * size fitting i32")
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, offline_cache=False, debug=False)
    width = 1 if ti.cfg.arch == ti.cpu else 128
    arr = ti.types.ndarray(ti.i32, 1)

    @ti.kernel
    def pack(bits: arr, words: arr):
        for j in words:
            words[j] = 0
        for i in bits:
            if bits[i]:
                ti.atomic_or(words[i // 32], ti.cast(ti.u32(1) << (31 - i % 32), ti.i32))

    @ti.func
    def transform(x, index, rank):
        return 3 * x + index - rank

    @ti.kernel
    def compact(words: arr, out: arr, state: arr):
        ti.loop_config(block_dim=width)
        for lane in range(width):
            total = ti.algorithms.workgroup_mask_indices(words, out, out.shape[0], out.shape[0], width)
            if lane == 0:
                ti.device_extent_publish(state, out.shape[0], total)

    @ti.kernel
    def consume(ids: arr, state: arr, source: arr, out: arr):
        for j in range(ti.device_extent_count(state)):
            i = ids[j]
            out[j] = transform(source[i], i, j)

    @ti.kernel
    def guarded(ids: arr, state: arr, source: arr, out: arr):
        for j in out:
            if j < ti.device_extent_count(state):
                i = ids[j]
                out[j] = transform(source[i], i, j)

    @ti.kernel
    def direct(words: arr, source: arr, out: arr, state: arr):
        ti.loop_config(block_dim=width)
        for lane in range(width):
            total = ti.algorithms.workgroup_mask_map(
                words, source, out, source.shape[0], out.shape[0], width, transform
            )
            if lane == 0:
                ti.device_extent_publish(state, out.shape[0], total)

    @ti.kernel
    def parallel(words: arr, source: arr, out: arr, offsets: arr, state: arr):
        ti.algorithms.device_mask_map(words, source, out, offsets, state, source.shape[0], out.shape[0], width, transform)

    def allocate(n):
        start = perf_counter_ns()
        buf = ti.ndarray(ti.i32, n)
        ti.sync()
        return buf, (perf_counter_ns() - start) / 1e3

    def case(n):
        start = perf_counter_ns()
        bits, source, out = (ti.ndarray(ti.i32, n) for _ in range(3))
        words = ti.ndarray(ti.i32, (n + 31) // 32)
        state = ti.DeviceExtent(n).state
        data = np.arange(n, dtype=np.int32) * 5 + 1
        source.from_numpy(data)
        ti.sync()
        common_us = (perf_counter_ns() - start) / 1e3
        ids, ids_us = allocate(n)
        offsets, offsets_us = allocate((n + 31) // 32)
        methods = ["direct", "guarded", "dynamic", "parallel"]
        if args.reverse:
            methods.reverse()
        print(json.dumps(dict(config=vars(args), n=n, common_us=common_us, ids_us=ids_us, offsets_us=offsets_us)))

        for density in (0.02, 0.90):
            flags = (np.random.default_rng(123).random(n) < density).astype(np.int32)
            rows = np.flatnonzero(flags).astype(np.int32)
            expected = np.full(n, -1, dtype=np.int32)
            expected[:len(rows)] = 3 * data[rows] + rows - np.arange(len(rows), dtype=np.int32)
            samples = {m: [] for m in methods}
            for rnd in range(args.rounds + 1):
                steps = args.steps if rnd else 1
                for m in methods if rnd % 2 else reversed(methods):
                    ti.sync()
                    start = perf_counter_ns()
                    out.fill(-1)
                    bits.from_numpy(flags)
                    for _ in range(steps):
                        pack(bits, words)
                        if m == "direct":
                            direct(words, source, out, state)
                        elif m == "parallel":
                            parallel(words, source, out, offsets, state)
                        else:
                            compact(words, ids, state)
                            (consume if m == "dynamic" else guarded)(ids, state, source, out)
                    submitted = perf_counter_ns()
                    ti.sync()
                    synced = perf_counter_ns()
                    np.testing.assert_array_equal(state.to_numpy(), [len(rows), 0])
                    np.testing.assert_array_equal(out.to_numpy(), expected)
                    done = perf_counter_ns()
                    samples[m].append([(t - start) / 1e3 / steps for t in (submitted, synced, done)])
            median = {m: np.median(v[1:], axis=0).round(2).tolist() for m, v in samples.items()}
            print(json.dumps(dict(n=n, density=density, cumulative_us=samples, median_us=median)), flush=True)

    for size in args.sizes:
        case(size)


if __name__ == "__main__":
    main()
