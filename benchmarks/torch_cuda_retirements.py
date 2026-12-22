"""Retire growing Forge buffers after independent CUDA readers.

Compare an immediate event wait with bounded deferred host cleanup.
The reported time includes the final drain. Wait counts measure event
synchronization calls, not the time stalled or device-wide barriers.
"""

import argparse
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def publish(dst: ti.types.ndarray(ti.i32, 1), value: ti.i32):
    for i in dst:
        dst[i] = value


class Buffer:
    def __init__(self, size):
        self.array = ti.ndarray(ti.i32, size)
        self.view = ti.interop.torch_cuda_view(self.array)

    def close(self):
        # Make early reuse observable in the sum before releasing storage.
        self.view.zero_()
        self.view = self.array = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--cycles", type=int, default=2000000)
    args = parser.parse_args()
    if args.limit < 1 or args.steps < 1 or args.cycles < 0:
        parser.error("use positive limit and steps, and nonnegative cycles")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    default = torch.cuda.default_stream()
    workers = [torch.cuda.Stream(), torch.cuda.Stream()]

    def run(defer):
        results, expected = [], []
        peak = immediate = 0
        start = perf_counter_ns()
        with ti.interop.torch_cuda_retirements(limit=args.limit) as queue:
            for i in range(args.steps):
                size = 16384 + 128 * i
                buf = Buffer(size)
                ti.interop.launch_torch_batch([(publish, (buf.array, i + 1))])
                reader = workers[i % len(workers)]
                reader.wait_stream(default)
                try:
                    with torch.cuda.stream(reader):
                        if args.cycles:
                            torch.cuda._sleep(args.cycles)
                        results.append(buf.view.sum())
                        expected.append(size * (i + 1))
                    if defer:
                        queue.defer(buf.close, streams=(reader,))
                        peak = max(peak, queue.pending)
                    else:
                        reader.record_event().synchronize()
                        immediate += 1
                        buf.close()
                except BaseException:
                    # A failed submission does not transfer the new owner.
                    reader.synchronize()
                    raise
        default.synchronize()
        elapsed = (perf_counter_ns() - start) / args.steps / 1e6
        assert torch.stack(results).tolist() == expected
        return elapsed, peak, immediate, queue.capacity_waits, queue.drain_waits

    with torch.cuda.stream(default):
        for mode in (False, True):
            run(mode)
        samples = {False: [], True: []}
        for i in range(8):
            for mode in ((False, True) if i % 2 else (True, False)):
                samples[mode].append(run(mode))
        for mode, rows in samples.items():
            ms, peak, immediate, capacity, drain = map(median, zip(*rows))
            print(
                f"{'deferred' if mode else 'immediate'} ms/step={ms:.4f} "
                f"peak_pending={peak:g} immediate={immediate:g} capacity={capacity:g} drain={drain:g}"
            )


if __name__ == "__main__":
    main()
