"""Retire growing Forge buffers after independent CUDA readers.

Compare an immediate wait, a cleanup queue and two protected paths.
Guarded manually holds a reservation until cleanup. Final orders the last
read and manages the reservation as part of the same operation.
At limit one, admitted drains before launching the next manual reader.
Compare capacity and drain waits together for this control.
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

    def run(mode):
        results, expected = [], []
        peak = immediate = 0

        def observe(value):
            if args.cycles:
                torch.cuda._sleep(args.cycles)
            results.append(value.sum())

        start = perf_counter_ns()
        with ti.interop.torch_cuda_retirements(limit=args.limit) as queue:
            for i in range(args.steps):
                size = 16384 + 128 * i
                buf = Buffer(size)
                ti.interop.launch_torch_batch([(publish, (buf.array, i + 1))])
                reader = workers[i % len(workers)]
                expected.append(size * (i + 1))

                if mode == "final":
                    with queue.final_read(reader, buf.close, reads=(buf.array,)) as (value,):
                        observe(value)
                    del value
                else:
                    loan = ti.interop.defer_torch_cuda_read(buf.array) if mode in ("guarded", "admitted") else None

                    def release(owner=buf, reservation=loan):
                        if reservation is not None:
                            reservation.close()
                        owner.close()

                    try:
                        # At limit one the queue can release only its sole
                        # entry. Match final_read admission before dispatch.
                        if mode == "admitted" and queue.pending:
                            queue.drain()
                        reader.wait_stream(default)
                        with torch.cuda.stream(reader):
                            observe(buf.view)
                        if mode == "immediate":
                            reader.record_event().synchronize()
                            immediate += 1
                            release()
                        else:
                            queue.defer(release, streams=(reader,))
                    except BaseException:
                        reader.synchronize()
                        if loan is not None:
                            loan.close()
                        raise
                    del release
                peak = max(peak, queue.pending)
        default.synchronize()
        elapsed = (perf_counter_ns() - start) / args.steps / 1e6
        assert torch.stack(results).tolist() == expected
        return elapsed, peak, immediate, queue.capacity_waits, queue.drain_waits

    with torch.cuda.stream(default):
        modes = ["immediate", "deferred", "guarded", "final"]
        if args.limit == 1:
            modes.append("admitted")
        for mode in modes:
            run(mode)
        samples = {mode: [] for mode in modes}
        for i in range(2 * len(modes)):
            offset = i % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                samples[mode].append(run(mode))
        for mode, rows in samples.items():
            ms, peak, immediate, capacity, drain = map(median, zip(*rows))
            print(
                f"{mode} ms/step={ms:.4f} "
                f"peak_pending={peak:g} immediate={immediate:g} capacity={capacity:g} drain={drain:g}"
            )


if __name__ == "__main__":
    main()
