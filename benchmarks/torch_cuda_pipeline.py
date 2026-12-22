"""Time two alternating Forge CUDA buffers with an asynchronous Torch image consumer.

Each group ends at a common stream completion point. A separate diagnostic
run counts later frame writes that finished before the prior image statistic.
This measures ordering on this device, not simultaneous kernel execution.
"""

import argparse
from contextlib import contextmanager, nullcontext
from statistics import median
from time import perf_counter_ns

import torch
import torch.nn.functional as functional

import taichi_forge as ti


@ti.kernel
def publish(image: ti.types.ndarray(ti.f32, 3), level: ti.f32):
    for c, i, j in image:
        image[c, i, j] = level + 0.5 * (j % 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--window", type=int, default=2, help="even pooling window at stride two")
    parser.add_argument("--owner", choices=("torch", "forge"), default="torch")
    parser.add_argument("--reverse-pairs", action="store_true", help="publish two frames before reading them in reverse")
    options = parser.parse_args()
    if options.frames < 3 or not 2 <= options.window <= min(options.width, options.height) or options.window % 2:
        parser.error("need at least three frames and an even pooling window that fits the image")

    ti.init(arch=ti.cuda, enable_fallback=False)
    default = torch.cuda.default_stream()
    worker = torch.cuda.Stream()
    bridge = torch.cuda.Stream() if options.reverse_pairs else None
    workers = (worker, torch.cuda.Stream()) if options.reverse_pairs else ()
    shape = (3, options.height, options.width)
    if options.owner == "forge":
        images = [ti.ndarray(ti.f32, shape) for _ in range(2)]
        views = [ti.interop.torch_cuda_view(image) for image in images]
        output = ti.ndarray(ti.f32, options.frames)
        stats = ti.interop.torch_cuda_view(output)
    else:
        images = [torch.empty(shape, device="cuda") for _ in range(2)]
        views = images
        stats = torch.empty(options.frames, device="cuda")
    expected = (torch.arange(options.frames, device="cuda") % 64) / 128 + 0.25
    frames = [(images[i % 2], views[i % 2], stats[i], (i % 64) / 128) for i in range(options.frames)]

    def consume(image, result):
        # Temporary pooled storage belongs to the worker and never escapes.
        pooled = functional.avg_pool2d(image, options.window, stride=2)
        torch.mean(pooled, dim=(0, 1, 2), out=result)

    # Construct the schedule outside timing. Each slot is reused only after
    # its previous reader has submitted work. Include a final unpaired frame.
    width = 2 if options.reverse_pairs else 1
    batches = [range(i, min(i + width, len(frames))) for i in range(0, len(frames), width)]

    @contextmanager
    def manual_worker(stream, events):
        stream.wait_stream(bridge)
        with torch.cuda.stream(stream):
            try:
                yield
            finally:
                events.append(stream.record_event())

    def run(mode, trace=False):
        ready, done = [], [None] * len(frames)
        slots = [None, None]

        def submit(pipe=None):
            launch = pipe.launch_batch if pipe else ti.interop.launch_torch_batch
            for batch in batches:
                pending = []
                for i in batch:
                    source, image, result, level = frames[i]
                    if mode == "manual" and slots[i % 2] is not None:
                        default.wait_event(slots[i % 2])
                    launch([(publish, (source, level))])
                    if trace:
                        ready.append(default.record_event(torch.cuda.Event(enable_timing=True)))
                    if mode in ("deferred", "paired", "declared", "separate", "relay", "manual_fan", "workers"):
                        image = ti.interop.defer_torch_cuda_read(source)
                    elif mode == "clone":
                        image = image.clone()
                    pending.append((i, image, result))

                if mode in ("paired", "declared", "relay", "manual_fan", "workers"):
                    # All results may return together. Share one handoff and
                    # hold both reservations until the entire pair is ordered.
                    inputs = [image for _, image, _ in pending]
                    outputs = [result for _, _, result in pending]
                    access = (
                        ti.interop.torch_cuda_access(*inputs, *outputs)
                        if mode == "paired"
                        else ti.interop.torch_cuda_access(reads=inputs, writes=outputs)
                    )
                    if mode in ("manual_fan", "workers"):
                        events = []
                        group = ti.interop.torch_cuda_workers() if mode == "workers" else nullcontext()
                        with torch.cuda.stream(bridge), access as values, group as team:
                            try:
                                for idx in reversed(range(len(pending))):
                                    i, _, result = pending[idx]
                                    stream = workers[idx]
                                    with team.on(stream) if team else manual_worker(stream, events):
                                        consume(values[idx], result)
                                        if trace:
                                            done[i] = stream.record_event(torch.cuda.Event(enable_timing=True))
                            finally:
                                for event in events:
                                    bridge.wait_event(event)
                        continue
                    # Simulate a module that owns a separate work queue.
                    # Its caller must bring the last use back even on errors.
                    delegated = mode == "relay"
                    with torch.cuda.stream(bridge if delegated else worker), access as values:
                        if delegated:
                            worker.wait_stream(bridge)
                        try:
                            with torch.cuda.stream(worker) if delegated else nullcontext():
                                for idx in reversed(range(len(pending))):
                                    i, _, result = pending[idx]
                                    consume(values[idx], result)
                                    if trace:
                                        done[i] = worker.record_event(torch.cuda.Event(enable_timing=True))
                        finally:
                            if delegated:
                                bridge.wait_stream(worker)
                    continue

                for i, image, result in reversed(pending):
                    with torch.cuda.stream(worker):
                        if pipe:
                            with pipe.access(reads=(image,), writes=(result,)) as resolved:
                                consume(*(resolved if resolved is not None else (image, result)))
                        elif mode == "separate":
                            with ti.interop.torch_cuda_access(reads=(image,), writes=(result,)) as (src, dst):
                                consume(src, dst)
                        elif mode == "manual":
                            worker.wait_stream(default)
                            # Forge leases stay live through group completion.
                            # record_stream alone only covers the Torch allocator.
                            image.record_stream(worker)
                            result.record_stream(worker)
                            consume(image, result)
                            slots[i % 2] = worker.record_event()
                        else:
                            with ti.interop.torch_cuda_access(image, result):
                                consume(image, result)
                        if trace:
                            done[i] = worker.record_event(torch.cuda.Event(enable_timing=True))

        if mode in ("pipeline", "deferred"):
            with ti.interop.torch_cuda_pipeline() as pipe:
                submit(pipe)
        elif mode == "manual":
            try:
                submit()
            finally:
                default.wait_stream(worker)
        else:
            submit()
        default.synchronize()
        if trace:
            return sum(ready[0].elapsed_time(a) < ready[0].elapsed_time(b) for a, b in zip(ready[1:], done[:-1]))

    modes = ("immediate", "manual", "pipeline")
    if options.reverse_pairs:
        modes += ("deferred", "paired", "declared", "separate", "relay", "manual_fan", "workers", "clone")
        print(f"explicit clone {views[0].nbytes} bytes/frame, all other modes borrow the image")
    for mode in modes:
        run(mode)
        stats.fill_(-1)
        early = run(mode, trace=True)
        torch.testing.assert_close(stats, expected)
        print(f"{mode:10} next frame ready before previous consumer finished: {early}/{options.frames - 1}")
    if options.reverse_pairs:
        samples = {mode: [] for mode in modes}
        for j in range(4 * len(modes)):
            start = j % len(modes)
            order = modes[start:] + modes[:start]
            if (j // len(modes)) % 2:
                order = order[::-1]
            for mode in order:
                t = perf_counter_ns()
                run(mode)
                samples[mode].append((perf_counter_ns() - t) / 1e6 / options.frames)
                torch.testing.assert_close(stats, expected)
        for mode in modes:
            print(f"{mode:10} {median(samples[mode]):.3f} ms/frame")
        return

    for mode in (*modes, *reversed(modes)):
        samples = []
        for _ in range(7):
            start = perf_counter_ns()
            run(mode)
            samples.append((perf_counter_ns() - start) / 1e6 / options.frames)
        torch.testing.assert_close(stats, expected)
        print(f"{mode:10} {median(samples):.3f} ms/frame")


if __name__ == "__main__":
    main()
