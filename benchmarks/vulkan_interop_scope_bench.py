"""Measure Vulkan snapshot depth and PyTorch buffer reuse on a single GPU.

Run once normally and once with --reverse in fresh processes on the same idle
device. Samples include completion. Check each readback sequence and both
exchange paths outside timed samples. --output writes milliseconds as JSON.
Use --readback-only on a Vulkan runtime without PyTorch CUDA interop.
"""

import argparse
import json
import platform
import statistics
import time
from collections import deque
from pathlib import Path

import numpy as np

import taichi_forge as ti
from vulkan_torch_interop_bench import advance


def milliseconds(start):
    return (time.perf_counter_ns() - start) / 1e6


def ordered(items, reverse):
    return list(reversed(items)) if reverse else items


def snapshot(nbytes, count, reverse, samples):
    shape = nbytes // (4 * count)
    arrays = [ti.ndarray(ti.f32, shape) for _ in range(count)]
    sources = [a.arr for a in arrays]
    hosts = [np.empty(shape, np.float32) for _ in arrays]
    program = ti.lang.impl.get_runtime().prog
    frames = 8
    result = {}
    for depth in ordered([0, 1, 3], reverse):
        elapsed, submit = [], []
        for iteration in range(samples + 1):
            for array in arrays:
                array.fill(0)
            ti.sync()
            pending = deque()
            submit_times = []
            checks = []
            start = time.perf_counter_ns()
            for _ in range(frames):
                for array in arrays:
                    advance(array)
                if depth == 0:
                    program.copy_ndarrays_to_host(sources, hosts)
                    checks.append(hosts[-1][-1])
                else:
                    launch = time.perf_counter_ns()
                    pending.append(ti.interop.readback_batch(arrays))
                    submit_times.append(milliseconds(launch))
                    if len(pending) == depth:
                        hosts_observed = pending.popleft().wait()
                        checks.append(hosts_observed[-1][-1])
            while pending:
                hosts_observed = pending.popleft().wait()
                checks.append(hosts_observed[-1][-1])
            duration = milliseconds(start) / frames
            np.testing.assert_array_equal(checks, np.arange(1, frames + 1))
            for observed in (hosts if depth == 0 else hosts_observed):
                np.testing.assert_equal(observed, frames)
            if iteration:
                elapsed.append(duration)
                submit.extend(submit_times)
        name = "sync" if depth == 0 else f"depth_{depth}"
        result[name] = statistics.median(elapsed)
        if submit:
            result[f"{name}_submit"] = statistics.median(submit)
    return dict(bytes=nbytes, arrays=count, **result)


def exchange(nbytes, reverse, samples):
    import torch

    n = nbytes // 4
    prog = ti.lang.impl.get_runtime().prog
    # Reuse both pinned host and CUDA destinations in the staging reference.
    pinned = torch.empty(n, dtype=torch.float32, pin_memory=True)
    host = pinned.numpy()
    device = torch.empty_like(pinned, device="cuda")
    result = {}
    for uses in ordered([1, 4, 16], reverse):
        for shared in ordered([False, True], reverse):
            elapsed, setup, hot = [], [], []
            for iteration in range(samples + 1):
                begin = time.perf_counter_ns()
                if shared:
                    owner = ti.interop.TorchVulkanBuffer(ti.f32, n)
                    array = owner.ndarray
                else:
                    array = ti.ndarray(ti.f32, n)
                opened = time.perf_counter_ns()
                for _ in range(uses):
                    advance(array)
                    if shared:
                        with owner.torch_access() as tensor:
                            tensor.add_(1)
                        del tensor
                    else:
                        prog.copy_ndarrays_to_host([array.arr], [host])
                        device.copy_(pinned, non_blocking=True)
                        device.add_(1)
                        pinned.copy_(device, non_blocking=True)
                        torch.cuda.current_stream().synchronize()
                        prog.copy_ndarray_from_host(array.arr, host)
                    ti.sync()
                finished = time.perf_counter_ns()
                if iteration == 0:
                    np.testing.assert_equal(array.to_numpy(), 2 * uses)
                if shared:
                    owner.close()
                del array
                retired = time.perf_counter_ns()
                if iteration:
                    elapsed.append((retired - begin) / 1e6)
                    setup.append((opened - begin + retired - finished) / 1e6)
                    hot.append((finished - opened) / (uses * 1e6))
            name = "shared" if shared else "pinned"
            result[f"{name}_{uses}"] = {
                "total": statistics.median(elapsed),
                "open_close": statistics.median(setup),
                "per_exchange": statistics.median(hot),
            }
    return dict(bytes=nbytes, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--readback-only", action="store_true")
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.samples <= 0:
        parser.error("--samples must be positive")
    ti.init(arch=ti.vulkan, enable_fallback=False)
    sizes = ordered([4 << 10, 64 << 10, 1 << 20, 8 << 20], args.reverse)
    diagnostics = ti.lang.impl.get_runtime().prog._vulkan_runtime_diagnostics()
    properties = json.loads(diagnostics["device_json"])
    result = {
        "device": properties["device_name"],
        "device_uuid": properties["device_uuid"],
        "python": platform.python_version(),
        "samples": args.samples,
        "reverse": args.reverse,
        "readback": [],
        "exchange": [],
    }
    if not args.readback_only:
        import torch

        with ti.interop.TorchVulkanBuffer(ti.f32, 16) as probe:
            assert probe.device_uuid.hex() == result["device_uuid"]
        result["torch"] = str(torch.__version__)
    for size in sizes:
        for count in ordered([1, 4, 16], args.reverse):
            result["readback"].append(snapshot(size, count, args.reverse, args.samples))
        if not args.readback_only:
            result["exchange"].append(exchange(size, args.reverse, args.samples))
        print(f"Verified {size} bytes", flush=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
