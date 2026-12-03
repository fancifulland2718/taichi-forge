"""Measure completion-scoped Vulkan readback and an eager Vulkan/Torch round trip.

Set TI_VISIBLE_DEVICE to the Vulkan ordinal matching Torch's CUDA device.
Use --trace-shared with nsys --capture-range=cudaProfilerApi to isolate the
warmed handoff loop from allocation, host validation and cleanup.
"""

import argparse
import json
import platform
import statistics
import time

import numpy as np

import taichi_forge as ti


@ti.kernel
def advance(a: ti.types.ndarray(ti.f32, 1)):
    for i in a:
        a[i] += 1


def median_ms(fn, rounds):
    for _ in range(5):
        fn()
    samples = []
    for _ in range(rounds):
        start = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return round(statistics.median(samples), 3)


def measure_readback(n, rounds):
    arrays = [ti.ndarray(ti.f32, n // 4) for _ in range(4)]
    hosts = [np.empty(n // 4, np.float32) for _ in arrays]
    program = ti.lang.impl.get_runtime().prog

    def dispatch():
        for array in arrays:
            advance(array)

    def blocking():
        dispatch()
        program.copy_ndarrays_to_host([a.arr for a in arrays], hosts)

    def packed():
        dispatch()
        ti.interop.readback_batch(arrays).wait()

    submit, wait = [], []
    for i in range(rounds + 5):
        dispatch()
        start = time.perf_counter_ns()
        ticket = ti.interop.readback_batch(arrays)
        submitted = time.perf_counter_ns()
        ticket.wait()
        end = time.perf_counter_ns()
        if i >= 5:
            submit.append((submitted - start) / 1e6)
            wait.append((end - submitted) / 1e6)
    return {
        "legacy_batch_ms": median_ms(blocking, rounds),
        "ticket_batch_ms": median_ms(packed, rounds),
        "submit_only_ms": round(statistics.median(submit), 3),
        "wait_only_ms": round(statistics.median(wait), 3),
    }


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-shared", action="store_true")
    args = parser.parse_args()
    n, rounds = 262144, 40
    ti.init(arch=ti.vulkan, enable_fallback=False)
    with ti.interop.TorchVulkanBuffer(ti.f32, n) as shared:
        def shared_step():
            advance(shared.ndarray)
            with shared.torch_access() as tensor:
                tensor.add_(1)

        if args.trace_shared:
            shared_step()
            ti.sync()
            torch.cuda.cudart().cudaProfilerStart()
            for _ in range(20):
                shared_step()
            ti.sync()
            torch.cuda.cudart().cudaProfilerStop()
            np.testing.assert_array_equal(shared.ndarray.to_numpy(), np.full(n, 42))
            return

        stage = ti.ndarray(ti.f32, n)

        def staged_roundtrip():
            advance(stage)
            cpu = stage.to_numpy()
            stage.from_numpy(torch.from_numpy(cpu).cuda().add_(1).cpu().numpy())
            ti.sync()

        def shared_roundtrip():
            shared_step()
            ti.sync()

        result = measure_readback(n, rounds)
        result.update({
            "python": platform.python_version(), "torch": torch.__version__,
            "device": torch.cuda.get_device_name(), "uuid": shared.device_uuid.hex(),
            "bytes": n * 4, "batch_arrays": 4, "rounds": rounds,
            "staged_roundtrip_ms": median_ms(staged_roundtrip, rounds),
            "shared_roundtrip_ms": median_ms(shared_roundtrip, rounds),
        })
        np.testing.assert_array_equal(stage.to_numpy(), shared.ndarray.to_numpy())
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
