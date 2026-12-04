"""Measure early Vulkan submission across host preparation, adjacent kernels and cold JIT."""

import argparse
import hashlib
import json
import statistics
import time
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np

import taichi_forge as ti


@ti.kernel
def transform(dst: ti.types.ndarray(dtype=ti.f32, ndim=1), rounds: ti.i32):
    for i in dst:
        x = ti.cast(i % 997, ti.f32) * 0.001
        for j in range(rounds):
            x = ti.sin(x * 0.95 + ti.cast(j % 31, ti.f32) * 0.007)
        dst[i] = x


@ti.kernel
def finish(src: ti.types.ndarray(dtype=ti.f32, ndim=1), dst: ti.types.ndarray(dtype=ti.f32, ndim=1), gain: ti.f32):
    for i in dst:
        dst[i] = src[i] * gain


@ti.kernel
def specialize(
    src: ti.types.ndarray(dtype=ti.f32, ndim=1),
    dst: ti.types.ndarray(dtype=ti.f32, ndim=1),
    tag: ti.template(),
):
    for i in dst:
        dst[i] = src[i] * (1.0 + ti.static(tag * 0.001))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=("early", "deferred"))
    parser.add_argument("--rounds", type=int, default=32768, help="GPU iterations per element")
    parser.add_argument("--samples", type=int, default=80, help="warm steps per case")
    args = parser.parse_args()
    if args.samples < 1 or args.rounds < 1:
        parser.error("samples and rounds must be positive")
    ti.init(arch=ti.vulkan, enable_fallback=False, offline_cache=False)
    runtime = ti.lang.impl.get_runtime()
    src = ti.ndarray(ti.f32, 262144)
    dst = ti.ndarray(ti.f32, 262144)
    host = np.random.default_rng(42).random((128, 4096), dtype=np.float32)
    early = args.policy == "early"

    def prepare_gain():
        return float(np.abs(np.fft.rfft(host, axis=1)[:, 1]).mean())

    def queue_calls():
        return runtime.prog._debug_vulkan_queue_submission_stats()["queue_submit_calls"]

    for _ in range(6):
        transform(src, args.rounds)
        finish(src, dst, prepare_gain())
        ti.sync()

    results = {}
    for case in ("fft", "adjacent", "jit"):
        samples = []
        submits = queue_calls()
        submitted_hints = 0
        # Use one binary for both arms. Disable the automatic cold hook only
        # in the deferred JIT control, leaving compilation and launch intact.
        control = nullcontext()
        if case == "jit" and not early:
            control = patch.object(runtime, "try_submit_pending", lambda: False)
        with control:
            for sample in range(16 if case == "jit" else args.samples):
                start = time.perf_counter_ns()
                transform(src, args.rounds)
                if case == "jit":
                    specialize(src, dst, sample + 1)
                else:
                    if early:
                        submitted_hints += ti.runtime.submit_pending()
                    gain = prepare_gain() if case == "fft" else 1.0
                    finish(src, dst, gain)
                ti.sync()
                samples.append((time.perf_counter_ns() - start) / 1e6)
        results[case] = {
            "median_ms": statistics.median(samples),
            "mean_ms": statistics.mean(samples),
            "steps": len(samples),
            "physical_submits": queue_calls() - submits,
            "explicit_hints_submitted": submitted_hints,
            "sha256": hashlib.sha256(dst.to_numpy().tobytes()).hexdigest(),
        }
    print(json.dumps({"policy": args.policy, "rounds": args.rounds, "results": results}, indent=2))


if __name__ == "__main__":
    main()
