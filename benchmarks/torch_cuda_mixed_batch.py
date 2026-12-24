"""Measure a checked mixed Torch/Forge batch with alternating native buffers.

Run against each build with the same arguments. Timings include one stream
completion per sample. The default-stream case models an inner batch in a
mixed submission. The other case also pays for the individual handoffs.
"""

import argparse
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def combine(
    x: ti.types.ndarray(ti.f32, 1),
    a: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    c: ti.types.ndarray(ti.f32, 1),
    d: ti.types.ndarray(ti.f32, 1),
    e: ti.types.ndarray(ti.f32, 1),
    f: ti.types.ndarray(ti.f32, 1),
    out: ti.types.ndarray(ti.f32, 1),
):
    for i in out:
        out[i] = x[i] + a[i] + b[i] + c[i] + d[i] + e[i] + f[i]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument("--reverse", action="store_true")
    options = parser.parse_args()
    if options.steps < 2:
        parser.error("use at least two steps")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    device = ti.interop.torch_cuda_device()
    if torch.cuda.current_device() != device.index:
        raise RuntimeError(f"Run on the Forge CUDA device {device}")
    streams = [("default", torch.cuda.default_stream(device)), ("caller", torch.cuda.Stream(device=device))]
    commands, outputs = [], []
    with torch.cuda.stream(streams[0][1]):
        for value, size in enumerate((256, 320), 1):
            src = torch.full((size,), float(value), device=device, dtype=torch.float32)
            native = [ti.ndarray(ti.f32, size) for _ in range(6)]
            for weight, array in enumerate(native, 1):
                array.fill(weight)
            out = torch.empty_like(src)
            commands.append([(combine, (src, *native, out))])
            outputs.append((out, value + 21))
    streams[1][1].wait_stream(streams[0][1])

    def measure(stream):
        with torch.cuda.stream(stream):
            for out, _ in outputs:
                out.fill_(float("nan"))
            stream.synchronize()
            start = perf_counter_ns()
            for i in range(options.steps):
                ti.interop.launch_torch_batch(commands[i % 2])
            stream.synchronize()
            elapsed = (perf_counter_ns() - start) / options.steps / 1000
            for out, expected in outputs:
                assert out.eq(expected).all()
            return elapsed

    if options.reverse:
        streams.reverse()
    samples = {name: [] for name, _ in streams}
    for _, stream in streams:
        measure(stream)
    for _ in range(12):
        for name, stream in streams:
            samples[name].append(measure(stream))
        streams.reverse()
    for name, rows in samples.items():
        print(name, f"{median(rows):.3f} us/batch")


if __name__ == "__main__":
    main()
