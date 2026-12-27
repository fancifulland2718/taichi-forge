"""Shift impulses across both boundaries of two periodic 17 by 19 planes."""

import argparse
from contextlib import closing, nullcontext
from functools import lru_cache
import math

import numpy as np
import taichi_forge as ti


@lru_cache(maxsize=2)
def _filter(fp):
    @ti.kernel
    def filter_bins(
        spectrum: ti.types.ndarray(fp, ndim=4),
        control: ti.types.ndarray(fp, ndim=2),
        product: ti.types.ndarray(fp, ndim=4),
    ):
        for b, y, x in ti.ndrange(2, 17, 10):
            # Multiply by 1 + gain * exp(-2 pi i (y/17 + x/19)).
            phase = (19 * y + 17 * x) % 323
            angle = fp(ti.static(-math.tau / 323)) * ti.cast(ti.select(phase > 161, phase - 323, phase), fp)
            re, im = fp(1.0) + control[b, 0] * ti.cos(angle), control[b, 0] * ti.sin(angle)
            a, v = spectrum[b, y, x, 0], spectrum[b, y, x, 1]
            product[b, y, x, 0] = a * re - v * im
            value = a * im + v * re
            if y == 1 and x == 0:
                # Normally zero. Perturb one member of a conjugate pair to test rejection.
                value += control[b, 1]
            product[b, y, x, 1] = value

    return filter_bins


def buffers(dtype=ti.f64):
    a = {k: ti.ndarray(dtype, (2, 17, 19)) for k in ("signal", "filtered")}
    for name in ("spectrum", "product"):
        a[name] = ti.ndarray(dtype, (2, 17, 10, 2))
    a["control"] = ti.ndarray(dtype, (2, 2))
    a["workspace"] = ti.ndarray(dtype, (2, 17, 19, 2))
    shape = ti.linalg.device_fft_aux_shape(a["workspace"].shape, dtype=dtype, spatial_rank=2)
    a["auxiliary"] = ti.ndarray(dtype, shape)
    return a


def apply(a, builder=None):
    fft = ti.linalg.device_fft if builder is None else builder.device_fft
    options = dict(workspace=a["workspace"], auxiliary=a["auxiliary"], spatial_rank=2)
    fft(a["signal"], a["spectrum"], transform="r2c", **options)
    filter_bins = _filter(a["signal"].dtype)
    args = a["spectrum"], a["control"], a["product"]
    if builder is None:
        filter_bins(*args)
    else:
        builder.dispatch(filter_bins, *args)
    fft(a["product"], a["filtered"], transform="c2r", output_scale=1 / 323, **options)


def build_graph(a):
    builder = ti.graph.GraphBuilder()
    apply(a, builder)
    return builder.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--dtype", choices=("f32", "f64"), default="f64")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--archive")
    args = parser.parse_args()
    if args.eager and args.archive:
        parser.error("Select graph execution to export the example")
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, default_fp=ti.f32, fast_math=False)
    a = buffers(getattr(ti, args.dtype))
    dt = np.float64 if args.dtype == "f64" else np.float32
    with nullcontext() if args.eager else closing(build_graph(a)) as graph:
        if graph is not None:
            if args.archive:
                caps = []
                if ti.cfg.arch == ti.vulkan and args.dtype == "f64":
                    caps = ["spirv_has_float64", "spirv_has_int64"]
                module = ti.aot.Module(caps=caps)
                module.add_execution_plan("periodic", graph, source_bindings=a)
                module.archive(args.archive)
            bound = graph.bind({})
        for gain in (2.0, -0.5):
            signal = np.zeros((2, 17, 19), dtype=dt)
            signal[0, 16, 18], signal[1, 2, 3] = 1, 2
            a["signal"].from_numpy(signal)
            a["control"].from_numpy(np.array([[gain, 0], [-1, 0]], dtype=dt))
            if graph is None:
                apply(a)
                ti.sync()
            else:
                graph.submit(bound).wait()
            print("gain", gain, "origin", a["filtered"].to_numpy()[0, 0, 0])


if __name__ == "__main__":
    main()
