"""Filter six periodic planes in (batch, height, width, channel) storage."""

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
        spectrum: ti.types.ndarray(fp, ndim=5),
        control: ti.types.ndarray(fp, ndim=3),
        product: ti.types.ndarray(fp, ndim=5),
    ):
        for b, y, x, ch in ti.ndrange(2, 17, 10, 3):
            # Add a copy shifted by one pixel in both directions.
            phase = (18 * y + 17 * x) % 306
            angle = fp(ti.static(-math.tau / 306)) * ti.cast(ti.select(phase > 153, phase - 306, phase), fp)
            gain = control[b, ch, 0]
            re = fp(1.0) + gain * ti.cos(angle)
            # A self-conjugate bin needs an exactly real multiplier.
            im = ti.select(phase == 153, fp(0.0), gain * ti.sin(angle))
            a, v = spectrum[b, y, x, ch, 0], spectrum[b, y, x, ch, 1]
            product[b, y, x, ch, 0] = a * re - v * im
            value = a * im + v * re
            if y == 1 and x == 9:
                # Set to zero for filtering. Tests can break one Nyquist pair.
                value += control[b, ch, 1]
            product[b, y, x, ch, 1] = value

    return filter_bins


def buffers(dtype=ti.f64):
    a = {k: ti.ndarray(dtype, (2, 17, 18, 3)) for k in ("signal", "filtered")}
    for name in ("spectrum", "product"):
        a[name] = ti.ndarray(dtype, (2, 17, 10, 3, 2))
    a["control"] = ti.ndarray(dtype, (2, 3, 2))
    a["workspace"] = ti.ndarray(dtype, (2, 17, 18, 3, 2))
    shape = ti.linalg.device_fft_aux_shape(a["workspace"].shape, dtype=dtype, axes=(1, 2))
    a["auxiliary"] = ti.ndarray(dtype, shape)
    return a


def apply(a, builder=None):
    fft = ti.linalg.device_fft if builder is None else builder.device_fft
    options = dict(workspace=a["workspace"], auxiliary=a["auxiliary"], axes=(1, 2))
    fft(a["signal"], a["spectrum"], transform="r2c", **options)
    filter_bins = _filter(a["signal"].dtype)
    args = a["spectrum"], a["control"], a["product"]
    if builder is None:
        filter_bins(*args)
    else:
        builder.dispatch(filter_bins, *args)
    fft(a["product"], a["filtered"], transform="c2r", output_scale=1 / 306, **options)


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
            signal = np.zeros((2, 17, 18, 3), dtype=dt)
            signal[:, 16, 17, :] = [[1, 2, 3], [4, 5, 6]]
            a["signal"].from_numpy(signal)
            control = np.zeros((2, 3, 2), dtype=dt)
            control[:, :, 0] = [[gain, -1, 0.25], [0.5, 1, -2]]
            a["control"].from_numpy(control)
            if graph is None:
                apply(a)
                ti.sync()
            else:
                graph.submit(bound).wait()
            print("gain", gain, "origin", a["filtered"].to_numpy()[0, 0, 0, 0])


if __name__ == "__main__":
    main()
