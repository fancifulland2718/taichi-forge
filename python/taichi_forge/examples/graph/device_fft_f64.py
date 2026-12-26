"""Filter a periodic 15 by 21 plane using explicit double precision."""

import argparse
from contextlib import closing
import math

import numpy as np
import taichi_forge as ti


@ti.kernel
def filter_bins(
    spectrum: ti.types.ndarray(ti.f64, 3),
    gain: ti.types.ndarray(ti.f64, 1),
    product: ti.types.ndarray(ti.f64, 3),
):
    # Shift by one cell along each axis. Opposite frequencies on the
    # boundary use opposite angles. DC has exactly zero imaginary part.
    for y, x in ti.ndrange(15, 11):
        phase = (7 * y + 5 * x) % 105
        angle = ti.f64(ti.static(-math.tau / 105)) * ti.cast(ti.select(phase > 52, phase - 105, phase), ti.f64)
        re = ti.f64(1.0) + gain[0] * ti.cos(angle)
        im = gain[0] * ti.sin(angle)
        a, b = spectrum[y, x, 0], spectrum[y, x, 1]
        product[y, x, 0] = a * re - b * im
        product[y, x, 1] = a * im + b * re


def buffers():
    a = {k: ti.ndarray(ti.f64, (15, 21)) for k in ("signal", "filtered")}
    for key in ("spectrum", "product"):
        a[key] = ti.ndarray(ti.f64, (15, 11, 2))
    a["gain"] = ti.ndarray(ti.f64, 1)
    a["workspace"] = ti.ndarray(ti.f64, (15, 21, 2))
    return a


def apply(a, builder=None):
    fft = ti.linalg.device_fft if builder is None else builder.device_fft
    fft(a["signal"], a["spectrum"], a["workspace"], transform="r2c", spatial_rank=2)
    args = a["spectrum"], a["gain"], a["product"]
    if builder is None:
        filter_bins(*args)
    else:
        builder.dispatch(filter_bins, *args)
    fft(a["product"], a["filtered"], a["workspace"], transform="c2r", spatial_rank=2, output_scale=1 / 315)


def build_graph(a):
    builder = ti.graph.GraphBuilder()
    apply(a, builder)
    return builder.compile()


def export(graph, a, path):
    caps = ["spirv_has_float64", "spirv_has_int64"] if ti.cfg.arch == ti.vulkan else []
    module = ti.aot.Module(caps=caps)
    module.add_execution_plan("filter_f64", graph, source_bindings=a)
    module.archive(str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, default_fp=ti.f32, fast_math=False)
    a = buffers()
    with closing(build_graph(a)) as graph:
        if args.archive:
            export(graph, a, args.archive)
        bound = graph.bind({})
        for amplitude, gain in ((1.0, 0.5), (1 + 2**-33, -1 + 2**-33)):
            signal = np.zeros((15, 21), np.float64)
            signal[1, 2] = amplitude
            a["signal"].from_numpy(signal)
            a["gain"].from_numpy(np.array([gain], dtype=np.float64))
            graph.submit(bound).wait()
            out = a["filtered"].to_numpy()
            print("DC", a["product"][0, 0, 0], "taps", out[1, 2], out[2, 3])


if __name__ == "__main__":
    main()
