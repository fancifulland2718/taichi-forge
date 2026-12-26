"""Change a two-tap circular filter without rebuilding the FFT graph."""

import argparse

import numpy as np
import taichi_forge as ti


@ti.kernel
def make_filter(gain: ti.types.ndarray(ti.f32, 1), taps: ti.types.ndarray(ti.f32, 2)):
    for b, j in taps:
        taps[b, j] = ti.select(j == 0, 1.0, ti.select(j == 1, gain[b], 0.0))


@ti.kernel
def multiply(
    spectrum: ti.types.ndarray(ti.f32, 3),
    response: ti.types.ndarray(ti.f32, 3),
    product: ti.types.ndarray(ti.f32, 3),
):
    for b, k in ti.ndrange(2, 5):
        x, y = spectrum[b, k, 0], spectrum[b, k, 1]
        u, v = response[b, k, 0], response[b, k, 1]
        product[b, k, 0] = x * u - y * v
        product[b, k, 1] = x * v + y * u


@ti.kernel
def subtract(
    filtered: ti.types.ndarray(ti.f32, 2),
    target: ti.types.ndarray(ti.f32, 2),
    residual: ti.types.ndarray(ti.f32, 2),
):
    for b, j in filtered:
        residual[b, j] = filtered[b, j] - target[b, j]


def _apply(a, builder=None):
    def dispatch(kernel, *args):
        if builder is None:
            kernel(*args)
        else:
            builder.dispatch(kernel, *args)

    fft = ti.linalg.device_fft if builder is None else builder.device_fft
    work = a["workspace"]
    dispatch(make_filter, a["gain"], a["taps"])
    fft(a["signal"], a["spectrum"], work, transform="r2c")
    fft(a["taps"], a["response"], work, transform="r2c")
    dispatch(multiply, a["spectrum"], a["response"], a["product"])
    fft(a["product"], a["filtered"], work, transform="c2r", output_scale=1 / 8)
    dispatch(subtract, a["filtered"], a["target"], a["residual"])


def run(archive=None, *, eager=False):
    """Return observations after completion. The spectral chain stays on device."""
    if eager and archive:
        raise ValueError("Select graph execution to export the filter")
    a = {name: ti.ndarray(ti.f32, (2, 8)) for name in ("signal", "taps", "filtered", "target", "residual")}
    for name in ("spectrum", "response", "product"):
        a[name] = ti.ndarray(ti.f32, (2, 5, 2))
    a["gain"] = ti.ndarray(ti.f32, 2)
    a["workspace"] = ti.ndarray(ti.f32, (2, 8, 2))
    target = np.zeros((2, 8), np.float32)
    target[:, 0] = 1
    a["target"].from_numpy(target)
    graph = None
    results = []
    if not eager:
        builder = ti.graph.GraphBuilder()
        _apply(a, builder)
        graph = builder.compile()
    try:
        if archive:
            module = ti.aot.Module()
            module.add_execution_plan("filter", graph, source_bindings=a)
            module.archive(str(archive))
        if graph is not None:
            bound = graph.bind({})
        for name, shift, gain in (("pulse", 1, 2), ("wrap", 7, 2), ("retune", 7, -0.5)):
            signal = np.zeros((2, 8), np.float32)
            signal[0, shift], signal[1, 3] = 1, 2
            a["signal"].from_numpy(signal)
            a["gain"].from_numpy(np.array([gain, -1], dtype=np.float32))
            if eager:
                _apply(a)
                ti.sync()
                paths = ("eager",)
            else:
                graph.submit(bound).wait()
                paths = tuple(s.last_path for s in graph.execution_stats().segments)
            data = {key: buf.to_numpy() for key, buf in a.items() if key != "workspace"}
            results.append((name, data, paths))
    finally:
        if graph is not None:
            graph.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    for name, data, paths in run(args.archive, eager=args.eager):
        print(name, "X[2]", data["spectrum"][:, 2], "paths", paths)
        print("filtered", data["filtered"], "residual", data["residual"])


if __name__ == "__main__":
    main()
