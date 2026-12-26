"""Filter two periodic volumes with a diagonal one-cell shift on every axis."""

import argparse
import math

import numpy as np
import taichi_forge as ti


@ti.kernel
def make_response(gain: ti.types.ndarray(ti.f32, 1), response: ti.types.ndarray(ti.f32, 5)):
    # H = 1 + gain * exp(-2 pi i (z/2 + y/4 + x/8)).
    # Evaluate opposite frequencies at opposite signed angles.
    for b, z, y, x in ti.ndrange(2, 2, 4, 5):
        phase = (4 * z + 2 * y + x) % 8
        angle = ti.f32(-math.pi / 4) * ti.select(phase > 4, phase - 8, phase)
        c, s = ti.cos(angle), ti.sin(angle)
        if phase == 0 or phase == 4:
            c, s = ti.select(phase == 0, 1.0, -1.0), 0.0
        response[b, z, y, x, 0] = 1.0 + gain[b] * c
        response[b, z, y, x, 1] = gain[b] * s


@ti.kernel
def multiply(
    spectrum: ti.types.ndarray(ti.f32, 5),
    response: ti.types.ndarray(ti.f32, 5),
    product: ti.types.ndarray(ti.f32, 5),
):
    for p in ti.grouped(ti.ndrange(2, 2, 4, 5)):
        x, y = spectrum[p, 0], spectrum[p, 1]
        u, v = response[p, 0], response[p, 1]
        product[p, 0] = x * u - y * v
        product[p, 1] = x * v + y * u


@ti.kernel
def subtract(
    filtered: ti.types.ndarray(ti.f32, 4),
    target: ti.types.ndarray(ti.f32, 4),
    residual: ti.types.ndarray(ti.f32, 4),
):
    for p in ti.grouped(filtered):
        residual[p] = filtered[p] - target[p]


def _apply(a, builder=None):
    def dispatch(kernel, *args):
        if builder is None:
            kernel(*args)
        else:
            builder.dispatch(kernel, *args)

    fft = ti.linalg.device_fft if builder is None else builder.device_fft
    work = a["workspace"]
    fft(a["signal"], a["spectrum"], work, transform="r2c", spatial_rank=3)
    dispatch(make_response, a["gain"], a["response"])
    dispatch(multiply, a["spectrum"], a["response"], a["product"])
    fft(a["product"], a["filtered"], work, transform="c2r", spatial_rank=3, output_scale=1 / 64)
    dispatch(subtract, a["filtered"], a["target"], a["residual"])


def run(archive=None, *, eager=False):
    """Return observations after completion. The spectral chain stays on device."""
    if eager and archive:
        raise ValueError("Select graph execution to export the filter")
    a = {name: ti.ndarray(ti.f32, (2, 2, 4, 8)) for name in ("signal", "filtered", "target", "residual")}
    for name in ("spectrum", "response", "product"):
        a[name] = ti.ndarray(ti.f32, (2, 2, 4, 5, 2))
    a["gain"] = ti.ndarray(ti.f32, 2)
    a["workspace"] = ti.ndarray(ti.f32, (2, 2, 4, 8, 2))
    target = np.zeros((2, 2, 4, 8), np.float32)
    target[:, 0, 0, 0] = 1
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
            module.add_execution_plan("volume", graph, source_bindings=a)
            module.archive(str(archive))
        if graph is not None:
            bound = graph.bind({})
        for name, shift, gain in (("pulse", 1, 2), ("wrap", 3, 2), ("retune", 3, -0.5)):
            signal = np.zeros((2, 2, 4, 8), np.float32)
            signal[0, 1, shift, 7], signal[1, 0, 2, 3] = 1, 2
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
        print(name, "paths", paths)
        print("output at origin", data["filtered"][:, 0, 0, 0], "residual", data["residual"][:, 0, 0, 0])


if __name__ == "__main__":
    main()
