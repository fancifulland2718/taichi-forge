"""Update a bounded batch and export a separate, optional double-precision graph."""

import argparse

import taichi_forge as ti

CAPACITY = 65
FRAMES = ((33, 0.5), (0, -0.25), (70, -0.25), (1, 2.0), (33, 0.5))


@ti.kernel
def reset(gain: ti.f32, bias: ti.f32, n: ti.i32, y: ti.types.ndarray(ti.f32, 1), state: ti.types.ndarray(ti.f32, 1)):
    state[0], state[1], state[2], state[3] = 0.0, gain, bias, ti.cast(n, ti.f32)
    state[4] += 1.0
    for i in y:
        y[i] = -777.0


@ti.kernel
def transform(n: ti.i32, bias: ti.f32, gain: ti.f32, x: ti.types.ndarray(ti.f32, 1), y: ti.types.ndarray(ti.f32, 1)):
    for i in range(n):
        y[i] = gain * x[i] + bias


@ti.kernel
def reduce_prefix(n: ti.i32, y: ti.types.ndarray(ti.f32, 1), state: ti.types.ndarray(ti.f32, 1)):
    for i in range(n):
        ti.atomic_add(state[0], y[i])


@ti.kernel
def record(gain: ti.f32, marker: ti.i32, weight: ti.f64, out: ti.types.ndarray(ti.f32, 1)):
    # Subtract in f64 before narrowing the residual. This keeps the Vulkan
    # scalar example independent of Int64 storage for f64 ndarrays.
    out[0] = ti.cast(weight - 1.0, ti.f32)
    out[1], out[2] = ti.cast(marker, ti.f32), gain


def scalar(name, dtype):
    return ti.graph.Arg(ti.graph.ArgKind.SCALAR, name, dtype)


def batch():
    builder = ti.graph.GraphBuilder()
    n, gain, bias = scalar("n", ti.i32), scalar("gain", ti.f32), scalar("bias", ti.f32)
    x, y, state = (ti.graph.Arg(ti.graph.ArgKind.NDARRAY, key, ti.f32, ndim=1) for key in ("x", "y", "state"))
    builder.dispatch(reset, gain, bias, n, y, state)
    builder.dispatch_bounded(transform, n, bias, gain, x, y, count=n, capacity=CAPACITY)
    builder.dispatch_bounded(reduce_prefix, n, y, state, count=n, capacity=CAPACITY)
    return builder.compile()


def doubles():
    builder = ti.graph.GraphBuilder()
    builder.dispatch(
        record,
        scalar("gain", ti.f32),
        scalar("marker", ti.i32),
        scalar("weight", ti.f64),
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "out", ti.f32, ndim=1),
    )
    return builder.compile()


def run(batch_path, double_path=None):
    import numpy as np

    graph = batch()
    try:
        x, y = (ti.ndarray(ti.f32, shape=72) for _ in range(2))
        x.from_numpy(np.arange(1, 145, 2, dtype=np.float32))
        state = ti.ndarray(ti.f32, shape=5)
        state.fill(0)
        for frame, (raw, gain) in enumerate(FRAMES, 1):
            graph.run(dict(n=raw, gain=gain, bias=0.25, x=x, y=y, state=state))
            n = min(max(raw, 0), CAPACITY)
            expected = [gain * (2 * i + 1) + 0.25 if i < n else -777.0 for i in range(72)]
            assert y.to_numpy().tolist() == expected
            result = state.to_numpy().tolist()
            assert result == [gain * n * n + 0.25 * n, gain, 0.25, n, frame]
            print("JIT batch", raw, result)
        module = ti.aot.Module()
        module.add_execution_plan("batch", graph)
        module.archive(str(batch_path))
    finally:
        graph.close()

    if double_path is None:
        return
    vulkan = ti.cfg.arch == ti.vulkan
    if vulkan and not ti.lang.impl.get_runtime().prog.get_device_caps().get(ti.DeviceCapability.spirv_has_float64):
        raise RuntimeError("Vulkan double precision requires spirv_has_float64")
    graph = doubles()
    try:
        out = ti.ndarray(ti.f32, shape=3)
        for weight, gain in ((1.0 + 2**-30, 0.5), (-2.0, 1.25)):
            graph.run(dict(weight=weight, marker=12345, gain=gain, out=out))
            result = out.to_numpy().tolist()
            assert result == [weight - 1.0, 12345, gain]
            print("JIT double", result)
        module = ti.aot.Module(caps=["spirv_has_float64"] if vulkan else [])
        module.add_execution_plan("double", graph)
        module.archive(str(double_path))
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    parser.add_argument("batch_path")
    parser.add_argument("--double", dest="double_path")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, offline_cache=False)
    run(args.batch_path, args.double_path)
