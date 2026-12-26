"""Independent double precision FFT checks using the standard library and Runtime."""

from array import array
import cmath
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


EPS = 2**-33
FRAMES = ((1.0, 0.5), (1 + EPS, -1 + EPS))
SHAPES = {
    "signal": (15, 21),
    "gain": (1,),
    "spectrum": (15, 11, 2),
    "product": (15, 11, 2),
    "workspace": (15, 21, 2),
    "filtered": (15, 21),
}


def inputs(step):
    amplitude, gain = FRAMES[step]
    signal = [0.0] * 315
    signal[23] = amplitude
    return {"signal": signal, "gain": [gain]}


def check(step, data):
    amplitude, gain = FRAMES[step]
    assert all(data[key] == values for key, values in inputs(step).items())
    # Analytic DFT of two spatial impulses, independent of the device filter.
    source, product = [], []
    for y in range(15):
        for x in range(11):
            first = amplitude * cmath.exp(-2j * math.pi * (y / 15 + 2 * x / 21))
            second = amplitude * gain * cmath.exp(-2j * math.pi * (2 * y / 15 + 3 * x / 21))
            source.append(first)
            product.append(first + second)
    filtered = inputs(step)["signal"]
    filtered[45] = amplitude * gain
    errors = {}
    for name, expected in (("spectrum", source), ("product", product), ("filtered", filtered)):
        values = data[name]
        if name != "filtered":
            assert len(values) == 330
            values = [complex(re, im) for re, im in zip(values[::2], values[1::2])]
        assert len(values) == len(expected)
        delta = [abs(a - b) for a, b in zip(values, expected)]
        assert all(d <= 1e-12 for d in delta), (name, step, delta)
        errors[name] = max(delta)
    dc = data["product"][0]
    shift = data["filtered"][23] - 1.0
    if step == 1:
        assert dc > 0 and abs(dc - amplitude * EPS) <= 1e-24
        assert shift > 0 and abs(shift - EPS) <= 1e-15
    print("frame", step, "max absolute", errors, "DC", dc, "shift", shift, "bin(3,4)", data["product"][74:76])


def read(buf):
    values = array("d")
    values.frombytes(buf.read())
    return values.tolist()


def replay(runtime, module):
    plan = module.execution_plan("filter_f64")
    args = {k: runtime.ndarray("f64", shape) for k, shape in SHAPES.items()}
    for name, buf in args.items():
        buf.write(array("d", [42.0]) * math.prod(SHAPES[name]))
    initial = {k: v.read() for k, v in args.items()}
    for invalid in (
        dict(args, workspace=runtime.ndarray("f32", SHAPES["workspace"])),
        dict(args, signal=runtime.ndarray("f64", (21, 15))),
    ):
        try:
            with plan.prepare(module, invalid):
                pass
        except (AotError, RuntimeError, ValueError, TypeError):
            continue
        raise AssertionError("Accepted invalid FFT bindings")
    with plan.prepare(module, args) as call:
        assert initial == {k: v.read() for k, v in args.items()}
        for step in range(2):
            for key, values in inputs(step).items():
                args[key].write(array("d", values))
            with call.submit() as ticket:
                ticket.wait()
            check(step, {k: read(v) for k, v in args.items() if k != "workspace"})
        assert call.info["launches"] == 2 and call.info["dispatch_count"] == 3
        print(runtime.arch, call.info)


def check_short_cases(runtime, module):
    # The same five pairs are legal bins for both N=8 and N=9.
    args = {"edge": runtime.ndarray("f64", (2, 5, 2))}
    for n in (8, 9):
        args[f"result{n}"] = runtime.ndarray("f64", (2, n))
        args[f"work{n}"] = runtime.ndarray("f64", (2, n, 2))
    shape = (2, 2, 3, 7, 2)
    for key in ("src", "dst", "bins", "work"):
        args[key] = runtime.ndarray("f64", shape)
    plan = module.execution_plan("short_cases")
    for invalid in (dict(args, src=args["bins"]), dict(args, dst=args["work"])):
        try:
            with plan.prepare(module, invalid):
                pass
        except (AotError, RuntimeError, ValueError):
            continue
        raise AssertionError("Accepted aliased FFT buffers")
    with plan.prepare(module, args) as call:
        for imag in (0.0, EPS, -0.0):
            edge = array("d", [0.0] * 20)
            edge[9], edge[10] = imag, 2.0
            args["edge"].write(edge)
            src = array("d", [0.0] * 168)
            src[0], src[1], src[84] = 1 + imag, -0.5, 2.0
            args["src"].write(src)
            call()
            assert args["edge"].read() == edge.tobytes()
            assert args["src"].read() == src.tobytes()
            for n in (8, 9):
                result = read(args[f"result{n}"])
                if imag and n == 8:
                    assert all(math.isnan(v) for v in result[:n])
                else:
                    for t, v in enumerate(result[:n]):
                        assert abs(v + 2 * imag * math.sin(8 * math.pi * t / n) / n) <= 1e-15
                assert all(abs(v - 2 / n) <= 1e-15 for v in result[n:])
            bins = read(args["bins"])
            for j in range(168):
                assert abs(bins[j] - src[j // 84 * 84 + j % 2] * (1 + EPS)) <= 1e-15
            assert all(abs(x - y) <= 1e-12 for x, y in zip(read(args["dst"]), src))


def main(arch, path, short=None):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            replay(runtime, module)
        if short:
            with runtime.load_module(short) as module:
                check_short_cases(runtime, module)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
