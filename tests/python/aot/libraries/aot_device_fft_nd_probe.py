"""Check multidimensional FFTs and a directional periodic filter with the Runtime alone."""

import array
import cmath
import itertools
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


def _write(buf, items):
    buf.write(array.array("f", items))


def _read(buf):
    values = array.array("f")
    values.frombytes(buf.read())
    return values.tolist()


def _reject(plan, module, args):
    try:
        with plan.prepare(module, args):
            pass
    except (AotError, RuntimeError, ValueError):
        return
    raise AssertionError("Accepted invalid FFT bindings")


def near(actual, expected):
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        assert abs(a - e) <= 8e-6 + 3e-6 * abs(e), (actual, expected)


def _pairs(values):
    return [v for z in values for v in (z.real, z.imag)]


def _grid(shape):
    return itertools.product(*(range(n) for n in shape))


def _pulse(shape, shift, amplitude):
    return [amplitude if p == shift else 0.0 for p in _grid(shape)]


def _bins(shape, shift, amplitude, *, half=False):
    # Analytic transform of a shifted impulse, independent of the FFT code.
    stored = (*shape[:-1], shape[-1] // 2 + 1) if half else shape
    return [
        amplitude * cmath.exp(-2j * math.pi * sum(k * x / n for k, x, n in zip(pos, shift, shape)))
        for pos in _grid(stored)
    ]


def check_frame(name, data):
    shift, gain = {"pulse": (1, 2), "wrap": (3, 2), "retune": (3, -0.5)}[name]
    shape = (2, 4, 8)
    near(data["gain"], [gain, -1])
    for b, (p, a, g) in enumerate((((1, shift, 7), 1, gain), ((0, 2, 3), 2, -1))):
        time = slice(b * 64, (b + 1) * 64)
        freq = slice(b * 80, (b + 1) * 80)
        x = _pulse(shape, p, a)
        target = _pulse(shape, (0, 0, 0), 1)
        # Compute the same filter entirely in the spatial domain.
        y = []
        for z, j, k in _grid(shape):
            previous = ((z - 1) % 2 * 4 + (j - 1) % 4) * 8 + (k - 1) % 8
            y.append(x[len(y)] + g * x[previous])
        bins = _bins(shape, p, a, half=True)
        response = [1 + z for z in _bins(shape, (1, 1, 1), g, half=True)]
        assert data["signal"][time] == x
        assert data["target"][time] == target
        near(data["spectrum"][freq], _pairs(bins))
        near(data["response"][freq], _pairs(response))
        near(data["product"][freq], _pairs([xk * hk for xk, hk in zip(bins, response)]))
        near(data["filtered"][time], y)
        near(data["residual"][time], [v - t for v, t in zip(y, target)])


def _volume(runtime, module):
    plan = module.execution_plan("volume")
    args = {name: runtime.ndarray("f32", (2, 2, 4, 8)) for name in ("signal", "filtered", "target", "residual")}
    for name in ("spectrum", "response", "product"):
        args[name] = runtime.ndarray("f32", (2, 2, 4, 5, 2))
    args["gain"] = runtime.ndarray("f32", 2)
    args["workspace"] = runtime.ndarray("f32", (2, 2, 4, 8, 2))
    _reject(plan, module, dict(args, workspace=runtime.ndarray("f32", (2, 2, 4, 7, 2))))
    _reject(plan, module, dict(args, spectrum=runtime.ndarray("f32", (2, 2, 4, 4, 2))))
    shape = (2, 4, 8)
    _write(args["target"], _pulse(shape, (0, 0, 0), 1) * 2)
    with plan.prepare(module, args) as call:
        print("EXECUTION", "volume", call.info["execution_kind"])
        for name, shift, gain in (("pulse", 1, 2), ("wrap", 3, 2), ("retune", 3, -0.5)):
            _write(args["signal"], _pulse(shape, (1, shift, 7), 1) + _pulse(shape, (0, 2, 3), 2))
            _write(args["gain"], [gain, -1])
            with call.submit() as ticket:
                ticket.wait()
            data = {key: _read(buf) for key, buf in args.items() if key != "workspace"}
            check_frame(name, data)
            print("READ", name, data["spectrum"][10:12], data["filtered"][0], data["residual"][0])


def _planes(runtime, module):
    plan = module.execution_plan("planes")
    args = {key: runtime.ndarray("f32", (2, 4, 8)) for key in ("signal", "result")}
    args["workspace"] = runtime.ndarray("f32", (2, 4, 8, 2))
    for key in ("planes", "volume", "source"):
        args[key] = runtime.ndarray("f32", (2, 4, 5, 2))
    shape = (4, 8)
    signal = _pulse(shape, (1, 7), 1) + _pulse(shape, (2, 3), 2)
    _write(args["signal"], signal)
    planes = _pairs(_bins(shape, (1, 7), 1, half=True) + _bins(shape, (2, 3), 2, half=True))
    # The same physical shape also represents a single 3D volume.
    a = _bins((2, 4, 8), (0, 1, 7), 1, half=True)
    b = _bins((2, 4, 8), (1, 2, 3), 2, half=True)
    volume = _pairs([x + y for x, y in zip(a, b)])
    with plan.prepare(module, args) as call:
        print("EXECUTION", "planes", call.info["execution_kind"])
        for valid in (True, False, True):
            source = [0.0 if abs(x) < 1e-12 else x for x in planes]
            if not valid:
                source[11] += 0.25
            _write(args["source"], source)
            before = _read(args["source"])
            call()
            assert _read(args["source"]) == before
            assert _read(args["signal"]) == signal
            spectrum = _read(args["planes"])
            near(spectrum, planes)
            near(_read(args["volume"]), volume)
            near(spectrum[10:12] + spectrum[30:32] + spectrum[18:20], [0, -1, 0, 1, 0, 1])
            result = _read(args["result"])
            if valid:
                near(result, signal)
            else:
                assert all(math.isnan(v) for v in result[:32])
                near(result[32:], signal[32:])
            print("READ", "planes", valid, spectrum[10:12], spectrum[30:32], spectrum[18:20], result[15], result[51])


def _complex(runtime, module, shape):
    name = "complex_" + str(len(shape))
    plan = module.execution_plan(name)
    args = {key: runtime.ndarray("f32", (2, *shape, 2)) for key in ("src", "bins", "dst", "workspace")}
    _reject(plan, module, dict(args, src=args["bins"]))
    _reject(plan, module, dict(args, dst=args["workspace"]))
    _reject(plan, module, dict(args, src=runtime.ndarray("f32", (2, *reversed(shape), 2))))
    points = math.prod(shape)
    with plan.prepare(module, args) as call:
        print("EXECUTION", name, call.info["execution_kind"])
        for shift in (7, 1):
            p, q = (1, 1, shift)[-len(shape) :], (0, 2, 3)[-len(shape) :]
            src = _pairs(_pulse(shape, p, 1 + 0.5j) + _pulse(shape, q, -2j))
            _write(args["src"], src)
            call()
            assert _read(args["src"]) == src
            bins = _read(args["bins"])
            near(bins, _pairs(_bins(shape, p, 1 + 0.5j) + _bins(shape, q, -2j)))
            dst = _read(args["dst"])
            near(dst, [points * z for z in src])
            print("READ", name, shift, bins[18:20], max(dst), min(dst))


def main(arch, archive, direct=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        with runtime.load_module(archive) as module:
            _volume(runtime, module)
        if direct:
            with runtime.load_module(direct) as module:
                _planes(runtime, module)
                _complex(runtime, module, (4, 8))
                _complex(runtime, module, (2, 4, 8))
    assert "taichi_forge" not in sys.modules
    assert "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
