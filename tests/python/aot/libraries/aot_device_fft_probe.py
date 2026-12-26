"""Check batched periodic filtering and complex FFTs with the Runtime alone."""

import array
import cmath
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
        assert abs(a - e) <= 3e-6 + 2e-6 * abs(e), (actual, expected)


def _pairs(values):
    return [v for z in values for v in (z.real, z.imag)]


def _pulse(shift, amplitude):
    return [amplitude if j == shift else 0.0 for j in range(8)]


def _bins(shift, amplitude, count):
    return [amplitude * cmath.exp(-2j * math.pi * shift * k / 8) for k in range(count)]


def check_frame(name, data):
    shift, gain = {"pulse": (1, 2), "wrap": (7, 2), "retune": (7, -0.5)}[name]
    near(data["gain"], [gain, -1])
    for b, (j, a, g) in enumerate(((shift, 1, gain), (3, 2, -1))):
        time = slice(b * 8, b * 8 + 8)
        freq = slice(b * 10, b * 10 + 10)
        x = _pulse(j, a)
        h = [1.0, g] + [0.0] * 6
        y = [x[t] + g * x[(t - 1) % 8] for t in range(8)]
        target = _pulse(0, 1)
        bins = _bins(j, a, 5)
        response = [1 + z for z in _bins(1, g, 5)]
        assert data["signal"][time] == x
        assert data["target"][time] == target
        assert data["taps"][time] == h
        near(data["spectrum"][freq], _pairs(bins))
        near(data["response"][freq], _pairs(response))
        near(data["product"][freq], _pairs([xk * hk for xk, hk in zip(bins, response)]))
        for key in ("spectrum", "response", "product"):
            assert data[key][freq][1::8] == [0, 0]
        near(data["filtered"][time], y)
        near(data["residual"][time], [v - t for v, t in zip(y, target)])
    near(data["spectrum"][4:6], [0, -1 if name == "pulse" else 1])


def _filter(runtime, module):
    plan = module.execution_plan("filter")
    args = {name: runtime.ndarray("f32", (2, 8)) for name in ("signal", "taps", "filtered", "target", "residual")}
    for name in ("spectrum", "response", "product"):
        args[name] = runtime.ndarray("f32", (2, 5, 2))
    args["gain"] = runtime.ndarray("f32", 2)
    args["workspace"] = runtime.ndarray("f32", (2, 8, 2))
    _reject(plan, module, dict(args, workspace=runtime.ndarray("f32", (2, 7, 2))))
    _reject(plan, module, dict(args, spectrum=runtime.ndarray("f32", (2, 4, 2))))
    _write(args["target"], _pulse(0, 1) * 2)
    with plan.prepare(module, args) as call:
        print("EXECUTION", "filter", call.info["execution_kind"])
        for name, shift, gain in (("pulse", 1, 2), ("wrap", 7, 2), ("retune", 7, -0.5)):
            _write(args["signal"], _pulse(shift, 1) + _pulse(3, 2))
            _write(args["gain"], [gain, -1])
            with call.submit() as ticket:
                ticket.wait()
            data = {key: _read(buf) for key, buf in args.items() if key != "workspace"}
            check_frame(name, data)
            print("READ", name, data["spectrum"][4:6], data["filtered"], data["residual"])


def _complex(runtime, module):
    plan = module.execution_plan("complex_pair")
    args = {name: runtime.ndarray("f32", (2, 8, 2)) for name in ("src", "dst", "bins", "workspace")}
    _reject(plan, module, dict(args, src=args["bins"]))
    _reject(plan, module, dict(args, dst=args["workspace"]))
    _reject(plan, module, dict(args, src=runtime.ndarray("f32", (8, 2, 2))))
    with plan.prepare(module, args) as call:
        print("EXECUTION", "complex_pair", call.info["execution_kind"])
        for shift in (1, 7):
            src = _pairs(_pulse(shift, 1 + 0.5j) + _pulse(3, -2j))
            _write(args["src"], src)
            call()
            assert _read(args["src"]) == src
            bins = _read(args["bins"])
            near(bins, _pairs(_bins(shift, 1 + 0.5j, 8) + _bins(3, -2j, 8)))
            near(_read(args["dst"]), [v * 8 for v in src])
            print("READ", "complex_pair", shift, bins[4:6], _read(args["dst"])[2 * shift : 2 * shift + 2])


def main(arch, archive, direct=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        with runtime.load_module(archive) as module:
            _filter(runtime, module)
        if direct:
            with runtime.load_module(direct) as module:
                _complex(runtime, module)
    assert "taichi_forge" not in sys.modules
    assert "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
