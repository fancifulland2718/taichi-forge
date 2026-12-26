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


def _case(name, plane):
    shape = (15, 21) if plane else (2, 4, 8)
    shift = 1 if name == "pulse" else shape[-2] - 1
    gain = -0.5 if name == "retune" else 2
    positions = ((shift, 20), (2, 3)) if plane else ((1, shift, 7), (0, 2, 3))
    return shape, ((positions[0], 1, gain), (positions[1], 2, -1))


def check_frame(name, data, *, plane=False):
    shape, signals = _case(name, plane)
    size = math.prod(shape)
    width = 2 * math.prod(shape[:-1]) * (shape[-1] // 2 + 1)
    near(data["gain"], [g for _, _, g in signals])
    for b, (p, a, g) in enumerate(signals):
        time = slice(b * size, (b + 1) * size)
        freq = slice(b * width, (b + 1) * width)
        x = _pulse(shape, p, a)
        target = _pulse(shape, (0,) * len(shape), 1)
        # Independent circular shift in the original spatial grid.
        shifted = tuple((k + 1) % n for k, n in zip(p, shape))
        y = [v + u for v, u in zip(x, _pulse(shape, shifted, a * g))]
        bins = _bins(shape, p, a, half=True)
        response = [1 + z for z in _bins(shape, (1,) * len(shape), g, half=True)]
        assert data["signal"][time] == x
        assert data["target"][time] == target
        near(data["spectrum"][freq], _pairs(bins))
        near(data["response"][freq], _pairs(response))
        near(data["product"][freq], _pairs([xk * hk for xk, hk in zip(bins, response)]))
        near(data["filtered"][time], y)
        near(data["residual"][time], [v - t for v, t in zip(y, target)])


def _filter(runtime, module, plane):
    key = "plane" if plane else "volume"
    plan = module.execution_plan(key)
    shape, _ = _case("pulse", plane)
    prefix = (2, *shape[:-1])
    n = shape[-1]
    args = {name: runtime.ndarray("f32", (2, *shape)) for name in ("signal", "filtered", "target", "residual")}
    for name in ("spectrum", "response", "product"):
        args[name] = runtime.ndarray("f32", (*prefix, n // 2 + 1, 2))
    args["gain"] = runtime.ndarray("f32", 2)
    args["workspace"] = runtime.ndarray("f32", (2, *shape, 2))
    _reject(plan, module, dict(args, workspace=runtime.ndarray("f32", (*prefix, n - 1, 2))))
    _reject(plan, module, dict(args, spectrum=runtime.ndarray("f32", (*prefix, n // 2, 2))))
    _write(args["target"], _pulse(shape, (0,) * len(shape), 1) * 2)
    with plan.prepare(module, args) as call:
        print("EXECUTION", key, call.info["execution_kind"])
        for name in ("pulse", "wrap", "retune"):
            _, signals = _case(name, plane)
            _write(args["signal"], [v for p, a, _ in signals for v in _pulse(shape, p, a)])
            _write(args["gain"], [g for _, _, g in signals])
            with call.submit() as ticket:
                ticket.wait()
            data = {key: _read(buf) for key, buf in args.items() if key != "workspace"}
            check_frame(name, data, plane=plane)
            k = 20 if plane else 10
            print("READ", name, data["spectrum"][k : k + 2], data["filtered"][0], data["residual"][0])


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
        for shift in (shape[-1] - 1, 1):
            p, q = (1, 1, shift)[-len(shape) :], (0, 2, 3)[-len(shape) :]
            src = _pairs(_pulse(shape, p, 1 + 0.5j) + _pulse(shape, q, -2j))
            _write(args["src"], src)
            call()
            assert _read(args["src"]) == src
            bins = _read(args["bins"])
            near(bins, _pairs(_bins(shape, p, 1 + 0.5j) + _bins(shape, q, -2j)))
            dst = _read(args["dst"])
            near(dst, [points * z for z in src])
            print("READ", name, shift, bins[2:4], max(dst), min(dst))


def _parity(runtime, module):
    # Both spectra are five pairs wide. Exercise the same extra imaginary
    # coefficient as an invalid Nyquist term and a valid interior frequency.
    plan = module.execution_plan("parity")
    args = {"edge": runtime.ndarray("f32", (2, 5, 2))}
    for n in (8, 9):
        for key in ("src", "dst", "edited"):
            args[key + str(n)] = runtime.ndarray("f32", (2, n))
        args["bins" + str(n)] = runtime.ndarray("f32", (2, 5, 2))
        args["work" + str(n)] = runtime.ndarray("f32", (2, n, 2))
        _write(args["src" + str(n)], _pulse((n,), (1,), 1) + _pulse((n,), (3,), 2))
    _reject(plan, module, dict(args, work9=args["work8"]))
    with plan.prepare(module, args) as call:
        print("EXECUTION", "parity", call.info["execution_kind"])
        for im in (0, 1, 0):
            edge = [0.0] * 20
            edge[9] = im
            _write(args["edge"], edge)
            call()
            assert _read(args["edge"]) == edge
            for n in (8, 9):
                bins = _read(args["bins" + str(n)])
                near(bins, _pairs(_bins((n,), (1,), 1, half=True) + _bins((n,), (3,), 2, half=True)))
                near(_read(args["dst" + str(n)]), _pulse((n,), (1,), 1) + _pulse((n,), (3,), 2))
                edited = _read(args["edited" + str(n)])
                if im and n == 8:
                    assert all(math.isnan(v) for v in edited[:n])
                else:
                    near(edited[:n], [-2 * im * math.sin(2 * math.pi * 4 * t / n) / n for t in range(n)])
                near(edited[n:], [0] * n)
                print("READ", "parity", n, bins[8:10], edited[1])


def _mixed(runtime, module):
    shape = (2, 3, 7)
    plan = module.execution_plan("mixed")
    args = {key: runtime.ndarray("f32", (2, *shape)) for key in ("src", "dst")}
    args["bins"] = runtime.ndarray("f32", (2, 2, 3, 4, 2))
    args["workspace"] = runtime.ndarray("f32", (2, *shape, 2))
    with plan.prepare(module, args) as call:
        print("EXECUTION", "mixed", call.info["execution_kind"])
        for shift in (6, 1):
            p, q = (1, 1, shift), (0, 2, 3)
            src = _pulse(shape, p, 1) + _pulse(shape, q, 2)
            _write(args["src"], src)
            call()
            assert _read(args["src"]) == src
            bins = _read(args["bins"])
            near(bins, _pairs(_bins(shape, p, 1, half=True) + _bins(shape, q, 2, half=True)))
            near(_read(args["dst"]), src)
            print("READ", "mixed", shift, bins[6:8])


def main(arch, archive, direct=None, *, plane=False):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        with runtime.load_module(archive) as module:
            _filter(runtime, module, plane)
        if direct:
            with runtime.load_module(direct) as module:
                if plane:
                    _parity(runtime, module)
                    _mixed(runtime, module)
                    _complex(runtime, module, (5, 7))
                    _complex(runtime, module, (2, 3, 7))
                else:
                    _planes(runtime, module)
                    _complex(runtime, module, (4, 8))
                    _complex(runtime, module, (2, 4, 8))
    assert "taichi_forge" not in sys.modules
    assert "numpy" not in sys.modules


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch")
    parser.add_argument("archive")
    parser.add_argument("direct", nargs="?")
    parser.add_argument("--plane", action="store_true")
    main(**vars(parser.parse_args()))
