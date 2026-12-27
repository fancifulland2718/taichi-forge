"""Standalone analytical checks for general-axis FFT archives. Requires only Runtime."""

from array import array
import cmath
from itertools import product
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


SHAPES = {
    "periodic": dict(
        signal=(2, 17, 19), filtered=(2, 17, 19), spectrum=(2, 17, 10, 2), product=(2, 17, 10, 2),
        control=(2, 2), workspace=(2, 17, 19, 2), auxiliary=(2496, 2),
    ),
    "complex17": dict(src=(17, 2), forward=(17, 2), inverse=(17, 2), workspace=(17, 2), auxiliary=(128, 2)),
    "volume": dict(
        signal=(2, 2, 3, 34), filtered=(2, 2, 3, 34), spectrum=(2, 2, 3, 18, 2), external=(2, 2, 3, 18, 2),
        workspace=(2, 2, 3, 34, 2), auxiliary=(1664, 2),
    ),
}


def pairs(values):
    return [v for z in values for v in (z.real, z.imag)]


def periodic_cases(dtype):
    edge = 1 + 2**-33 if dtype == "f64" else 1
    for name, y, x, gain, delta in (
        ("wrap", 16, 18, 2, 0), ("retune", 1, 2, -0.5, 0), ("bad", 0, 1, 1, 1), ("recover", 16, 18, edge, 0),
    ):
        signal, spectrum, filtered, edited = [], [], [], []
        for r, c, amp, g, error in ((y, x, 1, gain, delta), (2, 3, 2, -1, 0)):
            pulse = [0.0] * 323
            pulse[19 * r + c] = amp
            signal.extend(pulse)
            pulse[19 * ((r + 1) % 17) + (c + 1) % 19] += amp * g
            filtered.extend([math.nan] * 323 if error else pulse)
            for i, j in product(range(17), range(10)):
                z = amp * cmath.exp(-math.tau * 1j * (r * i / 17 + c * j / 19))
                spectrum.append(z)
                shifted = amp * cmath.exp(-math.tau * 1j * ((r + 1) * i / 17 + (c + 1) * j / 19))
                edited.append(z + g * shifted + (1j * error if (i, j) == (1, 0) else 0))
        yield name, dict(signal=signal, control=[gain, delta, -1, 0]), dict(
            filtered=filtered, spectrum=pairs(spectrum), product=pairs(edited),
        )


def complex_cases(dtype):
    # The two transforms read the same input. Neither depends on the other's result.
    for shift in (0, 4):
        z = [complex(((i + shift) * 5 % 13 - 6) / 8, (i * i % 7 - 2) / 4) for i in range(17)]

        def reference(sign, scale):
            return pairs(scale * sum(v * cmath.exp(sign * math.tau * 1j * j * k / 17)
                                     for j, v in enumerate(z)) for k in range(17))

        yield str(shift), dict(src=pairs(z)), dict(forward=reference(-1, 0.375), inverse=reference(1, 1 / 17))


def volume_cases(dtype):
    # Supply an independent Nyquist pair on the two opposite y frequencies.
    for bad in (False, True, False):
        signal, bins, external, result = [], [], [], []
        for b in range(2):
            amp = b + 1
            signal.extend([0] * 203 + [amp])
            for i, j, k in product(range(2), range(3), range(18)):
                bins.append(amp * cmath.exp(-math.tau * 1j * (i / 2 + 2 * j / 3 + 33 * k / 34)))
                z = 0j
                if i == 0 and j and k == 17:
                    z = amp * complex(1, 2 if j == 1 else -2)
                    if bad and b == 0 and j == 1:
                        z += 1
                external.append(z)
            for _, y, x in product(range(2), range(3), range(34)):
                wave = 2 * amp * (complex(1, 2) * cmath.exp(math.tau * 1j * y / 3)).real * (-1)**x
                result.append(math.nan if bad and b == 0 else wave / 204)
        yield "invalid" if bad else "valid", dict(signal=signal, external=pairs(external)), dict(
            spectrum=pairs(bins), filtered=result,
        )


CASES = dict(periodic=periodic_cases, complex17=complex_cases, volume=volume_cases)


def check(plan, label, inputs, expected, data, dtype):
    assert all(data[k] == values for k, values in inputs.items())
    limit = 5e-5 if dtype == "f32" else 2e-12
    errors = {}
    for key, ref in expected.items():
        assert len(data[key]) == len(ref)
        worst = 0.0
        for actual, target in zip(data[key], ref):
            if math.isnan(target):
                assert math.isnan(actual), (plan, label, key, actual)
            else:
                assert math.isfinite(actual), (plan, label, key, actual)
                worst = max(worst, abs(actual - target))
        errors[key] = worst
        assert worst <= limit, (plan, label, key, worst)
    if plan == "periodic":
        # Last odd bin is generally complex, even though it ends the stored half.
        if label == "wrap":
            assert abs(data["spectrum"][19]) > 0.1
        if label == "recover" and dtype == "f64":
            assert abs(data["filtered"][0] - 1 - 2**-33) < limit
    print("CHECK", plan, label, dtype, errors)
    return errors


def replay(runtime, module, name, dtype):
    plan = module.execution_plan(name)
    shapes = SHAPES[name]
    a = {k: runtime.ndarray(dtype, dims) for k, dims in shapes.items()}
    fmt = "d" if dtype == "f64" else "f"
    for k, dims in shapes.items():
        a[k].write(array(fmt, [42] * math.prod(dims)))
    before = {k: v.read() for k, v in a.items()}
    for bad in (
        dict(a, auxiliary=runtime.ndarray(dtype, (shapes["auxiliary"][0] - 1, 2))),
        dict(a, auxiliary=runtime.ndarray("f32" if dtype == "f64" else "f64", shapes["auxiliary"])),
        dict(a, workspace=a["auxiliary"]),
        dict(a, forward=a["src"]) if name == "complex17" else dict(a, auxiliary=runtime.ndarray(
            dtype, (2, shapes["auxiliary"][0])
        )),
    ):
        try:
            with plan.prepare(module, bad):
                pass
        except (AotError, RuntimeError, ValueError, TypeError):
            continue
        raise AssertionError("Accepted incompatible FFT binding")
    with plan.prepare(module, a) as call:
        assert before == {k: v.read() for k, v in a.items()}
        for label, inputs, expected in CASES[name](dtype):
            for k, values in inputs.items():
                a[k].write(array(fmt, values))
            with call.submit() as ticket:
                ticket.wait()
            data = {}
            for k in inputs.keys() | expected.keys():
                values = array(fmt)
                values.frombytes(a[k].read())
                data[k] = values.tolist()
            check(name, label, inputs, expected, data, dtype)
        assert call.info["launches"] == len(list(CASES[name](dtype)))
        assert call.info["dispatch_count"] == (3 if name == "periodic" else 2)
        print(runtime.arch, name, dtype, call.info)


def main(arch, path, dtype="f64", mode="periodic"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            for name in CASES if mode == "all" else [mode]:
                replay(runtime, module, name, dtype)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
