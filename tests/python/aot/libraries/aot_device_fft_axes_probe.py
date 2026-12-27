"""Check ordered-axis archives in a fresh process with just the Runtime and stdlib."""

from array import array
import cmath
from itertools import product
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


REAL = (2, 17, 18, 3)
WORK = (*REAL, 2)
HALF = (2, 17, 10, 3, 2)
REVERSE = (2, 9, 18, 3, 2)
COMPLEX = (3, 2, 2, 3, 2, 2)
SHAPES = {
    "periodic": dict(signal=REAL, filtered=REAL, spectrum=HALF, product=HALF, control=(2, 3, 2),
                     workspace=WORK, auxiliary=(6976, 2)),
    "reverse": dict(signal=REAL, filtered=REAL, spectrum=REVERSE, external=REVERSE, workspace=WORK, auxiliary=(6976, 2)),
    "spaced": dict.fromkeys(("src", "forward", "inverse", "alternate", "workspace"), COMPLEX),
}


def pairs(values):
    return [v for z in values for v in (z.real, z.imag)]


def wave(turns):
    return cmath.exp(1j * math.tau * turns)


def periodic_cases(dtype):
    edge = 1 + 2**-33 if dtype == "f64" else 1
    for name, y, x, gain, delta in (
        ("wrap", 16, 17, 2, 0), ("retune", 1, 2, -0.5, 0), ("bad", 0, 1, 1, 1), ("recover", 16, 17, edge, 0),
    ):
        signal, filtered = [0.0] * math.prod(REAL), [0.0] * math.prod(REAL)
        bins, edited = [0j] * (math.prod(HALF) // 2), [0j] * (math.prod(HALF) // 2)
        control = []
        for b, ch in product(range(2), range(3)):
            i = b * 3 + ch
            r, c = (y, x) if i == 0 else (i, 2 * i)
            amp, g = i + 1, (gain, -1, 0.25, 0.5, 1, -2)[i]
            error = delta if i == 0 else 0
            control.extend([g, error])
            at = (b * 306 + r * 18 + c) * 3 + ch
            signal[at] = filtered[at] = amp
            moved = (b * 306 + (r + 1) % 17 * 18 + (c + 1) % 18) * 3 + ch
            filtered[moved] += amp * g
            if error:
                for j in range(306):
                    filtered[(b * 306 + j) * 3 + ch] = math.nan
            for u, v in product(range(17), range(10)):
                k = ((b * 17 + u) * 10 + v) * 3 + ch
                bins[k] = amp * wave(-r * u / 17 - c * v / 18)
                shift = amp * g * wave(-(r + 1) * u / 17 - (c + 1) * v / 18)
                edited[k] = bins[k] + shift + (1j * error if (u, v) == (1, 9) else 0)
        yield name, dict(signal=signal, control=control), dict(
            filtered=filtered, spectrum=pairs(bins), product=pairs(edited),
        )


def reverse_cases(dtype):
    # Compress height. Its last stored frequency 8 can be complex. At height
    # frequency 0, pair opposite widths within the same (batch, channel).
    signal, spectrum, external, result = [], [], [], []
    for b, y, x, ch in product(range(2), range(17), range(18), range(3)):
        amp = (1 + 3 * b + ch) / 4
        signal.append(amp if (y, x) == (16, 17) else 0)
        if y < 9:
            spectrum.append(amp * wave(y / 17 + x / 18))
            z = {(8, 5): 1 + 2j, (0, 3): 1j, (0, 15): -1j}.get((y, x), 0j)
            external.append(amp * z)
        value = (1 + 2j) * wave(8 * y / 17 + 5 * x / 18) + 1j * wave(3 * x / 18)
        result.append(2 * amp * value.real / 306)
    yield "odd", dict(signal=signal, external=pairs(external)), dict(filtered=result, spectrum=pairs(spectrum))


def spaced_cases(dtype):
    dims = COMPLEX[:-1]
    indices = list(product(*(range(n) for n in dims)))
    for shift in (0, 3):
        z = {idx: complex(((i + shift) * 5 % 13 - 6) / 8, (i * i % 7 - 2) / 4) for i, idx in enumerate(indices)}

        def direct(axes, sign, scale):
            independent = set(range(len(dims))) - set(axes)
            for k in indices:
                yield scale * sum(
                    z[j] * wave(sign * sum(k[d] * j[d] / dims[d] for d in axes))
                    for j in indices if all(k[d] == j[d] for d in independent)
                )

        yield str(shift), dict(src=pairs(z.values())), dict(
            forward=pairs(direct((3, 0, 2), -1, 0.375)),
            inverse=pairs(direct((3, 0, 2), 1, 1 / 18)),
            alternate=pairs(direct((3, 0, 4), -1, 0.375)),
        )


CASES = dict(periodic=periodic_cases, reverse=reverse_cases, spaced=spaced_cases)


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
    if plan == "periodic" and label == "recover" and dtype == "f64":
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
    other = "f32" if dtype == "f64" else "f64"
    if name == "spaced":
        wrong = [dict(src=a["forward"]), dict(workspace=a["src"]),
                 dict(src=runtime.ndarray(dtype, (2, 3, 2, 3, 2, 2))), dict(src=runtime.ndarray(other, COMPLEX))]
    else:
        wrong = [dict(workspace=a["auxiliary"]), dict(auxiliary=runtime.ndarray(dtype, (6975, 2))),
                 dict(spectrum=runtime.ndarray(dtype, REVERSE if name == "periodic" else HALF)),
                 dict(spectrum=runtime.ndarray(other, shapes["spectrum"]))]
    for replacement in wrong:
        try:
            with plan.prepare(module, dict(a, **replacement)):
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
        assert call.info["dispatch_count"] == (2 if name == "reverse" else 3)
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
