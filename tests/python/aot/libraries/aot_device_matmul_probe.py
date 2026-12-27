"""Independent matrix references and standalone Runtime replay. Uses only the standard library and Runtime."""

from array import array
from itertools import product
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


SHAPES = {
    "gram": dict(j=(2, 3, 5), weight=(5, 5), tmp=(2, 3, 5), out=(2, 3, 3)),
    "dense": dict(a=(3, 3), b=(3, 3), out=(3, 3)),
    "shared": dict(a=(3, 2), b=(2, 4, 3), out=(2, 2, 4)),
}


def gram_cases(dtype):
    # Quantize inputs once. Carry the reference output independently of the device.
    fmt = "d" if dtype == "f64" else "f"
    j = array(fmt, (((7 * i + 1) % 19 - 9) / 7 for i in range(30))).tolist()
    v = [1, -1, 2, 0, 1]
    weight = [float(i == k) + v[i] * v[k] / 4 for i, k in product(range(5), repeat=2)]
    prior = [(i - 7) / 8 for i in range(18)]
    for label in ("initial", "edit", "reweight", "repeat"):
        changes = {}
        if label == "initial":
            changes = dict(out=prior, tmp=[math.nan] * 30)
        elif label == "edit":
            j = j.copy()
            j[0], j[12] = -1.25, 0.75
        elif label == "reweight":
            weight = weight.copy()
            weight[6] += 1.5
        tmp = [math.fsum(j[r * 5 + q] * weight[q * 5 + k] for q in range(5))
               for r, k in product(range(6), range(5))]
        out = []
        for p, i, k in product(range(2), range(3), range(3)):
            # Evaluate the quadratic form directly without using the computed tmp.
            gram = math.fsum(
                j[p * 15 + i * 5 + u] * weight[u * 5 + v_] * j[p * 15 + k * 5 + v_]
                for u, v_ in product(range(5), repeat=2)
            )
            out.append(gram + 0.5 * prior[len(out)])
        yield label, dict(j=j, weight=weight), changes, dict(tmp=tmp, out=out)
        prior = out


def dense_cases(dtype):
    # The first entry isolates the low bits of the two coefficients.
    eps = 2**-33 if dtype == "f64" else 0
    alpha, beta = -1.25 + eps, -0.375 + eps / 2
    a = [1, 2, -1, 0, 3, 0.25, 0, -0.5, 1]
    b = [1, -3, 0, 2, 1, -1, -1, 0, 1 + eps]
    prior = [2, 1, 0, -1, -2, 3, 1, 2, 3]
    for label in ("coeff", "accumulate"):
        out = [
            alpha * math.fsum(a[3 * q + i] * b[3 * q + k] for q in range(3)) + beta * prior[3 * i + k]
            for i, k in product(range(3), repeat=2)
        ]
        yield label, dict(a=a, b=b), dict(out=prior) if label == "coeff" else {}, dict(out=out)
        prior = out


def shared_cases(dtype):
    a = [1, 2, 3, -4, 5, -6]
    b = [(i - 5) / 8 for i in range(24)]
    out = [
        0.375 * math.fsum(a[2 * q + i] * b[p * 12 + k * 3 + q] for q in range(3))
        for p, i, k in product(range(2), range(2), range(4))
    ]
    yield "both_transposed", dict(a=a, b=b), dict(out=[math.nan] * 16), dict(out=out)


CASES = dict(gram=gram_cases, dense=dense_cases, shared=shared_cases)


def check(name, label, inputs, expected, data, dtype):
    assert all(data[k] == v for k, v in inputs.items())
    errors = {}
    for k, ref in expected.items():
        actual = data[k]
        assert len(actual) == len(ref) and all(math.isfinite(x) for x in actual)
        errors[k] = max(abs(x - y) for x, y in zip(actual, ref))
        assert errors[k] <= (1e-5 if dtype == "f32" else 1e-12), (name, label, dtype, errors)
    if label == "coeff" and dtype == "f64":
        assert abs(data["out"][0] - (-2 + 2**-32)) < 1e-12
    print("CHECK", name, label, dtype, errors)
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
    invalid = [dict(out=runtime.ndarray(other, shapes["out"]))]
    if name == "gram":
        invalid.extend([dict(tmp=a["j"]), dict(weight=runtime.ndarray(dtype, (1, 5, 5))),
                        dict(j=runtime.ndarray(dtype, (2, 5, 3)))])
    elif name == "dense":
        invalid.extend([dict(out=a["a"]), dict(out=a["b"])])
    else:
        invalid.extend([dict(a=runtime.ndarray(dtype, (2, 3))), dict(b=runtime.ndarray(dtype, (1, 4, 3)))])
    for replacement in invalid:
        try:
            with plan.prepare(module, dict(a, **replacement)):
                pass
        except (AotError, RuntimeError, ValueError, TypeError):
            continue
        raise AssertionError("Accepted incompatible matrix bindings")

    with plan.prepare(module, a) as call:
        assert before == {k: v.read() for k, v in a.items()}
        for label, inputs, changes, expected in CASES[name](dtype):
            for k, values in {**inputs, **changes}.items():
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
        assert call.info["dispatch_count"] == (2 if name == "gram" else 1)
        print(runtime.arch, name, dtype, call.info)


def main(arch, path, dtype="f64", mode="gram"):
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
