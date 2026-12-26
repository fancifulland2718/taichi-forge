"""Replay exp_log.tcm using only the Runtime and Python standard library."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import Runtime


EPS = 2.0**-33
EXPONENT = [-EPS, EPS, -0.25, 0.5, -500, 500, 0, 1]
VOLUME = [1 - EPS, 1 + EPS, 0.75, 1.5, 2.0**-500, 2.0**500, 1, 2]
OUTPUTS = ("factor", "strain", "weighted")


def inputs(step):
    return dict(exponent=EXPONENT[-step:] + EXPONENT[:-step], volume=VOLUME[step:] + VOLUME[:step])


def check(data, result):
    factor = [math.exp(x) for x in data["exponent"]]
    strain = [math.log(x) for x in data["volume"]]
    errors = {}
    for name, expected in zip(OUTPUTS, (factor, strain, [a * b for a, b in zip(factor, strain)])):
        actual = result[name]
        assert len(actual) == len(expected)
        assert all(math.isclose(x, y, rel_tol=1e-12, abs_tol=0) for x, y in zip(actual, expected)), (
            name, actual, expected
        )
        errors[name] = max(abs((x - y) / y) for x, y in zip(actual, expected) if y)
    return errors


def check_special(call, args, arch):
    limit = float.fromhex("0x1.62e42fefa39efp+9")
    xs = [limit, math.nextafter(limit, math.inf), -746, math.inf, -math.inf, math.nan, -0.0, -709.0]
    js = [0.0, -0.0, -1, math.inf, -math.inf, math.nan, 1.0, sys.float_info.min]
    if arch == "vulkan":
        js[-1] = float.fromhex("0x1p-1074")  # Smallest binary64 subnormal.
    args["exponent"].write(array("d", xs))
    args["volume"].write(array("d", js))
    call()
    factors = array("d", args["factor"].read())
    logs = array("d", args["strain"].read())
    assert math.isclose(factors[0], math.exp(limit), rel_tol=1e-12)
    assert list(factors[1:5]) == [math.inf, 0.0, math.inf, 0.0]
    assert math.isnan(factors[5]) and factors[6] == 1.0
    assert 0 <= factors[7] < sys.float_info.min  # Gradual underflow or device flush.
    assert logs[0] == logs[1] == -math.inf and logs[3] == math.inf
    assert all(math.isnan(logs[i]) for i in (2, 4, 5))
    power = -1074 if arch == "vulkan" else -1022
    assert logs[6] == 0 and math.isclose(logs[7], power * math.log(2), rel_tol=1e-12)
    print("boundary", factors[0], "exp(-709)", factors[7], "small log", logs[7])


def replay(runtime, module):
    plan = module.execution_plan("exp_log")

    def bind():
        args = {k: runtime.ndarray("f64", len(EXPONENT)) for k in (*inputs(0), *OUTPUTS)}
        for value in args.values():
            value.write(array("d", [42] * len(EXPONENT)))
        return args

    def upload(args, step):
        for name, values in inputs(step).items():
            args[name].write(array("d", values))

    def verify(args, step):
        result = {name: array("d", args[name].read()).tolist() for name in OUTPUTS}
        print("max relative", step, check(inputs(step), result))

    args, other = bind(), bind()
    upload(args, 0)
    upload(other, 3)
    initial = {k: v.read() for k, v in args.items()}
    with plan.prepare(module, args) as call, plan.prepare(module, other) as peer:
        assert initial == {k: v.read() for k, v in args.items()}
        for step in range(2):
            if step:
                upload(args, step)
            with call.submit() as ticket:
                if not step:
                    with peer.submit() as second:
                        second.wait()
                ticket.wait()
            verify(args, step)
        verify(other, 3)
        check_special(peer, other, runtime.arch)
        assert call.info["launches"] == 2 and call.info["dispatch_count"] == 2
        print(runtime.arch, call.info)


def main(arch, path):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            replay(runtime, module)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
