"""Consume the direction graph with the standalone Runtime and standard library."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import Runtime


EPS = 2.0**-33
GY = [3, -3, 3, -3, 1 + EPS, 1 - EPS, EPS, -EPS, 3 * 2.0**500, 3 * 2.0**-500, 2.0**-500, -1]
GX = [-4, 4, 4, -4, 1, 1, -1, -1, -4 * 2.0**500, -4 * 2.0**-500, 2.0**514, 2.0**-500]
RADIANS = [0, EPS, -EPS, 0.5, math.pi / 2 - EPS, math.pi / 2 + EPS, math.pi, -1, 2.0**40 + 0.125, -2.0**60, 2, -3]
OUTPUTS = ("theta", "sine", "cosine", "coefficient", "derivative")


def inputs(step):
    def rotate(values):
        return values[-step:] + values[:-step]

    return dict(gy=rotate(GY), gx=rotate(GX), radians=rotate(RADIANS), alpha=[step * 0.125] * len(GY))


def check(data, result):
    theta = [math.atan2(y, x) for y, x in zip(data["gy"], data["gx"])]
    phi = [4 * (t - a) for t, a in zip(theta, data["alpha"])]
    expected = dict(
        theta=theta,
        sine=[math.sin(a) for a in data["radians"]],
        cosine=[math.cos(a) for a in data["radians"]],
        coefficient=[1 + math.cos(a) / 8 for a in phi],
        derivative=[-math.sin(a) / 2 for a in phi],
    )
    errors = {}
    for name, reference in expected.items():
        actual = result[name]
        assert len(actual) == len(reference)
        for x, y in zip(actual, reference):
            assert abs(x - y) <= 1e-12, (name, x, y)
            if name in ("theta", "sine", "cosine") and 0 < abs(y) < 1e-8:
                assert math.isclose(x, y, rel_tol=1e-12, abs_tol=0), (name, x, y)
        errors[name] = max(abs(x - y) for x, y in zip(actual, reference))
    if data["alpha"][0] == 0:
        t = result["theta"]
        assert t[6] > 0 > t[7] and math.isclose(t[4] - t[5], EPS, rel_tol=5e-6)
        assert math.isclose(result["coefficient"][0], 0.8946, abs_tol=1e-12, rel_tol=0)
        assert math.isclose(result["derivative"][0], 0.2688, abs_tol=1e-12, rel_tol=0)
    return errors


def upload(args, data):
    for name, values in data.items():
        args[name].write(array("d", values))


def read(args, name):
    return array("d", args[name].read()).tolist()


def check_special(call, args, arch):
    inf, nan = math.inf, math.nan
    tiny = float.fromhex("0x1p-1074") if arch == "vulkan" else sys.float_info.min
    y = [0.0, -0.0, 0.0, -0.0, 1, -1, inf, -inf, inf, nan, 1, tiny]
    x = [0.0, 0.0, -0.0, -0.0, 0, 0, -inf, inf, 1, 1, nan, tiny]
    a = [0.0, -0.0, inf, -inf, nan, -1.0, 1e100, -1e300, sys.float_info.max, -math.pi, 0.25, tiny]
    upload(args, dict(gy=y, gx=x, radians=a))
    call()
    angles, sine, cosine = (read(args, k) for k in OUTPUTS[:3])
    for actual, gy, gx in zip(angles, y, x):
        reference = math.atan2(gy, gx)
        if math.isnan(reference):
            assert math.isnan(actual)
        else:
            assert abs(actual - reference) <= 1e-12, (actual, gy, gx)
            if reference == 0:
                assert actual == 0
            assert math.copysign(1, actual) == math.copysign(1, reference)
    for v, s, c in zip(a, sine, cosine):
        if math.isfinite(v):
            assert abs(s - math.sin(v)) <= 1e-12 and abs(c - math.cos(v)) <= 1e-12, (v, s, c)
        else:
            assert math.isnan(s) and math.isnan(c)
    assert sine[1] == 0 and math.copysign(1, sine[1]) == -1 and cosine[1] == 1
    print("axes", angles, "max finite radians", sine[8], cosine[8])


def replay(runtime, module):
    plan = module.execution_plan("direction")

    def bind():
        args = {k: runtime.ndarray("f64", len(GY)) for k in (*inputs(0), *OUTPUTS)}
        for value in args.values():
            value.write(array("d", [42] * len(GY)))
        return args

    def verify(args, step):
        result = {name: read(args, name) for name in OUTPUTS}
        print("max absolute", step, check(inputs(step), result))

    args, other = bind(), bind()
    upload(args, inputs(0))
    upload(other, inputs(3))
    initial = {k: v.read() for k, v in args.items()}
    with plan.prepare(module, args) as call, plan.prepare(module, other) as peer:
        assert initial == {k: v.read() for k, v in args.items()}
        for step in range(2):
            if step:
                upload(args, inputs(step))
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
