"""Check indexed tensor transfers with the standalone Runtime and standard library."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


FRAMES = ((3, 4), (4, 4), (4, 5), (0, 4), (5, 4), (3, 4))
INPUTS = dict(
    indices=[3, 0, 3, 4], mass=[2, 1, 3, 4],
    momentum=[6, 2, -4, -2, 1, 0, 3, -7, 9, -12, 4, 8],
    matrix=[1, 2, 3, 4, -1, 4, 2, 7, 0, -3, 5, 1, 2, 0, 7, 3],
)
FLOATS = ("mass", "momentum", "total_mass", "total_momentum", "velocity", "masses", "velocities")


def check_frame(counts, data):
    m, n = counts
    for name, values in INPUTS.items():
        assert data[name] == values, name
    assert data["request"] == list(counts)
    assert data["records"] == [min(m, 4), int(m > 4)] and data["targets"] == [n, 0]
    error = 1 if m > 4 else 2 if any(i >= n for i in INPUTS["indices"][:m]) else 0
    assert data["status"] == [error] and data["gather_status"] == [int(bool(error))]
    assert data["summed"] == ([0, 1] if error else [n, 0])
    assert data["sampled"] == ([0, 1] if error else [m, 0])
    assert data["report"] == [-1 if error else m]
    active = [] if error else INPUTS["indices"][:m]
    totals = {}
    for key, width in (("mass", 1), ("momentum", 3), ("matrix", 4)):
        values = totals[key] = [0]*(5*width)
        for j, slot in enumerate(active):
            for k in range(width):
                values[slot*width+k] += INPUTS[key][j*width+k]
        assert data["total_"+key] == values, key

    speed = []
    for i, mass in enumerate(totals["mass"]):
        speed.extend(v / mass if mass else 0 for v in totals["momentum"][3*i:3*i+3])

    def sample(values, width):
        return [values[i*width+k] for i in active for k in range(width)] + [0]*((4-len(active))*width)

    assert data["masses"] == sample(totals["mass"], 1)
    matrices = sample(totals["matrix"], 4)
    assert data["matrices"] == matrices
    assert data["result"] == [2*x-y for x, y in zip(matrices[::2], matrices[1::2])]
    for name, expected in (("velocity", speed), ("velocities", sample(speed, 3))):
        for actual, value in zip(data[name], expected, strict=True):
            assert math.isclose(actual, value, rel_tol=1e-6), (name, counts, actual, value)


def reject(plan, module, args, key, value, reason):
    bad = dict(args, **{key: value})

    def snapshot():
        return [a.read() for a in (*args.values(), value)]

    before = snapshot()
    try:
        with plan.prepare(module, bad):
            raise AssertionError(f"accepted invalid {key}")
    except AotError as exc:
        assert exc.code == -4 and key in str(exc) and reason in str(exc), str(exc)
        print("REJECT", exc)
    assert snapshot() == before


def transfer(runtime, module):
    plan = module.execution_plan("transfer")
    args = {}
    for name, size, axes in (
        ("records", 2, ()), ("targets", 2, ()), ("summed", 2, ()), ("sampled", 2, ()), ("request", 2, ()),
        ("indices", 4, ()), ("status", 1, ()), ("gather_status", 1, ()), ("report", 1, ()),
        ("mass", 4, ()), ("momentum", 4, (3,)), ("matrix", 4, (2, 2)),
        ("total_mass", 5, ()), ("total_momentum", 5, (3,)), ("total_matrix", 5, (2, 2)), ("velocity", 5, (3,)),
        ("masses", 4, ()), ("velocities", 4, (3,)), ("matrices", 4, (2, 2)), ("result", 4, (2,)),
    ):
        floating = name in FLOATS
        a = args[name] = runtime.ndarray("f32" if floating else "i32", size, element_shape=axes)
        a.write(array("f" if floating else "i", INPUTS.get(name, [42]*(size*math.prod(axes)))))
    with plan.prepare(module, args) as call:
        reject(plan, module, args, "matrix", runtime.ndarray("i32", 4, element_shape=(4,)), "element_shape")
        reject(plan, module, args, "velocity", runtime.ndarray("f32", 4, element_shape=(3,)), "exact_shape")
        reject(plan, module, args, "summed", args["records"], "disjoint")
        for counts in FRAMES:
            args["request"].write(array("i", counts))
            with call.submit() as ticket:
                ticket.wait()
            data = {k: array("f" if k in FLOATS else "i", a.read()).tolist() for k, a in args.items()}
            check_frame(counts, data)
            print("FRAME", counts, data["status"], data["gather_status"], data["report"], data["result"][:2])
        print("PLAN", runtime.arch, "transfer", call.info)


def select(runtime, module):
    plan = module.execution_plan("select")
    args = {k: runtime.ndarray("i32", n) for k, n in (("indices", 3), ("n", 2), ("m", 2), ("out", 2), ("status", 1))}
    for key in ("src", "dst"):
        args[key] = runtime.ndarray("i32", 3, element_shape=(2, 3))
    args["src"].write(array("i", range(18)))
    args["n"].write(array("i", [3, 0]))
    args["indices"].write(array("i", [2, 0, -1]))
    with plan.prepare(module, args) as call:
        reject(plan, module, args, "dst", args["src"], "disjoint")
        reject(plan, module, args, "dst", runtime.ndarray("i32", 3, element_shape=(3, 2)), "element_shape")
        for count in (2, 3, 2):
            args["m"].write(array("i", [count, 0]))
            call()
            valid = count == 2
            assert array("i", args["out"].read()).tolist() == ([2, 0] if valid else [0, 1])
            assert array("i", args["status"].read()).tolist() == [0 if valid else 2]
            expected = list(range(12, 18)) + list(range(6)) + [0]*6 if valid else [0]*18
            assert array("i", args["dst"].read()).tolist() == expected
        print("PLAN", runtime.arch, "select", call.info)


def wide_transfer(runtime, module):
    args = {k: runtime.ndarray("i32", n) for k, n in (
        ("records", 2), ("targets", 2), ("summed", 2), ("sampled", 2), ("indices", 3), ("scatter", 1), ("gather", 1),
    )}
    for prefix in ("src", "total", "dst"):
        args[prefix+"_v"] = runtime.ndarray("f64", 3, element_shape=(2,))
        args[prefix+"_m"] = runtime.ndarray("u64", 3, element_shape=(2, 2))
    args["records"].write(array("i", [3, 0]))
    args["targets"].write(array("i", [2, 0]))
    args["indices"].write(array("i", [1, 1, 1]))
    args["src_v"].write(array("d", [1, 2, 2**-33, -1, -1, 7]))
    args["src_m"].write(array("Q", [2**64-3, 2, 3, 4, 1, 0, 5, 4, 1, 9, 0, 2]))
    with module.prepare_execution("wide", args) as call:
        call()
        for name in ("scatter", "gather"):
            assert array("i", args[name].read()).tolist() == [0]
        for suffix, code, expected in (("_v", "d", [2**-33, 8]), ("_m", "Q", [2**64-1, 11, 8, 10])):
            zeros = [0]*len(expected)
            assert array(code, args["total"+suffix].read()).tolist() == zeros + expected + zeros
            assert array(code, args["dst"+suffix].read()).tolist() == expected*3
        print("PLAN", runtime.arch, "wide", call.info)


def main(arch, path, selected=None, wide=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        with runtime.load_module(path) as module:
            transfer(runtime, module)
        if selected:
            with runtime.load_module(selected) as module:
                select(runtime, module)
        if wide:
            with runtime.load_module(wide) as module:
                wide_transfer(runtime, module)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
