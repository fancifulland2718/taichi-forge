"""Replay device scatter sums and velocity sampling with only the Runtime."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


FRAMES = ((3, 4), (4, 4), (4, 5), (1, 4), (0, 4), (0, 0), (1, 0), (5, 4), (3, 4))


def check_frame(counts, data):
    m, n = counts
    indices, mass, momentum = [3, 0, 3, 4], [2, 1, 3, 4], [6, -2, 3, -12]
    assert data["indices"] == indices and data["mass"] == mass and data["momentum"] == momentum
    assert data["records"] == [min(4, m), int(m > 4)] and data["targets"] == [n, 0]
    error = 1 if m > 4 else 2 if any(i >= n for i in indices[:m]) else 0
    assert data["status"] == [error] and data["gather_status"] == [int(bool(error))]
    assert data["summed"] == ([0, 1] if error else [n, 0])
    assert data["sampled"] == ([0, 1] if error else [m, 0])
    totals, momenta = [0] * 7, [0] * 7
    if not error:
        for j in range(m):
            totals[indices[j]] += mass[j]
            momenta[indices[j]] += momentum[j]
    assert data["total_mass"] == totals and data["total_momentum"] == momenta
    velocity = [p / w if w else 0 for p, w in zip(momenta, totals)]
    samples = [velocity[i] if j < m else 0 for j, i in enumerate(indices)]
    for key, expected in (("velocity", velocity), ("samples", samples)):
        assert len(data[key]) == len(expected)
        for actual, value in zip(data[key], expected):
            assert math.isclose(actual, value, rel_tol=1e-6, abs_tol=0.0), (key, counts, actual, value)


def reject(operation):
    try:
        operation()
    except (AotError, RuntimeError, TypeError, ValueError):
        return
    raise AssertionError("Invalid scatter sum binding was accepted")


def bindings(runtime):
    args = {key: runtime.ndarray("i32", size) for key, size in (
        ("records", 2), ("targets", 2), ("summed", 2), ("sampled", 2), ("request", 2),
        ("indices", 4), ("status", 1), ("gather_status", 1),
    )}
    args.update({key: runtime.ndarray("f32", size) for key, size in (
        ("mass", 4), ("momentum", 4), ("total_mass", 7), ("total_momentum", 7), ("velocity", 7), ("samples", 4),
    )})
    return args


def results(args):
    floats = ("mass", "momentum", "total_mass", "total_momentum", "velocity", "samples")
    return {k: array("f" if k in floats else "i", buf.read()).tolist() for k, buf in args.items() if k != "request"}


def transfer(runtime, module):
    plan = module.execution_plan("transfer")
    args, other = bindings(runtime), bindings(runtime)
    args["total_mass"].write(array("f", [42] * 7))
    for bad in (
        dict(total_momentum=args["total_mass"]), dict(mass=args["momentum"]),
        dict(summed=args["records"]), dict(summed=args["targets"]), dict(records=args["targets"]),
        dict(request=runtime.ndarray("i32", 1)),
        dict(total_mass=runtime.ndarray("f32", 6)), dict(indices=runtime.ndarray("i32", 3)),
        dict(status=runtime.ndarray("i32", 2)), dict(momentum=runtime.ndarray("i32", 4)),
    ):
        reject(lambda: plan.prepare(module, dict(args, **bad)))
    assert array("f", args["total_mass"].read()).tolist() == [42] * 7
    other["request"].write(array("i", [4, 5]))
    with plan.prepare(module, args) as call, plan.prepare(module, other) as peer:
        for counts in FRAMES:
            args["request"].write(array("i", counts))
            with call.submit() as ticket:
                if counts == (4, 4):
                    with peer.submit() as second:
                        second.wait()
                ticket.wait()
            data = results(args)
            check_frame(counts, data)
            print(counts, data["status"], data["summed"], data["total_mass"], data["total_momentum"], data["samples"])
        assert call.info["launches"] == len(FRAMES)
        print(runtime.arch, "transfer", call.info)
        check_frame((4, 5), results(other))
        args["total_mass"].close()
        reject(call.submit)
        other["request"].write(array("i", [1, 4]))
        peer.submit().close()
        peer.close()
        runtime.wait()
        check_frame((1, 4), results(other))


def direct(runtime, module, wide):
    args = {key: runtime.ndarray("i32", size) for key, size in (
        ("m", 2), ("n", 2), ("summed", 2), ("indices", 4), ("status", 1),
    )}
    kinds = (("u64", "Q"), ("f64", "d")) if wide else (("i32", "i"), ("f32", "f"))
    values = ([2**64 - 4, 1, 1, 1], [1, 2**-33, -1, 0]) if wide else ([2, 1, -3, 7], [0.5, 1, -3, 4])
    for j, (dtype, code) in enumerate(kinds):
        args[f"src{j}"] = runtime.ndarray(dtype, 4)
        args[f"src{j}"].write(array(code, values[j]))
        args[f"dst{j}"] = runtime.ndarray(dtype, 3)
    with module.prepare_execution("direct", args) as call:
        for m, n, table, error in (
            ([4, 0], [1, 0], [0] * 4, 0), ([3, 0], [2, 0], [1, 0, 1, -1], 0),
            ([4, 0], [2, 0], [1, 0, 1, -1], 2), ([0, 0], [2, 1], [0] * 4, 1),
            ([1, 0], [4, 0], [0] * 4, 1), ([-1, 0], [2, 0], [0] * 4, 1),
            ([1, 0], [1, 0], [0] * 4, 0),
        ):
            for key, value in (("m", m), ("n", n), ("indices", table)):
                args[key].write(array("i", value))
            inputs = ("src0", "src1", "m", "n", "indices")
            before = [args[k].read() for k in inputs]
            call()
            assert before == [args[k].read() for k in inputs]
            assert array("i", args["status"].read()).tolist() == [error]
            assert array("i", args["summed"].read()).tolist() == ([0, 1] if error else [n[0], 0])
            for j, (_, code) in enumerate(kinds):
                total = [0] * 3
                if not error:
                    for k in range(m[0]):
                        total[table[k]] += values[j][k]
                assert array(code, args[f"dst{j}"].read()).tolist() == total
        print(runtime.arch, "wide" if wide else "direct", call.info)


def main(arch, archive, direct_path=None, wide_path=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        with runtime.load_module(archive) as module:
            transfer(runtime, module)
        for path, wide in ((direct_path, False), (wide_path, True)):
            if path:
                with runtime.load_module(path) as module:
                    direct(runtime, module, wide)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
