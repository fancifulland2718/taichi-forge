"""Check channel limits and raw sparse solves without the compiler or NumPy."""

import array
import os
import sys

from taichi_forge_runtime.aot import Runtime


def _write(buffer, items):
    buffer.write(array.array("i" if buffer.dtype == "i32" else "f", items))


def _read(buffer):
    host = array.array("i" if buffer.dtype == "i32" else "f")
    host.frombytes(buffer.read())
    return list(host)


def _reject(plan, module, args):
    try:
        with plan.prepare(module, args):
            pass
    except (ValueError, RuntimeError):
        return
    raise AssertionError("Accepted invalid CSR bindings")


def near(actual, expected):
    assert len(actual) == len(expected)
    for value, ref in zip(actual, expected):
        assert abs(value - ref) <= 2e-6 + 1e-6 * abs(ref), (actual, expected)


def check_frame(name, data):
    code = {"clipped": 1, "limited": 1, "invalid": 2, "overflow": 4}.get(name, 0)
    assert data["status"] == [code] and data["fit_status"] == [5 if code else 0]
    assert 0 <= data["iterations"][0] <= data["limit"][0]
    if code:
        near(data["saved"], [1, 1] if name == "clipped" else [0, 1.5])
        assert data["fitted"] == [0] and data["objective"] == [-1]
    if code >= 2:
        assert data["x"] == data["gradient"] == [0, 0]
        assert data["error"] == [-1]
        return

    expected = {
        "free": [1, 1],
        "clipped": [0.5, 1],
        "tight": [0.5, 1.25],
        "locked": [0, 1.5],
        "limited": [0.5, 1.5],
        "released": [1, 1],
        "fixed": [1.25, 0.875],
        "changed": [0, 2],
        "empty": [1, -0.25],
    }
    x = data["x"]
    near(x, expected[name])
    row = [0.0, 0.0]
    for i in range(data["state"][0]):
        row[data["columns"][i]] += data["values"][i]
    fit = sum(a * v for a, v in zip(row, x))
    residual = fit - data["b"][0]
    weight = data["weights"][0]
    objective = weight * residual**2 + sum(v**2 for v in x)
    g = [v + weight * a * residual for v, a in zip(x, row)]
    near(data["gradient"], g)
    violation = 0.0
    for lo, v, hi, grad in zip(data["lower"], x, data["upper"], g):
        assert lo <= v <= hi
        if v < hi:
            violation = max(violation, -grad)
        if v > lo:
            violation = max(violation, grad)
    near(data["error"], [violation])
    if code == 1:
        assert data["iterations"] == data["limit"]
        assert violation > 0.49
        if name == "clipped":
            near(g, [-1, -0.5])
            near([objective], [3.5])
    else:
        assert 0 <= data["error"][0] <= 1e-6 and violation <= 2e-6
        assert data["saved"] == x
        near(data["fitted"], [fit])
        near(data["objective"], [objective])
        if name == "tight":
            near(g, [-0.75, 0])
            near([objective], [3.375])


def _frames():
    free = [0, 0], [2, 2]
    tight = [0, 0], [0.5, 2]
    locked = [0, 0], [0, 2]
    row = [2, 0], [0, 2], [0, 1, -1], [1, 1, 0], [3], [1]
    return (
        ("free", *row, *free, 64),
        ("clipped", *row, *tight, 0),
        ("tight", *row, *tight, 64),
        ("locked", *row, *locked, 64),
        ("limited", *row, *free, 1),
        ("invalid", *row, [1, 0], [0.5, 2], 64),
        ("overflow", [3, 1], *row[1:], *free, 64),
        ("released", *row, *free, 64),
        ("fixed", *row, [1.25, 0], [1.25, 2], 64),
        ("changed", [3, 0], [0, 3], [1, 1, 1], [0.25, 0.25, 0.5], [6], [0.5], *free, 64),
        ("empty", [0, 0], [0, 0], *row[2:], [1, -2], [2, -0.25], 64),
    )


def _lengths():
    return dict(
        offsets=2,
        columns=3,
        values=3,
        b=1,
        weights=1,
        lower=2,
        upper=2,
        x=2,
        gradient=2,
        scale=2,
        limit=1,
        status=1,
        iterations=1,
        error=1,
        fitted=1,
        fit_status=1,
        objective=1,
        saved=2,
    )


def _channels(runtime, module):
    plan = module.execution_plan("channels")
    ints = {"offsets", "columns", "limit", "status", "iterations", "fit_status", "state"}
    args = {name: runtime.ndarray("i32" if name in ints else "f32", n) for name, n in dict(_lengths(), state=2).items()}
    _write(args["saved"], [0, 0])
    _reject(plan, module, dict(args, lower=args["upper"]))
    _reject(plan, module, dict(args, saved=args["x"]))
    _reject(plan, module, dict(args, error=args["b"]))
    _reject(plan, module, dict(args, status=args["iterations"]))
    _reject(plan, module, dict(args, gradient=args["scale"]))
    _reject(plan, module, dict(args, upper=runtime.ndarray("f32", 3)))
    _reject(plan, module, dict(args, lower=runtime.ndarray("i32", 2)))
    with plan.prepare(module, args) as call:
        print("EXECUTION", "channels", call.info["execution_kind"])
        for name, state, rows, cols, values, b, weights, lower, upper, limit in _frames():
            inputs = dict(
                state=state,
                offsets=rows,
                columns=cols,
                values=values,
                b=b,
                weights=weights,
                lower=lower,
                upper=upper,
                limit=[limit],
            )
            for key, items in inputs.items():
                _write(args[key], items)
            with call.submit() as ticket:
                ticket.wait()
            data = {k: _read(buf) for k, buf in args.items()}
            for key, items in inputs.items():
                assert data[key] == items
            check_frame(name, data)
            print(
                "READ",
                name,
                data["status"],
                data["iterations"],
                data["x"],
                data["gradient"],
                data["error"],
                data["fitted"],
                data["objective"],
                data["saved"],
            )


def _direct(runtime, module):
    # No initial vector. Repeated entries in the third row cancel.
    plan = module.execution_plan("direct")
    ints = {"row_offsets", "column_indices", "state", "limit", "status", "iterations"}
    args = {
        key: runtime.ndarray("i32" if key in ints else "f32", n)
        for key, n in dict(
            row_offsets=4,
            column_indices=5,
            values=5,
            b=3,
            weights=3,
            lower=2,
            upper=2,
            x=2,
            gradient=2,
            scale=2,
            state=2,
            limit=1,
            status=1,
            iterations=1,
            error=1,
        ).items()
    }
    _reject(plan, module, dict(args, x=args["lower"]))
    _reject(plan, module, dict(args, upper=args["scale"]))
    _write(args["row_offsets"], [0, 2, 3, 5])
    _write(args["column_indices"], [0] * 5)
    _write(args["values"], [1, 1, 1, 2, -2])
    _write(args["weights"], [1, 2, 1])
    _write(args["b"], [2, -1, 7])
    _write(args["lower"], [-1, 0.75])
    _write(args["state"], [5, 0])
    _write(args["limit"], [64])
    with plan.prepare(module, args) as call:
        print("EXECUTION", "direct", call.info["execution_kind"])
        for upper, code in ((0.125, 0), (float("inf"), 2), (-2, 2), (0.125, 0)):
            _write(args["upper"], [upper, 0.75])
            call()
            assert _read(args["status"]) == [code]
            near(_read(args["x"]), [0, 0] if code else [0.125, 0.75])
            near(_read(args["gradient"]), [0, 0] if code else [-1, 1.5])
            assert _read(args["error"]) == ([-1] if code else [0])
            print("READ", "direct", code, _read(args["x"]), _read(args["gradient"]))


def main(arch, archive, direct=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        with runtime.load_module(archive) as module:
            _channels(runtime, module)
        if direct:
            with runtime.load_module(direct) as module:
                _direct(runtime, module)
    assert "taichi_forge" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
