"""Replay weighted least squares on coalesced and raw rows without the compiler or NumPy."""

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
        assert abs(value - ref) <= 1e-5 + 1e-5 * abs(ref), (actual, expected)


def check_frame(name, data):
    code = {"limited": 1, "bad_column": 2, "numerical": 3, "overflow": 4}.get(name, 0)
    assert data["merge_status"] == [int(name == "overflow")]
    assert data["status"] == [code]
    assert data["fit_status"] == [5 if code else 0]
    assert 0 <= data["iterations"][0] <= data["limit"][0]
    disabled = [2, 0, 0.5, 0]
    if code:
        near(data["saved"], disabled)
        assert data["fitted"] == data["residual"] == [0] * 3
    else:
        expected = {
            "full": [-2, 1, 0, 1],
            "changed": [2, -2, 0.5, 0],
            "disabled": disabled,
            "recover": [-2, 1, 0, 1],
            "empty": [0] * 4,
        }
        near(data["x"], expected[name])
        assert data["saved"] == data["x"]
        if name == "empty":
            assert data["iterations"] == [0]
        if name == "full":
            assert data["residual"][1] == -5.25
    if code >= 2:
        assert data["x"] == data["gradient"] == [0] * 4
        return

    # Recompute in host double precision from the original unmerged rows.
    x = data["x"]
    g = x.copy()
    residuals = []
    for r, target in enumerate(data["b"]):
        entries = range(data["raw_offsets"][r], data["raw_offsets"][r + 1])
        residual = sum(data["raw_values"][i] * x[data["raw_columns"][i]] for i in entries) - target
        residuals.append(residual)
        for i in entries:
            g[data["raw_columns"][i]] += data["weights"][r] * residual * data["raw_values"][i]
    near(data["gradient"], g)
    if code == 1:
        assert data["iterations"] == data["limit"] == [1]
        assert max(map(abs, g)) > 1
    else:
        near(data["residual"], residuals)
        assert max(map(abs, g)) <= 1e-5
        assert max(map(abs, data["gradient"])) <= 1e-5


def _frames():
    rows = [0, 3, 3, 7]
    cols = [2, 0, 2, 3, 1, 2, 2]
    values = [0.25, -1, 0.75, 1, 1, -0.5, -1.5]
    first = ([7, 0], rows, cols, values)
    next_cols = [1, 2, 0, 2, -1, -1, -1]
    changed = ([4, 0], [0, 1, 4, 4], next_cols, [-0.5, 1.5, 2, -1, 0, 0, 0])
    target, weights, disabled = [3, 5.25, 3], [2, 1, 1], [0, 1, 1]
    return (
        ("full", *first, target, weights, 16),
        ("changed", *changed, target, weights, 16),
        ("disabled", *changed, target, disabled, 16),
        ("limited", *changed, target, weights, 1),
        ("bad_column", changed[0], changed[1], [-1] + next_cols[1:], changed[3], target, disabled, 16),
        ("overflow", [7, 1], rows, cols, values, target, weights, 16),
        ("numerical", *first, [1e25, 5.25, 3], weights, 16),
        ("recover", *first, target, weights, 16),
        ("empty", [0, 0], [0] * 4, cols, values, target, weights, 16),
    )


def _lengths():
    return dict(
        raw_offsets=4,
        raw_columns=7,
        raw_values=7,
        offsets=4,
        columns=5,
        values=5,
        counts=5,
        inverse=7,
        merge_status=1,
        b=3,
        weights=3,
        x=4,
        gradient=4,
        direction=4,
        limit=1,
        status=1,
        iterations=1,
        fitted=3,
        residual=3,
        fit_status=1,
        saved=4,
    )


def _corrections(runtime, module):
    plan = module.execution_plan("corrections")
    floats = {"raw_values", "values", "b", "weights", "x", "gradient", "direction", "fitted", "residual", "saved"}
    args = {
        name: runtime.ndarray("f32" if name in floats else "i32", n)
        for name, n in dict(_lengths(), input_state=2, nnz_state=2).items()
    }
    _write(args["saved"], [0] * 4)
    _reject(plan, module, dict(args, status=args["iterations"]))
    _reject(plan, module, dict(args, gradient=args["x"]))
    _reject(plan, module, dict(args, weights=args["b"]))
    _reject(plan, module, dict(args, limit=args["status"]))
    _reject(plan, module, dict(args, direction=runtime.ndarray("f32", 3)))
    _reject(plan, module, dict(args, b=runtime.ndarray("i32", 3)))
    with plan.prepare(module, args) as call:
        print("EXECUTION", "corrections", call.info["execution_kind"])
        for name, state, rows, cols, values, b, weights, limit in _frames():
            inputs = dict(
                input_state=state,
                raw_offsets=rows,
                raw_columns=cols,
                raw_values=values,
                b=b,
                weights=weights,
                limit=[limit],
            )
            for key, items in inputs.items():
                _write(args[key], items)
            with call.submit() as ticket:
                ticket.wait()
            data = {k: _read(buf) for k, buf in args.items()}
            for key, items in inputs.items():
                assert data[key] == list(array.array("f" if key in floats else "i", items))
            check_frame(name, data)
            print(
                "READ",
                name,
                data["status"],
                data["iterations"],
                data["x"],
                data["gradient"],
                data["residual"],
                data["saved"],
            )


def _direct(runtime, module):
    # A rank-deficient 3x2 problem with two conflicting rows and cancellation
    # in the last row. The first coordinate has curvature 4 + 2 + mu = 8.
    plan = module.execution_plan("direct")
    floats = {"values", "b", "weights", "x", "gradient", "direction"}
    args = {
        key: runtime.ndarray("f32" if key in floats else "i32", n)
        for key, n in dict(
            row_offsets=4,
            column_indices=5,
            values=5,
            b=3,
            weights=3,
            x=2,
            gradient=2,
            direction=2,
            state=2,
            limit=1,
            status=1,
            iterations=1,
        ).items()
    }
    _reject(plan, module, dict(args, x=args["direction"]))
    _write(args["column_indices"], [0] * 5)
    _write(args["values"], [1, 1, 1, 2, -2])
    _write(args["weights"], [1, 2, 1])
    _write(args["state"], [5, 0])
    rows = [0, 2, 3, 5]
    with plan.prepare(module, args) as call:
        print("EXECUTION", "direct", call.info["execution_kind"])
        for b, offsets, budget, code, x, grad in (
            ([2, -1, 7], rows, 1, 0, 0.25, 0),
            ([3, 1, 2], rows, 0, 1, 0, -8),
            ([3, 1, 2], [0, 3, 2, 5], 4, 2, 0, 0),
            ([3, 1, 2], rows, 1, 0, 1, 0),
        ):
            _write(args["row_offsets"], offsets)
            _write(args["b"], b)
            _write(args["limit"], [budget])
            call()
            assert _read(args["status"]) == [code]
            near(_read(args["x"]), [x, 0])
            near(_read(args["gradient"]), [grad, 0])
            assert _read(args["iterations"]) == [int(code == 0)]
            print("READ", "direct", code, _read(args["x"]), _read(args["gradient"]))


def main(arch, archive, direct=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        with runtime.load_module(archive) as module:
            _corrections(runtime, module)
        if direct:
            with runtime.load_module(direct) as module:
                _direct(runtime, module)
    assert "taichi_forge" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
