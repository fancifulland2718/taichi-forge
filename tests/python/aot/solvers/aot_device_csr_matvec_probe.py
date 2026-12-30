"""Replay mutable sparse rows and a standalone transpose without the compiler or NumPy."""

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


def check_frame(name, data):
    assert name in ("full", "changed", "bad_column", "overflow", "bad_vector", "recover", "empty")
    error = {"bad_column": 3, "overflow": 1, "bad_vector": 4}.get(name, 0)
    assert data["merge_status"] == [int(name == "overflow")]
    assert data["forward_status"] == [error]
    assert data["transpose_status"] == [5 if error else 0]
    y, z = [3, 0, 2], [-3, 2, -1, 2]
    changed = [8, 0.5, 2, 0]
    if name in ("empty", "overflow"):
        assert data["nnz_state"] == [0, int(name == "overflow")]
        assert data["offsets"] == [0] * 4
    elif name == "changed":
        assert data["nnz_state"] == [3, 0]
        assert data["offsets"] == [0, 1, 3, 3]
        assert data["columns"][:3] == [1, 2, 0]
        assert data["values"][:3] == [-0.5, 0.5, 2]
        y, z = [-1, 4, 0], changed
    else:
        assert data["nnz_state"] == [5, 0]
        assert data["offsets"] == [0, 2, 2, 5]
        assert data["columns"] == [2, 0, 3, -1 if name == "bad_column" else 1, 2]
        assert data["values"] == [1, -1, 1, 1, -2]
    if error or name == "empty":
        y, z = [0] * 3, [0] * 4
    assert data["y"] == y and data["z"] == z
    assert data["saved"] == (changed if error else z)
    if error:
        assert data["dots"] == [0, 0]
    else:
        expected = {"changed": 17, "empty": 0}.get(name, 13)
        assert data["dots"] == [expected, expected]
        assert sum(v * t for v, t in zip(data["v"], data["z"])) == sum(t * t for t in data["y"]) == expected


def _frames():
    v = [1, 2, 4, 8]
    rows = [0, 3, 3, 7]
    cols = [2, 0, 2, 3, 1, 2, 2]
    coeffs = [0.25, -1, 0.75, 1, 1, -0.5, -1.5]
    full = ([7, 0], rows, cols, coeffs, v)
    return (
        ("full", *full),
        ("changed", [4, 0], [0, 1, 4, 4], [1, 2, 0, 2, -1, -1, -1], [-0.5, 1.5, 2, -1, 0, 0, 0], v),
        ("bad_column", [7, 0], rows, [2, 0, 2, 3, -1, 2, 2], coeffs, v),
        ("overflow", [7, 1], rows, cols, coeffs, v),
        ("bad_vector", [7, 0], rows, cols, coeffs, [1, 2, 4, float("inf")]),
        ("recover", *full),
        ("empty", [0, 0], [0] * 4, cols, coeffs, v),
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
        v=4,
        y=3,
        z=4,
        forward_status=1,
        transpose_status=1,
        saved=4,
        dots=2,
    )


def _products(runtime, module):
    plan = module.execution_plan("products")
    floats = {"raw_values", "values", "v", "y", "z", "saved", "dots"}
    args = {
        name: runtime.ndarray("f32" if name in floats else "i32", n)
        for name, n in dict(_lengths(), input_state=2, nnz_state=2).items()
    }
    _write(args["saved"], [0] * 4)
    _reject(plan, module, dict(args, transpose_status=args["forward_status"]))
    _reject(plan, module, dict(args, columns=runtime.ndarray("i32", 4)))
    _reject(plan, module, dict(args, y=runtime.ndarray("f32", 4)))
    _reject(plan, module, dict(args, v=runtime.ndarray("i32", 4)))
    with plan.prepare(module, args) as call:
        print("EXECUTION", "products", call.info["execution_kind"])
        for name, state, rows, cols, values, v in _frames():
            inputs = dict(input_state=state, raw_offsets=rows, raw_columns=cols, raw_values=values, v=v)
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
                data["forward_status"],
                data["transpose_status"],
                data["y"],
                data["z"],
                data["dots"],
                data["saved"],
            )


def _transpose(runtime, module):
    plan = module.execution_plan("transpose")
    args = {
        key: runtime.ndarray("i32" if key in ("row_offsets", "column_indices", "state", "status") else "f32", n)
        for key, n in dict(row_offsets=3, column_indices=5, values=5, x=2, out=3, state=2, status=1).items()
    }
    _reject(plan, module, dict(args, column_indices=runtime.ndarray("u32", 5)))
    _write(args["values"], [1, 2, 3, -2, 1])
    _write(args["x"], [3, 5])
    rows, columns = [0, 3, 5], [2, 0, 2, 2, 0]
    valid = ([5, 0], rows, columns, 0)
    with plan.prepare(module, args) as call:
        print("EXECUTION", "transpose", call.info["execution_kind"])
        for state, offsets, indices, error in (
            valid,
            ([6, 0], rows, columns, 1),
            ([5, 1], rows, columns, 1),
            ([5, 0], [0, 6, 5], columns, 2),
            ([5, 0], rows, columns[:-1] + [-1], 3),
            ([5, 0], rows, columns[:-1] + [3], 3),
            valid,
        ):
            _write(args["state"], state)
            _write(args["row_offsets"], offsets)
            _write(args["column_indices"], indices)
            call()
            assert _read(args["status"]) == [error]
            assert _read(args["out"]) == ([0] * 3 if error else [11, 0, 2])
        print("READ", "transpose", _read(args["out"]))


# Use enough storage for the CPU team and an incomplete final GPU block.
ROWS, CAPACITY = 4097, 524289
FORWARD = {
    "row_offsets": ("i32", ROWS + 1), "column_indices": ("i32", CAPACITY),
    "values": ("f32", CAPACITY), "x": ("f32", 3), "out": ("f32", ROWS),
    "state": ("i32", 2), "status": ("i32", 1), "upstream_status": ("i32", 1),
}


def exercise_forward(write, execute, read):
    # Repeated columns and cancellation distinguish an ordered f32 fold.
    size = 4 * ROWS
    offsets = array.array("i", range(0, size + 1, 4))
    columns = array.array("i", [1, 2, 1, 0]) * ROWS + array.array("i", [-1]) * (CAPACITY - size)
    values = array.array("f", [2**24, 1, -(2**24), 3]) * ROWS + array.array("f", [float("nan")]) * (CAPACITY - size)
    write("x", array.array("f", [2, 1, 1]))
    broken = offsets[:]
    broken[ROWS // 2] = 2**31 - 1
    for error in (0, 3, 2, 1, 5, 4, 0):
        # A bad value competes with a bad column, partition, length and producer.
        values[size - 1] = float("inf") if error else 3
        columns[size - 1] = -1 if error in (1, 2, 3, 5) else 0
        write("upstream_status", array.array("i", [int(error == 5)]))
        write("state", array.array("i", [CAPACITY + 1 if error in (1, 5) else size, 0]))
        write("row_offsets", broken if error in (1, 2, 5) else offsets)
        write("column_indices", columns)
        write("values", values)
        write("out", array.array("f", [19]) * ROWS)
        execute()
        assert read("status") == [error]
        assert read("out") == [0 if error else 6] * ROWS

    # Reuse all bindings with a shorter prefix and trailing empty rows.
    offsets[-2:] = array.array("i", [size - 8] * 2)
    write("row_offsets", offsets)
    write("state", array.array("i", [size - 8, 0]))
    execute()
    assert read("status") == [0]
    assert read("out") == [6] * (ROWS - 2) + [0, 0]


def _forward(runtime, module):
    args = {key: runtime.ndarray(dtype, n) for key, (dtype, n) in FORWARD.items()}
    with module.prepare_execution("forward", args) as call:
        exercise_forward(lambda key, data: args[key].write(data), call, lambda key: _read(args[key]))


def main(arch, archive, direct=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        with runtime.load_module(archive) as module:
            _products(runtime, module)
        if direct:
            with runtime.load_module(direct) as module:
                _transpose(runtime, module)
                _forward(runtime, module)
    assert "taichi_forge" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
