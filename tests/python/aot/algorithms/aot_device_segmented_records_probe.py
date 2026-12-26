"""Verify every record and history slot with just Runtime and the standard library."""

from array import array
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


A, B, C, DELTA = 5, 2**32 + 5, 2**64 - 1, 2**-33
LAYOUT = {
    "i32": dict(
        source=2, merged=2, selected=2, current=2, previous=2, offsets=3, ends=3, counts=5, inverse=8,
        merge_status=1, indices=4, selected_ends=3, select_status=1, gather_status=1, previous_offsets=3,
        lookup=4, reverse=4, match_status=1,
    ),
    "u64": dict(ids=8, unique=5, current_ids=4, previous_ids=4),
    "f64": dict(values=8, sums=5, scores=4, history=4),
}
FORMATS = {"i32": "i", "u64": "Q", "f64": "d"}


def cases():
    first = dict(
        source=[5, 0], offsets=[0, 4, 5], ids=[C, A, B, A, A, B, C, C],
        values=[1, 1, 1 + DELTA, DELTA, 3, math.inf, 0, 0],
    )
    swap = dict(
        source=[4, 0], offsets=[0, 3, 4], ids=[B, C, A, A, C, B, A, A],
        values=[1 + 2 * DELTA, 1, 1 + DELTA, 2, math.inf, 0, 0, 0],
    )
    yield "first", first, 0
    yield "swap", swap, 0
    yield "offsets", dict(first, offsets=[0, 6, 5]), 2
    yield "overflow", dict(first, source=[5, 1]), 1
    yield "capacity", dict(first, source=[6, 0], offsets=[0, 3, 6], ids=[C, A, B] * 2 + [A, A], values=[1] * 8), 3
    yield "nonfinite", dict(first, values=[1, math.inf] + [1] * 6), 4
    yield "partial", dict(first, values=[1, 1e308, 0, 1e308] + [0] * 4), 4
    yield "recover", first, 0
    yield "replace", dict(first, offsets=[0, 1, 5], values=[4, 1, 5, 1, 1, 0, 0, 0]), 0
    yield "shrink", dict(first, source=[1, 0], offsets=[0, 1, 1]), 0
    yield "empty", dict(first, source=[0, 0], offsets=[0, 0, 0]), 0
    yield "restart", swap, 0


def padded(items, size=4, tail=0):
    return items + [tail] * (size - len(items))


def check(name, data, error, out, saved):
    # Map (group, full ID) to its prior packed index and history value.
    old, old_ends = saved
    assert all(out[k] == v for k, v in data.items())
    for key in ("select_status", "gather_status", "match_status"):
        assert out[key] == [int(bool(error))], (name, key, out[key])
    assert out["merge_status"] == [error]
    keys, sums, counts, inverse, indices = [], [], [], [], []
    ends, selected_ends = [0], [0]
    for group in range(2):
        if not error:
            for i in range(data["offsets"][group], data["offsets"][group + 1]):
                pair = (group, data["ids"][i])
                if pair not in keys:
                    keys.append(pair)
                    sums.append(0.0)
                    counts.append(0)
                j = keys.index(pair)
                counts[j] += 1
                sums[j] += data["values"][i]
                inverse.append(j)
            indices.extend(sorted(range(ends[-1], len(keys)), key=lambda j: (-sums[j], j))[:2])
        ends.append(len(keys))
        selected_ends.append(len(indices))
    current = [keys[i] for i in indices]
    scores = [sums[i] for i in indices]
    lookup = [old[k][0] if k in old else -1 for k in current]
    reverse = [current.index(k) if k in current else -1 for k in old]
    if not error:
        old = {
            key: (j, (old[key][1] if key in old else 100 * (j + 1)) + scores[j])
            for j, key in enumerate(current)
        }
        old_ends = selected_ends
    expected = dict(
        merged=[len(keys), int(bool(error))], ends=ends, counts=padded(counts, 5), sums=padded(sums, 5),
        unique=padded([k[1] for k in keys], 5), inverse=padded(inverse, 8, -1),
        selected=[len(indices), int(bool(error))], indices=padded(indices, tail=-1), selected_ends=selected_ends,
        current=[len(current), int(bool(error))], current_ids=padded([k[1] for k in current]), scores=padded(scores),
        lookup=padded(lookup, tail=-1), reverse=padded(reverse, tail=-1),
        previous=[len(old), 0], previous_ids=padded([k[1] for k in old]), previous_offsets=old_ends,
        history=padded([v[1] for v in old.values()]),
    )
    for key, values in expected.items():
        assert out[key] == values, (name, key, out[key], values)
    print(name, error, indices, lookup, reverse, out["history"])
    return old, old_ends


def replay(runtime, module):
    plan = module.execution_plan("records")
    a, formats = {}, {}
    for dtype, fields in LAYOUT.items():
        for key, size in fields.items():
            formats[key] = FORMATS[dtype]
            a[key] = runtime.ndarray(dtype, size)
            a[key].write(array(formats[key], [42] * size))
    before = {k: v.read() for k, v in a.items()}
    for invalid in (
        dict(a, ids=runtime.ndarray("i64", 8)),
        dict(a, sums=runtime.ndarray("u64", 5)),
        dict(a, lookup=runtime.ndarray("i32", 3)),
        dict(a, previous_ids=a["current_ids"]),
        dict(a, previous=a["current"]),
        dict(a, reverse=a["lookup"]),
    ):
        try:
            with plan.prepare(module, invalid):
                pass
        except (AotError, RuntimeError, ValueError, TypeError):
            continue
        raise AssertionError("Accepted invalid bindings")

    def read(key):
        result = array(formats[key])
        result.frombytes(a[key].read())
        return result.tolist()

    with plan.prepare(module, a) as call:
        assert before == {k: v.read() for k, v in a.items()}
        saved = {}, [0, 0, 0]
        for key in ("previous", "previous_offsets", "previous_ids", "history"):
            a[key].write(array(formats[key], [0] * len(read(key))))
        for name, data, error in cases():
            for key, items in data.items():
                a[key].write(array(formats[key], items))
            with call.submit() as ticket:
                ticket.wait()
            saved = check(name, data, error, {k: read(k) for k in a}, saved)
        assert call.info["launches"] == len(list(cases())) and call.info["dispatch_count"] == 7
        print(runtime.arch, call.info)


INTEGER_LAYOUT = dict(
    source=2, merged=2, previous=2, selected=2, offsets=2, ends=2, previous_ends=2, selected_ends=2,
    values=6, counts=5, sums=5, inverse=6, lookup=5, reverse=3, indices=4,
    merge_status=1, match_status=1, select_status=1,
)
ID_LAYOUT = dict(ids=6, unique=5, previous_ids=3)


def integer_case(signed, largest):
    low, high = (-(2**63), 2**63 - 1) if signed else (0, C)
    x, y = (-1, 2**32 - 1) if signed else (2**53, 2**53 + 1)
    data = dict(
        source=[6, 0], previous=[3, 0], offsets=[0, 6], previous_ends=[0, 3],
        ids=[high - 1, high, low, high - 1, x, y], previous_ids=[y, high, x],
        values=[2**31 - 1, 2, 3, 1, 5, 6],
    )
    unique = [high - 1, high, low, x, y]
    expected = dict(
        merged=[5, 0], selected=[4, 0], ends=[0, 5], selected_ends=[0, 4],
        unique=unique, counts=[2, 1, 1, 1, 1], sums=[-2**31, 2, 3, 5, 6], inverse=[0, 1, 2, 0, 3, 4],
        lookup=[-1, 1, -1, 2, 0], reverse=[4, 1, 3],
        indices=sorted(range(5), key=unique.__getitem__, reverse=largest)[:4],
        merge_status=[0], match_status=[0], select_status=[0],
    )
    return data, {**data, **expected}


def replay_integers(runtime, module):
    for dtype, fmt in (("i64", "q"), ("u64", "Q")):
        a = {k: runtime.ndarray("i32", n) for k, n in INTEGER_LAYOUT.items()}
        a.update({k: runtime.ndarray(dtype, n) for k, n in ID_LAYOUT.items()})
        for largest in (False, True):
            plan = module.execution_plan(f"{dtype}_{int(largest)}")
            data, expected = integer_case(dtype == "i64", largest)
            for key, items in data.items():
                a[key].write(array(fmt if key in ID_LAYOUT else "i", items))
            with plan.prepare(module, a) as call:
                with call.submit() as ticket:
                    ticket.wait()
            for key, items in expected.items():
                assert a[key].read() == array(fmt if key in ID_LAYOUT else "i", items).tobytes(), (dtype, key)


def main(arch, path, kind="records"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            if kind == "integers":
                replay_integers(runtime, module)
            else:
                replay(runtime, module)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
