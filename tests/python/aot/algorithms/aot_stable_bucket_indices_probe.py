"""Exercise stable bucket plans with the standalone Runtime and no compiler."""

import array
from itertools import combinations
import os
import sys

from taichi_forge_runtime.aot import Runtime
from aot_scan_probe import read, reject


def _points(runtime, module, name):
    plan = module.execution_plan(name)
    arrays = {
        k: runtime.ndarray("i32", n)
        for k, n in (
            ("requested", 1),
            ("keys", 7),
            ("offsets", 5),
            ("indices", 7),
            ("input_state", 2),
            ("output_state", 2),
            ("points", 7),
            ("ids", 7),
        )
    }
    arrays["weights"] = runtime.ndarray("f32", 7)
    arrays["sums"] = runtime.ndarray("f32", 4)
    arrays["points"].write(array.array("i", [101, 305, 208, 502, 409, 703, 812]))
    arrays["weights"].write(array.array("f", [1.5, 3.25, 1.5, -2, 4, 99, 88]))
    for key, n in (("indices", 6), ("offsets", 4), ("keys", 6), ("output_state", 1)):
        bad = dict(arrays, **{key: runtime.ndarray("i32", n)})
        reject(lambda: plan.prepare(module, bad))
    reject(lambda: plan.prepare(module, dict(arrays, indices=arrays["keys"])))
    if name == "prefix":
        reject(lambda: plan.prepare(module, dict(arrays, input_state=arrays["output_state"])))
    with plan.prepare(module, arrays) as call:
        print("EXECUTION", name, call.info["execution_kind"])
        for raw in ((7, 4, 0, 9, 2, -1, 7) if name == "prefix" else (7, 7)):
            arrays["requested"].write(array.array("i", [raw]))
            with call.submit() as ticket:
                ticket.wait()
            if raw >= 7:
                offsets, order, ids, sums = (
                    [0, 2, 4, 5, 5],
                    [1, 4, 0, 2, 3],
                    [305, 409, 101, 208, 502],
                    [7.25, 3, -2, 0],
                )
            elif raw == 4:
                offsets, order, ids, sums = [0, 0, 0, 1, 3], [3, 0, 2], [502, 101, 208], [0, 0, -2, 3]
                assert read(arrays["keys"])[4] == 0
            else:
                offsets, order, ids, sums = [0] * 5, [], [], [0] * 4
            overflow = int(not 0 <= raw <= 7)
            source, target = read(arrays["input_state"]), read(arrays["output_state"])
            assert source == [min(max(raw, 0), 7), overflow], source
            assert target == [len(order), overflow], target
            assert read(arrays["offsets"]) == offsets
            assert read(arrays["indices"])[: target[0]] == order
            assert read(arrays["ids"]) == ids + [-1] * (7 - len(ids))
            assert read(arrays["sums"]) == sums
            print("READ", name, source, target, offsets, order, ids, sums)


def _ports(runtime, module):
    plan = module.execution_plan("ports")
    args = {key: runtime.ndarray("i32", 2) for key in ("keys", "offsets", "indices", "input_state", "output_state")}
    for a, b in combinations(args, 2):
        alias = dict(args, **{a: args[b]})
        reject(lambda: plan.prepare(module, alias))
    args["keys"].write(array.array("i", [0, 0]))
    with plan.prepare(module, args) as call:
        for raw, error, n, overflow in ((3, 0, 2, 1), (-5, 0, 0, 1), (1, 1, 1, 1), (2, 0, 2, 0)):
            args["input_state"].write(array.array("i", [raw, error]))
            call()
            assert read(args["input_state"]) == [raw, error]
            assert read(args["output_state"]) == [n, overflow]
            assert read(args["offsets"]) == [0, n]
            assert read(args["indices"])[:n] == list(range(n))


def main(arch, archive, ports=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        with runtime.load_module(archive) as module:
            for name in ("full", "prefix"):
                _points(runtime, module, name)
        if ports:
            with runtime.load_module(ports) as module:
                _ports(runtime, module)
    assert "taichi_forge" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
