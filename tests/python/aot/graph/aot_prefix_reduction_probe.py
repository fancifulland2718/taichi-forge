"""Standalone prefix reduction consumer. Requires only the Runtime wheel."""

from array import array
from contextlib import contextmanager
import json
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


@contextmanager
def rejected(*errors):
    try:
        yield
    except errors:
        return
    raise AssertionError("Expected rejection")


def buffers(runtime):
    args = {key: runtime.ndarray("f32", size) for key, size in (
        ("x", 72), ("y", 72), ("total", 1), ("low", 1), ("high", 1)
    )}
    args.update({key: runtime.ndarray("i32", size) for key, size in (
        ("tags", 72), ("argmin", 1), ("argmax", 1), ("state", 3)
    )})
    args["x"].write(array("f", range(1, 145, 2)))
    args["y"].write(array("f", [777] * 72))
    args["tags"].write(array("i", range(1000, 1216, 3)))
    args["state"].write(bytes(12))
    return dict(args, n=70, gain=-0.25, bias=0.25)


def outputs(args):
    return tuple(args[key].read() for key in ("y", "total", "low", "high", "argmin", "argmax", "state"))


def check(args, tail, raw, gain, launch):
    n = min(max(raw, 0), 65)
    active = [gain * (2 * i + 1) + 0.25 for i in range(n)]
    tail[:n] = active
    assert array("f", args["y"].read()).tolist() == tail
    total, low, high = (array("f", args[key].read())[0] for key in ("total", "low", "high"))
    i, j = (array("i", args[key].read())[0] for key in ("argmin", "argmax"))
    assert total == sum(active)
    if n:
        assert (low, high) == (min(active), max(active))
        assert (i, j) == (active.index(low), active.index(high))
    else:
        assert math.isnan(low) and math.isnan(high) and (i, j) == (-1, -1)
    assert array("i", args["state"].read()).tolist() == [1000 + 3 * j if n else -1, n, launch]
    return total, low, i, high, j


def main(arch, path):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime, runtime.load_module(path) as module:
        plan = module.execution_plan("batch")
        document = json.loads(plan.to_json())
        assert document["version"] == 30
        assert [c for c in document["constraints"] if c["kind"] == "bounded_count"] == [
            dict(kind="bounded_count", count="n", capacity=65)
        ]
        fixed, args = buffers(runtime), buffers(runtime)
        short = runtime.ndarray("f32", 64)
        for bindings in (dict(args, y=short), dict(args, high=args["y"])):
            with rejected(AotError, ValueError):
                plan.prepare(module, bindings, mutable_parameters=("n", "gain"))
        short.close()
        with plan.prepare(module, fixed) as peer, plan.prepare(module, args, mutable_parameters=("n", "gain")) as call:
            peer()
            check(fixed, [777] * 72, 70, -0.25, 1)
            previous = outputs(fixed)
            call.initialize()
            tail, results = [777] * 72, []
            frames = ((33, 0.5), (0, -0.25), (70, -0.25), (1, 2.0), (33, 0.5))
            for launch, (raw, gain) in enumerate(frames, 1):
                if launch == 4:
                    before = outputs(args)
                    for bad in (dict(n=1, gain=True), dict(n=1), dict(n=1 << 31, gain=0.5)):
                        with rejected(TypeError, ValueError):
                            call.submit(values=bad)
                    assert call.info["launches"] == 3 and outputs(args) == before
                values = dict(gain=gain, n=raw)
                with call.submit(values=values) as ticket:
                    values.clear()
                    ticket.wait()
                results.append(check(args, tail, raw, gain, launch))
            print(arch, "prefix", results, call.info)
            assert call.info["launches"] == 5
            before = outputs(args)
            args["x"].close()
            with rejected(AotError, RuntimeError):
                call.submit(values=dict(n=1, gain=1.0))
            assert outputs(args) == before and outputs(fixed) == previous
            peer()
            check(fixed, [777] * 72, 70, -0.25, 2)
            print(arch, "fixed", peer.info)
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
