"""Consume two Runtime-owned images. No compiler or host seed images."""

import json
import os
import sys

from taichi_forge_runtime.aot import ExecutionPlan, Runtime
from aot_optix_probe import raises, read, write


def main(arch, archive, refresh=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        module = runtime.load_module(archive)
        plan = module.execution_plan("bounds")
        frame = dict(corner=runtime.ndarray("f32", 1), output=runtime.ndarray("f32", (5, 3)))
        doc = json.loads(plan.to_json())
        assert not doc.get("initialization")
        lower, upper = [op for op in doc["operations"] if op.get("operation") == "upload_mips"]
        assert lower["bindings"]["image"] != upper["bindings"]["image"]
        assert lower["parameters"]["mip_levels"] == upper["parameters"]["mip_levels"] == 4
        doc["operations"].remove(upper)
        missing = ExecutionPlan.from_json(json.dumps(doc))
        raises(lambda: missing.prepare(module, frame), "unconditional upload")
        with plan.prepare(module, frame) as call:
            assert call.info["execution_kind"] == ("cuda_graph" if arch == "cuda" else "vulkan_commands")
            print("EXECUTION", arch, call.info["execution_kind"])
            unknown = [-float("inf"), float("inf"), 0]
            for value, right, whole in (
                (9, [2, 9, 0], [-3, 9, 0]),
                (-5, [-5, 2, 1], [-5, 2, 1]),
                (float("nan"), unknown, unknown),
                (9, [2, 9, 0], [-3, 9, 0]),
            ):
                write(frame["corner"], [value])
                with call.submit() as ticket:
                    ticket.wait()
                result = read(frame["output"])
                assert result == [-3, 2, 1] + right + whole + whole + [2, 2, 1], result
                print("READ", arch, result)
        if refresh:
            replay_refresh(runtime, refresh)
    assert "taichi_forge" not in sys.modules


def replay_refresh(runtime, archive):
    module = runtime.load_module(archive)
    plan = module.execution_plan("refresh")
    doc = json.loads(plan.to_json())
    assert [op["operation"] for op in doc["initialization"]] == ["upload_mips"] * 2
    output = runtime.ndarray("f32", 4)
    middle = runtime.ndarray("f32", (5, 2))
    seeds = {}
    for name in ("lower", "upper"):
        for i, shape in enumerate(((11, 5), (5, 2), (2, 1), (1, 1))):
            seed = seeds[f"{name}_{i}"] = runtime.ndarray("f32", shape)
            write(seed, [17.0] * (seed.nbytes // 4))
    with plan.prepare(module, dict(middle=middle, output=output, **seeds)) as call:
        call.initialize()
        for seed in seeds.values():
            seed.close()
        for value in (9, -5):
            write(middle, [2] * 9 + [value])
            with call.submit() as ticket:
                ticket.wait()
            result = read(output)
            assert result == [17, 17, min(2, value), max(2, value)], result
            print("REFRESH", call.info["execution_kind"], result)


if __name__ == "__main__":
    main(*sys.argv[1:])
