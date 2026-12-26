"""Standalone consumer with device-generated levels and no seed images."""

import json
import os
import sys

from taichi_forge_runtime.aot import ExecutionPlan, Runtime
from aot_optix_probe import raises, read, write


def main(arch, archive, suffix=None):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        module = runtime.load_module(archive)
        plan = module.execution_plan("heights")
        doc = json.loads(plan.to_json())
        assert not doc.get("initialization")
        upload = doc["operations"].pop(-2)
        filtered = upload["parameters"]["mip_levels"] == 3
        frame = dict(right=runtime.ndarray("f32", 1), output=runtime.ndarray("f32", 4 if filtered else 5))
        assert upload["operation"] == "upload_mips" and upload["parameters"]["mip_levels"] == (3 if filtered else 4)
        # Producing private arrays alone must not authorize reading the image.
        missing = ExecutionPlan.from_json(json.dumps(doc))
        raises(lambda: missing.prepare(module, frame), "unconditional upload")
        with plan.prepare(module, frame) as call:
            assert call.info["execution_kind"] == {"cpu": "cpu_batch", "cuda": "cuda_graph", "vulkan": "vulkan_commands"}[arch]
            print("EXECUTION", arch, call.info["execution_kind"])
            for value in ((9, -9, 9) if filtered else (5, 9, 5)):
                write(frame["right"], [value])
                with call.submit() as ticket:
                    ticket.wait()
                result = read(frame["output"])
                if filtered:
                    assert result[:3] == [0, value / 3, value / 6], result
                    assert abs(result[3] - 2.625 * (value / 9)) < 1e-5, result
                else:
                    assert result == [1, value, 1, value, (value + 1) / 2], result
                print("READ", arch, result)
        if suffix is not None:
            replay_suffix(runtime, suffix)
    assert "taichi_forge" not in sys.modules


def replay_suffix(runtime, archive):
    module = runtime.load_module(archive)
    plan = module.execution_plan("refresh")
    doc = json.loads(plan.to_json())
    (initial,) = doc["initialization"]
    assert initial["operation"] == "upload_mips"
    middle, output = runtime.ndarray("f32", (4, 2)), runtime.ndarray("f32", 5)
    seeds = {f"seed{i}": runtime.ndarray("f32", shape) for i, shape in enumerate(((8, 4), (4, 2), (2, 1), (1, 1)))}
    for seed in seeds.values():
        write(seed, [17.0] * (seed.nbytes // 4))
    with plan.prepare(module, dict(middle=middle, output=output, **seeds)) as call:
        call.initialize()
        for seed in seeds.values():
            seed.close()
        for value in (5, 9):
            write(middle, [value] * 8)
            with call.submit() as ticket:
                ticket.wait()
            result = read(output)
            assert result == [17, 17, value, value, value], result
            print("REFRESH", call.info["execution_kind"], result)


if __name__ == "__main__":
    main(*sys.argv[1:])
