"""Replay an exported image update with only the standalone runtime."""

import json
import os
import sys

from taichi_forge_runtime.aot import ExecutionPlan, Runtime

if __package__:
    from .aot_optix_probe import raises, read, write
else:
    from aot_optix_probe import raises, read, write


SHAPES = ((13, 9), (6, 4), (3, 2), (1, 1))
UPDATES = {"whole": ((0, 0), SHAPES[1]), "rectangle": ((2, 1), (3, 2))}


def expected(offset, extent, stamp):
    width, height = SHAPES[1]
    result = [-2.0] * (width * height)
    for y in range(extent[1]):
        for x in range(extent[0]):
            result[(offset[1] + y) * width + offset[0] + x] = stamp + 100 * x + y
    # LOD 1.5 mixes level 1 at (3, 2) with the unchanged level 2 seed.
    sampled = result[2 * width + 3]
    return result + [sampled, -1.0, -3.0, -4.0, (sampled - 3.0) / 2]


def main(arch, artifact):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        module = runtime.load_module(artifact)
        stamp = runtime.ndarray("f32", (1,))
        size = SHAPES[1][0] * SHAPES[1][1] + 5
        output = runtime.ndarray("f32", (size,))
        cases = dict(UPDATES)
        if arch == "cuda":
            cases["selected"] = UPDATES["rectangle"]
        for name, (offset, extent) in cases.items():
            plan = module.execution_plan(name)
            seeds = {f"seed{i}": runtime.ndarray("f32", shape) for i, shape in enumerate(SHAPES)}
            for i, seed in enumerate(seeds.values()):
                write(seed, [-1.0 - i] * (seed.nbytes // 4))
            frame = dict(stamp=stamp, output=output, **seeds)
            document = json.loads(plan.to_json())
            unseeded = ExecutionPlan(document["operations"], resources=document["resources"])
            raises(lambda: unseeded.prepare(module, dict(stamp=stamp, output=output)), "unconditional upload")
            # A standalone consumer must validate the mip bounds even for an edited plan.
            parameters = document["operations"][1]["parameters"]
            region = parameters if arch == "cuda" else parameters["region"]
            region["offset"][0] = SHAPES[1][0] - extent[0] + 1
            invalid = ExecutionPlan.from_json(json.dumps(document))
            raises(lambda: invalid.prepare(module, frame), "region exceeds")
            with plan.prepare(module, frame) as call:
                call.initialize()
                assert call.info["execution_kind"] == ("cuda_graph" if arch == "cuda" else "vulkan_commands")
                for seed in seeds.values():
                    seed.close()
                for value in (7.0, 1007.0):
                    write(stamp, [value])
                    write(output, [-999.0] * size)
                    with call.submit() as ticket:
                        ticket.wait()
                    actual = read(output)
                    reference = expected(offset, extent, value)
                    assert actual == reference, (arch, name, value, actual, reference)
    assert "taichi_forge" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
