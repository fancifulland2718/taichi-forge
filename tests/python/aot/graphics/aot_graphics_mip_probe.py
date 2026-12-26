"""Reconstruct the preview in a standalone Runtime with private attachments."""

from contextlib import ExitStack, closing
import json
import math
import sys

from taichi_forge_runtime.aot import ExecutionPlan, Runtime
from aot_optix_probe import raises, read, write


def main(archive):
    with ExitStack() as scope:
        runtime = scope.enter_context(Runtime("vulkan"))
        module = scope.enter_context(runtime.load_module(archive))
        plan = module.execution_plan("preview")
        frame = {}

        def put(name, dtype, shape, usage=("storage",)):
            frame[name] = scope.enter_context(closing(runtime.ndarray(dtype, shape, usage=usage)))

        put("positions", "f32", 6, ("vertex",))
        put("colors", "u32", 3, ("vertex",))
        put("marker", "u32", 3, ("vertex",))
        put("output", "f32", (5, 4))
        write(frame["positions"], [0, 0, 1, 0, 0, 1])
        write(frame["marker"], [0xFF0000] * 3, "I")
        for i, (name, value) in enumerate((("base", 51), ("preview_seed", 102), ("small", 153))):
            width, height = 16 >> i, 8 >> i
            put(name, "u8", (width, height, 4))
            write(frame[name], [value] * (width * height * 4), "B")

        doc = json.loads(plan.to_json())
        (upload,) = doc.pop("initialization")
        assert upload["operation"] == "upload_mips"
        doc["version"] = 1
        missing = ExecutionPlan.from_json(json.dumps(doc))
        raises(lambda: missing.prepare(module, {k: frame[k] for k in missing.argument_names}), "initialization")
        doc = json.loads(plan.to_json())
        first = next(op for op in doc["operations"] if op.get("provider") == "vulkan_graphics")
        assert first["parameters"]["colors"][0].pop("mip_level") == 1
        raises(lambda: ExecutionPlan.from_json(json.dumps(doc)).prepare(module, frame), "mip")

        def replay(domain):
            with plan.prepare(module, frame, execution_domain=domain) as call:
                call.initialize()
                print("EXECUTION", call.info["execution_kind"])
                for color, rgba in ((0xFF, [1, 0, 0, 1]), (0xFF00, [0, 1, 0, 1])):
                    write(frame["colors"], [color] * 3, "I")
                    with call.submit() as ticket:
                        ticket.wait()
                    actual = read(frame["output"])
                    expected = rgba + [0, 0, 0, 1, 0, 0, 1, 1] + [0.2] * 4 + [0.6] * 4
                    assert all(math.isclose(a, b, abs_tol=1e-6) for a, b in zip(actual, expected, strict=True)), actual
                    print("READ", color, actual)

        replay(None)
        with runtime.execution_domain(capacity=1, instance_capacity=1, queue="graphics") as domain:
            replay(domain)
    assert "taichi_forge" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
