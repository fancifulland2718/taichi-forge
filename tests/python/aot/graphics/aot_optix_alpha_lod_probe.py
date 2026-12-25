"""Run the cutout example with only the Runtime and an exported module."""

import json
import math
import sys

from taichi_forge_runtime.aot import ExecutionPlan, Runtime
from aot_optix_probe import raises, read, write


def main(archive, adapter):
    with Runtime("cuda") as runtime:
        runtime.configure_provider("optix", adapter_path=adapter)
        module = runtime.load_module(archive)
        plan = module.execution_plan("cutout")
        frame = {}

        def put(name, dtype, shape, values=None, code="f"):
            frame[name] = runtime.ndarray(dtype, shape)
            if values is not None:
                write(frame[name], values, code)

        put("vertices", "f32", (6, 3), [0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0])
        put("indices", "i32", (2, 3), range(6), "i")
        put("uvs", "f32", (6, 2), [0, 0, 1, 0, 0, 1] + [0.75] * 6)
        for name, t_max in (("rays", 3), ("short", 1.5)):
            put(name, "f32", (1, 8), [0.125, 0.375, 2, 0, 0, 0, -1, t_max])
        base = [255] * 128
        base[3 * 4 + 3] = 51
        put("base", "u8", (4, 8, 4), base, "B")
        put("level1", "u8", (2, 4, 4), [255] * 32, "B")
        frame["patch"] = runtime.ndarray("u8", (1, 1), element_shape=(4,))
        put("alpha", "f32", (3,))
        for i in range(3):
            put(f"hits{i}", "f32", (1, 4))
            put(f"ids{i}", "i32", (1, 4))
            put(f"flag{i}", "i32", (1,))

        # Check the mask itself without the preceding update or ordinary sampler.
        doc = json.loads(plan.to_json())
        (upload,) = doc.pop("initialization")
        assert upload["operation"] == "upload_mips"
        doc["version"] = 1
        doc["operations"] = [op for op in doc["operations"] if op.get("operation") == "query"]
        missing = ExecutionPlan.from_json(json.dumps(doc))
        raises(lambda: missing.prepare(module, {k: frame[k] for k in missing.argument_names}), "unconditional upload")
        doc = json.loads(plan.to_json())
        query = next(op for op in doc["operations"] if op.get("operation") == "query")
        query["parameters"]["alpha_masks"][0]["lod"] = 2
        raises(lambda: ExecutionPlan.from_json(json.dumps(doc)).prepare(module, frame), "LOD")

        with plan.prepare(module, frame) as call:
            call.initialize()
            print("EXECUTION", call.info["execution_kind"])
            frame["base"].close()
            frame["level1"].close()
            for value in (204, 51, 140, 204):
                write(frame["patch"], [255, 255, 255, value], "B")
                with call.submit() as ticket:
                    ticket.wait()
                samples = read(frame["alpha"])
                results = []
                for i, lod in enumerate((0, 0.75, 1)):
                    expected = 0.2 * (1 - lod) + value / 255 * lod
                    assert math.isclose(samples[i], expected, abs_tol=2e-5), (samples, expected)
                    indices = read(frame[f"ids{i}"], "i")
                    assert indices[3] == 1
                    result = (indices[0], read(frame[f"hits{i}"])[0], read(frame[f"flag{i}"], "i")[0])
                    assert result == ((0, 1, 1) if expected >= 0.5 else (1, 2, 0)), (samples, result)
                    results.append(result)
                print("READ", value, samples, results)
    assert "taichi_forge" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
